//! [`FlyControls`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/controls/FlyControls.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/controls/FlyControls.js).
//!
//! # What it is
//!
//! DCC-style "fly" navigation (Blender-like): the camera is translated along
//! its local axes and rotated by an axis-angle quaternion built from a
//! 12-channel movement state. Unlike [`crate::OrbitControls`] there is no
//! target and no constraint.
//!
//! # Input-agnostic design
//!
//! [`FlyControls::handle_event`] only mutates the movement state (no camera
//! access, no [`World`]); [`FlyControls::update`] applies the accumulated
//! translation / rotation once per frame:
//!
//! ```ignore
//! let mut controls = FlyControls::new_with_world(camera, Some(element), &mut world);
//!
//! loop {
//!     // feed InputEvents (KeyDown/KeyUp/Pointer*) ...
//!     controls.handle_event(&event);
//!     if controls.update(&mut world, delta) { /* camera changed */ }
//! }
//! ```
//!
//! # Upstream quirks preserved
//!
//! * `movementSpeedMultiplier` is written by Shift key-down/up but **never
//!   read** by `update()` (dead code upstream); it is kept for parity.
//! * The rotation is applied as `quaternion.multiply(q)` where `q` is
//!   `normalize(rotationVector * rotMult, 1)` — the small-angle quaternion
//!   approximation, not an exact axis-angle rotation.
//! * `update()` returns early when `enabled === false` (no change event).
//! * `dragToLook` uses a `_status` counter so multiple simultaneous drags are
//!   supported.

// 1:1 translation of the JavaScript source: `float_cmp` is not needed here
// (no float equality tests).
#![allow(clippy::float_cmp)]

use three_core::{
    CameraHandle, Event, EventDispatcher, ListenerId, ObjectHandle, World,
};
use three_math::{Quaternion, Vector2, Vector3};

use crate::orbit_controls::{DomElement, InputEvent, InputKind};

/// Upstream `_EPS = 0.000001`.
const EPS: f32 = 1e-6;

/// The 12-channel movement state (upstream `_moveState`).
///
/// Every channel is `0` or `1`; the derived vectors are signed sums.
#[derive(Clone, Copy, Debug, Default)]
struct MoveState {
    up: f32,
    down: f32,
    left: f32,
    right: f32,
    forward: f32,
    back: f32,
    pitch_up: f32,
    pitch_down: f32,
    yaw_left: f32,
    yaw_right: f32,
    roll_left: f32,
    roll_right: f32,
}

/// Fly controls: unconstrained 6-DoF camera navigation.
///
/// ```ignore
/// let mut controls = FlyControls::new_with_world(camera, Some(element), &mut world);
/// controls.movement_speed = 10.0;
/// controls.roll_speed = 0.005;
/// ```
#[derive(Debug)]
pub struct FlyControls {
    /// The camera managed by the controls (upstream `this.object`).
    pub camera: CameraHandle,
    /// Whether the controls respond to input (upstream `enabled`).
    pub enabled: bool,
    /// The movement speed. Default `1`.
    pub movement_speed: f32,
    /// The rotation speed. Default `0.005`.
    pub roll_speed: f32,
    /// When `true`, looking around requires a drag interaction. Default `false`.
    pub drag_to_look: bool,
    /// When `true`, the camera moves forward automatically once translated.
    /// Default `false`.
    pub auto_forward: bool,
    /// Shift-key speed multiplier (upstream `movementSpeedMultiplier`).
    ///
    /// **Dead code upstream**: written by the Shift key handlers but never
    /// read by `update()`. Kept for 1:1 parity.
    pub movement_speed_multiplier: f32,
    /// The connected element, or `None` when disconnected.
    dom_element: Option<DomElement>,
    /// Upstream `_moveState`.
    move_state: MoveState,
    /// Upstream `_moveVector`.
    move_vector: Vector3,
    /// Upstream `_rotationVector`.
    rotation_vector: Vector3,
    /// Upstream `_lastQuaternion`.
    last_quaternion: Quaternion,
    /// Upstream `_lastPosition`.
    last_position: Vector3,
    /// Upstream `_status` (the `dragToLook` drag counter).
    status: i32,
    /// Upstream `EventDispatcher`.
    dispatcher: EventDispatcher,
}

impl FlyControls {
    /// Constructs controls for `camera` with an optional connected element.
    #[must_use]
    pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self {
        Self {
            camera,
            enabled: true,
            movement_speed: 1.0,
            roll_speed: 0.005,
            drag_to_look: false,
            auto_forward: false,
            movement_speed_multiplier: 1.0,
            dom_element,
            move_state: MoveState::default(),
            move_vector: Vector3::ZERO,
            rotation_vector: Vector3::ZERO,
            last_quaternion: Quaternion::identity(),
            last_position: Vector3::ZERO,
            status: 0,
            dispatcher: EventDispatcher::new(),
        }
    }

    /// Constructs controls for `camera` and connects `dom_element` when given.
    #[must_use]
    pub fn new_with_world(
        camera: CameraHandle,
        dom_element: Option<DomElement>,
        _world: &mut World,
    ) -> Self {
        Self::new(camera, dom_element)
    }

    /// Returns the camera managed by the controls.
    #[must_use]
    pub fn camera_handle(&self) -> CameraHandle {
        self.camera
    }

    /// Returns `true` when a DOM element is connected.
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.dom_element.is_some()
    }

    /// Connects the controls to `dom_element` (upstream `connect`).
    pub fn connect(&mut self, dom_element: DomElement) {
        self.dom_element = Some(dom_element);
    }

    /// Disconnects the controls (upstream `disconnect`).
    pub fn disconnect(&mut self) {
        self.dom_element = None;
    }

    /// Releases all resources (upstream `dispose`).
    pub fn dispose(&mut self) {
        self.disconnect();
        self.dispatcher.clear();
    }

    /// Returns the accumulated movement vector (upstream `_moveVector`).
    #[must_use]
    pub fn move_vector(&self) -> Vector3 {
        self.move_vector
    }

    /// Returns the accumulated rotation vector (upstream `_rotationVector`).
    #[must_use]
    pub fn rotation_vector(&self) -> Vector3 {
        self.rotation_vector
    }

    /// Returns the `dragToLook` drag counter (upstream `_status`).
    #[must_use]
    pub fn status(&self) -> i32 {
        self.status
    }

    /// Advances the controls by `delta` seconds and returns `true` when the
    /// camera changed (upstream `update(delta)`).
    ///
    /// A no-op returning `false` when the controls are disabled.
    pub fn update(&mut self, world: &mut World, delta: f32) -> bool {
        if !self.enabled {
            return false;
        }

        let object_handle: ObjectHandle = self.camera.into();
        let Some(object) = world.object(object_handle) else {
            return false;
        };
        let mut position = object.position;
        let mut quaternion = object.quaternion;

        let move_mult = delta * self.movement_speed;
        let rot_mult = delta * self.roll_speed;

        // object.translateX/Y/Z(moveVector * moveMult): the three local-axis
        // translations sum to the local movement vector rotated into world
        // space (rotation is linear).
        let local = Vector3::new(
            self.move_vector.x * move_mult,
            self.move_vector.y * move_mult,
            self.move_vector.z * move_mult,
        );
        position = position.add(&local.apply_quaternion(&quaternion));

        // _tmpQuaternion.set(rotationVector * rotMult, 1).normalize()
        let mut tmp = Quaternion::new(
            self.rotation_vector.x * rot_mult,
            self.rotation_vector.y * rot_mult,
            self.rotation_vector.z * rot_mult,
            1.0,
        );
        tmp.normalize();
        quaternion.multiply(&tmp);

        if let Some(object) = world.object_mut(object_handle) {
            object.position = position;
            object.quaternion = quaternion;
            object.update_matrix();
        }

        if self.last_position.distance_to_squared(&position) > EPS
            || 8.0 * (1.0 - self.last_quaternion.dot(&quaternion)) > EPS
        {
            self.dispatch_event_by_type("change");
            self.last_quaternion = quaternion;
            self.last_position = position;
            return true;
        }

        false
    }

    /// Feeds one translated input event to the controls.
    ///
    /// Only the movement state is mutated; the camera is untouched until
    /// [`FlyControls::update`].
    pub fn handle_event(&mut self, event: &InputEvent) {
        match event.kind {
            InputKind::KeyDown => self.on_key_down(event),
            InputKind::KeyUp => self.on_key_up(event),
            InputKind::PointerDown => self.on_pointer_down(event),
            InputKind::PointerMove => self.on_pointer_move(event),
            InputKind::PointerUp => self.on_pointer_up(event),
            InputKind::PointerCancel => self.on_pointer_cancel(),
            // `contextmenu` only calls `preventDefault()` upstream.
            InputKind::ContextMenu => {}
            InputKind::PointerLockChange
            | InputKind::PointerLockError
            | InputKind::MouseDown
            | InputKind::MouseMove
            | InputKind::MouseUp
            | InputKind::Wheel
            | InputKind::None => {}
        }
    }

    /// Registers a listener for `event_type` (upstream `addEventListener`).
    ///
    /// Supported type: `"change"`.
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.dispatcher.add_event_listener(event_type, listener)
    }

    /// Removes a listener previously registered with
    /// [`FlyControls::add_event_listener`].
    pub fn remove_event_listener(&mut self, event_type: &str, id: ListenerId) -> bool {
        self.dispatcher.remove_event_listener(event_type, id)
    }

    /// Returns `true` when `id` is registered for `event_type`.
    #[must_use]
    pub fn has_event_listener(&self, event_type: &str, id: ListenerId) -> bool {
        self.dispatcher.has_event_listener(event_type, id)
    }

    /// Returns `true` when at least one listener is registered for
    /// `event_type`.
    #[must_use]
    pub fn has_listeners(&self, event_type: &str) -> bool {
        self.dispatcher.has_listeners(event_type)
    }

    /// Dispatches `event` to every registered listener (upstream
    /// `dispatchEvent`).
    pub fn dispatch_event(&mut self, event: &mut Event) {
        self.dispatcher.dispatch_event(event);
    }

    // ------------------------------------------------------------------
    // Movement state
    // ------------------------------------------------------------------

    /// Upstream `_updateMovementVector`.
    fn update_movement_vector(&mut self) {
        let forward = if self.move_state.forward != 0.0
            || (self.auto_forward && self.move_state.back == 0.0)
        {
            1.0
        } else {
            0.0
        };

        self.move_vector.x = -self.move_state.left + self.move_state.right;
        self.move_vector.y = -self.move_state.down + self.move_state.up;
        self.move_vector.z = -forward + self.move_state.back;
    }

    /// Upstream `_updateRotationVector`.
    fn update_rotation_vector(&mut self) {
        self.rotation_vector.x = -self.move_state.pitch_down + self.move_state.pitch_up;
        self.rotation_vector.y = -self.move_state.yaw_right + self.move_state.yaw_left;
        self.rotation_vector.z = -self.move_state.roll_right + self.move_state.roll_left;
    }

    /// Upstream `_getContainerDimensions` — the element's offset metrics.
    fn container_dimensions(&self) -> (Vector2, Vector2) {
        // (size, offset)
        self.dom_element.map_or(
            (Vector2::new(1.0, 1.0), Vector2::ZERO),
            |element| {
                (
                    Vector2::new(element.offset_width, element.offset_height),
                    Vector2::new(element.offset_left, element.offset_top),
                )
            },
        )
    }

    // ------------------------------------------------------------------
    // Event handlers
    // ------------------------------------------------------------------

    fn on_key_down(&mut self, event: &InputEvent) {
        if event.alt_key || !self.enabled {
            return;
        }

        match event.code.as_str() {
            "ShiftLeft" | "ShiftRight" => self.movement_speed_multiplier = 0.1,
            "KeyW" => self.move_state.forward = 1.0,
            "KeyS" => self.move_state.back = 1.0,
            "KeyA" => self.move_state.left = 1.0,
            "KeyD" => self.move_state.right = 1.0,
            "KeyR" => self.move_state.up = 1.0,
            "KeyF" => self.move_state.down = 1.0,
            "ArrowUp" => self.move_state.pitch_up = 1.0,
            "ArrowDown" => self.move_state.pitch_down = 1.0,
            "ArrowLeft" => self.move_state.yaw_left = 1.0,
            "ArrowRight" => self.move_state.yaw_right = 1.0,
            "KeyQ" => self.move_state.roll_left = 1.0,
            "KeyE" => self.move_state.roll_right = 1.0,
            _ => {}
        }

        self.update_movement_vector();
        self.update_rotation_vector();
    }

    fn on_key_up(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        match event.code.as_str() {
            "ShiftLeft" | "ShiftRight" => self.movement_speed_multiplier = 1.0,
            "KeyW" => self.move_state.forward = 0.0,
            "KeyS" => self.move_state.back = 0.0,
            "KeyA" => self.move_state.left = 0.0,
            "KeyD" => self.move_state.right = 0.0,
            "KeyR" => self.move_state.up = 0.0,
            "KeyF" => self.move_state.down = 0.0,
            "ArrowUp" => self.move_state.pitch_up = 0.0,
            "ArrowDown" => self.move_state.pitch_down = 0.0,
            "ArrowLeft" => self.move_state.yaw_left = 0.0,
            "ArrowRight" => self.move_state.yaw_right = 0.0,
            "KeyQ" => self.move_state.roll_left = 0.0,
            "KeyE" => self.move_state.roll_right = 0.0,
            _ => {}
        }

        self.update_movement_vector();
        self.update_rotation_vector();
    }

    fn on_pointer_down(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if self.drag_to_look {
            self.status += 1;
        } else {
            match event.button {
                0 => self.move_state.forward = 1.0,
                2 => self.move_state.back = 1.0,
                _ => {}
            }
            self.update_movement_vector();
        }
    }

    fn on_pointer_move(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if !self.drag_to_look || self.status > 0 {
            let (size, offset) = self.container_dimensions();
            let half_width = size.x / 2.0;
            let half_height = size.y / 2.0;

            self.move_state.yaw_left =
                -((event.page.x - offset.x) - half_width) / half_width;
            self.move_state.pitch_down =
                ((event.page.y - offset.y) - half_height) / half_height;

            self.update_rotation_vector();
        }
    }

    fn on_pointer_up(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if self.drag_to_look {
            self.status -= 1;
            self.move_state.yaw_left = 0.0;
            self.move_state.pitch_down = 0.0;
        } else {
            match event.button {
                0 => self.move_state.forward = 0.0,
                2 => self.move_state.back = 0.0,
                _ => {}
            }
            self.update_movement_vector();
        }

        self.update_rotation_vector();
    }

    fn on_pointer_cancel(&mut self) {
        if !self.enabled {
            return;
        }

        if self.drag_to_look {
            self.status = 0;
            self.move_state.yaw_left = 0.0;
            self.move_state.pitch_down = 0.0;
        } else {
            self.move_state.forward = 0.0;
            self.move_state.back = 0.0;
            self.update_movement_vector();
        }

        self.update_rotation_vector();
    }

    fn dispatch_event_by_type(&mut self, event_type: &str) {
        let mut event = Event::new(event_type);
        self.dispatcher.dispatch_event(&mut event);
    }
}

impl Default for FlyControls {
    /// Returns [`FlyControls::new`] with a null camera handle.
    fn default() -> Self {
        Self::new(CameraHandle::from_handle(three_core::Handle::NULL), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Scene;

    const EPS_TEST: f32 = 1e-5;

    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    fn assert_vec3(actual: Vector3, expected: Vector3, eps: f32) {
        assert_near(actual.x, expected.x, eps);
        assert_near(actual.y, expected.y, eps);
        assert_near(actual.z, expected.z, eps);
    }

    fn scene_with_camera(position: Vector3) -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let object_handle: ObjectHandle = camera.into();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.update_projection_matrix();
        }
        if let Some(object) = scene.world.object_mut(object_handle) {
            object.position = position;
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        (scene, camera)
    }

    fn camera_position(scene: &Scene, camera: CameraHandle) -> Vector3 {
        let object_handle: ObjectHandle = camera.into();
        scene
            .world
            .object(object_handle)
            .map_or(Vector3::ZERO, |object| object.position)
    }

    fn camera_quaternion(scene: &Scene, camera: CameraHandle) -> Quaternion {
        let object_handle: ObjectHandle = camera.into();
        scene
            .world
            .object(object_handle)
            .map_or(Quaternion::identity(), |object| object.quaternion)
    }

    fn element() -> DomElement {
        DomElement::new(100.0, 100.0)
    }

    fn key_down(code: &str) -> InputEvent {
        InputEvent::key(InputKind::KeyDown, code)
    }

    fn key_up(code: &str) -> InputEvent {
        InputEvent::key(InputKind::KeyUp, code)
    }

    #[test]
    fn fly_construction_defaults() {
        let (scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let controls = FlyControls::new(camera, None);

        assert_eq!(controls.camera, camera);
        assert!(controls.enabled);
        assert_near(controls.movement_speed, 1.0, 1e-6);
        assert_near(controls.roll_speed, 0.005, 1e-6);
        assert!(!controls.drag_to_look);
        assert!(!controls.auto_forward);
        assert_near(controls.movement_speed_multiplier, 1.0, 1e-6);
        assert_eq!(controls.move_vector(), Vector3::ZERO);
        assert_eq!(controls.rotation_vector(), Vector3::ZERO);
        assert_eq!(controls.status(), 0);
        assert!(!controls.is_connected());
        let _ = scene;
    }

    #[test]
    fn fly_default_and_debug() {
        let controls = FlyControls::default();
        assert_eq!(
            controls.camera,
            CameraHandle::from_handle(three_core::Handle::NULL)
        );
        let debug = format!("{controls:?}");
        assert!(debug.contains("FlyControls"));
    }

    #[test]
    fn fly_update() {
        // Hard-coded parity: W for one frame at 60 fps with movementSpeed 1
        // moves the camera 1/60 along its local -Z.
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.handle_event(&key_down("KeyW"));
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, -1.0));

        assert!(controls.update(&mut scene.world, 1.0 / 60.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0 - 1.0 / 60.0),
            EPS_TEST,
        );

        // Releasing W stops the movement.
        controls.handle_event(&key_up("KeyW"));
        assert_eq!(controls.move_vector(), Vector3::ZERO);
        let before = camera_position(&scene, camera);
        assert!(!controls.update(&mut scene.world, 1.0 / 60.0));
        assert_vec3(camera_position(&scene, camera), before, EPS_TEST);
    }

    #[test]
    fn fly_update_auto_forward() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.auto_forward = true;

        // The movement vector is only recomputed by an event handler, exactly
        // like upstream (it starts at zero).
        assert_eq!(controls.move_vector(), Vector3::ZERO);
        controls.handle_event(&key_down("KeyW"));
        controls.handle_event(&key_up("KeyW"));
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, -1.0));

        // autoForward still drives forward with no keys held.
        assert!(controls.update(&mut scene.world, 1.0));
        assert_near(camera_position(&scene, camera).z, 9.0, EPS_TEST);

        // Back overrides autoForward.
        controls.handle_event(&key_down("KeyS"));
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, 1.0));
        controls.handle_event(&key_up("KeyS"));
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn fly_update_all_directions() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        // R / F move up / down along local +Y.
        controls.handle_event(&key_down("KeyR"));
        assert_eq!(controls.move_vector().y, 1.0);
        controls.handle_event(&key_up("KeyR"));
        controls.handle_event(&key_down("KeyF"));
        assert_eq!(controls.move_vector().y, -1.0);
        controls.handle_event(&key_up("KeyF"));

        // A / D strafe left / right along local X.
        controls.handle_event(&key_down("KeyA"));
        assert_eq!(controls.move_vector().x, -1.0);
        controls.handle_event(&key_up("KeyA"));
        controls.handle_event(&key_down("KeyD"));
        assert_eq!(controls.move_vector().x, 1.0);
        controls.handle_event(&key_up("KeyD"));

        // S backs up along local +Z.
        controls.handle_event(&key_down("KeyS"));
        assert_eq!(controls.move_vector().z, 1.0);
        controls.handle_event(&key_up("KeyS"));
    }

    #[test]
    fn fly_update_rotation() {
        // ArrowUp pitches up: rotationVector.x = +1, rotMult = delta*0.005.
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.handle_event(&key_down("ArrowUp"));
        assert_eq!(controls.rotation_vector(), Vector3::new(1.0, 0.0, 0.0));

        assert!(controls.update(&mut scene.world, 1.0));
        let q = camera_quaternion(&scene, camera);
        // normalize(0.005, 0, 0, 1) = (0.005, 0, 0, 1) / |.| ~ (0.005, 0, 0, 1)
        assert_near(q.x, 0.005, 1e-4);
        assert_near(q.w, 1.0, 1e-4);

        // ArrowLeft / ArrowRight yaw, Q / E roll.
        controls.handle_event(&key_down("ArrowLeft"));
        assert_eq!(controls.rotation_vector().y, 1.0);
        controls.handle_event(&key_up("ArrowLeft"));
        controls.handle_event(&key_down("ArrowRight"));
        assert_eq!(controls.rotation_vector().y, -1.0);
        controls.handle_event(&key_up("ArrowRight"));
        controls.handle_event(&key_down("KeyQ"));
        assert_eq!(controls.rotation_vector().z, 1.0);
        controls.handle_event(&key_up("KeyQ"));
        controls.handle_event(&key_down("KeyE"));
        assert_eq!(controls.rotation_vector().z, -1.0);
        controls.handle_event(&key_up("KeyE"));
    }

    #[test]
    fn fly_update_movement_speed() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.movement_speed = 10.0;

        controls.handle_event(&key_down("KeyW"));
        controls.update(&mut scene.world, 1.0);
        assert_near(camera_position(&scene, camera).z, 0.0, EPS_TEST);
    }

    #[test]
    fn fly_update_roll_speed() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.roll_speed = 1.0;

        controls.handle_event(&key_down("ArrowUp"));
        controls.update(&mut scene.world, std::f32::consts::FRAC_PI_2);
        // normalize(pi/2, 0, 0, 1) is a 90-degree-ish pitch.
        let q = camera_quaternion(&scene, camera);
        assert!(q.x > 0.5);
    }

    #[test]
    fn fly_update_disabled() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.enabled = false;

        controls.handle_event(&key_down("KeyW"));
        assert_eq!(controls.move_vector(), Vector3::ZERO);
        assert!(!controls.update(&mut scene.world, 1.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
    }

    #[test]
    fn fly_shift_multiplier_is_dead_code() {
        // Upstream writes movementSpeedMultiplier but never reads it.
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.handle_event(&key_down("ShiftLeft"));
        assert_near(controls.movement_speed_multiplier, 0.1, 1e-6);
        controls.handle_event(&key_up("ShiftLeft"));
        assert_near(controls.movement_speed_multiplier, 1.0, 1e-6);

        // The multiplier does not affect the movement speed.
        controls.handle_event(&key_down("ShiftLeft"));
        controls.handle_event(&key_down("KeyW"));
        controls.update(&mut scene.world, 1.0);
        assert_near(camera_position(&scene, camera).z, 9.0, EPS_TEST);
    }

    #[test]
    fn fly_alt_key_ignored() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        let mut alt_w = key_down("KeyW");
        alt_w.alt_key = true;
        controls.handle_event(&alt_w);
        assert_eq!(controls.move_vector(), Vector3::ZERO);
    }

    #[test]
    fn fly_pointer_drag_to_look() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.drag_to_look = true;

        // Without a drag, pointer motion is ignored.
        let movement = InputEvent::pointer(
            InputKind::PointerMove,
            1,
            false,
            three_math::Vector2::new(100.0, 100.0),
        );
        controls.handle_event(&movement);
        assert_eq!(controls.rotation_vector(), Vector3::ZERO);

        // Dragging sets yaw/pitch from the pointer position.
        let down = InputEvent::pointer(InputKind::PointerDown, 1, false, three_math::Vector2::new(0.0, 0.0));
        controls.handle_event(&down);
        assert_eq!(controls.status(), 1);

        let centre = InputEvent::pointer(
            InputKind::PointerMove,
            1,
            false,
            three_math::Vector2::new(50.0, 50.0),
        );
        controls.handle_event(&centre);
        assert_near(controls.rotation_vector().x, 0.0, EPS_TEST);
        assert_near(controls.rotation_vector().y, 0.0, EPS_TEST);

        let corner = InputEvent::pointer(
            InputKind::PointerMove,
            1,
            false,
            three_math::Vector2::new(100.0, 100.0),
        );
        controls.handle_event(&corner);
        // yawLeft = -((100 - 0) - 50)/50 = -1 ; pitchDown = ((100 - 0) - 50)/50 = 1
        assert_near(controls.rotation_vector().y, -1.0, EPS_TEST);
        assert_near(controls.rotation_vector().x, -1.0, EPS_TEST);

        // Lifting the pointer resets the look state.
        let up = InputEvent::pointer(InputKind::PointerUp, 1, false, three_math::Vector2::new(100.0, 100.0));
        controls.handle_event(&up);
        assert_eq!(controls.status(), 0);
        assert_eq!(controls.rotation_vector(), Vector3::ZERO);
    }

    #[test]
    fn fly_pointer_buttons() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        let left_down = InputEvent::pointer(InputKind::PointerDown, 1, false, three_math::Vector2::new(0.0, 0.0));
        controls.handle_event(&left_down);
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, -1.0));

        let left_up = InputEvent::pointer(InputKind::PointerUp, 1, false, three_math::Vector2::new(0.0, 0.0));
        controls.handle_event(&left_up);
        assert_eq!(controls.move_vector(), Vector3::ZERO);

        let right_down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            button: 2,
            ..InputEvent::default()
        };
        controls.handle_event(&right_down);
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, 1.0));

        let cancel = InputEvent {
            kind: InputKind::PointerCancel,
            pointer_id: 1,
            ..InputEvent::default()
        };
        controls.handle_event(&cancel);
        assert_eq!(controls.move_vector(), Vector3::ZERO);
    }

    #[test]
    fn fly_pointer_cancel_drag_to_look() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.drag_to_look = true;

        let down = InputEvent::pointer(InputKind::PointerDown, 1, false, three_math::Vector2::new(0.0, 0.0));
        controls.handle_event(&down);
        let movement = InputEvent::pointer(
            InputKind::PointerMove,
            1,
            false,
            three_math::Vector2::new(100.0, 100.0),
        );
        controls.handle_event(&movement);
        assert_ne!(controls.rotation_vector(), Vector3::ZERO);

        let cancel = InputEvent {
            kind: InputKind::PointerCancel,
            pointer_id: 1,
            ..InputEvent::default()
        };
        controls.handle_event(&cancel);
        assert_eq!(controls.status(), 0);
        assert_eq!(controls.rotation_vector(), Vector3::ZERO);
    }

    #[test]
    fn fly_events_dispatch() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = FlyControls::new_with_world(camera, Some(element()), &mut scene.world);

        let changes = Arc::new(AtomicUsize::new(0));
        let changes_clone = Arc::clone(&changes);
        let _ = controls.add_event_listener("change", move |_event| {
            let _ = changes_clone.fetch_add(1, Ordering::SeqCst);
        });

        controls.handle_event(&key_down("KeyW"));
        assert!(controls.update(&mut scene.world, 1.0));
        assert_eq!(changes.load(Ordering::SeqCst), 1);

        // A no-op update dispatches nothing.
        assert!(!controls.update(&mut scene.world, 0.0));
        assert_eq!(changes.load(Ordering::SeqCst), 1);

        assert!(controls.has_listeners("change"));
        controls.dispose();
        assert!(!controls.has_listeners("change"));
        assert!(!controls.is_connected());
    }

    #[test]
    fn fly_missing_camera_is_a_noop() {
        let mut scene = Scene::new();
        let camera = CameraHandle::from_handle(three_core::Handle::new(999, 0));
        let mut controls = FlyControls::new(camera, None);
        assert!(!controls.update(&mut scene.world, 1.0));
        controls.handle_event(&key_down("KeyW"));
        assert_eq!(controls.move_vector(), Vector3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn fly_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FlyControls>();
    }
}
