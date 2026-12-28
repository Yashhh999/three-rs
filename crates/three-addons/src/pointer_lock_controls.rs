//! [`PointerLockControls`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/controls/PointerLockControls.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/controls/PointerLockControls.js).
//!
//! # What it is
//!
//! A first-person "mouse look" control based on the browser Pointer Lock API.
//! The camera is rotated by relative mouse motion (`movementX` / `movementY`)
//! and translated with [`PointerLockControls::move_forward`] /
//! [`PointerLockControls::move_right`]. Pitch is clamped to
//! `[PI/2 - maxPolarAngle, PI/2 - minPolarAngle]`.
//!
//! # Input-agnostic design
//!
//! There is no DOM and therefore no real pointer lock. The caller synthesises
//! the lock state:
//!
//! * [`PointerLockControls::lock`] / [`PointerLockControls::unlock`] set
//!   [`PointerLockControls::is_locked`] and dispatch `"lock"` / `"unlock"`.
//! * Alternatively the caller feeds [`InputKind::PointerLockChange`] with
//!   [`InputEvent::locked`] set.
//! * [`InputKind::MouseMove`] events carry the relative motion in
//!   [`InputEvent::movement`].
//!
//! ```ignore
//! let mut controls = PointerLockControls::new_with_world(camera, Some(element), &mut world);
//! controls.lock();
//!
//! loop {
//!     // feed InputEvents (MouseMove with movementX/Y) ...
//!     controls.handle_event(&mut world, &event);
//! }
//! ```
//!
//! # API shape
//!
//! Upstream `PointerLockControls` has no `update(delta)` — the camera is
//! mutated directly by the mouse-move handler. [`PointerLockControls::update`]
//! exists for symmetry with the other controls and is a documented no-op.

// 1:1 translation of the JavaScript source: `float_cmp` is not needed here
// (no float equality tests) but `manual_midpoint` is not either.
#![allow(clippy::float_cmp)]

use std::f32::consts::PI;

use three_core::{CameraHandle, Event, EventDispatcher, ListenerId, ObjectHandle, World};
use three_math::{Euler, EulerOrder, Vector3, clamp};

use crate::orbit_controls::{DomElement, InputEvent, InputKind};

/// Upstream `_MOUSE_SENSITIVITY = 0.002`.
const MOUSE_SENSITIVITY: f32 = 0.002;

/// Upstream `_PI_2 = Math.PI / 2`.
const PI_2: f32 = PI / 2.0;

/// Pointer-lock mouse-look controls.
///
/// ```ignore
/// let mut controls = PointerLockControls::new_with_world(camera, Some(element), &mut world);
/// controls.pointer_speed = 1.0;
/// controls.lock();
/// ```
#[derive(Debug)]
pub struct PointerLockControls {
    /// The camera managed by the controls (upstream `this.object`).
    pub camera: CameraHandle,
    /// Whether the controls respond to input (upstream `enabled`).
    pub enabled: bool,
    /// Whether the pointer is locked (upstream `isLocked`).
    ///
    /// Read-only upstream; here it is a public field so the caller can drive
    /// the lock state without a DOM.
    pub is_locked: bool,
    /// Camera pitch, lower limit, in radians. Default `0`.
    pub min_polar_angle: f32,
    /// Camera pitch, upper limit, in radians. Default `PI`.
    pub max_polar_angle: f32,
    /// Multiplier for how much pointer movement influences rotation.
    /// Default `1`.
    pub pointer_speed: f32,
    /// The connected element, or `None` when disconnected.
    dom_element: Option<DomElement>,
    /// Upstream `EventDispatcher`.
    dispatcher: EventDispatcher,
}

impl PointerLockControls {
    /// Constructs controls for `camera` with an optional connected element.
    #[must_use]
    pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self {
        Self {
            camera,
            enabled: true,
            is_locked: false,
            min_polar_angle: 0.0,
            max_polar_angle: PI,
            pointer_speed: 1.0,
            dom_element,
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
        // Upstream's constructor only stores the element; the camera is not
        // touched until the first mouse-move event.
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

    /// Returns the camera's look direction (upstream `getDirection`).
    ///
    /// This is `(0, 0, -1)` rotated by the camera quaternion, or `None` when
    /// the camera is not in `world`.
    #[must_use]
    pub fn get_direction(&self, world: &World) -> Option<Vector3> {
        let object_handle: ObjectHandle = self.camera.into();
        world
            .object(object_handle)
            .map(|object| Vector3::new(0.0, 0.0, -1.0).apply_quaternion(&object.quaternion))
    }

    /// Moves the camera forward parallel to the xz-plane (upstream
    /// `moveForward`). Assumes `camera.up` is +Y.
    ///
    /// A no-op when the controls are disabled or the camera is missing.
    pub fn move_forward(&mut self, world: &mut World, distance: f32) {
        if !self.enabled {
            return;
        }

        let object_handle: ObjectHandle = self.camera.into();
        let Some(object) = world.object(object_handle) else {
            return;
        };
        let matrix = object.matrix;
        let up = object.up;

        // _vector.setFromMatrixColumn(camera.matrix, 0)
        // _vector.crossVectors(camera.up, _vector)
        let right = Vector3::ZERO.set_from_matrix_column(&matrix, 0);
        let forward = up.cross(&right);

        if let Some(object) = world.object_mut(object_handle) {
            object.position = object.position.add(&forward.multiply_scalar(distance));
            object.update_matrix();
        }
    }

    /// Moves the camera sidewards parallel to the xz-plane (upstream
    /// `moveRight`).
    ///
    /// A no-op when the controls are disabled or the camera is missing.
    pub fn move_right(&mut self, world: &mut World, distance: f32) {
        if !self.enabled {
            return;
        }

        let object_handle: ObjectHandle = self.camera.into();
        let Some(object) = world.object(object_handle) else {
            return;
        };
        let matrix = object.matrix;

        let right = Vector3::ZERO.set_from_matrix_column(&matrix, 0);

        if let Some(object) = world.object_mut(object_handle) {
            object.position = object.position.add(&right.multiply_scalar(distance));
            object.update_matrix();
        }
    }

    /// Activates the pointer lock (upstream `lock`).
    ///
    /// In a DOM-free build this sets [`PointerLockControls::is_locked`] and
    /// dispatches `"lock"`; `unadjustedMovement` is accepted for parity and
    /// ignored.
    pub fn lock(&mut self, unadjusted_movement: bool) {
        let _ = unadjusted_movement;
        self.is_locked = true;
        self.dispatch_event_by_type("lock");
    }

    /// Exits the pointer lock (upstream `unlock`).
    ///
    /// Sets [`PointerLockControls::is_locked`] to `false` and dispatches
    /// `"unlock"`.
    pub fn unlock(&mut self) {
        self.is_locked = false;
        self.dispatch_event_by_type("unlock");
    }

    /// Advances the controls. **No-op**: `PointerLockControls` is event-driven
    /// and upstream has no `update` method. Returns `false` for symmetry with
    /// the other controls.
    pub fn update(&mut self, _world: &mut World, _delta: f32) -> bool {
        false
    }

    /// Feeds one translated input event to the controls.
    ///
    /// Only [`InputKind::MouseMove`] (when locked), [`InputKind::PointerLockChange`]
    /// and [`InputKind::PointerLockError`] are consumed.
    pub fn handle_event(&mut self, world: &mut World, event: &InputEvent) {
        match event.kind {
            InputKind::MouseMove => self.on_mouse_move(world, event),
            InputKind::PointerLockChange => self.on_pointerlock_change(event),
            InputKind::PointerLockError => self.on_pointerlock_error(),
            // Everything else is not consumed by PointerLockControls.
            InputKind::PointerDown
            | InputKind::PointerMove
            | InputKind::PointerUp
            | InputKind::PointerCancel
            | InputKind::MouseDown
            | InputKind::MouseUp
            | InputKind::Wheel
            | InputKind::KeyDown
            | InputKind::KeyUp
            | InputKind::ContextMenu
            | InputKind::None => {}
        }
    }

    /// Registers a listener for `event_type` (upstream `addEventListener`).
    ///
    /// Supported types: `"change"`, `"lock"`, `"unlock"`.
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.dispatcher.add_event_listener(event_type, listener)
    }

    /// Removes a listener previously registered with
    /// [`PointerLockControls::add_event_listener`].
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
    // Event handlers
    // ------------------------------------------------------------------

    fn on_mouse_move(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled || !self.is_locked {
            return;
        }

        let object_handle: ObjectHandle = self.camera.into();
        let Some(object) = world.object(object_handle) else {
            return;
        };

        // The upstream module-level `_euler` is `new Euler(0, 0, 0, 'YXZ')`.
        let mut euler = Euler::new(0.0, 0.0, 0.0, EulerOrder::YXZ);
        euler.set_from_quaternion(&object.quaternion, false);

        euler.y -= event.movement.x * MOUSE_SENSITIVITY * self.pointer_speed;
        euler.x -= event.movement.y * MOUSE_SENSITIVITY * self.pointer_speed;

        euler.x = clamp(
            euler.x,
            PI_2 - self.max_polar_angle,
            PI_2 - self.min_polar_angle,
        );

        let mut quaternion = object.quaternion;
        quaternion.set_from_euler(&euler);

        if let Some(object) = world.object_mut(object_handle) {
            object.quaternion = quaternion;
            object.update_matrix();
        }

        self.dispatch_event_by_type("change");
    }

    fn on_pointerlock_change(&mut self, event: &InputEvent) {
        if event.locked {
            self.dispatch_event_by_type("lock");
            self.is_locked = true;
        } else {
            self.dispatch_event_by_type("unlock");
            self.is_locked = false;
        }
    }

    fn on_pointerlock_error(&self) {
        // Upstream: console.error('THREE.PointerLockControls: Unable to use
        // Pointer Lock API'). DOM-free: silently ignored.
    }

    fn dispatch_event_by_type(&mut self, event_type: &str) {
        let mut event = Event::new(event_type);
        self.dispatcher.dispatch_event(&mut event);
    }
}

impl Default for PointerLockControls {
    /// Returns [`PointerLockControls::new`] with a null camera handle.
    fn default() -> Self {
        Self::new(CameraHandle::from_handle(three_core::Handle::NULL), None)
    }
}

#[cfg(test)]
mod tests {
    use three_math::Vector2;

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

    fn camera_quaternion(scene: &Scene, camera: CameraHandle) -> three_math::Quaternion {
        let object_handle: ObjectHandle = camera.into();
        scene
            .world
            .object(object_handle)
            .map_or(three_math::Quaternion::identity(), |object| {
                object.quaternion
            })
    }

    fn element() -> DomElement {
        DomElement::new(100.0, 100.0)
    }

    fn mouse_move(movement: Vector3) -> InputEvent {
        InputEvent {
            kind: InputKind::MouseMove,
            movement: Vector2::new(movement.x, movement.y),
            ..InputEvent::default()
        }
    }

    #[test]
    fn pointer_lock_construction_defaults() {
        let (scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let controls = PointerLockControls::new(camera, None);

        assert_eq!(controls.camera, camera);
        assert!(controls.enabled);
        assert!(!controls.is_locked);
        assert_eq!(controls.min_polar_angle, 0.0);
        assert_near(controls.max_polar_angle, PI, 1e-6);
        assert_near(controls.pointer_speed, 1.0, 1e-6);
        assert!(!controls.is_connected());
        let _ = scene;
    }

    #[test]
    fn pointer_lock_default_and_debug() {
        let controls = PointerLockControls::default();
        assert_eq!(
            controls.camera,
            CameraHandle::from_handle(three_core::Handle::NULL)
        );
        let debug = format!("{controls:?}");
        assert!(debug.contains("PointerLockControls"));
    }

    #[test]
    fn pointer_lock_move() {
        // Hard-coded parity: 100px of horizontal motion at sensitivity 0.002
        // yaws by -0.2 rad around Y.
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.lock(false);
        assert!(controls.is_locked);

        let event = mouse_move(Vector3::new(100.0, 0.0, 0.0));
        controls.handle_event(&mut scene.world, &event);

        let q = camera_quaternion(&scene, camera);
        // rotationY(-0.2) = (0, -sin(0.1), 0, cos(0.1))
        assert_near(q.x, 0.0, EPS_TEST);
        assert_near(q.y, -0.1f32.sin(), 1e-4);
        assert_near(q.z, 0.0, EPS_TEST);
        assert_near(q.w, 0.1f32.cos(), 1e-4);

        // Vertical motion pitches by -0.2 rad around X (fresh controls so the
        // yaw does not mix into the Euler extraction).
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.lock(false);
        let event = mouse_move(Vector3::new(0.0, 100.0, 0.0));
        controls.handle_event(&mut scene.world, &event);
        let q = camera_quaternion(&scene, camera);
        assert_near(q.x, -0.1f32.sin(), 1e-4);
        assert_near(q.y, 0.0, EPS_TEST);
        assert_near(q.w, 0.1f32.cos(), 1e-4);
    }

    #[test]
    fn pointer_lock_requires_lock() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);

        // Not locked: mouse motion is ignored.
        let event = mouse_move(Vector3::new(100.0, 0.0, 0.0));
        controls.handle_event(&mut scene.world, &event);
        assert_eq!(
            camera_quaternion(&scene, camera),
            three_math::Quaternion::identity()
        );

        // Locked via PointerLockChange.
        let lock = InputEvent {
            kind: InputKind::PointerLockChange,
            locked: true,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &lock);
        assert!(controls.is_locked);

        controls.handle_event(&mut scene.world, &event);
        assert_ne!(
            camera_quaternion(&scene, camera),
            three_math::Quaternion::identity()
        );

        // Unlock.
        let unlock = InputEvent {
            kind: InputKind::PointerLockChange,
            locked: false,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &unlock);
        assert!(!controls.is_locked);
        let before = camera_quaternion(&scene, camera);
        controls.handle_event(&mut scene.world, &event);
        assert_eq!(camera_quaternion(&scene, camera), before);
    }

    #[test]
    fn pointer_lock_pitch_clamp() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.lock(false);
        controls.min_polar_angle = PI / 4.0;
        controls.max_polar_angle = 3.0 * PI / 4.0;

        // A huge downward motion would pitch past the limit.
        let event = mouse_move(Vector3::new(0.0, 1e6, 0.0));
        controls.handle_event(&mut scene.world, &event);

        let q = camera_quaternion(&scene, camera);
        let mut euler = Euler::new(0.0, 0.0, 0.0, EulerOrder::YXZ);
        euler.set_from_quaternion(&q, false);
        // x is clamped to PI/2 - maxPolarAngle = -PI/4.
        assert_near(euler.x, -PI / 4.0, 1e-4);
    }

    #[test]
    fn pointer_lock_pointer_speed() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.lock(false);
        controls.pointer_speed = 2.0;

        let event = mouse_move(Vector3::new(100.0, 0.0, 0.0));
        controls.handle_event(&mut scene.world, &event);

        let q = camera_quaternion(&scene, camera);
        // 100 * 0.002 * 2 = 0.4 rad.
        assert_near(q.y, -0.2f32.sin(), 1e-4);
        assert_near(q.w, 0.2f32.cos(), 1e-4);
    }

    #[test]
    fn pointer_lock_disabled() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.enabled = false;
        controls.lock(false);

        let event = mouse_move(Vector3::new(100.0, 0.0, 0.0));
        controls.handle_event(&mut scene.world, &event);
        assert_eq!(
            camera_quaternion(&scene, camera),
            three_math::Quaternion::identity()
        );
    }

    #[test]
    fn pointer_lock_get_direction() {
        let (scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let controls = PointerLockControls::new(camera, None);
        let direction = controls
            .get_direction(&scene.world)
            .unwrap_or(Vector3::ZERO);
        assert_vec3(direction, Vector3::new(0.0, 0.0, -1.0), EPS_TEST);

        // Missing camera.
        let missing = PointerLockControls::new(
            CameraHandle::from_handle(three_core::Handle::new(999, 0)),
            None,
        );
        assert_eq!(missing.get_direction(&scene.world), None);
    }

    #[test]
    fn pointer_lock_move_forward_right() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);

        // Identity orientation: forward is -Z, right is +X.
        controls.move_forward(&mut scene.world, 2.0);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 8.0),
            EPS_TEST,
        );
        controls.move_right(&mut scene.world, 3.0);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(3.0, 0.0, 8.0),
            EPS_TEST,
        );

        // Disabled controls do not move.
        controls.enabled = false;
        controls.move_forward(&mut scene.world, 100.0);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(3.0, 0.0, 8.0),
            EPS_TEST,
        );
    }

    #[test]
    fn pointer_lock_move_forward_yawed() {
        // Yaw the camera 90 degrees so forward becomes -X.
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.lock(false);
        controls.handle_event(
            &mut scene.world,
            &mouse_move(Vector3::new(PI / 2.0 / MOUSE_SENSITIVITY, 0.0, 0.0)),
        );

        controls.move_forward(&mut scene.world, 2.0);
        let position = camera_position(&scene, camera);
        // Yawing -90 degrees makes the camera look down +X.
        assert_near(position.x, 2.0, 1e-3);
        assert_near(position.z, 10.0, 1e-3);
    }

    #[test]
    fn pointer_lock_events_dispatch() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);

        let changes = Arc::new(AtomicUsize::new(0));
        let locks = Arc::new(AtomicUsize::new(0));
        let unlocks = Arc::new(AtomicUsize::new(0));
        let changes_clone = Arc::clone(&changes);
        let locks_clone = Arc::clone(&locks);
        let unlocks_clone = Arc::clone(&unlocks);
        let _ = controls.add_event_listener("change", move |_event| {
            let _ = changes_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("lock", move |_event| {
            let _ = locks_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("unlock", move |_event| {
            let _ = unlocks_clone.fetch_add(1, Ordering::SeqCst);
        });

        controls.lock(false);
        assert_eq!(locks.load(Ordering::SeqCst), 1);
        assert!(controls.has_listeners("lock"));

        let event = mouse_move(Vector3::new(100.0, 0.0, 0.0));
        controls.handle_event(&mut scene.world, &event);
        assert_eq!(changes.load(Ordering::SeqCst), 1);

        controls.unlock();
        assert_eq!(unlocks.load(Ordering::SeqCst), 1);

        controls.dispose();
        assert!(!controls.has_listeners("change"));
        assert!(!controls.is_connected());
    }

    #[test]
    fn pointer_lock_update_is_noop() {
        let (mut scene, camera) = scene_with_camera(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            PointerLockControls::new_with_world(camera, Some(element()), &mut scene.world);
        assert!(!controls.update(&mut scene.world, 1.0 / 60.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
    }

    #[test]
    fn pointer_lock_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PointerLockControls>();
    }
}
