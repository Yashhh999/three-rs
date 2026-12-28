//! [`TrackballControls`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/controls/TrackballControls.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/controls/TrackballControls.js).
//!
//! # What it is
//!
//! Trackball controls are similar to [`crate::OrbitControls`] but **do not**
//! maintain a constant camera `up` vector: orbiting over the "north" and
//! "south" poles does not flip the camera to stay right-side up. Rotation is
//! therefore a free axis-angle rotation of the eye vector *and* of `object.up`.
//!
//! # Input-agnostic design
//!
//! As with [`crate::OrbitControls`], the caller translates browser events into
//! [`crate::InputEvent`]s and feeds them to [`TrackballControls::handle_event`],
//! then calls [`TrackballControls::update`] once per frame. The `delta`
//! argument of `update` is accepted for API symmetry with the other controls
//! but is unused: upstream `TrackballControls.update()` takes no time step.
//!
//! # Upstream quirks preserved
//!
//! * `_getMouseOnCircle` divides the **y** component by `screen.width`
//!   (intentional in the JavaScript source).
//! * `_panCamera`'s orthographic `scale_y` divides by
//!   `domElement.clientWidth` (not `clientHeight`).
//! * `onKeyUp` re-adds the `keydown` listener and `onKeyDown` removes it
//!   (DOM no-ops here, but the state machine is preserved).
//! * `_checkDistances` runs when `!noZoom || !noPan` (not `&&`).
//! * `staticMoving` / `dynamicDampingFactor` implement the inertia model:
//!   `_lastAngle *= sqrt(1 - dynamicDampingFactor)`.

// 1:1 translation of the JavaScript source: see `orbit_controls.rs` for the
// `float_cmp` / `manual_midpoint` rationale.
#![allow(clippy::float_cmp, clippy::manual_midpoint)]

use std::f32::consts::PI;

use three_core::{Camera, CameraHandle, Event, EventDispatcher, ListenerId, ObjectHandle, World};
use three_math::{Quaternion, Vector2, Vector3, clamp};

use crate::orbit_controls::{
    ControlState, DomElement, DomRect, InputEvent, InputKind, MouseAction, MouseButtons,
    look_at_world,
};

/// Upstream `_EPS = 0.000001`.
const EPS: f32 = 1e-6;

/// Indices into [`TrackballControls::keys`] (upstream `_STATE.ROTATE` /
/// `_STATE.ZOOM` / `_STATE.PAN`).
const KEY_ROTATE: usize = 0;
const KEY_ZOOM: usize = 1;
const KEY_PAN: usize = 2;

/// A tracked pointer (upstream stores the whole pointer event object in
/// `_pointers`).
#[derive(Clone, Copy, Debug)]
struct PointerRecord {
    /// DOM `pointerId`.
    pointer_id: i32,
    /// `true` when DOM `pointerType === 'touch'`.
    is_touch: bool,
    /// DOM `pageX` / `pageY`.
    page: Vector2,
}

/// Trackball controls: free-rotation orbit controls without a fixed up vector.
///
/// ```ignore
/// let mut controls = TrackballControls::new_with_world(camera, Some(element), &mut world);
/// controls.no_rotate = false;
/// controls.staticMoving = true;
///
/// loop {
///     // feed InputEvents ...
///     if controls.update(&mut world, delta) { /* camera changed */ }
/// }
/// ```
#[derive(Debug)]
pub struct TrackballControls {
    /// The camera managed by the controls (upstream `this.object`).
    pub camera: CameraHandle,
    /// Whether the controls respond to input (upstream `enabled`).
    pub enabled: bool,
    /// The screen rectangle in document pixels (upstream `screen`).
    ///
    /// Updated by [`TrackballControls::handle_resize`]; all zeros until then.
    pub screen: DomRect,
    /// The rotation speed. Default `1`.
    pub rotate_speed: f32,
    /// The zoom speed. Default `1.2`.
    pub zoom_speed: f32,
    /// The pan speed. Default `0.3`.
    pub pan_speed: f32,
    /// The roll speed used for multi-touch roll. Default `1`.
    pub roll_speed: f32,
    /// Whether rotation is disabled. Default `false`.
    pub no_rotate: bool,
    /// Whether zooming is disabled. Default `false`.
    pub no_zoom: bool,
    /// Whether panning is disabled. Default `false`.
    pub no_pan: bool,
    /// Whether a two-finger twist rolls the camera around its view axis.
    /// Default `false`.
    pub multi_touch_roll: bool,
    /// Whether damping is disabled. Default `false`.
    pub static_moving: bool,
    /// The damping intensity (only when `static_moving` is `false`).
    /// Default `0.2`.
    pub dynamic_damping_factor: f32,
    /// How far you can dolly in (perspective camera only). Default `0`.
    pub min_distance: f32,
    /// How far you can dolly out (perspective camera only). Default `Infinity`.
    pub max_distance: f32,
    /// How far you can zoom in (orthographic camera only). Default `0`.
    pub min_zoom: f32,
    /// How far you can zoom out (orthographic camera only). Default `Infinity`.
    pub max_zoom: f32,
    /// The key codes `[rotate, zoom, pan]` (upstream `keys`).
    /// Default `["KeyA", "KeyS", "KeyD"]`.
    pub keys: [String; 3],
    /// The mouse-button map (upstream `mouseButtons`).
    pub mouse_buttons: MouseButtons,
    /// The focus point of the controls (upstream `target`).
    pub target: Vector3,
    /// The current interaction state (upstream `state`).
    pub state: ControlState,
    /// The keyboard-modifier interaction state (upstream `keyState`).
    pub key_state: ControlState,
    /// The connected element, or `None` when disconnected.
    dom_element: Option<DomElement>,
    /// Upstream `_lastPosition`.
    last_position: Vector3,
    /// Upstream `_lastUp`.
    last_up: Vector3,
    /// Upstream `_lastZoom`.
    last_zoom: f32,
    /// Upstream `_touchZoomDistanceStart`.
    touch_zoom_distance_start: f32,
    /// Upstream `_touchZoomDistanceEnd`.
    touch_zoom_distance_end: f32,
    /// Upstream `_touchRollAngle`.
    touch_roll_angle: f32,
    /// Upstream `_touchRollPointerIds` (the `"id,id"` gesture key).
    touch_roll_pointer_ids: String,
    /// Upstream `_lastAngle`.
    last_angle: f32,
    /// Upstream `_lastRollAngle`.
    last_roll_angle: f32,
    /// Upstream `_eye` (camera position minus target).
    eye: Vector3,
    /// Upstream `_movePrev`.
    move_prev: Vector2,
    /// Upstream `_moveCurr`.
    move_curr: Vector2,
    /// Upstream `_lastAxis`.
    last_axis: Vector3,
    /// Upstream `_zoomStart`.
    zoom_start: Vector2,
    /// Upstream `_zoomEnd`.
    zoom_end: Vector2,
    /// Upstream `_panStart`.
    pan_start: Vector2,
    /// Upstream `_panEnd`.
    pan_end: Vector2,
    /// Upstream `_pointers`.
    pointers: Vec<PointerRecord>,
    /// Upstream `_pointerPositions`.
    pointer_positions: Vec<(i32, Vector2)>,
    /// Saved target (upstream `_target0`).
    target0: Vector3,
    /// Saved camera position (upstream `_position0`).
    position0: Vector3,
    /// Saved camera up (upstream `_up0`).
    up0: Vector3,
    /// Saved camera zoom (upstream `_zoom0`).
    zoom0: f32,
    /// Upstream `EventDispatcher`.
    dispatcher: EventDispatcher,
}

impl TrackballControls {
    /// Constructs controls for `camera` with an optional connected element.
    ///
    /// The saved state (`target0` / `position0` / `up0` / `zoom0`) is left at
    /// its default because the camera cannot be read without a [`World`]. Use
    /// [`TrackballControls::new_with_world`] to snapshot it.
    #[must_use]
    pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self {
        Self {
            camera,
            enabled: true,
            screen: DomRect::new(0.0, 0.0, 0.0, 0.0),
            rotate_speed: 1.0,
            zoom_speed: 1.2,
            pan_speed: 0.3,
            roll_speed: 1.0,
            no_rotate: false,
            no_zoom: false,
            no_pan: false,
            multi_touch_roll: false,
            static_moving: false,
            dynamic_damping_factor: 0.2,
            min_distance: 0.0,
            max_distance: f32::INFINITY,
            min_zoom: 0.0,
            max_zoom: f32::INFINITY,
            keys: Self::default_keys(),
            mouse_buttons: MouseButtons::orbit(),
            target: Vector3::ZERO,
            state: ControlState::None,
            key_state: ControlState::None,
            dom_element,
            last_position: Vector3::ZERO,
            last_up: Vector3::ZERO,
            last_zoom: 1.0,
            touch_zoom_distance_start: 0.0,
            touch_zoom_distance_end: 0.0,
            touch_roll_angle: 0.0,
            touch_roll_pointer_ids: String::new(),
            last_angle: 0.0,
            last_roll_angle: 0.0,
            eye: Vector3::ZERO,
            move_prev: Vector2::ZERO,
            move_curr: Vector2::ZERO,
            last_axis: Vector3::ZERO,
            zoom_start: Vector2::ZERO,
            zoom_end: Vector2::ZERO,
            pan_start: Vector2::ZERO,
            pan_end: Vector2::ZERO,
            pointers: Vec::new(),
            pointer_positions: Vec::new(),
            target0: Vector3::ZERO,
            position0: Vector3::ZERO,
            up0: Vector3::UNIT_Y,
            zoom0: 1.0,
            dispatcher: EventDispatcher::new(),
        }
    }

    /// Constructs controls for `camera`, snapshots the camera transform into
    /// the saved state and runs the upstream constructor's trailing
    /// `this.update()`.
    #[must_use]
    pub fn new_with_world(
        camera: CameraHandle,
        dom_element: Option<DomElement>,
        world: &mut World,
    ) -> Self {
        let mut controls = Self::new(camera, dom_element);
        if controls.dom_element.is_some() {
            controls.handle_resize();
        }
        controls.save_state(world);
        let _ = controls.update_internal(world);
        controls
    }

    /// The upstream default key map: `["KeyA", "KeyS", "KeyD"]`.
    fn default_keys() -> [String; 3] {
        ["KeyA".to_string(), "KeyS".to_string(), "KeyD".to_string()]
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

    /// Connects the controls to `dom_element` and refreshes
    /// [`TrackballControls::screen`] (upstream `connect` + `handleResize`).
    pub fn connect(&mut self, dom_element: DomElement) {
        self.dom_element = Some(dom_element);
        self.handle_resize();
    }

    /// Disconnects the controls (upstream `disconnect`).
    pub fn disconnect(&mut self) {
        self.dom_element = None;
        self.pointers.clear();
        self.pointer_positions.clear();
    }

    /// Releases all resources (upstream `dispose`).
    pub fn dispose(&mut self) {
        self.disconnect();
        self.dispatcher.clear();
    }

    /// Recomputes [`TrackballControls::screen`] from the connected element
    /// (upstream `handleResize`). Must be called after a window resize.
    ///
    /// In a DOM-free build the element metrics are supplied by the caller.
    pub fn handle_resize(&mut self) {
        let Some(element) = self.dom_element else {
            return;
        };
        let rect = element.rect;
        self.screen = DomRect::new(
            rect.left + element.page_x_offset - element.document_client_left,
            rect.top + element.page_y_offset - element.document_client_top,
            rect.width,
            rect.height,
        );
    }

    /// Saves the current state (upstream `saveState`).
    pub fn save_state(&mut self, world: &World) {
        self.target0 = self.target;
        let object_handle: ObjectHandle = self.camera.into();
        if let Some(object) = world.object(object_handle) {
            self.position0 = object.position;
            self.up0 = object.up;
        }
        if let Some(camera) = world.camera(self.camera) {
            self.zoom0 = camera.zoom;
        }
    }

    /// Resets the controls to the state from the last
    /// [`TrackballControls::save_state`] (upstream `reset`).
    pub fn reset(&mut self, world: &mut World) {
        self.state = ControlState::None;
        self.key_state = ControlState::None;

        self.target = self.target0;
        let object_handle: ObjectHandle = self.camera.into();
        if let Some(object) = world.object_mut(object_handle) {
            object.position = self.position0;
            object.up = self.up0;
        }
        if let Some(camera) = world.camera_mut(self.camera) {
            camera.zoom = self.zoom0;
            camera.update_projection_matrix();
        }

        self.eye = {
            let Some(object) = world.object(object_handle) else {
                return;
            };
            object.position.sub(&self.target)
        };

        look_at_world(world, object_handle, self.target);

        self.dispatch_event_by_type("change");

        if let Some(object) = world.object(object_handle) {
            self.last_position = object.position;
            self.last_up = object.up;
        }
        self.last_zoom = {
            world
                .camera(self.camera)
                .map_or(self.last_zoom, |camera| camera.zoom)
        };
    }

    /// Advances the controls and returns `true` when the camera changed.
    ///
    /// `delta` is accepted for API symmetry with the other controls and is
    /// unused: upstream `TrackballControls.update()` takes no time step.
    pub fn update(&mut self, world: &mut World, delta: f32) -> bool {
        let _ = delta;
        self.update_internal(world)
    }

    /// Feeds one translated input event to the controls.
    ///
    /// Unlike [`crate::OrbitControls::handle_event`], the upstream Trackball
    /// handlers do **not** call `update()`; the caller drives it once per frame.
    pub fn handle_event(&mut self, event: &InputEvent) {
        match event.kind {
            InputKind::PointerDown => self.on_pointer_down(event),
            InputKind::PointerMove => self.on_pointer_move(event),
            InputKind::PointerUp | InputKind::PointerCancel => self.on_pointer_up(event),
            InputKind::MouseDown => self.on_mouse_down(event),
            InputKind::MouseMove => self.on_mouse_move(event),
            InputKind::MouseUp => self.on_mouse_up(),
            InputKind::Wheel => self.on_mouse_wheel(event),
            InputKind::KeyDown => self.on_key_down(event),
            InputKind::KeyUp => self.on_key_up(),
            // `contextmenu` only calls `preventDefault()` upstream.
            InputKind::ContextMenu => {}
            InputKind::PointerLockChange | InputKind::PointerLockError | InputKind::None => {}
        }
    }

    /// Registers a listener for `event_type` (upstream `addEventListener`).
    ///
    /// Supported types: `"change"`, `"start"`, `"end"`.
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.dispatcher.add_event_listener(event_type, listener)
    }

    /// Removes a listener previously registered with
    /// [`TrackballControls::add_event_listener`].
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
    // update()
    // ------------------------------------------------------------------

    fn update_internal(&mut self, world: &mut World) -> bool {
        let object_handle: ObjectHandle = self.camera.into();

        let (mut position, mut up) = {
            let Some(object) = world.object(object_handle) else {
                return false;
            };
            (object.position, object.up)
        };
        let Some(camera) = world.camera(self.camera) else {
            return false;
        };
        let is_perspective = camera.is_perspective();
        let is_orthographic = camera.is_orthographic();
        let mut camera_state = *camera;

        self.eye = position.sub(&self.target);

        if !self.no_rotate {
            self.rotate_camera(&mut up);

            if self.multi_touch_roll {
                self.roll_camera(&mut up);
            }
        }

        if !self.no_zoom {
            self.zoom_camera(is_perspective, is_orthographic, &mut camera_state);
        }

        // Upstream `_panCamera()` runs after `_zoomCamera()` and reads the
        // (possibly just updated) `object.zoom` for the orthographic scale, so
        // hand it the live `camera_state` rather than the stale world camera.
        if !self.no_pan {
            self.pan_camera(&camera_state, &mut position, &up);
        }

        // Upstream calls `_checkDistances()` after `object.position` is
        // recomputed from the eye; it clamps the eye and recomputes the
        // position, so clamp before the write-back.
        if is_perspective {
            self.check_distances();
        }

        position = self.target.add(&self.eye);

        // Write the transform back so `look_at_world` sees an up-to-date
        // `matrix_world` (upstream `object.lookAt` calls `updateWorldMatrix`).
        if let Some(object) = world.object_mut(object_handle) {
            object.position = position;
            object.up = up;
            object.update_matrix();
        }

        let mut changed = false;
        if is_perspective {
            look_at_world(world, object_handle, self.target);

            let Some(object) = world.object(object_handle) else {
                return false;
            };
            let position_changed = self.last_position.distance_to_squared(&object.position) > EPS;
            let roll_changed = self.last_up.distance_to_squared(&object.up) > EPS;

            if position_changed || roll_changed {
                self.dispatch_event_by_type("change");
                self.last_position = object.position;
                self.last_up = object.up;
                changed = true;
            }
        } else if is_orthographic {
            look_at_world(world, object_handle, self.target);

            let Some(object) = world.object(object_handle) else {
                return false;
            };
            let position_changed = self.last_position.distance_to_squared(&object.position) > EPS;
            let roll_changed = self.last_up.distance_to_squared(&object.up) > EPS;
            let zoom_changed = self.last_zoom != camera_state.zoom;

            if position_changed || roll_changed || zoom_changed {
                self.dispatch_event_by_type("change");
                self.last_position = object.position;
                self.last_up = object.up;
                self.last_zoom = camera_state.zoom;
                changed = true;
            }
        } else {
            // WARNING: TrackballControls: Unsupported camera type.
        }

        if let Some(camera) = world.camera_mut(self.camera) {
            *camera = camera_state;
        }

        changed
    }

    /// Upstream `_panCamera`.
    ///
    /// `camera` is the live camera state *after* [`TrackballControls::zoom_camera`]
    /// has run, matching upstream's `_zoomCamera()` → `_panCamera()` order.
    fn pan_camera(&mut self, camera: &Camera, position: &mut Vector3, up: &Vector3) {
        let mut mouse_change = self.pan_end.sub(&self.pan_start);

        if mouse_change.length_sq() != 0.0 {
            if camera.is_orthographic() {
                let (left, right, top, bottom) =
                    camera.ortho_bounds().unwrap_or((-1.0, 1.0, 1.0, -1.0));
                let zoom = camera.zoom;
                let client_width = self.client_width();
                let scale_x = (right - left) / zoom / client_width;
                // Upstream quirk: `scale_y` also divides by `clientWidth`.
                let scale_y = (top - bottom) / zoom / client_width;

                mouse_change.x *= scale_x;
                mouse_change.y *= scale_y;
            }

            mouse_change = mouse_change.multiply_scalar(self.eye.length() * self.pan_speed);

            let mut pan = self.eye.cross(up).set_length(mouse_change.x);
            pan = pan.add(&up.set_length(mouse_change.y));

            *position = position.add(&pan);
            self.target = self.target.add(&pan);

            if self.static_moving {
                self.pan_start = self.pan_end;
            } else {
                let delta = self.pan_end.sub(&self.pan_start);
                self.pan_start = self
                    .pan_start
                    .add(&delta.multiply_scalar(self.dynamic_damping_factor));
            }
        }
    }

    /// Upstream `_rotateCamera`.
    fn rotate_camera(&mut self, up: &mut Vector3) {
        let mut move_direction = Vector3::new(
            self.move_curr.x - self.move_prev.x,
            self.move_curr.y - self.move_prev.y,
            0.0,
        );
        let mut angle = move_direction.length();

        if angle != 0.0 {
            let eye_direction = self.eye.normalize();
            let mut object_up_direction = up.normalize();
            let mut object_sideways_direction =
                object_up_direction.cross(&eye_direction).normalize();

            object_up_direction =
                object_up_direction.set_length(self.move_curr.y - self.move_prev.y);
            object_sideways_direction =
                object_sideways_direction.set_length(self.move_curr.x - self.move_prev.x);

            move_direction = object_up_direction.add(&object_sideways_direction);

            let axis = move_direction.cross(&self.eye).normalize();

            angle *= self.rotate_speed;
            let mut quaternion = Quaternion::identity();
            quaternion.set_from_axis_angle(&axis, angle);

            self.eye = self.eye.apply_quaternion(&quaternion);
            *up = up.apply_quaternion(&quaternion);

            self.last_axis = axis;
            self.last_angle = angle;
        } else if !self.static_moving && self.last_angle != 0.0 {
            self.last_angle *= (1.0 - self.dynamic_damping_factor).sqrt();
            let mut quaternion = Quaternion::identity();
            quaternion.set_from_axis_angle(&self.last_axis, self.last_angle);

            self.eye = self.eye.apply_quaternion(&quaternion);
            *up = up.apply_quaternion(&quaternion);
        }

        self.move_prev = self.move_curr;
    }

    /// Upstream `_rollCamera`.
    fn roll_camera(&mut self, up: &mut Vector3) {
        let angle = self.get_touch_roll_angle();

        if angle != 0.0 {
            self.last_roll_angle = angle * self.roll_speed;
        } else if !self.static_moving && self.last_roll_angle != 0.0 {
            self.last_roll_angle *= (1.0 - self.dynamic_damping_factor).sqrt();
        } else {
            return;
        }

        let eye_direction = self.eye.normalize();
        let mut quaternion = Quaternion::identity();
        quaternion.set_from_axis_angle(&eye_direction, self.last_roll_angle);

        *up = up.apply_quaternion(&quaternion);
    }

    /// Upstream `_getTouchRollAngle`.
    fn get_touch_roll_angle(&mut self) -> f32 {
        if self.pointers.len() < 2 {
            self.touch_roll_pointer_ids = String::new();
            return 0.0;
        }
        let first = self.pointers[0];
        let second = self.pointers[1];

        if !first.is_touch || !second.is_touch {
            self.touch_roll_pointer_ids = String::new();
            return 0.0;
        }

        let pointer_ids = format!("{},{}", first.pointer_id, second.pointer_id);

        let position_first = self
            .pointer_position(first.pointer_id)
            .unwrap_or(Vector2::ZERO);
        let position_second = self
            .pointer_position(second.pointer_id)
            .unwrap_or(Vector2::ZERO);

        let roll_angle =
            (position_second.y - position_first.y).atan2(position_second.x - position_first.x);

        // fingers changed or new gesture started
        if pointer_ids != self.touch_roll_pointer_ids {
            self.touch_roll_pointer_ids = pointer_ids;
            self.touch_roll_angle = roll_angle;
            return 0.0;
        }

        let mut angle = roll_angle - self.touch_roll_angle;
        self.touch_roll_angle = roll_angle;

        if angle > PI {
            angle -= 2.0 * PI;
        } else if angle < -PI {
            angle += 2.0 * PI;
        }

        angle
    }

    /// Upstream `_zoomCamera`.
    fn zoom_camera(
        &mut self,
        is_perspective: bool,
        is_orthographic: bool,
        camera_state: &mut Camera,
    ) {
        let factor;
        if self.state == ControlState::TouchZoomPan {
            factor = self.touch_zoom_distance_start / self.touch_zoom_distance_end;
            self.touch_zoom_distance_start = self.touch_zoom_distance_end;

            if is_perspective {
                self.eye = self.eye.multiply_scalar(factor);
            } else if is_orthographic {
                camera_state.zoom = clamp(camera_state.zoom / factor, self.min_zoom, self.max_zoom);

                if self.last_zoom != camera_state.zoom {
                    camera_state.update_projection_matrix();
                }
            } else {
                // WARNING: TrackballControls: Unsupported camera type
            }
        } else {
            factor = 1.0 + (self.zoom_end.y - self.zoom_start.y) * self.zoom_speed;

            if factor != 1.0 && factor > 0.0 {
                if is_perspective {
                    self.eye = self.eye.multiply_scalar(factor);
                } else if is_orthographic {
                    camera_state.zoom =
                        clamp(camera_state.zoom / factor, self.min_zoom, self.max_zoom);

                    if self.last_zoom != camera_state.zoom {
                        camera_state.update_projection_matrix();
                    }
                } else {
                    // WARNING: TrackballControls: Unsupported camera type
                }
            }

            if self.static_moving {
                self.zoom_start = self.zoom_end;
            } else {
                self.zoom_start.y +=
                    (self.zoom_end.y - self.zoom_start.y) * self.dynamic_damping_factor;
            }
        }
    }

    /// Upstream `_checkDistances`.
    fn check_distances(&mut self) {
        if !self.no_zoom || !self.no_pan {
            if self.eye.length_sq() > self.max_distance * self.max_distance {
                self.eye = self.eye.set_length(self.max_distance);
                self.zoom_start = self.zoom_end;
            }

            if self.eye.length_sq() < self.min_distance * self.min_distance {
                self.eye = self.eye.set_length(self.min_distance);
                self.zoom_start = self.zoom_end;
            }
        }
    }

    /// Upstream `_getMouseOnScreen`.
    fn get_mouse_on_screen(&self, page_x: f32, page_y: f32) -> Vector2 {
        Vector2::new(
            (page_x - self.screen.left) / self.screen.width,
            (page_y - self.screen.top) / self.screen.height,
        )
    }

    /// Upstream `_getMouseOnCircle`.
    ///
    /// The y component intentionally divides by `screen.width` (upstream
    /// quirk).
    fn get_mouse_on_circle(&self, page_x: f32, page_y: f32) -> Vector2 {
        Vector2::new(
            (page_x - self.screen.width * 0.5 - self.screen.left) / (self.screen.width * 0.5),
            (self.screen.height + 2.0 * (self.screen.top - page_y)) / self.screen.width,
        )
    }

    /// Upstream `_addPointer`.
    fn add_pointer(&mut self, event: &InputEvent) {
        self.pointers.push(PointerRecord {
            pointer_id: event.pointer_id,
            is_touch: event.is_touch,
            page: event.page,
        });
    }

    /// Upstream `_removePointer`.
    fn remove_pointer(&mut self, event: &InputEvent) {
        self.pointer_positions
            .retain(|(id, _)| *id != event.pointer_id);
        if let Some(index) = self
            .pointers
            .iter()
            .position(|pointer| pointer.pointer_id == event.pointer_id)
        {
            self.pointers.remove(index);
        }
    }

    /// Upstream `_trackPointer`.
    fn track_pointer(&mut self, event: &InputEvent) {
        if let Some(entry) = self
            .pointer_positions
            .iter_mut()
            .find(|(id, _)| *id == event.pointer_id)
        {
            entry.1 = event.page;
        } else {
            self.pointer_positions.push((event.pointer_id, event.page));
        }
    }

    /// Upstream `_getSecondPointerPosition`.
    fn get_second_pointer_position(&self, event: &InputEvent) -> Vector2 {
        let Some(first) = self.pointers.first() else {
            return Vector2::ZERO;
        };
        let pointer_id = if event.pointer_id == first.pointer_id {
            self.pointers
                .get(1)
                .map_or(first.pointer_id, |pointer| pointer.pointer_id)
        } else {
            first.pointer_id
        };
        self.pointer_position(pointer_id).unwrap_or(Vector2::ZERO)
    }

    fn pointer_position(&self, pointer_id: i32) -> Option<Vector2> {
        self.pointer_positions
            .iter()
            .find(|(id, _)| *id == pointer_id)
            .map(|(_, position)| *position)
    }

    fn client_width(&self) -> f32 {
        self.dom_element.map_or(1.0, |element| element.client_width)
    }

    // ------------------------------------------------------------------
    // Event handlers
    // ------------------------------------------------------------------

    fn on_pointer_down(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        // setPointerCapture + document-level listeners are DOM concerns.

        self.add_pointer(event);

        if event.is_touch {
            self.on_touch_start(event);
        } else {
            self.on_mouse_down(event);
        }
    }

    fn on_pointer_move(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if event.is_touch {
            self.on_touch_move(event);
        } else {
            self.on_mouse_move(event);
        }
    }

    fn on_pointer_up(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if event.is_touch {
            self.on_touch_end(event);
        } else {
            self.on_mouse_up();
        }

        self.remove_pointer(event);

        // releasePointerCapture + listener removal are DOM concerns.
    }

    fn on_key_up(&mut self) {
        if !self.enabled {
            return;
        }

        self.key_state = ControlState::None;

        // Upstream re-adds the window `keydown` listener here (DOM no-op).
    }

    fn on_key_down(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        // Upstream removes the window `keydown` listener here (DOM no-op).

        if self.key_state == ControlState::None {
            if event.code == self.keys[KEY_ROTATE] && !self.no_rotate {
                self.key_state = ControlState::Rotate;
            } else if event.code == self.keys[KEY_ZOOM] && !self.no_zoom {
                self.key_state = ControlState::Zoom;
            } else if event.code == self.keys[KEY_PAN] && !self.no_pan {
                self.key_state = ControlState::Pan;
            }
        }
    }

    fn on_mouse_down(&mut self, event: &InputEvent) {
        let mouse_action = match event.button {
            0 => self.mouse_buttons.left,
            1 => self.mouse_buttons.middle,
            2 => self.mouse_buttons.right,
            _ => None,
        };

        match mouse_action {
            Some(MouseAction::Dolly) => {
                self.state = ControlState::Zoom;
            }
            Some(MouseAction::Rotate) => {
                self.state = ControlState::Rotate;
            }
            Some(MouseAction::Pan) => {
                self.state = ControlState::Pan;
            }
            Some(MouseAction::None) | None => {
                self.state = ControlState::None;
            }
        }

        let state = if self.key_state == ControlState::None {
            self.state
        } else {
            self.key_state
        };

        if state == ControlState::Rotate && !self.no_rotate {
            let mouse = self.get_mouse_on_circle(event.page.x, event.page.y);
            self.move_curr = mouse;
            self.move_prev = mouse;
        } else if state == ControlState::Zoom && !self.no_zoom {
            let mouse = self.get_mouse_on_screen(event.page.x, event.page.y);
            self.zoom_start = mouse;
            self.zoom_end = mouse;
        } else if state == ControlState::Pan && !self.no_pan {
            let mouse = self.get_mouse_on_screen(event.page.x, event.page.y);
            self.pan_start = mouse;
            self.pan_end = mouse;
        }

        self.dispatch_event_by_type("start");
    }

    fn on_mouse_move(&mut self, event: &InputEvent) {
        let state = if self.key_state == ControlState::None {
            self.state
        } else {
            self.key_state
        };

        if state == ControlState::Rotate && !self.no_rotate {
            self.move_curr = self.get_mouse_on_circle(event.page.x, event.page.y);
        } else if state == ControlState::Zoom && !self.no_zoom {
            self.zoom_end = self.get_mouse_on_screen(event.page.x, event.page.y);
        } else if state == ControlState::Pan && !self.no_pan {
            self.pan_end = self.get_mouse_on_screen(event.page.x, event.page.y);
        }
    }

    fn on_mouse_up(&mut self) {
        self.state = ControlState::None;
        self.dispatch_event_by_type("end");
    }

    fn on_mouse_wheel(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if self.no_zoom {
            return;
        }

        // event.preventDefault() is a DOM concern.

        match event.delta_mode {
            2 => {
                // Zoom in pages
                self.zoom_start.y -= event.delta_y * 0.025;
            }
            1 => {
                // Zoom in lines
                self.zoom_start.y -= event.delta_y * 0.01;
            }
            _ => {
                // undefined, 0, assume pixels
                self.zoom_start.y -= event.delta_y * 0.00025;
            }
        }

        self.dispatch_event_by_type("start");
        self.dispatch_event_by_type("end");
    }

    fn on_touch_start(&mut self, event: &InputEvent) {
        self.track_pointer(event);

        match self.pointers.len() {
            1 => {
                self.state = ControlState::TouchRotate;
                let mouse =
                    self.get_mouse_on_circle(self.pointers[0].page.x, self.pointers[0].page.y);
                self.move_curr = mouse;
                self.move_prev = mouse;
            }
            _ => {
                // 2 or more
                self.state = ControlState::TouchZoomPan;
                let position = self.get_second_pointer_position(event);

                let dx = event.page.x - position.x;
                let dy = event.page.y - position.y;
                self.touch_zoom_distance_end = (dx * dx + dy * dy).sqrt();
                self.touch_zoom_distance_start = self.touch_zoom_distance_end;

                let x = (event.page.x + position.x) / 2.0;
                let y = (event.page.y + position.y) / 2.0;
                let mouse = self.get_mouse_on_screen(x, y);
                self.pan_start = mouse;
                self.pan_end = mouse;
            }
        }

        self.dispatch_event_by_type("start");
    }

    fn on_touch_move(&mut self, event: &InputEvent) {
        self.track_pointer(event);

        match self.pointers.len() {
            1 => {
                self.move_curr = self.get_mouse_on_circle(event.page.x, event.page.y);
            }
            _ => {
                // 2 or more
                let position = self.get_second_pointer_position(event);

                let dx = event.page.x - position.x;
                let dy = event.page.y - position.y;
                self.touch_zoom_distance_end = (dx * dx + dy * dy).sqrt();

                let x = (event.page.x + position.x) / 2.0;
                let y = (event.page.y + position.y) / 2.0;
                self.pan_end = self.get_mouse_on_screen(x, y);
            }
        }
    }

    fn on_touch_end(&mut self, event: &InputEvent) {
        match self.pointers.len() {
            0 => {
                self.state = ControlState::None;
            }
            1 => {
                self.state = ControlState::TouchRotate;
                let mouse = self.get_mouse_on_circle(event.page.x, event.page.y);
                self.move_curr = mouse;
                self.move_prev = mouse;
            }
            2 => {
                self.state = ControlState::TouchZoomPan;

                for pointer in &self.pointers {
                    if pointer.pointer_id != event.pointer_id {
                        let position = self
                            .pointer_position(pointer.pointer_id)
                            .unwrap_or(Vector2::ZERO);
                        let mouse = self.get_mouse_on_circle(position.x, position.y);
                        self.move_curr = mouse;
                        self.move_prev = mouse;
                        break;
                    }
                }
            }
            _ => {}
        }

        self.dispatch_event_by_type("end");
    }

    fn dispatch_event_by_type(&mut self, event_type: &str) {
        let mut event = Event::new(event_type);
        self.dispatcher.dispatch_event(&mut event);
    }
}

impl Default for TrackballControls {
    /// Returns [`TrackballControls::new`] with a null camera handle.
    fn default() -> Self {
        Self::new(CameraHandle::from_handle(three_core::Handle::NULL), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::{CameraKind, Scene};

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

    fn perspective_scene(position: Vector3) -> (Scene, CameraHandle) {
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

    fn camera_up(scene: &Scene, camera: CameraHandle) -> Vector3 {
        let object_handle: ObjectHandle = camera.into();
        scene
            .world
            .object(object_handle)
            .map_or(Vector3::UNIT_Y, |object| object.up)
    }

    fn element() -> DomElement {
        DomElement::new(100.0, 100.0)
    }

    #[test]
    fn trackball_construction_defaults() {
        let (scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let controls = TrackballControls::new(camera, None);

        assert_eq!(controls.camera, camera);
        assert!(controls.enabled);
        assert_eq!(controls.screen, DomRect::new(0.0, 0.0, 0.0, 0.0));
        assert_near(controls.rotate_speed, 1.0, 1e-6);
        assert_near(controls.zoom_speed, 1.2, 1e-6);
        assert_near(controls.pan_speed, 0.3, 1e-6);
        assert_near(controls.roll_speed, 1.0, 1e-6);
        assert!(!controls.no_rotate);
        assert!(!controls.no_zoom);
        assert!(!controls.no_pan);
        assert!(!controls.multi_touch_roll);
        assert!(!controls.static_moving);
        assert_near(controls.dynamic_damping_factor, 0.2, 1e-6);
        assert_eq!(controls.min_distance, 0.0);
        assert!(controls.max_distance.is_infinite());
        assert_eq!(controls.min_zoom, 0.0);
        assert!(controls.max_zoom.is_infinite());
        assert_eq!(
            controls.keys,
            ["KeyA".to_string(), "KeyS".to_string(), "KeyD".to_string()]
        );
        assert_eq!(controls.mouse_buttons, MouseButtons::orbit());
        assert_eq!(controls.target, Vector3::ZERO);
        assert_eq!(controls.state, ControlState::None);
        assert_eq!(controls.key_state, ControlState::None);
        assert_eq!(controls.last_zoom, 1.0);
        assert!(!controls.is_connected());
        let _ = scene;
    }

    #[test]
    fn trackball_default_and_debug() {
        let controls = TrackballControls::default();
        assert_eq!(
            controls.camera,
            CameraHandle::from_handle(three_core::Handle::NULL)
        );
        let debug = format!("{controls:?}");
        assert!(debug.contains("TrackballControls"));
    }

    #[test]
    fn trackball_update() {
        // Hard-coded parity: a camera at (0, 0, 10) looking at the origin is at
        // rest; update() must not move it and must report no change after the
        // constructor's trailing update().
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = TrackballControls::new_with_world(camera, None, &mut scene.world);

        assert!(!controls.update(&mut scene.world, 0.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
        assert_near(controls.eye.length(), 10.0, EPS_TEST);
    }

    #[test]
    fn trackball_mouse_rotate() {
        // Dragging 10px right on a 100x100 screen rotates the eye around +Y.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        assert_eq!(controls.state, ControlState::Rotate);

        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(60.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);

        assert!(controls.update(&mut scene.world, 0.0));
        let position = camera_position(&scene, camera);
        // The eye stays unit-length scaled by the original radius. Dragging
        // right orbits towards -X (rotation about -Y).
        assert_near(position.length(), 10.0, 1e-3);
        assert!(position.x < 0.0);
    }

    #[test]
    fn trackball_mouse_zoom() {
        // Wheel deltaY = -100 (pixel mode) -> zoomStart.y += 100*0.00025 = 0.025
        // -> factor = 1 + (0 - 0.025)*1.2 = 0.97 -> eye *= 0.97 (zoom in).
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&wheel);
        assert!(controls.update(&mut scene.world, 0.0));

        assert_near(controls.eye.length(), 10.0 * 0.97, 1e-3);
        assert_near(camera_position(&scene, camera).length(), 10.0 * 0.97, 1e-3);
    }

    #[test]
    fn trackball_mouse_zoom_line_and_page_modes() {
        // Line mode: deltaY * 0.01 -> factor = 1 - 0.012 = 0.988.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        let lines = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 1);
        controls.handle_event(&lines);
        assert!(controls.update(&mut scene.world, 0.0));
        assert_near(controls.eye.length(), 10.0 * (1.0 - 0.01 * 1.2), 1e-3);

        // Page mode: deltaY * 0.025 -> factor = 1 - 0.03 = 0.97.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        let pages = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 2);
        controls.handle_event(&pages);
        assert!(controls.update(&mut scene.world, 0.0));
        assert_near(controls.eye.length(), 10.0 * (1.0 - 0.025 * 1.2), 1e-3);
    }

    #[test]
    fn trackball_mouse_pan() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            button: 2,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        assert_eq!(controls.state, ControlState::Pan);

        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            button: 2,
            page: Vector2::new(60.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);
        assert!(controls.update(&mut scene.world, 0.0));

        // panSpeed = 0.3, eye length 10, mouse change 0.1 -> 0.3 world units.
        assert!(controls.target.x < 0.0);
        assert_near(controls.target.x, -0.3, 1e-3);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(-0.3, 0.0, 10.0),
            1e-3,
        );
    }

    #[test]
    fn trackball_key_mods() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        // KeyA -> rotate, KeyS -> zoom, KeyD -> pan.
        let key_a = InputEvent::key(InputKind::KeyDown, "KeyA");
        controls.handle_event(&key_a);
        assert_eq!(controls.key_state, ControlState::Rotate);
        let key_up = InputEvent::key(InputKind::KeyUp, "KeyA");
        controls.handle_event(&key_up);
        assert_eq!(controls.key_state, ControlState::None);

        let key_s = InputEvent::key(InputKind::KeyDown, "KeyS");
        controls.handle_event(&key_s);
        assert_eq!(controls.key_state, ControlState::Zoom);
        controls.handle_event(&InputEvent::key(InputKind::KeyUp, "KeyS"));

        let key_d = InputEvent::key(InputKind::KeyDown, "KeyD");
        controls.handle_event(&key_d);
        assert_eq!(controls.key_state, ControlState::Pan);
        controls.handle_event(&InputEvent::key(InputKind::KeyUp, "KeyD"));

        // Unknown keys leave the state untouched.
        controls.handle_event(&InputEvent::key(InputKind::KeyDown, "KeyX"));
        assert_eq!(controls.key_state, ControlState::None);

        // A second keydown while a key state is active is ignored.
        controls.handle_event(&InputEvent::key(InputKind::KeyDown, "KeyA"));
        controls.handle_event(&InputEvent::key(InputKind::KeyDown, "KeyS"));
        assert_eq!(controls.key_state, ControlState::Rotate);
        controls.handle_event(&InputEvent::key(InputKind::KeyUp, "KeyA"));
    }

    #[test]
    fn trackball_no_rotate_zoom_pan() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.no_rotate = true;
        controls.no_zoom = true;
        controls.no_pan = true;

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(60.0, 60.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);
        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&wheel);

        assert!(!controls.update(&mut scene.world, 0.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
    }

    #[test]
    fn trackball_static_moving_and_damping() {
        // staticMoving = true: the inertia terms are dropped.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.static_moving = true;

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(60.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);
        controls.handle_event(&InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        });
        assert!(controls.update(&mut scene.world, 0.0));
        let first = camera_position(&scene, camera);
        // A second update with no input is a no-op when staticMoving.
        assert!(!controls.update(&mut scene.world, 0.0));
        assert_vec3(camera_position(&scene, camera), first, EPS_TEST);

        // Damped: the residual angle keeps shrinking by sqrt(1 - 0.2).
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(60.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);
        controls.handle_event(&InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        });
        assert!(controls.update(&mut scene.world, 0.0));
        let first = camera_position(&scene, camera);
        assert!(controls.update(&mut scene.world, 0.0));
        let second = camera_position(&scene, camera);
        assert_ne!(second, first);
        assert_near(second.length(), 10.0, 1e-3);
    }

    #[test]
    fn trackball_min_max_distance() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = TrackballControls::new_with_world(camera, None, &mut scene.world);
        controls.max_distance = 8.0;
        let object_handle: ObjectHandle = camera.into();
        if let Some(object) = scene.world.object_mut(object_handle) {
            object.position = Vector3::new(0.0, 0.0, 20.0);
        }
        controls.update(&mut scene.world, 0.0);
        assert_near(controls.eye.length(), 8.0, EPS_TEST);
        assert_near(camera_position(&scene, camera).length(), 8.0, EPS_TEST);

        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = TrackballControls::new_with_world(camera, None, &mut scene.world);
        controls.min_distance = 5.0;
        let object_handle: ObjectHandle = camera.into();
        if let Some(object) = scene.world.object_mut(object_handle) {
            object.position = Vector3::new(0.0, 0.0, 1.0);
        }
        controls.update(&mut scene.world, 0.0);
        assert_near(controls.eye.length(), 5.0, EPS_TEST);
        assert_near(camera_position(&scene, camera).length(), 5.0, EPS_TEST);
    }

    #[test]
    fn trackball_orthographic_zoom() {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let object_handle: ObjectHandle = camera.into();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.kind = CameraKind::Orthographic {
                left: -1.0,
                right: 1.0,
                top: 1.0,
                bottom: -1.0,
            };
            cam.update_projection_matrix();
        }
        if let Some(object) = scene.world.object_mut(object_handle) {
            object.position = Vector3::new(0.0, 0.0, 10.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&wheel);
        assert!(controls.update(&mut scene.world, 0.0));

        let zoom = scene.world.camera(camera).map_or(1.0, |cam| cam.zoom);
        assert_near(zoom, 1.0 / 0.97, 1e-3);
    }

    #[test]
    fn trackball_orthographic_zoom_then_pan_uses_updated_zoom() {
        // Upstream `_zoomCamera()` runs before `_panCamera()`, so the
        // orthographic pan scale must use the *new* zoom. Two-finger touch:
        // spread 100 -> 200 px (factor 0.5, zoom 1 -> 2) while panning the
        // midpoint 50 -> 100 px. With zoom 2 the pan is half of what the stale
        // zoom 1 would produce.
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let object_handle: ObjectHandle = camera.into();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.kind = CameraKind::Orthographic {
                left: -1.0,
                right: 1.0,
                top: 1.0,
                bottom: -1.0,
            };
            cam.update_projection_matrix();
        }
        if let Some(object) = scene.world.object_mut(object_handle) {
            object.position = Vector3::new(0.0, 0.0, 10.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let first = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&first);
        let second =
            InputEvent::pointer(InputKind::PointerDown, 2, true, Vector2::new(100.0, 50.0));
        controls.handle_event(&second);
        let second_move =
            InputEvent::pointer(InputKind::PointerMove, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&second_move);

        assert!(controls.update(&mut scene.world, 0.0));

        // scale_x = (right - left) / zoom / clientWidth = 2 / 2 / 100 = 0.01
        // mouseChange.x = 0.5 * 0.01 * (eye.length() * panSpeed) = 0.015
        assert_near(controls.target.x, -0.015, 1e-4);
        let zoom = scene.world.camera(camera).map_or(1.0, |cam| cam.zoom);
        assert_near(zoom, 2.0, 1e-6);
    }

    #[test]
    fn trackball_touch_rotate_zoom_pan() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let first = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&first);
        assert_eq!(controls.state, ControlState::TouchRotate);

        let second =
            InputEvent::pointer(InputKind::PointerDown, 2, true, Vector2::new(100.0, 50.0));
        controls.handle_event(&second);
        assert_eq!(controls.state, ControlState::TouchZoomPan);

        // Spread to 200px: factor = 100/200 = 0.5 -> eye *= 0.5.
        let second_move =
            InputEvent::pointer(InputKind::PointerMove, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&second_move);
        assert!(controls.update(&mut scene.world, 0.0));
        assert_near(controls.eye.length(), 5.0, 1e-3);

        // Upstream quirk: `_onTouchEnd` runs before `_removePointer`, so it
        // still sees two pointers and keeps the two-finger state.
        let first_up = InputEvent::pointer(InputKind::PointerUp, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&first_up);
        assert_eq!(controls.state, ControlState::TouchZoomPan);
        let second_up =
            InputEvent::pointer(InputKind::PointerUp, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&second_up);
        assert_eq!(controls.state, ControlState::TouchRotate);
    }

    #[test]
    fn trackball_multi_touch_roll() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.multi_touch_roll = true;

        let first = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&first);
        let second =
            InputEvent::pointer(InputKind::PointerDown, 2, true, Vector2::new(100.0, 50.0));
        controls.handle_event(&second);

        // The first update registers the gesture (roll angle 0) and changes
        // nothing.
        assert!(!controls.update(&mut scene.world, 0.0));

        // Rotate the two-finger line by 90 degrees around its centre.
        let first_move =
            InputEvent::pointer(InputKind::PointerMove, 1, true, Vector2::new(50.0, 0.0));
        controls.handle_event(&first_move);
        let second_move =
            InputEvent::pointer(InputKind::PointerMove, 2, true, Vector2::new(50.0, 100.0));
        controls.handle_event(&second_move);

        assert!(controls.update(&mut scene.world, 0.0));
        let up = camera_up(&scene, camera);
        // The up vector rolled away from +Y.
        assert!(up.y < 1.0);
        assert_near(up.length(), 1.0, 1e-3);
    }

    #[test]
    fn trackball_save_state_reset() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = TrackballControls::new_with_world(camera, None, &mut scene.world);
        controls.target = Vector3::new(1.0, 2.0, 3.0);
        controls.save_state(&scene.world);

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(80.0, 80.0),
            ..InputEvent::default()
        };
        controls.handle_event(&movement);
        controls.handle_event(&InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        });
        controls.update(&mut scene.world, 0.0);
        assert_ne!(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0)
        );

        controls.reset(&mut scene.world);
        assert_near(controls.target.x, 1.0, EPS_TEST);
        assert_near(controls.target.y, 2.0, EPS_TEST);
        assert_near(controls.target.z, 3.0, EPS_TEST);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
        assert_eq!(controls.state, ControlState::None);
        assert_eq!(controls.key_state, ControlState::None);
    }

    #[test]
    fn trackball_handle_resize() {
        let (scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = TrackballControls::new(camera, None);
        assert_eq!(controls.screen, DomRect::new(0.0, 0.0, 0.0, 0.0));

        let element = DomElement::with_rect(
            640.0,
            480.0,
            DomRect::new(10.0, 20.0, 640.0, 480.0),
            5.0,
            6.0,
            1.0,
            2.0,
        );
        controls.connect(element);
        assert!(controls.is_connected());
        assert_eq!(
            controls.screen,
            DomRect::new(10.0 + 5.0 - 1.0, 20.0 + 6.0 - 2.0, 640.0, 480.0)
        );

        controls.disconnect();
        assert!(!controls.is_connected());
        let _ = scene;
    }

    #[test]
    fn trackball_disabled_controls_ignore_input() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.enabled = false;

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        assert_eq!(controls.state, ControlState::None);
        assert_eq!(controls.pointers.len(), 0);

        controls.handle_event(&InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0));
        assert!(!controls.update(&mut scene.world, 0.0));
    }

    #[test]
    fn trackball_events_dispatch() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls =
            TrackballControls::new_with_world(camera, Some(element()), &mut scene.world);

        let starts = Arc::new(AtomicUsize::new(0));
        let ends = Arc::new(AtomicUsize::new(0));
        let changes = Arc::new(AtomicUsize::new(0));
        let starts_clone = Arc::clone(&starts);
        let ends_clone = Arc::clone(&ends);
        let changes_clone = Arc::clone(&changes);
        let _ = controls.add_event_listener("start", move |_event| {
            let _ = starts_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("end", move |_event| {
            let _ = ends_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("change", move |_event| {
            let _ = changes_clone.fetch_add(1, Ordering::SeqCst);
        });

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            page: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&down);
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        controls.handle_event(&InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            page: Vector2::new(60.0, 50.0),
            ..InputEvent::default()
        });
        controls.handle_event(&InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        });
        assert_eq!(ends.load(Ordering::SeqCst), 1);
        assert!(controls.update(&mut scene.world, 0.0));
        assert_eq!(changes.load(Ordering::SeqCst), 1);

        assert!(controls.has_listeners("change"));
        controls.dispose();
        assert!(!controls.has_listeners("change"));
    }

    #[test]
    fn trackball_missing_camera_is_a_noop() {
        let mut scene = Scene::new();
        let camera = CameraHandle::from_handle(three_core::Handle::new(999, 0));
        let mut controls = TrackballControls::new(camera, None);
        assert!(!controls.update(&mut scene.world, 0.0));
        controls.handle_event(&InputEvent::wheel(Vector2::new(0.0, 0.0), -100.0, 0));
        controls.reset(&mut scene.world);
    }

    #[test]
    fn trackball_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TrackballControls>();
    }
}
