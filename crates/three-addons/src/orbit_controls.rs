//! [`OrbitControls`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/controls/OrbitControls.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/controls/OrbitControls.js).
//!
//! # Input-agnostic design
//!
//! Upstream controls are `EventDispatcher`s that attach DOM listeners to a
//! canvas element. `three-rs` has no DOM. Instead:
//!
//! 1. The caller translates window / pointer / keyboard events into
//!    [`InputEvent`] values (see [`InputKind`] for the event kinds).
//! 2. The caller feeds them to [`OrbitControls::handle_event`].
//! 3. The caller calls [`OrbitControls::update`] once per frame with the frame
//!    time in seconds.
//!
//! ```ignore
//! let mut controls = OrbitControls::new_with_world(camera, Some(element), &mut world);
//!
//! for event in window_events() {
//!     controls.handle_event(&mut world, &event);
//! }
//! if controls.update(&mut world, delta_seconds) {
//!     // camera moved — re-render
//! }
//! ```
//!
//! # World access
//!
//! The frozen contract (`CONTRACTS.md` §12) types the constructor as
//! `OrbitControls::new(camera: CameraHandle, dom_element: Option<DomElement>)`
//! and `update(&mut self, delta: f32) -> bool`. A controls instance must mutate
//! the camera, and `three-rs` forbids interior mutability in the scene graph
//! (`CONTRACTS.md` §0.1: *"Mutation is always explicit through `&mut World`"*).
//! The Rust translation therefore threads the arena through the mutating
//! methods:
//!
//! * [`OrbitControls::new`] keeps the frozen two-argument shape and defers
//!   reading the camera until the first [`OrbitControls::update`].
//! * [`OrbitControls::new_with_world`] additionally snapshots the camera
//!   transform, which is what upstream's constructor does for `position0` /
//!   `zoom0` / `target0`.
//! * [`OrbitControls::update`] is `update(&mut self, world: &mut World,
//!   delta: f32) -> bool` — the extra `&mut World` is the only deviation from
//!   the sketch, and it is forced by the no-`RefCell` rule.
//!
//! # Mathematical parity
//!
//! Every constant, branch and operation order is copied from the JavaScript
//! source: `_EPS = 1e-6`, `_TILT_LIMIT = cos(70°)`, the spherical-delta
//! accumulation used by damping, the azimuth wrap-around rule for
//! `minAzimuthAngle` / `maxAzimuthAngle`, `Math.max(min, Math.min(max, v))`
//! clamping (NaN-propagating, never panicking) and the
//! `min(camera displacement, camera rotation)^2 > EPS` change test.
//!
//! # Shared control vocabulary
//!
//! This module also hosts the types shared by every control in the crate:
//! [`ControlState`], [`InputKind`], [`InputEvent`], [`DomElement`],
//! [`MouseAction`], [`MouseButtons`], [`TouchAction`], [`TouchActions`] and
//! [`Keys`]. They are re-exported at the crate root by `lib.rs`.

// Lints that would fire on 1:1 translations of the JavaScript source:
// * `excessive_precision` — `_TILT_LIMIT` is a hard-coded f64 constant.
// * `float_cmp` — upstream uses `===` / `!==` on floats; we must not add an
//   epsilon the JavaScript does not have.
// * `manual_midpoint` — upstream uses `0.5 * (a + b)`, not `f32::midpoint`
//   (which differs for overflowing operands).
#![allow(
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint
)]

use std::f32::consts::PI;

use three_core::object3d::update_world_matrix as update_object_world_matrix;
use three_core::{CameraHandle, Event, EventDispatcher, ListenerId, ObjectHandle, World};
use three_math::{DEG2RAD, Matrix4, Plane, Quaternion, Ray, Spherical, Vector2, Vector3, clamp};

/// `2 * Math.PI` (upstream `_twoPI`).
const TWO_PI: f32 = std::f32::consts::TAU;

/// Upstream `_EPS = 0.000001`, the change-detection threshold.
const EPS: f32 = 1e-6;

/// Upstream `_TILT_LIMIT = Math.cos(70 * MathUtils.DEG2RAD)`.
///
/// Hard-coded because `f32::cos` is not a `const fn`; the value is
/// `0.3420201433256687` (the f64 result rounded to f32).
const TILT_LIMIT: f32 = 0.3420201433256687;

/// The interaction state of a controls instance.
///
/// This is the union of the numeric `_STATE` objects used by the upstream
/// controls, so that a single type can be shared (the frozen contract requires
/// one `ControlState`):
///
/// | variant | OrbitControls | TrackballControls |
/// | --- | --- | --- |
/// | [`ControlState::None`] | `NONE = -1` | `NONE = -1` |
/// | [`ControlState::Rotate`] | `ROTATE = 0` | `ROTATE = 0` |
/// | [`ControlState::Dolly`] | `DOLLY = 1` | — |
/// | [`ControlState::Pan`] | `PAN = 2` | `PAN = 2` |
/// | [`ControlState::TouchRotate`] | `TOUCH_ROTATE = 3` | `TOUCH_ROTATE = 3` |
/// | [`ControlState::TouchPan`] | `TOUCH_PAN = 4` | — |
/// | [`ControlState::TouchDollyPan`] | `TOUCH_DOLLY_PAN = 5` | — |
/// | [`ControlState::TouchDollyRotate`] | `TOUCH_DOLLY_ROTATE = 6` | — |
/// | [`ControlState::Zoom`] | — | `ZOOM = 1` |
/// | [`ControlState::TouchZoomPan`] | — | `TOUCH_ZOOM_PAN = 4` |
///
/// [`ControlState::Dolly`] and [`ControlState::Zoom`] describe the same
/// interaction (dolly / zoom); they are kept distinct so that a `match` can
/// tell which control produced the state.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum ControlState {
    /// No interaction in progress (upstream `_STATE.NONE = -1`).
    #[default]
    None = -1,
    /// Orbit / trackball rotation (upstream `_STATE.ROTATE = 0`).
    Rotate = 0,
    /// Perspective dolly (OrbitControls `_STATE.DOLLY = 1`).
    Dolly = 1,
    /// Pan (upstream `_STATE.PAN = 2`).
    Pan = 2,
    /// One-finger touch rotation (upstream `_STATE.TOUCH_ROTATE = 3`).
    TouchRotate = 3,
    /// One-finger touch pan (OrbitControls `_STATE.TOUCH_PAN = 4`).
    TouchPan = 4,
    /// Two-finger touch dolly + pan (OrbitControls `_STATE.TOUCH_DOLLY_PAN = 5`).
    TouchDollyPan = 5,
    /// Two-finger touch dolly + rotate (OrbitControls `_STATE.TOUCH_DOLLY_ROTATE = 6`).
    TouchDollyRotate = 6,
    /// TrackballControls `_STATE.ZOOM = 1` (the dolly interaction).
    Zoom = 7,
    /// TrackballControls `_STATE.TOUCH_ZOOM_PAN = 4`.
    TouchZoomPan = 8,
}

/// The kind of a translated DOM input event.
///
/// The list is the union of every event the four controls in this crate
/// consume. Events a control does not use are ignored by its
/// `handle_event` implementation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum InputKind {
    /// Not an input event (the [`InputEvent`] default).
    #[default]
    None,
    /// `pointerdown`.
    PointerDown,
    /// `pointermove`.
    PointerMove,
    /// `pointerup`.
    PointerUp,
    /// `pointercancel`.
    PointerCancel,
    /// `mousedown` (legacy mouse path).
    MouseDown,
    /// `mousemove` (legacy mouse path / pointer-lock relative motion).
    MouseMove,
    /// `mouseup` (legacy mouse path).
    MouseUp,
    /// `wheel`.
    Wheel,
    /// `keydown`.
    KeyDown,
    /// `keyup`.
    KeyUp,
    /// `contextmenu`.
    ContextMenu,
    /// `pointerlockchange` (payload in [`InputEvent::locked`]).
    PointerLockChange,
    /// `pointerlockerror`.
    PointerLockError,
}

/// A DOM-free translation of a browser input event.
///
/// Every field mirrors the identically named DOM `Event` property. Fields that
/// do not apply to [`InputEvent::kind`] are left at their default value. The
/// struct is `Clone` + `PartialEq` so tests can compare events directly.
///
/// ```
/// use three_addons::{InputEvent, InputKind};
/// use three_math::Vector2;
///
/// let wheel = InputEvent::wheel(Vector2::new(10.0, 20.0), -100.0, 0);
/// assert_eq!(wheel.kind, InputKind::Wheel);
/// assert_eq!(wheel.delta_y, -100.0);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputEvent {
    /// The event kind (DOM `type`).
    pub kind: InputKind,
    /// DOM `pointerId`. Zero for non-pointer events.
    pub pointer_id: i32,
    /// `true` when DOM `pointerType === 'touch'`.
    pub is_touch: bool,
    /// DOM `button` (`0` = left, `1` = middle, `2` = right, `-1` = none).
    pub button: i32,
    /// DOM `clientX` / `clientY` (CSS pixels relative to the viewport).
    pub client: Vector2,
    /// DOM `pageX` / `pageY` (pixels relative to the document).
    pub page: Vector2,
    /// DOM `movementX` / `movementY` (pointer-lock relative motion).
    pub movement: Vector2,
    /// DOM `deltaY` of a wheel event.
    pub delta_y: f32,
    /// DOM `deltaMode` of a wheel event: `0` = pixel, `1` = line, `2` = page.
    pub delta_mode: u8,
    /// DOM `code` of a keyboard event (e.g. `"KeyW"`, `"ArrowLeft"`).
    pub code: String,
    /// DOM `key` of a keyboard event (e.g. `"w"`, `"Control"`).
    pub key: String,
    /// DOM `ctrlKey`.
    pub ctrl_key: bool,
    /// DOM `metaKey`.
    pub meta_key: bool,
    /// DOM `shiftKey`.
    pub shift_key: bool,
    /// DOM `altKey`.
    pub alt_key: bool,
    /// Payload of [`InputKind::PointerLockChange`]: `true` when the pointer
    /// became locked, `false` when it was released.
    pub locked: bool,
}

impl InputEvent {
    /// Creates an event of `kind` with every other field at its default.
    #[must_use]
    pub fn new(kind: InputKind) -> Self {
        Self {
            kind,
            ..Self::default()
        }
    }

    /// Creates a pointer event (`pointerdown` / `pointermove` / `pointerup` /
    /// `pointercancel`) with the given id, touch flag and document position.
    #[must_use]
    pub fn pointer(kind: InputKind, pointer_id: i32, is_touch: bool, page: Vector2) -> Self {
        Self {
            kind,
            pointer_id,
            is_touch,
            page,
            ..Self::default()
        }
    }

    /// Creates a `wheel` event with the given viewport position, `deltaY` and
    /// `deltaMode`.
    #[must_use]
    pub fn wheel(client: Vector2, delta_y: f32, delta_mode: u8) -> Self {
        Self {
            kind: InputKind::Wheel,
            client,
            delta_y,
            delta_mode,
            ..Self::default()
        }
    }

    /// Creates a keyboard event (`keydown` / `keyup`) with the given DOM
    /// `code`.
    #[must_use]
    pub fn key(kind: InputKind, code: &str) -> Self {
        Self {
            kind,
            code: code.to_string(),
            ..Self::default()
        }
    }

    /// Returns `true` when `ctrlKey`, `metaKey` or `shiftKey` is set — the
    /// modifier test used by `OrbitControls` and `TrackballControls` to swap
    /// the action bound to a mouse button.
    #[must_use]
    pub fn is_modifier(&self) -> bool {
        self.ctrl_key || self.meta_key || self.shift_key
    }
}

/// A DOM-free `getBoundingClientRect()` result.
///
/// All values are in CSS pixels. The default is a `1x1` rectangle at the
/// origin so that divisions by `width` / `height` never produce `NaN` when no
/// element is connected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomRect {
    /// `rect.left`.
    pub left: f32,
    /// `rect.top`.
    pub top: f32,
    /// `rect.width`.
    pub width: f32,
    /// `rect.height`.
    pub height: f32,
}

impl DomRect {
    /// Creates a rectangle from its four components.
    #[must_use]
    pub const fn new(left: f32, top: f32, width: f32, height: f32) -> Self {
        Self {
            left,
            top,
            width,
            height,
        }
    }
}

impl Default for DomRect {
    /// Returns a `1x1` rectangle at the origin.
    fn default() -> Self {
        Self::new(0.0, 0.0, 1.0, 1.0)
    }
}

/// A DOM-free stand-in for the HTML element the controls would attach to.
///
/// Only the metrics the controls actually read are modelled:
/// `clientWidth` / `clientHeight` (layout size) and `getBoundingClientRect()`
/// (border-box position and size). The two document offsets exist because
/// `TrackballControls::handle_resize` uses them.
///
/// The default value is a `1x1` element at the origin, which keeps every
/// division in the controls finite when no element is connected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomElement {
    /// DOM `element.clientWidth`.
    pub client_width: f32,
    /// DOM `element.clientHeight`.
    pub client_height: f32,
    /// DOM `element.getBoundingClientRect()`.
    pub rect: DomRect,
    /// DOM `window.pageXOffset`.
    pub page_x_offset: f32,
    /// DOM `window.pageYOffset`.
    pub page_y_offset: f32,
    /// DOM `document.documentElement.clientLeft`.
    pub document_client_left: f32,
    /// DOM `document.documentElement.clientTop`.
    pub document_client_top: f32,
    /// DOM `element.offsetWidth` (used by `FlyControls`).
    pub offset_width: f32,
    /// DOM `element.offsetHeight` (used by `FlyControls`).
    pub offset_height: f32,
    /// DOM `element.offsetLeft` (used by `FlyControls`).
    pub offset_left: f32,
    /// DOM `element.offsetTop` (used by `FlyControls`).
    pub offset_top: f32,
}

impl DomElement {
    /// Creates an element with the given client size, a matching bounding
    /// rectangle at the origin and zero document offsets.
    #[must_use]
    pub const fn new(client_width: f32, client_height: f32) -> Self {
        Self {
            client_width,
            client_height,
            rect: DomRect::new(0.0, 0.0, client_width, client_height),
            page_x_offset: 0.0,
            page_y_offset: 0.0,
            document_client_left: 0.0,
            document_client_top: 0.0,
            offset_width: client_width,
            offset_height: client_height,
            offset_left: 0.0,
            offset_top: 0.0,
        }
    }

    /// Creates an element with an explicit bounding rectangle and document
    /// offsets. The offset metrics mirror the rectangle.
    #[must_use]
    pub const fn with_rect(
        client_width: f32,
        client_height: f32,
        rect: DomRect,
        page_x_offset: f32,
        page_y_offset: f32,
        document_client_left: f32,
        document_client_top: f32,
    ) -> Self {
        Self {
            client_width,
            client_height,
            rect,
            page_x_offset,
            page_y_offset,
            document_client_left,
            document_client_top,
            offset_width: rect.width,
            offset_height: rect.height,
            offset_left: rect.left,
            offset_top: rect.top,
        }
    }

    /// Returns a copy with the four `offset*` metrics replaced.
    #[must_use]
    pub const fn with_offsets(
        mut self,
        offset_width: f32,
        offset_height: f32,
        offset_left: f32,
        offset_top: f32,
    ) -> Self {
        self.offset_width = offset_width;
        self.offset_height = offset_height;
        self.offset_left = offset_left;
        self.offset_top = offset_top;
        self
    }
}

impl Default for DomElement {
    /// Returns a `1x1` element at the origin.
    fn default() -> Self {
        Self::new(1.0, 1.0)
    }
}

/// What a mouse button does (upstream `MOUSE`).
///
/// Upstream uses one numeric space for both buttons and actions
/// (`MOUSE = { LEFT: 0, MIDDLE: 1, RIGHT: 2, ROTATE: 0, DOLLY: 1, PAN: 2 }`);
/// the Rust translation splits them into [`MouseAction`] and the
/// [`MouseButtons`] map so the compiler rejects impossible combinations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MouseAction {
    /// The button is unmapped (upstream `null` / `-1`).
    #[default]
    None,
    /// Orbit / trackball rotation (upstream `MOUSE.ROTATE = 0`).
    Rotate,
    /// Dolly / zoom (upstream `MOUSE.DOLLY = 1`).
    Dolly,
    /// Pan (upstream `MOUSE.PAN = 2`).
    Pan,
}

impl MouseAction {
    /// Upstream `MOUSE.ROTATE`.
    pub const ROTATE: MouseAction = MouseAction::Rotate;
    /// Upstream `MOUSE.DOLLY`.
    pub const DOLLY: MouseAction = MouseAction::Dolly;
    /// Upstream `MOUSE.PAN`.
    pub const PAN: MouseAction = MouseAction::Pan;
}

/// The mouse-button → action map (upstream `controls.mouseButtons`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MouseButtons {
    /// Upstream `mouseButtons.LEFT`.
    pub left: Option<MouseAction>,
    /// Upstream `mouseButtons.MIDDLE`.
    pub middle: Option<MouseAction>,
    /// Upstream `mouseButtons.RIGHT`.
    pub right: Option<MouseAction>,
}

impl MouseButtons {
    /// Creates a map from three optional actions.
    #[must_use]
    pub const fn new(
        left: Option<MouseAction>,
        middle: Option<MouseAction>,
        right: Option<MouseAction>,
    ) -> Self {
        Self {
            left,
            middle,
            right,
        }
    }

    /// The `OrbitControls` / `TrackballControls` preset:
    /// `LEFT: ROTATE, MIDDLE: DOLLY, RIGHT: PAN`.
    #[must_use]
    pub const fn orbit() -> Self {
        Self {
            left: Some(MouseAction::ROTATE),
            middle: Some(MouseAction::DOLLY),
            right: Some(MouseAction::PAN),
        }
    }

    /// The `MapControls` preset: `LEFT: PAN, MIDDLE: DOLLY, RIGHT: ROTATE`.
    #[must_use]
    pub const fn map() -> Self {
        Self {
            left: Some(MouseAction::PAN),
            middle: Some(MouseAction::DOLLY),
            right: Some(MouseAction::ROTATE),
        }
    }
}

/// What a touch gesture does (upstream `TOUCH`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TouchAction {
    /// The gesture is unmapped (upstream `null`).
    #[default]
    None,
    /// One-finger rotation (upstream `TOUCH.ROTATE = 0`).
    Rotate,
    /// One-finger pan (upstream `TOUCH.PAN = 1`).
    Pan,
    /// Two-finger dolly + pan (upstream `TOUCH.DOLLY_PAN = 2`).
    DollyPan,
    /// Two-finger dolly + rotate (upstream `TOUCH.DOLLY_ROTATE = 3`).
    DollyRotate,
}

impl TouchAction {
    /// Upstream `TOUCH.ROTATE`.
    pub const ROTATE: TouchAction = TouchAction::Rotate;
    /// Upstream `TOUCH.PAN`.
    pub const PAN: TouchAction = TouchAction::Pan;
    /// Upstream `TOUCH.DOLLY_PAN`.
    pub const DOLLY_PAN: TouchAction = TouchAction::DollyPan;
    /// Upstream `TOUCH.DOLLY_ROTATE`.
    pub const DOLLY_ROTATE: TouchAction = TouchAction::DollyRotate;
}

/// The touch-gesture → action map (upstream `controls.touches`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TouchActions {
    /// Upstream `touches.ONE`.
    pub one: Option<TouchAction>,
    /// Upstream `touches.TWO`.
    pub two: Option<TouchAction>,
}

impl TouchActions {
    /// Creates a map from two optional actions.
    #[must_use]
    pub const fn new(one: Option<TouchAction>, two: Option<TouchAction>) -> Self {
        Self { one, two }
    }

    /// The `OrbitControls` preset: `ONE: ROTATE, TWO: DOLLY_PAN`.
    #[must_use]
    pub const fn orbit() -> Self {
        Self {
            one: Some(TouchAction::ROTATE),
            two: Some(TouchAction::DOLLY_PAN),
        }
    }

    /// The `MapControls` preset: `ONE: PAN, TWO: DOLLY_ROTATE`.
    #[must_use]
    pub const fn map() -> Self {
        Self {
            one: Some(TouchAction::PAN),
            two: Some(TouchAction::DOLLY_ROTATE),
        }
    }
}

/// The arrow-key map (upstream `controls.keys`).
///
/// `TrackballControls` uses a different shape (`keys: [rotate, zoom, pan]`),
/// which it models as a plain `Vec<String>` / `[String; 3]`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Keys {
    /// Upstream `keys.LEFT`.
    pub left: String,
    /// Upstream `keys.UP`.
    pub up: String,
    /// Upstream `keys.RIGHT`.
    pub right: String,
    /// Upstream `keys.BOTTOM`.
    pub bottom: String,
}

impl Keys {
    /// Creates a key map from four DOM `code` strings.
    #[must_use]
    pub fn new(left: &str, up: &str, right: &str, bottom: &str) -> Self {
        Self {
            left: left.to_string(),
            up: up.to_string(),
            right: right.to_string(),
            bottom: bottom.to_string(),
        }
    }

    /// The upstream default: the four arrow keys.
    #[must_use]
    pub fn arrow_keys() -> Self {
        Self::new("ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown")
    }
}

/// Orbit controls: the camera orbits around a target point.
///
/// Port of Three.js r188 `OrbitControls`. Unlike [`crate::TrackballControls`]
/// it maintains the "up" direction `object.up` (+Y by default):
///
/// * Orbit: left mouse / one-finger drag.
/// * Zoom: middle mouse, wheel, or two-finger spread / squish.
/// * Pan: right mouse, left mouse + ctrl/meta/shift, arrow keys, or
///   two-finger move.
///
/// ```ignore
/// let mut controls = OrbitControls::new_with_world(camera, Some(element), &mut world);
/// controls.enable_damping = true;
/// controls.damping_factor = 0.05;
/// controls.target.set(0.0, 1.0, 0.0);
///
/// loop {
///     // feed InputEvents ...
///     if controls.update(&mut world, delta) { /* camera changed */ }
/// }
/// ```
#[derive(Debug)]
pub struct OrbitControls {
    /// The camera managed by the controls (upstream `this.object`).
    pub camera: CameraHandle,
    /// Whether the controls respond to input (upstream `enabled`).
    pub enabled: bool,
    /// The current interaction state (upstream `state`).
    pub state: ControlState,
    /// The focus point the camera orbits around (upstream `target`).
    pub target: Vector3,
    /// The center of the `min_target_radius` / `max_target_radius` limits
    /// (upstream `cursor`).
    pub cursor: Vector3,
    /// How far you can dolly in (perspective camera only). Default `0`.
    pub min_distance: f32,
    /// How far you can dolly out (perspective camera only). Default `Infinity`.
    pub max_distance: f32,
    /// How far you can zoom in (orthographic camera only). Default `0`.
    pub min_zoom: f32,
    /// How far you can zoom out (orthographic camera only). Default `Infinity`.
    pub max_zoom: f32,
    /// How close the target can get to [`OrbitControls::cursor`]. Default `0`.
    pub min_target_radius: f32,
    /// How far the target can move from [`OrbitControls::cursor`].
    /// Default `Infinity`.
    pub max_target_radius: f32,
    /// Vertical orbit lower limit, in radians. Default `0`.
    pub min_polar_angle: f32,
    /// Vertical orbit upper limit, in radians. Default `PI`.
    pub max_polar_angle: f32,
    /// Horizontal orbit lower limit, in radians. Default `-Infinity`.
    pub min_azimuth_angle: f32,
    /// Horizontal orbit upper limit, in radians. Default `Infinity`.
    pub max_azimuth_angle: f32,
    /// Enable damping (inertia). Default `false`.
    pub enable_damping: bool,
    /// The damping inertia used when `enable_damping` is set. Default `0.05`.
    pub damping_factor: f32,
    /// Enable zooming / dollying. Default `true`.
    pub enable_zoom: bool,
    /// Speed of zooming / dollying. Default `1`.
    pub zoom_speed: f32,
    /// Enable horizontal and vertical rotation. Default `true`.
    pub enable_rotate: bool,
    /// Speed of rotation. Default `1`.
    pub rotate_speed: f32,
    /// How fast to rotate when the keyboard is used. Default `1`.
    pub key_rotate_speed: f32,
    /// Enable camera panning. Default `true`.
    pub enable_pan: bool,
    /// Speed of panning. Default `1`.
    pub pan_speed: f32,
    /// When `true` the camera pans in screen space; otherwise it pans in the
    /// plane orthogonal to `object.up`. Default `true`.
    pub screen_space_panning: bool,
    /// How fast to pan when the keyboard is used, in pixels per keypress.
    /// Default `7`.
    pub key_pan_speed: f32,
    /// When `true`, zooming moves the camera towards the pointer. Default `false`.
    pub zoom_to_cursor: bool,
    /// Automatically rotate around the target. Default `false`.
    pub auto_rotate: bool,
    /// How fast to auto-rotate. Default `2` (30 s per orbit at 60 fps).
    pub auto_rotate_speed: f32,
    /// The arrow-key map (upstream `keys`).
    pub keys: Keys,
    /// The mouse-button map (upstream `mouseButtons`).
    pub mouse_buttons: MouseButtons,
    /// The touch-gesture map (upstream `touches`).
    pub touches: TouchActions,
    /// Saved target, restored by [`OrbitControls::reset`] (upstream `target0`).
    pub target0: Vector3,
    /// Saved camera position, restored by [`OrbitControls::reset`]
    /// (upstream `position0`).
    pub position0: Vector3,
    /// Saved camera zoom, restored by [`OrbitControls::reset`] (upstream `zoom0`).
    pub zoom0: f32,
    /// The connected element, or `None` when disconnected (upstream `domElement`).
    dom_element: Option<DomElement>,
    /// Upstream `_cursorStyle` (DOM-free: the string is stored but not applied).
    cursor_style: String,
    /// Whether [`OrbitControls::listen_to_key_events`] was called.
    key_events_enabled: bool,
    /// Upstream `_lastPosition`.
    last_position: Vector3,
    /// Upstream `_lastQuaternion`.
    last_quaternion: Quaternion,
    /// Upstream `_lastTargetPosition`.
    last_target_position: Vector3,
    /// Upstream `_quat`: rotates `object.up` onto `+Y`.
    quat: Quaternion,
    /// Upstream `_quatInverse`.
    quat_inverse: Quaternion,
    /// Whether `quat` / `quat_inverse` have been computed from `object.up`.
    quat_initialized: bool,
    /// Upstream `_spherical`.
    spherical: Spherical,
    /// Upstream `_sphericalDelta` (the damping accumulator).
    spherical_delta: Spherical,
    /// Upstream `_scale` (the dolly accumulator).
    scale: f32,
    /// Upstream `_panOffset` (the pan accumulator).
    pan_offset: Vector3,
    /// Upstream `_rotateStart`.
    rotate_start: Vector2,
    /// Upstream `_rotateEnd`.
    rotate_end: Vector2,
    /// Upstream `_panStart`.
    pan_start: Vector2,
    /// Upstream `_panEnd`.
    pan_end: Vector2,
    /// Upstream `_dollyStart`.
    dolly_start: Vector2,
    /// Upstream `_dollyEnd`.
    dolly_end: Vector2,
    /// Upstream `_dollyDelta`.
    dolly_delta: Vector2,
    /// Upstream `_dollyDirection`.
    dolly_direction: Vector3,
    /// Upstream `_mouse` (NDC position of the zoom-to-cursor pointer).
    mouse: Vector2,
    /// Upstream `_performCursorZoom`.
    perform_cursor_zoom: bool,
    /// Upstream `_pointers` (active pointer ids).
    pointers: Vec<i32>,
    /// Upstream `_pointerPositions` (pointer id → document position).
    pointer_positions: Vec<(i32, Vector2)>,
    /// Upstream `_controlActive` (a Ctrl key is held).
    control_active: bool,
    /// Upstream `EventDispatcher`.
    dispatcher: EventDispatcher,
}

impl OrbitControls {
    /// Constructs controls for `camera` with an optional connected element.
    ///
    /// The saved state (`target0` / `position0` / `zoom0`) is left at its
    /// default (`ZERO` / `ZERO` / `1`) because the camera cannot be read
    /// without a [`World`]. Use [`OrbitControls::new_with_world`] to snapshot
    /// it, or call [`OrbitControls::save_state`] before
    /// [`OrbitControls::reset`].
    ///
    /// The orbit axis (`_quat`) is computed lazily from `object.up` on the
    /// first [`OrbitControls::update`], matching upstream's constructor.
    #[must_use]
    pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self {
        Self {
            camera,
            enabled: true,
            state: ControlState::None,
            target: Vector3::ZERO,
            cursor: Vector3::ZERO,
            min_distance: 0.0,
            max_distance: f32::INFINITY,
            min_zoom: 0.0,
            max_zoom: f32::INFINITY,
            min_target_radius: 0.0,
            max_target_radius: f32::INFINITY,
            min_polar_angle: 0.0,
            max_polar_angle: PI,
            min_azimuth_angle: f32::NEG_INFINITY,
            max_azimuth_angle: f32::INFINITY,
            enable_damping: false,
            damping_factor: 0.05,
            enable_zoom: true,
            zoom_speed: 1.0,
            enable_rotate: true,
            rotate_speed: 1.0,
            key_rotate_speed: 1.0,
            enable_pan: true,
            pan_speed: 1.0,
            screen_space_panning: true,
            key_pan_speed: 7.0,
            zoom_to_cursor: false,
            auto_rotate: false,
            auto_rotate_speed: 2.0,
            keys: Keys::arrow_keys(),
            mouse_buttons: MouseButtons::orbit(),
            touches: TouchActions::orbit(),
            target0: Vector3::ZERO,
            position0: Vector3::ZERO,
            zoom0: 1.0,
            dom_element,
            cursor_style: String::new(),
            key_events_enabled: false,
            last_position: Vector3::ZERO,
            last_quaternion: Quaternion::identity(),
            last_target_position: Vector3::ZERO,
            quat: Quaternion::identity(),
            quat_inverse: Quaternion::identity(),
            quat_initialized: false,
            spherical: Spherical::default(),
            spherical_delta: Spherical::default(),
            scale: 1.0,
            pan_offset: Vector3::ZERO,
            rotate_start: Vector2::ZERO,
            rotate_end: Vector2::ZERO,
            pan_start: Vector2::ZERO,
            pan_end: Vector2::ZERO,
            dolly_start: Vector2::ZERO,
            dolly_end: Vector2::ZERO,
            dolly_delta: Vector2::ZERO,
            dolly_direction: Vector3::ZERO,
            mouse: Vector2::ZERO,
            perform_cursor_zoom: false,
            pointers: Vec::new(),
            pointer_positions: Vec::new(),
            control_active: false,
            dispatcher: EventDispatcher::new(),
        }
    }

    /// Constructs controls for `camera` and snapshots the camera transform into
    /// the saved state, exactly like upstream's constructor
    /// (`position0 = object.position.clone()`, `zoom0 = object.zoom`), then
    /// runs the upstream constructor's trailing `this.update()`.
    ///
    /// This is the recommended constructor: it makes
    /// [`OrbitControls::reset`] restore the initial camera pose even when
    /// `save_state` is never called, and it primes the change-detection caches
    /// so the first explicit [`OrbitControls::update`] reports `false` when
    /// nothing moved.
    #[must_use]
    pub fn new_with_world(
        camera: CameraHandle,
        dom_element: Option<DomElement>,
        world: &mut World,
    ) -> Self {
        let mut controls = Self::new(camera, dom_element);
        controls.save_state(world);
        let _ = controls.update_internal(world, None);
        controls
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
    ///
    /// In a DOM-free build this only stores the element metrics; the caller is
    /// responsible for translating browser events into [`InputEvent`]s.
    ///
    /// Like upstream `Controls.connect`, connecting an already-connected
    /// controls instance disconnects it first, which resets the interaction
    /// state, the key-event flag, the Control-key flag and the pointer lists.
    pub fn connect(&mut self, dom_element: DomElement) {
        if self.dom_element.is_some() {
            self.disconnect();
        }
        self.dom_element = Some(dom_element);
    }

    /// Disconnects the controls (upstream `disconnect`).
    ///
    /// Resets the interaction state, drops the element and clears all active
    /// pointers, exactly like the JavaScript `disconnect()`.
    pub fn disconnect(&mut self) {
        self.state = ControlState::None;
        self.stop_listen_to_key_events();
        self.control_active = false;
        self.pointers.clear();
        self.pointer_positions.clear();
        self.dom_element = None;
    }

    /// Releases all resources (upstream `dispose`).
    pub fn dispose(&mut self) {
        self.disconnect();
        self.dispatcher.clear();
    }

    /// Returns the current vertical rotation, in radians (upstream
    /// `getPolarAngle`).
    #[must_use]
    pub fn get_polar_angle(&self) -> f32 {
        self.spherical.phi
    }

    /// Returns the current horizontal rotation, in radians (upstream
    /// `getAzimuthalAngle`).
    #[must_use]
    pub fn get_azimuthal_angle(&self) -> f32 {
        self.spherical.theta
    }

    /// Returns the distance from the camera to the target (upstream
    /// `getDistance`), or `None` when the camera is not in `world`.
    #[must_use]
    pub fn get_distance(&self, world: &World) -> Option<f32> {
        let object_handle: ObjectHandle = self.camera.into();
        world
            .object(object_handle)
            .map(|object| object.position.distance_to(&self.target))
    }

    /// Starts listening for key events (upstream `listenToKeyEvents`).
    ///
    /// Only when this has been called does [`InputKind::KeyDown`] reach the
    /// controls, matching upstream where the `keydown` listener is attached by
    /// `listenToKeyEvents` and not by `connect`.
    pub fn listen_to_key_events(&mut self) {
        self.key_events_enabled = true;
    }

    /// Stops listening for key events (upstream `stopListenToKeyEvents`).
    pub fn stop_listen_to_key_events(&mut self) {
        self.key_events_enabled = false;
    }

    /// Returns the cursor style string (upstream `cursorStyle` getter).
    #[must_use]
    pub fn cursor_style(&self) -> &str {
        &self.cursor_style
    }

    /// Sets the cursor style string (upstream `cursorStyle` setter).
    ///
    /// The DOM `style.cursor` assignment is a no-op in a DOM-free build; the
    /// value is retained so it can be applied by the caller.
    pub fn set_cursor_style(&mut self, style: &str) {
        self.cursor_style = style.to_string();
    }

    /// Saves the current state (upstream `saveState`).
    ///
    /// The next [`OrbitControls::reset`] restores `target`, the camera position
    /// and the camera zoom from here.
    pub fn save_state(&mut self, world: &World) {
        self.target0 = self.target;
        let object_handle: ObjectHandle = self.camera.into();
        if let Some(object) = world.object(object_handle) {
            self.position0 = object.position;
        }
        if let Some(camera) = world.camera(self.camera) {
            self.zoom0 = camera.zoom;
        }
    }

    /// Resets the controls to the state from the last
    /// [`OrbitControls::save_state`] (or the initial state when constructed
    /// with [`OrbitControls::new_with_world`]).
    pub fn reset(&mut self, world: &mut World) {
        self.target = self.target0;
        let object_handle: ObjectHandle = self.camera.into();
        if let Some(object) = world.object_mut(object_handle) {
            object.position = self.position0;
        }
        if let Some(camera) = world.camera_mut(self.camera) {
            camera.zoom = self.zoom0;
            camera.update_projection_matrix();
        }

        self.spherical_delta.set(0.0, 0.0, 0.0);
        self.pan_offset = Vector3::ZERO;

        self.dispatch_event_by_type("change");

        let _ = self.update_internal(world, None);

        self.state = ControlState::None;
    }

    /// Programmatically pans the camera by `delta_x` / `delta_y` pixels
    /// (upstream `pan`).
    pub fn pan(&mut self, world: &mut World, delta_x: f32, delta_y: f32) {
        self.pan_internal(world, delta_x, delta_y);
        let _ = self.update_internal(world, None);
    }

    /// Programmatically dollies in by `dolly_scale` (upstream `dollyIn`).
    pub fn dolly_in(&mut self, world: &mut World, dolly_scale: f32) {
        self.dolly_in_internal(world, dolly_scale);
        let _ = self.update_internal(world, None);
    }

    /// Programmatically dollies out by `dolly_scale` (upstream `dollyOut`).
    pub fn dolly_out(&mut self, world: &mut World, dolly_scale: f32) {
        self.dolly_out_internal(world, dolly_scale);
        let _ = self.update_internal(world, None);
    }

    /// Programmatically rotates the camera left by `angle` radians (upstream
    /// `rotateLeft`).
    pub fn rotate_left(&mut self, world: &mut World, angle: f32) {
        self.rotate_left_internal(angle);
        let _ = self.update_internal(world, None);
    }

    /// Programmatically rotates the camera up by `angle` radians (upstream
    /// `rotateUp`).
    pub fn rotate_up(&mut self, world: &mut World, angle: f32) {
        self.rotate_up_internal(angle);
        let _ = self.update_internal(world, None);
    }

    /// Advances the controls by `delta` seconds and returns `true` when the
    /// camera changed.
    ///
    /// `delta` is only used for frame-rate-independent auto-rotation
    /// (`autoRotateSpeed`); pass `0.0` to disable that (the upstream
    /// `update()` with no argument).
    pub fn update(&mut self, world: &mut World, delta: f32) -> bool {
        self.update_internal(world, Some(delta))
    }

    /// Feeds one translated input event to the controls (upstream event
    /// listeners).
    ///
    /// Events that change the camera call [`OrbitControls::update`] internally
    /// with no delta time, exactly like the JavaScript handlers do.
    ///
    /// Upstream `connect()` also attaches capture-phase `keydown` / `keyup`
    /// listeners on `ownerDocument` that track whether the Control key is
    /// physically held (`_controlActive`). They fire regardless of `enabled`
    /// and of [`OrbitControls::listen_to_key_events`], and are what makes the
    /// pinch-zoom heuristic in `_customWheelEvent` work: a wheel event with
    /// `ctrlKey` set is only treated as a pinch (10x `deltaY`) when the
    /// Control key was *not* seen being pressed. The port models the same
    /// behaviour here, gated on a connected element like the DOM listeners.
    pub fn handle_event(&mut self, world: &mut World, event: &InputEvent) {
        if self.dom_element.is_some() && event.key == "Control" {
            match event.kind {
                InputKind::KeyDown => self.control_active = true,
                InputKind::KeyUp => self.control_active = false,
                _ => {}
            }
        }

        match event.kind {
            InputKind::PointerDown => self.on_pointer_down(world, event),
            InputKind::PointerMove => self.on_pointer_move(world, event),
            InputKind::PointerUp | InputKind::PointerCancel => self.on_pointer_up(event),
            InputKind::MouseDown => self.on_mouse_down(world, event),
            InputKind::MouseMove => self.on_mouse_move(world, event),
            InputKind::MouseUp => self.on_mouse_up(),
            InputKind::Wheel => self.on_mouse_wheel(world, event),
            InputKind::KeyDown => self.on_key_down(world, event),
            // `contextmenu` only calls `preventDefault()` upstream.
            InputKind::ContextMenu => {}
            // Not consumed by OrbitControls.
            InputKind::KeyUp
            | InputKind::PointerLockChange
            | InputKind::PointerLockError
            | InputKind::None => {}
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
    /// [`OrbitControls::add_event_listener`].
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
    // Event handlers (upstream free functions bound to `this`)
    // ------------------------------------------------------------------

    fn on_pointer_down(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        // setPointerCapture + document-level pointermove/pointerup listeners
        // are DOM concerns; the caller routes every event here instead.

        if self.is_tracking_pointer(event.pointer_id) {
            return;
        }

        self.add_pointer(event.pointer_id);

        if event.is_touch {
            self.on_touch_start(event);
        } else {
            self.on_mouse_down(world, event);
        }
    }

    fn on_pointer_move(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled {
            return;
        }

        if event.is_touch {
            self.on_touch_move(world, event);
        } else {
            self.on_mouse_move(world, event);
        }
    }

    fn on_pointer_up(&mut self, event: &InputEvent) {
        self.remove_pointer(event.pointer_id);

        match self.pointers.len() {
            0 => {
                // releasePointerCapture + listener removal are DOM concerns.
                self.dispatch_event_by_type("end");
                self.state = ControlState::None;
            }
            1 => {
                // Minimal placeholder event: allows state correction on
                // pointer-up (upstream re-runs touch-start with the remaining
                // pointer's last position).
                let pointer_id = self.pointers[0];
                if let Some(position) = self.pointer_position(pointer_id) {
                    let placeholder = InputEvent {
                        pointer_id,
                        is_touch: true,
                        page: position,
                        ..InputEvent::new(InputKind::PointerDown)
                    };
                    self.on_touch_start(&placeholder);
                }
            }
            _ => {}
        }
    }

    fn on_mouse_down(&mut self, world: &mut World, event: &InputEvent) {
        let mouse_action = match event.button {
            0 => self.mouse_buttons.left,
            1 => self.mouse_buttons.middle,
            2 => self.mouse_buttons.right,
            _ => None,
        };

        match mouse_action {
            Some(MouseAction::Dolly) => {
                if !self.enable_zoom {
                    return;
                }
                self.handle_mouse_down_dolly(world, event);
                self.state = ControlState::Dolly;
            }
            Some(MouseAction::Rotate) => {
                if event.is_modifier() {
                    if !self.enable_pan {
                        return;
                    }
                    self.handle_mouse_down_pan(event);
                    self.state = ControlState::Pan;
                } else {
                    if !self.enable_rotate {
                        return;
                    }
                    self.handle_mouse_down_rotate(event);
                    self.state = ControlState::Rotate;
                }
            }
            Some(MouseAction::Pan) => {
                if event.is_modifier() {
                    if !self.enable_rotate {
                        return;
                    }
                    self.handle_mouse_down_rotate(event);
                    self.state = ControlState::Rotate;
                } else {
                    if !self.enable_pan {
                        return;
                    }
                    self.handle_mouse_down_pan(event);
                    self.state = ControlState::Pan;
                }
            }
            Some(MouseAction::None) | None => {
                self.state = ControlState::None;
            }
        }

        if self.state != ControlState::None {
            self.dispatch_event_by_type("start");
        }
    }

    fn on_mouse_move(&mut self, world: &mut World, event: &InputEvent) {
        match self.state {
            ControlState::Rotate => {
                if !self.enable_rotate {
                    return;
                }
                self.handle_mouse_move_rotate(world, event);
            }
            ControlState::Dolly => {
                if !self.enable_zoom {
                    return;
                }
                self.handle_mouse_move_dolly(world, event);
            }
            ControlState::Pan => {
                if !self.enable_pan {
                    return;
                }
                self.handle_mouse_move_pan(world, event);
            }
            _ => {}
        }
    }

    fn on_mouse_up(&mut self) {
        self.state = ControlState::None;
        self.dispatch_event_by_type("end");
    }

    fn on_mouse_wheel(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled || !self.enable_zoom || self.state != ControlState::None {
            return;
        }

        self.dispatch_event_by_type("start");
        let custom = self.custom_wheel_event(event);
        self.handle_mouse_wheel(world, &custom);
        self.dispatch_event_by_type("end");
    }

    fn on_key_down(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled || !self.key_events_enabled {
            return;
        }
        self.handle_key_down(world, event);
    }

    fn on_touch_start(&mut self, event: &InputEvent) {
        self.track_pointer(event);

        match self.pointers.len() {
            1 => match self.touches.one {
                Some(TouchAction::Rotate) => {
                    if self.enable_rotate {
                        self.handle_touch_start_rotate(event);
                        self.state = ControlState::TouchRotate;
                    } else {
                        self.state = ControlState::None;
                    }
                }
                Some(TouchAction::Pan) => {
                    if self.enable_pan {
                        self.handle_touch_start_pan(event);
                        self.state = ControlState::TouchPan;
                    } else {
                        self.state = ControlState::None;
                    }
                }
                Some(TouchAction::None) | None => {
                    self.state = ControlState::None;
                }
                Some(TouchAction::DollyPan) | Some(TouchAction::DollyRotate) => {
                    self.state = ControlState::None;
                }
            },
            2 => match self.touches.two {
                Some(TouchAction::DollyPan) => {
                    if !self.enable_zoom && !self.enable_pan {
                        return;
                    }
                    self.handle_touch_start_dolly_pan(event);
                    self.state = ControlState::TouchDollyPan;
                }
                Some(TouchAction::DollyRotate) => {
                    if !self.enable_zoom && !self.enable_rotate {
                        return;
                    }
                    self.handle_touch_start_dolly_rotate(event);
                    self.state = ControlState::TouchDollyRotate;
                }
                Some(TouchAction::None) | None => {
                    self.state = ControlState::None;
                }
                Some(TouchAction::Rotate) | Some(TouchAction::Pan) => {
                    self.state = ControlState::None;
                }
            },
            _ => {
                self.state = ControlState::None;
            }
        }

        if self.state != ControlState::None {
            self.dispatch_event_by_type("start");
        }
    }

    fn on_touch_move(&mut self, world: &mut World, event: &InputEvent) {
        self.track_pointer(event);

        match self.state {
            ControlState::TouchRotate => {
                if !self.enable_rotate {
                    return;
                }
                self.handle_touch_move_rotate(event);
                let _ = self.update_internal(world, None);
            }
            ControlState::TouchPan => {
                if !self.enable_pan {
                    return;
                }
                self.handle_touch_move_pan(world, event);
                let _ = self.update_internal(world, None);
            }
            ControlState::TouchDollyPan => {
                if !self.enable_zoom && !self.enable_pan {
                    return;
                }
                self.handle_touch_move_dolly_pan(world, event);
                let _ = self.update_internal(world, None);
            }
            ControlState::TouchDollyRotate => {
                if !self.enable_zoom && !self.enable_rotate {
                    return;
                }
                self.handle_touch_move_dolly_rotate(world, event);
                let _ = self.update_internal(world, None);
            }
            _ => {
                self.state = ControlState::None;
            }
        }
    }

    // ------------------------------------------------------------------
    // Mouse / touch handlers
    // ------------------------------------------------------------------

    fn handle_mouse_down_rotate(&mut self, event: &InputEvent) {
        self.rotate_start = event.client;
    }

    fn handle_mouse_down_dolly(&mut self, world: &World, event: &InputEvent) {
        self.update_zoom_parameters(world, event.client.x, event.client.y);
        self.dolly_start = event.client;
    }

    fn handle_mouse_down_pan(&mut self, event: &InputEvent) {
        self.pan_start = event.client;
    }

    fn handle_mouse_move_rotate(&mut self, world: &mut World, event: &InputEvent) {
        self.rotate_end = event.client;

        let delta = self
            .rotate_end
            .sub(&self.rotate_start)
            .multiply_scalar(self.rotate_speed);

        self.rotate_left_internal(TWO_PI * delta.x / self.client_height()); // yes, height
        self.rotate_up_internal(TWO_PI * delta.y / self.client_height());

        self.rotate_start = self.rotate_end;

        let _ = self.update_internal(world, None);
    }

    fn handle_mouse_move_dolly(&mut self, world: &mut World, event: &InputEvent) {
        self.dolly_end = event.client;

        let delta = self.dolly_end.sub(&self.dolly_start);

        if delta.y > 0.0 {
            self.dolly_out_internal(world, self.get_zoom_scale(delta.y));
        } else if delta.y < 0.0 {
            self.dolly_in_internal(world, self.get_zoom_scale(delta.y));
        }

        self.dolly_start = self.dolly_end;

        if self.zoom_to_cursor {
            // update() resets the cursor zoom, so keep zooming towards the
            // position where the drag started.
            self.perform_cursor_zoom = true;
            self.dolly_direction = self.dolly_direction_from_pointer(world);
        }

        let _ = self.update_internal(world, None);
    }

    fn handle_mouse_move_pan(&mut self, world: &mut World, event: &InputEvent) {
        self.pan_end = event.client;

        let delta = self
            .pan_end
            .sub(&self.pan_start)
            .multiply_scalar(self.pan_speed);

        self.pan_internal(world, delta.x, delta.y);

        self.pan_start = self.pan_end;

        let _ = self.update_internal(world, None);
    }

    fn handle_mouse_wheel(&mut self, world: &mut World, event: &InputEvent) {
        self.update_zoom_parameters(world, event.client.x, event.client.y);

        if event.delta_y < 0.0 {
            self.dolly_in_internal(world, self.get_zoom_scale(event.delta_y));
        } else if event.delta_y > 0.0 {
            self.dolly_out_internal(world, self.get_zoom_scale(event.delta_y));
        }

        let _ = self.update_internal(world, None);
    }

    fn handle_key_down(&mut self, world: &mut World, event: &InputEvent) {
        let mut needs_update = false;

        if event.code == self.keys.up {
            if event.is_modifier() {
                if self.enable_rotate {
                    self.rotate_up_internal(TWO_PI * self.key_rotate_speed / self.client_height());
                }
            } else if self.enable_pan {
                self.pan_internal(world, 0.0, self.key_pan_speed);
            }
            needs_update = true;
        } else if event.code == self.keys.bottom {
            if event.is_modifier() {
                if self.enable_rotate {
                    self.rotate_up_internal(-TWO_PI * self.key_rotate_speed / self.client_height());
                }
            } else if self.enable_pan {
                self.pan_internal(world, 0.0, -self.key_pan_speed);
            }
            needs_update = true;
        } else if event.code == self.keys.left {
            if event.is_modifier() {
                if self.enable_rotate {
                    self.rotate_left_internal(
                        TWO_PI * self.key_rotate_speed / self.client_height(),
                    );
                }
            } else if self.enable_pan {
                self.pan_internal(world, self.key_pan_speed, 0.0);
            }
            needs_update = true;
        } else if event.code == self.keys.right {
            if event.is_modifier() {
                if self.enable_rotate {
                    self.rotate_left_internal(
                        -TWO_PI * self.key_rotate_speed / self.client_height(),
                    );
                }
            } else if self.enable_pan {
                self.pan_internal(world, -self.key_pan_speed, 0.0);
            }
            needs_update = true;
        }

        if needs_update {
            // preventDefault() is a DOM concern.
            let _ = self.update_internal(world, None);
        }
    }

    fn handle_touch_start_rotate(&mut self, event: &InputEvent) {
        if self.pointers.len() == 1 {
            self.rotate_start = event.page;
        } else {
            let position = self.get_second_pointer_position(event);
            self.rotate_start = Vector2::new(
                0.5 * (event.page.x + position.x),
                0.5 * (event.page.y + position.y),
            );
        }
    }

    fn handle_touch_start_pan(&mut self, event: &InputEvent) {
        if self.pointers.len() == 1 {
            self.pan_start = event.page;
        } else {
            let position = self.get_second_pointer_position(event);
            self.pan_start = Vector2::new(
                0.5 * (event.page.x + position.x),
                0.5 * (event.page.y + position.y),
            );
        }
    }

    fn handle_touch_start_dolly(&mut self, event: &InputEvent) {
        let position = self.get_second_pointer_position(event);

        let dx = event.page.x - position.x;
        let dy = event.page.y - position.y;

        let distance = (dx * dx + dy * dy).sqrt();

        self.dolly_start = Vector2::new(0.0, distance);
    }

    fn handle_touch_start_dolly_pan(&mut self, event: &InputEvent) {
        if self.enable_zoom {
            self.handle_touch_start_dolly(event);
        }
        if self.enable_pan {
            self.handle_touch_start_pan(event);
        }
    }

    fn handle_touch_start_dolly_rotate(&mut self, event: &InputEvent) {
        if self.enable_zoom {
            self.handle_touch_start_dolly(event);
        }
        if self.enable_rotate {
            self.handle_touch_start_rotate(event);
        }
    }

    fn handle_touch_move_rotate(&mut self, event: &InputEvent) {
        if self.pointers.len() == 1 {
            self.rotate_end = event.page;
        } else {
            let position = self.get_second_pointer_position(event);
            self.rotate_end = Vector2::new(
                0.5 * (event.page.x + position.x),
                0.5 * (event.page.y + position.y),
            );
        }

        let delta = self
            .rotate_end
            .sub(&self.rotate_start)
            .multiply_scalar(self.rotate_speed);

        self.rotate_left_internal(TWO_PI * delta.x / self.client_height()); // yes, height
        self.rotate_up_internal(TWO_PI * delta.y / self.client_height());

        self.rotate_start = self.rotate_end;
    }

    fn handle_touch_move_pan(&mut self, world: &mut World, event: &InputEvent) {
        if self.pointers.len() == 1 {
            self.pan_end = event.page;
        } else {
            let position = self.get_second_pointer_position(event);
            self.pan_end = Vector2::new(
                0.5 * (event.page.x + position.x),
                0.5 * (event.page.y + position.y),
            );
        }

        let delta = self
            .pan_end
            .sub(&self.pan_start)
            .multiply_scalar(self.pan_speed);

        self.pan_internal(world, delta.x, delta.y);

        self.pan_start = self.pan_end;
    }

    fn handle_touch_move_dolly(&mut self, world: &mut World, event: &InputEvent) {
        let position = self.get_second_pointer_position(event);

        let dx = event.page.x - position.x;
        let dy = event.page.y - position.y;

        let distance = (dx * dx + dy * dy).sqrt();

        self.dolly_end = Vector2::new(0.0, distance);

        // Math.pow(end / start, zoomSpeed): a zero start distance yields
        // Infinity / NaN exactly like the JavaScript.
        self.dolly_delta = Vector2::new(
            0.0,
            (self.dolly_end.y / self.dolly_start.y).powf(self.zoom_speed),
        );

        self.dolly_out_internal(world, self.dolly_delta.y);

        self.dolly_start = self.dolly_end;

        let center_x = 0.5 * (event.page.x + position.x);
        let center_y = 0.5 * (event.page.y + position.y);

        self.update_zoom_parameters(world, center_x, center_y);
    }

    fn handle_touch_move_dolly_pan(&mut self, world: &mut World, event: &InputEvent) {
        if self.enable_zoom {
            self.handle_touch_move_dolly(world, event);
        }
        if self.enable_pan {
            self.handle_touch_move_pan(world, event);
        }
    }

    fn handle_touch_move_dolly_rotate(&mut self, world: &mut World, event: &InputEvent) {
        if self.enable_zoom {
            self.handle_touch_move_dolly(world, event);
        }
        if self.enable_rotate {
            self.handle_touch_move_rotate(event);
        }
    }

    // ------------------------------------------------------------------
    // Pointer bookkeeping (upstream `_pointers` / `_pointerPositions`)
    // ------------------------------------------------------------------

    fn add_pointer(&mut self, pointer_id: i32) {
        self.pointers.push(pointer_id);
    }

    fn remove_pointer(&mut self, pointer_id: i32) {
        self.pointer_positions.retain(|(id, _)| *id != pointer_id);
        if let Some(index) = self.pointers.iter().position(|id| *id == pointer_id) {
            self.pointers.remove(index);
        }
    }

    fn is_tracking_pointer(&self, pointer_id: i32) -> bool {
        self.pointers.contains(&pointer_id)
    }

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

    fn pointer_position(&self, pointer_id: i32) -> Option<Vector2> {
        self.pointer_positions
            .iter()
            .find(|(id, _)| *id == pointer_id)
            .map(|(_, position)| *position)
    }

    fn get_second_pointer_position(&self, event: &InputEvent) -> Vector2 {
        if self.pointers.len() < 2 {
            return Vector2::ZERO;
        }
        let pointer_id = if event.pointer_id == self.pointers[0] {
            self.pointers[1]
        } else {
            self.pointers[0]
        };
        self.pointer_position(pointer_id).unwrap_or(Vector2::ZERO)
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    fn client_height(&self) -> f32 {
        self.dom_element
            .map_or(1.0, |element| element.client_height)
    }

    fn client_width(&self) -> f32 {
        self.dom_element.map_or(1.0, |element| element.client_width)
    }

    fn rect(&self) -> DomRect {
        self.dom_element
            .map_or(DomRect::default(), |element| element.rect)
    }

    /// Upstream `_getAutoRotationAngle(deltaTime)`.
    fn get_auto_rotation_angle(&self, delta_time: Option<f32>) -> f32 {
        match delta_time {
            Some(delta) => (TWO_PI / 60.0 * self.auto_rotate_speed) * delta,
            None => TWO_PI / 60.0 / 60.0 * self.auto_rotate_speed,
        }
    }

    /// Upstream `_getZoomScale(delta)`.
    fn get_zoom_scale(&self, delta: f32) -> f32 {
        let normalized_delta = (delta * 0.01).abs();
        0.95f32.powf(self.zoom_speed * normalized_delta)
    }

    fn rotate_left_internal(&mut self, angle: f32) {
        self.spherical_delta.theta -= angle;
    }

    fn rotate_up_internal(&mut self, angle: f32) {
        self.spherical_delta.phi -= angle;
    }

    fn pan_left(&mut self, distance: f32, object_matrix: &Matrix4) {
        let v = Vector3::ZERO
            .set_from_matrix_column(object_matrix, 0)
            .multiply_scalar(-distance);
        self.pan_offset = self.pan_offset.add(&v);
    }

    fn pan_up(&mut self, distance: f32, object_matrix: &Matrix4, up: &Vector3) {
        let v = if self.screen_space_panning {
            Vector3::ZERO.set_from_matrix_column(object_matrix, 1)
        } else {
            let x = Vector3::ZERO.set_from_matrix_column(object_matrix, 0);
            up.cross(&x)
        };
        let v = v.multiply_scalar(distance);
        self.pan_offset = self.pan_offset.add(&v);
    }

    /// Upstream `_pan(deltaX, deltaY)`. `delta_x` / `delta_y` are pixels;
    /// right and down are positive.
    fn pan_internal(&mut self, world: &World, delta_x: f32, delta_y: f32) {
        let object_handle: ObjectHandle = self.camera.into();
        let Some(object) = world.object(object_handle) else {
            return;
        };
        let matrix = object.matrix;
        let position = object.position;
        let up = object.up;

        let Some(camera) = world.camera(self.camera) else {
            return;
        };

        if camera.is_perspective() {
            // perspective
            let v = position.sub(&self.target);
            let mut target_distance = v.length();

            // half of the fov is center to top of screen
            let fov = camera.fov().unwrap_or(50.0);
            target_distance *= (fov / 2.0 * DEG2RAD).tan();

            // we use only clientHeight here so aspect ratio does not distort speed
            let height = self.client_height();
            self.pan_left(2.0 * delta_x * target_distance / height, &matrix);
            self.pan_up(2.0 * delta_y * target_distance / height, &matrix, &up);
        } else if camera.is_orthographic() {
            // orthographic
            let (left, right, top, bottom) =
                camera.ortho_bounds().unwrap_or((-1.0, 1.0, 1.0, -1.0));
            let zoom = camera.zoom;
            self.pan_left(
                delta_x * (right - left) / zoom / self.client_width(),
                &matrix,
            );
            self.pan_up(
                delta_y * (top - bottom) / zoom / self.client_height(),
                &matrix,
                &up,
            );
        } else {
            // camera neither orthographic nor perspective
            self.enable_pan = false;
        }
    }

    fn dolly_out_internal(&mut self, world: &World, dolly_scale: f32) {
        let is_camera = world
            .camera(self.camera)
            .is_some_and(|camera| camera.is_perspective() || camera.is_orthographic());
        if is_camera {
            self.scale /= dolly_scale;
        } else {
            self.enable_zoom = false;
        }
    }

    fn dolly_in_internal(&mut self, world: &World, dolly_scale: f32) {
        let is_camera = world
            .camera(self.camera)
            .is_some_and(|camera| camera.is_perspective() || camera.is_orthographic());
        if is_camera {
            self.scale *= dolly_scale;
        } else {
            self.enable_zoom = false;
        }
    }

    /// Upstream `_updateZoomParameters(x, y)`.
    fn update_zoom_parameters(&mut self, world: &World, x: f32, y: f32) {
        if !self.zoom_to_cursor {
            return;
        }

        self.perform_cursor_zoom = true;

        let rect = self.rect();
        let dx = x - rect.left;
        let dy = y - rect.top;
        let w = rect.width;
        let h = rect.height;

        self.mouse = Vector2::new((dx / w) * 2.0 - 1.0, -(dy / h) * 2.0 + 1.0);

        self.dolly_direction = self.dolly_direction_from_pointer(world);
    }

    /// `new Vector3(mouse.x, mouse.y, 1).unproject(object).sub(object.position).normalize()`
    fn dolly_direction_from_pointer(&self, world: &World) -> Vector3 {
        let object_handle: ObjectHandle = self.camera.into();
        let (projection_matrix_inverse, matrix_world, position) = {
            let mut projection_matrix_inverse = Matrix4::identity();
            let mut matrix_world = Matrix4::identity();
            let mut position = Vector3::ZERO;
            if let Some(camera) = world.camera(self.camera) {
                projection_matrix_inverse = camera.projection_matrix_inverse;
            }
            if let Some(object) = world.object(object_handle) {
                matrix_world = object.matrix_world;
                position = object.position;
            }
            (projection_matrix_inverse, matrix_world, position)
        };

        Vector3::new(self.mouse.x, self.mouse.y, 1.0)
            .unproject(&projection_matrix_inverse, &matrix_world)
            .sub(&position)
            .normalize()
    }

    /// Upstream `_customWheelEvent(event)`.
    fn custom_wheel_event(&self, event: &InputEvent) -> InputEvent {
        let mut custom = InputEvent {
            client: event.client,
            delta_y: event.delta_y,
            ..InputEvent::new(InputKind::Wheel)
        };

        match event.delta_mode {
            1 => custom.delta_y *= 16.0,  // LINE_MODE
            2 => custom.delta_y *= 100.0, // PAGE_MODE
            _ => {}
        }

        // detect if event was triggered by pinching
        if event.ctrl_key && !self.control_active {
            custom.delta_y *= 10.0;
        }

        custom
    }

    fn clamp_distance(&self, dist: f32) -> f32 {
        clamp(dist, self.min_distance, self.max_distance)
    }

    // ------------------------------------------------------------------
    // update()
    // ------------------------------------------------------------------

    fn update_internal(&mut self, world: &mut World, delta_time: Option<f32>) -> bool {
        let object_handle: ObjectHandle = self.camera.into();

        // ---- read the camera transform ---------------------------------
        let (mut position, up) = {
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

        // so camera.up is the orbit axis (computed once, like the constructor)
        if !self.quat_initialized {
            self.quat.set_from_unit_vectors(&up, &Vector3::UNIT_Y);
            self.quat_inverse = self.quat;
            self.quat_inverse.invert();
            self.quat_initialized = true;
        }

        // ---- spherical --------------------------------------------------
        let mut v = position.sub(&self.target).apply_quaternion(&self.quat);

        // angle from z-axis around y-axis
        self.spherical.set_from_vector3(&v);

        if self.auto_rotate && self.state == ControlState::None {
            self.rotate_left_internal(self.get_auto_rotation_angle(delta_time));
        }

        if self.enable_damping {
            self.spherical.theta += self.spherical_delta.theta * self.damping_factor;
            self.spherical.phi += self.spherical_delta.phi * self.damping_factor;
        } else {
            self.spherical.theta += self.spherical_delta.theta;
            self.spherical.phi += self.spherical_delta.phi;
        }

        // restrict theta to be between desired limits
        let mut min = self.min_azimuth_angle;
        let mut max = self.max_azimuth_angle;

        if min.is_finite() && max.is_finite() {
            if min < -PI {
                min += TWO_PI;
            } else if min > PI {
                min -= TWO_PI;
            }

            if max < -PI {
                max += TWO_PI;
            } else if max > PI {
                max -= TWO_PI;
            }

            if min <= max {
                self.spherical.theta = clamp(self.spherical.theta, min, max);
            } else {
                self.spherical.theta = if self.spherical.theta > (min + max) / 2.0 {
                    clamp(self.spherical.theta, min, f32::INFINITY)
                } else {
                    clamp(self.spherical.theta, f32::NEG_INFINITY, max)
                };
            }
        }

        // restrict phi to be between desired limits
        self.spherical.phi = clamp(
            self.spherical.phi,
            self.min_polar_angle,
            self.max_polar_angle,
        );

        self.spherical.make_safe();

        // move target to panned location
        if self.enable_damping {
            self.target = self
                .target
                .add(&self.pan_offset.multiply_scalar(self.damping_factor));
        } else {
            self.target = self.target.add(&self.pan_offset);
        }

        // Limit the target distance from the cursor to create a sphere around
        // the center of interest.
        self.target = self
            .target
            .sub(&self.cursor)
            .clamp_length(self.min_target_radius, self.max_target_radius)
            .add(&self.cursor);

        let mut zoom_changed = false;
        // adjust the camera position based on zoom only if we're not zooming
        // to the cursor or if it's an ortho camera (we adjust zoom later).
        if (self.zoom_to_cursor && self.perform_cursor_zoom) || is_orthographic {
            self.spherical.radius = self.clamp_distance(self.spherical.radius);
        } else {
            let prev_radius = self.spherical.radius;
            self.spherical.radius = self.clamp_distance(self.spherical.radius * self.scale);
            zoom_changed = prev_radius != self.spherical.radius;
        }

        v = v
            .set_from_spherical(&self.spherical)
            .apply_quaternion(&self.quat_inverse);

        // rotate offset back to "camera-up-vector-is-up" space
        position = self.target.add(&v);

        // Write the position back. `look_at_world` refreshes `matrix_world`
        // itself: upstream `object.lookAt` calls `updateWorldMatrix(true,
        // false)`, which only recomputes `matrix` when `matrixAutoUpdate`
        // is set, so the port must not force an update here.
        if let Some(object) = world.object_mut(object_handle) {
            object.position = position;
        }
        look_at_world(world, object_handle, self.target);

        let (quaternion, matrix_world) = {
            let Some(object) = world.object(object_handle) else {
                return false;
            };
            (object.quaternion, object.matrix_world)
        };

        if self.enable_damping {
            self.spherical_delta.theta *= 1.0 - self.damping_factor;
            self.spherical_delta.phi *= 1.0 - self.damping_factor;

            self.pan_offset = self.pan_offset.multiply_scalar(1.0 - self.damping_factor);
        } else {
            self.spherical_delta.set(0.0, 0.0, 0.0);

            self.pan_offset = Vector3::ZERO;
        }

        // adjust camera position
        if self.zoom_to_cursor && self.perform_cursor_zoom {
            let mut new_radius: Option<f32> = None;
            if is_perspective {
                // move the camera down the pointer ray; this method avoids
                // floating point error
                let prev_radius = v.length();
                let radius = self.clamp_distance(prev_radius * self.scale);
                new_radius = Some(radius);

                let radius_delta = prev_radius - radius;
                position = position.add(&self.dolly_direction.multiply_scalar(radius_delta));
                zoom_changed = radius_delta != 0.0;
            } else if is_orthographic {
                // adjust the ortho camera position based on zoom changes
                let mouse_before = Vector3::new(self.mouse.x, self.mouse.y, 0.0)
                    .unproject(&camera_state.projection_matrix_inverse, &matrix_world);

                let prev_zoom = camera_state.zoom;
                camera_state.zoom =
                    clamp(camera_state.zoom / self.scale, self.min_zoom, self.max_zoom);
                camera_state.update_projection_matrix();

                zoom_changed = prev_zoom != camera_state.zoom;

                let mouse_after = Vector3::new(self.mouse.x, self.mouse.y, 0.0)
                    .unproject(&camera_state.projection_matrix_inverse, &matrix_world);

                position = position.sub(&mouse_after).add(&mouse_before);
                new_radius = Some(v.length());
            } else {
                // WARNING: unknown camera type - zoom to cursor disabled.
                self.zoom_to_cursor = false;
            }

            // handle the placement of the target
            if let Some(new_radius) = new_radius {
                // upstream calls `object.updateMatrixWorld()` here
                if let Some(object) = world.object_mut(object_handle) {
                    object.position = position;
                    object.update_matrix();
                }
                update_object_world_matrix(&mut world.objects, object_handle, true, false, false);
                let matrix = {
                    let Some(object) = world.object(object_handle) else {
                        return false;
                    };
                    object.matrix
                };

                if self.screen_space_panning {
                    // position the orbit target in front of the new camera position
                    let direction = Vector3::new(0.0, 0.0, -1.0).transform_direction(&matrix);
                    self.target = direction.multiply_scalar(new_radius).add(&position);
                } else {
                    // get the ray and translation plane to compute target
                    let direction = Vector3::new(0.0, 0.0, -1.0).transform_direction(&matrix);
                    let ray = Ray::new(position, direction);

                    // if the camera is 20 degrees above the horizon then don't
                    // adjust the focus target to avoid extremely large values
                    if up.dot(&ray.direction).abs() < TILT_LIMIT {
                        look_at_world(world, object_handle, self.target);
                    } else {
                        let plane = Plane::from_normal_and_coplanar_point(&up, &self.target);
                        if let Some(hit) = ray.intersect_plane(&plane) {
                            self.target = hit;
                        }
                    }
                }
            }
        } else if is_orthographic {
            let prev_zoom = camera_state.zoom;
            camera_state.zoom = clamp(camera_state.zoom / self.scale, self.min_zoom, self.max_zoom);

            if prev_zoom != camera_state.zoom {
                camera_state.update_projection_matrix();
                zoom_changed = true;
            }
        }

        self.scale = 1.0;
        self.perform_cursor_zoom = false;

        // write the (possibly mutated) camera payload back
        if let Some(camera) = world.camera_mut(self.camera) {
            *camera = camera_state;
        }

        // update condition is:
        // min(camera displacement, camera rotation in radians)^2 > EPS
        // using small-angle approximation cos(x/2) = 1 - x^2 / 8
        if zoom_changed
            || self.last_position.distance_to_squared(&position) > EPS
            || 8.0 * (1.0 - self.last_quaternion.dot(&quaternion)) > EPS
            || self.last_target_position.distance_to_squared(&self.target) > EPS
        {
            self.dispatch_event_by_type("change");

            self.last_position = position;
            self.last_quaternion = quaternion;
            self.last_target_position = self.target;

            return true;
        }

        false
    }

    fn dispatch_event_by_type(&mut self, event_type: &str) {
        let mut event = Event::new(event_type);
        self.dispatcher.dispatch_event(&mut event);
    }
}

impl Default for OrbitControls {
    /// Returns [`OrbitControls::new`] with a null camera handle and no element.
    fn default() -> Self {
        Self::new(CameraHandle::from_handle(three_core::Handle::NULL), None)
    }
}

/// Orients `handle` towards `target`, mirroring upstream `object.lookAt(target)`.
///
/// The world matrix is refreshed first (upstream `lookAt` calls
/// `updateWorldMatrix(true, false)`), then the parent's world rotation is
/// removed so the resulting quaternion is local. The refresh must happen
/// *before* the parent's world matrix is read: upstream extracts the parent
/// rotation after `updateWorldMatrix` has brought the ancestors up to date.
pub(crate) fn look_at_world(world: &mut World, handle: ObjectHandle, target: Vector3) {
    update_object_world_matrix(&mut world.objects, handle, true, false, false);
    let parent_world = world
        .object(handle)
        .and_then(|object| object.parent)
        .and_then(|parent| world.world_matrix(parent).copied());
    if let Some(object) = world.object_mut(handle) {
        object.look_at(target, parent_world.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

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

    /// A scene with a single perspective camera (fov 50, aspect 1, near 0.1,
    /// far 2000) at `position`.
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

    /// A scene with a single orthographic camera (`-1..1` frustum) at
    /// `position`.
    fn ortho_scene(position: Vector3) -> (Scene, CameraHandle) {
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

    // ------------------------------------------------------------------
    // Construction / defaults
    // ------------------------------------------------------------------

    #[test]
    fn orbit_construction_defaults() {
        let (scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let controls = OrbitControls::new(camera, None);

        assert_eq!(controls.camera, camera);
        assert!(controls.enabled);
        assert_eq!(controls.state, ControlState::None);
        assert_eq!(controls.target, Vector3::ZERO);
        assert_eq!(controls.cursor, Vector3::ZERO);
        assert_eq!(controls.min_distance, 0.0);
        assert!(controls.max_distance.is_infinite());
        assert_eq!(controls.min_zoom, 0.0);
        assert!(controls.max_zoom.is_infinite());
        assert_eq!(controls.min_target_radius, 0.0);
        assert!(controls.max_target_radius.is_infinite());
        assert_eq!(controls.min_polar_angle, 0.0);
        assert_near(controls.max_polar_angle, PI, 1e-6);
        assert_eq!(controls.min_azimuth_angle, f32::NEG_INFINITY);
        assert_eq!(controls.max_azimuth_angle, f32::INFINITY);
        assert!(!controls.enable_damping);
        assert_near(controls.damping_factor, 0.05, 1e-6);
        assert!(controls.enable_zoom);
        assert_near(controls.zoom_speed, 1.0, 1e-6);
        assert!(controls.enable_rotate);
        assert_near(controls.rotate_speed, 1.0, 1e-6);
        assert_near(controls.key_rotate_speed, 1.0, 1e-6);
        assert!(controls.enable_pan);
        assert_near(controls.pan_speed, 1.0, 1e-6);
        assert!(controls.screen_space_panning);
        assert_near(controls.key_pan_speed, 7.0, 1e-6);
        assert!(!controls.zoom_to_cursor);
        assert!(!controls.auto_rotate);
        assert_near(controls.auto_rotate_speed, 2.0, 1e-6);
        assert_eq!(controls.keys, Keys::arrow_keys());
        assert_eq!(controls.mouse_buttons, MouseButtons::orbit());
        assert_eq!(controls.touches, TouchActions::orbit());
        assert_eq!(controls.target0, Vector3::ZERO);
        assert_eq!(controls.position0, Vector3::ZERO);
        assert_near(controls.zoom0, 1.0, 1e-6);
        assert!(!controls.is_connected());
        assert_eq!(controls.cursor_style(), "");
        assert_eq!(controls.get_polar_angle(), 0.0);
        assert_eq!(controls.get_azimuthal_angle(), 0.0);

        // `new` cannot read the world, so the saved state stays at defaults.
        let _ = scene;
    }

    #[test]
    fn orbit_new_with_world_snapshots_state() {
        let (scene, camera) = perspective_scene(Vector3::new(1.0, 2.0, 3.0));
        let mut scene = scene;
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.zoom = 2.5;
        }
        let controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        assert_eq!(controls.position0, Vector3::new(1.0, 2.0, 3.0));
        assert_near(controls.zoom0, 2.5, 1e-6);
        assert_eq!(controls.target0, Vector3::ZERO);
        assert!(controls.is_connected());
    }

    #[test]
    fn orbit_default_and_debug() {
        let controls = OrbitControls::default();
        assert_eq!(
            controls.camera,
            CameraHandle::from_handle(three_core::Handle::NULL)
        );
        assert!(!controls.is_connected());
        let debug = format!("{controls:?}");
        assert!(debug.contains("OrbitControls"));
    }

    #[test]
    fn orbit_shared_types() {
        // ControlState is the union of both controls' numeric states.
        assert_eq!(ControlState::None as i32, -1);
        assert_eq!(ControlState::Rotate as i32, 0);
        assert_eq!(ControlState::Dolly as i32, 1);
        assert_eq!(ControlState::Pan as i32, 2);
        assert_eq!(ControlState::TouchRotate as i32, 3);
        assert_eq!(ControlState::TouchPan as i32, 4);
        assert_eq!(ControlState::TouchDollyPan as i32, 5);
        assert_eq!(ControlState::TouchDollyRotate as i32, 6);
        assert_eq!(ControlState::Zoom as i32, 7);
        assert_eq!(ControlState::TouchZoomPan as i32, 8);
        assert_eq!(ControlState::default(), ControlState::None);

        // InputEvent constructors + modifier test.
        let wheel = InputEvent::wheel(Vector2::new(1.0, 2.0), -120.0, 0);
        assert_eq!(wheel.kind, InputKind::Wheel);
        assert_eq!(wheel.client, Vector2::new(1.0, 2.0));
        assert_eq!(wheel.delta_y, -120.0);
        assert_eq!(wheel.delta_mode, 0);
        assert!(!wheel.is_modifier());

        let mut modified = InputEvent::key(InputKind::KeyDown, "ArrowUp");
        assert_eq!(modified.code, "ArrowUp");
        assert_eq!(modified.kind, InputKind::KeyDown);
        modified.shift_key = true;
        assert!(modified.is_modifier());
        modified.shift_key = false;
        modified.meta_key = true;
        assert!(modified.is_modifier());
        modified.meta_key = false;
        modified.ctrl_key = true;
        assert!(modified.is_modifier());

        let pointer = InputEvent::pointer(InputKind::PointerDown, 7, true, Vector2::new(3.0, 4.0));
        assert_eq!(pointer.pointer_id, 7);
        assert!(pointer.is_touch);
        assert_eq!(pointer.page, Vector2::new(3.0, 4.0));

        let cloned = pointer.clone();
        assert_eq!(cloned, pointer);
        assert_eq!(InputEvent::default().kind, InputKind::None);

        // Mouse / touch maps.
        assert_eq!(MouseButtons::orbit().left, Some(MouseAction::ROTATE));
        assert_eq!(MouseButtons::orbit().middle, Some(MouseAction::DOLLY));
        assert_eq!(MouseButtons::orbit().right, Some(MouseAction::PAN));
        assert_eq!(MouseButtons::map().left, Some(MouseAction::PAN));
        assert_eq!(MouseButtons::map().right, Some(MouseAction::ROTATE));
        assert_eq!(MouseButtons::default(), MouseButtons::new(None, None, None));
        assert_eq!(TouchActions::orbit().one, Some(TouchAction::ROTATE));
        assert_eq!(TouchActions::orbit().two, Some(TouchAction::DOLLY_PAN));
        assert_eq!(TouchActions::map().one, Some(TouchAction::PAN));
        assert_eq!(TouchActions::map().two, Some(TouchAction::DOLLY_ROTATE));
        assert_eq!(TouchActions::default(), TouchActions::new(None, None));

        // DOM element defaults never divide by zero.
        let default_element = DomElement::default();
        assert_eq!(default_element.client_width, 1.0);
        assert_eq!(default_element.client_height, 1.0);
        assert_eq!(default_element.rect, DomRect::default());
        assert_eq!(
            DomElement::new(640.0, 480.0).rect,
            DomRect::new(0.0, 0.0, 640.0, 480.0)
        );
        let explicit = DomElement::with_rect(
            2.0,
            3.0,
            DomRect::new(1.0, 2.0, 3.0, 4.0),
            5.0,
            6.0,
            7.0,
            8.0,
        );
        assert_eq!(explicit.rect.left, 1.0);
        assert_eq!(explicit.page_x_offset, 5.0);
        assert_eq!(explicit.document_client_top, 8.0);
        assert_eq!(explicit.offset_width, 3.0);
        assert_eq!(explicit.offset_height, 4.0);
        assert_eq!(explicit.offset_left, 1.0);
        assert_eq!(explicit.offset_top, 2.0);
        let offset = explicit.with_offsets(10.0, 20.0, 30.0, 40.0);
        assert_eq!(offset.offset_width, 10.0);
        assert_eq!(offset.offset_top, 40.0);
    }

    // ------------------------------------------------------------------
    // update(): numerical parity
    // ------------------------------------------------------------------

    #[test]
    fn orbit_update_keeps_pose() {
        // Hard-coded parity: a camera at (0, 0, 10) looking at the origin is
        // already at rest; update() must not move it.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);

        assert!(!controls.update(&mut scene.world, 0.0));
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
        // f32 cos(PI/2) != 0, so the look-at quaternion carries a ~1e-8 error.
        let q = camera_quaternion(&scene, camera);
        assert_near(q.x, 0.0, EPS_TEST);
        assert_near(q.y, 0.0, EPS_TEST);
        assert_near(q.z, 0.0, EPS_TEST);
        assert_near(q.w, 1.0, EPS_TEST);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            10.0,
            EPS_TEST,
        );
        assert_near(controls.get_polar_angle(), PI / 2.0, EPS_TEST);
        assert_near(controls.get_azimuthal_angle(), 0.0, EPS_TEST);
    }

    #[test]
    fn orbit_rotate() {
        // Hard-coded parity: rotating left by 90 degrees moves a camera at
        // (0, 0, 10) to (-10, 0, 0) and makes it look down +X.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);

        controls.rotate_left(&mut scene.world, PI / 2.0);

        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(-10.0, 0.0, 0.0),
            EPS_TEST,
        );
        let q = camera_quaternion(&scene, camera);
        // rotationY(-90deg) = (0, -sin(45deg), 0, cos(45deg))
        assert_near(q.x, 0.0, EPS_TEST);
        assert_near(q.y, -std::f32::consts::FRAC_1_SQRT_2, EPS_TEST);
        assert_near(q.z, 0.0, EPS_TEST);
        assert_near(q.w, std::f32::consts::FRAC_1_SQRT_2, EPS_TEST);

        // rotateUp(+45deg) from phi = PI/2 gives phi = PI/4.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.rotate_up(&mut scene.world, PI / 4.0);
        assert_near(controls.get_polar_angle(), PI / 4.0, EPS_TEST);
    }

    #[test]
    fn orbit_mouse_rotate_events() {
        // Dragging 10px down on a 100px-tall element rotates by 2*PI*10/100.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            client: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::Rotate);

        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            client: Vector2::new(50.0, 60.0),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &movement);
        assert_near(
            controls.get_polar_angle(),
            PI / 2.0 - TWO_PI * 10.0 / 100.0,
            EPS_TEST,
        );

        let up = InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &up);
        assert_eq!(controls.state, ControlState::None);
    }

    #[test]
    fn orbit_zoom() {
        // Hard-coded parity: a wheel deltaY of -100 gives
        // getZoomScale = 0.95^(1*|-100*0.01|) = 0.95, so a 10-unit radius
        // becomes 9.5.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);

        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            9.5,
            EPS_TEST,
        );
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 9.5),
            EPS_TEST,
        );

        // Wheel deltaMode 1 (lines) multiplies deltaY by 16.
        let lines = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 1);
        controls.handle_event(&mut scene.world, &lines);
        let expected = 9.5 * 0.95f32.powf(1.0 * 0.16);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );

        // Wheel deltaMode 2 (pages) multiplies deltaY by 100.
        let pages = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 2);
        controls.handle_event(&mut scene.world, &pages);
        let expected = expected * 0.95f32.powf(1.0 * 1.0);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );

        // Ctrl+wheel (pinch) multiplies deltaY by 10 when no Ctrl key is
        // physically held.
        let mut pinch = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 0);
        pinch.ctrl_key = true;
        controls.handle_event(&mut scene.world, &pinch);
        let expected = expected * 0.95f32.powf(1.0 * 0.1);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_dolly_in_out_programmatic() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);

        controls.dolly_in(&mut scene.world, 0.5);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            5.0,
            EPS_TEST,
        );
        // dollyOut(0.5) divides the scale again, restoring the radius.
        controls.dolly_out(&mut scene.world, 0.5);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            10.0,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_pan() {
        // Hard-coded parity: perspective fov 50, distance 10, clientHeight 100.
        // targetDistance = 10 * tan(25deg) = 4.6630765815.
        // panLeft(2*10*4.6630765815/100) = 0.9326153163 -> target.x = -0.9326.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.pan(&mut scene.world, 10.0, 0.0);

        let expected = 10.0 * (25.0 * DEG2RAD).tan();
        let expected_x = -(2.0 * 10.0 * expected / 100.0);
        assert_near(controls.target.x, expected_x, EPS_TEST);
        assert_near(controls.target.y, 0.0, EPS_TEST);
        assert_near(controls.target.z, 0.0, EPS_TEST);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(expected_x, 0.0, 10.0),
            EPS_TEST,
        );

        // Panning up (positive deltaY) moves the target down (screen space).
        controls.pan(&mut scene.world, 0.0, 10.0);
        assert_near(controls.target.y, -expected_x, EPS_TEST);
    }

    #[test]
    fn orbit_pan_orthographic() {
        let (mut scene, camera) = ortho_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        // scale_x = (right - left) / zoom / clientWidth = 2 / 1 / 100.
        controls.pan(&mut scene.world, 100.0, 0.0);
        assert_near(controls.target.x, -2.0, EPS_TEST);
    }

    #[test]
    fn orbit_min_max_distance() {
        // minDistance: dollyIn(0.001) shrinks the radius below the limit.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.min_distance = 5.0;
        controls.dolly_in(&mut scene.world, 0.001);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            5.0,
            EPS_TEST,
        );

        // maxDistance: dollyOut(0.001) grows the radius above the limit.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.max_distance = 8.0;
        controls.dolly_out(&mut scene.world, 0.001);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            8.0,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_min_max_polar() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.min_polar_angle = PI / 4.0;
        controls.max_polar_angle = PI / 3.0;

        controls.rotate_up(&mut scene.world, PI);
        assert_near(controls.get_polar_angle(), PI / 4.0, EPS_TEST);

        controls.rotate_up(&mut scene.world, -PI);
        assert_near(controls.get_polar_angle(), PI / 3.0, EPS_TEST);
    }

    #[test]
    fn orbit_min_max_azimuth() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.min_azimuth_angle = -PI / 4.0;
        controls.max_azimuth_angle = PI / 4.0;

        // rotateLeft decreases theta.
        controls.rotate_left(&mut scene.world, PI);
        assert_near(controls.get_azimuthal_angle(), -PI / 4.0, EPS_TEST);

        controls.rotate_left(&mut scene.world, -PI);
        assert_near(controls.get_azimuthal_angle(), PI / 4.0, EPS_TEST);
    }

    #[test]
    fn orbit_azimuth_wrap_around() {
        // Upstream wraps limits into [-PI, PI] before clamping.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.min_azimuth_angle = 3.0 * PI / 2.0;
        controls.max_azimuth_angle = -3.0 * PI / 2.0;

        // min > PI -> min -= 2PI = -PI/2 ; max < -PI -> max += 2PI = PI/2.
        controls.rotate_left(&mut scene.world, PI / 2.0);
        assert_near(controls.get_azimuthal_angle(), -PI / 2.0, EPS_TEST);
        controls.rotate_left(&mut scene.world, -PI);
        assert_near(controls.get_azimuthal_angle(), PI / 2.0, EPS_TEST);
    }

    #[test]
    fn orbit_target() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.target = Vector3::new(1.0, 2.0, 3.0);

        controls.update(&mut scene.world, 0.0);

        // The camera keeps its world position; the offset is recomputed from
        // the new target (upstream `_v.copy(position).sub(target)`).
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
        let expected_distance = 54.0f32.sqrt(); // |(0,0,10) - (1,2,3)|
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected_distance,
            EPS_TEST,
        );

        // Rotating orbits around the new target at the new radius.
        controls.rotate_left(&mut scene.world, PI / 2.0);
        let position = camera_position(&scene, camera);
        assert_near(
            position.distance_to(&controls.target),
            expected_distance,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_target_radius_limit() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.cursor = Vector3::new(100.0, 0.0, 0.0);
        controls.max_target_radius = 2.0;

        controls.target = Vector3::new(100.0, 5.0, 0.0);
        controls.update(&mut scene.world, 0.0);

        // The target is clamped into the 2-unit sphere around the cursor.
        assert_near(controls.target.x, 100.0, EPS_TEST);
        assert_near(controls.target.y, 2.0, EPS_TEST);
        assert_near(controls.target.z, 0.0, EPS_TEST);
    }

    #[test]
    fn orbit_update_damping() {
        // Damping applies damping_factor of the accumulated spherical delta
        // per update and decays the accumulator by (1 - damping_factor).
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.enable_damping = true;
        controls.damping_factor = 0.5;

        // rotateLeft() itself calls update(): it applies 0.5 * (-PI/2).
        controls.rotate_left(&mut scene.world, PI / 2.0);
        assert_near(controls.get_azimuthal_angle(), -PI / 4.0, EPS_TEST);
        // The next update applies 0.5 * (-PI/2 * 0.5) = -PI/8.
        assert!(controls.update(&mut scene.world, 0.0));
        assert_near(
            controls.get_azimuthal_angle(),
            -PI / 4.0 - PI / 8.0,
            EPS_TEST,
        );
        // Third: -PI/16.
        assert!(controls.update(&mut scene.world, 0.0));
        assert_near(
            controls.get_azimuthal_angle(),
            -PI / 4.0 - PI / 8.0 - PI / 16.0,
            EPS_TEST,
        );
        // The accumulator never reaches exactly zero, so update keeps
        // reporting a change (upstream behaviour).
        assert!(controls.update(&mut scene.world, 0.0));

        // Without damping the delta is consumed by rotateLeft()'s update.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.rotate_left(&mut scene.world, PI / 2.0);
        assert_near(controls.get_azimuthal_angle(), -PI / 2.0, EPS_TEST);
        assert!(!controls.update(&mut scene.world, 0.0));
    }

    #[test]
    fn orbit_damping_pan_offset() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.enable_damping = true;
        controls.damping_factor = 0.25;

        controls.pan(&mut scene.world, 10.0, 0.0);
        let first = controls.target.x;
        assert!(first < 0.0);
        // The next update applies 25% of the remaining pan offset.
        controls.update(&mut scene.world, 0.0);
        assert!(controls.target.x < first);
    }

    #[test]
    fn orbit_auto_rotate() {
        // autoRotateSpeed = 2 -> 2*PI/60*2 = 0.20943951 rad per second.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.auto_rotate = true;
        controls.auto_rotate_speed = 2.0;

        controls.update(&mut scene.world, 1.0);
        assert_near(
            controls.get_azimuthal_angle(),
            -(TWO_PI / 60.0 * 2.0),
            EPS_TEST,
        );

        // Auto-rotation is suppressed while an interaction is active.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.auto_rotate = true;
        controls.state = ControlState::Rotate;
        controls.update(&mut scene.world, 1.0);
        assert_near(controls.get_azimuthal_angle(), 0.0, EPS_TEST);
    }

    #[test]
    fn orbit_auto_rotate_per_frame() {
        // The no-delta-time branch: 2*PI/60/60*autoRotateSpeed.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.auto_rotate = true;
        controls.auto_rotate_speed = 2.0;
        // Handler-driven updates use the no-delta-time branch.
        let wheel = InputEvent::wheel(Vector2::new(0.0, 0.0), 0.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
        assert_near(
            controls.get_azimuthal_angle(),
            -(TWO_PI / 60.0 / 60.0 * 2.0),
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_save_state_reset() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);

        controls.target = Vector3::new(1.0, 1.0, 1.0);
        controls.save_state(&scene.world);

        controls.rotate_left(&mut scene.world, PI / 2.0);
        controls.pan(&mut scene.world, 10.0, 10.0);
        controls.dolly_in(&mut scene.world, 0.5);
        controls.target = Vector3::new(9.0, 9.0, 9.0);
        assert_ne!(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0)
        );

        controls.reset(&mut scene.world);

        // `clamp_length` re-normalises the target, so compare numerically.
        assert_near(controls.target.x, 1.0, EPS_TEST);
        assert_near(controls.target.y, 1.0, EPS_TEST);
        assert_near(controls.target.z, 1.0, EPS_TEST);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
        assert_eq!(controls.state, ControlState::None);
        assert_eq!(controls.spherical_delta, Spherical::new(0.0, 0.0, 0.0));
        assert_eq!(controls.pan_offset, Vector3::ZERO);
    }

    #[test]
    fn orbit_reset_without_save_restores_construction_state() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);
        controls.rotate_left(&mut scene.world, PI / 2.0);
        controls.reset(&mut scene.world);
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 10.0),
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_key_events() {
        // ArrowUp pans up by keyPanSpeed = 7 pixels.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.listen_to_key_events();

        let up = InputEvent::key(InputKind::KeyDown, "ArrowUp");
        controls.handle_event(&mut scene.world, &up);
        let expected = 10.0 * (25.0 * DEG2RAD).tan();
        let expected_y = 2.0 * 7.0 * expected / 100.0;
        assert_near(controls.target.y, expected_y, EPS_TEST);

        // ArrowDown pans back down.
        let down = InputEvent::key(InputKind::KeyDown, "ArrowDown");
        controls.handle_event(&mut scene.world, &down);
        assert_near(controls.target.y, 0.0, EPS_TEST);

        // ArrowLeft / ArrowRight pan along the camera's X axis.
        let left = InputEvent::key(InputKind::KeyDown, "ArrowLeft");
        controls.handle_event(&mut scene.world, &left);
        assert_near(controls.target.x, -expected_y, EPS_TEST);
        let right = InputEvent::key(InputKind::KeyDown, "ArrowRight");
        controls.handle_event(&mut scene.world, &right);
        assert_near(controls.target.x, 0.0, EPS_TEST);

        // ArrowUp + shift rotates instead of panning.
        let mut shift_up = InputEvent::key(InputKind::KeyDown, "ArrowUp");
        shift_up.shift_key = true;
        let before = controls.get_polar_angle();
        controls.handle_event(&mut scene.world, &shift_up);
        assert!(controls.get_polar_angle() < before);
        assert_near(controls.target.y, 0.0, EPS_TEST);

        // Key events are ignored until listenToKeyEvents() is called.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        let up = InputEvent::key(InputKind::KeyDown, "ArrowUp");
        controls.handle_event(&mut scene.world, &up);
        assert_eq!(controls.target, Vector3::ZERO);
    }

    #[test]
    fn orbit_modifier_swaps_button_actions() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        // Left button + shift pans instead of rotating.
        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            client: Vector2::new(50.0, 50.0),
            shift_key: true,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::Pan);

        let movement = InputEvent {
            kind: InputKind::PointerMove,
            pointer_id: 1,
            client: Vector2::new(60.0, 50.0),
            shift_key: true,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &movement);
        assert!(controls.target.x < 0.0);

        let up = InputEvent {
            kind: InputKind::PointerUp,
            pointer_id: 1,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &up);

        // Right button + shift rotates.
        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            button: 2,
            client: Vector2::new(50.0, 50.0),
            shift_key: true,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::Rotate);
    }

    #[test]
    fn orbit_disabled_controls_ignore_input() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.enabled = false;

        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            client: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::None);

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            10.0,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_enable_flags_disable_actions() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.enable_rotate = false;
        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            client: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::None);

        controls.enable_rotate = true;
        controls.enable_zoom = false;
        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            10.0,
            EPS_TEST,
        );

        controls.enable_pan = false;
        let down = InputEvent {
            kind: InputKind::PointerDown,
            pointer_id: 1,
            button: 2,
            client: Vector2::new(50.0, 50.0),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::None);
    }

    #[test]
    fn orbit_touch_rotate_and_pan() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let down = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(50.0, 50.0));
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::TouchRotate);

        let movement =
            InputEvent::pointer(InputKind::PointerMove, 1, true, Vector2::new(50.0, 60.0));
        controls.handle_event(&mut scene.world, &movement);
        assert_near(
            controls.get_polar_angle(),
            PI / 2.0 - TWO_PI * 10.0 / 100.0,
            EPS_TEST,
        );

        let up = InputEvent::pointer(InputKind::PointerUp, 1, true, Vector2::new(50.0, 60.0));
        controls.handle_event(&mut scene.world, &up);
        assert_eq!(controls.state, ControlState::None);

        // One-finger pan.
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.touches = TouchActions::new(Some(TouchAction::Pan), None);
        let down = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(50.0, 50.0));
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.state, ControlState::TouchPan);
        let movement =
            InputEvent::pointer(InputKind::PointerMove, 1, true, Vector2::new(60.0, 50.0));
        controls.handle_event(&mut scene.world, &movement);
        assert!(controls.target.x < 0.0);
    }

    #[test]
    fn orbit_touch_dolly_pan() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        // Two fingers 100px apart.
        let first = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&mut scene.world, &first);
        let second =
            InputEvent::pointer(InputKind::PointerDown, 2, true, Vector2::new(100.0, 50.0));
        controls.handle_event(&mut scene.world, &second);
        assert_eq!(controls.state, ControlState::TouchDollyPan);

        // Spread to 200px: dollyDelta = (200/100)^1 = 2 -> dollyOut(2), which
        // halves the dolly scale and therefore the radius.
        let second_move =
            InputEvent::pointer(InputKind::PointerMove, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&mut scene.world, &second_move);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            5.0,
            EPS_TEST,
        );

        // Lifting one finger corrects the state to a single-finger gesture.
        let first_up = InputEvent::pointer(InputKind::PointerUp, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&mut scene.world, &first_up);
        assert_eq!(controls.state, ControlState::TouchRotate);
        let second_up =
            InputEvent::pointer(InputKind::PointerUp, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&mut scene.world, &second_up);
        assert_eq!(controls.state, ControlState::None);
    }

    #[test]
    fn orbit_touch_dolly_rotate() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.touches = TouchActions::new(None, Some(TouchAction::DollyRotate));

        let first = InputEvent::pointer(InputKind::PointerDown, 1, true, Vector2::new(0.0, 50.0));
        controls.handle_event(&mut scene.world, &first);
        let second =
            InputEvent::pointer(InputKind::PointerDown, 2, true, Vector2::new(100.0, 50.0));
        controls.handle_event(&mut scene.world, &second);
        assert_eq!(controls.state, ControlState::TouchDollyRotate);

        let second_move =
            InputEvent::pointer(InputKind::PointerMove, 2, true, Vector2::new(200.0, 50.0));
        controls.handle_event(&mut scene.world, &second_move);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            5.0,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_duplicate_pointer_is_ignored() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let down = InputEvent::pointer(InputKind::PointerDown, 1, false, Vector2::new(0.0, 0.0));
        controls.handle_event(&mut scene.world, &down);
        let duplicate =
            InputEvent::pointer(InputKind::PointerDown, 1, false, Vector2::new(0.0, 0.0));
        controls.handle_event(&mut scene.world, &duplicate);
        assert_eq!(controls.pointers.len(), 1);
    }

    #[test]
    fn orbit_orthographic_zoom() {
        let (mut scene, camera) = ortho_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);

        let zoom = scene.world.camera(camera).map_or(1.0, |cam| cam.zoom);
        assert_near(zoom, 1.0 / 0.95, EPS_TEST);
    }

    #[test]
    fn orbit_orthographic_zoom_limits() {
        // minZoom: dollyIn grows the dolly scale, shrinking zoom.
        let (mut scene, camera) = ortho_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.min_zoom = 0.5;
        controls.max_zoom = 2.0;
        controls.dolly_in(&mut scene.world, 1000.0);
        let zoom = scene.world.camera(camera).map_or(1.0, |cam| cam.zoom);
        assert_near(zoom, 0.5, EPS_TEST);

        // maxZoom: dollyOut shrinks the dolly scale, growing zoom.
        let (mut scene, camera) = ortho_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.min_zoom = 0.5;
        controls.max_zoom = 2.0;
        controls.dolly_out(&mut scene.world, 1000.0);
        let zoom = scene.world.camera(camera).map_or(1.0, |cam| cam.zoom);
        assert_near(zoom, 2.0, EPS_TEST);
    }

    #[test]
    fn orbit_zoom_to_cursor() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.zoom_to_cursor = true;

        let mut wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        wheel.client = Vector2::new(50.0, 50.0);
        controls.handle_event(&mut scene.world, &wheel);

        // Zooming to the centre of the screen keeps the camera on the +Z axis.
        assert_vec3(
            camera_position(&scene, camera),
            Vector3::new(0.0, 0.0, 9.5),
            1e-3,
        );
        assert_near(controls.target.x, 0.0, 1e-3);
        assert_near(controls.target.y, 0.0, 1e-3);
    }

    #[test]
    fn orbit_zoom_to_cursor_off_axis() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.zoom_to_cursor = true;

        // Wheel at the bottom-right corner: the target moves towards the
        // pointer's world position.
        let wheel = InputEvent::wheel(Vector2::new(100.0, 100.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);

        assert!(controls.target.x > 0.0);
        assert!(controls.target.y < 0.0);
        assert!(controls.get_distance(&scene.world).unwrap_or(0.0) < 10.0);
    }

    #[test]
    fn orbit_events_dispatch() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        let changes = Arc::new(AtomicUsize::new(0));
        let starts = Arc::new(AtomicUsize::new(0));
        let ends = Arc::new(AtomicUsize::new(0));
        let changes_clone = Arc::clone(&changes);
        let starts_clone = Arc::clone(&starts);
        let ends_clone = Arc::clone(&ends);
        let change_id = controls.add_event_listener("change", move |_event| {
            let _ = changes_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("start", move |_event| {
            let _ = starts_clone.fetch_add(1, Ordering::SeqCst);
        });
        let _ = controls.add_event_listener("end", move |_event| {
            let _ = ends_clone.fetch_add(1, Ordering::SeqCst);
        });

        assert!(controls.has_event_listener("change", change_id));
        assert!(controls.has_listeners("change"));
        assert!(!controls.has_listeners("dispose"));

        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
        assert_eq!(changes.load(Ordering::SeqCst), 1);
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(ends.load(Ordering::SeqCst), 1);

        // A no-op update dispatches nothing.
        assert!(!controls.update(&mut scene.world, 0.0));
        assert_eq!(changes.load(Ordering::SeqCst), 1);

        assert!(controls.remove_event_listener("change", change_id));
        assert!(!controls.has_event_listener("change", change_id));
        let _ = controls.update(&mut scene.world, 0.0);
        assert_eq!(changes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn orbit_dispose_and_connect() {
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.listen_to_key_events();
        controls.state = ControlState::Rotate;
        controls.control_active = true;
        controls.pointers.push(1);
        controls.pointer_positions.push((1, Vector2::new(1.0, 1.0)));

        let changes = Arc::new(AtomicUsize::new(0));
        let changes_clone = Arc::clone(&changes);
        let _ = controls.add_event_listener("change", move |_event| {
            let _ = changes_clone.fetch_add(1, Ordering::SeqCst);
        });

        controls.dispose();

        assert!(!controls.is_connected());
        assert_eq!(controls.state, ControlState::None);
        assert!(!controls.key_events_enabled);
        assert!(!controls.control_active);
        assert_eq!(controls.pointers.len(), 0);
        assert_eq!(controls.pointer_positions.len(), 0);
        assert!(!controls.has_listeners("change"));

        // Re-connecting works after dispose.
        controls.connect(element());
        assert!(controls.is_connected());
        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
        assert!(controls.get_distance(&scene.world).unwrap_or(0.0) < 10.0);
    }

    #[test]
    fn orbit_control_key_suppresses_pinch_multiplier() {
        // Upstream `_customWheelEvent` multiplies deltaY by 10 when `ctrlKey`
        // is set but the Control key was not seen being pressed
        // (`_controlActive === false`). The capture-phase keydown listener
        // attached by `connect()` sets `_controlActive`, suppressing the
        // pinch heuristic while Control is physically held.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        // Without a Control keydown, ctrlKey means "pinch" -> 10x.
        let mut pinch = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 0);
        pinch.ctrl_key = true;
        controls.handle_event(&mut scene.world, &pinch);
        let expected = 10.0 * 0.95f32.powf(1.0 * 0.1);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );

        // With the Control key held, the 10x heuristic is suppressed.
        let ctrl_down = InputEvent {
            kind: InputKind::KeyDown,
            key: "Control".to_string(),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &ctrl_down);
        let mut held = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 0);
        held.ctrl_key = true;
        controls.handle_event(&mut scene.world, &held);
        let expected = expected * 0.95f32.powf(1.0 * 0.01);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );

        // Releasing Control re-enables the heuristic.
        let ctrl_up = InputEvent {
            kind: InputKind::KeyUp,
            key: "Control".to_string(),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &ctrl_up);
        let mut pinch_again = InputEvent::wheel(Vector2::new(50.0, 50.0), -1.0, 0);
        pinch_again.ctrl_key = true;
        controls.handle_event(&mut scene.world, &pinch_again);
        let expected = expected * 0.95f32.powf(1.0 * 0.1);
        assert_near(
            controls.get_distance(&scene.world).unwrap_or(0.0),
            expected,
            EPS_TEST,
        );
    }

    #[test]
    fn orbit_control_key_requires_connection() {
        // The upstream capture-phase listeners are attached by `connect()`,
        // so a disconnected controls instance never sets `_controlActive`.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, None, &mut scene.world);

        let ctrl_down = InputEvent {
            kind: InputKind::KeyDown,
            key: "Control".to_string(),
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &ctrl_down);
        assert!(!controls.control_active);
    }

    #[test]
    fn orbit_connect_disconnects_first() {
        // Upstream `Controls.connect()` calls `disconnect()` when the controls
        // are already connected, resetting the interaction state.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        controls.listen_to_key_events();
        controls.state = ControlState::Rotate;
        controls.control_active = true;
        controls.pointers.push(1);
        controls.pointer_positions.push((1, Vector2::new(1.0, 1.0)));

        controls.connect(element());

        assert!(controls.is_connected());
        assert_eq!(controls.state, ControlState::None);
        assert!(!controls.key_events_enabled);
        assert!(!controls.control_active);
        assert!(controls.pointers.is_empty());
        assert!(controls.pointer_positions.is_empty());
    }

    #[test]
    fn controls_dispose() {
        // Acceptance test: every control releases its listeners, element and
        // input state on `dispose()` and stays usable afterwards.
        let (mut scene, camera) = perspective_scene(Vector3::new(0.0, 0.0, 10.0));

        let mut orbit = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);
        let mut trackball = crate::trackball_controls::TrackballControls::new_with_world(
            camera,
            Some(element()),
            &mut scene.world,
        );
        let mut pointer_lock = crate::pointer_lock_controls::PointerLockControls::new_with_world(
            camera,
            Some(element()),
            &mut scene.world,
        );
        let mut fly = crate::fly_controls::FlyControls::new_with_world(
            camera,
            Some(element()),
            &mut scene.world,
        );

        let changes = Arc::new(AtomicUsize::new(0));
        let orbit_changes = Arc::clone(&changes);
        let _ = orbit.add_event_listener("change", move |_event| {
            let _ = orbit_changes.fetch_add(1, Ordering::SeqCst);
        });
        let trackball_changes = Arc::clone(&changes);
        let _ = trackball.add_event_listener("change", move |_event| {
            let _ = trackball_changes.fetch_add(1, Ordering::SeqCst);
        });
        let pointer_lock_changes = Arc::clone(&changes);
        let _ = pointer_lock.add_event_listener("change", move |_event| {
            let _ = pointer_lock_changes.fetch_add(1, Ordering::SeqCst);
        });
        let fly_changes = Arc::clone(&changes);
        let _ = fly.add_event_listener("change", move |_event| {
            let _ = fly_changes.fetch_add(1, Ordering::SeqCst);
        });

        orbit.listen_to_key_events();
        orbit.state = ControlState::Rotate;
        orbit.control_active = true;
        orbit.pointers.push(1);
        orbit.pointer_positions.push((1, Vector2::new(1.0, 1.0)));
        trackball.state = ControlState::Rotate;
        trackball.key_state = ControlState::Zoom;
        pointer_lock.is_locked = true;
        fly.drag_to_look = true;
        fly.handle_event(&InputEvent::pointer(
            InputKind::PointerDown,
            1,
            false,
            Vector2::new(1.0, 1.0),
        ));
        assert_eq!(fly.status(), 1);

        orbit.dispose();
        trackball.dispose();
        pointer_lock.dispose();
        fly.dispose();

        assert!(!orbit.is_connected());
        assert!(!trackball.is_connected());
        assert!(!pointer_lock.is_connected());
        assert!(!fly.is_connected());
        assert_eq!(orbit.state, ControlState::None);
        // Upstream `TrackballControls::disconnect` does not reset the
        // interaction state (only `OrbitControls::disconnect` does).
        assert_eq!(trackball.state, ControlState::Rotate);
        assert_eq!(trackball.key_state, ControlState::Zoom);
        // Upstream `PointerLockControls::disconnect` does not reset `isLocked`.
        assert!(pointer_lock.is_locked);
        assert_eq!(orbit.pointers.len(), 0);
        assert_eq!(orbit.pointer_positions.len(), 0);
        assert_eq!(fly.status(), 1); // `dispose` does not reset the drag state
        assert!(!orbit.has_listeners("change"));
        assert!(!trackball.has_listeners("change"));
        assert!(!pointer_lock.has_listeners("change"));
        assert!(!fly.has_listeners("change"));
        assert_eq!(changes.load(Ordering::SeqCst), 0);

        // All four controls remain usable after dispose.
        let wheel = InputEvent::wheel(Vector2::new(50.0, 50.0), -100.0, 0);
        orbit.connect(element());
        orbit.handle_event(&mut scene.world, &wheel);
        assert!(orbit.get_distance(&scene.world).unwrap_or(0.0) < 10.0);

        trackball.connect(element());
        trackball.handle_event(&wheel);
        assert!(trackball.update(&mut scene.world, 0.0));

        pointer_lock.connect(element());
        pointer_lock.lock(false);
        assert!(pointer_lock.is_locked);

        fly.connect(element());
        fly.handle_event(&InputEvent::key(InputKind::KeyDown, "KeyW"));
        assert!(fly.update(&mut scene.world, 1.0));
    }

    #[test]
    fn orbit_missing_camera_is_a_noop() {
        let mut scene = Scene::new();
        let camera = CameraHandle::from_handle(three_core::Handle::new(999, 0));
        let mut controls = OrbitControls::new(camera, None);
        assert!(!controls.update(&mut scene.world, 0.0));
        assert_eq!(controls.get_distance(&scene.world), None);
        controls.pan(&mut scene.world, 10.0, 10.0);
        controls.dolly_in(&mut scene.world, 0.5);
        controls.rotate_left(&mut scene.world, 1.0);
        controls.reset(&mut scene.world);
        let wheel = InputEvent::wheel(Vector2::new(0.0, 0.0), -100.0, 0);
        controls.handle_event(&mut scene.world, &wheel);
    }

    #[test]
    fn orbit_unknown_camera_type_disables_zoom_and_pan() {
        // A camera payload whose kind is neither perspective nor orthographic
        // (e.g. an array camera) disables dolly/zoom and pan, like upstream.
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.kind = CameraKind::Array;
        }
        let mut controls = OrbitControls::new_with_world(camera, Some(element()), &mut scene.world);

        controls.dolly_in(&mut scene.world, 0.5);
        assert!(!controls.enable_zoom);
        controls.pan(&mut scene.world, 10.0, 10.0);
        assert!(!controls.enable_pan);
    }

    #[test]
    fn orbit_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<OrbitControls>();
        assert_send_sync::<InputEvent>();
        assert_send_sync::<ControlState>();
        assert_send_sync::<DomElement>();
    }
}
