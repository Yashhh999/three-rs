//! winit event adapters — translate winit window / device events into the
//! input-agnostic [`InputEvent`] values consumed by the controls.
//!
//! # Why an adapter
//!
//! Upstream controls are DOM `EventDispatcher`s: they listen for
//! `pointerdown`, `wheel`, `keydown`, ... on a canvas element. `three-rs` has
//! no DOM, so the controls consume [`InputEvent`] values instead (see
//! [`crate::orbit_controls`]). This module is the bridge for native windows:
//! it folds winit's stateless event stream (`WindowEvent::PointerMoved`,
//! `WindowEvent::ModifiersChanged`, ...) into the same stateful DOM event
//! sequence a browser would have produced.
//!
//! # What is translated
//!
//! | winit | DOM | [`InputKind`] |
//! | --- | --- | --- |
//! | `PointerMoved` | `pointermove` | [`InputKind::PointerMove`] |
//! | `PointerButton` (`Pressed`) | `pointerdown` | [`InputKind::PointerDown`] |
//! | `PointerButton` (`Released`) | `pointerup` | [`InputKind::PointerUp`] |
//! | `MouseWheel` (`Moved`) | `wheel` | [`InputKind::Wheel`] |
//! | `KeyboardInput` (`Pressed`) | `keydown` | [`InputKind::KeyDown`] |
//! | `KeyboardInput` (`Released`) | `keyup` | [`InputKind::KeyUp`] |
//! | `DeviceEvent::PointerMotion` | `mousemove` (`movementX/Y`) | [`InputKind::MouseMove`] |
//! | `DeviceEvent::MouseWheel` | `wheel` | [`InputKind::Wheel`] |
//! | `DeviceEvent::Key` | `keydown` / `keyup` | [`InputKind::KeyDown`] / [`InputKind::KeyUp`] |
//! | `ModifiersChanged` | *(state)* | — |
//! | `Focused` | *(state)* | — |
//! | `ScaleFactorChanged` | *(state)* | — |
//! | app-owned pointer lock | `pointerlockchange` | [`InputKind::PointerLockChange`] |
//!
//! Everything else (lifecycle, resize, IME, drag & drop, gestures) is ignored
//! or folded into the adapter state.
//!
//! # Coordinate spaces
//!
//! winit reports window-relative **physical** pixels. The controls expect DOM
//! **CSS** pixels: `clientX/Y` are viewport-relative and `pageX/Y` add the
//! document scroll offsets. [`WinitEventAdapter`] divides by the window scale
//! factor (`Window::scale_factor()`) and adds [`DomElement::page_x_offset`] /
//! [`DomElement::page_y_offset`].
//!
//! # Pointer identity
//!
//! DOM `pointerId`s are unique for the lifetime of a pointer. The mouse is
//! always [`MOUSE_POINTER_ID`] (`1`, the browser convention); every touch
//! finger gets a fresh id from [`FingerTable`] because winit reuses
//! [`FingerId`]s after the finger lifts.
//!
//! # Pointer lock
//!
//! winit has no pointer-lock event (the app owns `CursorGrabMode`). Call
//! [`WinitEventAdapter::set_pointer_locked`] when the grab mode changes; it
//! synthesizes the [`InputKind::PointerLockChange`] event that
//! [`crate::PointerLockControls`] expects. Raw relative motion arrives as
//! [`DeviceEvent::PointerMotion`] and is translated to [`InputKind::MouseMove`]
//! with [`InputEvent::movement`] set.
//!
//! # Application handler
//!
//! [`WinitEventApplication`] is a ready-made
//! [`winit::application::ApplicationHandler`] that routes every event through a
//! [`WinitEventAdapter`] into a callback and records the lifecycle signals
//! (`CloseRequested`, `RedrawRequested`, `SurfaceResized`) separately.
//!
//! ```ignore
//! let mut app = WinitEventApplication::new(
//!     WinitEventAdapter::new(DomElement::new(800.0, 600.0), 1.0),
//!     |event| controls.handle_event(&mut world, &event),
//! );
//! event_loop.run_app(app)?;
//! ```

use std::mem;

use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{
    ButtonSource, DeviceEvent, DeviceId, FingerId, MouseButton, MouseScrollDelta, PointerSource,
    TouchPhase, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, ModifiersState, PhysicalKey};
use winit::window::WindowId;

use three_math::Vector2;

use crate::orbit_controls::{DomElement, InputEvent, InputKind};

/// DOM `pointerId` of the mouse.
///
/// Browsers report `1` for the primary mouse pointer; `three-rs` keeps that
/// convention so mouse-driven [`InputEvent`]s are indistinguishable from DOM
/// ones. Touch ids are allocated from `2` upwards by [`FingerTable`].
pub const MOUSE_POINTER_ID: i32 = 1;

/// Converts a winit [`MouseButton`] to the DOM `MouseEvent.button` value.
///
/// DOM numbering is `0` = left, `1` = middle, `2` = right, `3` = back,
/// `4` = forward. winit numbers the same buttons `Left = 0`, `Right = 1`,
/// `Middle = 2`, so the middle/right pair is swapped. Buttons without a DOM
/// equivalent map to `-1`, the [`InputEvent::button`] "none" value.
#[inline]
#[must_use]
pub const fn dom_button(button: MouseButton) -> i32 {
    match button {
        MouseButton::Left => 0,
        MouseButton::Middle => 1,
        MouseButton::Right => 2,
        MouseButton::Back => 3,
        MouseButton::Forward => 4,
        _ => -1,
    }
}

/// Converts a winit [`PhysicalKey`] to the DOM `KeyboardEvent.code` string.
///
/// winit's [`winit::keyboard::KeyCode`] `Display` impl already produces the
/// W3C UI Events `code` value (`"KeyW"`, `"Digit1"`, `"ArrowUp"`, ...), so the
/// conversion is a formatting operation. Unidentified physical keys map to
/// `"Unidentified"`.
#[inline]
#[must_use]
pub fn dom_code(physical_key: PhysicalKey) -> String {
    match physical_key {
        PhysicalKey::Code(code) => code.to_string(),
        PhysicalKey::Unidentified(_) => String::from("Unidentified"),
    }
}

/// Converts a winit logical [`Key`] to the DOM `KeyboardEvent.key` string.
///
/// * [`Key::Character`] is the produced character (`"a"`, `"A"`, `" "`, ...).
/// * [`Key::Named`] is the W3C named key (`"Enter"`, `"ArrowUp"`, ...).
/// * [`Key::Dead`] is `"Dead"`; [`Key::Unidentified`] is `"Unidentified"`.
#[inline]
#[must_use]
pub fn dom_key(logical_key: &Key) -> String {
    match logical_key {
        Key::Named(named) => named.to_string(),
        Key::Character(character) => character.to_string(),
        Key::Dead(_) => String::from("Dead"),
        Key::Unidentified(_) => String::from("Unidentified"),
    }
}

/// Converts a winit [`MouseScrollDelta`] to the DOM `WheelEvent.deltaY` /
/// `deltaMode` pair.
///
/// * [`MouseScrollDelta::LineDelta`] is line mode (`deltaMode == 1`).
/// * [`MouseScrollDelta::PixelDelta`] is pixel mode (`deltaMode == 0`).
///
/// The horizontal component is dropped: [`InputEvent`] only models `deltaY`
/// (the controls only consume vertical scrolling). DOM has no page mode, so
/// `deltaMode == 2` is never produced. Unknown future variants map to
/// `(0.0, 0)`.
#[inline]
#[must_use]
pub fn scroll_delta(delta: MouseScrollDelta) -> (f32, u8) {
    match delta {
        MouseScrollDelta::LineDelta(_, y) => (y, 1),
        MouseScrollDelta::PixelDelta(position) => (position.y as f32, 0),
        _ => (0.0, 0),
    }
}

/// Extracts the DOM modifier flags from a winit [`ModifiersState`].
///
/// Returns `(ctrl_key, meta_key, shift_key, alt_key)` — the field order of
/// [`InputEvent`].
#[inline]
#[must_use]
pub fn modifier_flags(modifiers: ModifiersState) -> (bool, bool, bool, bool) {
    (
        modifiers.control_key(),
        modifiers.meta_key(),
        modifiers.shift_key(),
        modifiers.alt_key(),
    )
}

/// Converts a [`ButtonSource`] to the DOM `button` value.
///
/// Touch pointers report `0` (the DOM `pointerdown` button for touch is always
/// left); tablet tools map through their [`MouseButton`] equivalent; anything
/// unidentified reports `-1`.
fn button_source_to_dom(button: &ButtonSource) -> i32 {
    match button {
        ButtonSource::Mouse(mouse) => dom_button(*mouse),
        ButtonSource::Touch { .. } => 0,
        ButtonSource::TabletTool { button, .. } => {
            let mouse: Option<MouseButton> = (*button).into();
            mouse.map_or(-1, dom_button)
        }
        _ => -1,
    }
}

/// Maps winit [`FingerId`]s to DOM-style `pointerId`s.
///
/// DOM `pointerId`s are unique for the lifetime of a pointer and are not
/// reused while the page lives. winit [`FingerId`]s *are* reused by the OS
/// after a finger lifts, so the table allocates a fresh DOM id for every new
/// finger and keeps the mapping for the life of the adapter. Ids are allocated
/// monotonically from [`MOUSE_POINTER_ID`] + 1.
#[derive(Clone, Debug)]
pub struct FingerTable {
    /// Next DOM `pointerId` to allocate.
    next: i32,
    /// Allocated `(finger, pointerId)` mappings, oldest first.
    map: Vec<(FingerId, i32)>,
}

impl FingerTable {
    /// Creates an empty table. The mouse is [`MOUSE_POINTER_ID`]; touch ids
    /// are allocated from `2` upwards.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next: MOUSE_POINTER_ID + 1,
            map: Vec::new(),
        }
    }

    /// Returns the DOM `pointerId` for `finger`, allocating one on first use.
    #[must_use]
    pub fn pointer_id(&mut self, finger: FingerId) -> i32 {
        if let Some((_, id)) = self.map.iter().find(|(mapped, _)| *mapped == finger) {
            return *id;
        }
        let id = self.next;
        self.next += 1;
        self.map.push((finger, id));
        id
    }

    /// Returns the number of mapped fingers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` when no finger has been mapped yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl Default for FingerTable {
    /// Returns an empty table (same as [`FingerTable::new`]).
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful translator from winit events to [`InputEvent`] values.
///
/// A browser dispatches DOM events with *state*: the modifier keys currently
/// held, the last pointer position, the pointer-lock state and the identity of
/// each touch finger. winit delivers the same information as separate events
/// (`ModifiersChanged`, `PointerMoved`, ...). [`WinitEventAdapter`] folds that
/// state together so a sequence of winit events translates into the same
/// sequence of [`InputEvent`] values a DOM canvas would have produced.
///
/// ```ignore
/// let mut adapter = WinitEventAdapter::new(DomElement::new(800.0, 600.0), 1.0);
/// for event in window_events() {
///     if let Some(input) = adapter.translate_window_event(&event) {
///         controls.handle_event(&mut world, &input);
///     }
/// }
/// ```
#[derive(Clone, Debug)]
pub struct WinitEventAdapter {
    /// Current modifier state (from `WindowEvent::ModifiersChanged`).
    modifiers: ModifiersState,
    /// Window scale factor: physical pixels → CSS pixels.
    scale_factor: f64,
    /// Metrics of the element the controls are attached to.
    dom_element: DomElement,
    /// Last pointer position in CSS pixels (DOM `clientX` / `clientY`).
    client: Vector2,
    /// Whether the pointer is locked (raw relative motion).
    pointer_locked: bool,
    /// Whether the window has focus.
    focused: bool,
    /// Touch finger → DOM `pointerId` table.
    fingers: FingerTable,
}

impl WinitEventAdapter {
    /// Creates an adapter for `dom_element` and window `scale_factor`
    /// (`Window::scale_factor()`).
    ///
    /// A non-positive `scale_factor` is treated as `1.0` so divisions never
    /// produce `NaN` / infinities.
    #[must_use]
    pub fn new(dom_element: DomElement, scale_factor: f64) -> Self {
        Self {
            modifiers: ModifiersState::default(),
            scale_factor: if scale_factor > 0.0 {
                scale_factor
            } else {
                1.0
            },
            dom_element,
            client: Vector2::ZERO,
            pointer_locked: false,
            focused: false,
            fingers: FingerTable::new(),
        }
    }

    /// Updates the window scale factor (`WindowEvent::ScaleFactorChanged`).
    ///
    /// A non-positive value is treated as `1.0`.
    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        self.scale_factor = if scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        };
    }

    /// Returns the window scale factor.
    #[inline]
    #[must_use]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// Replaces the element metrics (call when the canvas is resized).
    pub fn set_dom_element(&mut self, dom_element: DomElement) {
        self.dom_element = dom_element;
    }

    /// Returns the element metrics.
    #[inline]
    #[must_use]
    pub fn dom_element(&self) -> DomElement {
        self.dom_element
    }

    /// Records a pointer-lock transition and returns the synthesized
    /// `pointerlockchange` event.
    ///
    /// Returns `None` when the state did not change (DOM dispatches no event
    /// for a redundant lock request).
    #[must_use]
    pub fn set_pointer_locked(&mut self, locked: bool) -> Option<InputEvent> {
        if self.pointer_locked == locked {
            return None;
        }
        self.pointer_locked = locked;
        Some(InputEvent {
            kind: InputKind::PointerLockChange,
            locked,
            ..InputEvent::default()
        })
    }

    /// Returns whether the pointer is locked.
    #[inline]
    #[must_use]
    pub fn is_pointer_locked(&self) -> bool {
        self.pointer_locked
    }

    /// Records the window focus state (`WindowEvent::Focused`).
    pub fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    /// Returns whether the window has focus.
    #[inline]
    #[must_use]
    pub fn is_focused(&self) -> bool {
        self.focused
    }

    /// Returns the current modifier state.
    #[inline]
    #[must_use]
    pub fn modifiers(&self) -> ModifiersState {
        self.modifiers
    }

    /// Returns the last pointer position in CSS pixels.
    #[inline]
    #[must_use]
    pub fn client_position(&self) -> Vector2 {
        self.client
    }

    /// Translates one [`WindowEvent`].
    ///
    /// Returns `None` for events that carry no DOM input: lifecycle
    /// (`CloseRequested`, `Destroyed`, `RedrawRequested`), resize
    /// (`SurfaceResized`, `Moved`), focus / modifier / scale-factor
    /// bookkeeping, IME, drag & drop, touchpad gestures and synthetic key
    /// events (winit generates those when focus changes; a browser would not
    /// dispatch them to the page).
    ///
    /// `PointerEntered` updates the remembered pointer position but produces
    /// no event (DOM `pointerenter` / `pointerleave` are not consumed by any
    /// control).
    ///
    /// Key repeat, key location and IME text are not modelled by
    /// [`InputEvent`] and are dropped. `pointercancel` has no winit equivalent;
    /// the app synthesizes [`InputKind::PointerCancel`] when it knows the OS
    /// cancelled a touch.
    #[must_use]
    pub fn translate_window_event(&mut self, event: &WindowEvent) -> Option<InputEvent> {
        match event {
            WindowEvent::Focused(focused) => {
                self.focused = *focused;
                None
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                None
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.set_scale_factor(*scale_factor);
                None
            }
            WindowEvent::PointerEntered { position, .. } => {
                self.client = self.to_client(*position);
                None
            }
            WindowEvent::PointerLeft { .. } => None,
            WindowEvent::PointerMoved {
                position, source, ..
            } => {
                let client = self.to_client(*position);
                let page = self.to_page(*position);
                let (pointer_id, is_touch) = self.pointer_identity(source);
                self.client = client;
                let mut input = InputEvent {
                    kind: InputKind::PointerMove,
                    pointer_id,
                    is_touch,
                    client,
                    page,
                    ..InputEvent::default()
                };
                self.apply_modifiers(&mut input);
                Some(input)
            }
            WindowEvent::PointerButton {
                state,
                position,
                button,
                ..
            } => {
                let client = self.to_client(*position);
                let page = self.to_page(*position);
                let (pointer_id, is_touch) = match button {
                    ButtonSource::Touch { finger_id, .. } => {
                        (self.fingers.pointer_id(*finger_id), true)
                    }
                    _ => (MOUSE_POINTER_ID, false),
                };
                self.client = client;
                let mut input = InputEvent {
                    kind: if state.is_pressed() {
                        InputKind::PointerDown
                    } else {
                        InputKind::PointerUp
                    },
                    pointer_id,
                    is_touch,
                    button: button_source_to_dom(button),
                    client,
                    page,
                    ..InputEvent::default()
                };
                self.apply_modifiers(&mut input);
                Some(input)
            }
            WindowEvent::MouseWheel { delta, phase, .. } => {
                // DOM has no gesture phase: only the continuous phase maps to
                // a `wheel` event (Windows emits one `Moved` per wheel tick;
                // macOS touchpad gestures are `Started` + `Moved` * n + `Ended`).
                if *phase != TouchPhase::Moved {
                    return None;
                }
                let (delta_y, delta_mode) = scroll_delta(*delta);
                let mut input = InputEvent::wheel(self.client, delta_y, delta_mode);
                self.apply_modifiers(&mut input);
                Some(input)
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                if *is_synthetic {
                    return None;
                }
                let mut input = InputEvent {
                    kind: if event.state.is_pressed() {
                        InputKind::KeyDown
                    } else {
                        InputKind::KeyUp
                    },
                    code: dom_code(event.physical_key),
                    key: dom_key(&event.logical_key),
                    ..InputEvent::default()
                };
                self.apply_modifiers(&mut input);
                Some(input)
            }
            _ => None,
        }
    }

    /// Translates one raw [`DeviceEvent`] (unfiltered, focus-independent
    /// input).
    ///
    /// * [`DeviceEvent::PointerMotion`] → [`InputKind::MouseMove`] with
    ///   [`InputEvent::movement`] set (the pointer-lock path).
    /// * [`DeviceEvent::MouseWheel`] → [`InputKind::Wheel`] at the last known
    ///   pointer position.
    /// * [`DeviceEvent::Key`] → [`InputKind::KeyDown`] / [`InputKind::KeyUp`]
    ///   with the physical `code` and `"Unidentified"` as the logical `key`
    ///   (raw events carry no layout-dependent key).
    /// * [`DeviceEvent::Button`] (gamepad buttons) is ignored.
    ///
    /// The caller decides which stream to feed: when the pointer is *not*
    /// locked, prefer [`WinitEventAdapter::translate_window_event`] (DOM
    /// `pointermove`); when it *is* locked, feed the raw motion instead.
    #[must_use]
    pub fn translate_device_event(&mut self, event: &DeviceEvent) -> Option<InputEvent> {
        match event {
            DeviceEvent::PointerMotion { delta } => {
                let mut input = InputEvent {
                    kind: InputKind::MouseMove,
                    client: self.client,
                    page: self.page_from_client(self.client),
                    movement: Vector2::new(delta.0 as f32, delta.1 as f32),
                    ..InputEvent::default()
                };
                self.apply_modifiers(&mut input);
                Some(input)
            }
            DeviceEvent::MouseWheel { delta } => {
                let (delta_y, delta_mode) = scroll_delta(*delta);
                let mut input = InputEvent::wheel(self.client, delta_y, delta_mode);
                self.apply_modifiers(&mut input);
                Some(input)
            }
            DeviceEvent::Key(key) => {
                let mut input = InputEvent {
                    kind: if key.state.is_pressed() {
                        InputKind::KeyDown
                    } else {
                        InputKind::KeyUp
                    },
                    code: dom_code(key.physical_key),
                    key: String::from("Unidentified"),
                    ..InputEvent::default()
                };
                self.apply_modifiers(&mut input);
                Some(input)
            }
            _ => None,
        }
    }

    /// Converts a physical-window position to DOM `clientX` / `clientY`
    /// (CSS pixels, viewport-relative).
    #[inline]
    fn to_client(&self, position: PhysicalPosition<f64>) -> Vector2 {
        let scale = if self.scale_factor > 0.0 {
            self.scale_factor
        } else {
            1.0
        };
        Vector2::new((position.x / scale) as f32, (position.y / scale) as f32)
    }

    /// Converts a DOM `clientX` / `clientY` position to `pageX` / `pageY`
    /// (CSS pixels, document-relative).
    #[inline]
    fn page_from_client(&self, client: Vector2) -> Vector2 {
        Vector2::new(
            client.x + self.dom_element.page_x_offset,
            client.y + self.dom_element.page_y_offset,
        )
    }

    /// Converts a physical-window position to DOM `pageX` / `pageY`.
    #[inline]
    fn to_page(&self, position: PhysicalPosition<f64>) -> Vector2 {
        self.page_from_client(self.to_client(position))
    }

    /// Applies the current modifier state to `input`.
    #[inline]
    fn apply_modifiers(&self, input: &mut InputEvent) {
        let (ctrl_key, meta_key, shift_key, alt_key) = modifier_flags(self.modifiers);
        input.ctrl_key = ctrl_key;
        input.meta_key = meta_key;
        input.shift_key = shift_key;
        input.alt_key = alt_key;
    }

    /// Returns the DOM `(pointerId, is_touch)` identity of a winit pointer
    /// source. Tablet tools and unidentified sources are treated as mouse.
    #[inline]
    fn pointer_identity(&mut self, source: &PointerSource) -> (i32, bool) {
        match source {
            PointerSource::Touch { finger_id, .. } => (self.fingers.pointer_id(*finger_id), true),
            _ => (MOUSE_POINTER_ID, false),
        }
    }
}

impl Default for WinitEventAdapter {
    /// Returns an adapter with a `1x1` element, scale factor `1.0` and no
    /// recorded state.
    fn default() -> Self {
        Self::new(DomElement::default(), 1.0)
    }
}

/// Lifecycle signals produced by [`WinitEventApplication`].
///
/// These are *not* forwarded to the input callback: they drive the event loop
/// itself. Call [`WinitEventApplication::take_state`] once per frame (or once
/// per event) to consume them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinitAppState {
    /// `WindowEvent::CloseRequested` was seen; the app should exit the loop.
    pub close_requested: bool,
    /// `WindowEvent::RedrawRequested` was seen; the app should render a frame.
    pub redraw_requested: bool,
    /// The window surface was resized (physical pixels).
    pub resized: Option<PhysicalSize<u32>>,
}

/// A [`winit::application::ApplicationHandler`] that translates every window
/// and device event into [`InputEvent`] values and forwards them to `handler`.
///
/// Lifecycle events are recorded in [`WinitEventApplication::state`] instead of
/// being forwarded: `CloseRequested`, `RedrawRequested` and `SurfaceResized`.
/// Everything else goes through the inner [`WinitEventAdapter`].
///
/// ```ignore
/// let mut app = WinitEventApplication::new(
///     WinitEventAdapter::new(DomElement::new(800.0, 600.0), 1.0),
///     |event| controls.handle_event(&mut world, &event),
/// );
/// event_loop.run_app(app)?;
/// ```
pub struct WinitEventApplication<H> {
    /// The stateful event translator.
    adapter: WinitEventAdapter,
    /// Receives every translated [`InputEvent`].
    handler: H,
    /// Lifecycle signals accumulated since the last `take_state`.
    state: WinitAppState,
}

impl<H> WinitEventApplication<H>
where
    H: FnMut(&InputEvent),
{
    /// Creates an application with `adapter` and `handler`.
    #[must_use]
    pub fn new(adapter: WinitEventAdapter, handler: H) -> Self {
        Self {
            adapter,
            handler,
            state: WinitAppState::default(),
        }
    }

    /// Returns the inner adapter.
    #[inline]
    #[must_use]
    pub fn adapter(&self) -> &WinitEventAdapter {
        &self.adapter
    }

    /// Returns a mutable reference to the inner adapter (e.g. to update the
    /// element metrics on resize).
    pub fn adapter_mut(&mut self) -> &mut WinitEventAdapter {
        &mut self.adapter
    }

    /// Returns the lifecycle signals accumulated since the last
    /// [`WinitEventApplication::take_state`].
    #[inline]
    #[must_use]
    pub fn state(&self) -> &WinitAppState {
        &self.state
    }

    /// Consumes the accumulated lifecycle signals, leaving the default.
    #[must_use]
    pub fn take_state(&mut self) -> WinitAppState {
        mem::take(&mut self.state)
    }

    /// Routes one window event: lifecycle signals are recorded, everything
    /// else is translated and forwarded to the handler.
    fn route_window_event(&mut self, event: WindowEvent) {
        match &event {
            WindowEvent::CloseRequested => self.state.close_requested = true,
            WindowEvent::RedrawRequested => self.state.redraw_requested = true,
            WindowEvent::SurfaceResized(size) => self.state.resized = Some(*size),
            _ => {
                if let Some(input) = self.adapter.translate_window_event(&event) {
                    (self.handler)(&input);
                }
            }
        }
    }

    /// Routes one device event through the adapter into the handler.
    fn route_device_event(&mut self, event: DeviceEvent) {
        if let Some(input) = self.adapter.translate_device_event(&event) {
            (self.handler)(&input);
        }
    }
}

impl<H> ApplicationHandler for WinitEventApplication<H>
where
    H: FnMut(&InputEvent),
{
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn window_event(
        &mut self,
        _event_loop: &dyn ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        self.route_window_event(event);
    }

    fn device_event(
        &mut self,
        _event_loop: &dyn ActiveEventLoop,
        _device_id: Option<DeviceId>,
        event: DeviceEvent,
    ) {
        self.route_device_event(event);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use winit::event::{
        ElementState, KeyEvent, RawKeyEvent, ScrollSource, SurfaceSizeWriter, TouchPhase,
    };
    use winit::keyboard::{KeyCode, KeyLocation, NamedKey, NativeKey, NativeKeyCode};

    use three_math::Vector2;

    use super::*;
    use crate::orbit_controls::DomRect;

    /// Builds a `KeyEvent` with the given physical / logical keys and state.
    fn key_event(physical: KeyCode, logical: Key, state: ElementState) -> KeyEvent {
        KeyEvent {
            physical_key: PhysicalKey::Code(physical),
            logical_key: logical,
            text: None,
            location: KeyLocation::Standard,
            state,
            repeat: false,
            text_with_all_modifiers: None,
            key_without_modifiers: Key::Unidentified(NativeKey::Unidentified),
        }
    }

    /// Builds a mouse `PointerMoved` event at physical `position`.
    fn pointer_moved(position: PhysicalPosition<f64>) -> WindowEvent {
        WindowEvent::PointerMoved {
            device_id: None,
            position,
            primary: true,
            source: PointerSource::Mouse,
        }
    }

    /// Builds a mouse `PointerButton` event at physical `position`.
    fn pointer_button(
        state: ElementState,
        position: PhysicalPosition<f64>,
        button: MouseButton,
    ) -> WindowEvent {
        WindowEvent::PointerButton {
            device_id: None,
            state,
            position,
            primary: true,
            button: ButtonSource::Mouse(button),
            is_macos_activation_click: false,
        }
    }

    /// Builds a `MouseWheel` event with the given delta and phase.
    fn mouse_wheel(delta: MouseScrollDelta, phase: TouchPhase) -> WindowEvent {
        WindowEvent::MouseWheel {
            device_id: None,
            delta,
            phase,
            source: ScrollSource::Unknown,
        }
    }

    // ------------------------------------------------------------------
    // Acceptance
    // ------------------------------------------------------------------

    /// Acceptance test `winit_event_adapter`: a full pointer + wheel +
    /// keyboard sequence translates into the DOM event stream the controls
    /// expect, with correct CSS-pixel coordinates and modifier state.
    #[test]
    fn winit_event_adapter() {
        let mut adapter = WinitEventAdapter::new(DomElement::new(800.0, 600.0), 2.0);

        // Modifier bookkeeping produces no event but is folded into later ones.
        let modifiers = WindowEvent::ModifiersChanged(ModifiersState::CONTROL.into());
        assert_eq!(adapter.translate_window_event(&modifiers), None);

        // pointermove: physical (100, 200) @ 2x => CSS (50, 100).
        let moved = adapter
            .translate_window_event(&pointer_moved(PhysicalPosition::new(100.0, 200.0)))
            .expect("pointermove must translate");
        assert_eq!(moved.kind, InputKind::PointerMove);
        assert_eq!(moved.pointer_id, MOUSE_POINTER_ID);
        assert!(!moved.is_touch);
        assert_eq!(moved.client, Vector2::new(50.0, 100.0));
        assert_eq!(moved.page, Vector2::new(50.0, 100.0));
        assert!(moved.ctrl_key);
        assert!(!moved.meta_key);
        assert!(!moved.shift_key);
        assert!(!moved.alt_key);

        // pointerdown (left button).
        let down = adapter
            .translate_window_event(&pointer_button(
                ElementState::Pressed,
                PhysicalPosition::new(100.0, 200.0),
                MouseButton::Left,
            ))
            .expect("pointerdown must translate");
        assert_eq!(down.kind, InputKind::PointerDown);
        assert_eq!(down.button, 0);
        assert_eq!(down.pointer_id, MOUSE_POINTER_ID);

        // pointerup.
        let up = adapter
            .translate_window_event(&pointer_button(
                ElementState::Released,
                PhysicalPosition::new(100.0, 200.0),
                MouseButton::Left,
            ))
            .expect("pointerup must translate");
        assert_eq!(up.kind, InputKind::PointerUp);

        // wheel: LineDelta(-3) => deltaMode 1, deltaY -3, client = last position.
        let wheel = adapter
            .translate_window_event(&mouse_wheel(
                MouseScrollDelta::LineDelta(0.0, -3.0),
                TouchPhase::Moved,
            ))
            .expect("wheel must translate");
        assert_eq!(wheel.kind, InputKind::Wheel);
        assert_eq!(wheel.delta_y, -3.0);
        assert_eq!(wheel.delta_mode, 1);
        assert_eq!(wheel.client, Vector2::new(50.0, 100.0));
        assert!(wheel.ctrl_key);

        // keydown / keyup.
        let key_down = adapter
            .translate_window_event(&WindowEvent::KeyboardInput {
                device_id: None,
                event: key_event(
                    KeyCode::KeyW,
                    Key::Character("w".into()),
                    ElementState::Pressed,
                ),
                is_synthetic: false,
            })
            .expect("keydown must translate");
        assert_eq!(key_down.kind, InputKind::KeyDown);
        assert_eq!(key_down.code, "KeyW");
        assert_eq!(key_down.key, "w");
        assert!(key_down.ctrl_key);

        let key_up = adapter
            .translate_window_event(&WindowEvent::KeyboardInput {
                device_id: None,
                event: key_event(
                    KeyCode::KeyW,
                    Key::Character("w".into()),
                    ElementState::Released,
                ),
                is_synthetic: false,
            })
            .expect("keyup must translate");
        assert_eq!(key_up.kind, InputKind::KeyUp);

        // Adapter state is observably updated.
        assert_eq!(adapter.client_position(), Vector2::new(50.0, 100.0));
        assert_eq!(adapter.modifiers(), ModifiersState::CONTROL);
        assert!(!adapter.is_pointer_locked());
        assert!(!adapter.is_focused());
    }

    // ------------------------------------------------------------------
    // Pointer identity
    // ------------------------------------------------------------------

    #[test]
    fn touch_finger_ids_are_stable_and_unique() {
        let mut adapter = WinitEventAdapter::default();
        let finger_a = FingerId::from_raw(7);
        let finger_b = FingerId::from_raw(9);

        let touch_down = |finger: FingerId| WindowEvent::PointerButton {
            device_id: None,
            state: ElementState::Pressed,
            position: PhysicalPosition::new(10.0, 10.0),
            primary: true,
            button: ButtonSource::Touch {
                finger_id: finger,
                force: None,
            },
            is_macos_activation_click: false,
        };

        let a_down = adapter
            .translate_window_event(&touch_down(finger_a))
            .expect("finger A down");
        let b_down = adapter
            .translate_window_event(&touch_down(finger_b))
            .expect("finger B down");

        assert!(a_down.is_touch);
        assert!(b_down.is_touch);
        assert_ne!(a_down.pointer_id, b_down.pointer_id);
        assert_eq!(a_down.button, 0);
        assert_eq!(b_down.button, 0);

        // The same finger keeps its id across moves and releases.
        let a_move = adapter
            .translate_window_event(&WindowEvent::PointerMoved {
                device_id: None,
                position: PhysicalPosition::new(20.0, 20.0),
                primary: false,
                source: PointerSource::Touch {
                    finger_id: finger_a,
                    force: None,
                },
            })
            .expect("finger A move");
        assert_eq!(a_move.pointer_id, a_down.pointer_id);
        assert!(a_move.is_touch);

        let a_up = adapter
            .translate_window_event(&WindowEvent::PointerButton {
                device_id: None,
                state: ElementState::Released,
                position: PhysicalPosition::new(20.0, 20.0),
                primary: false,
                button: ButtonSource::Touch {
                    finger_id: finger_a,
                    force: None,
                },
                is_macos_activation_click: false,
            })
            .expect("finger A up");
        assert_eq!(a_up.pointer_id, a_down.pointer_id);
    }

    #[test]
    fn finger_table_allocates_monotonic_ids() {
        let mut table = FingerTable::new();
        assert!(table.is_empty());

        let a = table.pointer_id(FingerId::from_raw(0));
        let b = table.pointer_id(FingerId::from_raw(1));
        assert_eq!(a, MOUSE_POINTER_ID + 1);
        assert_eq!(b, MOUSE_POINTER_ID + 2);
        assert_eq!(table.pointer_id(FingerId::from_raw(0)), a);
        assert_eq!(table.pointer_id(FingerId::from_raw(1)), b);
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());
    }

    // ------------------------------------------------------------------
    // Wheel
    // ------------------------------------------------------------------

    #[test]
    fn wheel_phase_filtering() {
        let mut adapter = WinitEventAdapter::default();
        for phase in [
            TouchPhase::Started,
            TouchPhase::Ended,
            TouchPhase::Cancelled,
        ] {
            let event = mouse_wheel(MouseScrollDelta::LineDelta(0.0, -1.0), phase);
            assert_eq!(
                adapter.translate_window_event(&event),
                None,
                "{phase:?} must not translate"
            );
        }
        let event = mouse_wheel(MouseScrollDelta::LineDelta(0.0, -1.0), TouchPhase::Moved);
        assert!(adapter.translate_window_event(&event).is_some());
    }

    #[test]
    fn pixel_delta_is_pixel_mode() {
        let mut adapter = WinitEventAdapter::default();
        let event = mouse_wheel(
            MouseScrollDelta::PixelDelta(PhysicalPosition::new(4.0, -120.0)),
            TouchPhase::Moved,
        );
        let wheel = adapter.translate_window_event(&event).expect("pixel wheel");
        assert_eq!(wheel.delta_y, -120.0);
        assert_eq!(wheel.delta_mode, 0);
    }

    // ------------------------------------------------------------------
    // Device events
    // ------------------------------------------------------------------

    #[test]
    fn device_pointer_motion_carries_movement() {
        let mut adapter = WinitEventAdapter::default();
        let input = adapter
            .translate_device_event(&DeviceEvent::PointerMotion { delta: (1.5, -2.5) })
            .expect("pointer motion");
        assert_eq!(input.kind, InputKind::MouseMove);
        assert_eq!(input.movement, Vector2::new(1.5, -2.5));
        assert_eq!(input.client, Vector2::ZERO);
        assert_eq!(input.page, Vector2::ZERO);
    }

    #[test]
    fn device_mouse_wheel_uses_last_position() {
        let mut adapter = WinitEventAdapter::default();
        assert!(
            adapter
                .translate_window_event(&pointer_moved(PhysicalPosition::new(30.0, 40.0)))
                .is_some()
        );
        let input = adapter
            .translate_device_event(&DeviceEvent::MouseWheel {
                delta: MouseScrollDelta::LineDelta(0.0, -1.0),
            })
            .expect("device wheel");
        assert_eq!(input.kind, InputKind::Wheel);
        assert_eq!(input.delta_y, -1.0);
        assert_eq!(input.delta_mode, 1);
        assert_eq!(input.client, Vector2::new(30.0, 40.0));
    }

    #[test]
    fn device_key_is_unidentified_logical_key() {
        let mut adapter = WinitEventAdapter::default();
        let input = adapter
            .translate_device_event(&DeviceEvent::Key(RawKeyEvent {
                physical_key: PhysicalKey::Code(KeyCode::ArrowUp),
                state: ElementState::Pressed,
            }))
            .expect("raw key");
        assert_eq!(input.kind, InputKind::KeyDown);
        assert_eq!(input.code, "ArrowUp");
        assert_eq!(input.key, "Unidentified");
    }

    #[test]
    fn device_button_is_ignored() {
        let mut adapter = WinitEventAdapter::default();
        let event = DeviceEvent::Button {
            button: 0,
            state: ElementState::Pressed,
        };
        assert_eq!(adapter.translate_device_event(&event), None);
    }

    // ------------------------------------------------------------------
    // Pure conversions
    // ------------------------------------------------------------------

    #[test]
    fn dom_button_numbering() {
        assert_eq!(dom_button(MouseButton::Left), 0);
        assert_eq!(dom_button(MouseButton::Middle), 1);
        assert_eq!(dom_button(MouseButton::Right), 2);
        assert_eq!(dom_button(MouseButton::Back), 3);
        assert_eq!(dom_button(MouseButton::Forward), 4);
        assert_eq!(dom_button(MouseButton::Button6), -1);
        assert_eq!(dom_button(MouseButton::Button32), -1);
    }

    #[test]
    fn dom_code_strings() {
        assert_eq!(dom_code(PhysicalKey::Code(KeyCode::KeyW)), "KeyW");
        assert_eq!(dom_code(PhysicalKey::Code(KeyCode::Digit1)), "Digit1");
        assert_eq!(dom_code(PhysicalKey::Code(KeyCode::ArrowUp)), "ArrowUp");
        assert_eq!(dom_code(PhysicalKey::Code(KeyCode::ShiftLeft)), "ShiftLeft");
        assert_eq!(dom_code(PhysicalKey::Code(KeyCode::Escape)), "Escape");
        assert_eq!(
            dom_code(PhysicalKey::Unidentified(NativeKeyCode::Unidentified)),
            "Unidentified"
        );
    }

    #[test]
    fn dom_key_strings() {
        assert_eq!(dom_key(&Key::Character("a".into())), "a");
        assert_eq!(dom_key(&Key::Character("A".into())), "A");
        assert_eq!(dom_key(&Key::Named(NamedKey::Enter)), "Enter");
        assert_eq!(dom_key(&Key::Named(NamedKey::ArrowUp)), "ArrowUp");
        assert_eq!(dom_key(&Key::Dead(None)), "Dead");
        assert_eq!(
            dom_key(&Key::Unidentified(NativeKey::Unidentified)),
            "Unidentified"
        );
    }

    #[test]
    fn scroll_delta_mapping() {
        assert_eq!(
            scroll_delta(MouseScrollDelta::LineDelta(0.0, -3.0)),
            (-3.0, 1)
        );
        assert_eq!(
            scroll_delta(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
                4.0, -120.0
            ))),
            (-120.0, 0)
        );
    }

    #[test]
    fn modifier_flags_mapping() {
        assert_eq!(
            modifier_flags(ModifiersState::empty()),
            (false, false, false, false)
        );
        let all = ModifiersState::CONTROL
            | ModifiersState::META
            | ModifiersState::SHIFT
            | ModifiersState::ALT;
        assert_eq!(modifier_flags(all), (true, true, true, true));
    }

    // ------------------------------------------------------------------
    // Coordinates / state
    // ------------------------------------------------------------------

    #[test]
    fn coordinate_translation_respects_scale_and_scroll() {
        let element = DomElement::with_rect(
            800.0,
            600.0,
            DomRect::new(0.0, 0.0, 800.0, 600.0),
            10.0,
            20.0,
            0.0,
            0.0,
        );
        let mut adapter = WinitEventAdapter::new(element, 2.0);
        let input = adapter
            .translate_window_event(&pointer_moved(PhysicalPosition::new(100.0, 200.0)))
            .expect("move");
        assert_eq!(input.client, Vector2::new(50.0, 100.0));
        assert_eq!(input.page, Vector2::new(60.0, 120.0));
    }

    #[test]
    fn non_positive_scale_factor_is_clamped_to_one() {
        let mut adapter = WinitEventAdapter::new(DomElement::default(), 0.0);
        assert_eq!(adapter.scale_factor(), 1.0);
        adapter.set_scale_factor(-2.0);
        assert_eq!(adapter.scale_factor(), 1.0);
        let input = adapter
            .translate_window_event(&pointer_moved(PhysicalPosition::new(100.0, 200.0)))
            .expect("move");
        assert_eq!(input.client, Vector2::new(100.0, 200.0));
    }

    #[test]
    fn pointer_lock_transitions_synthesize_events() {
        let mut adapter = WinitEventAdapter::default();
        assert_eq!(
            adapter.set_pointer_locked(true),
            Some(InputEvent {
                kind: InputKind::PointerLockChange,
                locked: true,
                ..InputEvent::default()
            })
        );
        assert_eq!(adapter.set_pointer_locked(true), None);
        assert_eq!(
            adapter.set_pointer_locked(false),
            Some(InputEvent {
                kind: InputKind::PointerLockChange,
                locked: false,
                ..InputEvent::default()
            })
        );
        assert!(!adapter.is_pointer_locked());
    }

    #[test]
    fn focus_and_scale_factor_update_state() {
        let mut adapter = WinitEventAdapter::default();
        assert_eq!(
            adapter.translate_window_event(&WindowEvent::Focused(true)),
            None
        );
        assert!(adapter.is_focused());
        assert_eq!(
            adapter.translate_window_event(&WindowEvent::Focused(false)),
            None
        );
        assert!(!adapter.is_focused());

        let surface_size = Arc::new(Mutex::new(PhysicalSize::new(800u32, 600u32)));
        let weak = Arc::downgrade(&surface_size);
        let event = WindowEvent::ScaleFactorChanged {
            scale_factor: 2.0,
            surface_size_writer: SurfaceSizeWriter::new(weak),
        };
        assert_eq!(adapter.translate_window_event(&event), None);
        assert_eq!(adapter.scale_factor(), 2.0);
    }

    #[test]
    fn synthetic_key_events_are_dropped() {
        let mut adapter = WinitEventAdapter::default();
        let event = WindowEvent::KeyboardInput {
            device_id: None,
            event: key_event(
                KeyCode::KeyW,
                Key::Character("w".into()),
                ElementState::Pressed,
            ),
            is_synthetic: true,
        };
        assert_eq!(adapter.translate_window_event(&event), None);
    }

    #[test]
    fn lifecycle_events_are_ignored() {
        let mut adapter = WinitEventAdapter::default();
        let events = [
            WindowEvent::CloseRequested,
            WindowEvent::Destroyed,
            WindowEvent::RedrawRequested,
            WindowEvent::Moved(PhysicalPosition::new(0, 0)),
            WindowEvent::SurfaceResized(PhysicalSize::new(800u32, 600u32)),
            WindowEvent::Occluded(true),
        ];
        for event in &events {
            assert_eq!(adapter.translate_window_event(event), None);
        }
    }

    #[test]
    fn default_adapter() {
        let adapter = WinitEventAdapter::default();
        assert_eq!(adapter.scale_factor(), 1.0);
        assert_eq!(adapter.dom_element(), DomElement::default());
        assert_eq!(adapter.modifiers(), ModifiersState::empty());
        assert_eq!(adapter.client_position(), Vector2::ZERO);
        assert!(!adapter.is_pointer_locked());
        assert!(!adapter.is_focused());
    }

    // ------------------------------------------------------------------
    // Application handler
    // ------------------------------------------------------------------

    #[test]
    fn application_handler_exposes_adapter_and_state() {
        let mut app =
            WinitEventApplication::new(WinitEventAdapter::default(), |_event: &InputEvent| {});
        assert_eq!(app.adapter().scale_factor(), 1.0);
        app.adapter_mut().set_scale_factor(1.5);
        assert_eq!(app.adapter().scale_factor(), 1.5);
        assert!(!app.state().close_requested);
        assert!(!app.state().redraw_requested);
        assert_eq!(app.state().resized, None);
        assert_eq!(app.take_state(), WinitAppState::default());
    }

    #[test]
    fn application_handler_routes_events() {
        let mut received: Vec<InputEvent> = Vec::new();
        let mut app = WinitEventApplication::new(
            WinitEventAdapter::new(DomElement::new(800.0, 600.0), 1.0),
            |event: &InputEvent| received.push(event.clone()),
        );

        // Lifecycle signals are recorded, not forwarded.
        app.route_window_event(WindowEvent::CloseRequested);
        app.route_window_event(WindowEvent::RedrawRequested);
        app.route_window_event(WindowEvent::SurfaceResized(PhysicalSize::new(
            640u32, 480u32,
        )));

        // Input events are translated and forwarded.
        app.route_window_event(pointer_moved(PhysicalPosition::new(100.0, 200.0)));
        app.route_device_event(DeviceEvent::PointerMotion { delta: (1.0, 2.0) });

        let state = app.take_state();
        assert!(state.close_requested);
        assert!(state.redraw_requested);
        assert_eq!(state.resized, Some(PhysicalSize::new(640u32, 480u32)));
        assert_eq!(app.take_state(), WinitAppState::default());

        // `received` is mutably borrowed by the handler until `app` is dropped.
        drop(app);
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].kind, InputKind::PointerMove);
        assert_eq!(received[0].client, Vector2::new(100.0, 200.0));
        assert_eq!(received[1].kind, InputKind::MouseMove);
        assert_eq!(received[1].movement, Vector2::new(1.0, 2.0));
    }
}
