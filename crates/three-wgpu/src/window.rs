//! Winit windowing and input event handling for `three-wgpu`.
//!
//! This module is the native equivalent of Three.js r188's DOM event model
//! (`src/core/EventDispatcher.js`, `src/renderers/common/Renderer.js` and the
//! event stream that `WebGPURenderer` receives from the browser). Where
//! Three.js listens to `keydown`, `pointermove`, `wheel` and `resize` DOM
//! events on the canvas, this module listens to [`winit::event::WindowEvent`]s
//! from a native window and translates them into Three.js-shaped
//! [`InputEvent`]s.
//!
//! # Translation model
//!
//! ```text
//! winit::event::WindowEvent
//!        │
//!        ▼
//! InputState::handle_window_event   (keyboard / pointer / wheel / resize / close)
//!        │
//!        ▼
//! Vec<InputEvent>  ──►  EventDispatcher::dispatch_event
//!        │                    │
//!        │                    ▼
//!        │              listener("keydown", |event| { ... })
//!        ▼
//! keyboard / pointer / close_requested state
//! ```
//!
//! # Three.js parity
//!
//! * [`EventDispatcher`] mirrors `EventDispatcher.addEventListener`,
//!   `removeEventListener`, `hasEventListener` and `dispatchEvent`. Listeners
//!   are snapshotted before dispatch, so removing a listener while it is being
//!   called does not skip the next listener (the same `slice(0)` trick the JS
//!   implementation uses).
//! * [`EventType`] uses the DOM event names (`"keydown"`, `"pointermove"`,
//!   `"wheel"`, `"resize"`, `"close"`, ...).
//! * [`KeyboardEvent`] carries the deprecated DOM `keyCode` / `which` values,
//!   `code`, `location`, `repeat` and the modifier state.
//! * [`PointerEvent`] carries `position`, `delta`, `movement` (raw device
//!   delta, i.e. `movementX` / `movementY`), the DOM `buttons` bitmask and the
//!   pointer type (`mouse` / `touch` / `pen`).
//! * [`WheelEvent`] carries `deltaX` / `deltaY` / `deltaZ` and `deltaMode`
//!   (`0` = pixel, `1` = line, `2` = page).
//! * [`ResizeEvent`] is emitted for `WindowEvent::SurfaceResized` and carries
//!   the physical size plus the scale factor (the native equivalent of
//!   `Renderer._onCanvasTargetResize`).
//!
//! # Example
//!
//! ```no_run
//! use three_wgpu::window::{EventType, InputEvent, WindowBuilder, WindowEventLoop};
//!
//! # fn main() -> Result<(), three_wgpu::WindowError> {
//! let mut event_loop = WindowEventLoop::new()?;
//! event_loop.add_listener(EventType::KeyDown, |event: &InputEvent| {
//!     println!("{event:?}");
//! });
//!
//! event_loop.run(|ctx| {
//!     if ctx.windows.is_empty() {
//!         let id = ctx.create_window(&WindowBuilder::default()).unwrap();
//!         println!("window {id:?} created");
//!     }
//! })?;
//! # Ok(())
//! # }
//! ```

use std::{collections::{HashMap, HashSet}, fmt, str::FromStr};

// Drop-in `Instant` that also works on `wasm32` (see `web_time`).
use web_time::Instant;

use three_math::Vector2;
use winit::{
    application::ApplicationHandler,
    cursor::{Cursor, CursorIcon},
    dpi::{LogicalPosition, PhysicalPosition, PhysicalSize, Position, Size},
    error::{CreateWindowError, EventLoopError},
    event::{
        ButtonSource, DeviceEvent, ElementState, KeyEvent, MouseScrollDelta, StartCause,
        WindowEvent,
    },
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    keyboard::{Key, KeyCode, KeyLocation, ModifiersState, PhysicalKey},
    monitor::Fullscreen,
    window::{
        CursorGrabMode, Theme, Window as WinitWindow, WindowAttributes, WindowId, WindowLevel,
    },
};

/// The default window width in physical pixels.
pub const DEFAULT_WIDTH: u32 = 1280;
/// The default window height in physical pixels.
pub const DEFAULT_HEIGHT: u32 = 720;

/// Errors produced by the windowing and input layer.
#[derive(Debug, thiserror::Error)]
pub enum WindowError {
    /// The winit event loop could not be created or run.
    #[error("event loop error: {0}")]
    EventLoop(#[from] EventLoopError),
    /// A window could not be created from the given attributes.
    #[error("window creation error: {0}")]
    CreateWindow(#[from] CreateWindowError),
    /// A winit request (cursor grab, cursor position, ...) was rejected.
    #[error("window request failed: {0}")]
    Request(String),
    /// The requested feature is not supported on this platform.
    #[error("not supported: {0}")]
    NotSupported(String),
    /// The window is in an invalid state (for example, it has already been closed).
    #[error("invalid window state: {0}")]
    InvalidState(String),
    /// An I/O error occurred.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// A convenience alias for [`WindowError`].
pub type WindowResult<T> = Result<T, WindowError>;

/// Keyboard modifier state, mirroring the DOM `KeyboardEvent` modifier booleans
/// (`shiftKey`, `ctrlKey`, `altKey`, `metaKey`) plus the lock keys.
///
/// This is a hand-rolled, `bitflags`-shaped bitset because `bitflags` is not a
/// dependency of `three-wgpu`. The API matches `bitflags` 2.x for the common
/// operations (`empty`, `all`, `bits`, `from_bits`, `contains`, `intersects`,
/// `insert`, `remove`, `toggle`, and the `BitOr` / `BitAnd` / `Sub` / `Not`
/// operators).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub struct Modifiers {
    bits: u8,
}

impl Modifiers {
    /// No modifiers active.
    pub const NONE: Modifiers = Modifiers { bits: 0 };
    /// The shift key.
    pub const SHIFT: Modifiers = Modifiers { bits: 1 << 0 };
    /// The control key.
    pub const CONTROL: Modifiers = Modifiers { bits: 1 << 1 };
    /// The alt / option key.
    pub const ALT: Modifiers = Modifiers { bits: 1 << 2 };
    /// The super / meta / command key.
    pub const META: Modifiers = Modifiers { bits: 1 << 3 };
    /// Caps Lock is on.
    pub const CAPS_LOCK: Modifiers = Modifiers { bits: 1 << 4 };
    /// Num Lock is on.
    pub const NUM_LOCK: Modifiers = Modifiers { bits: 1 << 5 };
    /// Every modifier.
    pub const ALL: Modifiers = Modifiers {
        bits: Self::SHIFT.bits
            | Self::CONTROL.bits
            | Self::ALT.bits
            | Self::META.bits
            | Self::CAPS_LOCK.bits
            | Self::NUM_LOCK.bits,
    };

    /// Returns an empty set of modifiers.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Returns the set of every modifier.
    #[inline]
    #[must_use]
    pub const fn all() -> Self {
        Self::ALL
    }

    /// Returns the raw bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Builds modifiers from raw bits, returning `None` if unknown bits are set.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits & !Self::ALL.bits == 0 {
            Some(Self { bits })
        } else {
            None
        }
    }

    /// Builds modifiers from raw bits, discarding unknown bits.
    #[inline]
    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self {
            bits: bits & Self::ALL.bits,
        }
    }

    /// Builds modifiers from raw bits without masking.
    #[inline]
    #[must_use]
    pub const fn from_bits_retain(bits: u8) -> Self {
        Self { bits }
    }

    /// Returns `true` if no modifiers are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    /// Returns `true` if every modifier is set.
    #[inline]
    #[must_use]
    pub const fn is_all(self) -> bool {
        self.bits == Self::ALL.bits
    }

    /// Returns `true` if `self` and `other` share at least one modifier.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.bits & other.bits) != 0
    }

    /// Returns `true` if every modifier in `other` is also in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.bits & other.bits) == other.bits
    }

    /// Adds the modifiers in `other`.
    #[inline]
    pub const fn insert(&mut self, other: Self) {
        self.bits |= other.bits;
    }

    /// Removes the modifiers in `other`.
    #[inline]
    pub const fn remove(&mut self, other: Self) {
        self.bits &= !other.bits;
    }

    /// Toggles the modifiers in `other`.
    #[inline]
    pub const fn toggle(&mut self, other: Self) {
        self.bits ^= other.bits;
    }

    /// Sets the modifiers in `other` to `enabled`.
    #[inline]
    pub const fn set(&mut self, other: Self, enabled: bool) {
        if enabled {
            self.bits |= other.bits;
        } else {
            self.bits &= !other.bits;
        }
    }

    /// Returns `true` if Shift is active.
    #[inline]
    #[must_use]
    pub const fn shift_key(self) -> bool {
        self.contains(Self::SHIFT)
    }

    /// Returns `true` if Control is active.
    #[inline]
    #[must_use]
    pub const fn control_key(self) -> bool {
        self.contains(Self::CONTROL)
    }

    /// Returns `true` if Alt / Option is active.
    #[inline]
    #[must_use]
    pub const fn alt_key(self) -> bool {
        self.contains(Self::ALT)
    }

    /// Returns `true` if Super / Meta / Command is active.
    #[inline]
    #[must_use]
    pub const fn meta_key(self) -> bool {
        self.contains(Self::META)
    }

    /// Returns `true` if Caps Lock is on.
    #[inline]
    #[must_use]
    pub const fn caps_lock(self) -> bool {
        self.contains(Self::CAPS_LOCK)
    }

    /// Returns `true` if Num Lock is on.
    #[inline]
    #[must_use]
    pub const fn num_lock(self) -> bool {
        self.contains(Self::NUM_LOCK)
    }

    /// Converts from winit's [`ModifiersState`].
    ///
    /// winit only tracks Shift / Control / Alt / Meta; the lock keys are tracked
    /// by [`KeyboardState`] from the `CapsLock` / `NumLock` key events.
    #[inline]
    #[must_use]
    pub fn from_winit(state: ModifiersState) -> Self {
        let mut modifiers = Self::NONE;
        if state.shift_key() {
            modifiers.insert(Self::SHIFT);
        }
        if state.control_key() {
            modifiers.insert(Self::CONTROL);
        }
        if state.alt_key() {
            modifiers.insert(Self::ALT);
        }
        if state.meta_key() {
            modifiers.insert(Self::META);
        }
        modifiers
    }

    /// Converts back to winit's [`ModifiersState`].
    #[inline]
    #[must_use]
    pub fn to_winit(self) -> ModifiersState {
        let mut state = ModifiersState::empty();
        if self.shift_key() {
            state.insert(ModifiersState::SHIFT);
        }
        if self.control_key() {
            state.insert(ModifiersState::CONTROL);
        }
        if self.alt_key() {
            state.insert(ModifiersState::ALT);
        }
        if self.meta_key() {
            state.insert(ModifiersState::META);
        }
        state
    }
}

impl std::ops::BitOr for Modifiers {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self {
            bits: self.bits | rhs.bits,
        }
    }
}

impl std::ops::BitAnd for Modifiers {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self {
            bits: self.bits & rhs.bits,
        }
    }
}

impl std::ops::Sub for Modifiers {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            bits: self.bits & !rhs.bits,
        }
    }
}

impl std::ops::Not for Modifiers {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        Self {
            bits: !self.bits & Self::ALL.bits,
        }
    }
}

impl std::ops::BitOrAssign for Modifiers {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl std::ops::BitAndAssign for Modifiers {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.bits &= rhs.bits;
    }
}

impl std::ops::SubAssign for Modifiers {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.remove(rhs);
    }
}

/// A Three.js-shaped keyboard event, mirroring the DOM `KeyboardEvent`
/// (`key`, `code`, `keyCode`, `which`, `repeat`, `location`, modifier flags).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyboardEvent {
    /// The logical key (`KeyboardEvent.key`), e.g. `"a"`, `"Enter"`, `"ArrowUp"`.
    pub key: String,
    /// The physical key (`KeyboardEvent.code`), e.g. `"KeyA"`, `"Digit1"`.
    pub code: String,
    /// The deprecated DOM `keyCode` value (USB HID / Windows VK mapping).
    pub key_code: u32,
    /// The deprecated DOM `which` value (identical to [`KeyboardEvent::key_code`]).
    pub which: u32,
    /// Whether this is a key-repeat event.
    pub repeat: bool,
    /// The DOM `location` value (`0` standard, `1` left, `2` right, `3` numpad).
    pub location: u32,
    /// The modifier state at the time of the event.
    pub modifiers: Modifiers,
    /// The text produced by the keypress, if any.
    pub text: Option<String>,
    /// Whether winit generated this event synthetically (focus gain/loss).
    pub is_synthetic: bool,
}

impl KeyboardEvent {
    /// Returns `true` if Shift is active.
    #[inline]
    #[must_use]
    pub const fn is_shift_down(&self) -> bool {
        self.modifiers.shift_key()
    }

    /// Returns `true` if Control is active.
    #[inline]
    #[must_use]
    pub const fn is_control_down(&self) -> bool {
        self.modifiers.control_key()
    }

    /// Returns `true` if Alt / Option is active.
    #[inline]
    #[must_use]
    pub const fn is_alt_down(&self) -> bool {
        self.modifiers.alt_key()
    }

    /// Returns `true` if Super / Meta / Command is active.
    #[inline]
    #[must_use]
    pub const fn is_meta_down(&self) -> bool {
        self.modifiers.meta_key()
    }

    /// Returns `true` if Caps Lock is on.
    #[inline]
    #[must_use]
    pub const fn is_caps_lock_on(&self) -> bool {
        self.modifiers.caps_lock()
    }

    /// Returns `true` if Num Lock is on.
    #[inline]
    #[must_use]
    pub const fn is_num_lock_on(&self) -> bool {
        self.modifiers.num_lock()
    }

    /// Returns `true` if the key itself is a modifier key.
    #[inline]
    #[must_use]
    pub fn is_modifier_key(&self) -> bool {
        matches!(
            self.key.as_str(),
            "Shift" | "Control" | "Alt" | "Meta" | "AltGraph" | "Fn" | "CapsLock" | "NumLock"
                | "ScrollLock"
        )
    }
}

/// Tracks the set of physically pressed keys, the modifier state and the lock
/// keys. Updated from [`winit::event::KeyEvent`]s.
#[derive(Clone, Debug, Default)]
pub struct KeyboardState {
    pressed: HashSet<PhysicalKey>,
    modifiers: Modifiers,
    caps_lock: bool,
    num_lock: bool,
}

impl KeyboardState {
    /// Creates an empty keyboard state.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a winit [`KeyEvent`] into the state and returns the translated
    /// [`KeyboardEvent`].
    ///
    /// The caller decides whether the event is a key-down or key-up by inspecting
    /// [`KeyEvent::state`].
    pub fn update(&mut self, event: &KeyEvent, is_synthetic: bool) -> KeyboardEvent {
        // Track lock keys and modifier keys from the physical key events. Some
        // platforms do not emit `ModifiersChanged`, so the modifier state is also
        // derived from the modifier keys themselves.
        if let PhysicalKey::Code(code) = event.physical_key {
            match code {
                KeyCode::CapsLock => {
                    if event.state.is_pressed() {
                        self.caps_lock = !self.caps_lock;
                    }
                }
                KeyCode::NumLock => {
                    if event.state.is_pressed() {
                        self.num_lock = !self.num_lock;
                    }
                }
                KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                    self.modifiers
                        .set(Modifiers::SHIFT, event.state.is_pressed());
                }
                KeyCode::ControlLeft | KeyCode::ControlRight => {
                    self.modifiers
                        .set(Modifiers::CONTROL, event.state.is_pressed());
                }
                KeyCode::AltLeft | KeyCode::AltRight => {
                    self.modifiers.set(Modifiers::ALT, event.state.is_pressed());
                }
                KeyCode::MetaLeft | KeyCode::MetaRight => {
                    self.modifiers.set(Modifiers::META, event.state.is_pressed());
                }
                _ => {}
            }
        }
        if event.state.is_pressed() {
            self.pressed.insert(event.physical_key);
        } else {
            self.pressed.remove(&event.physical_key);
        }
        let key_code = key_code_for(&event.physical_key, event.location);
        KeyboardEvent {
            key: key_name(&event.logical_key),
            code: code_name(&event.physical_key),
            key_code,
            which: key_code,
            repeat: event.repeat,
            location: location_value(event.location),
            modifiers: self.modifiers,
            text: event.text.as_ref().map(ToString::to_string),
            is_synthetic,
        }
    }

    /// Returns `true` if `key` is currently pressed.
    #[inline]
    #[must_use]
    pub fn is_pressed(&self, key: PhysicalKey) -> bool {
        self.pressed.contains(&key)
    }

    /// Iterates over the physically pressed keys.
    #[inline]
    pub fn pressed_keys(&self) -> impl Iterator<Item = PhysicalKey> + '_ {
        self.pressed.iter().copied()
    }

    /// Returns the number of physically pressed keys.
    #[inline]
    #[must_use]
    pub fn pressed_count(&self) -> usize {
        self.pressed.len()
    }

    /// Returns the current modifier state.
    #[inline]
    #[must_use]
    pub const fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// Overrides the modifier state (for example from `ModifiersChanged`).
    #[inline]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// Returns `true` if Caps Lock is on.
    #[inline]
    #[must_use]
    pub const fn is_caps_lock_on(&self) -> bool {
        self.caps_lock
    }

    /// Returns `true` if Num Lock is on.
    #[inline]
    #[must_use]
    pub const fn is_num_lock_on(&self) -> bool {
        self.num_lock
    }

    /// Records a physical key press without producing a [`KeyboardEvent`].
    #[inline]
    pub fn press_physical(&mut self, key: PhysicalKey) {
        self.pressed.insert(key);
    }

    /// Records a physical key release without producing a [`KeyboardEvent`].
    #[inline]
    pub fn release_physical(&mut self, key: PhysicalKey) {
        self.pressed.remove(&key);
    }

    /// Releases every pressed key (used when the window loses focus).
    #[inline]
    pub fn release_all(&mut self) {
        self.pressed.clear();
        self.modifiers = Modifiers::NONE;
    }

    /// Resets the keyboard state to empty.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// A mouse button, shaped like the DOM `PointerEvent.button` / `buttons` values.
///
/// The DOM `button` value identifies the button that changed (`0` left,
/// `1` middle, `2` right), while the DOM `buttons` bitmask identifies every
/// button that is currently held (`1` left, `2` right, `4` middle, `8` back,
/// `16` forward).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MouseButton {
    /// The primary (usually left) button.
    Left,
    /// The tertiary (usually middle) button.
    Middle,
    /// The secondary (usually right) button.
    Right,
    /// The first side button (browser back).
    Back,
    /// The second side button (browser forward).
    Forward,
    /// Any other button, with its winit ordinal (`5`..=`31`).
    Other(u8),
}

impl MouseButton {
    /// Converts from winit's [`winit::event::MouseButton`].
    #[inline]
    #[must_use]
    pub fn from_winit(button: winit::event::MouseButton) -> Self {
        use winit::event::MouseButton as W;
        match button {
            W::Left => Self::Left,
            W::Middle => Self::Middle,
            W::Right => Self::Right,
            W::Back => Self::Back,
            W::Forward => Self::Forward,
            other => Self::Other(other as u8),
        }
    }

    /// Converts back to winit's [`winit::event::MouseButton`].
    ///
    /// Returns `None` for [`MouseButton::Other`].
    #[inline]
    #[must_use]
    pub fn to_winit(self) -> Option<winit::event::MouseButton> {
        use winit::event::MouseButton as W;
        match self {
            Self::Left => Some(W::Left),
            Self::Middle => Some(W::Middle),
            Self::Right => Some(W::Right),
            Self::Back => Some(W::Back),
            Self::Forward => Some(W::Forward),
            Self::Other(_) => None,
        }
    }

    /// The DOM `event.button` value for this button.
    #[inline]
    #[must_use]
    pub const fn js_button(self) -> u8 {
        match self {
            Self::Left => 0,
            Self::Middle => 1,
            Self::Right => 2,
            Self::Back | Self::Forward | Self::Other(_) => 0,
        }
    }

    /// The DOM `event.buttons` bit for this button.
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u16 {
        match self {
            Self::Left => 1,
            Self::Right => 2,
            Self::Middle => 4,
            Self::Back => 8,
            Self::Forward => 16,
            Self::Other(_) => 0,
        }
    }

    /// Builds a button from a DOM `event.buttons` bit.
    #[inline]
    #[must_use]
    pub const fn from_bit(bit: u16) -> Option<Self> {
        match bit {
            1 => Some(Self::Left),
            2 => Some(Self::Right),
            4 => Some(Self::Middle),
            8 => Some(Self::Back),
            16 => Some(Self::Forward),
            _ => None,
        }
    }

    /// Returns `true` if this is the primary (left) button.
    #[inline]
    #[must_use]
    pub const fn is_primary(self) -> bool {
        matches!(self, Self::Left)
    }
}

/// The kind of pointing device that produced a pointer event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PointerType {
    /// A mouse.
    #[default]
    Mouse,
    /// A finger on a touchscreen.
    Touch,
    /// A pen / stylus / tablet tool.
    Pen,
    /// An unknown pointer source.
    Unknown,
}

impl PointerType {
    /// Converts from winit's [`PointerSource`].
    #[inline]
    #[must_use]
    pub fn from_winit_source(source: &winit::event::PointerSource) -> Self {
        use winit::event::PointerSource as S;
        match source {
            S::Mouse => Self::Mouse,
            S::Touch { .. } => Self::Touch,
            S::TabletTool { .. } => Self::Pen,
            S::Unknown => Self::Unknown,
            _ => Self::Unknown,
        }
    }

    /// Converts from winit's [`PointerKind`].
    #[inline]
    #[must_use]
    pub fn from_winit_kind(kind: winit::event::PointerKind) -> Self {
        use winit::event::PointerKind as K;
        match kind {
            K::Mouse => Self::Mouse,
            K::Touch(_) => Self::Touch,
            K::TabletTool(_) => Self::Pen,
            K::Unknown => Self::Unknown,
            _ => Self::Unknown,
        }
    }

    /// The DOM `pointerType` string (`"mouse"`, `"touch"`, `"pen"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mouse => "mouse",
            Self::Touch => "touch",
            Self::Pen => "pen",
            Self::Unknown => "unknown",
        }
    }
}

/// A Three.js-shaped pointer event, mirroring the DOM `PointerEvent`
/// (`clientX`, `clientY`, `movementX`, `movementY`, `button`, `buttons`,
/// `pointerType`, `isPrimary`).
#[derive(Clone, Debug, PartialEq)]
pub struct PointerEvent {
    /// The pointer position in logical (CSS) pixels.
    pub position: Vector2,
    /// The logical delta since the previous pointer event.
    pub delta: Vector2,
    /// The raw device delta (`movementX` / `movementY`), populated from
    /// [`winit::event::DeviceEvent::PointerMotion`].
    pub movement: Vector2,
    /// The button that changed, if this is a button event.
    pub button: Option<MouseButton>,
    /// The DOM `buttons` bitmask of every button currently held.
    pub buttons: u16,
    /// The modifier state at the time of the event.
    pub modifiers: Modifiers,
    /// The pointer type.
    pub pointer_type: PointerType,
    /// Whether this is the primary pointer.
    pub primary: bool,
    /// For keyboard events this is winit's synthetic flag; for pointer events it
    /// flags the macOS window-activation click.
    pub is_synthetic: bool,
    /// Whether the pointer is currently inside the window.
    pub inside: bool,
}

impl PointerEvent {
    /// Returns the x coordinate in logical pixels.
    #[inline]
    #[must_use]
    pub const fn x(&self) -> f32 {
        self.position.x
    }

    /// Returns the y coordinate in logical pixels.
    #[inline]
    #[must_use]
    pub const fn y(&self) -> f32 {
        self.position.y
    }

    /// Returns `true` if the primary (left) button is held.
    #[inline]
    #[must_use]
    pub const fn is_primary_button_down(&self) -> bool {
        self.buttons & 1 != 0
    }

    /// Returns `true` if `button` is held.
    #[inline]
    #[must_use]
    pub const fn is_button_down(&self, button: MouseButton) -> bool {
        self.buttons & button.bit() != 0
    }

    /// Returns `true` if the left button is held.
    #[inline]
    #[must_use]
    pub const fn is_left_down(&self) -> bool {
        self.is_button_down(MouseButton::Left)
    }

    /// Returns `true` if the right button is held.
    #[inline]
    #[must_use]
    pub const fn is_right_down(&self) -> bool {
        self.is_button_down(MouseButton::Right)
    }

    /// Returns `true` if the middle button is held.
    #[inline]
    #[must_use]
    pub const fn is_middle_down(&self) -> bool {
        self.is_button_down(MouseButton::Middle)
    }
}

/// Tracks the pointer position, button bitmask and raw device movement.
#[derive(Clone, Debug)]
pub struct PointerState {
    position: Vector2,
    delta: Vector2,
    movement: Vector2,
    buttons: u16,
    modifiers: Modifiers,
    pointer_type: PointerType,
    primary: bool,
    inside: bool,
    last: Option<Vector2>,
}

impl Default for PointerState {
    fn default() -> Self {
        Self {
            position: Vector2::ZERO,
            delta: Vector2::ZERO,
            movement: Vector2::ZERO,
            buttons: 0,
            modifiers: Modifiers::NONE,
            pointer_type: PointerType::Mouse,
            primary: true,
            inside: false,
            last: None,
        }
    }
}

impl PointerState {
    /// Creates an empty pointer state.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the position from a winit physical position.
    ///
    /// The logical position is `physical / scale_factor`. The returned
    /// [`PointerEvent`] carries the delta since the previous position and
    /// consumes any pending raw device movement.
    pub fn update_position(
        &mut self,
        physical: PhysicalPosition<f64>,
        scale_factor: f64,
        primary: bool,
        pointer_type: PointerType,
    ) -> PointerEvent {
        let logical = logical_position(physical, scale_factor);
        self.delta = match self.last {
            Some(last) => logical - last,
            None => Vector2::ZERO,
        };
        self.last = Some(logical);
        self.position = logical;
        self.primary = primary;
        self.pointer_type = pointer_type;
        let movement = std::mem::replace(&mut self.movement, Vector2::ZERO);
        let mut event = self.event(None, false);
        event.movement = movement;
        event
    }

    /// Updates the button bitmask from a winit button event.
    pub fn update_button(
        &mut self,
        state: ElementState,
        physical: PhysicalPosition<f64>,
        scale_factor: f64,
        primary: bool,
        button: winit::event::MouseButton,
        is_synthetic: bool,
    ) -> PointerEvent {
        let button = MouseButton::from_winit(button);
        if state.is_pressed() {
            self.buttons |= button.bit();
        } else {
            self.buttons &= !button.bit();
        }
        let logical = logical_position(physical, scale_factor);
        self.delta = match self.last {
            Some(last) => logical - last,
            None => Vector2::ZERO,
        };
        self.last = Some(logical);
        self.position = logical;
        self.primary = primary;
        self.movement = Vector2::ZERO;
        self.event(Some(button), is_synthetic)
    }

    /// Updates the pointer state from a wheel event.
    pub fn update_wheel(
        &mut self,
        delta: MouseScrollDelta,
        modifiers: Modifiers,
    ) -> WheelEvent {
        let (delta_x, delta_y, delta_mode) = match delta {
            MouseScrollDelta::LineDelta(x, y) => {
                (f64::from(x), f64::from(y), DeltaMode::Line)
            }
            MouseScrollDelta::PixelDelta(position) => (position.x, position.y, DeltaMode::Pixel),
            _ => (0.0, 0.0, DeltaMode::Pixel),
        };
        WheelEvent {
            delta_x,
            delta_y,
            delta_z: 0.0,
            delta_mode,
            position: self.position,
            modifiers,
        }
    }

    /// Records raw device movement (`DeviceEvent::PointerMotion`).
    #[inline]
    pub fn update_movement(&mut self, delta: (f64, f64)) {
        self.movement = Vector2::new(delta.0 as f32, delta.1 as f32);
    }

    /// Marks the pointer as having left the window.
    pub fn leave(
        &mut self,
        physical: Option<PhysicalPosition<f64>>,
        scale_factor: f64,
        primary: bool,
        pointer_type: PointerType,
    ) -> PointerEvent {
        self.inside = false;
        self.primary = primary;
        self.pointer_type = pointer_type;
        if let Some(physical) = physical {
            let logical = logical_position(physical, scale_factor);
            self.delta = logical - self.position;
            self.position = logical;
            self.last = Some(logical);
        } else {
            self.delta = Vector2::ZERO;
        }
        self.event(None, false)
    }

    /// Sets the modifier state.
    #[inline]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// Releases every held button.
    #[inline]
    pub fn release_all(&mut self) {
        self.buttons = 0;
        self.delta = Vector2::ZERO;
        self.movement = Vector2::ZERO;
    }

    /// Resets the pointer state.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The current logical position.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> Vector2 {
        self.position
    }

    /// The logical delta since the previous pointer event.
    #[inline]
    #[must_use]
    pub const fn delta(&self) -> Vector2 {
        self.delta
    }

    /// The pending raw device movement.
    #[inline]
    #[must_use]
    pub const fn movement(&self) -> Vector2 {
        self.movement
    }

    /// The DOM `buttons` bitmask.
    #[inline]
    #[must_use]
    pub const fn buttons(&self) -> u16 {
        self.buttons
    }

    /// The current modifier state.
    #[inline]
    #[must_use]
    pub const fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// The current pointer type.
    #[inline]
    #[must_use]
    pub const fn pointer_type(&self) -> PointerType {
        self.pointer_type
    }

    /// Whether the pointer is the primary pointer.
    #[inline]
    #[must_use]
    pub const fn is_primary(&self) -> bool {
        self.primary
    }

    /// Whether the pointer is inside the window.
    #[inline]
    #[must_use]
    pub const fn is_inside(&self) -> bool {
        self.inside
    }

    /// Returns `true` if `button` is held.
    #[inline]
    #[must_use]
    pub const fn is_button_down(&self, button: MouseButton) -> bool {
        self.buttons & button.bit() != 0
    }

    /// Builds a [`PointerEvent`] from the current state.
    fn event(&self, button: Option<MouseButton>, is_synthetic: bool) -> PointerEvent {
        PointerEvent {
            position: self.position,
            delta: self.delta,
            movement: self.movement,
            button,
            buttons: self.buttons,
            modifiers: self.modifiers,
            pointer_type: self.pointer_type,
            primary: self.primary,
            is_synthetic,
            inside: self.inside,
        }
    }
}

/// The unit of a [`WheelEvent`] delta, mirroring the DOM `WheelEvent.deltaMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u16)]
pub enum DeltaMode {
    /// The delta is in pixels (`deltaMode === 0`).
    #[default]
    Pixel = 0,
    /// The delta is in lines (`deltaMode === 1`).
    Line = 1,
    /// The delta is in pages (`deltaMode === 2`).
    Page = 2,
}

impl DeltaMode {
    /// Returns the DOM `deltaMode` numeric value.
    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Builds a [`DeltaMode`] from a DOM `deltaMode` numeric value.
    #[inline]
    #[must_use]
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            0 => Some(Self::Pixel),
            1 => Some(Self::Line),
            2 => Some(Self::Page),
            _ => None,
        }
    }
}

/// A Three.js-shaped wheel event, mirroring the DOM `WheelEvent`
/// (`deltaX`, `deltaY`, `deltaZ`, `deltaMode`).
#[derive(Clone, Debug, PartialEq)]
pub struct WheelEvent {
    /// The horizontal delta.
    pub delta_x: f64,
    /// The vertical delta.
    pub delta_y: f64,
    /// The z delta (always `0` for a two-dimensional wheel).
    pub delta_z: f64,
    /// The unit of the deltas.
    pub delta_mode: DeltaMode,
    /// The pointer position in logical pixels.
    pub position: Vector2,
    /// The modifier state at the time of the event.
    pub modifiers: Modifiers,
}

impl WheelEvent {
    /// Returns `true` if the wheel is scrolling horizontally.
    #[inline]
    #[must_use]
    pub const fn is_horizontal(&self) -> bool {
        self.delta_x != 0.0
    }

    /// Returns `true` if the wheel is scrolling vertically.
    #[inline]
    #[must_use]
    pub const fn is_vertical(&self) -> bool {
        self.delta_y != 0.0
    }

    /// Returns `true` if the delta is expressed in pixels.
    #[inline]
    #[must_use]
    pub const fn is_pixel(&self) -> bool {
        matches!(self.delta_mode, DeltaMode::Pixel)
    }

    /// Returns `true` if the delta is expressed in lines.
    #[inline]
    #[must_use]
    pub const fn is_line(&self) -> bool {
        matches!(self.delta_mode, DeltaMode::Line)
    }
}

/// A resize event, emitted for `WindowEvent::SurfaceResized`.
///
/// This is the native equivalent of Three.js `Renderer._onCanvasTargetResize`
/// (the canvas `resize` DOM event).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResizeEvent {
    /// The new physical width in pixels.
    pub width: u32,
    /// The new physical height in pixels.
    pub height: u32,
    /// The device pixel ratio at the time of the resize.
    pub scale_factor: f64,
}

impl ResizeEvent {
    /// The logical (CSS) width.
    #[inline]
    #[must_use]
    pub fn logical_width(&self) -> f64 {
        self.width as f64 / self.scale_factor
    }

    /// The logical (CSS) height.
    #[inline]
    #[must_use]
    pub fn logical_height(&self) -> f64 {
        self.height as f64 / self.scale_factor
    }

    /// The aspect ratio (`width / height`), or `0` for an empty surface.
    #[inline]
    #[must_use]
    pub fn aspect_ratio(&self) -> f64 {
        if self.height == 0 {
            0.0
        } else {
            self.width as f64 / self.height as f64
        }
    }
}

/// The window theme, mirroring winit's `Theme` plus the system default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum WindowTheme {
    /// Follow the system theme.
    #[default]
    System,
    /// Force the light theme.
    Light,
    /// Force the dark theme.
    Dark,
}

impl WindowTheme {
    /// Converts from an optional winit [`Theme`] (`None` means system).
    #[inline]
    #[must_use]
    pub fn from_winit(theme: Option<Theme>) -> Self {
        match theme {
            Some(Theme::Light) => Self::Light,
            Some(Theme::Dark) => Self::Dark,
            None => Self::System,
        }
    }

    /// Converts back to an optional winit [`Theme`] (`None` means system).
    #[inline]
    #[must_use]
    pub fn to_winit(self) -> Option<Theme> {
        match self {
            Self::System => None,
            Self::Light => Some(Theme::Light),
            Self::Dark => Some(Theme::Dark),
        }
    }

    /// The theme name (`"system"`, `"light"`, `"dark"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }
}

/// The DOM event type of an [`InputEvent`].
///
/// The names match the Three.js / DOM event names (`"keydown"`, `"pointermove"`,
/// `"wheel"`, `"resize"`, `"close"`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EventType {
    /// `keydown`
    KeyDown,
    /// `keyup`
    KeyUp,
    /// `pointerdown`
    PointerDown,
    /// `pointerup`
    PointerUp,
    /// `pointermove`
    PointerMove,
    /// `pointerenter`
    PointerEnter,
    /// `pointerleave`
    PointerLeave,
    /// `wheel`
    Wheel,
    /// `resize`
    Resize,
    /// `close`
    Close,
    /// `focus`
    Focus,
    /// `blur`
    Blur,
    /// `redraw`
    Redraw,
    /// `modifierschange`
    ModifiersChanged,
    /// `scale_factor_change`
    ScaleFactorChanged,
    /// `move`
    Moved,
    /// `destroy`
    Destroyed,
    /// `themechange`
    ThemeChanged,
    /// `occlude`
    Occluded,
}

impl EventType {
    /// The DOM event name.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeyDown => "keydown",
            Self::KeyUp => "keyup",
            Self::PointerDown => "pointerdown",
            Self::PointerUp => "pointerup",
            Self::PointerMove => "pointermove",
            Self::PointerEnter => "pointerenter",
            Self::PointerLeave => "pointerleave",
            Self::Wheel => "wheel",
            Self::Resize => "resize",
            Self::Close => "close",
            Self::Focus => "focus",
            Self::Blur => "blur",
            Self::Redraw => "redraw",
            Self::ModifiersChanged => "modifierschange",
            Self::ScaleFactorChanged => "scale_factor_change",
            Self::Moved => "move",
            Self::Destroyed => "destroy",
            Self::ThemeChanged => "themechange",
            Self::Occluded => "occlude",
        }
    }

    /// Builds an [`EventType`] from a DOM event name.
    #[inline]
    #[must_use]
    pub fn from_dom_name(name: &str) -> Option<Self> {
        match name {
            "keydown" => Some(Self::KeyDown),
            "keyup" => Some(Self::KeyUp),
            "pointerdown" => Some(Self::PointerDown),
            "pointerup" => Some(Self::PointerUp),
            "pointermove" => Some(Self::PointerMove),
            "pointerenter" => Some(Self::PointerEnter),
            "pointerleave" => Some(Self::PointerLeave),
            "wheel" => Some(Self::Wheel),
            "resize" => Some(Self::Resize),
            "close" => Some(Self::Close),
            "focus" => Some(Self::Focus),
            "blur" => Some(Self::Blur),
            "redraw" => Some(Self::Redraw),
            "modifierschange" => Some(Self::ModifiersChanged),
            "scale_factor_change" => Some(Self::ScaleFactorChanged),
            "move" => Some(Self::Moved),
            "destroy" => Some(Self::Destroyed),
            "themechange" => Some(Self::ThemeChanged),
            "occlude" => Some(Self::Occluded),
            _ => None,
        }
    }
}

impl fmt::Display for EventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EventType {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::from_dom_name(name).ok_or_else(|| format!("unknown event type: {name}"))
    }
}

/// A Three.js-shaped input event, translated from a winit [`WindowEvent`].
#[derive(Clone, Debug, PartialEq)]
pub enum InputEvent {
    /// A key was pressed (`keydown`).
    KeyDown(KeyboardEvent),
    /// A key was released (`keyup`).
    KeyUp(KeyboardEvent),
    /// A pointer button was pressed (`pointerdown`).
    PointerDown(PointerEvent),
    /// A pointer button was released (`pointerup`).
    PointerUp(PointerEvent),
    /// The pointer moved (`pointermove`).
    PointerMove(PointerEvent),
    /// The pointer entered the window (`pointerenter`).
    PointerEnter(PointerEvent),
    /// The pointer left the window (`pointerleave`).
    PointerLeave(PointerEvent),
    /// The wheel was scrolled (`wheel`).
    Wheel(WheelEvent),
    /// The window was resized (`resize`).
    Resize(ResizeEvent),
    /// The window requested to close (`close`).
    CloseRequested,
    /// The window gained focus (`focus`).
    FocusGained,
    /// The window lost focus (`blur`).
    FocusLost,
    /// The window requested a redraw (`redraw`).
    RedrawRequested,
    /// The keyboard modifiers changed (`modifierschange`).
    ModifiersChanged(Modifiers),
    /// The device pixel ratio changed (`scale_factor_change`).
    ScaleFactorChanged {
        /// The new device pixel ratio.
        scale_factor: f64,
    },
    /// The window was moved (`move`).
    Moved {
        /// The new x position in desktop coordinates.
        x: i32,
        /// The new y position in desktop coordinates.
        y: i32,
    },
    /// The window was destroyed (`destroy`).
    Destroyed,
    /// The system theme changed (`themechange`).
    ThemeChanged(WindowTheme),
    /// The window was occluded / unoccluded (`occlude`).
    Occluded(bool),
}

impl InputEvent {
    /// The DOM event type of this event.
    #[inline]
    #[must_use]
    pub const fn event_type(&self) -> EventType {
        match self {
            Self::KeyDown(_) => EventType::KeyDown,
            Self::KeyUp(_) => EventType::KeyUp,
            Self::PointerDown(_) => EventType::PointerDown,
            Self::PointerUp(_) => EventType::PointerUp,
            Self::PointerMove(_) => EventType::PointerMove,
            Self::PointerEnter(_) => EventType::PointerEnter,
            Self::PointerLeave(_) => EventType::PointerLeave,
            Self::Wheel(_) => EventType::Wheel,
            Self::Resize(_) => EventType::Resize,
            Self::CloseRequested => EventType::Close,
            Self::FocusGained => EventType::Focus,
            Self::FocusLost => EventType::Blur,
            Self::RedrawRequested => EventType::Redraw,
            Self::ModifiersChanged(_) => EventType::ModifiersChanged,
            Self::ScaleFactorChanged { .. } => EventType::ScaleFactorChanged,
            Self::Moved { .. } => EventType::Moved,
            Self::Destroyed => EventType::Destroyed,
            Self::ThemeChanged(_) => EventType::ThemeChanged,
            Self::Occluded(_) => EventType::Occluded,
        }
    }

    /// Returns `true` if this is a redraw request.
    #[inline]
    #[must_use]
    pub const fn is_redraw(&self) -> bool {
        matches!(self, Self::RedrawRequested)
    }

    /// Returns `true` if this is a close request.
    #[inline]
    #[must_use]
    pub const fn is_close(&self) -> bool {
        matches!(self, Self::CloseRequested)
    }

    /// Returns `true` if this is a keyboard event.
    #[inline]
    #[must_use]
    pub const fn is_keyboard(&self) -> bool {
        matches!(self, Self::KeyDown(_) | Self::KeyUp(_))
    }

    /// Returns `true` if this is a pointer event.
    #[inline]
    #[must_use]
    pub const fn is_pointer(&self) -> bool {
        matches!(
            self,
            Self::PointerDown(_)
                | Self::PointerUp(_)
                | Self::PointerMove(_)
                | Self::PointerEnter(_)
                | Self::PointerLeave(_)
        )
    }

    /// The modifier state carried by this event, if any.
    #[inline]
    #[must_use]
    pub const fn modifiers(&self) -> Option<Modifiers> {
        match self {
            Self::KeyDown(event) | Self::KeyUp(event) => Some(event.modifiers),
            Self::PointerDown(event)
            | Self::PointerUp(event)
            | Self::PointerMove(event)
            | Self::PointerEnter(event)
            | Self::PointerLeave(event) => Some(event.modifiers),
            Self::Wheel(event) => Some(event.modifiers),
            Self::ModifiersChanged(modifiers) => Some(*modifiers),
            _ => None,
        }
    }
}

/// The complete input state of a window: keyboard, pointer, size, focus and
/// lifecycle flags.
///
/// Feed winit events through [`InputState::handle_window_event`] and
/// [`InputState::handle_device_event`]; the returned [`InputEvent`]s are ready
/// to be dispatched through an [`EventDispatcher`].
#[derive(Clone, Debug)]
pub struct InputState {
    /// The keyboard state.
    pub keyboard: KeyboardState,
    /// The pointer state.
    pub pointer: PointerState,
    /// The physical width in pixels.
    pub width: u32,
    /// The physical height in pixels.
    pub height: u32,
    /// The device pixel ratio.
    pub scale_factor: f64,
    /// Whether the window currently has keyboard focus.
    pub focused: bool,
    /// Whether a close has been requested.
    pub close_requested: bool,
    /// Whether the window has been destroyed.
    pub destroyed: bool,
    /// Whether a redraw has been requested.
    pub redraw_requested: bool,
    /// The current window theme.
    pub theme: WindowTheme,
    /// Whether the window is occluded.
    pub occluded: bool,
    /// The window position in desktop coordinates.
    pub position: (i32, i32),
}

impl InputState {
    /// Creates an input state for a window of the given physical size and
    /// device pixel ratio.
    #[inline]
    #[must_use]
    pub fn new(width: u32, height: u32, scale_factor: f64) -> Self {
        Self {
            keyboard: KeyboardState::new(),
            pointer: PointerState::new(),
            width: width.max(1),
            height: height.max(1),
            scale_factor: if scale_factor > 0.0 {
                scale_factor
            } else {
                1.0
            },
            focused: false,
            close_requested: false,
            destroyed: false,
            redraw_requested: false,
            theme: WindowTheme::System,
            occluded: false,
            position: (0, 0),
        }
    }

    /// Translates a winit [`WindowEvent`] into zero or more [`InputEvent`]s,
    /// updating the state.
    ///
    /// Unhandled variants (drag-and-drop, IME, gestures, touchpad pressure,
    /// activation tokens) are ignored.
    pub fn handle_window_event(&mut self, event: WindowEvent) -> Vec<InputEvent> {
        let mut events = Vec::new();
        match event {
            WindowEvent::SurfaceResized(size) => {
                self.width = size.width;
                self.height = size.height;
                events.push(InputEvent::Resize(ResizeEvent {
                    width: size.width,
                    height: size.height,
                    scale_factor: self.scale_factor,
                }));
            }
            WindowEvent::CloseRequested => {
                self.close_requested = true;
                events.push(InputEvent::CloseRequested);
            }
            WindowEvent::Destroyed => {
                self.destroyed = true;
                events.push(InputEvent::Destroyed);
            }
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                if focused {
                    events.push(InputEvent::FocusGained);
                } else {
                    // Losing focus must release every key and button, otherwise
                    // the next frame would observe stale input state.
                    self.keyboard.release_all();
                    self.pointer.release_all();
                    events.push(InputEvent::FocusLost);
                }
            }
            WindowEvent::KeyboardInput {
                event, is_synthetic, ..
            } => {
                let keyboard_event = self.keyboard.update(&event, is_synthetic);
                if event.state.is_pressed() {
                    events.push(InputEvent::KeyDown(keyboard_event));
                } else {
                    events.push(InputEvent::KeyUp(keyboard_event));
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                let modifiers = Modifiers::from_winit(modifiers.state());
                self.keyboard.set_modifiers(modifiers);
                events.push(InputEvent::ModifiersChanged(modifiers));
            }
            WindowEvent::PointerMoved {
                position,
                primary,
                source,
                ..
            } => {
                let pointer_type = PointerType::from_winit_source(&source);
                let pointer_event =
                    self.pointer
                        .update_position(position, self.scale_factor, primary, pointer_type);
                events.push(InputEvent::PointerMove(pointer_event));
            }
            WindowEvent::PointerEntered {
                position,
                primary,
                kind,
                ..
            } => {
                self.pointer.inside = true;
                let pointer_type = PointerType::from_winit_kind(kind);
                let pointer_event =
                    self.pointer
                        .update_position(position, self.scale_factor, primary, pointer_type);
                events.push(InputEvent::PointerEnter(pointer_event));
            }
            WindowEvent::PointerLeft {
                position,
                primary,
                kind,
                ..
            } => {
                let pointer_type = PointerType::from_winit_kind(kind);
                let pointer_event =
                    self.pointer
                        .leave(position, self.scale_factor, primary, pointer_type);
                events.push(InputEvent::PointerLeave(pointer_event));
            }
            WindowEvent::PointerButton {
                state,
                position,
                primary,
                button,
                is_macos_activation_click,
                ..
            } => {
                let button = match button {
                    ButtonSource::Mouse(button) => button,
                    // Touch / tablet presses act as the primary button.
                    _ => winit::event::MouseButton::Left,
                };
                let pointer_event = self.pointer.update_button(
                    state,
                    position,
                    self.scale_factor,
                    primary,
                    button,
                    is_macos_activation_click,
                );
                if state.is_pressed() {
                    events.push(InputEvent::PointerDown(pointer_event));
                } else {
                    events.push(InputEvent::PointerUp(pointer_event));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let modifiers = self.keyboard.modifiers();
                let wheel_event = self.pointer.update_wheel(delta, modifiers);
                events.push(InputEvent::Wheel(wheel_event));
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
                events.push(InputEvent::ScaleFactorChanged { scale_factor });
            }
            WindowEvent::Moved(position) => {
                self.position = (position.x, position.y);
                events.push(InputEvent::Moved {
                    x: position.x,
                    y: position.y,
                });
            }
            WindowEvent::ThemeChanged(theme) => {
                self.theme = WindowTheme::from_winit(Some(theme));
                events.push(InputEvent::ThemeChanged(self.theme));
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                events.push(InputEvent::Occluded(occluded));
            }
            WindowEvent::RedrawRequested => {
                self.redraw_requested = true;
                events.push(InputEvent::RedrawRequested);
            }
            _ => {}
        }
        events
    }

    /// Translates a winit [`DeviceEvent`] into zero or more [`InputEvent`]s.
    ///
    /// Raw pointer motion is accumulated into [`PointerState::movement`] (the
    /// DOM `movementX` / `movementY` values) and consumed by the next pointer
    /// event. Raw wheel events are emitted as [`InputEvent::Wheel`].
    pub fn handle_device_event(&mut self, event: DeviceEvent) -> Vec<InputEvent> {
        let mut events = Vec::new();
        match event {
            DeviceEvent::PointerMotion { delta } => {
                self.pointer.update_movement(delta);
            }
            DeviceEvent::MouseWheel { delta } => {
                let modifiers = self.keyboard.modifiers();
                let wheel_event = self.pointer.update_wheel(delta, modifiers);
                events.push(InputEvent::Wheel(wheel_event));
            }
            DeviceEvent::Key(raw) => {
                if raw.state.is_pressed() {
                    self.keyboard.press_physical(raw.physical_key);
                } else {
                    self.keyboard.release_physical(raw.physical_key);
                }
            }
            DeviceEvent::Button { .. } => {}
            _ => {}
        }
        events
    }

    /// Takes and clears the close-requested flag.
    #[inline]
    #[must_use]
    pub fn take_close_requested(&mut self) -> bool {
        std::mem::take(&mut self.close_requested)
    }

    /// Takes and clears the redraw-requested flag.
    #[inline]
    #[must_use]
    pub fn take_redraw_requested(&mut self) -> bool {
        std::mem::take(&mut self.redraw_requested)
    }

    /// Resets the transient input state (keys, buttons, lifecycle flags) while
    /// keeping the window size, scale factor, theme and position.
    #[inline]
    pub fn reset(&mut self) {
        self.keyboard.reset();
        self.pointer.reset();
        self.close_requested = false;
        self.destroyed = false;
        self.redraw_requested = false;
        self.focused = false;
        self.occluded = false;
    }

    /// The physical size as `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The logical (CSS) size as `(width, height)`.
    #[inline]
    #[must_use]
    pub fn logical_size(&self) -> (f64, f64) {
        let scale = if self.scale_factor > 0.0 {
            self.scale_factor
        } else {
            1.0
        };
        (self.width as f64 / scale, self.height as f64 / scale)
    }

    /// The aspect ratio (`width / height`), or `0` for an empty window.
    #[inline]
    #[must_use]
    pub fn aspect_ratio(&self) -> f64 {
        if self.height == 0 {
            0.0
        } else {
            self.width as f64 / self.height as f64
        }
    }
}

/// A handle identifying a registered event listener.
///
/// Returned by [`EventDispatcher::add_listener`] and used to remove the
/// listener with [`EventDispatcher::remove_listener`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ListenerId(u64);

impl ListenerId {
    /// The null listener id.
    pub const NULL: ListenerId = ListenerId(0);

    /// Creates a listener id from a raw `u64`.
    #[inline]
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the raw `u64`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns `true` if this is [`ListenerId::NULL`].
    #[inline]
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

type ListenerCallback = Box<dyn FnMut(&InputEvent) + Send + Sync>;

struct Listener {
    id: ListenerId,
    callback: ListenerCallback,
}

/// A Three.js `EventDispatcher`-shaped event registry.
///
/// Listeners are registered per [`EventType`] and invoked by
/// [`EventDispatcher::dispatch_event`]. The listener list is snapshotted before
/// iteration, so removing a listener while it is being called does not skip the
/// next listener (the same `slice(0)` trick the JS implementation uses).
///
/// # Example
///
/// ```
/// use three_wgpu::window::{
///     EventDispatcher, EventType, InputEvent, KeyboardEvent, Modifiers,
/// };
/// use std::sync::mpsc;
///
/// let mut dispatcher = EventDispatcher::new();
/// let (tx, rx) = mpsc::channel();
/// dispatcher.add_listener(EventType::KeyDown, move |_event| {
///     tx.send(EventType::KeyDown).unwrap();
/// });
/// let event = InputEvent::KeyDown(KeyboardEvent {
///     key: "a".to_string(),
///     code: "KeyA".to_string(),
///     key_code: 65,
///     which: 65,
///     repeat: false,
///     location: 0,
///     modifiers: Modifiers::NONE,
///     text: Some("a".to_string()),
///     is_synthetic: false,
/// });
/// dispatcher.dispatch_event(&event);
/// assert_eq!(rx.recv(), Ok(EventType::KeyDown));
/// ```
#[derive(Default)]
pub struct EventDispatcher {
    listeners: HashMap<EventType, Vec<Listener>>,
    next_id: u64,
}

impl fmt::Debug for EventDispatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventDispatcher")
            .field("total_listener_count", &self.total_listener_count())
            .field("event_types", &self.listeners.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl EventDispatcher {
    /// Creates an empty dispatcher.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `listener` for `event_type` and returns its [`ListenerId`].
    ///
    /// The listener must be `Send + Sync + 'static` so the dispatcher can be
    /// shared across threads.
    pub fn add_listener<F>(&mut self, event_type: EventType, listener: F) -> ListenerId
    where
        F: FnMut(&InputEvent) + Send + Sync + 'static,
    {
        loop {
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id != 0 {
                break;
            }
        }
        let id = ListenerId(self.next_id);
        self.listeners
            .entry(event_type)
            .or_default()
            .push(Listener {
                id,
                callback: Box::new(listener),
            });
        id
    }

    /// Registers `listener` for a DOM event name (e.g. `"keydown"`).
    ///
    /// Returns `None` if `event_type` is not a known [`EventType`].
    pub fn add_event_listener<F>(
        &mut self,
        event_type: &str,
        listener: F,
    ) -> Option<ListenerId>
    where
        F: FnMut(&InputEvent) + Send + Sync + 'static,
    {
        let event_type = EventType::from_dom_name(event_type)?;
        Some(self.add_listener(event_type, listener))
    }

    /// Removes the listener with `id`.
    ///
    /// Returns `true` if a listener was removed.
    pub fn remove_listener(&mut self, id: ListenerId) -> bool {
        let mut removed = false;
        self.listeners.retain(|_, listeners| {
            let before = listeners.len();
            listeners.retain(|listener| listener.id != id);
            removed |= listeners.len() != before;
            !listeners.is_empty()
        });
        removed
    }

    /// Returns `true` if a listener with `id` is registered.
    #[inline]
    #[must_use]
    pub fn has_listener(&self, id: ListenerId) -> bool {
        self.listeners
            .values()
            .any(|listeners| listeners.iter().any(|listener| listener.id == id))
    }

    /// The number of listeners registered for `event_type`.
    #[inline]
    #[must_use]
    pub fn listener_count(&self, event_type: EventType) -> usize {
        self.listeners.get(&event_type).map_or(0, Vec::len)
    }

    /// The total number of registered listeners.
    #[inline]
    #[must_use]
    pub fn total_listener_count(&self) -> usize {
        self.listeners.values().map(Vec::len).sum()
    }

    /// Dispatches `event` to every listener registered for its [`EventType`].
    ///
    /// The listener list is snapshotted before iteration, so listeners may
    /// remove themselves (or each other) during dispatch without skipping
    /// listeners.
    pub fn dispatch_event(&mut self, event: &InputEvent) {
        let event_type = event.event_type();
        let Some(ids) = self
            .listeners
            .get(&event_type)
            .map(|listeners| {
                listeners
                    .iter()
                    .map(|listener| listener.id)
                    .collect::<Vec<_>>()
            })
        else {
            return;
        };
        for id in ids {
            let Some(listeners) = self.listeners.get_mut(&event_type) else {
                continue;
            };
            let Some(index) = listeners
                .iter()
                .position(|listener| listener.id == id)
            else {
                continue;
            };
            let callback = &mut listeners[index].callback;
            callback(event);
        }
    }

    /// Removes every listener.
    #[inline]
    pub fn clear(&mut self) {
        self.listeners.clear();
    }

    /// Returns `true` if no listeners are registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_listener_count() == 0
    }
}

/// A native window wrapper with cached state.
///
/// The underlying winit window is owned by the wrapper and is closed (dropped)
/// when [`Window::close`] is called or the wrapper is dropped.
pub struct Window {
    inner: Option<Box<dyn WinitWindow>>,
    id: WindowId,
    width: u32,
    height: u32,
    scale_factor: f64,
    title: String,
    visible: bool,
    resizable: bool,
    focused: bool,
    cursor_visible: bool,
    cursor_grab: bool,
    theme: WindowTheme,
    content_protected: bool,
    minimized: bool,
    maximized: bool,
    fullscreen: bool,
    decorations: bool,
    transparent: bool,
    closed: bool,
}

impl fmt::Debug for Window {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Window")
            .field("id", &self.id)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("scale_factor", &self.scale_factor)
            .field("title", &self.title)
            .field("visible", &self.visible)
            .field("resizable", &self.resizable)
            .field("focused", &self.focused)
            .field("closed", &self.closed)
            .finish()
    }
}

impl Window {
    /// Wraps a winit window, caching the state winit can report.
    #[must_use]
    pub fn from_winit(inner: Box<dyn WinitWindow>) -> Self {
        let id = inner.id();
        let size = inner.surface_size();
        let scale_factor = inner.scale_factor();
        let title = inner.title();
        let visible = inner.is_visible().unwrap_or(true);
        let resizable = inner.is_resizable();
        let theme = WindowTheme::from_winit(inner.theme());
        let minimized = inner.is_minimized().unwrap_or(false);
        let maximized = inner.is_maximized();
        let fullscreen = inner.fullscreen().is_some();
        Self {
            inner: Some(inner),
            id,
            width: size.width.max(1),
            height: size.height.max(1),
            scale_factor: if scale_factor > 0.0 {
                scale_factor
            } else {
                1.0
            },
            title,
            visible,
            resizable,
            focused: false,
            cursor_visible: true,
            cursor_grab: false,
            theme,
            content_protected: false,
            minimized,
            maximized,
            fullscreen,
            decorations: true,
            transparent: false,
            closed: false,
        }
    }

    /// The window identifier.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> WindowId {
        self.id
    }

    /// The physical width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The physical height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The physical size as `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The device pixel ratio.
    #[inline]
    #[must_use]
    pub const fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// The window title.
    #[inline]
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Whether the window is visible.
    #[inline]
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Whether the window is resizable.
    #[inline]
    #[must_use]
    pub const fn is_resizable(&self) -> bool {
        self.resizable
    }

    /// Whether the window currently has keyboard focus.
    #[inline]
    #[must_use]
    pub const fn is_focused(&self) -> bool {
        self.focused
    }

    /// Whether the cursor is visible.
    #[inline]
    #[must_use]
    pub const fn is_cursor_visible(&self) -> bool {
        self.cursor_visible
    }

    /// Whether the cursor is grabbed (locked).
    #[inline]
    #[must_use]
    pub const fn is_cursor_grab(&self) -> bool {
        self.cursor_grab
    }

    /// The current window theme.
    #[inline]
    #[must_use]
    pub const fn theme(&self) -> WindowTheme {
        self.theme
    }

    /// Whether the window content is protected from capture.
    #[inline]
    #[must_use]
    pub const fn is_content_protected(&self) -> bool {
        self.content_protected
    }

    /// Whether the window is minimized.
    #[inline]
    #[must_use]
    pub const fn is_minimized(&self) -> bool {
        self.minimized
    }

    /// Whether the window is maximized.
    #[inline]
    #[must_use]
    pub const fn is_maximized(&self) -> bool {
        self.maximized
    }

    /// Whether the window is fullscreen.
    #[inline]
    #[must_use]
    pub const fn is_fullscreen(&self) -> bool {
        self.fullscreen
    }

    /// Whether the window has decorations (title bar, borders).
    #[inline]
    #[must_use]
    pub const fn has_decorations(&self) -> bool {
        self.decorations
    }

    /// Whether the window is transparent.
    #[inline]
    #[must_use]
    pub const fn is_transparent(&self) -> bool {
        self.transparent
    }

    /// Whether the window has been closed.
    #[inline]
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// The window position in desktop coordinates, if the platform reports it.
    #[must_use]
    pub fn outer_position(&self) -> Option<(i32, i32)> {
        let inner = self.inner.as_ref()?;
        inner
            .outer_position()
            .ok()
            .map(|position| (position.x, position.y))
    }

    /// A reference to the underlying winit window.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn inner(&self) -> WindowResult<&dyn WinitWindow> {
        self.inner
            .as_deref()
            .ok_or_else(|| WindowError::InvalidState("window is closed".to_string()))
    }

    /// Consumes the wrapper and returns the underlying winit window.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> Option<Box<dyn WinitWindow>> {
        self.inner
    }

    /// Resizes the window to the given physical size.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_size(&mut self, width: u32, height: u32) -> WindowResult<()> {
        let inner = self.inner()?;
        let _ = inner.request_surface_size(Size::Physical(PhysicalSize::new(width, height)));
        self.width = width.max(1);
        self.height = height.max(1);
        Ok(())
    }

    /// Sets the minimum resizable size.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_min_size(&mut self, width: u32, height: u32) -> WindowResult<()> {
        self.inner()?
            .set_min_surface_size(Some(Size::Physical(PhysicalSize::new(width, height))));
        Ok(())
    }

    /// Sets the maximum resizable size.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_max_size(&mut self, width: u32, height: u32) -> WindowResult<()> {
        self.inner()?
            .set_max_surface_size(Some(Size::Physical(PhysicalSize::new(width, height))));
        Ok(())
    }

    /// Sets the window title.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_title(&mut self, title: &str) -> WindowResult<()> {
        self.inner()?.set_title(title);
        self.title.clear();
        self.title.push_str(title);
        Ok(())
    }

    /// Shows or hides the window.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_visible(&mut self, visible: bool) -> WindowResult<()> {
        self.inner()?.set_visible(visible);
        self.visible = visible;
        Ok(())
    }

    /// Enables or disables resizing.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_resizable(&mut self, resizable: bool) -> WindowResult<()> {
        self.inner()?.set_resizable(resizable);
        self.resizable = resizable;
        Ok(())
    }

    /// Moves the cursor to the given logical position.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed, or
    /// [`WindowError::Request`] if the platform rejects the request.
    pub fn set_cursor_position(&mut self, x: f64, y: f64) -> WindowResult<()> {
        self.inner()?
            .set_cursor_position(Position::Logical(LogicalPosition::new(x, y)))
            .map_err(|error| WindowError::Request(error.to_string()))
    }

    /// Shows or hides the cursor.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_cursor_visible(&mut self, visible: bool) -> WindowResult<()> {
        self.inner()?.set_cursor_visible(visible);
        self.cursor_visible = visible;
        Ok(())
    }

    /// Grabs (locks) or releases the cursor.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed, or
    /// [`WindowError::Request`] if the platform rejects the request.
    pub fn set_cursor_grab(&mut self, grab: bool) -> WindowResult<()> {
        let mode = if grab {
            CursorGrabMode::Locked
        } else {
            CursorGrabMode::None
        };
        self.inner()?
            .set_cursor_grab(mode)
            .map_err(|error| WindowError::Request(error.to_string()))?;
        self.cursor_grab = grab;
        Ok(())
    }

    /// Sets the cursor icon.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_cursor_icon(&mut self, icon: CursorIcon) -> WindowResult<()> {
        self.inner()?.set_cursor(Cursor::Icon(icon));
        Ok(())
    }

    /// Sets the window theme.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_theme(&mut self, theme: WindowTheme) -> WindowResult<()> {
        self.inner()?.set_theme(theme.to_winit());
        self.theme = theme;
        Ok(())
    }

    /// Enables or disables content protection (screenshare / capture blocking).
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_content_protected(&mut self, protected: bool) -> WindowResult<()> {
        self.inner()?.set_content_protected(protected);
        self.content_protected = protected;
        Ok(())
    }

    /// Minimizes or restores the window.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_minimized(&mut self, minimized: bool) -> WindowResult<()> {
        self.inner()?.set_minimized(minimized);
        self.minimized = minimized;
        Ok(())
    }

    /// Maximizes or restores the window.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_maximized(&mut self, maximized: bool) -> WindowResult<()> {
        self.inner()?.set_maximized(maximized);
        self.maximized = maximized;
        Ok(())
    }

    /// Enters or leaves borderless fullscreen.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_fullscreen(&mut self, fullscreen: bool) -> WindowResult<()> {
        let mode = if fullscreen {
            Some(Fullscreen::Borderless(None))
        } else {
            None
        };
        self.inner()?.set_fullscreen(mode);
        self.fullscreen = fullscreen;
        Ok(())
    }

    /// Enables or disables window decorations.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_decorations(&mut self, decorations: bool) -> WindowResult<()> {
        self.inner()?.set_decorations(decorations);
        self.decorations = decorations;
        Ok(())
    }

    /// Enables or disables window transparency.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the window has been closed.
    pub fn set_transparent(&mut self, transparent: bool) -> WindowResult<()> {
        self.inner()?.set_transparent(transparent);
        self.transparent = transparent;
        Ok(())
    }

    /// Requests a redraw.
    #[inline]
    pub fn request_redraw(&self) {
        if let Some(inner) = &self.inner {
            inner.request_redraw();
        }
    }

    /// Requests the user's attention (flashes the taskbar / dock icon).
    #[inline]
    pub fn request_user_attention(&self) {
        if let Some(inner) = &self.inner {
            inner.request_user_attention(None);
        }
    }

    /// Closes (drops) the underlying window.
    #[inline]
    pub fn close(&mut self) {
        self.inner.take();
        self.closed = true;
    }

    /// Synchronizes the cached state from an [`InputState`].
    #[inline]
    pub fn sync_from_input(&mut self, input: &InputState) {
        self.width = input.width;
        self.height = input.height;
        self.scale_factor = input.scale_factor;
        self.focused = input.focused;
        self.theme = input.theme;
    }
}

/// A builder for [`Window`]s, mirroring `WindowAttributes`.
///
/// The defaults are a 1280×720, resizable, decorated, visible window titled
/// `"three-rs"`.
#[derive(Clone, Debug)]
pub struct WindowBuilder {
    title: String,
    width: u32,
    height: u32,
    min_size: Option<(u32, u32)>,
    max_size: Option<(u32, u32)>,
    resizable: bool,
    visible: bool,
    decorations: bool,
    transparent: bool,
    fullscreen: bool,
    maximized: bool,
    position: Option<(i32, i32)>,
    cursor_visible: bool,
    cursor_grab: bool,
    cursor_icon: CursorIcon,
    theme: WindowTheme,
    content_protected: bool,
    active: bool,
    always_on_top: bool,
}

impl Default for WindowBuilder {
    fn default() -> Self {
        Self {
            title: "three-rs".to_string(),
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            min_size: None,
            max_size: None,
            resizable: true,
            visible: true,
            decorations: true,
            transparent: false,
            fullscreen: false,
            maximized: false,
            position: None,
            cursor_visible: true,
            cursor_grab: false,
            cursor_icon: CursorIcon::default(),
            theme: WindowTheme::System,
            content_protected: false,
            active: true,
            always_on_top: false,
        }
    }
}

impl WindowBuilder {
    /// Creates a builder with the default attributes.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the window title.
    #[inline]
    #[must_use]
    pub fn with_title(mut self, title: &str) -> Self {
        self.title = title.to_string();
        self
    }

    /// Sets the initial physical size.
    #[inline]
    #[must_use]
    pub fn with_inner_size(mut self, width: u32, height: u32) -> Self {
        self.width = width.max(1);
        self.height = height.max(1);
        self
    }

    /// Sets the minimum resizable size.
    #[inline]
    #[must_use]
    pub fn with_min_inner_size(mut self, width: u32, height: u32) -> Self {
        self.min_size = Some((width, height));
        self
    }

    /// Sets the maximum resizable size.
    #[inline]
    #[must_use]
    pub fn with_max_inner_size(mut self, width: u32, height: u32) -> Self {
        self.max_size = Some((width, height));
        self
    }

    /// Enables or disables resizing.
    #[inline]
    #[must_use]
    pub fn with_resizable(mut self, resizable: bool) -> Self {
        self.resizable = resizable;
        self
    }

    /// Shows or hides the window.
    #[inline]
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Enables or disables window decorations.
    #[inline]
    #[must_use]
    pub fn with_decorations(mut self, decorations: bool) -> Self {
        self.decorations = decorations;
        self
    }

    /// Enables or disables window transparency.
    #[inline]
    #[must_use]
    pub fn with_transparent(mut self, transparent: bool) -> Self {
        self.transparent = transparent;
        self
    }

    /// Enters borderless fullscreen.
    #[inline]
    #[must_use]
    pub fn with_fullscreen(mut self, fullscreen: bool) -> Self {
        self.fullscreen = fullscreen;
        self
    }

    /// Starts maximized.
    #[inline]
    #[must_use]
    pub fn with_maximized(mut self, maximized: bool) -> Self {
        self.maximized = maximized;
        self
    }

    /// Sets the initial desktop position.
    #[inline]
    #[must_use]
    pub fn with_position(mut self, x: i32, y: i32) -> Self {
        self.position = Some((x, y));
        self
    }

    /// Shows or hides the cursor.
    #[inline]
    #[must_use]
    pub fn with_cursor_visible(mut self, visible: bool) -> Self {
        self.cursor_visible = visible;
        self
    }

    /// Grabs (locks) the cursor.
    #[inline]
    #[must_use]
    pub fn with_cursor_grab(mut self, grab: bool) -> Self {
        self.cursor_grab = grab;
        self
    }

    /// Sets the cursor icon.
    #[inline]
    #[must_use]
    pub fn with_cursor_icon(mut self, icon: CursorIcon) -> Self {
        self.cursor_icon = icon;
        self
    }

    /// Sets the window theme.
    #[inline]
    #[must_use]
    pub fn with_theme(mut self, theme: WindowTheme) -> Self {
        self.theme = theme;
        self
    }

    /// Enables or disables content protection.
    #[inline]
    #[must_use]
    pub fn with_content_protected(mut self, protected: bool) -> Self {
        self.content_protected = protected;
        self
    }

    /// Whether the window should be focused when shown.
    #[inline]
    #[must_use]
    pub fn with_active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }

    /// Keeps the window above normal windows.
    #[inline]
    #[must_use]
    pub fn with_always_on_top(mut self, always_on_top: bool) -> Self {
        self.always_on_top = always_on_top;
        self
    }

    /// Creates the window from the given active event loop.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::CreateWindow`] if the platform rejects the
    /// attributes, or [`WindowError::Request`] if the initial cursor grab is
    /// rejected.
    pub fn build(&self, event_loop: &dyn ActiveEventLoop) -> WindowResult<Window> {
        let mut attrs = WindowAttributes::default();
        attrs = attrs.with_title(self.title.as_str());
        attrs = attrs
            .with_surface_size(Size::Physical(PhysicalSize::new(self.width, self.height)));
        if let Some((width, height)) = self.min_size {
            attrs = attrs
                .with_min_surface_size(Size::Physical(PhysicalSize::new(width, height)));
        }
        if let Some((width, height)) = self.max_size {
            attrs = attrs
                .with_max_surface_size(Size::Physical(PhysicalSize::new(width, height)));
        }
        attrs = attrs.with_resizable(self.resizable);
        attrs = attrs.with_visible(self.visible);
        attrs = attrs.with_decorations(self.decorations);
        attrs = attrs.with_transparent(self.transparent);
        if self.fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        attrs = attrs.with_maximized(self.maximized);
        if let Some((x, y)) = self.position {
            attrs = attrs
                .with_position(Position::Logical(LogicalPosition::new(f64::from(x), f64::from(y))));
        }
        attrs = attrs.with_cursor(Cursor::Icon(self.cursor_icon));
        attrs = attrs.with_theme(self.theme.to_winit());
        attrs = attrs.with_content_protected(self.content_protected);
        attrs = attrs.with_active(self.active);
        if self.always_on_top {
            attrs = attrs.with_window_level(WindowLevel::AlwaysOnTop);
        }
        let inner = event_loop.create_window(attrs)?;
        let mut window = Window::from_winit(inner);
        window.cursor_visible = self.cursor_visible;
        window.cursor_grab = self.cursor_grab;
        window.content_protected = self.content_protected;
        window.decorations = self.decorations;
        window.transparent = self.transparent;
        window.theme = self.theme;
        window.visible = self.visible;
        window.resizable = self.resizable;
        window.maximized = self.maximized;
        window.fullscreen = self.fullscreen;
        if self.cursor_grab {
            let _ = window.set_cursor_grab(true);
        }
        if !self.cursor_visible {
            let _ = window.set_cursor_visible(false);
        }
        Ok(window)
    }
}

/// The context passed to a [`WindowEventLoop`] frame callback.
///
/// It gives the callback mutable access to the input state, the event
/// dispatcher and the window map, plus the active winit event loop (for
/// creating windows) and the frame timing.
pub struct WindowEventLoopCtx<'a> {
    /// The input state.
    pub input: &'a mut InputState,
    /// The event dispatcher.
    pub dispatcher: &'a mut EventDispatcher,
    /// The windows created so far, keyed by [`WindowId`].
    pub windows: &'a mut HashMap<WindowId, Window>,
    /// The active winit event loop.
    pub event_loop: &'a dyn ActiveEventLoop,
    /// The time since the previous frame, in seconds.
    pub delta_time: f64,
    /// The current frame number (starting at 1).
    pub frame_count: u64,
    /// Set to `true` to stop the event loop after this frame.
    pub exit: bool,
}

impl WindowEventLoopCtx<'_> {
    /// Creates a window from `builder` and inserts it into [`WindowEventLoopCtx::windows`].
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::CreateWindow`] if the platform rejects the
    /// attributes.
    pub fn create_window(&mut self, builder: &WindowBuilder) -> WindowResult<WindowId> {
        let window = builder.build(self.event_loop)?;
        let id = window.id();
        self.windows.insert(id, window);
        Ok(id)
    }

    /// Returns a reference to the window with `id`.
    #[inline]
    #[must_use]
    pub fn window(&self, id: WindowId) -> Option<&Window> {
        self.windows.get(&id)
    }

    /// Returns a mutable reference to the window with `id`.
    #[inline]
    #[must_use]
    pub fn window_mut(&mut self, id: WindowId) -> Option<&mut Window> {
        self.windows.get_mut(&id)
    }

    /// Removes and returns the window with `id`.
    #[inline]
    pub fn remove_window(&mut self, id: WindowId) -> Option<Window> {
        self.windows.remove(&id)
    }

    /// Requests a redraw for every window.
    pub fn request_redraw_all(&self) {
        for window in self.windows.values() {
            window.request_redraw();
        }
    }

    /// Closes every window.
    pub fn close_all(&mut self) {
        for window in self.windows.values_mut() {
            window.close();
        }
    }
}

/// A winit event loop that translates window events into Three.js-shaped
/// [`InputEvent`]s and drives a per-frame callback.
///
/// # Example
///
/// ```no_run
/// use three_wgpu::window::{EventType, WindowBuilder, WindowEventLoop};
///
/// # fn main() -> Result<(), three_wgpu::WindowError> {
/// let mut event_loop = WindowEventLoop::new()?;
/// event_loop.add_listener(EventType::Close, |_| {});
/// event_loop.run(|ctx| {
///     if ctx.windows.is_empty() {
///         ctx.create_window(&WindowBuilder::default()).unwrap();
///     }
/// })?;
/// # Ok(())
/// # }
/// ```
pub struct WindowEventLoop {
    event_loop: Option<EventLoop>,
    windows: HashMap<WindowId, Window>,
    dispatcher: EventDispatcher,
    input: InputState,
    control_flow: ControlFlow,
    exit: bool,
    frame_count: u64,
    last_frame_time: Option<Instant>,
}

impl WindowEventLoop {
    /// Creates a new event loop with the default control flow
    /// ([`ControlFlow::Poll`]).
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::EventLoop`] if the platform cannot create an
    /// event loop (for example, no display server).
    pub fn new() -> WindowResult<Self> {
        let event_loop = EventLoop::new()?;
        Ok(Self {
            event_loop: Some(event_loop),
            windows: HashMap::new(),
            dispatcher: EventDispatcher::new(),
            input: InputState::new(DEFAULT_WIDTH, DEFAULT_HEIGHT, 1.0),
            control_flow: ControlFlow::Poll,
            exit: false,
            frame_count: 0,
            last_frame_time: None,
        })
    }

    /// The underlying winit event loop, if it has not been consumed by
    /// [`WindowEventLoop::run`].
    #[inline]
    #[must_use]
    pub fn event_loop(&self) -> Option<&EventLoop> {
        self.event_loop.as_ref()
    }

    /// Creates a proxy that can wake the event loop from another thread.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::InvalidState`] if the event loop has been
    /// consumed by [`WindowEventLoop::run`].
    pub fn create_proxy(&self) -> WindowResult<EventLoopProxy> {
        let event_loop = self
            .event_loop
            .as_ref()
            .ok_or_else(|| WindowError::InvalidState("event loop already consumed".to_string()))?;
        Ok(event_loop.create_proxy())
    }

    /// Sets the control flow.
    ///
    /// With [`ControlFlow::Poll`] the frame callback is driven from
    /// `about_to_wait`; with [`ControlFlow::Wait`] it is driven from
    /// `RedrawRequested` events (on-demand rendering).
    #[inline]
    pub fn set_control_flow(&mut self, control_flow: ControlFlow) {
        self.control_flow = control_flow;
        if let Some(event_loop) = &self.event_loop {
            event_loop.set_control_flow(control_flow);
        }
    }

    /// The current control flow.
    #[inline]
    #[must_use]
    pub const fn control_flow(&self) -> ControlFlow {
        self.control_flow
    }

    /// Registers an event listener.
    #[inline]
    pub fn add_listener<F>(&mut self, event_type: EventType, listener: F) -> ListenerId
    where
        F: FnMut(&InputEvent) + Send + Sync + 'static,
    {
        self.dispatcher.add_listener(event_type, listener)
    }

    /// Removes an event listener.
    #[inline]
    pub fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.dispatcher.remove_listener(id)
    }

    /// The event dispatcher.
    #[inline]
    #[must_use]
    pub fn dispatcher(&mut self) -> &mut EventDispatcher {
        &mut self.dispatcher
    }

    /// The input state.
    #[inline]
    #[must_use]
    pub const fn input(&self) -> &InputState {
        &self.input
    }

    /// A mutable reference to the input state.
    #[inline]
    #[must_use]
    pub fn input_mut(&mut self) -> &mut InputState {
        &mut self.input
    }

    /// The windows, keyed by [`WindowId`].
    #[inline]
    #[must_use]
    pub fn windows(&self) -> &HashMap<WindowId, Window> {
        &self.windows
    }

    /// A mutable reference to the window map.
    #[inline]
    #[must_use]
    pub fn windows_mut(&mut self) -> &mut HashMap<WindowId, Window> {
        &mut self.windows
    }

    /// Returns a reference to the window with `id`.
    #[inline]
    #[must_use]
    pub fn window(&self, id: WindowId) -> Option<&Window> {
        self.windows.get(&id)
    }

    /// Returns a mutable reference to the window with `id`.
    #[inline]
    #[must_use]
    pub fn window_mut(&mut self, id: WindowId) -> Option<&mut Window> {
        self.windows.get_mut(&id)
    }

    /// Inserts a window and returns its identifier.
    #[inline]
    pub fn insert_window(&mut self, window: Window) -> WindowId {
        let id = window.id();
        self.windows.insert(id, window);
        id
    }

    /// Removes and returns the window with `id`.
    #[inline]
    pub fn remove_window(&mut self, id: WindowId) -> Option<Window> {
        self.windows.remove(&id)
    }

    /// The number of frames driven so far.
    #[inline]
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Whether the loop has been asked to exit.
    #[inline]
    #[must_use]
    pub const fn is_exit(&self) -> bool {
        self.exit
    }

    /// Requests the loop to exit after the current frame.
    #[inline]
    pub fn exit(&mut self) {
        self.exit = true;
    }

    /// Runs the event loop until exit, driving `callback` once per frame.
    ///
    /// The callback receives a [`WindowEventLoopCtx`] with mutable access to the
    /// input state, dispatcher and windows. Set [`WindowEventLoopCtx::exit`] to
    /// `true` to stop the loop after the frame.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::EventLoop`] if the platform event loop fails.
    pub fn run<F>(mut self, callback: F) -> WindowResult<()>
    where
        F: for<'a, 'b> FnMut(&'a mut WindowEventLoopCtx<'b>) + Send + Sync + 'static,
    {
        let event_loop = self.event_loop.take().ok_or_else(|| {
            WindowError::InvalidState("event loop already consumed".to_string())
        })?;
        let handler = AppHandler {
            windows: self.windows,
            dispatcher: self.dispatcher,
            input: self.input,
            control_flow: self.control_flow,
            exit: self.exit,
            frame_count: self.frame_count,
            last_frame_time: self.last_frame_time,
            callback: Box::new(callback),
        };
        event_loop.run_app(Box::new(handler))?;
        Ok(())
    }
}

/// The private `ApplicationHandler` implementation behind [`WindowEventLoop`].
struct AppHandler {
    windows: HashMap<WindowId, Window>,
    dispatcher: EventDispatcher,
    input: InputState,
    control_flow: ControlFlow,
    exit: bool,
    frame_count: u64,
    last_frame_time: Option<Instant>,
    callback: Box<dyn for<'a, 'b> FnMut(&'a mut WindowEventLoopCtx<'b>) + Send + Sync>,
}

impl AppHandler {
    /// Drives one frame: increments the frame counter, computes the delta time
    /// and invokes the user callback.
    fn drive_frame(&mut self, event_loop: &dyn ActiveEventLoop) {
        self.frame_count = self.frame_count.wrapping_add(1);
        let now = Instant::now();
        let delta_time = self
            .last_frame_time
            .map_or(0.0, |last| now.duration_since(last).as_secs_f64());
        self.last_frame_time = Some(now);
        let Self {
            input,
            dispatcher,
            windows,
            callback,
            frame_count,
            exit,
            ..
        } = self;
        let mut ctx = WindowEventLoopCtx {
            input,
            dispatcher,
            windows,
            event_loop,
            delta_time,
            frame_count: *frame_count,
            exit: false,
        };
        callback(&mut ctx);
        *exit = ctx.exit;
    }
}

impl ApplicationHandler for AppHandler {
    fn new_events(&mut self, _event_loop: &dyn ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::Init) {
            self.input.reset();
        }
    }

    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn destroy_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {
        self.windows.clear();
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let events = self.input.handle_window_event(event);
        for event in &events {
            self.dispatcher.dispatch_event(event);
        }
        let close = self.input.close_requested;
        let continuous = self.control_flow == ControlFlow::Poll;
        let on_demand_redraw = !continuous && events.iter().any(InputEvent::is_redraw);
        if let Some(window) = self.windows.get_mut(&window_id) {
            window.sync_from_input(&self.input);
            if continuous {
                window.request_redraw();
            }
        }
        if close {
            self.exit = true;
        }
        if on_demand_redraw {
            self.drive_frame(event_loop);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &dyn ActiveEventLoop,
        _device_id: Option<winit::event::DeviceId>,
        event: DeviceEvent,
    ) {
        let _ = self.input.handle_device_event(event);
    }

    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        if self.exit {
            event_loop.exit();
            return;
        }
        if self.control_flow == ControlFlow::Poll {
            self.drive_frame(event_loop);
        }
    }
}

/// Converts a winit physical position to a logical [`Vector2`].
#[inline]
fn logical_position(physical: PhysicalPosition<f64>, scale_factor: f64) -> Vector2 {
    let scale = if scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    Vector2::new((physical.x / scale) as f32, (physical.y / scale) as f32)
}

/// The DOM `KeyboardEvent.key` string for a winit logical key.
fn key_name(key: &Key) -> String {
    match key {
        Key::Character(text) => text.to_string(),
        Key::Named(named) => named.to_string(),
        Key::Dead(Some(character)) => character.to_string(),
        Key::Dead(None) => "Dead".to_string(),
        Key::Unidentified(_) => "Unidentified".to_string(),
    }
}

/// The DOM `KeyboardEvent.code` string for a winit physical key.
fn code_name(key: &PhysicalKey) -> String {
    match key {
        PhysicalKey::Code(code) => code.to_string(),
        PhysicalKey::Unidentified(_) => "Unidentified".to_string(),
    }
}

/// The DOM `KeyboardEvent.location` numeric value.
#[inline]
fn location_value(location: KeyLocation) -> u32 {
    match location {
        KeyLocation::Standard => 0,
        KeyLocation::Left => 1,
        KeyLocation::Right => 2,
        KeyLocation::Numpad => 3,
    }
}

/// The deprecated DOM `KeyboardEvent.keyCode` / `which` value.
///
/// This is the USB HID / Windows VK mapping used by browsers for the physical
/// key, not the logical character. Unknown keys map to `0`.
fn key_code_for(physical_key: &PhysicalKey, _location: KeyLocation) -> u32 {
    match physical_key {
        PhysicalKey::Code(code) => match code {
            KeyCode::KeyA => 65,
            KeyCode::KeyB => 66,
            KeyCode::KeyC => 67,
            KeyCode::KeyD => 68,
            KeyCode::KeyE => 69,
            KeyCode::KeyF => 70,
            KeyCode::KeyG => 71,
            KeyCode::KeyH => 72,
            KeyCode::KeyI => 73,
            KeyCode::KeyJ => 74,
            KeyCode::KeyK => 75,
            KeyCode::KeyL => 76,
            KeyCode::KeyM => 77,
            KeyCode::KeyN => 78,
            KeyCode::KeyO => 79,
            KeyCode::KeyP => 80,
            KeyCode::KeyQ => 81,
            KeyCode::KeyR => 82,
            KeyCode::KeyS => 83,
            KeyCode::KeyT => 84,
            KeyCode::KeyU => 85,
            KeyCode::KeyV => 86,
            KeyCode::KeyW => 87,
            KeyCode::KeyX => 88,
            KeyCode::KeyY => 89,
            KeyCode::KeyZ => 90,
            KeyCode::Digit0 => 48,
            KeyCode::Digit1 => 49,
            KeyCode::Digit2 => 50,
            KeyCode::Digit3 => 51,
            KeyCode::Digit4 => 52,
            KeyCode::Digit5 => 53,
            KeyCode::Digit6 => 54,
            KeyCode::Digit7 => 55,
            KeyCode::Digit8 => 56,
            KeyCode::Digit9 => 57,
            KeyCode::Escape => 27,
            KeyCode::F1 => 112,
            KeyCode::F2 => 113,
            KeyCode::F3 => 114,
            KeyCode::F4 => 115,
            KeyCode::F5 => 116,
            KeyCode::F6 => 117,
            KeyCode::F7 => 118,
            KeyCode::F8 => 119,
            KeyCode::F9 => 120,
            KeyCode::F10 => 121,
            KeyCode::F11 => 122,
            KeyCode::F12 => 123,
            KeyCode::F13 => 124,
            KeyCode::F14 => 125,
            KeyCode::F15 => 126,
            KeyCode::F16 => 127,
            KeyCode::F17 => 128,
            KeyCode::F18 => 129,
            KeyCode::F19 => 130,
            KeyCode::F20 => 131,
            KeyCode::F21 => 132,
            KeyCode::F22 => 133,
            KeyCode::F23 => 134,
            KeyCode::F24 => 135,
            KeyCode::Enter => 13,
            KeyCode::Tab => 9,
            KeyCode::Backspace => 8,
            KeyCode::Space => 32,
            KeyCode::ArrowUp => 38,
            KeyCode::ArrowDown => 40,
            KeyCode::ArrowLeft => 37,
            KeyCode::ArrowRight => 39,
            KeyCode::Home => 36,
            KeyCode::End => 35,
            KeyCode::PageUp => 33,
            KeyCode::PageDown => 34,
            KeyCode::Insert => 45,
            KeyCode::Delete => 46,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => 16,
            KeyCode::ControlLeft | KeyCode::ControlRight => 17,
            KeyCode::AltLeft | KeyCode::AltRight => 18,
            KeyCode::MetaLeft => 91,
            KeyCode::MetaRight => 92,
            KeyCode::CapsLock => 20,
            KeyCode::NumLock => 144,
            KeyCode::ScrollLock => 145,
            KeyCode::PrintScreen => 44,
            KeyCode::Pause => 19,
            KeyCode::ContextMenu => 93,
            KeyCode::Help => 47,
            KeyCode::Numpad0 => 96,
            KeyCode::Numpad1 => 97,
            KeyCode::Numpad2 => 98,
            KeyCode::Numpad3 => 99,
            KeyCode::Numpad4 => 100,
            KeyCode::Numpad5 => 101,
            KeyCode::Numpad6 => 102,
            KeyCode::Numpad7 => 103,
            KeyCode::Numpad8 => 104,
            KeyCode::Numpad9 => 105,
            KeyCode::NumpadAdd => 107,
            KeyCode::NumpadSubtract => 109,
            KeyCode::NumpadMultiply => 106,
            KeyCode::NumpadDivide => 111,
            KeyCode::NumpadDecimal => 110,
            KeyCode::NumpadEnter => 13,
            KeyCode::NumpadEqual => 141,
            KeyCode::NumpadComma => 110,
            KeyCode::NumpadBackspace => 8,
            KeyCode::NumpadClear => 144,
            KeyCode::Semicolon => 186,
            KeyCode::Equal => 187,
            KeyCode::Comma => 188,
            KeyCode::Minus => 189,
            KeyCode::Period => 190,
            KeyCode::Slash => 191,
            KeyCode::Backquote => 192,
            KeyCode::BracketLeft => 219,
            KeyCode::Backslash => 220,
            KeyCode::BracketRight => 221,
            KeyCode::Quote => 222,
            KeyCode::IntlBackslash => 92,
            _ => 0,
        },
        PhysicalKey::Unidentified(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, Weak};

    use super::*;
    use winit::{
        event::{
            ButtonSource, DeviceEvent as WinitDeviceEvent, Modifiers as WinitModifiers,
            MouseScrollDelta as WinitMouseScrollDelta, PointerKind, PointerSource, ScrollSource,
            SurfaceSizeWriter, TouchPhase,
        },
        keyboard::{ModifiersKeys, ModifiersState, NamedKey},
    };

    /// Builds a winit [`KeyEvent`] for `code`.
    fn key_event(code: KeyCode, state: ElementState, repeat: bool) -> KeyEvent {
        let logical_key = match code {
            KeyCode::KeyA => Key::Character("a".into()),
            KeyCode::Enter => Key::Named(NamedKey::Enter),
            KeyCode::ArrowUp => Key::Named(NamedKey::ArrowUp),
            KeyCode::ShiftLeft => Key::Named(NamedKey::Shift),
            _ => Key::Character("x".into()),
        };
        KeyEvent {
            physical_key: PhysicalKey::Code(code),
            logical_key,
            text: Some("x".into()),
            location: KeyLocation::Standard,
            state,
            repeat,
            text_with_all_modifiers: Some("x".into()),
            key_without_modifiers: Key::Character("x".into()),
        }
    }

    fn keyboard_input(event: KeyEvent, is_synthetic: bool) -> WindowEvent {
        WindowEvent::KeyboardInput {
            device_id: None,
            event,
            is_synthetic,
        }
    }

    fn pointer_moved(x: f64, y: f64) -> WindowEvent {
        WindowEvent::PointerMoved {
            device_id: None,
            position: PhysicalPosition::new(x, y),
            primary: true,
            source: PointerSource::Mouse,
        }
    }

    fn pointer_button(
        button: winit::event::MouseButton,
        state: ElementState,
        x: f64,
        y: f64,
    ) -> WindowEvent {
        WindowEvent::PointerButton {
            device_id: None,
            state,
            position: PhysicalPosition::new(x, y),
            primary: true,
            button: ButtonSource::Mouse(button),
            is_macos_activation_click: false,
        }
    }

    fn mouse_wheel(delta: WinitMouseScrollDelta) -> WindowEvent {
        WindowEvent::MouseWheel {
            device_id: None,
            delta,
            phase: TouchPhase::Moved,
            source: ScrollSource::Unknown,
        }
    }

    fn key_down_event() -> InputEvent {
        InputEvent::KeyDown(KeyboardEvent {
            key: "a".to_string(),
            code: "KeyA".to_string(),
            key_code: 65,
            which: 65,
            repeat: false,
            location: 0,
            modifiers: Modifiers::NONE,
            text: Some("a".to_string()),
            is_synthetic: false,
        })
    }

    fn scale_factor_changed(scale_factor: f64) -> WindowEvent {
        WindowEvent::ScaleFactorChanged {
            scale_factor,
            surface_size_writer: SurfaceSizeWriter::new(Weak::new()),
        }
    }

    // ------------------------------------------------------------------
    // Acceptance test
    // ------------------------------------------------------------------

    /// Acceptance test `window_input`: a full keyboard / mouse / resize / close
    /// sequence translated through [`InputState`].
    #[test]
    fn window_input() {
        let mut state = InputState::new(800, 600, 1.0);

        // Resize.
        let events =
            state.handle_window_event(WindowEvent::SurfaceResized(PhysicalSize::new(1024, 768)));
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            InputEvent::Resize(ResizeEvent {
                width: 1024,
                height: 768,
                scale_factor: 1.0
            })
        ));
        assert_eq!(state.size(), (1024, 768));

        // Focus.
        let events = state.handle_window_event(WindowEvent::Focused(true));
        assert!(matches!(&events[0], InputEvent::FocusGained));
        assert!(state.focused);

        // Key press.
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, false),
            false,
        ));
        assert_eq!(events.len(), 1);
        let InputEvent::KeyDown(key) = &events[0] else {
            panic!("expected KeyDown, got {:?}", events[0]);
        };
        assert_eq!(key.key, "a");
        assert_eq!(key.code, "KeyA");
        assert_eq!(key.key_code, 65);
        assert_eq!(key.which, 65);
        assert!(!key.repeat);
        assert!(state
            .keyboard
            .is_pressed(PhysicalKey::Code(KeyCode::KeyA)));

        // Key repeat.
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, true),
            false,
        ));
        let InputEvent::KeyDown(key) = &events[0] else {
            panic!("expected KeyDown");
        };
        assert!(key.repeat);

        // Key release.
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Released, false),
            false,
        ));
        assert!(matches!(&events[0], InputEvent::KeyUp(_)));
        assert!(!state
            .keyboard
            .is_pressed(PhysicalKey::Code(KeyCode::KeyA)));

        // Pointer move.
        let events = state.handle_window_event(pointer_moved(100.0, 200.0));
        let InputEvent::PointerMove(pointer) = &events[0] else {
            panic!("expected PointerMove");
        };
        assert_eq!(pointer.position, Vector2::new(100.0, 200.0));
        let events = state.handle_window_event(pointer_moved(150.0, 250.0));
        let InputEvent::PointerMove(pointer) = &events[0] else {
            panic!("expected PointerMove");
        };
        assert_eq!(pointer.delta, Vector2::new(50.0, 50.0));

        // Pointer button.
        let events = state.handle_window_event(pointer_button(
            winit::event::MouseButton::Left,
            ElementState::Pressed,
            150.0,
            250.0,
        ));
        let InputEvent::PointerDown(pointer) = &events[0] else {
            panic!("expected PointerDown");
        };
        assert_eq!(pointer.buttons, 1);
        assert!(pointer.is_primary_button_down());
        let events = state.handle_window_event(pointer_button(
            winit::event::MouseButton::Left,
            ElementState::Released,
            150.0,
            250.0,
        ));
        let InputEvent::PointerUp(pointer) = &events[0] else {
            panic!("expected PointerUp");
        };
        assert_eq!(pointer.buttons, 0);

        // Wheel.
        let events = state.handle_window_event(mouse_wheel(WinitMouseScrollDelta::LineDelta(
            0.0, 1.0,
        )));
        let InputEvent::Wheel(wheel) = &events[0] else {
            panic!("expected Wheel");
        };
        assert_eq!(wheel.delta_y, 1.0);
        assert_eq!(wheel.delta_mode, DeltaMode::Line);

        // Close.
        let events = state.handle_window_event(WindowEvent::CloseRequested);
        assert!(matches!(&events[0], InputEvent::CloseRequested));
        assert!(state.take_close_requested());
        assert!(!state.take_close_requested());
    }

    // ------------------------------------------------------------------
    // Modifiers
    // ------------------------------------------------------------------

    #[test]
    fn test_modifiers_from_winit() {
        let modifiers = Modifiers::from_winit(ModifiersState::SHIFT | ModifiersState::CONTROL);
        assert!(modifiers.shift_key());
        assert!(modifiers.control_key());
        assert!(!modifiers.alt_key());
        assert!(!modifiers.meta_key());
        assert!(!modifiers.caps_lock());
        assert!(!modifiers.num_lock());
        assert_eq!(modifiers.bits(), Modifiers::SHIFT.bits() | Modifiers::CONTROL.bits());
        let back = modifiers.to_winit();
        assert!(back.shift_key());
        assert!(back.control_key());
        assert!(!back.alt_key());
    }

    #[test]
    fn test_modifiers_bitops() {
        let mut modifiers = Modifiers::NONE;
        assert!(modifiers.is_empty());
        modifiers.insert(Modifiers::SHIFT);
        assert!(modifiers.contains(Modifiers::SHIFT));
        modifiers.toggle(Modifiers::SHIFT);
        assert!(!modifiers.contains(Modifiers::SHIFT));
        modifiers.insert(Modifiers::SHIFT);
        modifiers.insert(Modifiers::CONTROL);
        assert_eq!(modifiers, Modifiers::SHIFT | Modifiers::CONTROL);
        assert_eq!(modifiers & Modifiers::SHIFT, Modifiers::SHIFT);
        assert_eq!(modifiers - Modifiers::SHIFT, Modifiers::CONTROL);
        assert_eq!(!modifiers, Modifiers::ALL - modifiers);
        modifiers.remove(Modifiers::CONTROL);
        assert_eq!(modifiers, Modifiers::SHIFT);
        modifiers.set(Modifiers::META, true);
        assert!(modifiers.meta_key());
        modifiers.set(Modifiers::META, false);
        assert!(!modifiers.meta_key());
        assert!(modifiers.intersects(Modifiers::SHIFT));
        assert!(!modifiers.intersects(Modifiers::ALT));
        assert_eq!(Modifiers::from_bits_retain(0xFF).bits(), 0xFF);
        assert!(Modifiers::from_bits(0xFF).is_none());
        assert_eq!(Modifiers::from_bits_truncate(0xFF), Modifiers::ALL);
        assert_eq!(Modifiers::all(), Modifiers::ALL);
        assert!(Modifiers::ALL.is_all());
        assert!(!Modifiers::SHIFT.is_all());
    }

    // ------------------------------------------------------------------
    // Keyboard
    // ------------------------------------------------------------------

    #[test]
    fn test_keyboard_event_fields() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::Enter, ElementState::Pressed, false),
            true,
        ));
        let InputEvent::KeyDown(key) = &events[0] else {
            panic!("expected KeyDown");
        };
        assert_eq!(key.key, "Enter");
        assert_eq!(key.code, "Enter");
        assert_eq!(key.key_code, 13);
        assert_eq!(key.which, 13);
        assert_eq!(key.location, 0);
        assert_eq!(key.text.as_deref(), Some("x"));
        assert!(key.is_synthetic);
        assert!(!key.is_modifier_key());
    }

    #[test]
    fn test_keyboard_state_pressed_keys() {
        let mut keyboard = KeyboardState::new();
        let a = PhysicalKey::Code(KeyCode::KeyA);
        let b = PhysicalKey::Code(KeyCode::KeyB);
        let _ = keyboard.update(&key_event(KeyCode::KeyA, ElementState::Pressed, false), false);
        let _ = keyboard.update(&key_event(KeyCode::KeyB, ElementState::Pressed, false), false);
        assert!(keyboard.is_pressed(a));
        assert!(keyboard.is_pressed(b));
        assert_eq!(keyboard.pressed_count(), 2);
        assert_eq!(keyboard.pressed_keys().count(), 2);
        let _ = keyboard.update(&key_event(KeyCode::KeyA, ElementState::Released, false), false);
        assert!(!keyboard.is_pressed(a));
        assert_eq!(keyboard.pressed_count(), 1);
        keyboard.release_all();
        assert_eq!(keyboard.pressed_count(), 0);
        assert_eq!(keyboard.modifiers(), Modifiers::NONE);
    }

    #[test]
    fn test_keyboard_state_caps_num_lock() {
        let mut keyboard = KeyboardState::new();
        let _ = keyboard.update(&key_event(KeyCode::CapsLock, ElementState::Pressed, false), false);
        assert!(keyboard.is_caps_lock_on());
        let _ = keyboard.update(&key_event(KeyCode::CapsLock, ElementState::Released, false), false);
        assert!(keyboard.is_caps_lock_on());
        let _ = keyboard.update(&key_event(KeyCode::CapsLock, ElementState::Pressed, false), false);
        assert!(!keyboard.is_caps_lock_on());
        let _ = keyboard.update(&key_event(KeyCode::NumLock, ElementState::Pressed, false), false);
        assert!(keyboard.is_num_lock_on());
    }

    #[test]
    fn test_keyboard_state_modifiers_from_keys() {
        let mut keyboard = KeyboardState::new();
        let _ = keyboard.update(&key_event(KeyCode::ShiftLeft, ElementState::Pressed, false), false);
        assert!(keyboard.modifiers().shift_key());
        let _ = keyboard.update(&key_event(KeyCode::ShiftLeft, ElementState::Released, false), false);
        assert!(!keyboard.modifiers().shift_key());
        let _ = keyboard.update(&key_event(KeyCode::ControlLeft, ElementState::Pressed, false), false);
        assert!(keyboard.modifiers().control_key());
        let _ = keyboard.update(&key_event(KeyCode::AltLeft, ElementState::Pressed, false), false);
        assert!(keyboard.modifiers().alt_key());
        let _ = keyboard.update(&key_event(KeyCode::MetaLeft, ElementState::Pressed, false), false);
        assert!(keyboard.modifiers().meta_key());
    }

    #[test]
    fn test_keyboard_state_reset() {
        let mut keyboard = KeyboardState::new();
        let _ = keyboard.update(&key_event(KeyCode::KeyA, ElementState::Pressed, false), false);
        keyboard.reset();
        assert_eq!(keyboard.pressed_count(), 0);
        assert!(!keyboard.is_caps_lock_on());
        assert!(!keyboard.is_num_lock_on());
    }

    #[test]
    fn test_key_code_mapping() {
        let standard = KeyLocation::Standard;
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::KeyA), standard), 65);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::KeyZ), standard), 90);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Digit0), standard), 48);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Digit9), standard), 57);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Enter), standard), 13);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Tab), standard), 9);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Backspace), standard), 8);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Escape), standard), 27);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Space), standard), 32);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ArrowUp), standard), 38);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ArrowDown), standard), 40);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ArrowLeft), standard), 37);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ArrowRight), standard), 39);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Home), standard), 36);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::End), standard), 35);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::PageUp), standard), 33);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::PageDown), standard), 34);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Insert), standard), 45);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Delete), standard), 46);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::F1), standard), 112);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::F12), standard), 123);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Numpad1), standard), 97);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::NumpadAdd), standard), 107);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Semicolon), standard), 186);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Equal), standard), 187);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Comma), standard), 188);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Minus), standard), 189);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Period), standard), 190);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Slash), standard), 191);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Backquote), standard), 192);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::BracketLeft), standard), 219);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Backslash), standard), 220);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::BracketRight), standard), 221);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Quote), standard), 222);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ShiftLeft), standard), 16);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ControlLeft), standard), 17);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::AltLeft), standard), 18);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::MetaLeft), standard), 91);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::MetaRight), standard), 92);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::CapsLock), standard), 20);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::NumLock), standard), 144);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ScrollLock), standard), 145);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::PrintScreen), standard), 44);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Pause), standard), 19);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::ContextMenu), standard), 93);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::Unidentified), standard), 0);
        assert_eq!(key_code_for(&PhysicalKey::Code(KeyCode::F33), standard), 0);
    }

    #[test]
    fn test_key_location_mapping() {
        assert_eq!(location_value(KeyLocation::Standard), 0);
        assert_eq!(location_value(KeyLocation::Left), 1);
        assert_eq!(location_value(KeyLocation::Right), 2);
        assert_eq!(location_value(KeyLocation::Numpad), 3);
    }

    #[test]
    fn test_key_name_mapping() {
        assert_eq!(key_name(&Key::Character("x".into())), "x");
        assert_eq!(key_name(&Key::Named(NamedKey::Enter)), "Enter");
        assert_eq!(key_name(&Key::Named(NamedKey::ArrowUp)), "ArrowUp");
        assert_eq!(key_name(&Key::Dead(Some('`'))), "`");
        assert_eq!(key_name(&Key::Dead(None)), "Dead");
    }

    #[test]
    fn test_code_name_mapping() {
        assert_eq!(code_name(&PhysicalKey::Code(KeyCode::KeyA)), "KeyA");
        assert_eq!(code_name(&PhysicalKey::Code(KeyCode::Digit1)), "Digit1");
        assert_eq!(code_name(&PhysicalKey::Code(KeyCode::Unidentified)), "Unidentified");
    }

    // ------------------------------------------------------------------
    // Mouse / pointer
    // ------------------------------------------------------------------

    #[test]
    fn test_mouse_button_mapping() {
        use winit::event::MouseButton as W;
        assert_eq!(MouseButton::from_winit(W::Left), MouseButton::Left);
        assert_eq!(MouseButton::from_winit(W::Middle), MouseButton::Middle);
        assert_eq!(MouseButton::from_winit(W::Right), MouseButton::Right);
        assert_eq!(MouseButton::from_winit(W::Back), MouseButton::Back);
        assert_eq!(MouseButton::from_winit(W::Forward), MouseButton::Forward);
        assert!(matches!(
            MouseButton::from_winit(W::Button6),
            MouseButton::Other(5)
        ));
        assert_eq!(MouseButton::Left.js_button(), 0);
        assert_eq!(MouseButton::Middle.js_button(), 1);
        assert_eq!(MouseButton::Right.js_button(), 2);
        assert_eq!(MouseButton::Left.bit(), 1);
        assert_eq!(MouseButton::Right.bit(), 2);
        assert_eq!(MouseButton::Middle.bit(), 4);
        assert_eq!(MouseButton::Back.bit(), 8);
        assert_eq!(MouseButton::Forward.bit(), 16);
        assert_eq!(MouseButton::from_bit(1), Some(MouseButton::Left));
        assert_eq!(MouseButton::from_bit(3), None);
        assert_eq!(MouseButton::Left.to_winit(), Some(W::Left));
        assert_eq!(MouseButton::Other(5).to_winit(), None);
        assert!(MouseButton::Left.is_primary());
        assert!(!MouseButton::Right.is_primary());
    }

    #[test]
    fn test_pointer_event_fields() {
        let event = PointerEvent {
            position: Vector2::new(10.0, 20.0),
            delta: Vector2::new(1.0, 2.0),
            movement: Vector2::new(3.0, 4.0),
            button: Some(MouseButton::Left),
            buttons: 1,
            modifiers: Modifiers::SHIFT,
            pointer_type: PointerType::Mouse,
            primary: true,
            is_synthetic: false,
            inside: true,
        };
        assert_eq!(event.position, Vector2::new(10.0, 20.0));
        assert_eq!(event.delta, Vector2::new(1.0, 2.0));
        assert_eq!(event.movement, Vector2::new(3.0, 4.0));
        assert_eq!(event.x(), 10.0);
        assert_eq!(event.y(), 20.0);
        assert!(event.is_primary_button_down());
        assert!(event.is_button_down(MouseButton::Left));
        assert!(!event.is_button_down(MouseButton::Right));
        assert!(event.is_left_down());
        assert!(!event.is_right_down());
        assert!(!event.is_middle_down());
        assert_eq!(event.pointer_type.as_str(), "mouse");
        assert!(event.primary);
        assert!(event.inside);
    }

    #[test]
    fn test_pointer_state_buttons() {
        let mut pointer = PointerState::new();
        let origin = PhysicalPosition::new(0.0, 0.0);
        let event = pointer.update_button(
            ElementState::Pressed,
            origin,
            1.0,
            true,
            winit::event::MouseButton::Left,
            false,
        );
        assert_eq!(event.buttons, 1);
        let event = pointer.update_button(
            ElementState::Pressed,
            origin,
            1.0,
            true,
            winit::event::MouseButton::Right,
            false,
        );
        assert_eq!(event.buttons, 3);
        let event = pointer.update_button(
            ElementState::Released,
            origin,
            1.0,
            true,
            winit::event::MouseButton::Left,
            false,
        );
        assert_eq!(event.buttons, 2);
        assert!(pointer.is_button_down(MouseButton::Right));
        assert!(!pointer.is_button_down(MouseButton::Left));
        assert_eq!(pointer.buttons(), 2);
        pointer.release_all();
        assert_eq!(pointer.buttons(), 0);
    }

    #[test]
    fn test_pointer_state_scale_factor() {
        let mut pointer = PointerState::new();
        let event = pointer.update_position(
            PhysicalPosition::new(200.0, 400.0),
            2.0,
            true,
            PointerType::Mouse,
        );
        assert_eq!(event.position, Vector2::new(100.0, 200.0));
        // The first event has no previous position, so the delta is zero.
        assert_eq!(event.delta, Vector2::ZERO);
        let event = pointer.update_position(
            PhysicalPosition::new(300.0, 500.0),
            2.0,
            true,
            PointerType::Mouse,
        );
        assert_eq!(event.position, Vector2::new(150.0, 250.0));
        assert_eq!(event.delta, Vector2::new(50.0, 50.0));
    }

    #[test]
    fn test_pointer_state_zero_scale_factor() {
        let mut pointer = PointerState::new();
        let event = pointer.update_position(
            PhysicalPosition::new(100.0, 100.0),
            0.0,
            true,
            PointerType::Mouse,
        );
        assert_eq!(event.position, Vector2::new(100.0, 100.0));
    }

    #[test]
    fn test_pointer_state_leave() {
        let mut pointer = PointerState::new();
        let _ = pointer.update_position(
            PhysicalPosition::new(100.0, 100.0),
            1.0,
            true,
            PointerType::Mouse,
        );
        let event = pointer.leave(
            Some(PhysicalPosition::new(120.0, 140.0)),
            1.0,
            true,
            PointerType::Mouse,
        );
        assert!(!event.inside);
        assert_eq!(event.delta, Vector2::new(20.0, 40.0));
        assert!(!pointer.is_inside());
        let event = pointer.leave(None, 1.0, true, PointerType::Mouse);
        assert_eq!(event.delta, Vector2::ZERO);
    }

    #[test]
    fn test_pointer_state_movement() {
        let mut pointer = PointerState::new();
        pointer.update_movement((3.0, 4.0));
        assert_eq!(pointer.movement(), Vector2::new(3.0, 4.0));
        let event = pointer.update_position(
            PhysicalPosition::new(0.0, 0.0),
            1.0,
            true,
            PointerType::Mouse,
        );
        assert_eq!(event.movement, Vector2::new(3.0, 4.0));
        assert_eq!(pointer.movement(), Vector2::ZERO);
    }

    #[test]
    fn test_pointer_type_from_source() {
        assert_eq!(
            PointerType::from_winit_source(&PointerSource::Mouse),
            PointerType::Mouse
        );
        assert_eq!(
            PointerType::from_winit_source(&PointerSource::Touch {
                finger_id: winit::event::FingerId::from_raw(0),
                force: None,
            }),
            PointerType::Touch
        );
        assert_eq!(
            PointerType::from_winit_kind(PointerKind::Mouse),
            PointerType::Mouse
        );
        assert_eq!(
            PointerType::from_winit_kind(PointerKind::Touch(winit::event::FingerId::from_raw(0))),
            PointerType::Touch
        );
        assert_eq!(PointerType::Unknown.as_str(), "unknown");
        assert_eq!(PointerType::Pen.as_str(), "pen");
        assert_eq!(PointerType::Touch.as_str(), "touch");
        assert_eq!(PointerType::default(), PointerType::Mouse);
    }

    // ------------------------------------------------------------------
    // Wheel
    // ------------------------------------------------------------------

    #[test]
    fn test_wheel_event_line_delta() {
        let mut pointer = PointerState::new();
        let event = pointer.update_wheel(
            WinitMouseScrollDelta::LineDelta(1.0, -2.0),
            Modifiers::NONE,
        );
        assert_eq!(event.delta_x, 1.0);
        assert_eq!(event.delta_y, -2.0);
        assert_eq!(event.delta_z, 0.0);
        assert_eq!(event.delta_mode, DeltaMode::Line);
        assert!(event.is_horizontal());
        assert!(event.is_vertical());
        assert!(event.is_line());
        assert!(!event.is_pixel());
    }

    #[test]
    fn test_wheel_event_pixel_delta() {
        let mut pointer = PointerState::new();
        let event = pointer.update_wheel(
            WinitMouseScrollDelta::PixelDelta(PhysicalPosition::new(3.0, 4.0)),
            Modifiers::NONE,
        );
        assert_eq!(event.delta_x, 3.0);
        assert_eq!(event.delta_y, 4.0);
        assert_eq!(event.delta_mode, DeltaMode::Pixel);
        assert!(event.is_pixel());
    }

    #[test]
    fn test_delta_mode() {
        assert_eq!(DeltaMode::Pixel.as_u16(), 0);
        assert_eq!(DeltaMode::Line.as_u16(), 1);
        assert_eq!(DeltaMode::Page.as_u16(), 2);
        assert_eq!(DeltaMode::from_u16(0), Some(DeltaMode::Pixel));
        assert_eq!(DeltaMode::from_u16(1), Some(DeltaMode::Line));
        assert_eq!(DeltaMode::from_u16(2), Some(DeltaMode::Page));
        assert_eq!(DeltaMode::from_u16(3), None);
        assert_eq!(DeltaMode::default(), DeltaMode::Pixel);
    }

    // ------------------------------------------------------------------
    // Resize / theme
    // ------------------------------------------------------------------

    #[test]
    fn test_resize_event() {
        let event = ResizeEvent {
            width: 1920,
            height: 1080,
            scale_factor: 2.0,
        };
        assert_eq!(event.logical_width(), 960.0);
        assert_eq!(event.logical_height(), 540.0);
        assert!((event.aspect_ratio() - (16.0 / 9.0)).abs() < 1e-6);
        let empty = ResizeEvent {
            width: 0,
            height: 0,
            scale_factor: 1.0,
        };
        assert_eq!(empty.aspect_ratio(), 0.0);
    }

    #[test]
    fn test_window_theme() {
        assert_eq!(WindowTheme::from_winit(None), WindowTheme::System);
        assert_eq!(WindowTheme::from_winit(Some(Theme::Light)), WindowTheme::Light);
        assert_eq!(WindowTheme::from_winit(Some(Theme::Dark)), WindowTheme::Dark);
        assert_eq!(WindowTheme::System.to_winit(), None);
        assert_eq!(WindowTheme::Light.to_winit(), Some(Theme::Light));
        assert_eq!(WindowTheme::Dark.to_winit(), Some(Theme::Dark));
        assert_eq!(WindowTheme::Light.as_str(), "light");
        assert_eq!(WindowTheme::Dark.as_str(), "dark");
        assert_eq!(WindowTheme::System.as_str(), "system");
        assert_eq!(WindowTheme::default(), WindowTheme::System);
    }

    // ------------------------------------------------------------------
    // EventType
    // ------------------------------------------------------------------

    #[test]
    fn test_event_type_as_str() {
        assert_eq!(EventType::KeyDown.as_str(), "keydown");
        assert_eq!(EventType::KeyUp.as_str(), "keyup");
        assert_eq!(EventType::PointerDown.as_str(), "pointerdown");
        assert_eq!(EventType::PointerUp.as_str(), "pointerup");
        assert_eq!(EventType::PointerMove.as_str(), "pointermove");
        assert_eq!(EventType::PointerEnter.as_str(), "pointerenter");
        assert_eq!(EventType::PointerLeave.as_str(), "pointerleave");
        assert_eq!(EventType::Wheel.as_str(), "wheel");
        assert_eq!(EventType::Resize.as_str(), "resize");
        assert_eq!(EventType::Close.as_str(), "close");
        assert_eq!(EventType::Focus.as_str(), "focus");
        assert_eq!(EventType::Blur.as_str(), "blur");
        assert_eq!(EventType::Redraw.as_str(), "redraw");
        assert_eq!(EventType::ModifiersChanged.as_str(), "modifierschange");
        assert_eq!(EventType::ScaleFactorChanged.as_str(), "scale_factor_change");
        assert_eq!(EventType::Moved.as_str(), "move");
        assert_eq!(EventType::Destroyed.as_str(), "destroy");
        assert_eq!(EventType::ThemeChanged.as_str(), "themechange");
        assert_eq!(EventType::Occluded.as_str(), "occlude");
        assert_eq!(EventType::KeyDown.to_string(), "keydown");
    }

    #[test]
    fn test_event_type_from_dom_name() {
        assert_eq!(EventType::from_dom_name("keydown"), Some(EventType::KeyDown));
        assert_eq!(EventType::from_dom_name("pointermove"), Some(EventType::PointerMove));
        assert_eq!(EventType::from_dom_name("wheel"), Some(EventType::Wheel));
        assert_eq!(EventType::from_dom_name("resize"), Some(EventType::Resize));
        assert_eq!(EventType::from_dom_name("close"), Some(EventType::Close));
        assert_eq!(EventType::from_dom_name("nope"), None);
    }

    #[test]
    fn test_event_type_from_str() {
        assert_eq!("keydown".parse::<EventType>(), Ok(EventType::KeyDown));
        assert!("nope".parse::<EventType>().is_err());
    }

    // ------------------------------------------------------------------
    // InputEvent
    // ------------------------------------------------------------------

    #[test]
    fn test_input_event_event_type() {
        let pointer = PointerEvent {
            position: Vector2::ZERO,
            delta: Vector2::ZERO,
            movement: Vector2::ZERO,
            button: None,
            buttons: 0,
            modifiers: Modifiers::NONE,
            pointer_type: PointerType::Mouse,
            primary: true,
            is_synthetic: false,
            inside: false,
        };
        let wheel = WheelEvent {
            delta_x: 0.0,
            delta_y: 0.0,
            delta_z: 0.0,
            delta_mode: DeltaMode::Pixel,
            position: Vector2::ZERO,
            modifiers: Modifiers::NONE,
        };
        let resize = ResizeEvent {
            width: 1,
            height: 1,
            scale_factor: 1.0,
        };
        let keyboard = KeyboardEvent {
            key: String::new(),
            code: String::new(),
            key_code: 0,
            which: 0,
            repeat: false,
            location: 0,
            modifiers: Modifiers::NONE,
            text: None,
            is_synthetic: false,
        };
        assert_eq!(InputEvent::KeyDown(keyboard.clone()).event_type(), EventType::KeyDown);
        assert_eq!(InputEvent::KeyUp(keyboard).event_type(), EventType::KeyUp);
        assert_eq!(InputEvent::PointerDown(pointer.clone()).event_type(), EventType::PointerDown);
        assert_eq!(InputEvent::PointerUp(pointer.clone()).event_type(), EventType::PointerUp);
        assert_eq!(InputEvent::PointerMove(pointer.clone()).event_type(), EventType::PointerMove);
        assert_eq!(InputEvent::PointerEnter(pointer.clone()).event_type(), EventType::PointerEnter);
        assert_eq!(InputEvent::PointerLeave(pointer).event_type(), EventType::PointerLeave);
        assert_eq!(InputEvent::Wheel(wheel).event_type(), EventType::Wheel);
        assert_eq!(InputEvent::Resize(resize).event_type(), EventType::Resize);
        assert_eq!(InputEvent::CloseRequested.event_type(), EventType::Close);
        assert_eq!(InputEvent::FocusGained.event_type(), EventType::Focus);
        assert_eq!(InputEvent::FocusLost.event_type(), EventType::Blur);
        assert_eq!(InputEvent::RedrawRequested.event_type(), EventType::Redraw);
        assert_eq!(InputEvent::ModifiersChanged(Modifiers::NONE).event_type(), EventType::ModifiersChanged);
        assert_eq!(InputEvent::ScaleFactorChanged { scale_factor: 1.0 }.event_type(), EventType::ScaleFactorChanged);
        assert_eq!(InputEvent::Moved { x: 0, y: 0 }.event_type(), EventType::Moved);
        assert_eq!(InputEvent::Destroyed.event_type(), EventType::Destroyed);
        assert_eq!(InputEvent::ThemeChanged(WindowTheme::System).event_type(), EventType::ThemeChanged);
        assert_eq!(InputEvent::Occluded(false).event_type(), EventType::Occluded);
    }

    #[test]
    fn test_input_event_helpers() {
        assert!(InputEvent::RedrawRequested.is_redraw());
        assert!(!InputEvent::CloseRequested.is_redraw());
        assert!(InputEvent::CloseRequested.is_close());
        assert!(!InputEvent::RedrawRequested.is_close());
        assert!(key_down_event().is_keyboard());
        assert!(!InputEvent::CloseRequested.is_keyboard());
        let pointer = PointerEvent {
            position: Vector2::ZERO,
            delta: Vector2::ZERO,
            movement: Vector2::ZERO,
            button: None,
            buttons: 0,
            modifiers: Modifiers::NONE,
            pointer_type: PointerType::Mouse,
            primary: true,
            is_synthetic: false,
            inside: false,
        };
        assert!(InputEvent::PointerMove(pointer).is_pointer());
        assert!(!key_down_event().is_pointer());
        assert_eq!(key_down_event().modifiers(), Some(Modifiers::NONE));
        assert_eq!(InputEvent::CloseRequested.modifiers(), None);
        assert_eq!(
            InputEvent::ModifiersChanged(Modifiers::SHIFT).modifiers(),
            Some(Modifiers::SHIFT)
        );
    }

    // ------------------------------------------------------------------
    // InputState
    // ------------------------------------------------------------------

    #[test]
    fn test_input_state_focus_loss_releases_keys() {
        let mut state = InputState::new(800, 600, 1.0);
        let _ = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, false),
            false,
        ));
        let _ = state.handle_window_event(pointer_button(
            winit::event::MouseButton::Left,
            ElementState::Pressed,
            0.0,
            0.0,
        ));
        assert!(state
            .keyboard
            .is_pressed(PhysicalKey::Code(KeyCode::KeyA)));
        assert_eq!(state.pointer.buttons(), 1);
        let events = state.handle_window_event(WindowEvent::Focused(false));
        assert!(matches!(&events[0], InputEvent::FocusLost));
        assert!(!state.focused);
        assert!(!state
            .keyboard
            .is_pressed(PhysicalKey::Code(KeyCode::KeyA)));
        assert_eq!(state.pointer.buttons(), 0);
    }

    #[test]
    fn test_input_state_scale_factor_changed() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(scale_factor_changed(2.0));
        assert!(matches!(
            &events[0],
            InputEvent::ScaleFactorChanged { scale_factor: 2.0 }
        ));
        assert_eq!(state.scale_factor, 2.0);
    }

    #[test]
    fn test_input_state_moved() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::Moved(PhysicalPosition::new(100, 50)));
        assert!(matches!(&events[0], InputEvent::Moved { x: 100, y: 50 }));
        assert_eq!(state.position, (100, 50));
    }

    #[test]
    fn test_input_state_theme_changed() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::ThemeChanged(Theme::Dark));
        assert!(matches!(
            &events[0],
            InputEvent::ThemeChanged(WindowTheme::Dark)
        ));
        assert_eq!(state.theme, WindowTheme::Dark);
    }

    #[test]
    fn test_input_state_occluded() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::Occluded(true));
        assert!(matches!(&events[0], InputEvent::Occluded(true)));
        assert!(state.occluded);
    }

    #[test]
    fn test_input_state_redraw() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::RedrawRequested);
        assert!(matches!(&events[0], InputEvent::RedrawRequested));
        assert!(state.redraw_requested);
        assert!(state.take_redraw_requested());
        assert!(!state.take_redraw_requested());
    }

    #[test]
    fn test_input_state_destroyed() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::Destroyed);
        assert!(matches!(&events[0], InputEvent::Destroyed));
        assert!(state.destroyed);
    }

    #[test]
    fn test_input_state_reset() {
        let mut state = InputState::new(800, 600, 1.0);
        let _ = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, false),
            false,
        ));
        let _ = state.handle_window_event(WindowEvent::CloseRequested);
        state.reset();
        assert!(!state.close_requested);
        assert!(!state.destroyed);
        assert!(!state.redraw_requested);
        assert!(!state.focused);
        assert_eq!(state.pointer.buttons(), 0);
        assert_eq!(state.size(), (800, 600));
    }

    #[test]
    fn test_input_state_size_helpers() {
        let state = InputState::new(1920, 1080, 2.0);
        assert_eq!(state.size(), (1920, 1080));
        assert_eq!(state.logical_size(), (960.0, 540.0));
        assert!((state.aspect_ratio() - (16.0 / 9.0)).abs() < 1e-6);
        let state = InputState::new(0, 0, 0.0);
        assert_eq!(state.size(), (1, 1));
        assert_eq!(state.scale_factor, 1.0);
        assert_eq!(state.aspect_ratio(), 1.0);
    }

    #[test]
    fn test_input_state_device_events() {
        let mut state = InputState::new(800, 600, 1.0);
        let events =
            state.handle_device_event(WinitDeviceEvent::PointerMotion { delta: (3.0, 4.0) });
        assert!(events.is_empty());
        assert_eq!(state.pointer.movement(), Vector2::new(3.0, 4.0));
        let events = state.handle_device_event(WinitDeviceEvent::MouseWheel {
            delta: WinitMouseScrollDelta::LineDelta(0.0, 1.0),
        });
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], InputEvent::Wheel(_)));
        let events = state.handle_device_event(WinitDeviceEvent::Key(winit::event::RawKeyEvent {
            physical_key: PhysicalKey::Code(KeyCode::KeyB),
            state: ElementState::Pressed,
        }));
        assert!(events.is_empty());
        assert!(state
            .keyboard
            .is_pressed(PhysicalKey::Code(KeyCode::KeyB)));
    }

    #[test]
    fn test_input_state_unhandled_events() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::HoldGesture {
            device_id: None,
            phase: TouchPhase::Started,
        });
        assert!(events.is_empty());
        let events = state.handle_window_event(WindowEvent::TouchpadPressure {
            device_id: None,
            pressure: 0.5,
            stage: 1,
        });
        assert!(events.is_empty());
    }

    #[test]
    fn test_input_state_synthetic_key_event() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, true),
            true,
        ));
        let InputEvent::KeyDown(key) = &events[0] else {
            panic!("expected KeyDown");
        };
        assert!(key.repeat);
        assert!(key.is_synthetic);
    }

    #[test]
    fn test_input_state_pointer_enter_leave() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::PointerEntered {
            device_id: None,
            position: PhysicalPosition::new(10.0, 20.0),
            primary: true,
            kind: PointerKind::Mouse,
        });
        let InputEvent::PointerEnter(pointer) = &events[0] else {
            panic!("expected PointerEnter");
        };
        assert!(pointer.inside);
        assert_eq!(pointer.position, Vector2::new(10.0, 20.0));
        let events = state.handle_window_event(WindowEvent::PointerLeft {
            device_id: None,
            position: Some(PhysicalPosition::new(10.0, 20.0)),
            primary: true,
            kind: PointerKind::Mouse,
        });
        let InputEvent::PointerLeave(pointer) = &events[0] else {
            panic!("expected PointerLeave");
        };
        assert!(!pointer.inside);
    }

    #[test]
    fn test_input_state_modifiers_changed() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(WindowEvent::ModifiersChanged(
            WinitModifiers::new(
                ModifiersState::SHIFT | ModifiersState::CONTROL,
                ModifiersKeys::default(),
            ),
        ));
        let InputEvent::ModifiersChanged(modifiers) = &events[0] else {
            panic!("expected ModifiersChanged");
        };
        assert!(modifiers.shift_key());
        assert!(modifiers.control_key());
        assert!(state.keyboard.modifiers().shift_key());
    }

    // ------------------------------------------------------------------
    // EventDispatcher
    // ------------------------------------------------------------------

    #[test]
    fn test_listener_id() {
        assert_eq!(ListenerId::NULL.get(), 0);
        assert!(ListenerId::NULL.is_null());
        assert!(!ListenerId::new(5).is_null());
        assert_eq!(ListenerId::new(5).get(), 5);
        assert_eq!(ListenerId::default(), ListenerId::NULL);
    }

    #[test]
    fn test_event_dispatcher_add_dispatch_remove() {
        let mut dispatcher = EventDispatcher::new();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let calls_clone = Arc::clone(&calls);
        let id = dispatcher.add_listener(EventType::KeyDown, move |_event| {
            calls_clone.lock().unwrap().push("key");
        });
        dispatcher.dispatch_event(&key_down_event());
        assert_eq!(*calls.lock().unwrap(), vec!["key"]);
        assert!(dispatcher.remove_listener(id));
        dispatcher.dispatch_event(&key_down_event());
        assert_eq!(*calls.lock().unwrap(), vec!["key"]);
    }

    #[test]
    fn test_event_dispatcher_multiple_listeners() {
        let mut dispatcher = EventDispatcher::new();
        let calls = Arc::new(Mutex::new(Vec::new()));
        for name in ["a", "b", "c"] {
            let calls = Arc::clone(&calls);
            dispatcher.add_listener(EventType::KeyDown, move |_event| {
                calls.lock().unwrap().push(name);
            });
        }
        dispatcher.dispatch_event(&key_down_event());
        assert_eq!(*calls.lock().unwrap(), vec!["a", "b", "c"]);
    }

    #[test]
    fn test_event_dispatcher_dispatch_only_matching_type() {
        let mut dispatcher = EventDispatcher::new();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let calls_clone = Arc::clone(&calls);
        dispatcher.add_listener(EventType::KeyDown, move |_event| {
            calls_clone.lock().unwrap().push("key");
        });
        let calls_clone = Arc::clone(&calls);
        dispatcher.add_listener(EventType::PointerMove, move |_event| {
            calls_clone.lock().unwrap().push("pointer");
        });
        dispatcher.dispatch_event(&key_down_event());
        assert_eq!(*calls.lock().unwrap(), vec!["key"]);
    }

    #[test]
    fn test_event_dispatcher_counts() {
        let mut dispatcher = EventDispatcher::new();
        assert!(dispatcher.is_empty());
        let id = dispatcher.add_listener(EventType::KeyDown, |_| {});
        assert!(!dispatcher.is_empty());
        assert_eq!(dispatcher.listener_count(EventType::KeyDown), 1);
        assert_eq!(dispatcher.listener_count(EventType::KeyUp), 0);
        assert_eq!(dispatcher.total_listener_count(), 1);
        assert!(dispatcher.has_listener(id));
        assert!(dispatcher.remove_listener(id));
        assert!(!dispatcher.has_listener(id));
        assert!(!dispatcher.remove_listener(id));
        assert!(dispatcher.is_empty());
        dispatcher.add_listener(EventType::KeyUp, |_| {});
        dispatcher.clear();
        assert!(dispatcher.is_empty());
    }

    #[test]
    fn test_event_dispatcher_add_event_listener_str() {
        let mut dispatcher = EventDispatcher::new();
        let id = dispatcher
            .add_event_listener("keydown", |_| {})
            .expect("known event type");
        assert!(dispatcher.has_listener(id));
        assert_eq!(dispatcher.add_event_listener("nope", |_| {}), None);
    }

    /// Three.js `EventDispatcher.dispatchEvent` snapshots the listener array
    /// (`listenerArray.slice(0)`) before iterating. In safe Rust a listener
    /// callback only receives `&InputEvent`, so it cannot mutate the dispatcher
    /// during dispatch; the snapshot is a defensive guarantee matching the JS
    /// semantics. This test verifies the observable contract: listeners that are
    /// registered at dispatch time are all called in registration order, and a
    /// listener removed before dispatch is skipped.
    #[test]
    fn parity_event_dispatcher_dispatch_snapshot() {
        let mut dispatcher = EventDispatcher::new();
        let calls = Arc::new(Mutex::new(Vec::new()));

        let _id_a = {
            let calls = Arc::clone(&calls);
            dispatcher.add_listener(EventType::KeyDown, move |_event| {
                calls.lock().unwrap().push("a");
            })
        };
        let id_b = {
            let calls = Arc::clone(&calls);
            dispatcher.add_listener(EventType::KeyDown, move |_event| {
                calls.lock().unwrap().push("b");
            })
        };
        let _id_c = {
            let calls = Arc::clone(&calls);
            dispatcher.add_listener(EventType::KeyDown, move |_event| {
                calls.lock().unwrap().push("c");
            })
        };

        // Removing the middle listener before dispatch must skip it without
        // affecting the remaining listeners.
        assert!(dispatcher.remove_listener(id_b));
        assert!(!dispatcher.remove_listener(id_b));

        dispatcher.dispatch_event(&key_down_event());
        assert_eq!(*calls.lock().unwrap(), vec!["a", "c"]);
    }

    // ------------------------------------------------------------------
    // WindowBuilder
    // ------------------------------------------------------------------

    #[test]
    fn test_window_builder_defaults() {
        let builder = WindowBuilder::default();
        let debug = format!("{builder:?}");
        assert!(debug.contains("title: \"three-rs\""), "{debug}");
        assert!(debug.contains("width: 1280"), "{debug}");
        assert!(debug.contains("height: 720"), "{debug}");
        assert!(debug.contains("resizable: true"), "{debug}");
        assert!(debug.contains("visible: true"), "{debug}");
        assert!(debug.contains("decorations: true"), "{debug}");
        assert!(debug.contains("transparent: false"), "{debug}");
        assert!(debug.contains("fullscreen: false"), "{debug}");
        assert!(debug.contains("maximized: false"), "{debug}");
        assert!(debug.contains("cursor_visible: true"), "{debug}");
        assert!(debug.contains("cursor_grab: false"), "{debug}");
        assert!(debug.contains("theme: System"), "{debug}");
        assert!(debug.contains("content_protected: false"), "{debug}");
        assert!(debug.contains("active: true"), "{debug}");
        assert!(debug.contains("always_on_top: false"), "{debug}");
    }

    #[test]
    fn test_window_builder_chaining() {
        let builder = WindowBuilder::default()
            .with_title("hello")
            .with_inner_size(640, 480)
            .with_resizable(false)
            .with_visible(false)
            .with_decorations(false)
            .with_transparent(true)
            .with_fullscreen(true)
            .with_maximized(true)
            .with_position(10, 20)
            .with_cursor_visible(false)
            .with_cursor_grab(true)
            .with_cursor_icon(CursorIcon::Pointer)
            .with_theme(WindowTheme::Dark)
            .with_content_protected(true)
            .with_active(false)
            .with_always_on_top(true)
            .with_min_inner_size(100, 100)
            .with_max_inner_size(2000, 2000);
        let debug = format!("{builder:?}");
        assert!(debug.contains("title: \"hello\""), "{debug}");
        assert!(debug.contains("width: 640"), "{debug}");
        assert!(debug.contains("height: 480"), "{debug}");
        assert!(debug.contains("resizable: false"), "{debug}");
        assert!(debug.contains("visible: false"), "{debug}");
        assert!(debug.contains("decorations: false"), "{debug}");
        assert!(debug.contains("transparent: true"), "{debug}");
        assert!(debug.contains("fullscreen: true"), "{debug}");
        assert!(debug.contains("maximized: true"), "{debug}");
        assert!(debug.contains("position: Some((10, 20))"), "{debug}");
        assert!(debug.contains("cursor_visible: false"), "{debug}");
        assert!(debug.contains("cursor_grab: true"), "{debug}");
        assert!(debug.contains("cursor_icon: Pointer"), "{debug}");
        assert!(debug.contains("theme: Dark"), "{debug}");
        assert!(debug.contains("content_protected: true"), "{debug}");
        assert!(debug.contains("active: false"), "{debug}");
        assert!(debug.contains("always_on_top: true"), "{debug}");
        assert!(debug.contains("min_size: Some((100, 100))"), "{debug}");
        assert!(debug.contains("max_size: Some((2000, 2000))"), "{debug}");
    }

    #[test]
    fn test_window_builder_clamp_size() {
        let builder = WindowBuilder::default().with_inner_size(0, 0);
        let debug = format!("{builder:?}");
        assert!(debug.contains("width: 1"), "{debug}");
        assert!(debug.contains("height: 1"), "{debug}");
    }

    // ------------------------------------------------------------------
    // Parity
    // ------------------------------------------------------------------

    /// Three.js `KeyboardEvent`: `key='a'`, `code='KeyA'`, `keyCode=65`,
    /// `which=65`, `repeat=false`, `location=0` (`DOM_KEY_LOCATION_STANDARD`).
    #[test]
    fn parity_key_event_translation() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(keyboard_input(
            key_event(KeyCode::KeyA, ElementState::Pressed, false),
            false,
        ));
        let InputEvent::KeyDown(key) = &events[0] else {
            panic!("expected KeyDown");
        };
        assert_eq!(key.key, "a");
        assert_eq!(key.code, "KeyA");
        assert_eq!(key.key_code, 65);
        assert_eq!(key.which, 65);
        assert!(!key.repeat);
        assert_eq!(key.location, 0);
        assert_eq!(key.modifiers, Modifiers::NONE);
    }

    /// Three.js `PointerEvent`: `clientX=100`, `clientY=200`, `movementX=0`,
    /// `buttons=1` while the left button is held, `pointerType='mouse'`.
    #[test]
    fn parity_pointer_event_translation() {
        let mut state = InputState::new(800, 600, 1.0);
        let events = state.handle_window_event(pointer_moved(100.0, 200.0));
        let InputEvent::PointerMove(pointer) = &events[0] else {
            panic!("expected PointerMove");
        };
        assert_eq!(pointer.x(), 100.0);
        assert_eq!(pointer.y(), 200.0);
        assert_eq!(pointer.pointer_type, PointerType::Mouse);
        assert_eq!(pointer.buttons, 0);
        let events = state.handle_window_event(pointer_button(
            winit::event::MouseButton::Left,
            ElementState::Pressed,
            100.0,
            200.0,
        ));
        let InputEvent::PointerDown(pointer) = &events[0] else {
            panic!("expected PointerDown");
        };
        assert_eq!(pointer.buttons, 1);
        assert_eq!(pointer.button, Some(MouseButton::Left));
        assert_eq!(pointer.button.unwrap().js_button(), 0);
    }
}
