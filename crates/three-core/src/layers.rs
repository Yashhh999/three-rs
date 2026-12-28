//! Layer bitmask visibility, 1:1 with Three.js `src/core/Layers.js`.
//!
//! A [`Layers`] value assigns an object to one or more of 32 layers numbered
//! `0` through `31`. Internally the membership is a `u32` bit mask where bit 0
//! is layer 0. By default every object belongs to layer 0.
//!
//! Layers control visibility: an object is rendered by a camera only when the
//! object's layers and the camera's layers share at least one bit (see
//! [`Layers::test`]). This is the Three.js mechanism for putting objects on
//! separate render passes without duplicating the scene graph.
//!
//! ```
//! use three_core::Layers;
//!
//! let mut layers = Layers::new();      // layer 0
//! assert!(layers.is_enabled(0));
//! layers.enable(1);                    // layers 0 and 1
//! assert!(layers.test(&Layers::new()));
//! ```

/// A 32-bit layer membership mask, 1:1 with Three.js `Layers`.
///
/// Bit `n` of [`Layers::mask`] corresponds to layer `n`. The default
/// membership is layer 0 (`mask == 1`), matching `new Layers()` in Three.js.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layers {
    /// Raw bit mask. Bit 0 == layer 0.
    pub mask: u32,
}

impl Default for Layers {
    /// Returns [`Layers::new`], i.e. membership in layer 0.
    ///
    /// This matches the Three.js default (`new Layers()`), so
    /// `Layers::default()` and `Layers::new()` are interchangeable.
    fn default() -> Self {
        Self::new()
    }
}

impl Layers {
    /// All 32 layers enabled (`mask == u32::MAX`).
    pub const ALL: Layers = Layers { mask: u32::MAX };

    /// Creates a [`Layers`] with membership in layer 0 only.
    ///
    /// ```
    /// use three_core::Layers;
    /// assert_eq!(Layers::new().mask, 1);
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Layers { mask: 1 }
    }

    /// Sets membership to exactly `channel`, removing membership of all other
    /// layers.
    ///
    /// Mirrors Three.js `set(layer)`: `mask = 1 << layer`. Shift counts are
    /// taken modulo 32, matching JavaScript's `<<` operator (so `set(32)` is
    /// equivalent to `set(0)` rather than panicking).
    pub fn set(&mut self, channel: u32) {
        self.mask = 1u32.wrapping_shl(channel);
    }

    /// Adds membership of `channel`.
    ///
    /// Mirrors Three.js `enable(layer)`.
    pub fn enable(&mut self, channel: u32) {
        self.mask |= 1u32.wrapping_shl(channel);
    }

    /// Adds membership of all 32 layers.
    ///
    /// Mirrors Three.js `enableAll()`.
    pub fn enable_all(&mut self) {
        self.mask = u32::MAX;
    }

    /// Toggles membership of `channel`.
    ///
    /// Mirrors Three.js `toggle(layer)`.
    pub fn toggle(&mut self, channel: u32) {
        self.mask ^= 1u32.wrapping_shl(channel);
    }

    /// Removes membership of `channel`.
    ///
    /// Mirrors Three.js `disable(layer)`.
    pub fn disable(&mut self, channel: u32) {
        self.mask &= !1u32.wrapping_shl(channel);
    }

    /// Removes membership from all layers (`mask == 0`).
    ///
    /// Mirrors Three.js `disableAll()`.
    pub fn disable_all(&mut self) {
        self.mask = 0;
    }

    /// Returns `true` if this and `other` share at least one layer.
    ///
    /// Mirrors Three.js `test(layers)`: `(this.mask & layers.mask) !== 0`.
    #[must_use]
    pub fn test(&self, other: &Layers) -> bool {
        (self.mask & other.mask) != 0
    }

    /// Returns `true` if `channel` is enabled.
    ///
    /// Mirrors Three.js `isEnabled(layer)`.
    #[must_use]
    pub fn is_enabled(&self, channel: u32) -> bool {
        (self.mask & 1u32.wrapping_shl(channel)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_default_is_layer0() {
        let layers = Layers::new();
        assert_eq!(layers.mask, 1);
        assert!(layers.is_enabled(0));
        assert!(!layers.is_enabled(1));
        assert!(!layers.is_enabled(31));

        // `Default` is interchangeable with `new` (Three.js `new Layers()`).
        assert_eq!(Layers::default(), Layers::new());
        assert_eq!(Layers::default().mask, 1);
    }

    #[test]
    fn layers_set_enable_disable_toggle() {
        let mut layers = Layers::new();

        // set replaces the whole mask.
        layers.set(3);
        assert_eq!(layers.mask, 1 << 3);
        assert!(layers.is_enabled(3));
        assert!(!layers.is_enabled(0));

        // enable adds a bit without disturbing the others.
        layers.enable(0);
        assert_eq!(layers.mask, (1 << 3) | 1);
        layers.enable(31);
        assert_eq!(layers.mask, (1 << 3) | 1 | (1 << 31));

        // disable removes a bit.
        layers.disable(3);
        assert_eq!(layers.mask, 1 | (1 << 31));
        assert!(!layers.is_enabled(3));

        // toggle flips a bit.
        layers.toggle(3);
        assert!(layers.is_enabled(3));
        layers.toggle(3);
        assert!(!layers.is_enabled(3));

        // toggling an enabled bit disables it.
        layers.toggle(0);
        assert!(!layers.is_enabled(0));
    }

    #[test]
    fn layers_test() {
        let mut a = Layers::new();
        let mut b = Layers::new();

        // Both on layer 0 -> overlap.
        assert!(a.test(&b));
        assert!(b.test(&a));

        // Move b to layer 1: no overlap.
        b.set(1);
        assert!(!a.test(&b));
        assert!(!b.test(&a));

        // Add layer 0 back to b: overlap again.
        b.enable(0);
        assert!(a.test(&b));

        // An empty mask never overlaps.
        a.disable_all();
        assert!(!a.test(&b));
        assert!(!b.test(&a));

        // Overlap on a high bit.
        a.set(31);
        b.set(31);
        assert!(a.test(&b));
    }

    #[test]
    fn layers_enable_all_disable_all() {
        let mut layers = Layers::new();
        layers.enable_all();
        assert_eq!(layers.mask, u32::MAX);
        assert_eq!(layers, Layers::ALL);
        for channel in 0..32 {
            assert!(layers.is_enabled(channel));
        }

        layers.disable_all();
        assert_eq!(layers.mask, 0);
        for channel in 0..32 {
            assert!(!layers.is_enabled(channel));
        }
        assert!(!layers.test(&Layers::new()));
        assert!(!Layers::new().test(&layers));
    }

    #[test]
    fn layers_all_constant() {
        assert_eq!(Layers::ALL.mask, u32::MAX);
        assert!(Layers::ALL.test(&Layers::new()));
        assert!(Layers::new().test(&Layers::ALL));
    }

    #[test]
    fn layers_shift_wraps_like_javascript() {
        // JavaScript `1 << layer` uses `layer & 31`; Rust's wrapping_shl
        // matches that instead of panicking on out-of-range shifts.
        let mut layers = Layers::new();
        layers.set(32);
        assert_eq!(layers.mask, 1);
        layers.set(33);
        assert_eq!(layers.mask, 2);
        layers.set(63);
        assert_eq!(layers.mask, 1 << 31);
        layers.enable(32);
        assert!(layers.is_enabled(0));
        assert!(layers.is_enabled(32));
    }

    #[test]
    fn layers_copy_and_equality() {
        let a = Layers::new();
        let b = a; // Copy
        assert_eq!(a, b);
        let mut c = a;
        c.enable(1);
        assert_ne!(a, c);
        assert_eq!(format!("{a:?}"), "Layers { mask: 1 }");
    }
}
