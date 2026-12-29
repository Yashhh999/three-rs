//! Time keeping: [`Clock`] (deprecated) and [`Timer`] (modern replacement).
//!
//! This module is a 1:1 Rust port of Three.js r188's `src/core/Clock.js` and
//! `src/core/Timer.js`. The only deliberate deviation is the clock source:
//! JavaScript uses `performance.now()` (milliseconds since the page loaded),
//! while Rust uses [`web_time::Instant`] (a drop-in `std::time::Instant` that
//! also works on `wasm32`, where the standard `Instant::now()` panics). Every
//! delta is still reported in
//! **seconds** and every internal accumulation still happens in **milliseconds**
//! for [`Timer`], exactly like the JavaScript source.
//!
//! # `Clock` vs `Timer`
//!
//! [`Clock`] is the historical API. It is implicit-state: calling
//! [`Clock::get_delta`] mutates `oldTime` and `elapsedTime`, so querying the
//! clock twice in one frame returns two different deltas. It has been
//! deprecated upstream since r183.
//!
//! [`Timer`] is the modern replacement. It has an explicit
//! [`Timer::update`] step: call it once per simulation frame, then query
//! [`Timer::get_delta`] / [`Timer::get_elapsed`] as many times as you like —
//! they return the same values until the next `update`. It also models the
//! Page Visibility API (via [`Timer::connect`] / [`Timer::set_hidden`]) so
//! that a backgrounded tab does not accumulate a huge delta.
//!
//! ```rust
//! use three_core::clock::{Clock, Timer};
//!
//! // Clock: auto-starts on the first get_delta, which returns 0.
//! let mut clock = Clock::new();
//! assert_eq!(clock.get_delta(), 0.0);
//! assert!(clock.running);
//!
//! // Timer: explicit update step.
//! let mut timer = Timer::new();
//! timer.update(Some(0.0));
//! timer.update(Some(16.0));
//! assert!((timer.get_delta() - 0.016).abs() < 1e-12);
//! assert!((timer.get_elapsed() - 0.016).abs() < 1e-12);
//! ```

use web_time::Instant;

/// A clock for keeping track of time.
///
/// **Deprecated since r183.** Prefer [`Timer`], which has a cleaner API and
/// supports the Page Visibility API.
///
/// The clock is *not* started automatically: it starts the first time
/// [`Clock::get_delta`] is called when [`Clock::auto_start`] is `true`. That
/// first call returns `0.0`.
///
/// ```rust
/// use three_core::clock::Clock;
///
/// let mut clock = Clock::new();
/// assert!(!clock.running);
/// assert_eq!(clock.get_delta(), 0.0); // auto-start, returns 0
/// assert!(clock.running);
/// let delta = clock.get_delta(); // time since the auto-start
/// assert!(delta >= 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    /// Whether the clock starts automatically when [`Clock::get_delta`] is
    /// called for the first time.
    ///
    /// Matches Three.js `autoStart` (default `true`).
    pub auto_start: bool,
    /// The instant at which [`Clock::start`] was last called.
    ///
    /// `None` until the clock is started for the first time.
    pub start_time: Option<Instant>,
    /// The instant at which [`Clock::start`], [`Clock::get_elapsed_time`] or
    /// [`Clock::get_delta`] were last called.
    ///
    /// `None` until the clock is started for the first time.
    pub old_time: Option<Instant>,
    /// Total time the clock has been running, in seconds.
    pub elapsed_time: f64,
    /// Whether the clock is running.
    pub running: bool,
}

impl Clock {
    /// Creates a new clock with `auto_start = true`.
    ///
    /// The clock is not running yet; the first [`Clock::get_delta`] call will
    /// start it and return `0.0`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_auto_start(true)
    }

    /// Creates a new clock with the given `auto_start` flag.
    ///
    /// When `auto_start` is `false`, [`Clock::get_delta`] returns `0.0` until
    /// [`Clock::start`] is called explicitly.
    #[must_use]
    pub fn with_auto_start(auto_start: bool) -> Self {
        Self {
            auto_start,
            start_time: None,
            old_time: None,
            elapsed_time: 0.0,
            running: false,
        }
    }

    /// Starts the clock.
    ///
    /// Resets [`Clock::elapsed_time`] to `0.0` and sets
    /// [`Clock::start_time`] / [`Clock::old_time`] to the current instant.
    /// When [`Clock::auto_start`] is `true` this is called automatically by
    /// [`Clock::get_delta`].
    pub fn start(&mut self) {
        let now = Instant::now();
        self.start_time = Some(now);
        self.old_time = Some(now);
        self.elapsed_time = 0.0;
        self.running = true;
    }

    /// Stops the clock.
    ///
    /// Flushes the current delta into [`Clock::elapsed_time`] (by calling
    /// [`Clock::get_elapsed_time`]), then sets [`Clock::running`] to `false`
    /// and [`Clock::auto_start`] to `false`.
    pub fn stop(&mut self) {
        let _ = self.get_elapsed_time();
        self.running = false;
        self.auto_start = false;
    }

    /// Returns the elapsed time in seconds.
    ///
    /// This advances the clock by calling [`Clock::get_delta`] first, so it is
    /// *not* idempotent: calling it twice returns two different values.
    pub fn get_elapsed_time(&mut self) -> f64 {
        let _ = self.get_delta();
        self.elapsed_time
    }

    /// Returns the delta time in seconds.
    ///
    /// * If [`Clock::auto_start`] is `true` and the clock is not running, the
    ///   clock is started and `0.0` is returned.
    /// * If the clock is running, the time since the last call is returned and
    ///   accumulated into [`Clock::elapsed_time`].
    /// * If the clock is stopped, `0.0` is returned.
    pub fn get_delta(&mut self) -> f64 {
        if self.auto_start && !self.running {
            self.start();
            return 0.0;
        }

        if self.running {
            let new_time = Instant::now();
            let old_time = self.old_time.unwrap_or(new_time);
            let diff = new_time.duration_since(old_time).as_secs_f64();
            self.old_time = Some(new_time);
            self.elapsed_time += diff;
            diff
        } else {
            0.0
        }
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

/// A modern replacement for [`Clock`] with an explicit update step.
///
/// Unlike [`Clock`], [`Timer`] does not mutate its state when queried:
/// call [`Timer::update`] once per simulation frame, then
/// [`Timer::get_delta`] / [`Timer::get_elapsed`] return stable values until
/// the next `update`.
///
/// ```rust
/// use three_core::clock::Timer;
///
/// let mut timer = Timer::new();
/// timer.update(Some(0.0)); // frame 0
/// timer.update(Some(16.0)); // frame 1, 16 ms later
/// assert!((timer.get_delta() - 0.016).abs() < 1e-12);
/// // Querying again does not change the state.
/// assert!((timer.get_delta() - 0.016).abs() < 1e-12);
/// ```
///
/// # Time source
///
/// [`Timer::update`] accepts an optional absolute timestamp in milliseconds.
/// When `None` is passed, the timer uses its internal [`Instant`] epoch.
/// Mixing the two sources is supported but discouraged: all explicit
/// timestamps should come from the same monotonic clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timer {
    /// Previous frame time, in milliseconds relative to the start time.
    previous_time: f64,
    /// Current frame time, in milliseconds relative to the start time.
    current_time: f64,
    /// Start time, in milliseconds. Zero for a freshly constructed timer.
    start_time: f64,
    /// Last delta, in milliseconds (scaled by `timescale`).
    delta: f64,
    /// Accumulated elapsed time, in milliseconds.
    elapsed: f64,
    /// Time scale applied to the delta computation.
    timescale: f64,
    /// Whether the page is currently hidden (Page Visibility API model).
    hidden: bool,
    /// Whether the timer is connected to a visibility source.
    connected: bool,
    /// Epoch used by [`Timer::update`] when no explicit timestamp is given.
    epoch: Instant,
}

impl Timer {
    /// Creates a new timer with a timescale of `1.0`.
    ///
    /// The timer is not connected to any visibility source; call
    /// [`Timer::connect`] to enable the Page Visibility API model.
    #[must_use]
    pub fn new() -> Self {
        Self {
            previous_time: 0.0,
            current_time: 0.0,
            start_time: 0.0,
            delta: 0.0,
            elapsed: 0.0,
            timescale: 1.0,
            hidden: false,
            connected: false,
            epoch: Instant::now(),
        }
    }

    /// Connects the timer to a visibility source.
    ///
    /// In the browser this hooks the Page Visibility API so that a hidden tab
    /// does not accumulate a large delta. In Rust there is no DOM, so this
    /// simply enables the visibility model: while [`Timer::is_hidden`] is
    /// `true`, [`Timer::update`] reports a zero delta. The embedder drives
    /// visibility with [`Timer::set_hidden`].
    ///
    /// Calling this is optional.
    pub fn connect(&mut self) -> &mut Self {
        self.connected = true;
        self
    }

    /// Disconnects the timer from its visibility source.
    ///
    /// Also clears the hidden flag, so a subsequent [`Timer::update`] behaves
    /// as if the page were visible.
    pub fn disconnect(&mut self) -> &mut Self {
        self.connected = false;
        self.hidden = false;
        self
    }

    /// Returns the time delta in seconds.
    ///
    /// The value is the delta computed by the last [`Timer::update`], divided
    /// by `1000`. It is stable between updates.
    #[must_use]
    pub fn get_delta(&self) -> f64 {
        self.delta / 1000.0
    }

    /// Returns the elapsed time in seconds.
    ///
    /// This is the accumulation of every delta computed since the timer was
    /// created (or since [`Timer::reset`]), divided by `1000`.
    #[must_use]
    pub fn get_elapsed(&self) -> f64 {
        self.elapsed / 1000.0
    }

    /// Returns the current timescale.
    #[must_use]
    pub fn get_timescale(&self) -> f64 {
        self.timescale
    }

    /// Sets the timescale, which scales the delta computation in
    /// [`Timer::update`].
    ///
    /// A timescale of `2.0` makes the timer run twice as fast; `0.0` pauses
    /// it. Returns a mutable reference for chaining.
    pub fn set_timescale(&mut self, timescale: f64) -> &mut Self {
        self.timescale = timescale;
        self
    }

    /// Resets the time computation for the current simulation step.
    ///
    /// Sets the current time to "now" so that the next [`Timer::update`]
    /// produces a delta relative to this moment. Returns a mutable reference
    /// for chaining.
    pub fn reset(&mut self) -> &mut Self {
        self.current_time = self.epoch.elapsed().as_secs_f64() * 1000.0 - self.start_time;
        self
    }

    /// Frees all internal resources.
    ///
    /// This is a convenience wrapper around [`Timer::disconnect`]; it is
    /// called when the timer is no longer required.
    pub fn dispose(&mut self) {
        let _ = self.disconnect();
    }

    /// Updates the internal state of the timer.
    ///
    /// This should be called **once per simulation step** and before any
    /// query (`get_delta` / `get_elapsed`).
    ///
    /// * `timestamp` — the current time in milliseconds. Pass `None` to use
    ///   the timer's internal [`Instant`] epoch. When the timer is connected
    ///   and hidden, the delta is forced to `0.0`.
    ///
    /// Returns a mutable reference for chaining.
    pub fn update(&mut self, timestamp: Option<f64>) -> &mut Self {
        if self.connected && self.hidden {
            // Page Visibility API: the tab is hidden, do not accumulate time.
            self.delta = 0.0;
        } else {
            self.previous_time = self.current_time;
            let now = timestamp.unwrap_or_else(|| self.epoch.elapsed().as_secs_f64() * 1000.0);
            self.current_time = now - self.start_time;
            self.delta = (self.current_time - self.previous_time) * self.timescale;
            // `elapsed` is the accumulation of all previous deltas.
            self.elapsed += self.delta;
        }
        self
    }

    /// Sets the page-visibility flag used by the Page Visibility API model.
    ///
    /// When the page becomes visible again (`hidden == false`) the timer is
    /// [`Timer::reset`] so that the time spent hidden does not produce a
    /// large delta. Returns a mutable reference for chaining.
    pub fn set_hidden(&mut self, hidden: bool) -> &mut Self {
        self.hidden = hidden;
        if !hidden {
            let _ = self.reset();
        }
        self
    }

    /// Returns `true` if the timer is currently modelling a hidden page.
    #[must_use]
    pub fn is_hidden(&self) -> bool {
        self.hidden
    }

    /// Returns `true` if the timer is connected to a visibility source.
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.connected
    }
}

impl Default for Timer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    // Builder-style `update` / `set_timescale` / `connect` return `&mut Self`
    // and are routinely discarded in tests.
    #![allow(unused_results)]
    // Emptiness assertions are the clearest way to express these checks; the
    // lint is about failure diagnostics, not correctness.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use std::thread::sleep;
    use std::time::Duration;

    /// A small epsilon for real-time comparisons (the scheduler can be coarse).
    const EPS: f64 = 1e-9;

    #[test]
    fn clock_start_get_delta() {
        let mut clock = Clock::new();
        assert_eq!(clock.start_time, None);
        assert_eq!(clock.old_time, None);
        assert_eq!(clock.elapsed_time, 0.0);
        assert!(!clock.running);

        clock.start();
        assert!(clock.running);
        assert!(clock.start_time.is_some());
        assert_eq!(clock.start_time, clock.old_time);
        assert_eq!(clock.elapsed_time, 0.0);

        // The first delta after start is ~0 (a few nanoseconds at most).
        let delta = clock.get_delta();
        assert!(delta >= 0.0, "delta = {delta}");
        assert!(delta < 1.0, "delta = {delta}");

        sleep(Duration::from_millis(5));
        let delta = clock.get_delta();
        assert!(delta >= 0.004, "delta = {delta}");
        assert!(clock.elapsed_time >= 0.004);
    }

    #[test]
    fn clock_get_elapsed_time() {
        let mut clock = Clock::new();
        clock.start();
        sleep(Duration::from_millis(10));
        let elapsed = clock.get_elapsed_time();
        assert!(elapsed >= 0.008, "elapsed = {elapsed}");

        // get_elapsed_time advances the clock, so a second call adds more time.
        sleep(Duration::from_millis(10));
        let elapsed2 = clock.get_elapsed_time();
        assert!(elapsed2 > elapsed, "{elapsed2} <= {elapsed}");
    }

    #[test]
    fn clock_auto_start_stop() {
        // auto_start = true: the first get_delta starts the clock and returns 0.
        let mut clock = Clock::new();
        assert!(clock.auto_start);
        assert_eq!(clock.get_delta(), 0.0);
        assert!(clock.running);

        sleep(Duration::from_millis(5));
        let delta = clock.get_delta();
        assert!(delta >= 0.004, "delta = {delta}");

        // stop flushes the delta, then disables auto-start.
        clock.stop();
        assert!(!clock.running);
        assert!(!clock.auto_start);
        let stopped_elapsed = clock.elapsed_time;
        assert!(stopped_elapsed > 0.0);

        // A stopped clock reports a zero delta.
        assert_eq!(clock.get_delta(), 0.0);
        assert_eq!(clock.elapsed_time, stopped_elapsed);

        // auto_start = false: get_delta never starts the clock.
        let mut manual = Clock::with_auto_start(false);
        assert_eq!(manual.get_delta(), 0.0);
        assert!(!manual.running);
        manual.start();
        assert!(manual.running);
        assert!(manual.get_delta() >= 0.0);
    }

    #[test]
    fn clock_running() {
        let mut clock = Clock::new();
        assert!(!clock.running);
        clock.start();
        assert!(clock.running);
        clock.stop();
        assert!(!clock.running);
        // Restarting resets the elapsed time.
        clock.start();
        assert!(clock.running);
        assert_eq!(clock.elapsed_time, 0.0);
    }

    #[test]
    fn clock_copy_and_default() {
        let mut clock = Clock::default();
        assert_eq!(clock, Clock::new());
        clock.start();
        let copy = clock; // Clock is Copy.
        assert!(copy.running);
        assert_eq!(copy.start_time, clock.start_time);
    }

    #[test]
    fn timer_update_get_delta_get_elapsed() {
        let mut timer = Timer::new();
        assert_eq!(timer.get_timescale(), 1.0);
        assert_eq!(timer.get_delta(), 0.0);
        assert_eq!(timer.get_elapsed(), 0.0);

        // Frame 0: delta 0.
        timer.update(Some(0.0));
        assert_eq!(timer.get_delta(), 0.0);
        assert_eq!(timer.get_elapsed(), 0.0);

        // Frame 1: 16 ms later -> 0.016 s.
        timer.update(Some(16.0));
        assert!((timer.get_delta() - 0.016).abs() < EPS);
        assert!((timer.get_elapsed() - 0.016).abs() < EPS);

        // Queries are stable between updates.
        assert!((timer.get_delta() - 0.016).abs() < EPS);
        assert!((timer.get_elapsed() - 0.016).abs() < EPS);

        // Frame 2: another 16 ms -> elapsed 0.032 s.
        timer.update(Some(32.0));
        assert!((timer.get_delta() - 0.016).abs() < EPS);
        assert!((timer.get_elapsed() - 0.032).abs() < EPS);

        // A backwards timestamp produces a negative delta (upstream behaviour).
        timer.update(Some(16.0));
        assert!((timer.get_delta() + 0.016).abs() < EPS);
        assert!((timer.get_elapsed() - 0.016).abs() < EPS);
    }

    #[test]
    fn timer_timescale() {
        let mut timer = Timer::new();
        timer.update(Some(0.0));
        timer.set_timescale(2.0);
        assert_eq!(timer.get_timescale(), 2.0);
        timer.update(Some(16.0));
        // (16 - 0) * 2 = 32 ms.
        assert!((timer.get_delta() - 0.032).abs() < EPS);
        assert!((timer.get_elapsed() - 0.032).abs() < EPS);

        // Timescale 0 pauses the timer.
        timer.set_timescale(0.0);
        timer.update(Some(32.0));
        assert_eq!(timer.get_delta(), 0.0);
        assert!((timer.get_elapsed() - 0.032).abs() < EPS);
    }

    #[test]
    fn timer_reset() {
        let mut timer = Timer::new();
        timer.update(Some(100.0));
        timer.update(Some(200.0));
        // Two 100 ms deltas accumulate to 0.2 s.
        assert!((timer.get_elapsed() - 0.2).abs() < EPS);

        // reset() does not touch the accumulated elapsed time.
        let elapsed_before = timer.get_elapsed();
        timer.reset();
        assert!((timer.get_elapsed() - elapsed_before).abs() < EPS);

        // After reset, current_time is "now" (~0 for a fresh timer), so the
        // next update with an explicit timestamp measures from ~0.
        timer.update(Some(300.0));
        assert!(
            (timer.get_delta() - 0.3).abs() < 0.01,
            "delta = {}",
            timer.get_delta()
        );
        assert!(
            (timer.get_elapsed() - 0.5).abs() < 0.01,
            "elapsed = {}",
            timer.get_elapsed()
        );

        // The realistic Page Visibility scenario: reset then update(None)
        // produces a near-zero delta.
        let mut timer = Timer::new();
        timer.update(Some(1000.0));
        timer.reset();
        timer.update(None);
        assert!(
            timer.get_delta().abs() < 0.01,
            "delta = {}",
            timer.get_delta()
        );
    }

    #[test]
    fn timer_connect_disconnect_hidden() {
        let mut timer = Timer::new();
        assert!(!timer.is_connected());
        assert!(!timer.is_hidden());

        timer.connect();
        assert!(timer.is_connected());

        // Hidden pages report a zero delta.
        timer.set_hidden(true);
        assert!(timer.is_hidden());
        timer.update(Some(1000.0));
        assert_eq!(timer.get_delta(), 0.0);
        assert_eq!(timer.get_elapsed(), 0.0);

        // Becoming visible resets the timer.
        timer.set_hidden(false);
        assert!(!timer.is_hidden());
        timer.update(Some(1016.0));
        // After reset, current_time was ~0, so the delta is ~1016 ms.
        assert!(timer.get_delta() > 0.0);

        // disconnect clears the hidden flag and disables the model.
        timer.set_hidden(true);
        timer.disconnect();
        assert!(!timer.is_connected());
        assert!(!timer.is_hidden());
        timer.update(Some(2000.0));
        assert!(timer.get_delta() > 0.0);

        // dispose is a convenience for disconnect.
        timer.connect();
        timer.dispose();
        assert!(!timer.is_connected());
    }

    #[test]
    fn timer_update_without_timestamp_uses_instant() {
        let mut timer = Timer::new();
        timer.update(None);
        let first = timer.get_delta();
        assert!(first >= 0.0);

        sleep(Duration::from_millis(5));
        timer.update(None);
        let second = timer.get_delta();
        assert!(second >= 0.004, "delta = {second}");
        assert!(timer.get_elapsed() >= 0.004);
    }

    #[test]
    fn timer_copy_and_default() {
        let timer = Timer::default();
        let copy = timer; // Timer is Copy.
        assert_eq!(copy.get_timescale(), timer.get_timescale());
        assert_eq!(copy.get_delta(), timer.get_delta());
        assert_eq!(copy.get_elapsed(), timer.get_elapsed());
    }
}
