//! `EventDispatcher` / `Event` — a 1:1 Rust port of Three.js r188's
//! [`src/core/EventDispatcher.js`](https://github.com/mrdoob/three.js/blob/dev/src/core/EventDispatcher.js).
//!
//! Three.js objects dispatch plain event objects (`{ type: 'added' }`,
//! `{ type: 'childadded', child }`, `{ type: 'dispose' }`, ...) to listeners
//! registered with `addEventListener`. The Rust port keeps the same shape:
//!
//! * [`Event`] is an owned event object with an `event_type`, an optional
//!   `target` ([`ObjectHandle`]) and an optional `child` ([`ObjectHandle`]).
//! * [`EventDispatcher`] stores listeners in a `HashMap<String, Vec<Listener>>`
//!   keyed by event type. Listeners are `Box<dyn Fn(&Event) + Send + Sync>`;
//!   the `Send + Sync` bounds keep [`crate::Object3D`] (and therefore
//!   [`crate::World`]) `Send + Sync` so the scene graph can be shared across
//!   `rayon` workers.
//! * [`ListenerId`] is the opaque handle returned by
//!   [`EventDispatcher::add_event_listener`] and consumed by
//!   [`EventDispatcher::remove_event_listener`] /
//!   [`EventDispatcher::has_event_listener`]. JavaScript compares listener
//!   functions by identity; boxed Rust closures are not comparable, so the
//!   dispatcher hands out stable IDs instead.
//!
//! ```
//! use three_core::{Event, EventDispatcher};
//! use std::sync::Arc;
//! use std::sync::atomic::{AtomicUsize, Ordering};
//!
//! let mut dispatcher = EventDispatcher::new();
//! let count = Arc::new(AtomicUsize::new(0));
//! let c = Arc::clone(&count);
//! let id = dispatcher.add_event_listener("added", move |_event| {
//!     c.fetch_add(1, Ordering::SeqCst);
//! });
//!
//! let mut event = Event::new("added");
//! dispatcher.dispatch_event(&mut event);
//! assert_eq!(count.load(Ordering::SeqCst), 1);
//!
//! assert!(dispatcher.has_event_listener("added", id));
//! assert!(dispatcher.remove_event_listener("added", id));
//! assert!(!dispatcher.has_event_listener("added", id));
//! ```

use hashbrown::HashMap;

use crate::handle::ObjectHandle;

/// Opaque identifier for a registered event listener.
///
/// Returned by [`EventDispatcher::add_event_listener`] and consumed by
/// [`EventDispatcher::remove_event_listener`] and
/// [`EventDispatcher::has_event_listener`]. The inner `u64` is a monotonically
/// increasing counter (wrapping), so IDs are unique for the lifetime of the
/// dispatcher.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ListenerId(pub u64);

/// A single registered listener: a stable [`ListenerId`] plus the boxed
/// callback. Private implementation detail of [`EventDispatcher`].
struct Listener {
    id: ListenerId,
    callback: Box<dyn Fn(&Event) + Send + Sync>,
}

/// An event object dispatched to listeners.
///
/// Mirrors the plain JavaScript event objects used by Three.js
/// (`{ type: 'added' }`, `{ type: 'childadded', child }`, ...). The
/// `event_type` field corresponds to JavaScript's `event.type`; `target` and
/// `child` are optional payloads.
///
/// [`EventDispatcher`] does **not** populate `target` (it has no handle of its
/// own); callers that need `target` — such as the scene-graph helpers in
/// [`crate::object3d`] — set it before dispatching. After a successful
/// dispatch `target` is reset to `None`, matching upstream's
/// `event.target = null` cleanup.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Event {
    /// The event type, e.g. `"added"`, `"removed"`, `"childadded"`,
    /// `"childremoved"`, `"dispose"`. Corresponds to JavaScript's `event.type`.
    pub event_type: String,
    /// The object the event is being dispatched on. Set by the caller (the
    /// dispatcher cannot know its own handle). Reset to `None` after a
    /// successful [`EventDispatcher::dispatch_event`].
    pub target: Option<ObjectHandle>,
    /// The child payload for `"childadded"` / `"childremoved"` events.
    pub child: Option<ObjectHandle>,
}

impl Event {
    /// Creates a new event of the given type with no payload.
    ///
    /// ```
    /// use three_core::Event;
    /// let event = Event::new("dispose");
    /// assert_eq!(event.event_type(), "dispose");
    /// assert!(event.target.is_none());
    /// assert!(event.child.is_none());
    /// ```
    #[must_use]
    pub fn new(event_type: &str) -> Self {
        Self {
            event_type: event_type.to_string(),
            target: None,
            child: None,
        }
    }

    /// Creates a new event of the given type carrying a `child` payload.
    ///
    /// Used for `"childadded"` / `"childremoved"` events, mirroring
    /// `{ type: 'childadded', child: object }`.
    #[must_use]
    pub fn with_child(event_type: &str, child: ObjectHandle) -> Self {
        Self {
            event_type: event_type.to_string(),
            target: None,
            child: Some(child),
        }
    }

    /// Returns the event type (JavaScript's `event.type`).
    #[must_use]
    pub fn event_type(&self) -> &str {
        &self.event_type
    }

    /// Returns `true` when `event_type` matches this event's type.
    #[must_use]
    pub fn is(&self, event_type: &str) -> bool {
        self.event_type == event_type
    }
}

/// A listener registry with Three.js `EventDispatcher` semantics.
///
/// Listeners are stored per event type in registration order and dispatched in
/// that order. Adding the same closure twice registers two independent
/// listeners (JavaScript would deduplicate by function identity; Rust closures
/// have no identity, so the caller controls duplication via the returned
/// [`ListenerId`]).
///
/// ```
/// use three_core::{Event, EventDispatcher};
/// use std::sync::Arc;
/// use std::sync::atomic::{AtomicUsize, Ordering};
///
/// let mut dispatcher = EventDispatcher::new();
/// let hits = Arc::new(AtomicUsize::new(0));
/// let h = Arc::clone(&hits);
/// dispatcher.add_event_listener("change", move |_event| {
///     h.fetch_add(1, Ordering::SeqCst);
/// });
///
/// let mut event = Event::new("change");
/// dispatcher.dispatch_event(&mut event);
/// assert_eq!(hits.load(Ordering::SeqCst), 1);
/// ```
pub struct EventDispatcher {
    listeners: HashMap<String, Vec<Listener>>,
    next_id: u64,
}

impl EventDispatcher {
    /// Creates an empty dispatcher with no listeners.
    #[must_use]
    pub fn new() -> Self {
        Self {
            listeners: HashMap::new(),
            next_id: 0,
        }
    }

    /// Registers `listener` for `event_type` and returns its [`ListenerId`].
    ///
    /// The listener is appended to the end of the type's listener list, so it
    /// fires after all previously registered listeners for that type.
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        let id = ListenerId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        self.listeners
            .entry(event_type.to_string())
            .or_default()
            .push(Listener {
                id,
                callback: Box::new(listener),
            });
        id
    }

    /// Returns `true` if listener `id` is registered for `event_type`.
    #[must_use]
    pub fn has_event_listener(&self, event_type: &str, id: ListenerId) -> bool {
        self.listeners
            .get(event_type)
            .is_some_and(|listeners| listeners.iter().any(|listener| listener.id == id))
    }

    /// Returns `true` if at least one listener is registered for `event_type`.
    #[must_use]
    pub fn has_listeners(&self, event_type: &str) -> bool {
        self.listeners.contains_key(event_type)
    }

    /// Removes listener `id` from `event_type`.
    ///
    /// Returns `true` when the listener was found and removed, `false` when
    /// either the event type or the ID was unknown (a no-op).
    pub fn remove_event_listener(&mut self, event_type: &str, id: ListenerId) -> bool {
        let emptied = {
            let Some(listeners) = self.listeners.get_mut(event_type) else {
                return false;
            };
            let Some(position) = listeners.iter().position(|listener| listener.id == id) else {
                return false;
            };
            let _ = listeners.remove(position);
            listeners.is_empty()
        };
        if emptied {
            // Keep the map free of empty buckets, like upstream's `listeners[type]`
            // array that is left behind but never iterated.
            let _ = self.listeners.remove(event_type);
        }
        true
    }

    /// Removes every listener for `event_type` and returns how many were
    /// removed. Returns `0` when the event type is unknown.
    pub fn remove_all_listeners(&mut self, event_type: &str) -> usize {
        self.listeners
            .remove(event_type)
            .map_or(0, |listeners| listeners.len())
    }

    /// Returns the number of listeners registered for `event_type`.
    #[must_use]
    pub fn listener_count(&self, event_type: &str) -> usize {
        self.listeners.get(event_type).map_or(0, Vec::len)
    }

    /// Dispatches `event` to every listener registered for `event.event_type`.
    ///
    /// Listeners are invoked in registration order with `&Event`. After a
    /// successful dispatch `event.target` is reset to `None` (upstream sets
    /// `event.target = null`). When no listener is registered for the type the
    /// event is left untouched and nothing happens.
    ///
    /// Listeners cannot re-enter the dispatcher: they only receive `&Event` and
    /// the dispatcher is mutably borrowed for the duration of the call, which
    /// makes the defensive copy upstream performs (`listenerArray.slice(0)`)
    /// unnecessary.
    pub fn dispatch_event(&mut self, event: &mut Event) {
        let Some(listeners) = self.listeners.get(&event.event_type) else {
            return;
        };
        for listener in listeners {
            (listener.callback)(event);
        }
        event.target = None;
    }

    /// Removes every listener from every event type and resets the ID counter.
    pub fn clear(&mut self) {
        self.listeners.clear();
        self.next_id = 0;
    }

    /// Returns `true` when no listeners are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.listeners.is_empty()
    }
}

impl Default for EventDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for EventDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventDispatcher")
            .field("event_types", &self.listeners.len())
            .field(
                "listener_count",
                &self.listeners.values().map(Vec::len).sum::<usize>(),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Handle;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counter_listener(
        counter: &Arc<AtomicUsize>,
    ) -> impl Fn(&Event) + Send + Sync + 'static {
        let counter = Arc::clone(counter);
        move |_event| {
            let _ = counter.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn event_dispatcher_add_remove_dispatch() {
        let mut dispatcher = EventDispatcher::new();
        let first = Arc::new(AtomicUsize::new(0));
        let second = Arc::new(AtomicUsize::new(0));

        let first_id = dispatcher.add_event_listener("added", counter_listener(&first));
        let second_id = dispatcher.add_event_listener("added", counter_listener(&second));

        let mut event = Event::new("added");
        dispatcher.dispatch_event(&mut event);
        assert_eq!(first.load(Ordering::SeqCst), 1);
        assert_eq!(second.load(Ordering::SeqCst), 1);

        // A second dispatch fires both listeners again.
        dispatcher.dispatch_event(&mut event);
        assert_eq!(first.load(Ordering::SeqCst), 2);
        assert_eq!(second.load(Ordering::SeqCst), 2);

        // Removing the first listener leaves the second one active.
        assert!(dispatcher.remove_event_listener("added", first_id));
        dispatcher.dispatch_event(&mut event);
        assert_eq!(first.load(Ordering::SeqCst), 2);
        assert_eq!(second.load(Ordering::SeqCst), 3);

        // Removing an already-removed listener is a no-op.
        assert!(!dispatcher.remove_event_listener("added", first_id));
        // Removing from an unknown event type is a no-op.
        assert!(!dispatcher.remove_event_listener("unknown", second_id));

        assert!(dispatcher.remove_event_listener("added", second_id));
        dispatcher.dispatch_event(&mut event);
        assert_eq!(first.load(Ordering::SeqCst), 2);
        assert_eq!(second.load(Ordering::SeqCst), 3);
        assert!(dispatcher.is_empty());
    }

    #[test]
    fn event_dispatcher_has_listener() {
        let mut dispatcher = EventDispatcher::new();
        let id = dispatcher.add_event_listener("change", |_event| {});

        assert!(dispatcher.has_event_listener("change", id));
        assert!(!dispatcher.has_event_listener("change", ListenerId(999)));
        assert!(!dispatcher.has_event_listener("other", id));
        assert!(dispatcher.has_listeners("change"));
        assert!(!dispatcher.has_listeners("other"));
        assert_eq!(dispatcher.listener_count("change"), 1);
        assert_eq!(dispatcher.listener_count("other"), 0);

        assert!(dispatcher.remove_event_listener("change", id));
        assert!(!dispatcher.has_event_listener("change", id));
        assert!(!dispatcher.has_listeners("change"));
        assert!(dispatcher.is_empty());
    }

    #[test]
    fn event_dispatcher_dispatch_unknown_type_is_noop() {
        let mut dispatcher = EventDispatcher::new();
        let _ = dispatcher.add_event_listener("added", |_event| {});
        let mut event = Event::new("removed");
        event.target = Some(ObjectHandle::from_handle(Handle::new(3, 0)));
        dispatcher.dispatch_event(&mut event);
        // No listeners for "removed": target is left untouched.
        assert!(event.target.is_some());
    }

    #[test]
    fn event_dispatcher_dispatch_resets_target() {
        let mut dispatcher = EventDispatcher::new();
        let _ = dispatcher.add_event_listener("added", |_event| {});
        let mut event = Event::new("added");
        event.target = Some(ObjectHandle::from_handle(Handle::new(7, 0)));
        dispatcher.dispatch_event(&mut event);
        assert!(event.target.is_none());
    }

    #[test]
    fn event_dispatcher_multiple_event_types() {
        let mut dispatcher = EventDispatcher::new();
        let added = Arc::new(AtomicUsize::new(0));
        let removed = Arc::new(AtomicUsize::new(0));
        let _ = dispatcher.add_event_listener("added", counter_listener(&added));
        let _ = dispatcher.add_event_listener("removed", counter_listener(&removed));

        let mut added_event = Event::new("added");
        dispatcher.dispatch_event(&mut added_event);
        assert_eq!(added.load(Ordering::SeqCst), 1);
        assert_eq!(removed.load(Ordering::SeqCst), 0);

        let mut removed_event = Event::new("removed");
        dispatcher.dispatch_event(&mut removed_event);
        assert_eq!(added.load(Ordering::SeqCst), 1);
        assert_eq!(removed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn event_dispatcher_listener_order() {
        let mut dispatcher = EventDispatcher::new();
        let order = Arc::new(std::sync::Mutex::new(Vec::<u32>::new()));

        for value in [1_u32, 2, 3] {
            let order = Arc::clone(&order);
            let _ = dispatcher.add_event_listener("ordered", move |_event| {
                order.lock().unwrap().push(value);
            });
        }

        let mut event = Event::new("ordered");
        dispatcher.dispatch_event(&mut event);
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn event_dispatcher_remove_all_listeners() {
        let mut dispatcher = EventDispatcher::new();
        let _ = dispatcher.add_event_listener("a", |_event| {});
        let _ = dispatcher.add_event_listener("a", |_event| {});
        let _ = dispatcher.add_event_listener("b", |_event| {});

        assert_eq!(dispatcher.remove_all_listeners("a"), 2);
        assert!(!dispatcher.has_listeners("a"));
        assert!(dispatcher.has_listeners("b"));
        assert_eq!(dispatcher.remove_all_listeners("a"), 0);

        dispatcher.clear();
        assert!(dispatcher.is_empty());
        assert!(!dispatcher.has_listeners("b"));
    }

    #[test]
    fn event_dispatcher_clear_resets_ids() {
        let mut dispatcher = EventDispatcher::new();
        let first = dispatcher.add_event_listener("x", |_event| {});
        dispatcher.clear();
        let second = dispatcher.add_event_listener("x", |_event| {});
        // IDs restart from zero after `clear`.
        assert_eq!(first, second);
    }

    #[test]
    fn event_dispatcher_default_and_debug() {
        let dispatcher = EventDispatcher::default();
        assert!(dispatcher.is_empty());
        let debug = format!("{dispatcher:?}");
        assert!(debug.contains("EventDispatcher"));
        assert!(debug.contains("listener_count"));
    }

    #[test]
    fn event_dispatcher_listener_sees_event_payload() {
        let mut dispatcher = EventDispatcher::new();
        let child = ObjectHandle::from_handle(Handle::new(42, 0));
        let seen = Arc::new(std::sync::Mutex::new(None::<ObjectHandle>));

        let seen_clone = Arc::clone(&seen);
        let _ = dispatcher.add_event_listener("childadded", move |event| {
            assert_eq!(event.event_type(), "childadded");
            assert_eq!(event.child, Some(child));
            *seen_clone.lock().unwrap() = event.child;
        });

        let mut event = Event::with_child("childadded", child);
        dispatcher.dispatch_event(&mut event);
        assert_eq!(*seen.lock().unwrap(), Some(child));
    }

    #[test]
    fn event_constructors_and_predicates() {
        let child = ObjectHandle::from_handle(Handle::new(5, 0));
        let plain = Event::new("dispose");
        assert_eq!(plain.event_type(), "dispose");
        assert!(plain.is("dispose"));
        assert!(!plain.is("added"));
        assert!(plain.target.is_none());
        assert!(plain.child.is_none());

        let with_child = Event::with_child("childremoved", child);
        assert_eq!(with_child.event_type(), "childremoved");
        assert!(with_child.is("childremoved"));
        assert_eq!(with_child.child, Some(child));

        // `Event` is `Clone` + `PartialEq` + `Eq`.
        let cloned = with_child.clone();
        assert_eq!(cloned, with_child);
        assert_eq!(cloned.child, Some(child));
    }

    #[test]
    fn event_dispatcher_listener_id_is_copy() {
        let id = ListenerId(123);
        let copied = id;
        assert_eq!(id, copied);
        assert_eq!(id.0, 123);
    }

    #[test]
    fn event_dispatcher_is_send_sync() {
        // `Box<dyn Fn(&Event) + Send + Sync>` keeps the dispatcher (and therefore
        // `Object3D` / `World`) shareable across `rayon` workers.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<EventDispatcher>();
        assert_send_sync::<Event>();
        assert_send_sync::<ListenerId>();
    }
}
