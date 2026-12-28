//! `AnimationObjectGroup` â€” a group of objects that receives a shared animation state.
//!
//! 1:1 port of Three.js r188 [`src/animation/AnimationObjectGroup.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationObjectGroup.js).
//!
//! ## Usage
//!
//! - Add objects you would otherwise pass as `root` to the constructor or the
//!   [`clip_action`](crate::AnimationMixer::clip_action) method of
//!   [`AnimationMixer`](crate::AnimationMixer).
//! - Instead pass this object as `root`.
//! - You can also add and remove objects later when the mixer is running.
//!
//! ## Note
//!
//! - Objects of this class appear as one object to the mixer, so cache control
//!   of the individual objects must be done on the group.
//!
//! ## Limitation
//!
//! - The animated properties must be compatible among all the objects in the
//!   group.
//! - A single property can either be controlled through a target group or
//!   directly, but not both.
//!
//! ## Rust notes
//!
//! * Upstream keys its bookkeeping maps by `object.uuid` strings. The Rust
//!   scene graph identifies nodes by [`ObjectHandle`], which is already unique,
//!   `Copy`, `Eq` and `Hash`, so the maps are keyed by handle. This is
//!   behaviourally identical and removes a string hash from the hot path.
//! * [`subscribe`](AnimationObjectGroup::subscribe) returns
//!   `Rc<RefCell<Vec<PropertyBinding>>>` rather than a raw array reference. The
//!   shared cell is what reproduces the JavaScript "live array" semantics:
//!   `PropertyBinding.Composite` keeps the handle and observes objects added to
//!   or removed from the group *after* subscription.
//! * Bindings are stored densely (one [`PropertyBinding`] per object per path).
//!   Upstream leaves the cached region of each bindings array sparse; a dense
//!   `Vec` is semantically equivalent and avoids `Option` plumbing.
//! * The `nCachedObjects_` threshold is exposed as
//!   [`n_cached_objects`](AnimationObjectGroup::n_cached_objects) because
//!   `PropertyBinding.Composite` reads it to skip the cached region.

// JS-style fluent builders (`add`, `remove`, `uncache`, ...) return `&mut Self`
// and are routinely invoked for their side effects.
#![allow(
    unused_results,
    reason = "fluent JS-style builders are called for their side effects"
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use three_core::handle::ObjectHandle;
use three_math::math_utils::generate_uuid;

use crate::PropertyBinding;

/// A group of objects that receives a shared animation state.
///
/// See the [module documentation](self) for usage, notes and limitations.
#[derive(Clone, Debug)]
pub struct AnimationObjectGroup {
    /// Type-testing flag. Always `true` (mirrors `isAnimationObjectGroup`).
    pub is_animation_object_group: bool,

    /// The UUID of the 3D object group (mirrors `uuid`).
    pub uuid: String,

    /// Cached objects followed by the active ones.
    objects: Vec<ObjectHandle>,

    /// Threshold between the cached region and the active region.
    n_cached_objects: usize,

    /// Bookkeeping map: object handle -> index into [`objects`](Self::objects).
    indices_by_uuid: HashMap<ObjectHandle, usize>,

    /// Property paths subscribed on this group, in subscription order.
    paths: Vec<String>,

    /// One binding array per subscribed path.
    bindings: Vec<Rc<RefCell<Vec<PropertyBinding>>>>,

    /// Bookkeeping map: property path -> index into [`bindings`](Self::bindings).
    bindings_indices_by_path: HashMap<String, usize>,
}

impl Default for AnimationObjectGroup {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimationObjectGroup {
    /// Constructs a new, empty animation group.
    ///
    /// The group is assigned a fresh UUID via
    /// [`generate_uuid`](three_math::math_utils::generate_uuid).
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_animation_object_group: true,
            uuid: generate_uuid(),
            objects: Vec::new(),
            n_cached_objects: 0,
            indices_by_uuid: HashMap::new(),
            paths: Vec::new(),
            bindings: Vec::new(),
            bindings_indices_by_path: HashMap::new(),
        }
    }

    /// Constructs a new animation group containing `objects`.
    ///
    /// Equivalent to `AnimationObjectGroup::new()` followed by
    /// [`add`](AnimationObjectGroup::add).
    #[must_use]
    pub fn with_objects(objects: &[ObjectHandle]) -> Self {
        let mut group = Self::new();
        group.add(objects);
        group
    }

    /// Returns `true` when this object is an [`AnimationObjectGroup`].
    ///
    /// Mirrors the `isAnimationObjectGroup` type-testing flag.
    #[must_use]
    pub fn is_animation_object_group(&self) -> bool {
        self.is_animation_object_group
    }

    /// Adds an arbitrary number of objects to this animation group.
    ///
    /// Unknown objects are appended to the **active** region and receive a
    /// [`PropertyBinding`] for every subscribed path. Objects that were
    /// previously [`remove`d](AnimationObjectGroup::remove) are moved back into
    /// the active region. Objects that are already active are left untouched.
    pub fn add(&mut self, objects: &[ObjectHandle]) {
        let n_bindings = self.bindings.len();
        let mut n_objects = self.objects.len();
        let mut n_cached_objects = self.n_cached_objects;

        for &object in objects {
            match self.indices_by_uuid.get(&object).copied() {
                None => {
                    // unknown object -> add it to the ACTIVE region
                    let index = n_objects;
                    n_objects += 1;
                    self.indices_by_uuid.insert(object, index);
                    self.objects.push(object);

                    // accounting is done, now do the same for all bindings
                    for j in 0..n_bindings {
                        let path = self.paths[j].clone();
                                                let mut binding = PropertyBinding::parse(&path);
                        binding.root_node = Some(object);
                        let binding = binding;
                        self.bindings[j].borrow_mut().push(binding);
                    }
                }
                Some(index) if index < n_cached_objects => {
                    // known cached object -> move it to the ACTIVE region
                    let first_active_index = n_cached_objects - 1;
                    n_cached_objects = first_active_index;

                    let last_cached_object = self.objects[first_active_index];
                    self.indices_by_uuid.insert(last_cached_object, index);
                    self.objects[index] = last_cached_object;

                    self.indices_by_uuid.insert(object, first_active_index);
                    self.objects[first_active_index] = object;

                    // accounting is done, now do the same for all bindings
                    for bindings_for_path in &self.bindings {
                        let mut bindings = bindings_for_path.borrow_mut();
                        bindings.swap(index, first_active_index);
                    }
                }
                Some(_) => {
                    // the object is already where we want it to be
                }
            }
        }

        self.n_cached_objects = n_cached_objects;
    }

    /// Removes an arbitrary number of objects from this animation group.
    ///
    /// Removed objects are moved into the **cached** region: they stay in the
    /// group (and keep their bindings) but are skipped by
    /// [`PropertyBinding.Composite`](crate::PropertyBinding). Calling
    /// [`add`](AnimationObjectGroup::add) again re-activates them.
    pub fn remove(&mut self, objects: &[ObjectHandle]) {
        let mut n_cached_objects = self.n_cached_objects;

        for &object in objects {
            let index = match self.indices_by_uuid.get(&object).copied() {
                Some(index) => index,
                None => continue,
            };

            if index >= n_cached_objects {
                // move existing object into the CACHED region
                let last_cached_index = n_cached_objects;
                n_cached_objects += 1;

                let first_active_object = self.objects[last_cached_index];
                self.indices_by_uuid.insert(first_active_object, index);
                self.objects[index] = first_active_object;

                self.indices_by_uuid.insert(object, last_cached_index);
                self.objects[last_cached_index] = object;

                // accounting is done, now do the same for all bindings
                for bindings_for_path in &self.bindings {
                    let mut bindings = bindings_for_path.borrow_mut();
                    bindings.swap(index, last_cached_index);
                }
            }
        }

        self.n_cached_objects = n_cached_objects;
    }

    /// Deallocates all memory resources for the passed 3D objects.
    ///
    /// Unlike [`remove`](AnimationObjectGroup::remove), this shrinks the object
    /// list: the objects are forgotten entirely and their bindings dropped.
    pub fn uncache(&mut self, objects: &[ObjectHandle]) {
        let mut n_cached_objects = self.n_cached_objects;
        let mut n_objects = self.objects.len();

        for &object in objects {
            let index = match self.indices_by_uuid.remove(&object) {
                Some(index) => index,
                None => continue,
            };

            if index < n_cached_objects {
                // object is cached, shrink the CACHED region
                let first_active_index = n_cached_objects - 1;
                n_cached_objects = first_active_index;

                let last_index = n_objects - 1;
                n_objects = last_index;

                let last_cached_object = self.objects[first_active_index];
                let last_object = self.objects[last_index];

                if index != first_active_index {
                    // last cached object takes this object's place
                    self.indices_by_uuid.insert(last_cached_object, index);
                }
                self.objects[index] = last_cached_object;

                if first_active_index != last_index {
                    // last object goes to the activated slot and pop
                    self.indices_by_uuid.insert(last_object, first_active_index);
                }
                self.objects[first_active_index] = last_object;
                self.objects.pop();

                // accounting is done, now do the same for all bindings
                for bindings_for_path in &self.bindings {
                    let mut bindings = bindings_for_path.borrow_mut();
                    bindings.swap(index, first_active_index);
                    bindings.swap(first_active_index, last_index);
                    bindings.pop();
                }
            } else {
                // object is active, just swap with the last and pop
                let last_index = n_objects - 1;
                n_objects = last_index;

                let last_object = self.objects[last_index];
                if index != last_index {
                    self.indices_by_uuid.insert(last_object, index);
                }
                self.objects[index] = last_object;
                self.objects.pop();

                // accounting is done, now do the same for all bindings
                for bindings_for_path in &self.bindings {
                    let mut bindings = bindings_for_path.borrow_mut();
                    bindings.swap(index, last_index);
                    bindings.pop();
                }
            }
        }

        self.n_cached_objects = n_cached_objects;
    }

    /// Internal interface used by befriended `PropertyBinding.Composite`.
    ///
    /// Returns the array of bindings for `path`, creating it on first use. The
    /// returned [`Rc`] is a *live* handle: objects added to or removed from the
    /// group afterwards are reflected in the same array.
    pub fn subscribe(&mut self, path: &str) -> Rc<RefCell<Vec<PropertyBinding>>> {
        if let Some(&index) = self.bindings_indices_by_path.get(path) {
            return Rc::clone(&self.bindings[index]);
        }

        let index = self.bindings.len();
        self.bindings_indices_by_path
            .insert(path.to_string(), index);
        self.paths.push(path.to_string());

        let bindings_for_path: Vec<PropertyBinding> = self
            .objects
            .iter()
                        .map(|&object| {
                let mut binding = PropertyBinding::parse(path);
                binding.root_node = Some(object);
                binding
            })
            .collect();

        let bindings = Rc::new(RefCell::new(bindings_for_path));
        self.bindings.push(Rc::clone(&bindings));
        bindings
    }

    /// Internal interface used by befriended `PropertyBinding.Composite`.
    ///
    /// Tells the group to forget about a property path and no longer update the
    /// array previously obtained with [`subscribe`](AnimationObjectGroup::subscribe).
    ///
    /// **Upstream bug fixed:** the JavaScript implementation re-inserts
    /// `lastBindingsPath` into `_bindingsIndicesByPath` even when it is the path
    /// being removed, leaving a stale entry that points past the end of
    /// `_bindings`. The Rust port skips the re-insertion when the removed path
    /// is the last one.
    pub fn unsubscribe(&mut self, path: &str) {
        let index = match self.bindings_indices_by_path.remove(path) {
            Some(index) => index,
            None => return,
        };

        let last_index = self.bindings.len() - 1;
        let last_path = self.paths[last_index].clone();

        if last_index != index {
            self.bindings_indices_by_path.insert(last_path, index);
        }

        self.bindings.swap_remove(index);
        self.paths.swap_remove(index);
    }

    /// Total number of objects ever added to this group (cached + active).
    #[must_use]
    pub fn stats_objects_total(&self) -> usize {
        self.objects.len()
    }

    /// Number of objects currently sharing the animation state (active only).
    #[must_use]
    pub fn stats_objects_in_use(&self) -> usize {
        self.objects.len() - self.n_cached_objects
    }

    /// Number of property paths currently subscribed on this group.
    #[must_use]
    pub fn stats_bindings_per_object(&self) -> usize {
        self.bindings.len()
    }

    /// Threshold between the cached region and the active region.
    ///
    /// `PropertyBinding.Composite` reads this to skip the cached region when it
    /// reads or writes a property.
    #[must_use]
    pub fn n_cached_objects(&self) -> usize {
        self.n_cached_objects
    }

    /// All objects in the group, cached region first.
    #[must_use]
    pub fn objects(&self) -> &[ObjectHandle] {
        &self.objects
    }

    /// The binding arrays, one per subscribed path.
    #[must_use]
    pub fn bindings(&self) -> &[Rc<RefCell<Vec<PropertyBinding>>>] {
        &self.bindings
    }

    /// The subscribed property paths.
    #[must_use]
    pub fn paths(&self) -> &[String] {
        &self.paths
    }
}

#[cfg(test)]
mod tests {
    // Test assertions intentionally use `assert!(x.is_empty())` for readability.
    #![allow(clippy::assert_is_empty, reason = "readability of the assertions")]

    use super::*;
    use three_core::handle::Handle;

    /// Build a distinct `ObjectHandle` for test `i`.
    fn obj(i: u32) -> ObjectHandle {
        ObjectHandle::from_handle(Handle::new(i, 0))
    }

    #[test]
    fn object_group_new_defaults() {
        let group = AnimationObjectGroup::new();
        assert!(group.is_animation_object_group);
        assert!(!group.uuid.is_empty());
        assert_eq!(group.stats_objects_total(), 0);
        assert_eq!(group.stats_objects_in_use(), 0);
        assert_eq!(group.stats_bindings_per_object(), 0);
        assert_eq!(group.n_cached_objects(), 0);
        assert!(group.objects().is_empty());
        assert!(group.paths().is_empty());
    }

    #[test]
    fn object_group_uuids_are_unique() {
        let a = AnimationObjectGroup::new();
        let b = AnimationObjectGroup::new();
        assert_ne!(a.uuid, b.uuid);
    }

    #[test]
    fn object_group_add_remove() {
        let mut group = AnimationObjectGroup::new();
        let a = obj(1);
        let b = obj(2);
        let c = obj(3);

        group.add(&[a, b]);
        assert_eq!(group.stats_objects_total(), 2);
        assert_eq!(group.stats_objects_in_use(), 2);
        assert_eq!(group.objects(), &[a, b]);

        // adding an existing object is a no-op
        group.add(&[a]);
        assert_eq!(group.stats_objects_total(), 2);

        group.add(&[c]);
        assert_eq!(group.stats_objects_total(), 3);
        assert_eq!(group.objects(), &[a, b, c]);

        group.remove(&[b]);
        assert_eq!(group.stats_objects_total(), 3);
        assert_eq!(group.stats_objects_in_use(), 2);
        assert_eq!(group.n_cached_objects(), 1);
        // b moved into the cached region (index 2 <-> index 0)
        assert_eq!(group.objects(), &[b, a, c]);

        // re-adding b moves it back to the active region
        group.add(&[b]);
        assert_eq!(group.stats_objects_in_use(), 3);
        assert_eq!(group.n_cached_objects(), 0);
        // the swap bookkeeping reorders the objects; membership is what matters
        let mut sorted: Vec<ObjectHandle> = group.objects().to_vec();
        sorted.sort_by_key(|h| h.get().index);
        assert_eq!(sorted, vec![a, b, c]);
    }

    #[test]
    fn object_group_remove_unknown_object_is_ignored() {
        let mut group = AnimationObjectGroup::new();
        group.add(&[obj(1)]);
        group.remove(&[obj(999)]);
        assert_eq!(group.stats_objects_total(), 1);
        assert_eq!(group.stats_objects_in_use(), 1);
    }

    #[test]
    fn object_group_uncache() {
        let mut group = AnimationObjectGroup::new();
        let a = obj(1);
        let b = obj(2);
        let c = obj(3);
        group.add(&[a, b, c]);

        // uncache an active object: swap-with-last + pop
        group.uncache(&[b]);
        assert_eq!(group.stats_objects_total(), 2);
        assert_eq!(group.stats_objects_in_use(), 2);
        assert_eq!(group.n_cached_objects(), 0);
        assert!(!group.objects().contains(&b));

        // uncache a cached object: shrink the cached region
        group.remove(&[a]);
        assert_eq!(group.n_cached_objects(), 1);
        group.uncache(&[a]);
        assert_eq!(group.stats_objects_total(), 1);
        assert_eq!(group.n_cached_objects(), 0);
        assert!(!group.objects().contains(&a));

        // uncaching an unknown object is a no-op
        group.uncache(&[obj(999)]);
        assert_eq!(group.stats_objects_total(), 1);
    }

    #[test]
    fn object_group_uncache_all() {
        let mut group = AnimationObjectGroup::new();
        let a = obj(1);
        let b = obj(2);
        let c = obj(3);
        group.add(&[a, b, c]);
        group.remove(&[a, b, c]);
        assert_eq!(group.n_cached_objects(), 3);
        assert_eq!(group.stats_objects_in_use(), 0);

        group.uncache(&[a, b, c]);
        assert_eq!(group.stats_objects_total(), 0);
        assert_eq!(group.n_cached_objects(), 0);
        assert!(group.objects().is_empty());
    }

    #[test]
    fn object_group_subscribe_unsubscribe() {
        let mut group = AnimationObjectGroup::new();
        let a = obj(1);
        let b = obj(2);
        group.add(&[a, b]);

        let bindings = group.subscribe(".position");
        assert_eq!(bindings.borrow().len(), 2);
        assert_eq!(group.stats_bindings_per_object(), 1);
        assert_eq!(group.paths(), &[".position".to_string()]);

        // subscribing the same path returns the same live array
        let again = group.subscribe(".position");
        assert!(Rc::ptr_eq(&bindings, &again));

        // objects added after subscription are reflected in the live array
        let c = obj(3);
        group.add(&[c]);
        assert_eq!(bindings.borrow().len(), 3);

        // objects removed after subscription are moved, not dropped
        group.remove(&[b]);
        assert_eq!(bindings.borrow().len(), 3);

        // objects uncached after subscription are dropped from the array
        group.uncache(&[c]);
        assert_eq!(bindings.borrow().len(), 2);

        group.unsubscribe(".position");
        assert_eq!(group.stats_bindings_per_object(), 0);
        assert!(group.paths().is_empty());

        // unsubscribing an unknown path is a no-op
        group.unsubscribe(".position");
    }

    #[test]
    fn object_group_multiple_paths() {
        let mut group = AnimationObjectGroup::new();
        group.add(&[obj(1), obj(2)]);

        let position = group.subscribe(".position");
        let rotation = group.subscribe(".rotation[y]");
        assert_eq!(group.stats_bindings_per_object(), 2);
        assert_eq!(position.borrow().len(), 2);
        assert_eq!(rotation.borrow().len(), 2);

        group.unsubscribe(".position");
        assert_eq!(group.stats_bindings_per_object(), 1);
        // the surviving path still works after the swap-remove
        assert_eq!(group.subscribe(".rotation[y]").borrow().len(), 2);
    }

    #[test]
    fn object_group_with_objects() {
        let group = AnimationObjectGroup::with_objects(&[obj(1), obj(2), obj(3)]);
        assert_eq!(group.stats_objects_total(), 3);
        assert_eq!(group.stats_objects_in_use(), 3);
    }

    #[test]
    fn object_group_default_matches_new() {
        let group = AnimationObjectGroup::default();
        assert!(group.is_animation_object_group);
        assert_eq!(group.stats_objects_total(), 0);
    }

    #[test]
    fn object_group_cached_region_ordering() {
        // Exercise the full cached/active dance with several objects to make
        // sure the swap bookkeeping never loses or duplicates an entry.
        let mut group = AnimationObjectGroup::new();
        let objects: Vec<ObjectHandle> = (0..6).map(|i| obj(i + 1)).collect();
        group.add(&objects);

        group.remove(&[objects[1], objects[3]]);
        assert_eq!(group.stats_objects_in_use(), 4);
        assert_eq!(group.n_cached_objects(), 2);

        group.remove(&[objects[0]]);
        assert_eq!(group.stats_objects_in_use(), 3);
        assert_eq!(group.n_cached_objects(), 3);

        group.add(&[objects[3]]);
        assert_eq!(group.stats_objects_in_use(), 4);
        assert_eq!(group.n_cached_objects(), 2);

        // every object is still present exactly once
        let mut sorted: Vec<ObjectHandle> = group.objects().to_vec();
        sorted.sort_by_key(|h| h.get().index);
        assert_eq!(sorted, objects);
    }
}
