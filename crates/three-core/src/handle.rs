//! Generational handles, typed handle newtypes, and the dense [`Arena<T>`].
//!
//! Three.js identifies every object by a monotonically increasing integer id and
//! stores the object graph as a web of JavaScript references. `three-rs` replaces
//! that with a **structure-of-arrays arena** addressed by generational handles:
//!
//! * [`Handle`] is a `{ index, generation }` pair. `index` is a direct index into
//!   the contiguous SoA hot arrays (`world_matrices`, `bounding_spheres`,
//!   `dirty`, `visible`), so the renderer never chases a pointer.
//! * `generation` is bumped every time a dense index is recycled, which makes
//!   stale handles compare unequal to the new occupant of the same slot (the
//!   ABA problem is impossible in practice).
//! * [`Arena<T>`] owns the slots and a free list. `remove` pushes the dense
//!   index onto the free list; the next `insert` pops it and bumps the
//!   generation. Dense indices are therefore stable for the lifetime of the
//!   slot, which is exactly what the SoA arrays need.
//!
//! Typed handles (`ObjectHandle`, `MeshHandle`, ...) are `#[repr(transparent)]`
//! newtypes around [`Handle`]. They never appear as raw `Handle` values in user
//! code, so a geometry handle cannot accidentally be used to index the object
//! arena.
//!
//! ```ignore
//! let mut arena: Arena<u32> = Arena::new();
//! let h = arena.insert_handle(7);          // Handle { index: 0, generation: 0 }
//! assert_eq!(arena.get_handle(h), Some(&7));
//! arena.remove(h.index);
//! let h2 = arena.insert_handle(9);         // same index, generation 1
//! assert_ne!(h, h2);
//! assert!(arena.get_handle(h).is_none());  // the stale handle is dead
//! ```

use std::fmt;

/// A dense, generational index into an [`Arena<T>`].
///
/// `index` is the SoA array index; `generation` prevents ABA reuse.
///
/// The layout is `#[repr(C)]` (two `u32`s) so a handle can be stored in a
/// contiguous buffer without padding surprises.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
#[repr(C)]
pub struct Handle {
    /// Dense index into the arena's slot vector.
    pub index: u32,
    /// Generation counter, incremented every time `index` is recycled.
    pub generation: u32,
}

impl Handle {
    /// The null handle: `index == u32::MAX`, `generation == 0`.
    ///
    /// `u32::MAX` is reserved and can never be handed out by [`Arena::insert`],
    /// so a null handle is always invalid.
    pub const NULL: Handle = Handle {
        index: u32::MAX,
        generation: 0,
    };

    /// Creates a new handle from a dense `index` and `generation`.
    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Returns the dense index as a `usize`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Returns `true` if this is [`Handle::NULL`].
    #[inline]
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.index == u32::MAX && self.generation == 0
    }
}

impl fmt::Display for Handle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_null() {
            f.write_str("Handle(NULL)")
        } else {
            write!(
                f,
                "Handle(index={}, generation={})",
                self.index, self.generation
            )
        }
    }
}

/// Generates a `#[repr(transparent)]` typed handle newtype around [`Handle`].
///
/// Each generated type exposes `new`, `get`, `from_handle`, `is_null`, `index`,
/// `generation`, a `NULL` constant, and `From` conversions in both directions.
macro_rules! typed_handle {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
        #[repr(transparent)]
        pub struct $name(pub Handle);

        impl $name {
            /// The null handle.
            pub const NULL: Self = Self(Handle::NULL);

            /// Creates a typed handle from a raw [`Handle`].
            #[inline]
            #[must_use]
            pub const fn new(handle: Handle) -> Self {
                Self(handle)
            }

            /// Returns the underlying raw [`Handle`].
            #[inline]
            #[must_use]
            pub const fn get(self) -> Handle {
                self.0
            }

            /// Creates a typed handle from a raw [`Handle`].
            #[inline]
            #[must_use]
            pub const fn from_handle(handle: Handle) -> Self {
                Self(handle)
            }

            /// Returns `true` if this is the null handle.
            #[inline]
            #[must_use]
            pub const fn is_null(self) -> bool {
                self.0.is_null()
            }

            /// Returns the dense SoA index.
            #[inline]
            #[must_use]
            pub const fn index(self) -> usize {
                self.0.index()
            }

            /// Returns the generation counter.
            #[inline]
            #[must_use]
            pub const fn generation(self) -> u32 {
                self.0.generation
            }
        }

        impl From<Handle> for $name {
            fn from(handle: Handle) -> Self {
                Self(handle)
            }
        }

        impl From<$name> for Handle {
            fn from(handle: $name) -> Self {
                handle.0
            }
        }
    };
}

typed_handle!(
    ObjectHandle,
    "A handle to an `Object3D` stored in `World::objects`."
);
typed_handle!(
    MeshHandle,
    "A handle to a `Mesh` stored in `World::meshes`."
);
typed_handle!(
    CameraHandle,
    "A handle to a `Camera` stored in `World::cameras`."
);
typed_handle!(
    LightHandle,
    "A handle to a `Light` stored in `World::lights`."
);
typed_handle!(
    GeometryHandle,
    "A handle to a type-erased geometry resource stored in `World::geometries`."
);
typed_handle!(
    MaterialHandle,
    "A handle to a type-erased material resource stored in `World::materials`."
);
typed_handle!(
    TextureHandle,
    "A handle to a type-erased texture resource stored in `World::textures`."
);
typed_handle!(
    SkeletonHandle,
    "A handle to a skeleton stored in the animation crate."
);

/// A [`MeshHandle`] implicitly converts to an [`ObjectHandle`] so that
/// `scene.add(mesh)` works without an explicit conversion.
impl From<MeshHandle> for ObjectHandle {
    fn from(handle: MeshHandle) -> Self {
        ObjectHandle(handle.0)
    }
}

/// A [`CameraHandle`] implicitly converts to an [`ObjectHandle`].
impl From<CameraHandle> for ObjectHandle {
    fn from(handle: CameraHandle) -> Self {
        ObjectHandle(handle.0)
    }
}

/// A [`LightHandle`] implicitly converts to an [`ObjectHandle`].
impl From<LightHandle> for ObjectHandle {
    fn from(handle: LightHandle) -> Self {
        ObjectHandle(handle.0)
    }
}

/// A single arena slot: an optional value plus the generation of the dense
/// index it occupies.
struct Slot<T> {
    value: Option<T>,
    generation: u32,
}

/// A dense, generational arena with a free list.
///
/// `Arena<T>` is the storage primitive behind [`World`](crate::World). Values
/// are stored inline in a `Vec<Slot<T>>`; removal pushes the dense index onto a
/// free list and the next insertion pops it, bumping the generation. This keeps
/// dense indices stable (so SoA arrays stay valid) while still preventing
/// stale-handle aliasing.
///
/// `Arena::get` / `Arena::get_mut` take a raw dense index and are unchecked
/// against generations; `Arena::get_handle` / `Arena::get_mut_handle` /
/// `Arena::remove_handle` validate the generation and are the safe entry points
/// for typed handles.
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    len: usize,
}

impl<T> Arena<T> {
    /// Creates an empty arena.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
        }
    }

    /// Creates an empty arena with room for at least `cap` slots.
    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free: Vec::new(),
            len: 0,
        }
    }

    /// Inserts `value` and returns the reused or freshly allocated dense index.
    ///
    /// Indices are recycled LIFO from the free list, so the returned index is
    /// stable for as long as the slot stays occupied.
    pub fn insert(&mut self, value: T) -> u32 {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.generation = slot.generation.wrapping_add(1);
            slot.value = Some(value);
            self.len += 1;
            index
        } else {
            let index = u32::try_from(self.slots.len())
                .expect("Arena dense index space exhausted (u32::MAX slots)");
            self.slots.push(Slot {
                value: Some(value),
                generation: 0,
            });
            self.len += 1;
            index
        }
    }

    /// Inserts `value` and returns a generational [`Handle`] for it.
    ///
    /// This is the preferred insertion path for typed handles: the returned
    /// handle carries both the dense index and the current generation.
    #[inline]
    #[must_use]
    pub fn insert_handle(&mut self, value: T) -> Handle {
        let index = self.insert(value);
        let generation = self.slots[index as usize].generation;
        Handle::new(index, generation)
    }

    /// Removes the value at dense `index`, returning it if the slot was occupied.
    ///
    /// The dense index is pushed onto the free list; the generation is bumped
    /// by the next insertion into the slot.
    pub fn remove(&mut self, index: u32) -> Option<T> {
        let slot = self.slots.get_mut(index as usize)?;
        let value = slot.value.take()?;
        self.len -= 1;
        self.free.push(index);
        Some(value)
    }

    /// Removes the value addressed by `handle`, validating the generation.
    ///
    /// Returns `None` if the handle is null, out of range, or stale.
    pub fn remove_handle(&mut self, handle: Handle) -> Option<T> {
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation != handle.generation || slot.value.is_none() {
            return None;
        }
        self.remove(handle.index)
    }

    /// Returns a shared reference to the value at dense `index`.
    #[inline]
    #[must_use]
    pub fn get(&self, index: u32) -> Option<&T> {
        self.slots.get(index as usize)?.value.as_ref()
    }

    /// Returns an exclusive reference to the value at dense `index`.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, index: u32) -> Option<&mut T> {
        self.slots.get_mut(index as usize)?.value.as_mut()
    }

    /// Returns a shared reference to the value addressed by `handle`,
    /// validating the generation.
    #[inline]
    #[must_use]
    pub fn get_handle(&self, handle: Handle) -> Option<&T> {
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_ref()
    }

    /// Returns an exclusive reference to the value addressed by `handle`,
    /// validating the generation.
    #[inline]
    #[must_use]
    pub fn get_mut_handle(&mut self, handle: Handle) -> Option<&mut T> {
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_mut()
    }

    /// Returns `true` if the dense `index` is currently occupied.
    #[inline]
    #[must_use]
    pub fn contains(&self, index: u32) -> bool {
        self.slots
            .get(index as usize)
            .is_some_and(|slot| slot.value.is_some())
    }

    /// Returns `true` if `handle` addresses a live value (index + generation).
    #[inline]
    #[must_use]
    pub fn contains_handle(&self, handle: Handle) -> bool {
        self.get_handle(handle).is_some()
    }

    /// Returns the current generation of dense `index`, if the slot exists.
    #[inline]
    #[must_use]
    pub fn generation(&self, index: u32) -> Option<u32> {
        self.slots.get(index as usize).map(|slot| slot.generation)
    }

    /// Returns the number of live (occupied) values.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no values are live.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of dense slots ever handed out (occupied or free).
    ///
    /// This is the length the SoA hot arrays must have so that every dense
    /// index is addressable.
    #[inline]
    #[must_use]
    pub fn slots_len(&self) -> usize {
        self.slots.len()
    }

    /// Returns the allocated capacity of the underlying slot vector.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Iterates over live `(dense index, value)` pairs in dense-index order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| slot.value.as_ref().map(|value| (index as u32, value)))
    }

    /// Iterates mutably over live `(dense index, value)` pairs in dense-index
    /// order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u32, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(index, slot)| slot.value.as_mut().map(|value| (index as u32, value)))
    }

    /// Drops every value and recycles all dense indices.
    ///
    /// Generations are *not* reset: the next insertion into a slot bumps the
    /// generation, so handles issued before `clear` stay invalid.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.value = None;
        }
        self.free.clear();
        self.free.reserve(self.slots.len());
        for index in (0..self.slots.len()).rev() {
            self.free
                .push(u32::try_from(index).expect("Arena dense index space exhausted"));
        }
        self.len = 0;
    }

    /// Reserves capacity for at least `additional` more slots.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.slots.reserve(additional);
    }
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> fmt::Debug for Arena<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("len", &self.len)
            .field("slots_len", &self.slots.len())
            .field("free_len", &self.free.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_generation_wraparound() {
        // A handle at the maximum generation is valid and distinct.
        let max_generation = Handle::new(7, u32::MAX);
        assert_eq!(max_generation.generation, u32::MAX);
        assert!(!max_generation.is_null());

        // Wrapping increment produces generation 0: the ABA window.
        assert_eq!(max_generation.generation.wrapping_add(1), 0);

        // Same dense index, different generation => different handles.
        let young = Handle::new(7, 0);
        assert_ne!(young, max_generation);
        assert!(young < max_generation);
        assert_eq!(young.index(), max_generation.index());

        // An arena whose slot sits at u32::MAX wraps to generation 0 on reuse.
        let mut arena: Arena<u32> = Arena::new();
        let index = arena.insert(1);
        let _ = arena.remove(index);
        arena.slots[index as usize].generation = u32::MAX;
        let reused = arena.insert_handle(2);
        assert_eq!(reused.index, index);
        assert_eq!(reused.generation, 0);
        // The stale maximum-generation handle is now dead.
        assert!(arena.get_handle(Handle::new(index, u32::MAX)).is_none());
        assert_eq!(arena.get_handle(reused), Some(&2));
    }

    #[test]
    fn handle_null_is_sentinel() {
        assert_eq!(Handle::NULL.index, u32::MAX);
        assert_eq!(Handle::NULL.generation, 0);
        assert!(Handle::NULL.is_null());
        assert_eq!(Handle::NULL.index(), u32::MAX as usize);

        // Index u32::MAX with a non-zero generation is *not* null.
        assert!(!Handle::new(u32::MAX, 1).is_null());
        assert!(!Handle::new(0, 0).is_null());

        // Default is the zero handle, not the null sentinel.
        assert_ne!(Handle::default(), Handle::NULL);
        assert_eq!(Handle::default(), Handle::new(0, 0));

        // Typed handles expose the same sentinel.
        assert!(ObjectHandle::NULL.is_null());
        assert!(MeshHandle::from_handle(Handle::NULL).is_null());
        assert!(CameraHandle::NULL.is_null());
        assert!(LightHandle::NULL.is_null());
        assert!(GeometryHandle::NULL.is_null());
        assert!(MaterialHandle::NULL.is_null());
        assert!(TextureHandle::NULL.is_null());
        assert!(SkeletonHandle::NULL.is_null());
        assert!(!ObjectHandle::from_handle(Handle::new(0, 0)).is_null());

        // Round-trips through the raw handle.
        let raw = Handle::new(5, 6);
        assert_eq!(ObjectHandle::from_handle(raw).get(), raw);
        assert_eq!(Handle::from(ObjectHandle::from_handle(raw)), raw);
        assert_eq!(ObjectHandle::from_handle(raw).index(), 5);
        assert_eq!(ObjectHandle::from_handle(raw).generation(), 6);

        // Display.
        assert_eq!(Handle::NULL.to_string(), "Handle(NULL)");
        assert_eq!(
            Handle::new(1, 2).to_string(),
            "Handle(index=1, generation=2)"
        );
    }

    #[test]
    fn handle_repr_c_layout() {
        // Two u32s, no padding: the handle is 8 bytes with 4-byte alignment.
        assert_eq!(std::mem::size_of::<Handle>(), 8);
        assert_eq!(std::mem::align_of::<Handle>(), 4);
        assert_eq!(std::mem::size_of::<ObjectHandle>(), 8);
        assert_eq!(std::mem::size_of::<MeshHandle>(), 8);
        assert_eq!(std::mem::size_of::<GeometryHandle>(), 8);
        // Copy + Eq + Hash are required by the arena hot path.
        fn assert_copy<T: Copy>() {}
        assert_copy::<Handle>();
        assert_copy::<ObjectHandle>();
    }

    #[test]
    fn handle_typed_conversions() {
        // The ergonomic Scene::add conversions.
        let mesh = MeshHandle::from_handle(Handle::new(3, 4));
        let object: ObjectHandle = mesh.into();
        assert_eq!(object.get(), Handle::new(3, 4));

        let camera = CameraHandle::from_handle(Handle::new(1, 0));
        let object: ObjectHandle = camera.into();
        assert_eq!(object.get(), Handle::new(1, 0));

        let light = LightHandle::from_handle(Handle::new(2, 9));
        let object: ObjectHandle = light.into();
        assert_eq!(object.get(), Handle::new(2, 9));

        // Every typed handle converts to and from Handle.
        let geometry = GeometryHandle::from(Handle::new(8, 1));
        let raw: Handle = geometry.into();
        assert_eq!(raw, Handle::new(8, 1));
    }

    #[test]
    fn arena_insert_remove_get() {
        let mut arena: Arena<String> = Arena::new();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.slots_len(), 0);

        let a = arena.insert("a".to_string());
        let b = arena.insert("b".to_string());
        let c = arena.insert("c".to_string());
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(arena.len(), 3);
        assert_eq!(arena.slots_len(), 3);
        assert!(!arena.is_empty());

        assert_eq!(arena.get(a).map(String::as_str), Some("a"));
        assert_eq!(arena.get(b).map(String::as_str), Some("b"));
        assert_eq!(arena.get(c).map(String::as_str), Some("c"));
        assert_eq!(arena.get_mut(b).map(|value| value.as_str()), Some("b"));
        assert!(arena.get(3).is_none());
        assert!(arena.get(u32::MAX).is_none());

        assert_eq!(arena.remove(b), Some("b".to_string()));
        assert_eq!(arena.len(), 2);
        assert!(!arena.contains(b));
        assert!(arena.get(b).is_none());
        assert!(arena.get_mut(b).is_none());
        // Removing a dead slot again is a no-op.
        assert_eq!(arena.remove(b), None);
        assert_eq!(arena.remove(u32::MAX), None);

        // The value is recycled LIFO.
        let d = arena.insert("d".to_string());
        assert_eq!(d, b);
        assert_eq!(arena.get(d).map(String::as_str), Some("d"));
    }

    #[test]
    fn arena_generation_reuse() {
        let mut arena: Arena<u32> = Arena::new();
        let first = arena.insert_handle(10);
        let second = arena.insert_handle(20);
        assert_eq!(first, Handle::new(0, 0));
        assert_eq!(second, Handle::new(1, 0));
        assert_eq!(arena.generation(0), Some(0));

        assert_eq!(arena.remove(0), Some(10));
        // Stale handles are invalid immediately after removal.
        assert!(arena.get_handle(first).is_none());
        assert!(arena.get_mut_handle(first).is_none());
        assert!(arena.remove_handle(first).is_none());
        assert!(!arena.contains_handle(first));

        // Reinsertion reuses the dense index with a bumped generation.
        let reused = arena.insert_handle(30);
        assert_eq!(reused, Handle::new(0, 1));
        assert_eq!(arena.get_handle(reused), Some(&30));
        assert!(arena.get_handle(first).is_none());
        assert_eq!(arena.generation(0), Some(1));

        // Generation-validated removal.
        assert_eq!(arena.remove_handle(second), Some(20));
        assert_eq!(arena.remove_handle(reused), Some(30));
        assert!(arena.is_empty());
        assert_eq!(arena.slots_len(), 2);
    }

    #[test]
    fn arena_iter() {
        let mut arena: Arena<u32> = Arena::new();
        for value in 0..5 {
            let _ = arena.insert(value);
        }
        let _ = arena.remove(1);
        let _ = arena.remove(3);
        let _ = arena.insert(50); // reuses index 3
        let _ = arena.insert(60); // reuses index 1

        let pairs: Vec<(u32, u32)> = arena.iter().map(|(index, value)| (index, *value)).collect();
        assert_eq!(pairs, vec![(0, 0), (1, 60), (2, 2), (3, 50), (4, 4)]);
        assert_eq!(arena.iter().count(), 5);
    }

    #[test]
    fn arena_iter_mut() {
        let mut arena: Arena<u32> = Arena::new();
        let _ = arena.insert(1);
        let _ = arena.insert(2);
        let _ = arena.insert(3);
        let _ = arena.remove(1);
        let _ = arena.insert(4); // reuses index 1

        let mut sum = 0;
        for (index, value) in arena.iter_mut() {
            sum += *value;
            if index == 1 {
                *value = 40;
            }
        }
        assert_eq!(sum, 8);
        assert_eq!(arena.get(1), Some(&40));
        assert_eq!(arena.iter_mut().count(), 3);
    }

    #[test]
    fn arena_clear_reserve() {
        let mut arena: Arena<u32> = Arena::with_capacity(4);
        assert_eq!(arena.capacity(), 4);
        for value in 0..4 {
            let _ = arena.insert(value);
        }
        arena.reserve(8);
        assert!(arena.capacity() >= 12);

        let stale = arena.insert_handle(99);
        assert_eq!(stale, Handle::new(4, 0));
        arena.clear();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.slots_len(), 5);
        assert!(arena.get_handle(stale).is_none());
        assert!(arena.get(0).is_none());

        // All dense indices are recycled; the lowest is reused first.
        let fresh = arena.insert_handle(7);
        assert_eq!(fresh.index, 0);
        assert_eq!(fresh.generation, 1);
        assert_eq!(arena.get_handle(fresh), Some(&7));
        assert!(arena.get_handle(stale).is_none());
    }

    #[test]
    fn arena_get_handle_validation() {
        let mut arena: Arena<u32> = Arena::new();
        let handle = arena.insert_handle(1);

        assert!(arena.get_handle(Handle::NULL).is_none());
        assert!(arena.get_handle(Handle::new(u32::MAX, 0)).is_none());
        assert!(arena.get_handle(Handle::new(0, 1)).is_none());
        assert!(arena.get_handle(Handle::new(1, 0)).is_none());
        assert!(arena.get_handle(handle).is_some());

        // Null handles are never contained.
        assert!(!arena.contains_handle(Handle::NULL));
        assert!(arena.contains_handle(handle));
    }

    #[test]
    fn arena_default_and_debug() {
        let arena: Arena<u32> = Arena::default();
        assert!(arena.is_empty());
        assert_eq!(arena.slots_len(), 0);
        let debug = format!("{arena:?}");
        assert!(debug.contains("Arena"));
        assert!(debug.contains("len"));
    }
}
