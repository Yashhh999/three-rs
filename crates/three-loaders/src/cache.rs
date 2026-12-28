//! Process-wide asset cache — a 1:1 Rust port of Three.js r188's
//! [`Cache.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/Cache.js).
//!
//! # Purpose
//!
//! `Cache` is a simple key/value store used internally by [`FileLoader`],
//! [`ImageLoader`] and `ImageBitmapLoader`. Keys are resolved URLs prefixed
//! with the loader type (`file:`, `image:` or `image-bitmap:`). Blob URLs are
//! never cached.
//!
//! Caching is **disabled by default**, exactly like upstream
//! (`THREE.Cache.enabled = false`). Enable it once per process with
//! [`set_global_enabled`], or lock [`global`] and call
//! [`Cache::set_enabled`] directly:
//!
//! ```rust
//! use three_loaders::cache::{global_add, global_get, set_global_enabled};
//!
//! set_global_enabled(true);
//! global_add("file:example.bin", vec![1, 2, 3]);
//! assert_eq!(global_get("file:example.bin"), Some(vec![1, 2, 3]));
//! set_global_enabled(false);
//! ```
//!
//! # Rust-specific design decisions
//!
//! * Upstream stores arbitrary JavaScript objects (`Object<string, Object>`);
//!   the frozen contract narrows the value type to `Vec<u8>` (raw response
//!   bytes), so the cache is a `HashMap<Url, Vec<u8>>`.
//! * Upstream has no capacity limit. The contract adds a **maximum number of
//!   entries** ([`Cache::max_entries`], default [`DEFAULT_MAX_ENTRIES`]) with
//!   FIFO eviction: when an insert would exceed the limit the oldest entry is
//!   dropped. Re-inserting an existing key keeps its original position.
//! * The global singleton is a `OnceLock<Mutex<Cache>>`. A `Mutex` is required
//!   because the cache is process-global mutable state (the "no
//!   `Arc<Mutex<T>>`" rule is scoped to the scene graph). Poisoned locks are
//!   recovered with `IntoInnerError::into_inner` so a panicking loader cannot
//!   permanently wedge the cache.
//!
//! [`FileLoader`]: crate::FileLoader
//! [`ImageLoader`]: crate::ImageLoader

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Default maximum number of entries kept in a [`Cache`].
///
/// Upstream has no limit; this value is the contract-mandated capacity bound.

pub const DEFAULT_MAX_ENTRIES: usize = 1024;

/// A simple caching system used internally by the loaders.
///
/// Mirrors the upstream `Cache` object: [`Cache::enabled`] gates every
/// [`Cache::add`] / [`Cache::get`] call, [`Cache::remove`] and
/// [`Cache::clear`] always operate on the underlying map, and keys whose URL
/// uses the `blob:` scheme are never stored.
///
/// ```rust
/// use three_loaders::cache::Cache;
///
/// let mut cache = Cache::new();
/// assert!(!cache.enabled());
///
/// cache.set_enabled(true);
/// cache.add("file:mesh.gltf", vec![1, 2, 3]);
/// assert_eq!(cache.get("file:mesh.gltf"), Some(&[1, 2, 3][..]));
/// ```
#[derive(Debug, Clone, PartialEq)]

pub struct Cache {
    /// Whether caching is enabled (upstream `Cache.enabled`, default `false`).
    enabled: bool,
    /// Maximum number of entries; inserting beyond it evicts the oldest key.
    max_entries: usize,
    /// The URL -> response-bytes map (upstream `Cache.files`).
    files: HashMap<String, Vec<u8>>,
    /// FIFO insertion order used for eviction. Contains no duplicates and no
    /// stale keys (both [`Cache::add`] and [`Cache::remove`] keep it in sync).
    order: VecDeque<String>,
}

impl Default for Cache {
    /// Returns a disabled, empty cache with [`DEFAULT_MAX_ENTRIES`] capacity.

    fn default() -> Self {

        Self {
            enabled: false,
            max_entries: DEFAULT_MAX_ENTRIES,
            files: HashMap::new(),
            order: VecDeque::new(),
        }
    }
}

impl Cache {
    /// Creates a disabled, empty cache with [`DEFAULT_MAX_ENTRIES`] capacity.
    ///
    /// Upstream `const Cache = { enabled: false, files: {} }`.
    #[must_use]

    pub fn new() -> Self {

        Self::default()
    }

    /// Creates a disabled, empty cache with a custom `max_entries` capacity.
    #[must_use]

    pub fn with_max_entries(max_entries: usize) -> Self {

        Self {
            max_entries,
            ..Self::default()
        }
    }

    /// Returns `true` when caching is enabled.
    #[must_use]

    pub fn enabled(&self) -> bool {

        self.enabled
    }

    /// Enables or disables caching.
    ///
    /// Disabling does not clear existing entries; it only makes [`Cache::add`]
    /// and [`Cache::get`] no-ops, exactly like upstream.

    pub fn set_enabled(&mut self, enabled: bool) {

        self.enabled = enabled;
    }

    /// Returns the maximum number of entries before FIFO eviction kicks in.
    #[must_use]

    pub fn max_entries(&self) -> usize {

        self.max_entries
    }

    /// Sets the maximum number of entries, evicting the oldest entries first
    /// when the cache is currently over capacity.

    pub fn set_max_entries(&mut self, max_entries: usize) {

        self.max_entries = max_entries;

        self.evict_oldest();
    }

    /// Adds `data` under `key`, overwriting any previous value.
    ///
    /// Returns the previous value, if any. Does nothing (and returns `None`)
    /// when the cache is disabled or when `key` is a blob URL, matching
    /// upstream `Cache.add`.

    pub fn add(&mut self, key: &str, data: Vec<u8>) -> Option<Vec<u8>> {

        if !self.enabled || is_blob_url(key) {

            return None;
        }

        let previous = self.files.insert(key.to_string(), data);

        if previous.is_none() {

            self.order.push_back(key.to_string());
        }

        self.evict_oldest();

        previous
    }

    /// Returns the cached bytes for `key`, or `None` when the cache is
    /// disabled, the key is a blob URL, or the key is absent.
    #[must_use]

    pub fn get(&self, key: &str) -> Option<&[u8]> {

        if !self.enabled || is_blob_url(key) {

            return None;
        }

        self.files.get(key).map(Vec::as_slice)
    }

    /// Returns an owned copy of the cached bytes for `key`.
    ///
    /// Convenience wrapper around [`Cache::get`] that releases the borrow.
    #[must_use]

    pub fn get_owned(&self, key: &str) -> Option<Vec<u8>> {

        self.get(key).map(<[u8]>::to_vec)
    }

    /// Removes `key` from the cache, returning the evicted value.
    ///
    /// Unlike [`Cache::add`] / [`Cache::get`], this always operates on the
    /// underlying map (upstream `Cache.remove` has no `enabled` / blob check).

    pub fn remove(&mut self, key: &str) -> Option<Vec<u8>> {

        if let Some(index) = self.order.iter().position(|candidate| candidate == key) {

            self.order.remove(index);
        }

        self.files.remove(key)
    }

    /// Removes every entry from the cache.
    ///
    /// Upstream `Cache.clear` reassigns `files = {}`; the `enabled` flag and
    /// the capacity are preserved.

    pub fn clear(&mut self) {

        self.files.clear();

        self.order.clear();
    }

    /// Returns the number of cached entries.
    #[must_use]

    pub fn len(&self) -> usize {

        self.files.len()
    }

    /// Returns `true` when the cache holds no entries.
    #[must_use]

    pub fn is_empty(&self) -> bool {

        self.files.is_empty()
    }

    /// Returns `true` when `key` is present in the cache.
    ///
    /// Like [`Cache::get`], this respects the `enabled` flag and blob URLs.
    #[must_use]

    pub fn contains_key(&self, key: &str) -> bool {

        self.get(key).is_some()
    }

    /// Iterates over the cached keys.
    ///
    /// The iteration order is unspecified (it is the `HashMap` order). This
    /// reads the raw map, so it is not gated by [`Cache::enabled`].

    pub fn keys(&self) -> impl Iterator<Item = &String> {

        self.files.keys()
    }

    /// Evicts the oldest entries until the cache fits within `max_entries`.

    fn evict_oldest(&mut self) {

        while self.files.len() > self.max_entries {

            let Some(key) = self.order.pop_front() else {

                break;
            };

            self.files.remove(&key);
        }
    }
}

/// Returns `true` when `key` refers to a `blob:` URL.
///
/// Upstream `isBlobURL` strips the loader-type prefix (`key.slice(key.indexOf(':') + 1)`)
/// and then parses the remainder with `new URL(...)`, returning `true` when the
/// protocol is `blob:`. Invalid URLs yield `false`. The Rust port approximates
/// the URL parse with a case-insensitive `blob:` prefix check on the remainder,
/// which is equivalent for every well-formed key.

fn is_blob_url(key: &str) -> bool {

    let Some(colon) = key.find(':') else {

        return false;
    };

    let remainder = key.as_bytes();

    let remainder = &remainder[colon + 1..];

    remainder.len() >= 5 && remainder[..5].eq_ignore_ascii_case(b"blob:")
}

static GLOBAL_CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

/// Returns the process-wide cache singleton (upstream `const Cache = {...}`).
///
/// The singleton is created lazily on first use. Lock the returned `Mutex` to
/// inspect or mutate it:
///
/// ```rust
/// use three_loaders::cache::global;
///
/// let guard = global().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
/// assert!(!guard.enabled());
/// ```
#[must_use]

pub fn global() -> &'static Mutex<Cache> {

    GLOBAL_CACHE.get_or_init(|| Mutex::new(Cache::new()))
}

/// Locks the global cache, recovering from a poisoned lock.

fn lock_global() -> std::sync::MutexGuard<'static, Cache> {

    global()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Returns whether the global cache is enabled.
#[must_use]

pub fn global_enabled() -> bool {

    lock_global().enabled()
}

/// Enables or disables the global cache.

pub fn set_global_enabled(enabled: bool) {

    lock_global().set_enabled(enabled);
}

/// Adds `data` under `key` in the global cache.

pub fn global_add(key: &str, data: Vec<u8>) -> Option<Vec<u8>> {

    lock_global().add(key, data)
}

/// Returns an owned copy of the global cache entry for `key`.
#[must_use]

pub fn global_get(key: &str) -> Option<Vec<u8>> {

    lock_global().get_owned(key)
}

/// Removes `key` from the global cache.

pub fn global_remove(key: &str) -> Option<Vec<u8>> {

    lock_global().remove(key)
}

/// Clears the global cache.

pub fn global_clear() {

    lock_global().clear();
}

/// Returns the number of entries in the global cache.
#[must_use]

pub fn global_len() -> usize {

    lock_global().len()
}

#[cfg(test)]

pub(crate) mod test_utils {

    use std::sync::Mutex;

    /// Serializes every test that touches the process-wide cache.
    ///
    /// The cache is process-global, so tests in different modules must share
    /// one lock; otherwise a `global_clear()` in one module can race with a
    /// `global_add()` in another.

    pub static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());
}

#[cfg(test)]

mod tests {

    use super::*;
    use crate::cache::test_utils::GLOBAL_TEST_LOCK;

    fn lock_global_test() -> std::sync::MutexGuard<'static, ()> {

        GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]

    fn cache_new_defaults() {

        let cache = Cache::new();

        assert!(!cache.enabled());

        assert_eq!(cache.max_entries(), DEFAULT_MAX_ENTRIES);

        assert!(cache.is_empty());

        assert_eq!(cache.len(), 0);

        assert_eq!(cache, Cache::default());
    }

    #[test]

    fn cache_with_max_entries() {

        let cache = Cache::with_max_entries(7);

        assert_eq!(cache.max_entries(), 7);

        assert!(!cache.enabled());
    }

    #[test]

    fn cache_add_get_remove_clear() {

        let mut cache = Cache::new();

        cache.set_enabled(true);

        assert_eq!(cache.add("file:a.bin", vec![1, 2, 3]), None);

        assert_eq!(cache.get("file:a.bin"), Some(&[1, 2, 3][..]));

        assert_eq!(cache.get_owned("file:a.bin"), Some(vec![1, 2, 3]));

        assert!(cache.contains_key("file:a.bin"));

        assert_eq!(cache.len(), 1);

        // Overwriting returns the previous value.
        assert_eq!(cache.add("file:a.bin", vec![9]), Some(vec![1, 2, 3]));

        assert_eq!(cache.get("file:a.bin"), Some(&[9][..]));

        assert_eq!(cache.len(), 1);

        assert_eq!(cache.remove("file:a.bin"), Some(vec![9]));

        assert_eq!(cache.remove("file:a.bin"), None);

        assert!(cache.is_empty());

        cache.add("file:b.bin", vec![4]);

        cache.add("file:c.bin", vec![5]);

        cache.clear();

        assert!(cache.is_empty());

        assert_eq!(cache.keys().count(), 0);
    }

    #[test]

    fn cache_disabled_is_a_noop() {

        let mut cache = Cache::new();

        assert_eq!(cache.add("file:a.bin", vec![1]), None);

        assert_eq!(cache.get("file:a.bin"), None);

        assert!(!cache.contains_key("file:a.bin"));

        // `remove` / `clear` are not gated by `enabled` (upstream parity).
        cache.files.insert("file:a.bin".to_string(), vec![1]);

        assert_eq!(cache.remove("file:a.bin"), Some(vec![1]));
    }

    #[test]

    fn cache_blob_urls_are_never_cached() {

        let mut cache = Cache::new();

        cache.set_enabled(true);

        assert_eq!(
            cache.add("image:blob:http://example.com/a.png", vec![1]),
            None
        );

        assert_eq!(cache.add("file:blob:xyz", vec![2]), None);

        assert_eq!(cache.get("image:blob:http://example.com/a.png"), None);

        assert!(cache.is_empty());

        // Non-blob keys still work.
        cache.add("image:http://example.com/a.png", vec![3]);

        assert_eq!(cache.get("image:http://example.com/a.png"), Some(&[3][..]));
    }

    #[test]

    fn cache_is_blob_url_edge_cases() {

        assert!(is_blob_url("image:blob:xyz"));

        assert!(is_blob_url("file:BLOB:xyz"));

        assert!(is_blob_url("file:blob:"));

        assert!(!is_blob_url("file:http://example.com/x"));

        assert!(!is_blob_url("file:relative/path"));

        assert!(!is_blob_url("no-colon-at-all"));

        assert!(!is_blob_url("file:blob"));
    }

    #[test]

    fn cache_fifo_eviction() {

        let mut cache = Cache::with_max_entries(2);

        cache.set_enabled(true);

        cache.add("file:a", vec![1]);

        cache.add("file:b", vec![2]);

        cache.add("file:c", vec![3]); // evicts `file:a`

        assert_eq!(cache.get("file:a"), None);

        assert_eq!(cache.get("file:b"), Some(&[2][..]));

        assert_eq!(cache.get("file:c"), Some(&[3][..]));

        assert_eq!(cache.len(), 2);

        // Re-inserting an existing key keeps its original position (FIFO).
        cache.add("file:b", vec![20]);

        cache.add("file:d", vec![4]); // evicts `file:b`
        assert_eq!(cache.get("file:b"), None);

        assert_eq!(cache.get("file:c"), Some(&[3][..]));

        assert_eq!(cache.get("file:d"), Some(&[4][..]));
    }

    #[test]

    fn cache_zero_capacity_evicts_everything() {

        let mut cache = Cache::with_max_entries(0);

        cache.set_enabled(true);

        cache.add("file:a", vec![1]);

        assert!(cache.is_empty());

        assert_eq!(cache.get("file:a"), None);
    }

    #[test]

    fn cache_set_max_entries_evicts() {

        let mut cache = Cache::new();

        cache.set_enabled(true);

        cache.add("file:a", vec![1]);

        cache.add("file:b", vec![2]);

        cache.add("file:c", vec![3]);

        assert_eq!(cache.len(), 3);

        cache.set_max_entries(1);

        assert_eq!(cache.len(), 1);

        assert_eq!(cache.get("file:c"), Some(&[3][..]));
    }

    #[test]

    fn cache_remove_keeps_order_in_sync() {

        let mut cache = Cache::with_max_entries(2);

        cache.set_enabled(true);

        cache.add("file:a", vec![1]);

        cache.add("file:b", vec![2]);

        cache.remove("file:a");

        cache.add("file:c", vec![3]);

        // `file:a` was removed from the order queue, so `file:b` is the oldest.
        cache.add("file:d", vec![4]);

        assert_eq!(cache.get("file:b"), None);

        assert_eq!(cache.get("file:c"), Some(&[3][..]));

        assert_eq!(cache.get("file:d"), Some(&[4][..]));
    }

    #[test]

    fn cache_global_round_trip() {

        let _guard = lock_global_test();

        let key = "file:three-loaders-cache-global-round-trip.bin";

        set_global_enabled(true);

        global_clear();

        assert_eq!(global_add(key, vec![7, 8]), None);

        assert_eq!(global_get(key), Some(vec![7, 8]));

        assert_eq!(global_remove(key), Some(vec![7, 8]));

        assert_eq!(global_get(key), None);

        set_global_enabled(false);

        global_clear();
    }

    #[test]

    fn cache_global_disabled_by_default_after_clear() {

        let _guard = lock_global_test();

        let key = "file:three-loaders-cache-global-disabled.bin";

        set_global_enabled(false);

        global_clear();

        assert_eq!(global_add(key, vec![1]), None);

        assert_eq!(global_get(key), None);

        assert!(!global_enabled());
    }
}
