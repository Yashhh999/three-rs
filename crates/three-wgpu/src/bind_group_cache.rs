//! Bind group cache — Rust port of Three.js r188's bind-group management.
//!
//! Upstream references (1:1 behavioral parity):
//!
//! * `src/renderers/common/BindGroup.js` — a named collection of `Binding`s
//!   with a monotonically increasing `id`.
//! * `src/renderers/common/Binding.js` — the abstract base: `name`,
//!   `visibility` bitmask, `setVisibility`, `clone`.
//! * `src/renderers/common/Bindings.js` — per-object bind-group creation
//!   (`getForRender` / `getForCompute`), shared bind groups keyed by
//!   `hashString`, version tracking, and reference-counted destruction.
//! * `src/renderers/webgpu/utils/WebGPUBindingUtils.js` —
//!   `createBindingsLayout` (layout cache keyed by
//!   `hashString(JSON.stringify(entries))`) and `createBindings` (bind-group
//!   cache keyed by `cacheKey` + `version`).
//!
//! ## Design
//!
//! [`BindGroupCache`] owns three maps (CONTRACTS.md §10.3):
//!
//! * `groups: HashMap<BindGroupKey, wgpu::BindGroup>` — bind groups keyed by
//!   [`BindGroupKey`] = (layout hash, resource hashes). A bind group is
//!   immutable once created, so a cache hit can never be stale as long as the
//!   key captures the layout handle and every resource handle.
//! * `layouts: HashMap<LayoutKey, wgpu::BindGroupLayout>` — shared bind group
//!   layouts, keyed structurally by their entry list (the
//!   [`LayoutKey::BindGroup`] variant shared with [`crate::pipeline_cache`]).
//! * `layout_index: HashMap<u64, (LayoutKey, wgpu::BindGroupLayout)>` — an
//!   FNV-1a hash index over the structural entry list. It lets a layout-cache
//!   hit avoid allocating a temporary `Vec<BindGroupLayoutEntry>` just to look
//!   the key up.
//!
//! ## v0.2.0 optimizations
//!
//! * **Allocation-free keys.** [`BindGroupKey::resource_hashes`] is a
//!   [`SmallVec`] with 8 inline slots, so [`BindGroupKey::from_entries`]
//!   builds the key entirely on the stack for the common case (≤ 8 bindings).
//!   The previous `Vec<u64>` allocated on *every* lookup, hit or miss.
//! * **Single-probe insertion.** [`BindGroupCache::get_or_create_uniforms`]
//!   uses `HashMap::entry`, so a miss hashes the key once instead of twice
//!   (the previous `get` + `insert` pair).
//! * **Allocation-free layout hits.** [`BindGroupCache::get_or_create_layout`]
//!   hashes the entry slice directly and verifies with
//!   [`LayoutKey::bind_group_eq`], so a hit never allocates.
//! * **Pre-sizing.** [`BindGroupCache::with_capacity`] /
//!   [`BindGroupCache::reserve`] let the renderer size the maps up front.
//!
//! ## Determinism
//!
//! Layout hashes and resource hashes use the fixed FNV-1a pass from
//! [`crate::pipeline_cache`] over `wgpu` handle identity (a process-local
//! atomic counter); the combined [`BindGroupKey::hash_key`] uses upstream's
//! `cyrb53`. No randomness, addresses or process ids enter a key beyond the
//! handle ids themselves, which is all a cache key needs.
//!
//! ## Refcounting deviation
//!
//! Upstream refcounts bind groups with `usedTimes` and destroys them at zero.
//! `wgpu` handles are `Arc`-backed, so dropping the cache entry releases the
//! underlying GPU object; explicit refcounting is unnecessary.

use std::hash::Hash;

use hashbrown::HashMap;
use hashbrown::hash_map::Entry;
use smallvec::SmallVec;
use wgpu::{BindGroupLayout, BindGroupLayoutEntry};

use crate::pipeline_cache::{FnvHasher, LayoutKey, fnv1a, hash_string};

/// A hash of one [`wgpu::BindingResource`], including the binding slot it is
/// attached to. Handles are hashed by identity (wgpu's `Eq`/`Hash` proxy the
/// internal id), so two entries are equal iff they reference the same
/// resource at the same slot.
///
/// `wgpu::BindingResource` is `#[non_exhaustive]`; every current variant is
/// matched explicitly and a future variant falls back to its `Debug` string
/// so the key stays deterministic and distinct.
fn bind_group_entry_hash(entry: &wgpu::BindGroupEntry<'_>) -> u64 {
    let mut hasher = FnvHasher::new();
    entry.binding.hash(&mut hasher);
    binding_resource_hash(&entry.resource).hash(&mut hasher);
    hasher.finish()
}

/// FNV-1a hash of a [`wgpu::BindingResource`].
fn binding_resource_hash(resource: &wgpu::BindingResource<'_>) -> u64 {
    let mut hasher = FnvHasher::new();
    match resource {
        wgpu::BindingResource::Buffer(binding) => {
            0u8.hash(&mut hasher);
            binding.buffer.hash(&mut hasher);
            binding.offset.hash(&mut hasher);
            binding.size.hash(&mut hasher);
        }
        wgpu::BindingResource::BufferArray(bindings) => {
            1u8.hash(&mut hasher);
            bindings.len().hash(&mut hasher);
            for binding in *bindings {
                binding.buffer.hash(&mut hasher);
                binding.offset.hash(&mut hasher);
                binding.size.hash(&mut hasher);
            }
        }
        wgpu::BindingResource::Sampler(sampler) => {
            2u8.hash(&mut hasher);
            sampler.hash(&mut hasher);
        }
        wgpu::BindingResource::SamplerArray(samplers) => {
            3u8.hash(&mut hasher);
            samplers.len().hash(&mut hasher);
            for sampler in *samplers {
                sampler.hash(&mut hasher);
            }
        }
        wgpu::BindingResource::TextureView(texture) => {
            4u8.hash(&mut hasher);
            texture.hash(&mut hasher);
        }
        wgpu::BindingResource::TextureViewArray(textures) => {
            5u8.hash(&mut hasher);
            textures.len().hash(&mut hasher);
            for texture in *textures {
                texture.hash(&mut hasher);
            }
        }
        wgpu::BindingResource::AccelerationStructure(tlas) => {
            6u8.hash(&mut hasher);
            tlas.hash(&mut hasher);
        }
        wgpu::BindingResource::AccelerationStructureArray(tlas) => {
            7u8.hash(&mut hasher);
            tlas.len().hash(&mut hasher);
            for tlas in *tlas {
                tlas.hash(&mut hasher);
            }
        }
        wgpu::BindingResource::ExternalTexture(texture) => {
            8u8.hash(&mut hasher);
            texture.hash(&mut hasher);
        }
        _ => {
            9u8.hash(&mut hasher);
            format!("{resource:?}").hash(&mut hasher);
        }
    }
    hasher.finish()
}

// ---------------------------------------------------------------------------
// BindGroupKey — the CONTRACTS.md §10.3 key
// ---------------------------------------------------------------------------

/// The bind-group cache key (CONTRACTS.md §10.3):
/// `(layout hash, resource hashes)`.
///
/// * `layout_hash` — FNV-1a hash of the [`wgpu::BindGroupLayout`] handle.
///   Keying by handle identity (not structural entries) is correct because
///   wgpu only accepts a bind group with the exact layout handle its pipeline
///   was created with; the renderer canonicalizes layouts through
///   [`BindGroupCache::get_or_create_layout`], so structurally equal layouts
///   share one handle and therefore one key.
/// * `resource_hashes` — one FNV-1a hash per entry, in slice order, each
///   covering the binding slot and the resource handles. Entry order is part
///   of the key (upstream iterates `bindGroup.bindings` in order).
///
/// The resource hashes are stored inline (up to 8) so that building a key for
/// a cache lookup does not allocate. See the module docs.
#[derive(Hash, Eq, PartialEq, Clone, Debug)]
pub struct BindGroupKey {
    /// FNV-1a hash of the bind group layout handle.
    pub layout_hash: u64,
    /// FNV-1a hash of each `(binding, resource)` entry, in order. Inline
    /// storage for up to 8 entries; spills to the heap beyond that.
    pub resource_hashes: SmallVec<u64, 8>,
}

impl BindGroupKey {
    /// Creates a key from its two components.
    ///
    /// The `Vec<u64>` is copied into the inline storage (no allocation for
    /// ≤ 8 entries). Prefer [`BindGroupKey::from_entries`] on the hot path.
    #[must_use]
    pub fn new(layout_hash: u64, resource_hashes: Vec<u64>) -> Self {
        Self {
            layout_hash,
            resource_hashes: SmallVec::from_vec(resource_hashes),
        }
    }

    /// Computes the key for a `(layout, entries)` pair.
    ///
    /// Allocation-free for ≤ 8 entries (the common case).
    #[must_use]
    pub fn from_entries(layout: &BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]) -> Self {
        let layout_hash = fnv1a(layout);
        let mut resource_hashes = SmallVec::new();
        for entry in entries {
            resource_hashes.push(bind_group_entry_hash(entry));
        }
        Self {
            layout_hash,
            resource_hashes,
        }
    }

    /// A deterministic, portable 53-bit hash of the key, computed with
    /// [`hash_string`] (upstream `hashString`) over the canonical
    /// `"layout_hash,resource_hash,..."` string.
    ///
    /// This is the *label* hash (upstream `cacheKey`); it is not used for the
    /// `HashMap` lookup itself.
    #[must_use]
    pub fn hash_key(&self) -> u64 {
        let mut key = self.layout_hash.to_string();
        for hash in &self.resource_hashes {
            key.push(',');
            key.push_str(&hash.to_string());
        }
        hash_string(&key)
    }

    /// FNV-1a hash of the key structure. Allocation-free.
    ///
    /// Equal to [`BindGroupKey::hash_entries`] for the same `(layout, entries)`
    /// pair; useful for external memoization.
    #[must_use]
    pub fn fnv_hash(&self) -> u64 {
        fnv1a(self)
    }

    /// FNV-1a hash of a `(layout, entries)` pair, computed without building
    /// the [`BindGroupKey`]. Equal to [`BindGroupKey::fnv_hash`] for the
    /// corresponding key.
    #[must_use]
    pub fn hash_entries(layout: &BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]) -> u64 {
        let mut hasher = FnvHasher::new();
        fnv1a(layout).hash(&mut hasher);
        entries.len().hash(&mut hasher);
        for entry in entries {
            bind_group_entry_hash(entry).hash(&mut hasher);
        }
        hasher.finish()
    }
}

// ---------------------------------------------------------------------------
// BindGroupCache — the frozen CONTRACTS.md §10.3 cache
// ---------------------------------------------------------------------------

/// Cache of `wgpu::BindGroup`s and shared `wgpu::BindGroupLayout`s.
///
/// Port of `src/renderers/common/Bindings.js` +
/// `src/renderers/webgpu/utils/WebGPUBindingUtils.js`. See the module docs
/// for the design, determinism and refcounting notes.
pub struct BindGroupCache {
    groups: HashMap<BindGroupKey, wgpu::BindGroup>,
    layouts: HashMap<LayoutKey, BindGroupLayout>,
    layout_index: HashMap<u64, (LayoutKey, BindGroupLayout)>,
}

impl BindGroupCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            groups: HashMap::new(),
            layouts: HashMap::new(),
            layout_index: HashMap::new(),
        }
    }

    /// Creates an empty cache with room for `groups` bind groups and `layouts`
    /// bind group layouts (and the same number of layout-index entries).
    ///
    /// Pre-sizing avoids the incremental rehash cost when the renderer knows
    /// the working set up front.
    #[must_use]
    pub fn with_capacity(groups: usize, layouts: usize) -> Self {
        Self {
            groups: HashMap::with_capacity(groups),
            layouts: HashMap::with_capacity(layouts),
            layout_index: HashMap::with_capacity(layouts),
        }
    }

    /// Returns the cached bind group for `(layout, entries)`, creating it on
    /// a miss.
    ///
    /// Despite the name, this is the generic bind-group constructor (upstream
    /// `createBindings`): it works for uniform, storage, texture and sampler
    /// layouts alike. The label is derived deterministically from the key so
    /// repeated runs produce identical GPU debug labels.
    ///
    /// The key is built inline (no allocation for ≤ 8 entries) and inserted
    /// with a single hash probe.
    #[must_use]
    pub fn get_or_create_uniforms(
        &mut self,
        device: &wgpu::Device,
        layout: &BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        let key = BindGroupKey::from_entries(layout, entries);
        self.get_or_create_owned(device, key, layout, entries)
    }

    /// Like [`Self::get_or_create_uniforms`], but takes a precomputed
    /// [`BindGroupKey`]. Useful when the caller hoists key construction out of
    /// a per-frame loop.
    ///
    /// The key must have been derived from the same `(layout, entries)` pair;
    /// the cache does not re-derive it (that is the whole point of the
    /// precomputed-key API).
    #[must_use]
    pub fn get_or_create_with_key(
        &mut self,
        device: &wgpu::Device,
        key: &BindGroupKey,
        layout: &BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        self.get_or_create_owned(device, key.clone(), layout, entries)
    }

    /// Shared implementation: inserts `key` with a single hash probe.
    fn get_or_create_owned(
        &mut self,
        device: &wgpu::Device,
        key: BindGroupKey,
        layout: &BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        match self.groups.entry(key) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let label = format!("bind_group_{:016x}", entry.key().hash_key());
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&label),
                    layout,
                    entries,
                });
                entry.insert(group.clone());
                group
            }
        }
    }

    /// Alias for [`Self::get_or_create_uniforms`] with the conventional
    /// cache name.
    #[must_use]
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        layout: &BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        self.get_or_create_uniforms(device, layout, entries)
    }

    /// Returns the cached bind group for `key`, if any.
    #[must_use]
    pub fn get(&self, key: &BindGroupKey) -> Option<&wgpu::BindGroup> {
        self.groups.get(key)
    }

    /// `true` when a bind group is cached for `key`.
    #[must_use]
    pub fn contains(&self, key: &BindGroupKey) -> bool {
        self.groups.contains_key(key)
    }

    /// The number of cached bind groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// `true` when no bind group is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Iterates over the cached `(key, bind group)` pairs.
    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = (&BindGroupKey, &wgpu::BindGroup)> {
        self.groups.iter()
    }

    /// Drops every cached bind group but keeps the bind group layouts.
    pub fn clear_groups(&mut self) {
        self.groups.clear();
    }

    /// Drops every cached bind group and bind group layout (port of upstream
    /// `Bindings` teardown).
    pub fn clear(&mut self) {
        self.groups.clear();
        self.layouts.clear();
        self.layout_index.clear();
    }

    /// Reserves capacity for `groups` additional bind groups and `layouts`
    /// additional bind group layouts.
    pub fn reserve(&mut self, groups: usize, layouts: usize) {
        self.groups.reserve(groups);
        self.layouts.reserve(layouts);
        self.layout_index.reserve(layouts);
    }

    /// Shrinks the capacity of all three maps to their length.
    pub fn shrink_to_fit(&mut self) {
        self.groups.shrink_to_fit();
        self.layouts.shrink_to_fit();
        self.layout_index.shrink_to_fit();
    }

    /// Returns the cached bind group layout for `key`, if any.
    #[must_use]
    pub fn layout(&self, key: &LayoutKey) -> Option<&BindGroupLayout> {
        self.layouts.get(key)
    }

    /// The number of cached bind group layouts.
    #[must_use]
    pub fn layout_len(&self) -> usize {
        self.layouts.len()
    }

    /// Returns the cached bind group layout for the given structural entries,
    /// creating it on a miss.
    ///
    /// Structurally equal entry lists share one handle (the upstream
    /// `hashString(JSON.stringify(entries))` layout cache). A hit hashes the
    /// entry slice directly and verifies with [`LayoutKey::bind_group_eq`],
    /// so no temporary `Vec` is allocated.
    #[must_use]
    pub fn get_or_create_layout(
        &mut self,
        device: &wgpu::Device,
        entries: &[BindGroupLayoutEntry],
        label: &str,
    ) -> BindGroupLayout {
        let hash = fnv1a(entries);
        if let Some((_, layout)) = self
            .layout_index
            .get(&hash)
            .filter(|(key, _)| key.bind_group_eq(entries))
        {
            return layout.clone();
        }
        let key = LayoutKey::bind_group(entries.to_vec());
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        });
        self.layouts.insert(key.clone(), layout.clone());
        self.layout_index.insert(hash, (key, layout.clone()));
        layout
    }
}

impl Default for BindGroupCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{BindingType, BufferBindingType, BufferUsages, ShaderStages};

    // -----------------------------------------------------------------------
    // BindGroupKey — pure logic
    // -----------------------------------------------------------------------

    #[test]
    fn bind_group_cache_key() {
        let key = BindGroupKey::new(0x1234, vec![0x5678, 0x9abc]);
        assert_eq!(key.layout_hash, 0x1234);
        assert_eq!(key.resource_hashes, vec![0x5678, 0x9abc]);
        // Golden value: cyrb53("4660,22136,39612").
        assert_eq!(key.hash_key(), 6_062_411_050_002_277);
        assert_eq!(key, BindGroupKey::new(0x1234, vec![0x5678, 0x9abc]));
        assert_ne!(key, BindGroupKey::new(0x1234, vec![0x5678]));
        assert_ne!(key, BindGroupKey::new(0x1235, vec![0x5678, 0x9abc]));
        assert_ne!(key, BindGroupKey::new(0x1234, vec![0x9abc, 0x5678]));
        assert_eq!(
            key.hash_key(),
            BindGroupKey::new(0x1234, vec![0x5678, 0x9abc]).hash_key()
        );
    }

    #[test]
    fn bind_group_key_empty_resources() {
        let key = BindGroupKey::new(0, vec![]);
        // Golden value: cyrb53("0").
        assert_eq!(key.hash_key(), 3_136_312_542_826_423);
        assert_eq!(key, BindGroupKey::new(0, vec![]));
    }

    #[test]
    fn bind_group_key_std_hash_deterministic() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::Hasher;

        let hash = |key: &BindGroupKey| {
            let mut hasher = DefaultHasher::new();
            key.hash(&mut hasher);
            hasher.finish()
        };
        let a = BindGroupKey::new(1, vec![2, 3]);
        assert_eq!(hash(&a), hash(&BindGroupKey::new(1, vec![2, 3])));
        assert_ne!(hash(&a), hash(&BindGroupKey::new(1, vec![2])));
    }

    #[test]
    fn bind_group_key_inline_storage() {
        // ≤ 8 resource hashes stay inline (no heap allocation).
        let key = BindGroupKey::new(0, (0..8).collect());
        assert!(!key.resource_hashes.spilled());
        assert_eq!(key.resource_hashes.len(), 8);

        // The 9th hash spills to the heap.
        let key = BindGroupKey::new(0, (0..9).collect());
        assert!(key.resource_hashes.spilled());
        assert_eq!(key.resource_hashes.len(), 9);

        // Empty keys are inline too.
        let key = BindGroupKey::new(0, Vec::new());
        assert!(!key.resource_hashes.spilled());
    }

    #[test]
    fn bind_group_key_fnv_hash() {
        // `fnv_hash` is the allocation-free FNV-1a pass over the key.
        let key = BindGroupKey::new(0x1234, vec![0x5678, 0x9abc]);
        assert_eq!(key.fnv_hash(), fnv1a(&key));
        assert_eq!(
            key.fnv_hash(),
            BindGroupKey::new(0x1234, vec![0x5678, 0x9abc]).fnv_hash()
        );
        assert_ne!(
            key.fnv_hash(),
            BindGroupKey::new(0x1234, vec![0x5678]).fnv_hash()
        );
    }

    #[test]
    fn bind_group_cache_new_empty() {
        let cache = BindGroupCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.layout_len(), 0);
        assert!(cache.get(&BindGroupKey::new(0, vec![])).is_none());
        assert!(!cache.contains(&BindGroupKey::new(0, vec![])));
        assert!(cache.layout(&LayoutKey::bind_group(vec![])).is_none());
        assert_eq!(cache.iter().count(), 0);
    }

    #[test]
    fn bind_group_cache_default() {
        let cache = BindGroupCache::default();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn bind_group_cache_clear_empty() {
        let mut cache = BindGroupCache::new();
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.layout_len(), 0);
    }

    #[test]
    fn bind_group_cache_with_capacity_reserve() {
        let cache = BindGroupCache::with_capacity(8, 4);
        assert!(cache.is_empty());
        assert_eq!(cache.layout_len(), 0);

        let mut cache = BindGroupCache::new();
        cache.reserve(16, 8);
        cache.shrink_to_fit();
        assert!(cache.is_empty());
    }

    // -----------------------------------------------------------------------
    // GPU-backed
    // -----------------------------------------------------------------------

    fn test_uniform_layout(device: &wgpu::Device) -> BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("three-wgpu-bg-test-bgl"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
    }

    fn test_uniform_buffer(device: &wgpu::Device, queue: &wgpu::Queue, size: u64) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("three-wgpu-bg-test-ubo"),
            size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zeros = vec![0u8; usize::try_from(size).unwrap_or_default()];
        queue.write_buffer(&buffer, 0, &zeros);
        buffer
    }

    fn test_entries(buffer: &wgpu::Buffer) -> Vec<wgpu::BindGroupEntry<'_>> {
        vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }]
    }

    #[test]
    fn bindgroup_cache_hit() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bindgroup_cache_hit: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let buffer_a = test_uniform_buffer(&device, &queue, 16);
        let buffer_b = test_uniform_buffer(&device, &queue, 16);
        let entries_a = test_entries(&buffer_a);
        let entries_b = test_entries(&buffer_b);
        let mut cache = BindGroupCache::new();

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let first = cache.get_or_create_uniforms(&device, &bgl, &entries_a);
        let second = cache.get_or_create_uniforms(&device, &bgl, &entries_a);
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");

        // Cache hit: the same handle comes back and the map is not grown.
        assert_eq!(first, second, "cache hit must return the same bind group");
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(&BindGroupKey::from_entries(&bgl, &entries_a)));

        // A different resource -> a different bind group.
        let third = cache.get_or_create_uniforms(&device, &bgl, &entries_b);
        assert_ne!(first, third);
        assert_eq!(cache.len(), 2);

        // The `get_or_create` alias and the precomputed-key path return the
        // same handle without growing the cache.
        let aliased = cache.get_or_create(&device, &bgl, &entries_a);
        assert_eq!(first, aliased);
        let key = BindGroupKey::from_entries(&bgl, &entries_a);
        let with_key = cache.get_or_create_with_key(&device, &key, &bgl, &entries_a);
        assert_eq!(first, with_key);
        assert_eq!(cache.len(), 2);

        // `clear_groups` keeps layouts; `clear` drops everything.
        cache.clear_groups();
        assert_eq!(cache.len(), 0);
        assert!(cache.get(&key).is_none());
    }

    #[test]
    fn bind_group_cache_from_entries() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_from_entries: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let buffer_a = test_uniform_buffer(&device, &queue, 16);
        let buffer_b = test_uniform_buffer(&device, &queue, 16);
        let entries_a = test_entries(&buffer_a);
        let entries_b = test_entries(&buffer_b);

        // Same layout + same resources -> equal keys.
        let k1 = BindGroupKey::from_entries(&bgl, &entries_a);
        let k2 = BindGroupKey::from_entries(&bgl, &entries_a);
        assert_eq!(k1, k2);
        assert_eq!(k1.hash_key(), k2.hash_key());
        assert_eq!(k1.resource_hashes.len(), 1);

        // A different buffer -> a different key (same layout hash, different
        // resource hashes).
        let k3 = BindGroupKey::from_entries(&bgl, &entries_b);
        assert_ne!(k1, k3);
        assert_eq!(k1.layout_hash, k3.layout_hash);
        assert_ne!(k1.resource_hashes, k3.resource_hashes);

        // Entry order is part of the key.
        let two = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffer_b.as_entire_binding(),
            },
        ];
        let mut reversed = two.clone();
        reversed.reverse();
        let k4 = BindGroupKey::from_entries(&bgl, &two);
        let k5 = BindGroupKey::from_entries(&bgl, &reversed);
        assert_ne!(k4, k5);
        assert_eq!(k4.resource_hashes.len(), 2);
    }

    #[test]
    fn bind_group_cache_hash_entries() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_hash_entries: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let buffer = test_uniform_buffer(&device, &queue, 16);
        let entries = test_entries(&buffer);

        let key = BindGroupKey::from_entries(&bgl, &entries);
        assert_eq!(
            BindGroupKey::hash_entries(&bgl, &entries),
            key.fnv_hash(),
            "hash_entries must equal fnv_hash for the same key"
        );
        // Deterministic across calls.
        assert_eq!(
            BindGroupKey::hash_entries(&bgl, &entries),
            BindGroupKey::hash_entries(&bgl, &entries)
        );
    }

    #[test]
    fn bind_group_cache_clear() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_clear: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let buffer = test_uniform_buffer(&device, &queue, 16);
        let entries = test_entries(&buffer);
        let mut cache = BindGroupCache::new();

        let _ = cache.get_or_create_uniforms(&device, &bgl, &entries);
        assert_eq!(cache.len(), 1);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert!(!cache.contains(&BindGroupKey::from_entries(&bgl, &entries)));
        assert!(
            cache
                .get(&BindGroupKey::from_entries(&bgl, &entries))
                .is_none()
        );
    }

    #[test]
    fn bind_group_cache_layout() {
        let Some((device, _queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_layout: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = BindGroupCache::new();
        let entries = vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];

        // Same entries -> same handle (cache hit).
        let a1 = cache.get_or_create_layout(&device, &entries, "bgl-a");
        let a2 = cache.get_or_create_layout(&device, &entries, "bgl-a");
        assert_eq!(a1, a2, "layout cache hit must return the same handle");
        assert_eq!(cache.layout_len(), 1);

        // Structurally different entries -> a different handle.
        let mut other_entries = entries.clone();
        other_entries[0].binding = 1;
        let b = cache.get_or_create_layout(&device, &other_entries, "bgl-b");
        assert_ne!(a1, b);
        assert_eq!(cache.layout_len(), 2);

        // Lookup by structural key.
        let key = LayoutKey::bind_group(entries);
        assert_eq!(cache.layout(&key), Some(&a1));
        let missing = LayoutKey::bind_group(vec![]);
        assert!(cache.layout(&missing).is_none());
    }

    #[test]
    fn bind_group_cache_layout_index() {
        let Some((device, _queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_layout_index: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = BindGroupCache::new();
        let entries = vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];

        let a1 = cache.get_or_create_layout(&device, &entries, "bgl-a");
        let a2 = cache.get_or_create_layout(&device, &entries, "bgl-a");
        assert_eq!(a1, a2);
        assert_eq!(cache.layout_len(), 1);

        // The hash index holds exactly one entry per canonical layout.
        assert_eq!(cache.layout_index.len(), 1);

        // A different label but identical entries still hits the same handle.
        let a3 = cache.get_or_create_layout(&device, &entries, "different-label");
        assert_eq!(a1, a3);
        assert_eq!(cache.layout_len(), 1);
        assert_eq!(cache.layout_index.len(), 1);

        cache.clear();
        assert_eq!(cache.layout_len(), 0);
        assert!(cache.layout_index.is_empty());
    }

    #[test]
    fn bind_group_cache_layout_shared_with_pipeline_cache() {
        // The LayoutKey::BindGroup variant is shared with PipelineCache's
        // layout cache; both must agree on structural equality.
        let entries = vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        let a = LayoutKey::bind_group(entries.clone());
        let b = LayoutKey::bind_group(entries);
        assert_eq!(a, b);
        assert_eq!(a.hash_key(), b.hash_key());
        assert!(a.bind_group_eq(&[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }]));
        assert!(!a.bind_group_eq(&[]));
        // A bind-group key never equals a pipeline key.
        assert_ne!(a, LayoutKey::pipeline(vec![], 0));
        assert!(!LayoutKey::pipeline(vec![], 0).bind_group_eq(&[]));
    }

    #[test]
    fn bindgroup_cache_stress() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bindgroup_cache_stress: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let mut cache = BindGroupCache::with_capacity(64, 1);
        let mut buffers = Vec::new();
        let mut keys = Vec::new();
        let mut groups = Vec::new();

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for _ in 0..64u32 {
            let buffer = test_uniform_buffer(&device, &queue, 16);
            let entries = test_entries(&buffer);
            let group = cache.get_or_create_uniforms(&device, &bgl, &entries);
            keys.push(BindGroupKey::from_entries(&bgl, &entries));
            groups.push(group);
            buffers.push(buffer);
        }
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");
        assert_eq!(cache.len(), 64);

        // Every key hits.
        for (key, group) in keys.iter().zip(&groups) {
            assert_eq!(cache.get(key), Some(group));
        }
        assert_eq!(cache.iter().count(), 64);
        assert_eq!(buffers.len(), 64);
    }
}
