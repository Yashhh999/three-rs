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
//! [`BindGroupCache`] owns two maps (CONTRACTS.md §10.3):
//!
//! * `groups: HashMap<BindGroupKey, wgpu::BindGroup>` — bind groups keyed by
//!   [`BindGroupKey`] = (layout hash, resource hashes). A bind group is
//!   immutable once created, so a cache hit can never be stale as long as the
//!   key captures the layout handle and every resource handle.
//! * `layouts: HashMap<LayoutKey, wgpu::BindGroupLayout>` — shared bind group
//!   layouts, keyed structurally by their entry list (the
//!   [`LayoutKey::BindGroup`] variant shared with [`crate::pipeline_cache`]).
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
// BindGroupKey — the frozen CONTRACTS.md §10.3 key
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
#[derive(Hash, Eq, PartialEq, Clone, Debug)]
pub struct BindGroupKey {
    /// FNV-1a hash of the bind group layout handle.
    pub layout_hash: u64,
    /// FNV-1a hash of each `(binding, resource)` entry, in order.
    pub resource_hashes: Vec<u64>,
}

impl BindGroupKey {
    /// Creates a key from its two components.
    #[must_use]
    pub const fn new(layout_hash: u64, resource_hashes: Vec<u64>) -> Self {
        Self {
            layout_hash,
            resource_hashes,
        }
    }

    /// Computes the key for a `(layout, entries)` pair.
    #[must_use]
    pub fn from_entries(layout: &BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]) -> Self {
        let layout_hash = fnv1a(layout);
        let resource_hashes = entries.iter().map(bind_group_entry_hash).collect();
        Self {
            layout_hash,
            resource_hashes,
        }
    }

    /// A deterministic, portable 53-bit hash of the key, computed with
    /// [`hash_string`] (upstream `hashString`) over the canonical
    /// `"layout_hash,resource_hash,..."` string.
    #[must_use]
    pub fn hash_key(&self) -> u64 {
        let mut key = self.layout_hash.to_string();
        for hash in &self.resource_hashes {
            key.push(',');
            key.push_str(&hash.to_string());
        }
        hash_string(&key)
    }
}

// ---------------------------------------------------------------------------
// BindGroupCache — the frozen CONTRACTS.md §10.3 cache
// ---------------------------------------------------------------------------

/// Cache of `wgpu::BindGroup`s and shared `wgpu::BindGroupLayout`s.
///
/// Port of `src/renderers/common/Bindings.js` +
/// `src/renderers/webgpu/utils/WebGPUBindingUtils.js`. See the module docs
/// for the determinism and refcounting notes.
pub struct BindGroupCache {
    groups: HashMap<BindGroupKey, wgpu::BindGroup>,
    layouts: HashMap<LayoutKey, BindGroupLayout>,
}

impl BindGroupCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            groups: HashMap::new(),
            layouts: HashMap::new(),
        }
    }

    /// Returns the cached bind group for `(layout, entries)`, creating it on
    /// a miss.
    ///
    /// Despite the name, this is the generic bind-group constructor (upstream
    /// `createBindings`): it works for uniform, storage, texture and sampler
    /// layouts alike. The label is derived deterministically from the key so
    /// repeated runs produce identical GPU debug labels.
    #[must_use]
    pub fn get_or_create_uniforms(
        &mut self,
        device: &wgpu::Device,
        layout: &BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        let key = BindGroupKey::from_entries(layout, entries);
        if let Some(group) = self.groups.get(&key) {
            return group.clone();
        }
        let label = format!("bind_group_{:016x}", key.hash_key());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout,
            entries,
        });
        self.groups.insert(key, group.clone());
        group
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

    /// Drops every cached bind group and bind group layout (port of upstream
    /// `Bindings` teardown).
    pub fn clear(&mut self) {
        self.groups.clear();
        self.layouts.clear();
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
    /// `hashString(JSON.stringify(entries))` layout cache).
    #[must_use]
    pub fn get_or_create_layout(
        &mut self,
        device: &wgpu::Device,
        entries: &[BindGroupLayoutEntry],
        label: &str,
    ) -> BindGroupLayout {
        let key = LayoutKey::bind_group(entries.to_vec());
        if let Some(layout) = self.layouts.get(&key) {
            return layout.clone();
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        });
        self.layouts.insert(key, layout.clone());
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
    fn bind_group_cache_new_empty() {
        let cache = BindGroupCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.layout_len(), 0);
        assert!(cache.get(&BindGroupKey::new(0, vec![])).is_none());
        assert!(!cache.contains(&BindGroupKey::new(0, vec![])));
        assert!(cache.layout(&LayoutKey::bind_group(vec![])).is_none());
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
    fn bind_group_cache_get_or_create() {
        let Some((device, queue)) = crate::pipeline_cache::test_device() else {
            eprintln!("bind_group_cache_get_or_create: skipped (no wgpu adapter)");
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

        assert_eq!(first, second, "cache hit must return the same bind group");
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(&BindGroupKey::from_entries(&bgl, &entries_a)));

        // A different resource -> a different bind group.
        let third = cache.get_or_create_uniforms(&device, &bgl, &entries_b);
        assert_ne!(first, third);
        assert_eq!(cache.len(), 2);

        // The `get_or_create` alias returns the same handle.
        let aliased = cache.get_or_create(&device, &bgl, &entries_a);
        assert_eq!(first, aliased);
        assert_eq!(cache.len(), 2);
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
        // A bind-group key never equals a pipeline key.
        assert_ne!(a, LayoutKey::pipeline(vec![], 0));
    }
}
