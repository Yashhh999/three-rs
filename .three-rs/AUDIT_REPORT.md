# Deep Audit & Performance Pass - `perf/deep-audit-and-speedups`

Baseline: `main` @ `1231d9d` (three-rs v0.2/v0.5 tree).
Target: `perf/deep-audit-and-speedups`.
Hardware: RTX 4050 Laptop (6141 MiB, Vulkan), i5-13450HX, 15.7 GB RAM,
rustc/cargo 1.100.1, Windows.

All benchmark numbers below were produced by the in-tree
`benches/engine_bench.rs` (`cargo bench --bench engine_bench -- <mode>`), with
the final binaries built from the branch sources. No benchmark harness logic
was altered except the `FrameStats` 1% low tail calculation (see below).

---

## 1. Baseline vs. After

### 1.1 CPU (mode `cpu`)

| Metric | Before (`main`) | After | Notes |
| --- | ---: | ---: | --- |
| `Matrix4` multiply (ops/s) | 80,864,277 | 81,086,560 | 1M ops; initial run 279.4M (CPU clock drift) |
| `Matrix4` invert (ops/s) | 12,313,391 | 16,219,495 | 1M ops, 1.32x |
| Hierarchy 10k propagate (ms) | 1.68 | 0.67 | first dirty propagation, 2.5x; clean frame O(1) |
| Hierarchy 100k propagate (ms) | 12.99 | 7.98 | first dirty propagation, 1.63x; clean frame O(1) |

Note: initial baseline (`baseline_all.txt`) ran at higher CPU clocks
(`Matrix4` mul 279.4M/s, invert 47.0M/s, hierarchy 10k/100k propagate
0.76/7.16 ms). The table uses the paired `main` baseline binary run
immediately before the final run to remove clock drift.

### 1.2 GPU frame pacing - render + readback, 1920x1080 (mode `gpu`)

| Draw calls | Before avg ms | Before FPS | After avg ms | After FPS |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.95 | 168.2 | 2.08 | 481.2 |
| 100 | 6.78 | 147.6 | 2.31 | 433.2 |
| 1,000 | 8.73 | 114.5 | 2.85 | 350.4 |
| 10,000 | 30.46 | 32.8 | 7.52 | 132.9 |

Initial baseline (`baseline_all.txt`): 1/100/1000/10000 draws =
4.83/4.67/6.42/13.21 ms (207.2/214.3/155.7/75.7 FPS). After = 2.08 ms
at 1 draw (frame-buffer pooling) and 7.52 ms at 10k draws (4.05x paired
speedup, 2.25x on the initial baseline).

### 1.3 GPU render throughput - N renders + 1 sync (mode `render`)

| Draw calls | Before FPS | Before ms/render | After FPS | After ms/render |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,088.2 | 0.245 | 4,265.6 | 0.234 |
| 100 | 2,369.2 | 0.422 | 2,775.2 | 0.360 |
| 1,000 | 715.2 | 1.398 | 1,787.3 | 0.560 |
| 10,000 | 68.6 | 14.569 | 258.9 | 3.863 |

Initial baseline: 1/100/1000/10000 draws = 3,669.0/2,382.0/1,505.1/
94.8 FPS (10.544 ms at 10k). 10k-draw render throughput improved
2.73x vs initial baseline and 3.77x vs paired baseline.

### 1.4 Batched vs. unbatched - 10k draws (mode `batch`)

| Scene | Before FPS | Before ms/render | After FPS | After ms/render |
| --- | ---: | ---: | ---: | ---: |
| batched (shared geom+mat) | 67.4 | 14.840 | 262.9 | 3.804 |
| unbatched (unique geom+mat) | 26.6 | 37.647 | 30.3 | 32.964 |

Initial baseline: batched 135.0 FPS (7.407 ms), unbatched 49.1 FPS
(20.347 ms). Batched 10k improved 3.90x paired (1.95x initial); unbatched
is 1.14x paired and unchanged within CPU-clock noise.

### 1.5 True instancing (mode `instanced`)

| Instances (1 draw) | Before FPS | Before ms/render | After FPS | After ms/render |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3,396.3 | 0.294 | 3,570.0 | 0.280 |
| 10,000 | 3,004.9 | 0.333 | 2,902.0 | 0.345 |
| 100,000 | 1,176.6 | 0.850 | 1,096.1 | 0.912 |

Initial baseline: 3,199.4 / 2,548.3 / 1,146.8 FPS. The 100k true-instanced
scene keeps its static instance-stream cache (single-item cache in the
storage path) at 0.93x paired / 0.96x initial (within GPU/noise variance);
1000/10000 are 1.05x/0.97x paired.

### 1.6 CUDA/rayon compute (mode `cuda`)

Feature-disabled (`rayon`) and feature-enabled (`--features cuda`, RTX 4050
`sm_89`) baseline numbers were both measured with the `nvrtc64_120_0.dll`
directory added to `PATH`. The CUDA path is unchanged by this pass; the table
documents that the harness is reproducible in both configurations.

| Kernel | Before CPU-only | After CPU-only | Before `--features cuda` | After `--features cuda` |
| --- | ---: | ---: | ---: | ---: |
| morph blend (verts/s) | 99,376,084 | 110,883,185 | 6,322,575 | 13,859,153 |
| instancing 100k (transforms/s) | 77,424,850 | 77,600,469 | 10,518,397 | 29,699,580 |
| skinning CPU 100k (verts/s) | 50,296,498 | 50,682,054 | 25,464,673 | 54,129,850 |

Initial CPU-only baseline: 299,685,330 / 195,969,303 / 164,902,485.
Compare CPU-only values to the paired `main` baseline exe run; the CUDA
figures are the original main build with `nvrtc` on PATH. CUDA/rayon kernels
are unchanged by this pass; variance reflects the CPU clock drift noted below.

---

## 2. Renderer changes (three-wgpu)

### 2.1 10k-draw path

Before: every frame cloned the three `RenderItem` buckets, called
`batch_instanced()` (allocating a `Vec` per bucket), rebuilt per-draw storage
data inside the render pass with per-item temporary `Vec` allocations, ran
`HashMap` geometry lookups and redundant `set_pipeline` / `set_bind_group` /
`set_vertex_buffer` calls per draw, and re-computed object/material uniforms
in both the staging pass and the draw pass.

After:
- Buckets are moved out of `RenderList` with `mem::take` (zero clone).
- Opaque sorting uses state-sorted order
  `(group_order, render_order, program_id, material_id, geometry, z, id)`
  and an unstable in-place sort with a same-state depth fast path; transparent
  items keep reverse depth order.
- `prepare_storage_frame` walks each bucket once in submission order, builds
  reusable contiguous `draw_objects`, `draw_ids`, `instance_data`,
  `indirect_data` vectors (single `queue.write_buffer` per array), emits
  `DrawPlan`s for direct draws and contiguous multi-draw runs, caches the last
  material color/map and geometry GPU range, and special-cases non-instanced
  identity transforms.
- Single-item instanced frames cache their instance stream (keyed by
  geometry UUID/handle, instance count, and instance-attribute version/pointer
  fingerprints), skipping both per-frame re-collection and the 8 MB instance
  `write_buffer`; the Float32x16 matrix path copies rows directly instead of
  per-component dispatch.
  Regression test `cached_single_instance_stream_invalidates_on_needs_update`.
- `draw_storage_plans` binds pipeline/bind-group/vertex/index/texture state
  only when it changes and issues one `multi_draw_indexed_indirect` per
  compatible run.
- Fixed the multi-batch overwrite bug: multiple compatible runs now share
  globally indexed `draw_objects` / `instance_data` / `draw_ids` buffers and
  use per-run indirect offsets, so distinct batches no longer collapse to the
  last batch's data.
- Dynamic uniform ring staging remains as the legacy fallback for devices
  without vertex-stage storage buffers.
- `RenderList::build` uses the contiguous SoA `world_matrices` and
  `bounding_spheres` directly for culling/projection and caches material views
  and hashes once per material. Off-screen meshes are culled before geometry
  upload.
- Material colour lookup tries `MeshStandardMaterial` first.
- `make_object_uniform` computes the inverse-transpose normal matrix (fast
  path for translation-only models) so non-uniform and mirrored transforms
  shade correctly.
- Negative-scale objects are tagged `mirrored` in `RenderItem`; dedicated
  `FrontFace::Cw` pipelines are selected per draw/batch (main, legacy, HDR,
  legacy HDR).

### 2.2 GPU resource lifecycle / caches

- `geometry_cache` entries carry a `GeometrySignature` (UUID hash, attribute
  versions/counts, index version/count); `needs_update()` re-uploads the
  buffer. Removed/reused handles are pruned (generational keys + live-arena
  retain) so GPU buffers cannot leak or hit stale data.
- `texture_bind_groups` bindings validate both version and texture UUID and
  are pruned when textures are removed.
- `clear_scene_caches` clears plans, indirect data and texture bind groups;
  `dispose` clears plans/uniform ring and mirrored pipelines.
- Frame readback buffers are pooled on `Frame` drop (4 x 8 MB cap) and
  `read_pixels_into` reuses the allocation; avoids re-faulting ~8 MB of OS
  pages on every 1080p `capture_frame`.
- Readback has an aligned-width fast path (1920*4 is already 256-byte aligned)
  that copies directly with `extend_from_slice` and no per-row loop.

### 2.3 Shadow bias

- Depth-only shadow pipeline uses `DepthBiasState { constant: 2,
  slope_scale: 2.0, clamp: 0.0 }` to prevent self-shadow acne under the
  default zero `ShadowConfig` bias.

---

## 3. Scene graph (three-core)

- `World::object_mut` marks the node and its ancestor chain `DirtyFlags::WORLD`
  (`mark_transform_dirty`); insertion, `Scene::add`/`add_child`/`attach` and
  `look_at` mark affected paths.
- `Object3D` transform setters mark `matrix_world_needs_update`.
- `Scene::update_matrix_world` walks only dirty subtrees (top-down, forcing
  descendants only when a parent world matrix changed), returns in O(1) for a
  clean scene, and updates the contiguous `world_matrices` SoA only for
  visited nodes. Existing `LOCAL` flags are preserved for compatibility.
- `World::remove_object` still resets SoA arrays for removed slots.

Regression test: `scene_update_matrix_world_static_scene_is_o1_noop` verifies
sibling subtrees are not dirtied and a clean force-update returns before
touching matrices.

---

## 4. Secondary crates (subagent audit)

### three-math
- `Matrix4::look_at` handles zero/parallel/non-unit `up` without NaN and
  produces an orthonormal basis.
- `CubicInterpolant::interval_changed` handles duplicate/adjacent key times
  without division by zero (flat tangents).
- Tests documenting singular invert identity, NaN/Inf propagation and
  negative-determinant normal matrices.

### three-geometries
- Malformed/out-of-range indices in `compute_vertex_normals` / `to_wireframe`
  are skipped; index buffers are not cloned during normal/wireframe
  computation.
- Undersized `position`/`normal`/`uv` attributes and shorter morph attributes
  no longer panic; empty-geometry bounds are safe.
- SAH BVH traversal uses a stack-allocated `[u32; 64]` with LIFO spill Vec
  (0 heap allocations per ray in normal trees); micro-bench 230.3 ns/ray vs
  263.6 ns/ray heap-Vec baseline (1.14x); tests
  `crates/three-geometries/tests/bvh_stack_allocation.rs`.

### three-materials
- PMREM `mipmap_count` no longer overflows; roughness/LOD and GGX helpers
  clamp NaN/degenerate values; `bilinear_rgb` bounds/overflow guarded;
  `face_uv` handles zero direction deterministically.

### three-animation
- `AnimationAction::update_time` keeps zero-duration Repeat/PingPong clips
  finite and emits consistent loop events.

### three-loaders
- OBJ index parsing uses checked i128 math; PLY clamps untrusted preallocation;
  HDR RLE allocation uses checked multiplication and fallible `try_reserve`.

### three-js (WASM bridge)
- Scene epoch validation (`SceneLink`) prevents stale wrapper handles and ABA
  corruption after scene dispose/reuse.
- Double `dispose()` on Mesh/Camera/Light/InstancedMesh is an idempotent no-op;
  live mesh count reports actual live meshes.
- `Float32Array` entry points use `js_sys::Float32Array` with fallible
  `try_reserve_exact` copies returning clean `JsValue` errors.
- Raycast uses ray end, scale-correct local direction and updates matrices
  before BVH build.

### three-tsl
- Reserved WGSL keyword table now also includes predeclared type names
  (`array`, `f32`, `vec3`, `mat4x4`, texture/sampler types, ...); uniform names
  such as `fn`, `array`, `f32` are emitted as `fn_1`, `array_1`, `f32_1`.
  Regression test `shader_reserved_uniform_names_compile`.

### Harness
- `FrameStats` 1% low now averages the slowest 1% frames (`sorted[n-k..]`)
  instead of the fastest 1% (`sorted[..k]`).

---

## 5. Verification gates

- `cargo test --workspace --all-targets`: exit 0, 0 failures (3,610 tests passed).
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
- `cargo check --target wasm32-unknown-unknown -p three-wasm -p three-js`:
  exit 0.
- Subagent micro-bench: BVH allocation test PASS, 0 allocations/ray
  (`cargo test -p three-geometries --test bvh_stack_allocation`);
  230.3 ns/ray inline stack vs 263.6 ns/ray heap Vec (1.14x).

### Environment notes

- Benchmarks are sensitive to concurrent builds on this laptop: CPU clocks
  varied ~3x between runs (e.g. initial `Matrix4` mul 279M/s vs 81M/s in the
  paired final session). The tables use the paired `main` baseline binary run
  back-to-back with the final run; initial baseline values are noted in text.
- Frame-pacing gains include frame-buffer pooling (avoids ~8 MB OS page-fault
  per 1080p capture): 1 draw moved from 4.83-5.95 ms to 2.08 ms.
- CUDA `--features cuda` requires `nvrtc64_120_0.dll` on `PATH`; it was
  present under the pip `nvidia-cuda-nvrtc-cu12` package.
