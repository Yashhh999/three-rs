# three-rs

**A high-performance, 1:1 Rust + `wgpu` rewrite of [Three.js](https://github.com/mrdoob/three.js) r188.**

`three-rs` re-implements the Three.js engine — math, scene graph, geometries,
materials, lights, animation, the TSL shading-language compiler and a full
`wgpu` renderer — in pure Rust, with a generational-arena scene graph,
zero-copy GPU buffers and native WGSL code generation.

> ## 🚀 [Try the Live WebGPU Demo in Your Browser](https://Yashhh999.github.io/three-rs/)
>
> **100,000 instanced PBR cubes in a single `draw_indexed` call — rendering live
> WebGPU on GitHub Pages right now.** Drag to orbit, scroll to zoom, and switch
> between four procedural scenes (**100k cubes · PBR + IBL · cascaded shadows ·
> morph targets**) with a real-time FPS / frame-time / draw-call / adapter HUD.
> **Uncapped render loop** (MessageChannel, not rAF) shows true throughput, with
> a **Loop** toggle (Uncapped ↔ Smooth) and **VSync** toggle.
>
> ⚖ **[Compare with Three.js r188 ↗](https://Yashhh999.github.io/three-rs/threejs.html)** — the *same* 100k-cube wave rendered by Three.js's own `WebGPURenderer`. Open both tabs side by side.
>
> No install, no assets, no build — just a browser with WebGPU.
>
> **wasm bundle: 830 KB raw · ≈232 KB gzipped** · source: [`crates/three-wasm`](crates/three-wasm) · page: [`docs/index.html`](docs/index.html)

![three-rs live WebGPU demo — 100k instanced cubes in one draw call, with the FPS / draw-call / adapter HUD](docs/screenshot.png)

```
three-rs
├── crates/
│   ├── three-math        # Vector2/3/4, Matrix3/4, Quaternion, Euler, Frustum, ...
│   ├── three-core        # Arena scene graph, Object3D, Scene, Cameras, Raycaster
│   ├── three-geometries  # BufferGeometry, BufferAttribute, primitives
│   ├── three-materials   # Standard/Physical/Basic/... materials + textures
│   ├── three-lights      # Directional/Point/Spot/Hemisphere/RectArea/Ambient
│   ├── three-animation   # AnimationClip/Action/Mixer, Skeleton, SkinnedMesh
│   ├── three-tsl         # TSL AST -> WGSL compiler, naga-validated
│   ├── three-wgpu        # WebGPU renderer: pipelines, bind groups, shadows, winit
│   ├── three-loaders     # GLTF/OBJ/FBX/STL/PLY/HDR/EXR loaders
│   ├── three-addons      # Controls, post-processing, helpers, headless harness
│   ├── three-cuda        # Optional CUDA compute (sm_89), rayon CPU fallback
│   └── three-wasm        # Browser WebGPU demo (wasm32) + GitHub Pages live site
└── .three-rs/            # Orchestration control plane (state, contracts, tasks)
```

The 15 reference examples live in
[`crates/three-addons/examples/`](crates/three-addons/examples/).

## Status — v0.5.0 RELEASED 🛠️

| Wave | Scope | Status |
| --- | --- | --- |
| 0 | Workspace scaffold + frozen contracts | ✅ passed |
| 1 | Math, core, geometries, materials, lights, animation | ✅ |
| 2 | TSL compiler + `wgpu` renderer | ✅ |
| 3 | Loaders, controls, post-processing, visual parity | ✅ |
| 4 | Docs, release `v0.1.0` | ✅ **released** |
| 5 | v0.2.0 parity pass — 50-agent swarm | ✅ **released** |
| 6 | v0.3.0 performance — zero-allocation render loop, device-resident CUDA, SAH BVH | ✅ **released** |
| 7 | v0.4.0 browser — full `wasm32-unknown-unknown` WebGPU port + live GitHub Pages demo | ✅ **released** |
| 8 | **v0.5.0 usability** — JS/TS NPM bridge, drag-drop `.glb` viewer, modular features, `wasm-opt -Oz`, crates.io umbrella, egui HUD, cookbook | ✅ **released** |

**v0.5.0: 13 crates · ~270k lines · 3,800+ tests · 0 failures · 0 warnings · live demo + NPM package.**

> **v0.5.0 usability & ecosystem release.**
> * **JS/TS NPM bridge** — `npm install three-rs` exposes the engine as a
>   Three.js-style TS API (`Scene`, `WebGPURenderer`, `InstancedMesh`,
>   `Raycaster`, …) via `wasm-bindgen`. See [`packages/three-rs`](packages/three-rs).
> * **Drag-and-drop `.glb`/`.gltf` viewer** in the live demo — drop your own
>   model, auto-framed with orbit controls + mesh/tri/material stats.
> * **Modular Cargo features** — `default = ["gltf","controls"]`; heavier
>   loaders (`fbx`/`obj`/`stl`/`ply`/`hdr`/`exr`) are opt-in.
> * **`wasm-opt -Oz`** shrinks the NPM wasm to **829 KB gzipped** (from 927 KB).
> * **crates.io umbrella crate** `crates/three-rs` (`cargo package` clean).
> * **`PointerLockControls` + `egui_hud` example** for game-dev basics.
> * **[`COOKBOOK.md`](./COOKBOOK.md)** — 5 side-by-side Three.js → three-rs recipes.

### 🌐 v0.4.0 — runs in the browser

The whole engine now compiles for `wasm32-unknown-unknown` and renders real
WebGPU in a browser tab. A new [`crates/three-wasm`](crates/three-wasm) `cdylib`
mounts an interactive, orbitable demo into a `<canvas>` and is deployed to
**[github.io/three-rs](https://Yashhh999.github.io/three-rs/)**.

* **Async WebGPU init** — `WebGpuRenderer::from_surface` / `Device::new_async`
  `.await` the adapter/device requests (no `pollster::block_on`, which panics on
  wasm); the surface attaches to an HTML `<canvas>` via `SurfaceTarget::Canvas`.
* **Zero-panic portability** — `web_time` replaces `std::time` (UUID seeding,
  timers), `rayon`/`std::fs` are gated behind native with clean sequential /
  byte-slice fallbacks, and the discrete-GPU adapter selection is preserved.
* **Live demo** — 4 procedural scenes, orbit + zoom, a real-time HUD, and a
  friendly WebGPU-unavailable banner. Verified in headless Chrome: **0 console
  errors, 0 panics, non-blank canvas, all 4 scenes render.**

### ⚡ Performance vs Three.js r188 — direct comparison

**RTX 4050 Laptop (sm_89) · 1920×1080 · Vulkan · identical scenes.**
three-rs render throughput vs Three.js per-frame (readback). Full telemetry:
[`BENCHMARKS.md`](./BENCHMARKS.md).

| Benchmark | **three-rs v0.3.0** | Three.js WebGL2 | Three.js WebGPU | three-rs advantage |
| --- | ---: | ---: | ---: | ---: |
| **100k instanced PBR cubes** | **1,484 FPS** | 274 FPS | 141 FPS | **5.4× / 10.5×** |
| **10k instanced PBR cubes** | **3,094 FPS** | 281 FPS | 141 FPS | **11× / 22×** |
| **10k individual draws** (render) | **182 FPS** | 127 FPS | 49 FPS | **1.4× / 3.7×** |
| **10k individual draws** (frame pacing) | **96.6 FPS** | 127 FPS | 49 FPS | WebGL2 parity · 2× WebGPU |
| **1 draw** (render) | **4,009 FPS** | 1,863 FPS | 144 FPS | **2.2× / 28×** |
| **SAH BVH raycast** (100k tris × 10k rays) | **3.36 ms** | 7.78 s (brute) | — | **2,313×** |
| **CUDA `sm_89` morph** vs `rayon` | **22×** | — | — | device-resident GPU |
| **CPU `Matrix4` multiply** | **300 M ops/s** | — | — | native Rust |

**One `draw_indexed` call for 100k cubes.** Not 100,000. Not 6,000. *One.*

👉 Full launch post: [`LAUNCH.md`](./LAUNCH.md).

* Repository: <https://github.com/Yashhh999/three-rs>
* **Live demo: <https://Yashhh999.github.io/three-rs/>** 🌐
* Release: <https://github.com/Yashhh999/three-rs/releases/tag/v0.4.1>
* Previous: <https://github.com/Yashhh999/three-rs/releases/tag/v0.3.0>
* Live state: [`.three-rs/STATE.json`](.three-rs/STATE.json) ·
  Architectural log: [`.three-rs/JOURNAL.md`](.three-rs/JOURNAL.md)

## Architecture

### Generational arena scene graph (no `Rc<RefCell<T>>`)

Three.js uses a prototype-based object graph. `three-rs` replaces it with a
**structure-of-arrays arena** addressed by generational handles:

```rust
let mut scene = Scene::new();
let geometry = scene.world.insert_geometry(BoxGeometry::new(BoxGeometryParameters::new()));
let material = scene.world.insert_material(MeshStandardMaterial::new(Default::default()));
let mesh = scene.create_mesh(geometry, material);
scene.add(mesh);
scene.set_position(mesh, 0.0, 1.0, 0.0);
scene.update_matrix_world(true);
```

* `Handle { index: u32, generation: u32 }` — `index` is a direct SoA array index;
  `generation` prevents ABA reuse.
* `Object3D` lives inline in `Arena<Object3D>` (graph traversal is pointer-chasing
  by nature); the renderer iterates contiguous SoA hot arrays
  (`world_matrices`, `bounding_spheres`, `dirty`, `visible`).
* Mutation is always explicit through `&mut World` — the borrow checker is an
  ally, not an obstacle.

### Zero-copy GPU buffers

Every mathematical value type is `#[repr(C)]`, `Copy`, `bytemuck::Pod`,
`bytemuck::Zeroable`, so vertex attributes, uniform blocks and instance matrices
upload with a single `queue.write_buffer` — no marshalling, no copies.

### Native WGSL via TSL

```text
   user code                 three-tsl                  GPU
────────────────   ─────────────────────────   ────────────────
   uv().mul(2)  ──►  NodeExpr::Mul(Uv, 2)  ──►  WGSL source
   .sin()       ──►  NodeExpr::Sin(...)    ──►       │
   .to_color()  ──►  Shader { vert, frag } ──►  naga::Validator
                                                (parse_str + validate)
                                                     │
                                              wgpu::ShaderModule
```

Every shader that leaves `three-tsl` has been parsed and validated by
[`naga`] — no GPU hardware is required to catch shader bugs.

### Renderer pipeline

```text
Scene + Camera
      │
      ▼
┌────────────────┐   ┌──────────────────┐   ┌───────────────────┐
│  RenderList    │──►│  PipelineCache   │──►│  BindGroupCache   │
│  (opaque +     │   │  material hash + │   │  uniform buffers  │
│   transparent, │   │  vertex layout + │   │  textures + samplers
│   frustum      │   │  target format   │   │                   │
│   culled,      │   └──────────────────┘   └───────────────────┘
│   sorted)      │                                    │
└────────────────┘                                    ▼
                                            ┌───────────────────┐
                                            │  ShadowPass       │
                                            │  (cascades / cube)│
                                            └───────────────────┘
                                                       │
                                                       ▼
                                            ┌───────────────────┐
                                            │  RenderPass       │
                                            │  MSAA + depth     │
                                            └───────────────────┘
                                                       │
                                                       ▼
                                            ┌───────────────────┐
                                            │  RenderTarget     │
                                            │  (ping-pong /     │
                                            │   screen)         │
                                            └───────────────────┘
```

## Crate map

| Crate | Upstream Three.js | LoC | Tests |
| --- | --- | ---: | ---: |
| [`three-math`](crates/three-math) | `src/math/*` | 24,227 | 329 |
| [`three-core`](crates/three-core) | `src/core/*`, `src/scenes/*`, `src/cameras/*` | 15,703 | 234 |
| [`three-geometries`](crates/three-geometries) | `src/geometries/*`, `BufferGeometry` | 20,108 | 336 |
| [`three-materials`](crates/three-materials) | `src/materials/*`, `src/textures/*` | 19,307 | 377 |
| [`three-lights`](crates/three-lights) | `src/lights/*` | 5,715 | 125 |
| [`three-animation`](crates/three-animation) | `src/animation/*`, `Skeleton`, `SkinnedMesh` | 14,725 | 291 |
| [`three-tsl`](crates/three-tsl) | `src/nodes/*` | 44,597 | 665 |
| [`three-wgpu`](crates/three-wgpu) | `WebGPURenderer.js`, `renderers/common/*` | 38,423 | 558 |
| [`three-loaders`](crates/three-loaders) | `examples/jsm/loaders/*` | 28,837 | 419 |
| [`three-addons`](crates/three-addons) | `examples/jsm/{controls,postprocessing,helpers}` | 33,492 | 291 |
| [`three-cuda`](crates/three-cuda) | (extension) CUDA `sm_89` kernels | 8,794 | 130 |
| **Total** | | **253,928** | **3,751** |

## Feature comparison vs. Three.js r188

| Feature | Three.js r188 | three-rs |
| --- | --- | --- |
| Math (Vector/Matrix/Quaternion/Euler/Frustum/Ray/Color) | ✅ | ✅ 1:1 |
| Scene graph (Object3D/Scene/Layers) | ✅ | ✅ arena-based |
| Cameras (Perspective/Orthographic/Array/Cube/Stereo) | ✅ | ✅ |
| Geometries (all 22 primitives + Shape/Extrude) | ✅ | ✅ |
| Materials (17 types) | ✅ | ✅ |
| Textures (Texture/Data/Cube/Canvas/Video) | ✅ | ✅ |
| Lights (7 types + shadows + CSM) | ✅ | ✅ |
| Animation (Clip/Track/Mixer/Skeleton/SkinnedMesh) | ✅ | ✅ `Send + Sync` mixer |
| TSL shading language | ✅ | ✅ naga-validated PBR/IBL/clearcoat/transmission/fog/shadows |
| WebGPU renderer | ✅ | ✅ MSAA, HDR, tone-mapping, multi-draw-indirect |
| Windowing (`winit` surface + input) | ✅ | ✅ `WindowedRenderer` |
| GLTF/OBJ/FBX/STL/PLY/HDR/EXR loaders | ✅ | ✅ |
| Controls / post-processing / helpers | ✅ | ✅ Orbit/Trackball/Fly/Transform, Bloom/SSAO/SMAA/Output |
| CUDA compute backend (optional) | ❌ | ✅ `three-cuda` (`sm_89`, rayon fallback) |
| Headless PNG export + visual parity | ❌ | ✅ (extension) |
| Deterministic rendering | ❌ | ✅ (extension) |
| Reference examples | ❌ | ✅ 15 (interactive + `--headless`) |

## Building

```bash
# Requirements: Rust 1.85+ (tested on 1.100.1)

cargo check --workspace          # Wave 0 gate
cargo test --workspace           # all tests
cargo clippy --workspace -- -D warnings
```

### Verification gates

| Gate | Command |
| --- | --- |
| 0 | `cargo check --workspace` |
| 1 | `cargo test -p three-math -p three-core -p three-geometries -p three-materials -p three-lights -p three-animation` |
| 2 | `cargo test -p three-tsl -p three-wgpu` |
| 3 | `cargo test --workspace --all-targets` + `cargo clippy --workspace -- -D warnings` |
| 4 | `git push origin main --tags` |

Record a gate result:

```bash
python .three-rs/tools/gate.py gate1
```

### Headless rendering

`three-wgpu` creates offscreen adapters (Vulkan `llvmpipe`/`lavapipe`, D3D12
WARP, or Metal) and reads back pixels for PNG export — no display required.

```rust
let mut harness = HeadlessHarness::new(1920, 1080)?;
let report = harness.capture("damaged_helmet_gltf", &scene, &camera)?;
assert!(report.non_blank);
assert!(report.deterministic);
```

## Examples

15 headless reference scenes are **delivered** (see
[`crates/three-addons/examples/README.md`](crates/three-addons/examples/README.md)):
`damaged_helmet_gltf`, `pbr_spheres_ibl`, `instanced_cubes_100k`,
`skinned_animation`, `cascaded_shadows`, `bloom_postprocessing`, `fog_tonemapping`,
`morph_targets`, `raycaster_picking`, `text_geometry`, `points_particles`,
`lines_dashed`, `cube_camera_refraction`, `room_environment`, `headless_triangle`.

```bash
cargo run -p three-addons --example <name>            # interactive (winit)
cargo run -p three-addons --example <name> -- --headless   # PNG export
cargo test -p three-addons --examples                 # 46 acceptance tests
```

## Development

This repository is generated by an autonomous 50-agent orchestration pipeline.
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the rules that keep the swarm
conflict-free, and [`.three-rs/CONTRACTS.md`](.three-rs/CONTRACTS.md) for the
frozen cross-crate API.

Useful tools:

```bash
python .three-rs/tools/gen_tasks.py     # regenerate the 50 task specs
python .three-rs/tools/loc.py           # per-crate LoC accounting
python .three-rs/tools/find_owner.py <path>   # which agent owns a file
python .three-rs/tools/gate.py <gate>   # run + record a verification gate
```

## License

MIT OR Apache-2.0. Three.js (the upstream reference) is MIT licensed.
