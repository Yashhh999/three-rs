# three-rs

A Rust and `wgpu` implementation of [Three.js](https://github.com/mrdoob/three.js)
(r188), targeting native Vulkan/DX12/Metal and WebAssembly/WebGPU.

![CI](https://github.com/Yashhh999/three-rs/actions/workflows/ci.yml/badge.svg)

[Live Demo](https://yashhh999.github.io/three-rs/) · [Playground](https://yashhh999.github.io/three-rs/playground.html) · [Editor](https://yashhh999.github.io/three-rs/editor.html) · [Rust API Docs](https://yashhh999.github.io/three-rs/api/index.html) · [Cookbook](COOKBOOK.md) · [Migration Guide](MIGRATION.md) · [Benchmarks](BENCHMARKS.md) · [TypeScript Package](packages/three-rs)

![three-rs live WebGPU demo: 100k instanced cubes with a telemetry overlay](docs/screenshot.png)

## Quick start

Rust, using the umbrella [`three-rs`](crates/three-rs) crate:

```rust
use three_rs::{BoxGeometry, BoxGeometryParameters, MeshStandardMaterial, Scene};

let mut scene = Scene::new();
let geometry = scene.world.insert_geometry(BoxGeometry::new(BoxGeometryParameters::new()));
let material = scene.world.insert_material(MeshStandardMaterial::new(Default::default()));
let mesh = scene.create_mesh(geometry, material);
scene.add(mesh);
scene.set_position(mesh, 0.0, 1.0, 0.0);
scene.update_matrix_world(true);
```

TypeScript, using the [`three-rs`](packages/three-rs) npm package:

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, InstancedMesh,
  BoxGeometry, MeshStandardMaterial,
} from "three-rs";

const renderer = new WebGPURenderer();
await renderer.init(canvas);                       // async WebGPU surface

const scene = new Scene();
const camera = new PerspectiveCamera(50, canvas.width / canvas.height, 0.1, 500);
camera.set_position(0, 6, 12);
camera.look_at(0, 0, 0);

const mesh = new InstancedMesh(
  new BoxGeometry(0.12, 0.12, 0.12),
  new MeshStandardMaterial(0xccd6e8, 0.45, 0.35),
  100_000,
);
mesh.set_matrices_from_float32_array(new Float32Array(100_000 * 16)); // one JS->WASM copy
scene.add_instanced(mesh);
renderer.render(scene, camera);
```

The live demo and npm package require WebGPU. Full runnable programs are in
[`crates/three-addons/examples/`](crates/three-addons/examples/) and
[`COOKBOOK.md`](COOKBOOK.md).

## Architecture

- **Generational-arena scene graph.** Objects live in a structure-of-arrays
  arena addressed by `Handle { index, generation }` handles. There is no
  `Rc<RefCell<T>>`; the renderer reads contiguous hot arrays
  (`world_matrices`, `bounding_spheres`, `visible`).
- **Zero-copy GPU buffers.** Every math value type is `#[repr(C)]`, `Copy`,
  `bytemuck::Pod`, and `bytemuck::Zeroable`, so vertex attributes, uniform
  blocks, and instance matrices upload with a single `queue.write_buffer`.
- **TSL-to-WGSL compiler, naga-validated.** Shaders are written in Three.js
  Shading Language, compiled to WGSL, and parsed and validated by
  [`naga`](https://github.com/gfx-rs/naga) before reaching the GPU.
- **Optional CUDA backend.** [`three-cuda`](crates/three-cuda) runs compute
  kernels on NVIDIA `sm_89` with a `rayon` CPU fallback.

## Benchmarks

RTX 4050 Laptop (sm_89), 1920×1080, Vulkan, `--release`, headless. Methodology
and hardware: [BENCHMARKS.md](BENCHMARKS.md).

> **v0.6.0 deep-audit pass:** the renderer was rewritten (single-pass storage
> prepass with `DrawPlan`s, state-sorted render list, cached material/geometry
> state, frame-buffer pooling, dirty-subtree world-matrix propagation).
> Paired before/after on the same GPU: 10k draws render throughput **3.77x**,
> 10k frame pacing **4.05x**, 1-draw pacing **2.86x**. Full table:
> [BENCHMARKS.md](BENCHMARKS.md) section 10.

| Scene | three-rs | Three.js WebGL2 | Three.js WebGPU |
| --- | ---: | ---: | ---: |
| 100k instanced PBR cubes | 1,121 FPS | 274 FPS | 141 FPS |
| 10k instanced PBR cubes | 3,039 FPS | 281 FPS | 141 FPS |
| 10k individual draws (render) | 247 FPS | 127 FPS | 49 FPS |
| 1 draw (render) | 4,425 FPS | 1,863 FPS | 144 FPS |
| SAH BVH raycast (100k tris, 10k rays) | 3.36 ms | 7.78 s (brute) | — |

> three-rs column re-measured 2026-12-30 on the v0.6.0 renderer (clean
> sequential `engine_bench instanced|render` runs, 1920x1080, RTX 4050
> Vulkan); Three.js r188 numbers are from the original paired session.
> CPU-bound figures vary with laptop clock state; the GPU-bound rows are
> stable across runs. The 100k-instanced row sits slightly below the v0.3.0
> figure: the v0.6.0 renderer optimizes the multi-draw path, and the
> single-draw instance stream is marginally slower (BENCHMARKS.md §10).

## Workspace crates

| Crate | Responsibility |
| --- | --- |
| [`three-math`](crates/three-math) | Vectors, matrices, quaternions, Euler angles, boxes, spheres, frusta, rays, colors |
| [`three-core`](crates/three-core) | Generational-arena scene graph, `Object3D`, `Scene`, cameras, `Raycaster` |
| [`three-geometries`](crates/three-geometries) | `BufferGeometry`, `BufferAttribute`, built-in primitives |
| [`three-materials`](crates/three-materials) | Material and texture classes |
| [`three-lights`](crates/three-lights) | Light sources and shadow mapping |
| [`three-animation`](crates/three-animation) | Animation clips, mixer, `Skeleton`, `SkinnedMesh` |
| [`three-tsl`](crates/three-tsl) | TSL node-graph to WGSL compiler |
| [`three-wgpu`](crates/three-wgpu) | WebGPU renderer: pipelines, bind groups, shadows, `winit` windowing |
| [`three-loaders`](crates/three-loaders) | GLTF/OBJ/FBX/STL/PLY/HDR/EXR loaders |
| [`three-addons`](crates/three-addons) | Controls, post-processing, helpers, headless harness |
| [`three-cuda`](crates/three-cuda) | Optional CUDA compute (sm_89), `rayon` CPU fallback |
| [`three-wasm`](crates/three-wasm) | Browser WebGPU demo (`wasm32`) |
| [`three-js`](crates/three-js) | `wasm-bindgen` bridge for the npm TypeScript package |
| [`three-rs`](crates/three-rs) | Umbrella crate re-exporting the core crates |

## Building and testing

Requirements: Rust 1.85+ (tested on 1.100.1).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --no-deps --workspace --exclude three-cuda   # API docs -> target/doc
```

Browser demo and npm package:

```bash
wasm-pack build crates/three-wasm --target web --release
wasm-pack build crates/three-js --target bundler --release --out-dir ../../packages/three-rs/pkg
```

## License

MIT OR Apache-2.0. Three.js (the upstream reference) is MIT licensed.
