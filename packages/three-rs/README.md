<div align="center">

# three-rs

### A 1:1 Rust + `wgpu` port of Three.js — as a WebGPU engine for JS/TS

**100,000 instanced cubes in one draw call. One bulk `setMatricesFromFloat32Array`.**

[Repository](https://github.com/Yashhh999/three-rs) · [Live demo](https://yashhh999.github.io/three-rs/) · [Three.js comparison](https://yashhh999.github.io/three-rs/threejs.html)

</div>

`three-rs` re-implements the Three.js engine in pure Rust (`wgpu`) and exposes it
to JavaScript / TypeScript through a [`wasm-bindgen`](https://github.com/rustwasm/wasm-bindgen)
bridge. The API mirrors Three.js, so it drops into a web project the same way
Three.js does — but the render loop, scene graph, and GPU submission are native
Rust.

---

## Install

```bash
npm install three-rs
```

> **WebGPU required.** The engine renders with WebGPU. Enable it in your browser
> (Chrome/Edge: `chrome://flags` → *Unsafe WebGPU*).

## Quick start

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, InstancedMesh,
  BoxGeometry, MeshStandardMaterial, DirectionalLight, OrbitControls,
} from "three-rs";

const renderer = new WebGPURenderer();
await renderer.init(canvas);                 // async — attaches the WebGPU surface

const scene = new Scene();
scene.set_background(0x0b0b14);

const camera = new PerspectiveCamera(50, canvas.width / canvas.height, 0.1, 500);
camera.set_position(0, 6, 12);
camera.look_at(0, 0, 0);
scene.add_camera(camera);

// 100k cubes, ONE bulk upload, ONE draw call.
const instanced = new InstancedMesh(
  new BoxGeometry(0.12, 0.12, 0.12),
  new MeshStandardMaterial(0xccd6e8, 0.45, 0.35),
  100_000,
);
const matrices = new Float32Array(100_000 * 16);
// …fill column-major matrices…
instanced.set_matrices_from_float32_array(matrices);   // ← single JS→WASM copy
scene.add_instanced(instanced);

const sun = new DirectionalLight(0xfff2e0, 1.2);
sun.set_position(4, 8, 6);
scene.add_light(sun);

new OrbitControls(scene, camera).attach(canvas);       // drag + scroll

(function frame() {
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
})();
```

## API

| Class | Notes |
| --- | --- |
| `Scene` | `add`, `add_instanced`, `add_camera`, `add_light`, `set_background`, `mesh_count`, `dispose` |
| `WebGPURenderer` | `await init(canvas)`, `render(scene, camera)`, `set_size`, `dispose` |
| `PerspectiveCamera` | `set_fov/aspect/near/far`, `set_position`, `look_at`, `update_projection_matrix` |
| `BoxGeometry`, `SphereGeometry` | procedural, asset-free |
| `MeshStandardMaterial` | `set_color` |
| `Mesh` | `set_position`, `set_scale`, `set_rotation`, `set_instance_count` |
| `InstancedMesh` | **`set_matrices_from_float32_array`** (bulk), `count`, `set_position` |
| `DirectionalLight` | `set_position`, `set_cast_shadow` |
| `OrbitControls` | `attach(canvas)`, `set_target`, `update` |
| `GLTFLoader` | `parse(arrayBuffer)` → `Scene` (byte-slice, wasm-safe) |
| `Raycaster` | **`intersect_batch(origins, dirs)`** (SAH-BVH, one WASM call), `intersect_ray` |

### Zero-bottleneck batch methods

* **`InstancedMesh.set_matrices_from_float32_array(data)`** — uploads all
  instance matrices from a single `Float32Array` in **one** JS→WASM copy (not
  100k individual calls).
* **`Raycaster.intersect_batch(origins, dirs)`** — casts thousands of rays
  against the scene's **SAH BVH** in **one** WASM call, returning a
  `Float32Array` of nearest-hit distances.

### Memory

Every wrapper exposes **`dispose()`** (and `[Symbol.dispose]()` for
`using`/explicit-resource-management). Call it — or let `Scene.dispose()` — to
free the Rust arena slots and GPU resources; the JS GC does not see them.

## Builds

| Target | Path | Use |
| --- | --- | --- |
| `bundler` | `pkg/` | Vite / esbuild / webpack / npm |
| `web` | `pkg-web/` | direct `<script type="module">` ESM |

The `web` build exports a default `init` — `import init, { … } from "three-rs"; await init();`.

### Bundle size

`wasm-opt -Oz` (binaryen 134) shrinks the wasm, and the default features
(`gltf`, `controls`) ship only the glTF loader — `fbx`/`obj`/`stl`/`ply`/`hdr`/
`exr` are opt-in Cargo features.

| | raw | gzipped |
| --- | --- | --- |
| before `wasm-opt` | 3,062 KB | 927 KB |
| **after `wasm-opt -Oz`** | **2,145 KB** | **829 KB** |

Rebuild + optimize:

```bash
wasm-pack build crates/three-js --target bundler --release --no-opt --out-dir ../../packages/three-rs/pkg
wasm-opt -Oz packages/three-rs/pkg/three_js_bg.wasm -o packages/three-rs/pkg/three_js_bg.wasm
```

## From Rust

The bridge is the crate [`crates/three-js`](../../crates/three-js). Build it with:

```bash
wasm-pack build crates/three-js --target bundler --release --out-dir ../../packages/three-rs/pkg
```

## Performance

The engine behind this bridge is the same one that [beats Three.js r188](https://github.com/Yashhh999/three-rs#-performance-vs-threejs-r188--direct-comparison):
**1,484 FPS** at 100k instanced cubes (5.4× Three.js WebGL2), **2,313×** BVH
raycasting, **22×** device-resident CUDA. See the root [`BENCHMARKS.md`](../../BENCHMARKS.md).

---

**1:1 API. Native Rust. Dropped into your web project.**

*Authored by [Yash Gupta](https://github.com/Yashhh999). MIT OR Apache-2.0.*
