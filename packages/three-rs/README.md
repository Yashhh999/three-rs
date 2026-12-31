# three-rs

A 1:1 Rust + `wgpu` port of Three.js, exposed to JavaScript and TypeScript as a
WebGPU engine through a [`wasm-bindgen`](https://github.com/rustwasm/wasm-bindgen)
bridge.

[Repository](https://github.com/Yashhh999/three-rs) · [Live demo](https://yashhh999.github.io/three-rs/) · [Three.js comparison](https://yashhh999.github.io/three-rs/threejs.html)

The API mirrors Three.js, so it fits into a web project the same way Three.js
does, but the render loop, scene graph, and GPU submission are native Rust.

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

// 100k cubes, one bulk upload, one draw call.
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

### Core

| Class | Notes |
| --- | --- |
| `Scene` | `add`, `add_instanced`, `add_camera`, `add_light`, `add_object`, `add_group`, `create_group`, `add_texture`, `set_background`, `set_fog`, `get_object_by_name`, `traverse`, `mesh_count`, `object_count`, `dispose` |
| `WebGPURenderer` | `await init(canvas)`, `render(scene, camera)`, `render_composed(scene, camera, composer, delta)`, `present()`, `set_size`, `set_clear_color`, `dispose` |
| `PerspectiveCamera` | `set_fov/aspect/near/far`, `set_position`, `look_at`, `update_projection_matrix` |
| `OrbitControls` | `attach(canvas)`, `set_target`, `update` |
| `GLTFLoader` | `parse(arrayBuffer)` → `Scene` (byte-slice, wasm-safe) |
| `Raycaster` | `intersect_batch(origins, dirs)` (SAH-BVH, one WASM call), `intersect_ray` |

### Scene hierarchy

| Class | Notes |
| --- | --- |
| `Object3D` | `add` (Object3D/Group), `add_mesh`, `add_instanced_mesh`, `add_camera`, `add_light`, `remove`, `traverse(cb)`, `set_position`, `set_rotation`, `set_scale`, `set_scale_uniform`, `set_visible`, `visible`, `look_at`, `set_name`, `name`, `world_position`, `child_count`, `dispose` |
| `Group` | extends `Object3D` (`ObjectKind::Group`) |

### Geometries

| Class | Notes |
| --- | --- |
| `BufferGeometry` | `set_attribute_f32/u32/u16`, `set_index_u32/u16`, `compute_vertex_normals`, `compute_bounding_sphere/box`, `set_draw_range`, `add_group`, `translate`, `rotate_x`, `scale`, `center`, `vertex_count`, `index_count`, `dispose` |
| `BoxGeometry`, `SphereGeometry` | procedural, asset-free |
| `PlaneGeometry` | `(width, height, widthSegments?, heightSegments?)` |
| `CylinderGeometry` | all args optional (Three.js defaults) |
| `TorusGeometry` | all args optional (Three.js defaults) |

All primitives **extend** `BufferGeometry`, so they inherit the full attribute /
index surface and are accepted anywhere a `BufferGeometry` is.

### Materials & textures

| Class | Notes |
| --- | --- |
| `Material` | base: `set_map`, `set_opacity`, `set_wireframe`, `dispose` |
| `MeshStandardMaterial` | extends `Material`: `set_color`, `set_roughness`, `set_metalness`, `set_emissive`, `set_emissive_intensity` |
| `MeshBasicMaterial` | extends `Material`: `set_color` (unlit) |
| `MeshPhysicalMaterial` | extends `Material`: `set_clearcoat`, `set_transmission`, `set_ior`, `set_thickness`, `set_sheen`, ... |
| `ShaderMaterial` | extends `Material`: WGSL `set_vertex_shader` / `set_fragment_shader`, `set_uniform_float/int/bool/vec3/vec4/color/mat4`, `set_define` |
| `Texture` | `set_color_space`, `set_wrap_repeat/clamp`, `set_flip_y`, `set_repeat`, `set_offset`, `set_rotation`, `set_needs_update`, `dispose` |
| `TextureLoader` | `load_from_bytes(uint8Array)`, `await load_from_url(url)` (fetch + decode) |

`Mesh` / `InstancedMesh` accept **any** geometry × **any** material:

```ts
const mesh = new Mesh(new PlaneGeometry(2, 2), new MeshBasicMaterial(0xff0000));
const glass = new Mesh(new TorusGeometry(0.5, 0.2), new MeshPhysicalMaterial(0xffffff, 0.1, 0.0));
glass.material; // extends Material
```

### Lights & shadows

| Class | Notes |
| --- | --- |
| `Light` | base: `set_position`, `set_color`, `set_intensity`, `set_cast_shadow`, `cast_shadow`, `dispose` |
| `DirectionalLight` | extends `Light` |
| `AmbientLight` | extends `Light` |
| `PointLight` | extends `Light`: `set_distance`, `set_decay` |
| `SpotLight` | extends `Light`: `set_angle`, `set_penumbra`, `set_distance`, `set_decay` |
| `HemisphereLight` | extends `Light`: `set_ground_color` |

`Mesh` / `InstancedMesh` expose `set_receive_shadow` / `receive_shadow` (API
parity). The renderer honours the light-side `cast_shadow` flag and applies
shadows to every object (the arena `Object3D` has no per-object receive flag).

### Animation

| Class | Notes |
| --- | --- |
| `AnimationClip` | `add_track(name, times, values, value_size)`, `duration`, `track_count`, `name`, `uuid`, `dispose` |
| `AnimationMixer` | `clip_action(clip)`, `update(dt)`, `set_time`, `time`, `time_scale`, `set_time_scale`, `stop_all_action`, `action_count`, `static with_root(node)`, `dispose` |
| `AnimationAction` | `play`, `stop`, `reset`, `is_running`, `is_scheduled`, `set_loop(mode, reps)`, `loop_mode`, `repetitions`, `set_effective_weight`, `weight`, `set_effective_time_scale`, `time_scale`, `time`, `set_time`, `set_paused`, `paused`, `set_enabled`, `enabled`, `set_clamp_when_finished`, `clamp_when_finished`, `fade_in`, `fade_out`, `dispose` |

> **Write-back limitation:** `three-animation`'s `PropertyMixer` writes to an
> internal `bound_value` seam, not the scene graph. The bridge exposes the full
> mixer / action API, but keyframe tracks do not yet mutate scene objects;
> wiring `PropertyBinding` to the arena is an engine-side task.

### Post-processing

| Class | Notes |
| --- | --- |
| `EffectComposer` | `new EffectComposer(renderer, scene, camera)` (scene render pass at index 0), `add_bloom_pass(strength, radius, threshold)`, `add_output_pass()`, `remove_pass`, `set_pass_enabled`, `pass_count`, `render(delta)`, `set_size`, `set_pixel_ratio`, `dispose` |
| `UnrealBloomPass` | `new UnrealBloomPass(strength, radius, threshold)`, `set_strength`, `set_radius`, `set_threshold`, `dispose` |
| `OutputPass` | `new OutputPass()`, `set_tone_mapping(mode)`, `set_output_color_space(srgb)`, `set_exposure`, `dispose` |

```ts
const composer = new EffectComposer(renderer, scene, camera);
composer.add_bloom_pass(0.9, 0.5, 0.8);
composer.add_output_pass();
renderer.render_composed(scene, camera, composer, delta);
```

### Batch methods

* `InstancedMesh.set_matrices_from_float32_array(data)` — uploads all instance
  matrices from a single `Float32Array` in one JS→WASM copy (not 100k individual
  calls).
* `Raycaster.intersect_batch(origins, dirs)` — casts thousands of rays against
  the scene's SAH BVH in one WASM call, returning a `Float32Array` of
  nearest-hit distances.

### Readback

* `renderer.read_pixels_async()` — returns a `Promise<Uint8Array>` of
  tightly-packed RGBA8 pixels (Three.js `readRenderTargetPixelsAsync` parity).
  The single-threaded wasm main thread cannot block on the GPU, so the
  synchronous `read_pixels()` returns an error on wasm; use the async form for
  screenshots and benchmarks. Native `read_pixels()` is unchanged.

### Memory

Every wrapper exposes `dispose()` (and `[Symbol.dispose]()` for
`using`/explicit-resource-management). Call it — or let `Scene.dispose()` — to
free the Rust arena slots and GPU resources; the JS GC does not see them.

## Builds

| Target | Path | Use |
| --- | --- | --- |
| `bundler` | `pkg/` | Vite / esbuild / webpack / npm |
| `web` | `pkg-web/` | direct `<script type="module">` ESM |

The `web` build exports a default `init` — `import init, { … } from "three-rs"; await init();`.

### Bundle size

`wasm-opt -Oz` (binaryen) shrinks the wasm, and the default features
(`gltf`, `controls`) ship only the glTF loader — `fbx`/`obj`/`stl`/`ply`/`hdr`/
`exr` are opt-in Cargo features.

| | raw | gzipped |
| --- | --- | --- |
| before `wasm-opt` | 8,153,597 B (7,963 KB) | 2,010,522 B (1,963 KB) |
| after `wasm-opt -Oz` | 3,880,507 B (3,790 KB) | 1,550,694 B (1,514 KB) |

> **v0.7.0 hardening note:** the release profile is now size-tuned
> (`opt-level = "z"`, fat LTO, `codegen-units = 1`) and the `image` crate's
> codecs are target-gated (wasm32: PNG + JPEG only). The optimized wasm is
> 3,880,507 B raw / 1,550,694 B gzipped, down from 5,067,684 B / 1,920,456 B
> (-23.4% raw, -19.3% gzipped). The pre-`wasm-opt` binary is larger than the
> v0.8.0 build because `opt-level = "z"` keeps more functions (less inlining),
> which inflates the `name` section; `wasm-opt -Oz` strips it.
>
> The 450 KB gzipped target was not met: `wgpu` + `naga` + the three-rs bridge
> dominate the bundle, and the `image` codec gating is only partially effective
> because `three-materials` also depends on `image` with default features
> (Cargo feature unification re-enables the codecs on wasm32).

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

The engine behind this bridge was measured against [Three.js r188](https://github.com/Yashhh999/three-rs#-performance-vs-threejs-r188--direct-comparison):
1,121 FPS at 100k instanced cubes (4.1x Three.js WebGL2), 247 FPS at 10k
individual draws (1.9x WebGL2), 2,313x BVH raycasting, and 22x
device-resident CUDA. See the root [`BENCHMARKS.md`](../../BENCHMARKS.md)
for the full results.

---

*Authored by [Yash Gupta](https://github.com/Yashhh999). MIT OR Apache-2.0.*
