# three-rs Cookbook

Five copy-pasteable Three.js → three-rs recipes. `three-rs` is a 1:1 Rust
+ `wgpu` port of [Three.js](https://github.com/mrdoob/three.js) r188: the same
class names, the same scene-graph semantics, but a generational-arena scene
graph addressed by typed handles instead of `Rc<RefCell<T>>`.

## How to read this

Each recipe is side-by-side: the Three.js reference (top, `js`) and the idiomatic
three-rs port (bottom, `rust`). Where a WebAssembly / TS bridge exists
(`packages/three-rs`, a `wasm-bindgen` build of the engine) the equivalent is
shown in `ts`. The JavaScript is the reference; the Rust is what you compile.

```text
Three.js (js)          three-rs (rust)              TS bridge (ts)
──────────────         ──────────────────           ──────────────
new THREE.Scene()  →   Scene::new()             →   new Scene()
scene.add(mesh)    →   scene.add(mesh)          →   scene.add(mesh)
renderer.render()  →   renderer.render()         →   renderer.render()
```

### Crate map

| Crate | Provides |
| --- | --- |
| `three-math` | `Color`, `Vector2/3/4`, `Matrix4`, `Quaternion`, `Euler` |
| `three-core` | `Scene`, `Object3D`, `Camera`/`CameraKind`, `Raycaster`, handles |
| `three-geometries` | `BufferGeometry`, `BoxGeometry`, `InstancedBufferGeometry`, `Bvh`, `Attribute` |
| `three-materials` | `MeshStandardMaterial`, `MeshBasicMaterial`, … |
| `three-animation` | `AnimationClip`, `AnimationMixer`, `AnimationAction`, `Skeleton` |
| `three-loaders` | `GltfLoader`, `ObjLoader`, … |
| `three-tsl` | TSL node AST → WGSL compiler, naga-validated |
| `three-wgpu` | `WebGpuRenderer`, `WindowedRenderer`, `RendererConfig`, render loop |

A minimal `Cargo.toml` for these recipes:

```toml
[dependencies]
three-math       = { path = "crates/three-math" }
three-core       = { path = "crates/three-core" }
three-geometries = { path = "crates/three-geometries" }
three-materials  = { path = "crates/three-materials" }
three-animation  = { path = "crates/three-animation" }
three-loaders    = { path = "crates/three-loaders" }
three-tsl        = { path = "crates/three-tsl" }
three-wgpu       = { path = "crates/three-wgpu" }
```

> Handles, not objects. `scene.create_mesh(...)` returns a `MeshHandle`
> (a `Copy` generational index), not an owned object. Mutate through
> `scene.mesh_mut(h)`, `scene.object_mut(h.into())`, `scene.camera_mut(h)`, …
> and call `scene.add(h)` to parent it. `MeshHandle` / `CameraHandle` /
> `LightHandle` all convert into `ObjectHandle` with `.into()`.

---

## 1. Hello Rotating Cube (Windowed + WebGPU)

A single PBR cube spinning in a native `winit` window, plus the headless
(offscreen) and browser/wasm equivalents.

### Three.js

```js
import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0a14);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0, 0, 4);

const geometry = new THREE.BoxGeometry(1, 1, 1);
const material = new THREE.MeshStandardMaterial({
  color: 0xccd6e8, roughness: 0.45, metalness: 0.35,
});
const cube = new THREE.Mesh(geometry, material);
scene.add(cube);

const light = new THREE.DirectionalLight(0xfff2e0, 1.5);
light.position.set(3, 5, 4);
scene.add(light);

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

renderer.setAnimationLoop((t) => {
  cube.rotation.y = t * 0.001;
  renderer.render(scene, camera);
});
```

### three-rs — native window (`winit` + `WebGpuRenderer`)

`WindowedRenderer` is the winit/wgpu window half of `WebGpuRenderer`: `run()`
drives a `winit` event loop and presents `WebGpuRenderer::render` into a
`wgpu::Surface` swapchain (rendering offscreen with MSAA, then blitting the
resolved image). The frame callback is `'static`, so it *owns* the `Scene`;
the handles (`mesh`, `camera`) are `Copy`.

```rust
use three_core::{Background, CameraKind, LightKind, Scene};
use three_geometries::{BoxGeometry, BoxGeometryParameters};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_wgpu::{WindowedRenderer, WindowedRendererConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Scene + one cube.
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0a_0a_14)));

    let geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    let geometry = scene.world.insert_geometry(geometry);
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0xcc_d6_e8),
        roughness: 0.45,
        metalness: 0.35,
        ..Default::default()
    });
    let material = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry, material);
    scene.add(mesh);

    // 2. Perspective camera + a key light (PBR needs a light).
    let camera = scene.create_camera();
    {
        let cam = scene.camera_mut(camera);
        cam.kind = CameraKind::Perspective { fov: 50.0, aspect: 16.0 / 9.0 };
        cam.near = 0.1;
        cam.far = 100.0;
    }
    scene.set_position(camera, 0.0, 0.0, 4.0);
    scene.look_at(camera, Vector3::ZERO);
    scene.add(camera);

    let key = scene.create_light();
    scene.light_mut(key).kind = LightKind::Directional;
    scene.light_mut(key).intensity = 1.5;
    scene.set_position(key, 3.0, 5.0, 4.0);
    scene.add(key);

    // 3. Windowed renderer + render loop.
    let mut window = WindowedRenderer::new(WindowedRendererConfig {
        title: "three-rs — rotating cube".into(),
        width: 1280,
        height: 720,
        ..Default::default()
    });
    let mut last = std::time::Instant::now();
    window.set_frame_callback(move |w| {
        // The renderer is created lazily on the first frame, so set the clear
        // colour here (before `run()` the inner WebGpuRenderer does not exist).
        w.set_clear_color(Color::new_hex(0x0a_0a_14), 1.0);
        let now = std::time::Instant::now();
        let dt = now.duration_since(last).as_secs_f32();
        last = now;

        scene.object_mut(mesh.into()).rotate_y(dt); // spin the cube
        scene.update_matrix_world(true);
        let camera_world = scene.object(camera.into()).matrix_world;
        scene.camera_mut(camera).update_projection_matrix();
        scene.camera_mut(camera).update_matrix_world_inverse(&camera_world);

        if w.render_frame(&scene, scene.camera(camera)).is_ok() {
            w.request_redraw(); // continuous animation
        }
    });
    window.run()?;
    Ok(())
}
```

### three-rs — headless / offscreen (`WebGpuRenderer::new_headless`)

The same scene, rendered offscreen and read back as a `Frame` (this is what
the visual-parity harness and `cargo test` use — no window, no display server).
Shares recipe 1's scene; only the render loop differs.

```rust
use three_core::{CameraHandle, Scene};
use three_math::Color;
use three_wgpu::{Frame, RendererError, WebGpuRenderer};

fn render_once(scene: &mut Scene, camera: CameraHandle) -> Result<Frame, RendererError> {
    let mut renderer = WebGpuRenderer::new_headless(1280, 720)?;
    renderer.set_clear_color(Color::new_hex(0x0a_0a_14), 1.0);

    // The caller must update the world matrices and the camera before render.
    scene.update_matrix_world(true);
    let camera_world = scene.object(camera.into()).matrix_world;
    scene.camera_mut(camera).update_projection_matrix();
    scene.camera_mut(camera).update_matrix_world_inverse(&camera_world);

    renderer.render(scene, scene.camera(camera))?;
    renderer.capture_frame() // RGBA8 readback: frame.rgba, frame.width/height
}
```

### TS bridge — browser WebGPU (`packages/three-rs`)

The `wasm-bindgen` build exposes the same engine as ES classes. `WebGPURenderer`
is async: `await renderer.init(canvas)` before the first `render`.

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, Mesh,
  BoxGeometry, MeshStandardMaterial, DirectionalLight,
} from "three-rs/pkg/three_js.js";

async function main(): Promise<void> {
  const canvas = document.getElementById("canvas") as HTMLCanvasElement;
  const renderer = new WebGPURenderer();
  await renderer.init(canvas);

  const scene = new Scene();
  scene.set_background(0x0a_0a_14);

  const camera = new PerspectiveCamera(50, canvas.width / canvas.height, 0.1, 100);
  camera.set_position(0, 0, 4);
  camera.look_at(0, 0, 0);
  scene.add_camera(camera);

  const cube = new Mesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial(0xccd6e8, 0.45, 0.35));
  scene.add(cube);

  const light = new DirectionalLight(0xfff2e0, 1.5);
  light.set_position(3, 5, 4);
  scene.add_light(light);

  const frame = (t: number): void => {
    cube.set_rotation(t / 1000, t / 1000, 0);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
void main();
```

> Rust-on-wasm. The same browser path in pure Rust uses
> `WebGpuRenderer::from_surface(&instance, surface, config).await` with a
> `wgpu::SurfaceTarget::Canvas(canvas)` surface — see `crates/three-wasm/src/lib.rs`.

---

## 2. Load & Animate a `.glb` Model

`GltfLoader::parse(bytes)` parses GLB *or* glTF JSON. Each glTF scene is a full
`Scene` (with its own `World`), so you render the loaded scene directly rather
than reparenting handles across arenas.

### Three.js

```js
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0, 1, 5);

new GLTFLoader().load('model.glb', (gltf) => {
  scene.add(gltf.scene);                       // the model's root
  const mixer = new THREE.AnimationMixer(gltf.scene);
  for (const clip of gltf.animations) mixer.clipAction(clip).play();
  renderer.setAnimationLoop(() => {
    mixer.update(1 / 60);                      // advance every clip
    renderer.render(scene, camera);
  });
});
```

### three-rs

```rust
use three_animation::AnimationMixer;
use three_core::{CameraKind, CameraHandle, Scene};
use three_loaders::gltf_loader::GltfLoader;

/// Owns the loaded scene *and* its mixer (the mixer must outlive the frames).
struct App {
    scene: Scene,
    camera: CameraHandle,
    mixer: AnimationMixer,
}

fn build(bytes: &[u8]) -> Result<App, Box<dyn std::error::Error>> {
    // 1. Parse GLB / glTF JSON bytes.
    let loader = GltfLoader::new();
    let mut document = loader.parse(bytes)?;
    assert!(!document.scenes.is_empty(), "glTF has no scenes");

    // 2. Take the default scene (each is a full Scene with its own World).
    let index = document.scene.min(document.scenes.len() - 1);
    let mut scene = std::mem::take(&mut document.scenes[index]);

    // 3. Bind every animation clip to a mixer rooted at the scene root.
    let mut mixer = AnimationMixer::with_root(scene.root());
    for clip in &document.animations {
        mixer.clip_action(clip).play(); // clip_action activates eagerly
    }

    // 4. A camera (the model supplies its own meshes / lights / materials).
    let camera = scene.create_camera();
    {
        let cam = scene.camera_mut(camera);
        cam.kind = CameraKind::Perspective { fov: 45.0, aspect: 16.0 / 9.0 };
        cam.near = 0.1;
        cam.far = 100.0;
    }
    scene.set_position(camera, 0.0, 1.0, 5.0);
    scene.add(camera);

    Ok(App { scene, camera, mixer })
}

/// One frame: advance the mixer, then render (see recipe 1 for the renderer).
fn tick(app: &mut App, dt: f32) {
    app.mixer.update(dt);          // AnimationMixer::update(delta_time)
    app.scene.update_matrix_world(true);
    // renderer.render(&app.scene, app.scene.camera(app.camera))?;
}
```

### TS bridge

The bridge's `GLTFLoader.parse` returns a `Scene` directly (it does not expose
`AnimationMixer`; drive bone/node transforms from JS).

```ts
import { Scene, GLTFLoader } from "three-rs/pkg/three_js.js";

const bytes = new Uint8Array(await (await fetch("model.glb")).arrayBuffer());
const scene: Scene = new GLTFLoader().parse(bytes); // returns the default scene
```

---

## 3. 100k Instanced PBR Cubes (1 Draw Call)

One `InstancedBufferGeometry` carrying a per-instance `instanceMatrix` stream
(16 column-major floats each) plus an optional `instanceColor`. Setting
`Mesh::instance_count` makes the renderer's storage-backed path issue a single
instanced draw for all 100,000 cubes.

### Three.js

```js
import * as THREE from 'three';

const COUNT = 100_000;
const geometry = new THREE.BoxGeometry(0.4, 0.4, 0.4);
const material = new THREE.MeshStandardMaterial({
  color: 0xccd6e8, roughness: 0.45, metalness: 0.35,
});
const mesh = new THREE.InstancedMesh(geometry, material, COUNT);

const m = new THREE.Matrix4();
for (let i = 0; i < COUNT; i++) {
  m.makeTranslation((i % 100) * 0.5 - 25, 0, Math.floor(i / 100) * 0.5 - 25);
  mesh.setMatrixAt(i, m);
}
mesh.instanceMatrix.needsUpdate = true;
scene.add(mesh); // one draw call for all COUNT instances
```

### three-rs

```rust
use three_core::{Background, Scene};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, InstancedBufferGeometry,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Matrix4};

const COUNT: u32 = 100_000;

fn build() -> Scene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0a_0a_14)));

    // 1. One base cube, wrapped as an instanced geometry.
    let base = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);

    // 2. Per-instance column-major mat4 stream (16 floats) + RGB colour.
    let mut matrices = Vec::with_capacity(COUNT as usize * 16);
    let mut colors = Vec::with_capacity(COUNT as usize);
    for i in 0..COUNT {
        let x = (i % 100) as f32 * 0.5 - 25.0;
        let z = (i / 100) as f32 * 0.5 - 25.0;
        matrices.extend_from_slice(&Matrix4::make_translation(x, 0.0, z).elements);
        colors.push([0.8, 0.85, 0.9]);
    }
    // The renderer reads exactly these attribute names (see collect_instance_data).
    instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
    instanced.set_attribute("instanceColor", Attribute::v3(colors));
    instanced.set_instance_count(COUNT);
    instanced.compute_bounding_sphere();

    // 3. Insert + create the mesh, then flag it instanced.
    let geometry = scene.world.insert_geometry(instanced);
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0xcc_d6_e8),
        roughness: 0.45,
        metalness: 0.35,
        ..Default::default()
    });
    let material = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry, material);
    scene.mesh_mut(mesh).instance_count = COUNT; // Mesh::instance_count wins
    scene.add(mesh);

    // camera + light as in recipe 1 ...
    scene
}
// On a vertex-storage device, renderer.render(&scene, camera) issues one
// instanced draw_indexed for all COUNT cubes. Inspect with
// renderer.frame_instances() (== COUNT) and renderer.info.render.draw_calls (== 1).
```

> Why `instanceMatrix`? The renderer's `collect_instance_data` reads the
> `instanceMatrix` attribute (item size `16`, column-major) and the optional
> `instanceColor` (`v3`). `Mesh::instance_count > 0` overrides the geometry's
> `instance_count` (`RenderList::effective_instance_count`). With vertex-storage
> (the storage-backed path) all COUNT instances render in one `draw_indexed`;
> without it the legacy path repeats the draw once per instance.

### TS bridge

`InstancedMesh.set_matrices_from_float32_array` uploads the whole
column-major matrix stream in one JS→WASM copy (see
`packages/three-rs/examples/instanced-100k.ts`).

```ts
import {
  Scene, InstancedMesh, BoxGeometry, MeshStandardMaterial,
} from "three-rs/pkg/three_js.js";

const COUNT = 100_000;

/** 16 column-major floats per instance. */
function buildMatrices(count: number): Float32Array {
  const out = new Float32Array(count * 16);
  for (let i = 0; i < count; i++) {
    const o = i * 16;
    out[o] = out[o + 5] = out[o + 10] = out[o + 15] = 1; // identity
    out[o + 12] = (i % 100) * 0.5 - 25;                   // translation x
    out[o + 14] = Math.floor(i / 100) * 0.5 - 25;         // translation z
  }
  return out;
}

const instanced = new InstancedMesh(
  new BoxGeometry(0.4, 0.4, 0.4),
  new MeshStandardMaterial(0xccd6e8, 0.45, 0.35),
  COUNT,
);
instanced.set_matrices_from_float32_array(buildMatrices(COUNT)); // one bulk upload
scene.add_instanced(instanced);
```

---

## 4. SAH BVH Raycaster Mouse Picking

`BufferGeometry::compute_bounds_tree()` builds a surface-area-heuristic BVH and
stores it on the geometry (registering the raycast type). `Raycaster` then
answers triangle-accurate hits through it instead of the bounding-sphere broad
phase. The TS bridge exposes a batched BVH query, `Raycaster.intersect_batch`.

### Three.js

```js
import * as THREE from 'three';
import { computeBoundsTree, acceleratedRaycast } from 'three-mesh-bvh';

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const geometry = new THREE.BoxGeometry(1, 1, 1);
geometry.computeBoundsTree();              // SAH BVH
const mesh = new THREE.Mesh(geometry, material);
scene.add(mesh);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
addEventListener('pointermove', (e) => {
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(mesh, true); // sorted, closest first
});
```

### three-rs

```rust
use three_core::{CameraHandle, Intersection, ObjectHandle, Raycaster, Scene};
use three_geometries::{BoxGeometry, BoxGeometryParameters};
use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters};
use three_math::{Color, Vector2};

/// Builds a mesh whose geometry carries a SAH BVH for triangle-accurate picks.
fn build_pickable(scene: &mut Scene) -> ObjectHandle {
    let mut geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    geometry.compute_bounds_tree(); // builds + stores the BVH, registers the type
    let geometry = scene.world.insert_geometry(geometry);
    let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
        color: Color::new_hex(0x44_88_cc),
        ..Default::default()
    });
    let material = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry, material);
    scene.add(mesh) // returns the ObjectHandle
}

/// Casts a ray through NDC `ndc` and returns the hits sorted by distance.
fn pick(
    scene: &Scene,
    camera: CameraHandle,
    object: ObjectHandle,
    ndc: Vector2,
) -> Vec<Intersection> {
    let mut raycaster = Raycaster::new();
    if raycaster.set_from_camera(&ndc, scene, camera).is_err() {
        return Vec::new();
    }
    raycaster.intersect_object(scene, object, true) // recursive
}

// Pointer → NDC → pick. `hit.object` is the ObjectHandle, `hit.distance` the
// ray distance, `hit.point` the world-space hit, `hit.face` the triangle.
fn on_pointer_move(scene: &Scene, camera: CameraHandle, object: ObjectHandle,
                   px: f32, py: f32, width: f32, height: f32) {
    let ndc = Vector2::new(2.0 * px / width - 1.0, 1.0 - 2.0 * py / height);
    let hits = pick(scene, camera, object, ndc);
    if let Some(hit) = hits.first() {
        println!("hit {:?} at distance {:.3}", hit.object, hit.distance);
    }
}
```

> BVH lifecycle. `compute_bounds_tree` is invalidated automatically by any
> mutation of the `position` attribute or the index buffer. Call it once after
> the geometry is final; `Bvh::build(&geometry)` returns a clone you can keep.

### TS bridge

`Raycaster(scene)` runs a batched BVH query: flat `xyz` origins + directions
in, one nearest-hit distance per ray out (`-1` = miss), in a single WASM call.

```ts
import { Scene, Raycaster } from "three-rs/pkg/three_js.js";

const raycaster = new Raycaster(scene);

// N rays: origins + dirs are flat Float32Array xyz (length N*3 each).
const hits: Float32Array = raycaster.intersect_batch(origins, dirs);
for (let i = 0; i < hits.length; i++) {
  console.log(`ray ${i}: ${hits[i]}`); // -1 == no hit
}

// Single-ray convenience: nearest hit distance or -1.
const d: number = raycaster.intersect_ray(origin, dir);
```

---

## 5. Custom TSL Node Shader (naga-validated WGSL)

`three-tsl` compiles a typed node graph straight to WGSL. Nodes live in a
`NodeArena` (a `NodeId` is a `Copy` `u32` handle); every accessor / math node
takes `&mut NodeArena` first. `Shader::compile_to_wgsl()` emits the module and
`validate_wgsl()` parses + validates it with naga — no GPU required.

### Three.js (TSL)

```js
import * as THREE from 'three';
import { positionLocal, vec3, add, mul } from 'three/tsl';

// Fragment colour = base + accent * positionLocal  (a local-space gradient).
const material = new THREE.MeshBasicNodeMaterial();
material.colorNode = add(
  vec3(0.15, 0.45, 0.95),
  mul(vec3(1.0, 0.4, 0.2), positionLocal),
);
const mesh = new THREE.Mesh(geometry, material);
```

### three-rs

```rust
use three_tsl::prelude::*;
use three_tsl::validate::validate_wgsl;

/// A tiny two-stage TSL graph compiled to WGSL and validated with naga.
fn hello_node_shader() -> String {
    let mut arena = NodeArena::new();

    // --- vertex: position → clip space (modelView × projection) ---
    let position = position(&mut arena);
    let model_view = model_view_matrix(&mut arena);
    let projection = projection_matrix(&mut arena);
    let one = float(&mut arena, 1.0);
    let position4 = vec4_from_vec3(&mut arena, position, one);
    let view_position = mat4_mul_vec4(&mut arena, model_view, position4);
    let clip = mat4_mul_vec4(&mut arena, projection, view_position);

    // --- fragment: a custom colour = base + accent * position_local ---
    let local = position_local(&mut arena);
    let base = vec3(&mut arena, 0.15, 0.45, 0.95);
    let accent = vec3(&mut arena, 1.0, 0.40, 0.20);
    let tinted = add(&mut arena, base, mul(&mut arena, accent, local));

    // vertex root = clip, fragment root = tinted.
    let shader = Shader::new("hello".to_owned(), clip, tinted, arena);
    shader.compile_to_wgsl().expect("TSL compile")
}

fn main() {
    let wgsl = hello_node_shader();
    // naga parse + validate (all flags, all capabilities).
    let validated = validate_wgsl(&wgsl).expect("naga validation");
    assert!(validated.entry_point_count() >= 1);
    assert!(validated.has_no_duplicate_bindings());
    println!("{wgsl}");
}
```

> Node API cheat-sheet. Literals: `float`, `vec3`, `vec4`, `int`, `uint`.
> Accessors: `position`, `position_local`, `position_world`, `normal_view`,
> `uv`, `color`, `time`, `model_view_matrix`, `projection_matrix`. Math:
> `add`, `sub`, `mul`, `div`, `dot`, `normalize`, `mix`, `clamp`, `smoothstep`,
> `swizzle`. Builders: `pbr().diffuse_color(..).metalness(..).roughness(..)
> .into_node(&mut arena)`. Swizzle: `swizzle(&mut arena, v, SwizzleMask::XYZ)`.
> There is no `Fn` constructor — user functions are `Node::Call` / `Node::Var`
> via `context::function_definition`; the free functions above are the
> day-to-day surface.

---

## 6. Rapier3d Physics → InstancedMesh Sync

A `rapier3d` `PhysicsWorld` stepped at a fixed timestep, with every rigid-body
transform copied into an `InstancedBufferGeometry`'s `instanceMatrix` stream
each frame. The full example — 2,048 bodies (cubes + spheres), two render
passes, headless + `winit` — is `crates/three-addons/examples/rapier_physics.rs`.

### Three.js (`@dimforge/rapier3d-compat` + `InstancedMesh`)

```js
import * as THREE from 'three';
import RAPIER from '@dimforge/rapier3d-compat';

await RAPIER.init();
const world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
const ground = world.createRigidBody(RAPIER.RigidBodyDesc.fixed());
world.createCollider(RAPIER.ColliderDesc.cuboid(10, 0.5, 10), ground);

const COUNT = 2000;
const bodies = [];
for (let i = 0; i < COUNT; i++) {
  const body = world.createRigidBody(
    RAPIER.RigidBodyDesc.dynamic()
      .setTranslation((i % 40) - 20, 5, Math.floor(i / 40) - 25),
  );
  world.createCollider(RAPIER.ColliderDesc.ball(0.25), body);
  bodies.push(body);
}

const mesh = new THREE.InstancedMesh(geometry, material, COUNT);
const m = new THREE.Matrix4();
const p = new THREE.Vector3();
const q = new THREE.Quaternion();
const s = new THREE.Vector3(1, 1, 1);

renderer.setAnimationLoop(() => {
  world.step();                          // fixed 1/60 dt
  for (let i = 0; i < COUNT; i++) {
    const t = bodies[i].translation();
    const r = bodies[i].rotation();
    p.set(t.x, t.y, t.z);
    q.set(r.x, r.y, r.z, r.w);
    mesh.setMatrixAt(i, m.compose(p, q, s));
  }
  mesh.instanceMatrix.needsUpdate = true; // one upload per frame
  renderer.render(scene, camera);
});
```

### three-rs

```rust
use rapier3d::prelude::*;
use three_geometries::{Attribute, InstancedBufferGeometry};
use three_math::{Matrix4, Quaternion, Vector3};

const DT: f32 = 1.0 / 60.0;

struct Physics {
    world: PhysicsWorld,
    bodies: Vec<RigidBodyHandle>,
}

fn build() -> Physics {
    let mut world = PhysicsWorld::new(); // gravity (0, -9.81, 0)
    world.integration_parameters.dt = DT;
    world.insert(
        RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)),
        ColliderBuilder::cuboid(10.0, 0.5, 10.0),
    );
    let mut bodies = Vec::new();
    for i in 0..2000 {
        let (handle, _) = world.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(
                (i % 40) as f32 - 20.0, 5.0, (i / 40) as f32 - 25.0,
            )),
            ColliderBuilder::ball(0.25),
        );
        bodies.push(handle);
    }
    Physics { world, bodies }
}

/// One physics step + one instance-matrix upload.
fn tick(physics: &mut Physics, geometry: &mut InstancedBufferGeometry) {
    physics.world.step();
    let Some(Attribute::F32(matrices)) = geometry.get_attribute_mut("instanceMatrix") else {
        return;
    };
    for (index, handle) in physics.bodies.iter().enumerate() {
        let body = &physics.world.bodies[*handle];
        let t = body.translation();
        let r = body.rotation();
        let matrix = Matrix4::compose(
            &Vector3::new(t.x, t.y, t.z),
            &Quaternion::new(r.x, r.y, r.z, r.w),
            &Vector3::new(1.0, 1.0, 1.0),
        );
        matrices.array[index * 16..(index + 1) * 16].copy_from_slice(&matrix.elements);
    }
    matrices.needs_update();
}
```

> Instance-cache note. The renderer caches the device-resident instance stream
> by `(GeometryHandle, instance_count)`; a static scene skips the per-frame
> re-upload. Two instanced meshes with different geometries must be drawn in
> separate `render()` passes (the alternating handle forces a re-collection
> each pass) and composited with a fullscreen alpha blit — the storage path
> stages per-object data at buffer offset 0, so two instanced meshes in one
> pass would both read the last write. See `rapier_physics.rs`.

---

## Verify

Every Rust snippet above was checked against the actual source; no API was
invented. The snippets are intentionally not `cargo` doctests — they are
cookbook excerpts — so correctness was established by reading the named files
and matching every call signature, parameter type and struct field:

| Recipe | API | Verified against |
| --- | --- | --- |
| 1 | `WindowedRenderer::{new,set_frame_callback,render_frame,request_redraw,run,set_clear_color}`, `WindowedRendererConfig` | `crates/three-wgpu/src/windowed.rs` |
| 1 | `WebGpuRenderer::{new_headless,render,capture_frame,set_clear_color}`, `RendererConfig`, `Frame` | `crates/three-wgpu/src/renderer.rs`, `headless.rs`, `prelude.rs` |
| 1 | `Scene::{new,create_mesh,create_camera,create_light,add,set_position,look_at,object_mut,camera_mut,light_mut,update_matrix_world}`, `CameraKind`, `Background`, `LightKind` | `crates/three-core/src/scene.rs`, `camera.rs`, `world.rs` |
| 1 | `BoxGeometry::new`, `BoxGeometryParameters`, `into_buffer_geometry` | `crates/three-geometries/src/box_geometry.rs` |
| 1 | `MeshStandardMaterial::new`, `MeshStandardMaterialParameters` | `crates/three-materials/src/mesh_standard.rs` |
| 1 | TS `WebGPURenderer`, `PerspectiveCamera`, `Mesh`, `BoxGeometry`, `MeshStandardMaterial`, `DirectionalLight` | `packages/three-rs/pkg/three_js.d.ts`, `examples/instanced-100k.ts` |
| 1 | wasm `WebGpuRenderer::from_surface`, `RendererConfig`, `wgpu::SurfaceTarget::Canvas` | `crates/three-wasm/src/lib.rs`, `crates/three-wgpu/src/renderer.rs` |
| 2 | `GltfLoader::{new,parse}`, `GltfDocument::{scenes,scene,animations}` | `crates/three-loaders/src/gltf_loader.rs` |
| 2 | `AnimationMixer::{with_root,clip_action,update}`, `AnimationAction::play` | `crates/three-animation/src/animation_mixer.rs`, `animation_action.rs` |
| 3 | `InstancedBufferGeometry::{from_buffer_geometry,set_instance_count}`, `Attribute::{f32,v3}`, `set_attribute`, `compute_bounding_sphere` | `crates/three-geometries/src/instanced_buffer_geometry.rs`, `attributes.rs`, `buffer_geometry.rs` |
| 3 | `instanceMatrix` / `instanceColor` attribute names, `Mesh::instance_count`, `RenderList::effective_instance_count` | `crates/three-wgpu/src/renderer.rs` (`collect_instance_data`), `render_list.rs`, `world.rs` |
| 3 | TS `InstancedMesh::set_matrices_from_float32_array`, `add_instanced` | `packages/three-rs/pkg/three_js.d.ts`, `examples/instanced-100k.ts` |
| 4 | `BufferGeometry::compute_bounds_tree`, `Bvh::build` / `BoundsTree` | `crates/three-geometries/src/buffer_geometry.rs`, `bvh.rs` |
| 4 | `Raycaster::{new,set_from_camera,intersect_object}`, `Intersection` | `crates/three-core/src/raycaster.rs` |
| 4 | TS `Raycaster::{intersect_batch,intersect_ray}` | `packages/three-rs/pkg/three_js.d.ts` |
| 5 | `NodeArena`, `NodeId`, `position`, `position_local`, `vec3`, `vec4_from_vec3`, `mat4_mul_vec4`, `add`, `mul`, `float`, `model_view_matrix`, `projection_matrix` | `crates/three-tsl/src/{node,accessors,math_nodes}.rs`, `tests/wgsl_validation.rs` |
| 5 | `Shader::new`, `compile_to_wgsl`, `validate_wgsl`, `ValidatedShader::{entry_point_count,has_no_duplicate_bindings}` | `crates/three-tsl/src/context.rs`, `validate.rs`, `wgsl.rs` |
| 6 | `PhysicsWorld::{new,insert,step}`, `RigidBodyBuilder::{dynamic,fixed,translation}`, `ColliderBuilder::{cuboid,ball}`, `RigidBody::{translation,rotation}`, `IntegrationParameters::{dt,num_solver_iterations}` | `rapier3d` 0.36 `src/pipeline/physics_world.rs`, `src/dynamics/{rigid_body,integration_parameters}.rs`, `src/geometry/collider.rs` |
| 6 | `InstancedBufferGeometry::get_attribute_mut`, `Attribute::F32`, `Matrix4::compose`, `Quaternion::new` | `crates/three-geometries/src/{instanced_buffer_geometry,attributes}.rs`, `crates/three-math/src/{matrix4,quaternion}.rs`, `crates/three-addons/examples/rapier_physics.rs` |

To run them: copy a snippet into a `crates/three-addons/examples/` binary (or a
scratch crate depending on the workspace crates) and `cargo run`. The headless
variants need no display server; the windowed variant needs a GPU adapter
(Vulkan / DX12 / Metal, or a software fallback). The TSL recipe is pure CPU —
`validate_wgsl` runs naga in-process.

---

## Publishing

The workspace publishes eleven crates to crates.io in dependency order, plus the
`three-rs` npm package. The whole pipeline is driven by
[`scripts/publish_crates.py`](./scripts/publish_crates.py) (Python 3.11+,
standard library only, no third-party packages).

### The publish set and the order

| # | Crate | Directory | Internal dependencies |
| ---: | --- | --- | --- |
| 1 | `three-math` | `crates/three-math` | - |
| 2 | `three-core` | `crates/three-core` | `three-math` |
| 3 | `three-geometries` | `crates/three-geometries` | `three-math`, `three-core` |
| 4 | `three-materials` | `crates/three-materials` | `three-math`, `three-core` |
| 5 | `three-lights` | `crates/three-lights` | `three-math`, `three-core` |
| 6 | `three-animation` | `crates/three-animation` | `three-math`, `three-core` |
| 7 | `three-tsl` | `crates/three-tsl` | `three-math` |
| 8 | `three-wgpu` | `crates/three-wgpu` | `three-math`, `three-core`, `three-geometries`, `three-materials`, `three-lights`, `three-tsl` |
| 9 | `three-loaders` | `crates/three-loaders` | `three-math`, `three-core`, `three-geometries`, `three-materials`, `three-lights`, `three-animation`, `three-tsl` |
| 10 | `three-addons` | `crates/three-addons` | the seven above plus `three-wgpu`, `three-loaders`, `three-cuda` |
| 11 | `three-rs-engine` | `crates/three-rs` | all ten crates above |

`three-wasm` and `three-js` are `publish = false` (they are `wasm-bindgen`
output) and are skipped. `three-cuda` is an optional NVIDIA CUDA accelerator
that is published out-of-band; the script verifies that a compatible version
already exists on crates.io before publishing `three-addons`. Pass
`--include-external` to publish it in the same topological run.

The order is a topological sort of the internal path dependencies, with ties
broken by the order of `[workspace.members]`. It is the same order as the
`publish-crates` job in `.github/workflows/release.yml`, minus `three-cuda`.

### Dry run

```bash
python scripts/publish_crates.py --dry-run
```

The dry run reads the workspace manifest and every crate manifest, validates the
dependency graph and prints the resolved order, each crate's name, version and
path, its internal dependencies and the exact `cargo publish` command it would
run. It never contacts the registry and publishes nothing. Exit code 0 means the
plan is valid; 1 means it is not.

### Publish

```bash
python scripts/publish_crates.py --execute --yes
```

`--execute` requires the explicit `--yes` confirmation. For each crate in order
the script:

1. checks `https://crates.io/api/v1/crates/<name>/<version>` and skips the crate
   when that version is already published (idempotent; a yanked version aborts
   instead, because crates.io does not allow re-uploading a yanked version);
2. runs `cargo publish -p <crate> --no-verify` from the workspace root;
3. verifies that the version is visible on crates.io after the upload.

The first failure stops the run with exit code 3 and the full `cargo publish`
output. Re-running after a failure resumes where it stopped: crates that were
already published are skipped.

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--yes` | required with `--execute` |
| `--include-external` | also publish `three-cuda` in the same topological run |
| `--allow-dirty` | pass `--allow-dirty` to `cargo publish` (the working tree must otherwise be clean) |
| `--rate-limit wait\|abort` | HTTP 429 policy (default `wait`) |
| `--max-rate-limit-wait SECONDS` | abort if the server asks to wait longer (default 300) |
| `--max-rate-limit-attempts N` | maximum 429 retries per request (default 5) |
| `--timeout SECONDS` | HTTP timeout (default 30) |
| `--registry URL` | registry root (default `https://crates.io`) |
| `--self-test` | run the internal unit tests and exit |

Exit codes: 0 valid/success, 1 invalid plan or publish failure, 2 usage error.

### What the script validates

* every workspace member is at `[workspace.package] version` (read from the
  manifest, never hardcoded);
* every internal path dependency carries a version requirement that the target
  crate's version satisfies (caret, tilde, exact, comparison, wildcard and
  hyphen-range requirements are understood);
* no published crate depends on a `publish = false` crate, or on a workspace
  member that is neither in the publish set nor an external prerequisite;
* every crate has the metadata `cargo publish` requires (`description` and
  `license` or `license-file`);
* the resolved order is a valid topological sort (Kahn's algorithm plus an
  explicit edge-by-edge check; cycles are reported).

### Secrets

crates.io:

* Create an API token at <https://crates.io/settings/tokens> with permission to
  publish the `three-*` crates.
* Either run `cargo login <token>` once (it stores the token in
  `%USERPROFILE%\.cargo\credentials.toml`) or set the environment variable
  `CARGO_REGISTRY_TOKEN=<token>` for the publish run.
* The token is never written to the repository. `.github/workflows/release.yml`
  reads it from the `CARGO_REGISTRY_TOKEN` repository secret.

npm:

* Create an automation token at <https://www.npmjs.com/access/tokens>.
* Either run `npm login` in `packages/three-rs`, or set
  `NPM_TOKEN=<token>` (and let `setup-node` write it to `.npmrc` as
  `NODE_AUTH_TOKEN`) for the publish run.
* `.github/workflows/release.yml` reads it from the `NPM_TOKEN` repository
  secret.

### Rate limits

crates.io answers HTTP 429 when a client publishes too quickly. The script
parses the retry delay from the `Retry-After` header (seconds or an HTTP date)
or from the response body (`try again after <timestamp>` or `retry after N
seconds`). With the default `--rate-limit wait` it sleeps for that long and
retries, up to `--max-rate-limit-attempts`; if the server asks for more than
`--max-rate-limit-wait` seconds it aborts with a clear message. Pass
`--rate-limit abort` to abort on the first 429 instead. The same handling
applies to the crates.io API checks and to a 429 returned by `cargo publish`
itself.

### Version bump workflow

1. Bump `[workspace.package] version` in the root `Cargo.toml` (every crate
   inherits it with `version.workspace = true`).
2. Update the internal path dependency requirements: in this workspace they are
   literal `version = "x.y.z"` strings, not `workspace = true`, so a version
   bump must touch every internal dependency. The dry run validates this.
3. Run `python scripts/publish_crates.py --dry-run` and fix any validation
   error.
4. Run `python scripts/publish_crates.py --execute --yes`.
5. Tag and push. `.github/workflows/release.yml` publishes again (idempotently)
   and publishes the npm package.

### npm package (`packages/three-rs`)

The npm package is `three-rs@0.6.0` (the version lives in
`packages/three-rs/package.json`). It is a `wasm-bindgen` build of
`crates/three-js`:

```bash
cd packages/three-rs
npm pack --dry-run          # inspect the tarball
npx tsc --noEmit            # typecheck the examples against pkg/*.d.ts
npm publish --access public
```

Rebuild the wasm bridge before packing:

```bash
wasm-pack build crates/three-js --target bundler --release --no-opt --out-dir ../../packages/three-rs/pkg
wasm-opt -Oz packages/three-rs/pkg/three_js_bg.wasm -o packages/three-rs/pkg/three_js_bg.wasm
```

> Note: `packages/three-rs/pkg/.gitignore` contains `*` (the wasm build is not
> committed). npm's packer honours nested `.gitignore` files, so
> `npm pack --dry-run` currently lists only `README.md`, `package.json` and the
> four `examples/*.ts` files - `pkg/` (the `main` and `types` entry points) is
> omitted. Add a `.npmignore` that overrides it, or force-include `pkg/`, before
> publishing; `npm pack --dry-run` is the check for this.

### CI

`.github/workflows/release.yml` runs the same publish loop on a `v*` tag (or
manually) with the `CARGO_REGISTRY_TOKEN` and `NPM_TOKEN` repository secrets.
The local script is the verified, idempotent equivalent for publishing from a
workstation.
