# Migrating from Three.js to three-rs

three-rs is a 1:1 Rust + `wgpu` port of [Three.js](https://github.com/mrdoob/three.js)
r188. The class names, the scene-graph semantics, and the math are the same. What
changes is the object model: Three.js gives you a graph of mutable JavaScript
objects owned by the GC; three-rs gives you a structure-of-arrays arena addressed
by generational handles, mutated explicitly through `&mut Scene` / `&mut World`.

This guide is for a Three.js developer porting a scene. It maps the mental model,
the API surface, the JavaScript/TypeScript bridge, and the failure modes. A
typical scene ports in under an hour.

> [!NOTE]
> three-rs renders with **WebGPU only** (Vulkan / DX12 / Metal native, WebGPU on
> wasm). There is no WebGL, Canvas2D, or software fallback.

## How to read this

Each mapping table is side-by-side: the Three.js reference (`js`), the native
Rust port (`rust`), and the wasm bridge (`ts`). The JavaScript is the reference;
the Rust is what you compile.

```text
Three.js (js)          three-rs (rust)              TS bridge (ts)
─────────────          ──────────────────           ──────────────
new THREE.Scene()  →   Scene::new()             →   new Scene()
scene.add(mesh)    →   scene.add(mesh)          →   scene.add(mesh)
renderer.render()  →   renderer.render()         →   renderer.render()
```

The `ts` column reflects the published TypeScript declarations
(`packages/three-rs/pkg/three_js.d.ts`). The Rust column is the superset; where
the bridge has no equivalent the cell is `—`. See [section 5](#5-the-jsts-bridge)
for the bridge contract and [section 6](#6-gotchas) for what to watch out for.

## Contents

1. [The mental model](#1-the-mental-model)
2. [Setup](#2-setup)
3. [Mapping tables](#3-mapping-tables)
4. [Common patterns](#4-common-patterns)
5. [The JS/TS bridge](#5-the-jsts-bridge)
6. [Gotchas](#6-gotchas)
7. [Worked example: rotating cube + directional light](#7-worked-example-rotating-cube--directional-light)
8. [Further reading](#8-further-reading)

---

## 1. The mental model

### 1.1 Three.js: a graph of objects

```js
const mesh = new THREE.Mesh(geometry, material);
scene.add(mesh);
mesh.position.set(1, 2, 3);   // mutate the object in place
mesh.geometry.attributes.position.needsUpdate = true;
```

Every `new THREE.*` allocates a JavaScript object. `scene.add` links it into a
parent/child graph of references. Mutation is a field write. The GC frees objects
when nothing references them; GPU resources are freed by `dispose()` (or leaked).

### 1.2 three-rs: an arena of handles

```rust
let geometry = scene.world.insert_geometry(geometry);   // -> GeometryHandle
let material = scene.world.insert_material(material);   // -> MaterialHandle
let mesh = scene.create_mesh(geometry, material);       // -> MeshHandle
scene.add(mesh);                                        // parent under root
scene.set_position(mesh, 1.0, 2.0, 3.0);                // mutate through the arena
```

Nothing is a reference. A handle is `Handle { index: u32, generation: u32 }` — a
dense index into a contiguous SoA array plus a generation counter that makes
recycled slots distinguishable (ABA-safe). Handles are `Copy`, `Eq`, `Hash`.
Typed newtypes (`ObjectHandle`, `MeshHandle`, `CameraHandle`, `LightHandle`,
`GeometryHandle`, `MaterialHandle`, `TextureHandle`) prevent mixing arenas;
`.into()` converts a typed handle to `ObjectHandle`.

Mutation is explicit: `scene.set_position(...)`, `scene.object_mut(h.into())`,
`scene.mesh_mut(h)`, `scene.camera_mut(h)`, `scene.light_mut(h)`. There is no
`Rc<RefCell<T>>` and no interior mutability in the scene graph — the borrow
checker enforces that only one owner mutates at a time.

### 1.3 The three arenas

| Arena | Stored in | Handles | Access |
| --- | --- | --- | --- |
| Objects (transform graph) | `World.objects: Arena<Object3D>` | `ObjectHandle` | `scene.object(h)`, `scene.object_mut(h)` |
| Typed payloads | `World.meshes` / `cameras` / `lights` | `MeshHandle` / `CameraHandle` / `LightHandle` | `scene.mesh_mut(h)`, `scene.camera_mut(h)`, `scene.light_mut(h)` |
| Resources (type-erased) | `World.geometries` / `materials` / `textures` | `GeometryHandle` / `MaterialHandle` / `TextureHandle` | `world.geometry(h)`, `world.material(h)`, `world.texture(h)` (downcast) |

Objects and payloads share a dense index: `create_mesh` inserts an `Object3D` and
a `Mesh` at the same index, so `MeshHandle` and `ObjectHandle` address the same
node. `MeshHandle.into()` gives the `ObjectHandle`.

### 1.4 Lifecycle

```text
create resource  ->  world.insert_geometry/material/texture  ->  Handle
create node      ->  scene.create_mesh/camera/light/group     ->  Handle
attach           ->  scene.add(handle)                        ->  ObjectHandle
mutate           ->  scene.set_position / object_mut / ...
render           ->  scene.update_matrix_world(true); renderer.render(&scene, camera)
detach           ->  scene.remove(handle)
free             ->  world.remove_geometry/material/texture(handle)
```

In native Rust, dropping the `Scene` drops the `World` and every arena. There is
no `dispose()` on the Rust scene graph; ownership is the API. The wasm bridge is
different — see [section 5](#5-the-jsts-bridge).

### 1.5 The wasm bridge: interior mutability + epochs

The `three-js` crate wraps the same engine for JavaScript. Because wasm-bindgen
methods take `&self`, the bridge stores the scene in `Rc<RefCell<CoreScene>>` and
each wrapper holds a `SceneLink { scene, epoch, handle_epoch }`. `Scene::dispose()`
bumps the epoch and resets the arena; every wrapper created before the bump
becomes a no-op (a stale handle can never touch a recycled slot). Individual
`dispose()` calls are idempotent.

---

## 2. Setup

### 2.1 Rust

```toml
[dependencies]
three-math       = { path = "crates/three-math" }
three-core       = { path = "crates/three-core" }
three-geometries = { path = "crates/three-geometries" }
three-materials  = { path = "crates/three-materials" }
three-animation  = { path = "crates/three-animation" }
three-loaders    = { path = "crates/three-loaders" }
three-addons     = { path = "crates/three-addons" }
three-wgpu       = { path = "crates/three-wgpu" }
```

Or the umbrella crate, which re-exports all of the above:

```toml
[dependencies]
three-rs-engine = { path = "crates/three-rs" }
```

```rust
use three_rs_engine::{Scene, BoxGeometry, BoxGeometryParameters};
```

Crate map:

| Crate | Provides |
| --- | --- |
| `three-math` | `Color`, `Vector2/3/4`, `Matrix4`, `Quaternion`, `Euler`, `Ray`, `ColorSpace` |
| `three-core` | `Scene`, `Object3D`, `Camera`/`CameraKind`, `Clock`, `Raycaster`, handles, `World` |
| `three-geometries` | `BufferGeometry`, `Attribute`, `BoxGeometry`, `SphereGeometry`, `InstancedBufferGeometry`, `Bvh` |
| `three-materials` | `MeshStandardMaterial`, `MeshBasicMaterial`, `MeshPhysicalMaterial`, `ShaderMaterial`, `Texture`, `Wrapping` |
| `three-lights` | light sources and shadow mapping |
| `three-animation` | `AnimationClip`, `AnimationMixer`, `AnimationAction`, `Skeleton` |
| `three-loaders` | `GltfLoader`, `TextureLoader`, `ObjLoader`, ... |
| `three-addons` | `OrbitControls`, `FlyControls`, `EffectComposer`, helpers |
| `three-tsl` | TSL node AST -> WGSL compiler, naga-validated |
| `three-wgpu` | `WebGpuRenderer`, `WindowedRenderer`, `RendererConfig`, render loop |

### 2.2 TypeScript

```bash
npm install three-rs
```

```ts
import { Scene, WebGPURenderer } from "three-rs";
```

WebGPU is required. In Chrome/Edge, enable `chrome://flags/#unsafe-webgpu` if the
adapter is not exposed.

---

## 3. Mapping tables

`h` is a handle. `—` means the published TS bridge has no equivalent.

### 3.1 Scene setup

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Create scene | `new THREE.Scene()` | `Scene::new()` | `new Scene()` |
| Background color | `scene.background = new THREE.Color(0x0a0a14)` | `scene.background = Some(Background::Color(Color::new_hex(0x0a_0a_14)))` | `scene.set_background(0x0a0a14)` |
| Fog | `scene.fog = new THREE.Fog(0x0a0a14, 1, 100)` | `scene.fog = Some(Fog::new(Color::new_hex(0x0a_0a_14), 1.0, 100.0))` | — |
| Fog exp2 | `new THREE.FogExp2(color, 0.05)` | `Fog::exp2(color, 0.05)` | — |
| Environment map | `scene.environment = texture` | `scene.environment = Some(texture_handle)` | — |
| Add object | `scene.add(mesh)` | `scene.add(mesh)` | `scene.add(mesh)` |
| Add instanced | `scene.add(instancedMesh)` | `scene.add(mesh)` (set `instance_count`) | `scene.add_instanced(mesh)` |
| Add camera | `scene.add(camera)` | `scene.add(camera)` | `scene.add_camera(camera)` |
| Add light | `scene.add(light)` | `scene.add(light)` | `scene.add_light(light)` |
| Remove object | `scene.remove(mesh)` | `scene.remove(handle)` | — |
| Clear scene | `scene.clear()` | `scene.clear()` | `scene.dispose()` (resets everything) |
| Traverse | `scene.traverse(cb)` | `scene.traverse(scene.root(), &mut f)` | — |
| Find by name | `scene.getObjectByName("x")` | `scene.get_object_by_name("x")` | — |
| Root | `scene` | `scene.root()` | — |
| Group | `new THREE.Group()` | `scene.create_group()` | — |
| Mesh count | `scene.children.length` | `scene.world.meshes.len()` | `scene.mesh_count()` |

### 3.2 Camera

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Perspective | `new THREE.PerspectiveCamera(50, aspect, 0.1, 100)` | `scene.create_camera()` then set `kind`, `near`, `far` | `new PerspectiveCamera(50, aspect, 0.1, 100)` |
| Orthographic | `new THREE.OrthographicCamera(l, r, t, b, n, f)` | `CameraKind::Orthographic { left, right, top, bottom }` | — |
| Position | `camera.position.set(x, y, z)` | `scene.set_position(camera, x, y, z)` | `camera.set_position(x, y, z)` |
| Look at | `camera.lookAt(x, y, z)` | `scene.look_at(camera, Vector3::new(x, y, z))` | `camera.look_at(x, y, z)` |
| FOV | `camera.fov = 60` | `cam.kind = CameraKind::Perspective { fov: 60.0, aspect }` | `camera.set_fov(60)` |
| Aspect | `camera.aspect = w / h` | set `aspect` in `CameraKind::Perspective` | `camera.set_aspect(w / h)` |
| Near / far | `camera.near = 0.1` | `scene.camera_mut(c).near = 0.1` | `camera.set_near(0.1)` / `set_far` |
| Projection | automatic | `cam.update_projection_matrix()` before render | automatic in `render` |
| World inverse | automatic | `cam.update_matrix_world_inverse(&camera_world)` | automatic in `render` |
| Zoom | `camera.zoom = 2` | `scene.camera_mut(c).zoom = 2.0` | — |

Rust camera recipe:

```rust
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
```

Before rendering in native Rust you must refresh the camera matrices yourself:

```rust
scene.update_matrix_world(true);
let camera_world = scene.object(camera.into()).matrix_world;
scene.camera_mut(camera).update_projection_matrix();
scene.camera_mut(camera).update_matrix_world_inverse(&camera_world);
renderer.render(&scene, scene.camera(camera))?;
```

The TS bridge does all four inside `renderer.render(scene, camera)`.

### 3.3 Meshes

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Create | `new THREE.Mesh(geo, mat)` | `scene.create_mesh(geo_handle, mat_handle)` | `new Mesh(geo, mat)` |
| Add | `scene.add(mesh)` | `scene.add(mesh_handle)` | `scene.add(mesh)` |
| Position | `mesh.position.set(x, y, z)` | `scene.set_position(h, x, y, z)` | `mesh.set_position(x, y, z)` |
| Scale | `mesh.scale.set(s, s, s)` | `scene.set_scale(h, s, s, s)` | `mesh.set_scale(s)` (uniform) |
| Rotate | `mesh.rotation.y = t` | `scene.object_mut(h.into()).rotate_y(dt)` | `mesh.set_rotation(x, y, z)` (Euler radians) |
| Euler | `mesh.rotation.set(x, y, z)` | `object.set_rotation_from_euler(&Euler::new(x, y, z, EulerOrder::XYZ))` | `mesh.set_rotation(x, y, z)` |
| Visible | `mesh.visible = false` | `scene.object_mut(h.into()).visible = false` | — |
| Name | `mesh.name = "x"` | `scene.object_mut(h.into()).name = "x".into()` | — |
| Render order | `mesh.renderOrder = 1` | `object.render_order = 1` | — |
| Frustum cull | `mesh.frustumCulled = false` | `object.frustum_culled = false` | — |
| Geometry | `mesh.geometry` | `scene.mesh(h).geometry` (handle) | — |
| Material | `mesh.material` | `scene.mesh(h).material` (handle) | — |
| Instance count | `mesh.count = n` | `scene.mesh_mut(h).instance_count = n` | `mesh.set_instance_count(n)` |
| Draw range | `geometry.setDrawRange(start, count)` | `geometry.set_draw_range(start, count)` | — |
| Look at | `mesh.lookAt(x, y, z)` | `scene.look_at(h, Vector3::new(x, y, z))` | — |
| World position | `mesh.getWorldPosition(v)` | `object.get_world_position(&mut v)` | — |
| Parent | `mesh.parent` | `object.parent` (`Option<ObjectHandle>`) | — |
| Children | `mesh.children` | `object.children` (`Vec<ObjectHandle>`) | — |
| Reparent | `parent.add(child)` | `scene.add_child(parent, child)` | — |
| Attach (keep world) | `parent.attach(child)` | `scene.attach(parent, child)` | — |

### 3.4 Materials

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Standard | `new THREE.MeshStandardMaterial({ color, roughness, metalness })` | `MeshStandardMaterial::new(MeshStandardMaterialParameters { color, roughness, metalness, ..Default::default() })` | `new MeshStandardMaterial(color, roughness, metalness)` |
| Basic | `new THREE.MeshBasicMaterial({ color })` | `MeshBasicMaterial::new(MeshBasicMaterialParameters { color, ..Default::default() })` | — |
| Physical | `new THREE.MeshPhysicalMaterial({...})` | `MeshPhysicalMaterial::new(...)` | — |
| Shader | `new THREE.ShaderMaterial({ vertexShader, fragmentShader })` | `ShaderMaterial::new(...)` | — |
| Color | `mat.color.set(0xff0000)` | `mat.color = Color::new_hex(0xff_0000)` | `mat.set_color(0xff0000)` |
| Roughness | `mat.roughness = 0.5` | `mat.roughness = 0.5` (or `parameters_mut()`) | — |
| Metalness | `mat.metalness = 0.3` | `mat.metalness = 0.3` | — |
| Emissive | `mat.emissive.set(0x...)` | `mat.emissive = Color::new_hex(...)` | — |
| Map | `mat.map = texture` | `mat.map = Some(texture_handle)` | — |
| Wireframe | `mat.wireframe = true` | `mat.wireframe = true` | — |
| Opacity | `mat.opacity = 0.5` | `mat.opacity = 0.5` | — |
| Insert | automatic with mesh | `scene.world.insert_material(mat)` | automatic in `scene.add` |

Rust material recipe:

```rust
let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
    color: Color::new_hex(0xcc_d6_e8),
    roughness: 0.45,
    metalness: 0.35,
    ..Default::default()
});
let material = scene.world.insert_material(material);
```

### 3.5 Lights

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Directional | `new THREE.DirectionalLight(0xfff2e0, 1.5)` | `scene.create_light()` + `LightKind::Directional`, `.color`, `.intensity` | `new DirectionalLight(0xfff2e0, 1.5)` |
| Ambient | `new THREE.AmbientLight(0xffffff, 0.5)` | `LightKind::Ambient` | — |
| Point | `new THREE.PointLight(color, intensity, distance, decay)` | `LightKind::Point` | — |
| Spot | `new THREE.SpotLight(...)` | `LightKind::Spot` | — |
| Hemisphere | `new THREE.HemisphereLight(sky, ground, intensity)` | `LightKind::Hemisphere` | — |
| Position | `light.position.set(x, y, z)` | `scene.set_position(light, x, y, z)` | `light.set_position(x, y, z)` |
| Color | `light.color.set(0x...)` | `light.color = Color::new_hex(...)` | — |
| Intensity | `light.intensity = 2` | `light.intensity = 2.0` | — |
| Cast shadow | `light.castShadow = true` | `light.cast_shadow = true` | `light.set_cast_shadow(true)` |
| Shadow config | `light.shadow.mapSize.set(1024, 1024)` | `light.shadow = Some(ShadowConfig { map_size: [1024, 1024], ..Default::default() })` | — |
| Target | `light.target.position.set(...)` | no per-light target field; the TSL path aims directional/spot lights at the world origin | — |

Rust light recipe:

```rust
let key = scene.create_light();
{
    let light = scene.light_mut(key);
    light.kind = LightKind::Directional;
    light.color = Color::new_hex(0xff_f2_e0);
    light.intensity = 1.5;
    light.cast_shadow = true;
    light.shadow = Some(ShadowConfig {
        map_size: [1024, 1024],
        ..Default::default()
    });
}
scene.set_position(key, 3.0, 5.0, 4.0);
scene.add(key);
```

`LightKind` variants: `Ambient` (default), `Hemisphere`, `Directional`, `Point`,
`Spot`, `RectArea`, `LightProbe`.

> [!NOTE]
> The minimal `WebGpuRenderer` main shader uses a **global** key/fill/ambient rig
> (`renderer.set_ambient`, `set_key_intensity`, `set_fill_intensity`), not
> per-light color/intensity. Per-light data (`LightKind`, `color`, `intensity`,
> `cast_shadow`, `shadow`) is stored in the scene graph and consumed by the
> shadow pass and the TSL/node-based shading path (`three_tsl::lighting_nodes`).

### 3.6 Geometry

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Box | `new THREE.BoxGeometry(w, h, d)` | `BoxGeometry::new(BoxGeometryParameters { width, height, depth, ..BoxGeometryParameters::new() }).into_buffer_geometry()` | `new BoxGeometry(w, h, d)` |
| Sphere | `new THREE.SphereGeometry(r, ws, hs)` | `SphereGeometry::new(SphereGeometryParameters { radius, width_segments, height_segments, ..SphereGeometryParameters::new() }).into_buffer_geometry()` | `new SphereGeometry(r, ws, hs)` |
| Plane | `new THREE.PlaneGeometry(w, h)` | `PlaneGeometry::new(...)` | — |
| Custom | `new THREE.BufferGeometry()` + `setAttribute` | `BufferGeometry::new()` + `set_attribute("position", Attribute::f32(vec, 3))` | — |
| Index | `geometry.setIndex(indices)` | `geometry.set_index_from_slice(&[u32])` | — |
| Normals | `geometry.computeVertexNormals()` | `geometry.compute_vertex_normals()` | — |
| Bounds | `geometry.computeBoundingSphere()` | `geometry.compute_bounding_sphere()` | — |
| BVH | — | `geometry.compute_bounds_tree()` -> `Bvh` | — |
| Insert | automatic with mesh | `scene.world.insert_geometry(geo)` | automatic in `scene.add` |
| Dispose | `geometry.dispose()` | drop / `world.remove_geometry(h)` | `geometry.dispose()` |

Rust custom geometry recipe:

```rust
use three_geometries::{Attribute, BufferGeometry};

let mut geometry = BufferGeometry::new();
geometry.set_attribute("position", Attribute::f32(positions, 3));
geometry.set_attribute("normal", Attribute::f32(normals, 3));
geometry.set_attribute("uv", Attribute::f32(uvs, 2));
geometry.set_index_from_slice(&indices);
geometry.compute_vertex_normals();
geometry.compute_bounding_sphere();
let geometry = scene.world.insert_geometry(geometry);
```

`Attribute::f32(Vec<f32>, item_size)`, `Attribute::v3(Vec<[f32; 3]>)`,
`Attribute::u32(Vec<u32>, item_size)`.

### 3.7 Textures

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Load URL | `new THREE.TextureLoader().load(url)` | `TextureLoader::new().load(url)?` -> `Texture` | — |
| From bytes | `loader.parse(buffer)` | `TextureLoader::new().parse(&bytes)?` | — |
| Insert | automatic | `scene.world.insert_texture(texture)` -> `TextureHandle` | — |
| Color space | `texture.colorSpace = THREE.SRGBColorSpace` | `texture.color_space = ColorSpace::Srgb` | — |
| Wrap | `texture.wrapS = THREE.RepeatWrapping` | `texture.wrap_s = Wrapping::Repeat` | — |
| Repeat | `texture.repeat.set(2, 2)` | `texture.repeat = Vector2::new(2.0, 2.0)` | — |
| Flip Y | `texture.flipY = false` | `texture.flip_y = false` | — |
| Upload | `texture.needsUpdate = true` | `texture.mark_needs_update()` | — |
| Assign | `material.map = texture` | `material.map = Some(texture_handle)` | — |

Rust texture recipe:

```rust
use three_loaders::TextureLoader;

let texture = TextureLoader::new().load("assets/brick.png")?;
let texture = scene.world.insert_texture(texture);
let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
    map: Some(texture),
    ..Default::default()
});
```

### 3.8 Animation

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Clock | `new THREE.Clock()` | `Clock::new()` | — |
| Delta | `clock.getDelta()` | `clock.get_delta()` -> `f64` | — |
| Elapsed | `clock.getElapsedTime()` | `clock.get_elapsed_time()` -> `f64` | — |
| Mixer | `new THREE.AnimationMixer(root)` | `AnimationMixer::with_root(scene.root())` | — |
| Clip action | `mixer.clipAction(clip)` | `mixer.clip_action(&clip)` | — |
| Play | `action.play()` | `mixer.clip_action(&clip).play()` | — |
| Update | `mixer.update(dt)` | `mixer.update(dt)` -> `&mut Self` | — |
| Time scale | `mixer.timeScale = 2` | `mixer.set_time_scale(2.0)` | — |
| glTF clips | `gltf.animations` | `document.animations: Vec<AnimationClip>` | — |
| Manual rotation | `mesh.rotation.y += dt` | `scene.object_mut(h.into()).rotate_y(dt)` | `mesh.set_rotation(x, y, z)` |

Rust animation recipe:

```rust
use three_animation::AnimationMixer;
use three_core::Clock;

let mut clock = Clock::new();
let mut mixer = AnimationMixer::with_root(scene.root());
for clip in &document.animations {
    mixer.clip_action(clip).play();
}

// per frame:
let dt = clock.get_delta() as f32;
mixer.update(dt);
```

### 3.9 Controls

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Orbit | `new THREE.OrbitControls(camera, domElement)` | `OrbitControls::new(camera_handle, Some(DomElement::new(w, h)))` | `new OrbitControls(scene, camera)` |
| Attach | constructor | `controls.connect(dom_element)` | `controls.attach(canvas)` |
| Update | `controls.update()` | `controls.update(&mut scene.world, dt)` -> `bool` | `controls.update()` |
| Target | `controls.target.set(x, y, z)` | `controls.target = Vector3::new(x, y, z)` | `controls.set_target(x, y, z)` |
| Input | DOM events | `controls.handle_event(&mut scene.world, &event)` | automatic |
| Dispose | `controls.dispose()` | `controls.dispose()` | `controls.dispose()` |
| Enable | `controls.enabled = false` | `controls.enabled = false` | — |
| Min/max distance | `controls.minDistance` | `controls.min_distance` / `max_distance` | — |
| Polar angle | `controls.getPolarAngle()` | `controls.get_polar_angle()` | — |

Rust controls recipe (native winit):

```rust
use three_addons::{DomElement, OrbitControls, WinitEventAdapter};

let mut controls = OrbitControls::new_with_world(
    camera,
    Some(DomElement::new(width as f32, height as f32)),
    &mut scene.world,
);
let mut adapter = WinitEventAdapter::new(
    DomElement::new(width as f32, height as f32),
    scale_factor,
);

// in the event loop:
if let Some(event) = adapter.translate_window_event(&window_event) {
    controls.handle_event(&mut scene.world, &event);
}
if controls.update(&mut scene.world, dt) {
    window.request_redraw();
}
```

### 3.10 Render loop

| Task | Three.js | Rust native | Rust headless | TS bridge |
| --- | --- | --- | --- | --- |
| Renderer | `new THREE.WebGPURenderer({ antialias: true })` | `WindowedRenderer::new(WindowedRendererConfig { .. })` | `WebGpuRenderer::new_headless(w, h)?` | `new WebGPURenderer()` |
| Init | automatic | `run()` creates surfaces lazily | constructor | `await renderer.init(canvas)` |
| Resize | `renderer.setSize(w, h)` | `window.set_size(w, h)` | `renderer.set_size(w, h)` | `renderer.set_size(w, h)` |
| Clear color | `renderer.setClearColor(color, alpha)` | `window.set_clear_color(color, alpha)` | `renderer.set_clear_color(color, alpha)` | `scene.set_background(hex)` |
| Render | `renderer.render(scene, camera)` | `window.render_frame(&scene, camera)?` | `renderer.render(&scene, camera)?` | `renderer.render(scene, camera)` |
| Loop | `renderer.setAnimationLoop(cb)` | `window.set_frame_callback(move \|w\| ...)` + `run()` | your own loop | `requestAnimationFrame` |
| Redraw | automatic | `window.request_redraw()` | — | — |
| Frame readback | — | — | `renderer.capture_frame()?` -> `Frame` | — |
| Dispose | `renderer.dispose()` | `window.dispose()` | `renderer.dispose()` | `renderer.dispose()` |

Rust native render loop:

```rust
let mut window = WindowedRenderer::new(WindowedRendererConfig {
    title: "three-rs — rotating cube".into(),
    width: 1280,
    height: 720,
    ..Default::default()
});
let mut last = std::time::Instant::now();
window.set_frame_callback(move |w| {
    w.set_clear_color(Color::new_hex(0x0a_0a_14), 1.0);
    let now = std::time::Instant::now();
    let dt = now.duration_since(last).as_secs_f32();
    last = now;

    scene.object_mut(mesh.into()).rotate_y(dt);
    scene.update_matrix_world(true);
    let camera_world = scene.object(camera.into()).matrix_world;
    scene.camera_mut(camera).update_projection_matrix();
    scene.camera_mut(camera).update_matrix_world_inverse(&camera_world);

    if w.render_frame(&scene, scene.camera(camera)).is_ok() {
        w.request_redraw();
    }
});
window.run()?;
```

Rust headless render:

```rust
let mut renderer = WebGpuRenderer::new_headless(1280, 720)?;
renderer.set_clear_color(Color::new_hex(0x0a_0a_14), 1.0);
scene.update_matrix_world(true);
let camera_world = scene.object(camera.into()).matrix_world;
scene.camera_mut(camera).update_projection_matrix();
scene.camera_mut(camera).update_matrix_world_inverse(&camera_world);
renderer.render(&scene, scene.camera(camera))?;
let frame = renderer.capture_frame()?; // frame.rgba: RGBA8
```

### 3.11 Resize

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Renderer size | `renderer.setSize(w, h)` | `window.set_size(w, h)` / `renderer.set_size(w, h)` | `renderer.set_size(w, h)` |
| Pixel ratio | `renderer.setPixelRatio(dpr)` | `window.set_pixel_ratio(dpr)` / `renderer.set_pixel_ratio(dpr)` | automatic (devicePixelRatio at init) |
| Camera aspect | `camera.aspect = w / h; camera.updateProjectionMatrix()` | set `aspect` in `CameraKind::Perspective`, then `update_projection_matrix()` | `camera.set_aspect(w / h); camera.update_projection_matrix()` |
| Canvas buffer | automatic | `WindowedRendererConfig { width, height, pixel_ratio }` | `init` sizes from `clientWidth * devicePixelRatio` |

### 3.12 Cleanup

| Task | Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- | --- |
| Dispose geometry | `geometry.dispose()` | drop / `world.remove_geometry(h)` | `geometry.dispose()` |
| Dispose material | `material.dispose()` | drop / `world.remove_material(h)` | `material.dispose()` |
| Dispose texture | `texture.dispose()` | drop / `world.remove_texture(h)` | `texture.dispose()` |
| Remove object | `scene.remove(mesh)` | `scene.remove(handle)` | — |
| Dispose scene | — | drop `Scene` | `scene.dispose()` |
| Dispose renderer | `renderer.dispose()` | `window.dispose()` / `renderer.dispose()` | `renderer.dispose()` |
| Dispose controls | `controls.dispose()` | `controls.dispose()` | `controls.dispose()` |
| Idempotent | no | n/a | yes |

TS cleanup pattern:

```ts
window.addEventListener("beforeunload", () => {
  controls.dispose();
  instanced.dispose();
  geometry.dispose();
  material.dispose();
  camera.dispose();
  light.dispose();
  scene.dispose();
  renderer.dispose();
});
```

---

## 4. Common patterns

| Three.js | three-rs (Rust) | TS bridge |
| --- | --- | --- |
| `new THREE.Scene()` | `Scene::new()` | `new Scene()` |
| `scene.add(mesh)` | `scene.add(mesh)` | `scene.add(mesh)` |
| `scene.add(instancedMesh)` | `scene.add(mesh)` (set `instance_count`) | `scene.add_instanced(mesh)` |
| `mesh.position.set(x, y, z)` | `scene.set_position(mesh, x, y, z)` | `mesh.set_position(x, y, z)` |
| `mesh.rotation.y = t` | `scene.object_mut(mesh.into()).rotate_y(dt)` | `mesh.set_rotation(0, t, 0)` |
| `mesh.scale.setScalar(s)` | `scene.set_scale(mesh, s, s, s)` | `mesh.set_scale(s)` |
| `camera.position.set(x, y, z)` | `scene.set_position(camera, x, y, z)` | `camera.set_position(x, y, z)` |
| `camera.lookAt(0, 0, 0)` | `scene.look_at(camera, Vector3::ZERO)` | `camera.look_at(0, 0, 0)` |
| `scene.background = color` | `scene.background = Some(Background::Color(color))` | `scene.set_background(hex)` |
| `new THREE.BoxGeometry(w, h, d)` | `BoxGeometry::new(BoxGeometryParameters { width: w, height: h, depth: d, ..Default::default() }).into_buffer_geometry()` | `new BoxGeometry(w, h, d)` |
| `new THREE.MeshStandardMaterial({ color, roughness, metalness })` | `MeshStandardMaterial::new(MeshStandardMaterialParameters { color, roughness, metalness, ..Default::default() })` | `new MeshStandardMaterial(color, roughness, metalness)` |
| `new THREE.DirectionalLight(color, intensity)` | `scene.create_light()` + `LightKind::Directional` | `new DirectionalLight(color, intensity)` |
| `renderer.render(scene, camera)` | `renderer.render(&scene, scene.camera(camera))?` | `renderer.render(scene, camera)` |
| `renderer.setAnimationLoop(cb)` | `window.set_frame_callback(...)` + `run()` | `requestAnimationFrame` |
| `new THREE.Clock().getDelta()` | `Clock::new().get_delta()` | — |
| `new THREE.AnimationMixer(root)` | `AnimationMixer::with_root(root)` | — |
| `new GLTFLoader().load(url, cb)` | `GltfLoader::new().parse(&bytes)?` | `new GLTFLoader().parse(arrayBuffer)` |
| `new THREE.Raycaster()` | `Raycaster::new()` + `set_from_camera` | `new Raycaster(scene)` |
| `raycaster.intersectObjects(objs)` | `raycaster.intersect_objects(&scene, &handles, true)` | `raycaster.intersect_batch(origins, dirs)` |
| `new OrbitControls(camera, dom)` | `OrbitControls::new(camera, Some(DomElement::new(w, h)))` | `new OrbitControls(scene, camera)` |
| `controls.update()` | `controls.update(&mut scene.world, dt)` | `controls.update()` |
| `mesh.dispose()` | drop / `world.remove_*` | `mesh.dispose()` |

---

## 5. The JS/TS bridge

The `three-js` crate is a `wasm-bindgen` build of the engine, published as the npm
package `three-rs`. It exposes the engine as ES classes. The Rust API is the
superset; the bridge is a focused, wasm-safe subset.

### 5.1 Install and import

```bash
npm install three-rs
```

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, Mesh, InstancedMesh,
  BoxGeometry, SphereGeometry, MeshStandardMaterial, DirectionalLight,
  OrbitControls, GLTFLoader, Raycaster,
} from "three-rs";
```

### 5.2 Rules

1. **Async init.** `WebGPURenderer` is a stub until `await renderer.init(canvas)`
   resolves. `init` attaches the WebGPU surface, sizes the drawing buffer from
   `canvas.clientWidth/Height * window.devicePixelRatio`, and builds the renderer.
   Calling `render` first throws `"renderer not initialised; call init(canvas)"`.
2. **snake_case.** wasm-bindgen does not camelCase. `set_position`, `set_rotation`,
   `set_matrices_from_float32_array`, `add_instanced`, `add_camera`, `add_light`,
   `set_background`, `intersect_batch`, `update_projection_matrix`,
   `set_cast_shadow`, `set_target`.
3. **Positional constructors.** `MeshStandardMaterial(color, roughness, metalness)`,
   `BoxGeometry(w, h, d)`, `SphereGeometry(radius, width_segments,
   height_segments)`, `DirectionalLight(color, intensity)`,
   `PerspectiveCamera(fov, aspect, near, far)`, `Mesh(geometry, material)`,
   `InstancedMesh(geometry, material, count)`, `OrbitControls(scene, camera)`,
   `Raycaster(scene)`. No options objects.
4. **Camera must be attached.** `renderer.render(scene, camera)` throws
   `"camera not added to this scene"` unless `scene.add_camera(camera)` was called.
   `OrbitControls` also requires an attached camera.
5. **Bulk uploads.** `InstancedMesh.set_matrices_from_float32_array(data)` takes a
   `Float32Array` of 16 column-major floats per instance and copies it in ONE
   JS->WASM call. `count` becomes `data.length / 16`.
   `Raycaster.intersect_batch(origins, dirs)` casts `origins.length / 3` rays in
   one call and returns a `Float32Array` of nearest-hit distances (`-1` = miss).
6. **Explicit dispose.** Every wrapper has `.dispose()` and `[Symbol.dispose]()`.
   The JS GC cannot see Rust arena slots or GPU buffers. Call `dispose()` on
   everything, or let `scene.dispose()` reset the whole arena.
7. **Epoch invalidation.** `scene.dispose()` bumps an epoch and resets the arena.
   Wrappers created before the bump become no-ops; they can never touch a
   recycled slot. Individual `dispose()` calls are idempotent.
8. **Shared interior state.** The bridge stores the scene in
   `Rc<RefCell<CoreScene>>`, so `&self` methods can mutate. Do not call
   `dispose()` while a frame is in flight.

### 5.3 Class reference

| Class | Constructor | Methods |
| --- | --- | --- |
| `Scene` | `()` | `add(mesh)`, `add_instanced(mesh)`, `add_camera(camera)`, `add_light(light)`, `create_camera(fov, aspect, near, far)`, `set_background(hex)`, `mesh_count()`, `dispose()` |
| `WebGPURenderer` | `()` | `await init(canvas)`, `render(scene, camera)`, `set_size(w, h)`, `width()`, `height()`, `dispose()` |
| `PerspectiveCamera` | `(fov, aspect, near, far)` | `set_position`, `look_at`, `set_fov`, `set_aspect`, `set_near`, `set_far`, `update_projection_matrix`, `dispose()` |
| `Mesh` | `(geometry, material)` | `set_position`, `set_rotation`, `set_scale`, `set_instance_count`, `dispose()` |
| `InstancedMesh` | `(geometry, material, count)` | `count()`, `set_matrices_from_float32_array(Float32Array)`, `set_position`, `dispose()` |
| `BoxGeometry` | `(w, h, d)` | `dispose()` |
| `SphereGeometry` | `(radius, width_segments, height_segments)` | `dispose()` |
| `MeshStandardMaterial` | `(color, roughness, metalness)` | `set_color(hex)`, `dispose()` |
| `DirectionalLight` | `(color, intensity)` | `set_position`, `set_cast_shadow(bool)`, `dispose()` |
| `OrbitControls` | `(scene, camera)` | `attach(canvas)`, `set_target(x, y, z)`, `update()`, `dispose()` |
| `GLTFLoader` | `()` | `parse(Uint8Array) -> Scene` |
| `Raycaster` | `(scene)` | `intersect_batch(origins, dirs) -> Float32Array`, `intersect_ray(origin, dir) -> number`, `dispose()` |

### 5.4 Bridge surface vs. Rust superset

The published declarations cover the core scene-graph, instancing, lighting,
controls, glTF and raycasting path. The Rust API is the superset. Not in the
published declarations (use native Rust):

- custom `BufferGeometry` attributes and indices,
- texture upload (`Texture`, `TextureLoader`),
- `AnimationMixer` / `AnimationClip`,
- groups and `Object3D` hierarchy (`scene.remove`, `traverse`,
  `get_object_by_name`),
- fog, environment maps, tone mapping,
- orthographic / array / cube cameras,
- post-processing (`EffectComposer`),
- `Clock`.

The bridge is expanded release over release. Always check
`packages/three-rs/pkg/three_js.d.ts` for the exact surface of your installed
version.

### 5.5 Minimal TS program

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, Mesh,
  BoxGeometry, MeshStandardMaterial, DirectionalLight,
} from "three-rs";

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

  const cube = new Mesh(
    new BoxGeometry(1, 1, 1),
    new MeshStandardMaterial(0xccd6e8, 0.45, 0.35),
  );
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

---

## 6. Gotchas

1. **WebGPU only.** There is no WebGL, Canvas2D, or software fallback. Native
   builds need Vulkan, DX12, or Metal. Browser builds need a WebGPU-capable
   browser and adapter.
2. **Explicit memory management.** Rust arenas are invisible to the JS GC. A
   `Mesh` wrapper holds a `SceneLink` and an arena handle; dropping the wrapper
   does not free the slot. Call `dispose()`. `Scene.dispose()` frees everything
   and invalidates all wrappers.
3. **Handles are not references.** A `MeshHandle` is `Copy`; assigning it copies
   the index. Two variables can address the same node. There is no identity
   comparison beyond `==` on `{index, generation}`. Stale handles (after
   `remove`) compare unequal to the new occupant of the same slot, but indexing
   with one panics in Rust and is a no-op in the bridge.
4. **No `Rc<RefCell<T>>`.** Mutation is explicit through `&mut Scene` /
   `&mut World`. You cannot hold two `&mut` views of the same arena. Restructure
   with scopes, `split_at_mut`, or by collecting handles first.
5. **Batched uploads.** One JS->WASM call per frame is the goal.
   `set_matrices_from_float32_array` and `intersect_batch` exist for this. Never
   loop `set_position` per instance from JS.
6. **Column-major matrices.** Instance matrices are 16 floats, column-major,
   translation in elements 12/13/14. The same layout as `Matrix4::elements`
   (Three.js column-major order).
7. **Camera attachment.** `render` errors if the camera is not in the scene. Add
   it with `scene.add(camera)` (Rust) or `scene.add_camera(camera)` (TS).
8. **Matrix refresh.** Native Rust does not auto-update world matrices. Call
   `scene.update_matrix_world(true)` and refresh the camera projection +
   world-inverse before `render`. The TS bridge does it inside `render`.
9. **Positional constructors.** The bridge has no options objects.
   `MeshStandardMaterial(0xccd6e8, 0.45, 0.35)`, not
   `{ color, roughness, metalness }`.
10. **`set_rotation` is absolute.** It sets Euler angles (XYZ order), not a
    delta. For incremental rotation use `rotate_y(dt)` in Rust, or accumulate the
    angle in JS and call `set_rotation`.
11. **`set_scale` is uniform.** The bridge only exposes uniform scale. Native
    Rust has `set_scale(h, x, y, z)` and `Object3D::scale`.
12. **Instanced meshes are not frustum-culled per instance.** The bridge sets
    `frustum_culled = false` on the instanced node. Native Rust lets you set it.
13. **glTF scenes are whole scenes.** `GltfLoader::parse` returns
    `GltfDocument { scenes: Vec<Scene>, scene: usize, animations:
    Vec<AnimationClip> }`. Each scene has its own `World`. Render the loaded
    scene directly; do not reparent handles across arenas.
14. **No per-frame allocation.** The hot path is allocation-free. Reuse `Vec`s,
    `Float32Array`s, and handles. `Clock::get_delta` returns `f64`; cast to
    `f32` once.
15. **Renderer config is explicit.** `RendererConfig { width, height,
    pixel_ratio, backends, power_preference, msaa_samples, enable_shadows,
    enable_multidraw, shader_validation }`. `WindowedRendererConfig` adds
    `title`, `resizable`, `visible`, `present_mode`.
16. **Tone mapping and color space.** `renderer.set_tone_mapping(ToneMappingMode::AcesFilmic)`,
    `renderer.set_tone_mapping_exposure(1.0)`,
    `renderer.set_output_color_space(ColorSpace::Srgb)`. Three.js defaults
    differ; set them explicitly for parity.

---

## 7. Worked example: rotating cube + directional light

The same scene in four forms. The Three.js version is the reference; the Rust
and TS versions are what you compile.

### 7.1 Three.js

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

### 7.2 Rust — native window (winit + WebGpuRenderer)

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

### 7.3 Rust — headless / offscreen

The same scene, rendered once and read back as RGBA8. This is what the
visual-parity harness and `cargo test` use — no window, no display server.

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

### 7.4 TypeScript — browser WebGPU

```ts
import {
  Scene, WebGPURenderer, PerspectiveCamera, Mesh,
  BoxGeometry, MeshStandardMaterial, DirectionalLight,
} from "three-rs";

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

  const cube = new Mesh(
    new BoxGeometry(1, 1, 1),
    new MeshStandardMaterial(0xccd6e8, 0.45, 0.35),
  );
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

### 7.5 Porting checklist

- [ ] Replace `new THREE.*` with arena inserts + handles.
- [ ] Replace field writes with `scene.set_*` / `object_mut` / `mesh_mut`.
- [ ] Add the camera to the scene before the first render.
- [ ] Call `update_matrix_world(true)` and refresh camera matrices (Rust only).
- [ ] Replace `setAnimationLoop` with `set_frame_callback` + `run()` (Rust) or
      `requestAnimationFrame` (TS).
- [ ] Replace per-instance loops with `set_matrices_from_float32_array` (TS) or
      `InstancedBufferGeometry` (Rust).
- [ ] Add `dispose()` calls (TS) or rely on ownership (Rust).
- [ ] Set tone mapping / color space explicitly if you need Three.js parity.

---

## 8. Further reading

- `COOKBOOK.md` — five copy-pasteable recipes (rotating cube, glTF, 100k
  instancing, BVH picking, TSL shaders), each side-by-side in JS / Rust / TS.
- `README.md` — architecture, crate map, quick start.
- `packages/three-rs/README.md` — npm install, TS quick start, class table.
- `packages/three-rs/pkg/three_js.d.ts` — generated TypeScript declarations
  (the authoritative bridge surface).
- `packages/three-rs/examples/instanced-100k.ts` — end-to-end TS example with
  cleanup.
- `crates/three-core/src/scene.rs`, `world.rs`, `object3d.rs`, `handle.rs` — the
  arena scene graph.
- `crates/three-wgpu/src/renderer.rs`, `windowed.rs` — the renderer and windowed
  loop.
- `crates/three-js/src/lib.rs` — the wasm-bindgen bridge.
