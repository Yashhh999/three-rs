# three-rs v0.9.1

Head-to-head comparison hardening: fixes for the engine gaps found by the
Three.js r188 vs three-rs v0.9.0 GPU comparison (`three-rs-compare`).

## API parity

- **Setters before add** — `Mesh` / `PerspectiveCamera` setters now store the
  transform and apply it on `scene.add` / `scene.add_camera` (Three.js allows
  setting properties before attaching). This fixes the camera no-op, the
  `draws_10k` collapse (all meshes at the origin), and procedural-mesh
  placement. `Group.add_mesh` adopts an unattached mesh.
- **`renderer.info()`** — draw calls, triangles, points, lines and GPU memory
  (Three.js `renderer.info` parity).
- **`renderer.read_pixels()`** — RGBA8 framebuffer readback (GPU sync) for
  screenshots and benchmarks.
- **`renderer.set_shadows_enabled()`** — gates the shadow pass
  (`renderer.shadowMap.enabled`).
- **Per-instance color** — `InstancedMesh.set_color_at(index, hex)` and
  `set_colors_from_float32_array` upload `instanceColor`.
- **Shadow config** — `Light.set_shadow_map_size / set_shadow_bias /
  set_shadow_normal_bias / set_shadow_radius / set_shadow_camera`
  (`light.shadow.*` parity) replace the hard-coded 2048 map.
- **`GLTFLoader.dispose()`** alias.
- **`Scene.mesh_count()`** counts real mesh objects (was the padded arena slot
  count).
- **Scene background drives the clear colour** (`set_background` alone no
  longer leaves a black frame).
- **Browser entry** — `three-rs/browser` subpath export (`browser.mjs`)
  instantiates the wasm by hand, so the package loads in Chrome without a
  bundler or wasm-ESM support.

## Rendering

- **Scene lights drive the global light uniform** (`sync_light_uniform_from_scene`):
  ambient/hemisphere sum into the ambient term, the strongest directional sets
  the key term. Scenes without such lights keep the historical defaults.

## Engine

- **Animation write-back** — `AnimationMixer` keyframes now mutate the scene
  graph (position/quaternion/rotation/scale/morph weights/visible) via a new
  `world_binding` seam; playing a clip moves the mesh.
- **glTF dense mesh arena** — the loader pre-creates mesh objects so the mesh
  arena holds one payload per mesh (Fox 28→2 slots) instead of one per scene
  object.

## Verification

- `cargo test --workspace --all-targets` — pass.
- `cargo clippy --workspace --all-targets -- -D warnings` — clean.
- `cargo check --target wasm32-unknown-unknown -p three-wasm -p three-js` — pass.
- `tsc --noEmit` — pass.
- Headless Chrome (WebGPU) — renders, no console errors.

## Known remaining gaps

- Morph target rendering (#2) and envMap/IBL (#4) are not yet implemented.
- `read_pixels()` hangs in wasm (blocking `device.poll(wait_indefinitely)`
  deadlocks the single-threaded wasm main thread); native works.
- **Shading model**: the main pass uses a simplified Lambert shader
  (ambient + key + fill), while Three.js uses full PBR (metalness /
  roughness). This is the dominant remaining visual-parity difference — the
  scene-light sync now feeds the correct intensities, but three-rs renders
  brighter than Three.js on metallic surfaces because Lambert ignores
  metalness. Full PBR is a larger follow-up.
