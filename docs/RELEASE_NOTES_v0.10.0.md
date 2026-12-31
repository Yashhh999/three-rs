# three-rs v0.10.0 — PBR shading, morph targets, envMap/IBL, async wasm readback

This release closes the remaining visual-parity gaps found by the Three.js
head-to-head comparison (17-gap audit). v0.9.1 fixed 15 of 17; v0.10.0 fixes
the remaining four (#2 morph, #4 envMap/IBL, #7 wasm readback, #11 full PBR).

## Comparison gaps closed

### #11 Full PBR (metallic-roughness) shading — the dominant visual gap

The main and storage passes used a simplified Lambert shader
(`ambient + key·NdotL + fill·NdotL`), while Three.js r188 uses the
metallic-roughness PBR model. three-rs therefore rendered much brighter than
Three.js and ignored `roughness` / `metalness` entirely.

Both WGSL shaders now implement the Three.js BRDF:

- **Diffuse**: `diffuseColor · irradiance / π` (the missing `1/π` is why the
  old output was ~3× too bright), with `diffuseColor = baseColor · (1 − metalness)`.
- **Specular**: GGX normal-distribution × Smith geometry × Schlick Fresnel,
  `F0 = mix(0.04, baseColor, metalness)`, evaluated for the key and fill
  lights (`D·G·F·NdotL / (4·NdotL·NdotV + ε) · lightColor`).
- **Ambient**: indirect diffuse from the ambient light colour × intensity.
- **Emissive**: `emissive · emissiveIntensity` added directly.
- **Unlit**: `MeshBasicMaterial` short-circuits to the base colour.

Plumbing:

- `MaterialUniform.roughness_metalness` is now populated from the actual
  material (previously hard-coded to `(1.0, 0.0)`); a `shading` vector carries
  the unlit flag and env-map intensity.
- `LightUniform` gained `key_direction`, `fill_direction`, `key_color`,
  `fill_color`, `ambient_color` (96 bytes). The scene-light sync derives the
  key direction from the strongest directional light's world position and
  target, and the colours from the lights themselves.
- `MeshBasicMaterial` renders unlit; `MeshStandardMaterial` /
  `MeshPhysicalMaterial` render with their roughness/metalness.
- The storage/instancing path now builds `DrawObject` records with the full
  material uniform (it previously used a colour-only fallback, so PBR
  parameters never reached the storage shader).

### #2 glTF morph targets

glTF morph targets previously rendered in bind pose: the loader stored
`morph_attributes` and `morph_target_influences`, but the renderer ignored
them.

- A second vertex buffer (slot 1, 96-byte stride) carries up to **4** morph
  targets, each as an interleaved `(position delta, normal delta)` pair
  (locations 3–10). Deltas are computed CPU-side
  (`target − base` for absolute targets, `target` for relative), matching
  Three.js `morphtarget_vertex.glsl`.
- The vertex shaders blend the deltas by `morph_influences` before the model
  transform, in both the main and storage pipelines.
- Influences ride in the existing `ObjectUniform` padding (renamed
  `morph_influences: vec4<f32>`) — **no uniform layout growth**, so the
  dynamic-offset math and `DrawObject` storage records are unchanged.
- Non-morph geometries bind a shared zero buffer for slot 1.
- JS bridge: `Object3D.morph_target_count()`,
  `set_morph_target_influence(index, value)`, `morph_target_influences()`,
  `set_morph_target_influences(Float32Array)` (mirrored on `Mesh`), so
  `scene.traverse(o => …)` can drive glTF morphs.

### #4 envMap / IBL with prefiltered mipmaps

`MeshStandardMaterial.envMap` / `MeshPhysicalMaterial.envMap` now light the
scene (previously the field was stored but ignored):

- The equirectangular environment texture is uploaded with a **full
  GPU-prefiltered mip chain** (`floor(log2(max_dim)) + 1` levels) using the
  existing `MipmapGenerator` (per-level 2×2 box-filter blit).
- Both PBR fragment shaders sample it for **diffuse irradiance** (normal
  direction, max LOD) and **specular radiance** (reflection vector,
  `LOD = roughness · maxLod`), scaled by `env_map_intensity`. `π` cancels
  against the `1/π` BRDF factor (Three.js `getIBLIrradiance` parity).
- The texture bind group is extended with `env_map` / `env_sampler`
  (bindings 2–3); the cache key is the composite
  `(base_color, env_map, emissive_map)` handle triple. Materials without an
  env map bind a shared 1×1 black fallback and the IBL block is gated on
  `shading.y > 0.0` (byte-identical to no env map).
- JS bridge: `Material.set_env_map(texture)` / `set_env_map_intensity(v)`.

### Emissive maps

`emissiveMap` is now sampled at the fragment UV and multiplied by the
emissive colour × intensity (Three.js parity). Previously the flat emissive
factor was added, which made glTF models with an `emissiveFactor` ×
`emissiveTexture` (e.g. DamagedHelmet) render far too bright. The emissive
slot (bindings 4–5) binds a shared 1×1 white fallback so
`emissive · white == emissive` for materials without a map. JS bridge:
`Material.set_emissive_map(texture)`.

### #7 wasm `read_pixels` no longer deadlocks

The synchronous `read_pixels()` blocked in
`device.poll(wait_indefinitely())`, which never returns on wasm: WebGPU
completion callbacks are delivered by the JS event loop, and the single
wasm thread was parked. It now:

- returns a clear error on wasm (`read_pixels() is synchronous and
  deadlocks…`), and
- exposes `read_pixels_async() -> Promise<Uint8Array>` (Three.js
  `readRenderTargetPixelsAsync` parity). The future polls with
  `PollType::Poll` and yields via a **macrotask** (`setTimeout(0)`); a
  microtask yield would starve the browser task queue and never observe the
  completion. Native `read_pixels()` is unchanged.

Also fixed readback channel order: browser canvases prefer `Bgra8Unorm`, so
raw readback had R/B swapped relative to Three.js `readRenderTargetPixels`
(RGBA8). Readback now converts BGRA→RGBA.

## Known remaining limitations

- Morph targets are capped at 4 per geometry (WebGPU's 16-attribute limit);
  the shadow pass does not apply morph deltas.
- envMap is equirectangular (no cube-map or HDR env maps) and uses a
  box-filtered mip chain rather than importance-sampled split-sum PMREM; the
  equirect seam wraps only when the texture's `wrapS` is `Repeat`.
- The main pass is still a single-material shader (no per-pixel normal maps,
  occlusion, metalness/roughness maps, or multi-light loops); PBR is
  evaluated for the key + fill rig with scalar material parameters.
- `MeshPhysicalMaterial` extras (clearcoat, sheen, transmission,
  iridescence) are ignored; only the standard metallic-roughness parameters
  are read.

## Verification

- `cargo test --workspace --all-targets` — 0 failed.
- `cargo clippy --workspace --all-targets -- -D warnings` — 0 warnings.
- `cargo check --target wasm32-unknown-unknown` — clean.
- `tsc --noEmit` — clean.
- Headless Chrome: 0 console errors, all comparison scenes render.
- Browser readback test: sync throws, async resolves `width·height·4` bytes
  with the correct clear colour.

## Measured visual parity (Three.js r188 vs three-rs)

Mean absolute error per channel (0–255, lower is better), 1280×800,
ACES tone mapping, identical scene/camera/lighting. v0.9.1 = Lambert,
v0.10.0 = PBR.

| Scene | v0.9.1 MAE | v0.10.0 MAE | v0.9.1 PSNR | v0.10.0 PSNR |
| --- | --- | --- | --- | --- |
| instanced_100k | 67.38 | **16.00** | 11.14 | **22.19** |
| draws_10k | 81.57 | **10.27** | 7.48 | **23.35** |
| transmission | 8.19 | **1.73** | 19.39 | **26.07** |
| fox | 2.74 | **1.68** | 22.78 | **24.85** |
| morph_primitives | 3.56 | **1.02** | 21.94 | **27.57** |
| damaged_helmet | 7.83 | **4.95** | 19.33 | **21.95** |

**All six scenes improve.** The missing `1/π` BRDF factor was the dominant
error (instanced_100k MAE 67→16, draws_10k 82→10). Morph targets now render
(morph_primitives 3.6→1.0), and the emissive-map fix brings DamagedHelmet
below its v0.9.1 Lambert baseline (7.8→5.0). The remaining gaps are the
unsupported per-pixel normal/occlusion/metalness/roughness maps and the
~12% brightness difference from the scalar-parameter PBR (no env map in the
harness scenes).
