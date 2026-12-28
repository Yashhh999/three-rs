# three-rs examples

15 headless, deterministic reference scenes used by the visual-parity suite.
Every example renders offscreen via `wgpu` (no display required), exports a
PNG, and asserts **non-blank** + **byte-identical deterministic** output.

All examples live here (`crates/three-addons/examples/`) and are cargo
example targets of the `three-addons` package.

## Run

```bash
# Interactive (opens a winit window; arrow keys orbit, wheel zooms, Esc quits)
cargo run -p three-addons --example <name>

# Headless: render, verify, write a PNG to $TEMP/three-rs-examples/<name>.png
cargo run -p three-addons --example <name> -- --headless

# Acceptance test: renders twice, asserts non-blank + deterministic + PNG sig
cargo test -p three-addons --example <name>

# All 15 example acceptance tests
cargo test -p three-addons --examples
```

> **Note:** `--headless` is a program argument, so it only works with
> `cargo run … -- --headless`. libtest rejects it (`cargo test … -- --headless`
> → "Unrecognized option"). The `#[test]` acceptance functions always run
> headless and are invoked with `cargo test -p three-addons --example <name>`
> (no flag).

## Reference scenes (all 15 delivered, v0.2.0)

| Example | Upstream reference | Exercises |
| --- | --- | --- |
| `damaged_helmet_gltf` | `webgl_loader_gltf.html` | GLTFLoader, PBR, IBL |
| `pbr_spheres_ibl` | `webgl_materials_physical_clearcoat.html` | MeshPhysicalMaterial, PMREM |
| `instanced_cubes_100k` | `webgl_instancing_dynamic.html` | InstancedMesh, multi-draw-indirect |
| `skinned_animation` | `webgl_animation_skinning_blending.html` | Skeleton, SkinnedMesh, AnimationMixer |
| `cascaded_shadows` | `webgl_shadowmap_pcss.html` | CSM, directional shadow cascades |
| `bloom_postprocessing` | `webgl_postprocessing_unreal_bloom.html` | UnrealBloomPass, 5-mip Gaussian |
| `fog_tonemapping` | `webgl_fog.html` | FogExp2, ACESFilmic, AgX, Neutral |
| `morph_targets` | `webgl_morphtargets_sphere.html` | MorphTargets, influences |
| `raycaster_picking` | `webgl_interactive_cubes.html` | Raycaster, intersections |
| `text_geometry` | `webgl_geometry_text.html` | ShapeGeometry, ExtrudeGeometry |
| `points_particles` | `webgl_points_dynamic.html` | PointsMaterial, BufferAttribute |
| `lines_dashed` | `webgl_lines_dashed.html` | LineDashedMaterial |
| `cube_camera_refraction` | `webgl_materials_cubemap_refraction.html` | CubeCamera, CubeTexture |
| `room_environment` | `webgl_materials_envmaps_exr.html` | RoomEnvironment, IBL |
| `headless_triangle` | (smoke test) | offscreen device creation |

## Headless pipeline

Each example follows the same contract:

```rust
let renderer = WebGpuRenderer::new_headless(640, 480)?; // no window/surface
// …build Scene + Camera…
let frame = renderer.render(&scene, &camera)?;          // warm-up (lazy HDR target)
let a = renderer.render(&scene, &camera)?;              // verified render
let b = renderer.render(&scene, &camera)?;              // determinism check
assert!(!a.is_blank(0));
assert_eq!(a.to_png()?, b.to_png()?);                   // byte-identical
```

`Frame` (from `three-wgpu::headless`) exposes `is_blank`, `to_png`,
`mean_luma`, `stddev_luma`, `unique_colors`. The warm-up frame is required
because the HDR post path lazily creates its `rgba16float` target/pipeline on
first use; renders 2+ are byte-identical.

## Known renderer limitations (documented, post-gate repair)

* **Per-draw uniform state leak** — multi-material scenes may render with the
  last object's material state. Examples work around this with per-mesh
  passes / CPU compositing. Acceptance tests check non-blank + deterministic,
  not visual correctness. See `.three-rs/JOURNAL.md` repair backlog.
* **`PlaneGeometry` ground** — a single-quad ground is drawn with the main
  mesh's state (full-screen fill). Examples keep it for determinism.
