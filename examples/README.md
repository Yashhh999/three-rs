# three-rs examples

Headless, deterministic reference scenes used by the visual-parity suite
(`three-addons::HeadlessHarness`). Every example renders offscreen via `wgpu`
and exports a PNG plus a `CaptureReport`.

Run with:

```bash
cargo run --example <name>
cargo test --example <name>   # asserts non-blank + deterministic output
```

## Planned scenes (Wave 3)

| Example | Upstream reference | Exercises |
| --- | --- | --- |
| `damaged_helmet_gltf` | `webgl_loader_gltf.html` | GLTFLoader, PBR, IBL, Draco |
| `pbr_spheres_ibl` | `webgl_materials_physical_clearcoat.html` | MeshPhysicalMaterial, PMREM |
| `instanced_cubes_100k` | `webgl_instancing_dynamic.html` | InstancedMesh, multi-draw-indirect |
| `skinned_animation` | `webgl_animation_skinning_blending.html` | Skeleton, SkinnedMesh, AnimationMixer |
| `cascaded_shadows` | `webgl_shadowmap_pcss.html` | CSM, directional shadow cascades |
| `bloom_postprocessing` | `webgl_postprocessing_unreal_bloom.html` | EffectComposer, UnrealBloomPass |
| `fog_tonemapping` | `webgl_fog.html` | FogExp2, ACESFilmic, AgX |
| `morph_targets` | `webgl_morphtargets_sphere.html` | MorphTargets, influences |
| `raycaster_picking` | `webgl_interactive_cubes.html` | Raycaster, intersections |
| `text_geometry` | `webgl_geometry_text.html` | ShapeGeometry, ExtrudeGeometry |
| `points_particles` | `webgl_points_dynamic.html` | PointsMaterial, BufferAttribute |
| `lines_dashed` | `webgl_lines_dashed.html` | LineDashedMaterial |
| `cube_camera_refraction` | `webgl_materials_cubemap_refraction.html` | CubeCamera, CubeTexture |
| `room_environment` | `webgl_materials_envmaps_exr.html` | RoomEnvironment, EXRLoader |
| `headless_triangle` | (smoke test) | offscreen device creation |

## Harness contract

```rust
let mut harness = HeadlessHarness::new(1920, 1080)?;
let report = harness.capture("damaged_helmet_gltf", &scene, &camera)?;
assert!(report.non_blank);
assert!(report.deterministic);
assert!(report.frame_time_ms < 100.0);
```

`CaptureReport` fields: `name`, `non_blank`, `mean_luma`, `stddev_luma`,
`unique_colors`, `frame_time_ms`, `png_sha256`, `deterministic`, `passed`.
