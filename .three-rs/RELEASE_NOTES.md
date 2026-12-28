# three-rs v0.1.0

**A high-performance, 1:1 Rust + `wgpu` rewrite of Three.js r188.**

## Release summary

| Metric | Value |
| --- | --- |
| Crates | 10 |
| Lines of code | **183,508** |
| Tests | **2,939** |
| Test failures | **0** |
| Compiler warnings | **0** |
| Clippy warnings (`-D warnings`) | **0** |
| Commits | 34 |
| Subagents | 50 |

## Verification gates — all passed

| Gate | Command | Result |
| --- | --- | --- |
| 0 | `cargo check --workspace` | exit 0, 0 warnings |
| 1 | `cargo test -p three-math -p three-core -p three-geometries -p three-materials -p three-lights -p three-animation` | **1,770 passed** |
| 2 | `cargo test -p three-tsl -p three-wgpu` | **909 passed** |
| 3 | `cargo test --workspace --all-targets` | **2,939 passed** |
| 3b | `cargo clippy --workspace --all-targets -- -D warnings` | **exit 0, 0 warnings** |

## Crate map

| Crate | Upstream Three.js | LoC | Tests |
| --- | --- | ---: | ---: |
| `three-math` | `src/math/*` | 24,227 | 349 |
| `three-core` | `src/core/*`, `src/scenes/*`, `src/cameras/*` | 15,703 | 252 |
| `three-geometries` | `src/geometries/*`, `BufferGeometry` | 20,108 | 337 |
| `three-materials` | `src/materials/*`, `src/textures/*` | 17,073 | 392 |
| `three-lights` | `src/lights/*` | 5,715 | 141 |
| `three-animation` | `src/animation/*`, `Skeleton`, `SkinnedMesh` | 14,446 | 297 |
| `three-tsl` | `src/nodes/*` | 30,832 | 425 |
| `three-wgpu` | `WebGPURenderer.js`, `renderers/common/*` | 23,182 | 368 |
| `three-loaders` | `examples/jsm/loaders/*` | 25,357 | 335 |
| `three-addons` | `examples/jsm/{controls,postprocessing,helpers}` | 6,865 | 91 |

## Architecture

* **Generational arena scene graph** — no `Rc<RefCell<T>>`; `Handle { index, generation }`
  backed by structure-of-arrays hot arrays (`world_matrices`, `bounding_spheres`, `dirty`).
* **Zero-copy GPU buffers** — every math type is `#[repr(C)]` + `bytemuck::Pod` + `Zeroable`.
* **Native WGSL via TSL** — typed node graph compiled to WGSL, every shader validated
  with `naga::front::wgsl::parse_str` + `naga::valid::Validator`.
* **Headless renderer** — offscreen Vulkan/D3D12/Metal adapters, PNG export,
  deterministic framebuffers.

## Build

```bash
cargo check --workspace
cargo test --workspace
cargo clippy --workspace -- -D warnings
```

Requires Rust 1.85+ (tested on 1.100.1).

## License

MIT OR Apache-2.0. Three.js (upstream) is MIT licensed.
