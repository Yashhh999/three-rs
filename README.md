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

## WASM bundle size

The npm bridge (`crates/three-js`) is built with `wasm-pack` and optimized with
`wasm-opt -Oz`. The release profile is size-tuned (`opt-level = "z"`, fat LTO,
`codegen-units = 1`), and the `image` crate's codec set is split by target:
native builds keep every format (TIFF/BMP/TGA/ICO/EXR/AVIF/WebP/GIF/...), while
wasm32 compiles only PNG + JPEG (the browser decodes the rest via
`createImageBitmap`).

Rebuild + optimize:

```bash
wasm-pack build crates/three-js --target bundler --release --no-opt --out-dir ../../packages/three-rs/pkg
wasm-opt -Oz packages/three-rs/pkg/three_js_bg.wasm -o packages/three-rs/pkg/three_js_bg.wasm
```

### twiggy top-30 (wasm-bindgen output, pre-`wasm-opt`)

The `name` section is intact in the wasm-bindgen output, so twiggy can
attribute every function to its crate. `wasm-opt -Oz` strips the `name`
section, so the final binary is profiled separately.

**Before (v0.8.0: `opt-level = 3`, thin LTO) — 6,910,795 B total:**

| Shallow bytes | % | Item |
| ---: | ---: | --- |
| 1,378,618 | 19.95 | `"function names" subsection` |
| 711,050 | 10.29 | `data segment ".rodata"` |
| 41,152 | 0.60 | `wgpu_core::command::render::encode_render_pass` |
| 39,188 | 0.57 | `naga::valid::Validator::validate_impl` |
| 38,521 | 0.56 | `image::io::ImageReader<Cursor<&[u8]>>::make_decoder` |
| 38,404 | 0.56 | `naga::front::wgsl::lower::Lowerer::call_builtin` |
| 34,685 | 0.50 | `wgpu_core::command::CommandEncoder::encode_commands` |
| 31,983 | 0.46 | `wgpu_core::device::queue::Queue::submit_inner` |
| 27,320 | 0.40 | `naga::back::glsl::writer::Writer::write_expr` |
| 26,602 | 0.38 | `naga::valid::Validator::validate_block_impl` |
| 21,917 | 0.32 | `exr::image::recursive::...::read_pixels` |
| 21,750 | 0.31 | `three_wgpu::renderer::WebGpuRenderer::render_buckets` |
| 21,083 | 0.31 | `three_loaders::gltf_loader::GltfParser::build_document` |
| 20,415 | 0.30 | `zune_jpeg::decoder::JpegDecoder::parse_entropy_coded_data` |
| 19,966 | 0.29 | `naga::valid::Validator::validate_expression` |
| 19,869 | 0.29 | `wgpu_hal::gles::Device::create_shader` |
| 19,359 | 0.28 | `naga::compact::compact` |
| 18,932 | 0.27 | `naga::back::pipeline_constants::process_overrides` |
| 18,856 | 0.27 | `three_loaders::gltf_loader::SceneBuilder::load_mesh` |
| 18,809 | 0.27 | `exr::meta::header::Header::read` |
| 18,791 | 0.27 | `naga::front::wgsl::lower::Lowerer::lower` |
| 18,345 | 0.27 | `exr::image::read::image::ReadImage::from_chunks` |
| 17,694 | 0.26 | `wgpu_core::command::ray_tracing::build_acceleration_structures` |
| 17,357 | 0.25 | `png::decoder::stream::StreamingDecoder::parse_u32` |
| 17,315 | 0.25 | `naga::front::wgsl::lower::Lowerer::block` |
| 17,017 | 0.25 | `zune_jpeg::decoder::JpegDecoder::parse_entropy_coded_data` |
| 15,687 | 0.23 | `zune_jpeg::decoder::JpegDecoder::parse_marker_dispatch` |
| 15,414 | 0.22 | `naga::valid::analyzer::FunctionInfo::process_expression` |
| 15,264 | 0.22 | `naga::front::wgsl::error::Error::as_parse_error` |
| 15,212 | 0.22 | `naga::back::glsl::writer::Writer::write_stmt` |
| 4,174,220 | 60.40 | ... and 10,821 more |
| **6,910,795** | **100.00** | **Σ [10,851 total rows]** |

**After (v0.7.0 hardening: `opt-level = "z"`, fat LTO) — 8,153,597 B total:**

| Shallow bytes | % | Item |
| ---: | ---: | --- |
| 3,727,704 | 45.72 | `"function names" subsection` |
| 703,570 | 8.63 | `data segment ".rodata"` |
| 47,449 | 0.58 | `wgpu_core::command::CommandEncoder::encode_commands` |
| 33,867 | 0.42 | `wgpu_core::command::render::encode_render_pass` |
| 32,494 | 0.40 | `naga::front::wgsl::lower::Lowerer::call_builtin` |
| 23,952 | 0.29 | `naga::back::glsl::writer::Writer::write_expr` |
| 22,485 | 0.28 | `naga::valid::Validator::validate_impl` |
| 20,909 | 0.26 | `tiff::decoder::ifd::Entry::val` |
| 17,894 | 0.22 | `naga::valid::Validator::validate_block_impl` |
| 16,956 | 0.21 | `naga::proc::constant_evaluator::ConstantEvaluator::math` |
| 15,320 | 0.19 | `naga::front::wgsl::error::Error::as_parse_error` |
| 15,063 | 0.18 | `png::decoder::stream::StreamingDecoder::parse_u32` |
| 14,314 | 0.18 | `naga::valid::Validator::validate_expression` |
| 14,176 | 0.17 | `three_loaders::gltf_loader::GltfLoader::parse_with_base` |
| 13,744 | 0.17 | `naga::front::wgsl::Frontend::inner` |
| 13,730 | 0.17 | `wgpu_core::device::queue::Queue::submit_inner` |
| 13,393 | 0.16 | `three_wgpu::renderer::WebGpuRenderer::render_buckets` |
| 12,958 | 0.16 | `naga::back::glsl::writer::Writer::write_stmt` |
| 11,719 | 0.14 | `three_loaders::gltf_loader::SceneBuilder::load_node_shallow` |
| 11,043 | 0.14 | `exr::meta::header::Header::read` |
| 10,544 | 0.13 | `zune_jpeg::decoder::JpegDecoder::decode_mcu_ycbcr_baseline_inner` |
| 10,230 | 0.13 | `wgpu_hal::gles::Queue::process` |
| 10,125 | 0.12 | `naga::front::wgsl::parse::Parser::global_decl` |
| 10,083 | 0.12 | `wgpu_core::device::resource::Device::create_render_pipeline_or_error_inner` |
| 9,433 | 0.12 | `elem[0]` |
| 9,380 | 0.12 | `three_loaders::gltf_loader::SceneBuilder::load_material` |
| 9,271 | 0.11 | `image_webp::lossless::decoder::reverse_transform::apply_predictor_transform` |
| 9,124 | 0.11 | `png::filter::unfilter` |
| 8,639 | 0.11 | `wgpu_hal::gles::Adapter::expose` |
| 8,581 | 0.11 | `wgpu_hal::gles::Device::create_pipeline` |
| 3,275,447 | 40.17 | ... and 20,641 more |
| **8,153,597** | **100.00** | **Σ [20,671 total rows]** |

> The pre-`wasm-opt` after-build is larger than the before-build because
> `opt-level = "z"` keeps more functions (less inlining), which inflates the
> `name` section from 1.38 MB to 3.73 MB. The code section itself shrinks from
> 4.75 MB to 3.64 MB. `wasm-opt -Oz` strips the `name` section, so the final
> binary is smaller.

### Final sizes (`wasm-opt -Oz`, binaryen 130)

| | raw | gzipped (gzip -9) |
| --- | ---: | ---: |
| before | 5,067,684 B (4,950 KB) | 1,920,456 B (1,875 KB) |
| after | 3,880,507 B (3,790 KB) | 1,550,694 B (1,514 KB) |
| delta | -1,187,177 B (-23.4%) | -369,762 B (-19.3%) |

The 450 KB gzipped target was **not** met. The remaining bundle is dominated by
`wgpu` + `naga` (WebGPU/WebGL backends, WGSL frontend/validator, GLSL writer)
and the three-rs bridge itself. The `image` codec gating is only partially
effective: `three-materials` also depends on `image` with default features, and
Cargo feature unification re-enables the TIFF/EXR/WebP/GIF/AVIF codecs on
wasm32. Gating `three-materials` too would remove the remaining codec bloat.

## License

MIT OR Apache-2.0. Three.js (the upstream reference) is MIT licensed.
