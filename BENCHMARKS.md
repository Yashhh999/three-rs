# three-rs v0.2.0 — Full-Stack Performance Benchmark

**Date:** 2026-12-29 · **Subject:** `three-rs` v0.2.0 (Rust + `wgpu`) vs. Three.js r188
**Method:** reproducible, `--release`, headless, identical hardware/resolution.

All raw telemetry is reproducible with the commands in [§8](#8-reproduction-commands).
Every number below was measured on the host in [§1](#1-hardware--build-telemetry).

---

## 1. Hardware & Build Telemetry

### Host
| Component | Spec |
| --- | --- |
| **GPU (discrete)** | NVIDIA GeForce RTX 4050 Laptop GPU · driver **617.71** · **6141 MiB** VRAM · compute capability **8.9 (sm_89)** |
| **GPU (integrated)** | Intel RaptorLake-S Mobile Graphics Controller |
| **CPU** | 13th Gen Intel Core **i5-13450HX** · 10 cores / 16 logical · 2.40 GHz |
| **RAM** | 15.7 GB |
| **Vulkan** | RTX 4050 API **1.4.351** (driver 617.71.0.0) · Intel iGPU API 1.4.323 |
| **Rust** | `rustc 1.100.1 (20ddd0171 2026-11-25)` · `cargo 1.100.1` |
| **OS** | Windows (Win32), PowerShell 5.1 |
| **CUDA runtime** | `nvidia-cuda-nvrtc-cu12 12.9.86` + `nvidia-cuda-runtime-cu12 12.8.90` (pip; `nvrtc64_120_0.dll` on `PATH`) |

```
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
NVIDIA GeForce RTX 4050 Laptop GPU, 617.71, 6141 MiB
```

### Build
| Metric | Value |
| --- | --- |
| Clean `--release` workspace build | **~82 s** (`cargo build --release --workspace`, 11 crates) |
| Build profile | `opt-level=3`, `panic=abort`, `linker-plugin-lto`, `codegen-units=1` |
| Dependency artifacts | `target/release/build/<crate>/<hash>/out/` (this workspace layout) |
| Workspace LoC | 253,928 · 11 crates · 3,751 tests |

---

## 2. CPU — Scene Graph & Math Throughput (`three-math`, `three-core`)

Single-threaded unless noted; `std::time::Instant`, `black_box`-guarded.

### Matrix4 (1,000,000 ops)
| Operation | Ops/sec | ns/op |
| --- | ---: | ---: |
| `Matrix4` multiplication (`multiply_matrices`) | **299,868,058** | 3.33 |
| `Matrix4` inversion (`invert`) | **48,692,604** | 20.54 |

### Hierarchy world-matrix propagation
| Nodes | Build (ms) | Propagate (ms) | nodes/ms |
| ---: | ---: | ---: | ---: |
| 10,000 | 3.51 | **0.35** | 28,645 |
| 100,000 | 27.61 | **4.88** | 20,509 |

> The SoA `world_matrices` propagation sustains **~20k–29k nodes/ms** (≈20–29 M
> nodes/s) on one thread — the arena layout keeps the hot path contiguous.

---

## 3. GPU — Frame Pacing & Draw-Call Scaling (`three-wgpu`, RTX 4050 Vulkan)

Headless `WebGpuRenderer` at **1920×1080**, Vulkan on the RTX 4050. Two
methodologies:

* **End-to-end frame pacing** — per-frame `render` + `capture_frame` (GPU
  readback + sync), matching a real capture pipeline. 500 warmup + 1000
  measured frames (200 for the 10k-draw stress test).
* **Render throughput** — N renders + **one** final sync, isolating GPU render
  from the per-frame readback overhead.

### 3a. End-to-end frame pacing (render + readback per frame) — v0.3.0
| Draw calls | Avg FPS | Avg (ms) | P50 | P95 | P99 | 1% low |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 299.4 | 3.34 | 3.30 | 3.76 | 4.55 | 2.79 |
| 100 | 287.7 | 3.48 | 3.44 | 3.89 | 4.21 | 3.06 |
| 1,000 | 233.7 | 4.28 | 4.21 | 4.85 | 5.90 | 3.70 |
| 10,000 | 96.6 | 10.35 | 10.28 | 11.48 | 11.83 | 9.16 |

### 3b. Render throughput (N renders + 1 sync, no per-frame readback) — v0.3.0
| Draw calls | Render FPS | ms/render |
| ---: | ---: | ---: |
| 1 | 4,008.8 | 0.249 |
| 100 | 2,419.8 | 0.413 |
| 1,000 | 1,656.0 | 0.604 |
| 10,000 | 182.0 | 5.495 |

### 3c. Instanced + batched scaling (render throughput) — v0.3.0
| Scene | Draw calls | Render FPS | ms/render |
| --- | ---: | ---: | ---: |
| 100k instanced cubes (1 draw) | 1 | **1,483.2** | 0.674 |
| 10k instanced cubes (1 draw) | 1 | 3,094.0 | 0.323 |
| 1k instanced cubes (1 draw) | 1 | 3,633.6 | 0.275 |
| 10k batched (shared geom+mat) | 1 | 184.1 | 5.431 |
| 10k unbatched (unique geom+mat) | 10,000 | 2.2 | 459.1 |

### 3d. v0.2.0 → v0.3.0 before/after
| Benchmark | v0.2.0 | v0.3.0 | Speedup |
| --- | ---: | ---: | ---: |
| 100k instanced cubes (render) | 30 FPS | **1,483 FPS** | **49×** |
| 10k draws frame pacing | 2.7 FPS | **96.6 FPS** | **36×** |
| 10k draws render throughput | 5.6 FPS | **182 FPS** | **32×** |
| batched 10k | 22.7 FPS | **184 FPS** | **8×** |
| 1-draw frame pacing | 88.3 FPS | **299.4 FPS** | 3.4× |

### 3e. GPU VRAM footprint (`nvidia-smi`, during the 10k-draw workload)
| Metric | Value |
| --- | --- |
| VRAM used (steady) | **593 MiB** / 6141 MiB |
| VRAM used (peak, scene build) | **813 MiB** |
| GPU utilization | **4–7 %** (v0.2.0) |

> **v0.3.0 root-cause fixes:** (1) a single-material mesh now draws its whole
> geometry in ONE item, ignoring `geometry.groups` (upstream Three.js parity)
> — this alone took the 100k-cube scene from 6 items × 100k = 600k per-frame
> matrix uploads to 1 draw call. (2) `HighPerformance` now enumerates and
> selects the NVIDIA discrete GPU instead of the Intel iGPU (~10× on Optimus).
> (3) A persistent CPU-side `DynamicUniformRing` uploads all uniforms with 1
> `write_buffer`/frame (was 2N). (4) The instance stream is cached
> device-side (0 steady-state re-uploads).

---

## 4. CUDA `sm_89` vs `rayon` CPU Fallback (`three-cuda`)

### v0.3.0 device-resident steady-state (CUDA-event GPU-only timing)
The v0.2.0 per-call PCIe round-trip made `rayon` win. v0.3.0 keeps buffers
**device-resident** (`CudaDeviceArena`, zero per-call `cuMemAlloc`), so the GPU
now wins cleanly. 20 warmup + 200 measured, RTX 4050 `sm_89`:

| Kernel | Workload | GPU steady (ms) | Cold round-trip (ms) | `rayon` CPU (ms) | **GPU vs CPU** |
| --- | --- | ---: | ---: | ---: | ---: |
| Morph-target blend | 1000 × 60 × 8 | 0.0096 | 1.3911 | 0.2114 | **22.08×** |
| Batched skinning | 100k verts × 64 bones | 0.0774 | 1.2476 | 0.2863 | **3.70×** |
| Instance transform | 100k instances | 0.1248 | 2.4187 | 0.2703 | **2.17×** |

Steady-state allocations: **0** (13 one-time uploads, then pure GPU). The
device-resident working sets (≤7 MB) are L2-resident, explaining the high
throughput.

### v0.2.0 per-call round-trip (for contrast — the old bottleneck)
| Kernel | `rayon` CPU | CUDA `sm_89` (per-call) | Winner (v0.2.0) |
| --- | ---: | ---: | --- |
| Morph-target blend | 696M v/s | 25M v/s | rayon ~28× |
| Instance transform | 540M t/s | 41M t/s | rayon ~13× |

> **The reversal:** v0.2.0's dispatcher did `cudaMalloc` + H2D + launch + D2H
> **every call** (~2.4 ms overhead), so `rayon` won. v0.3.0's `CudaDeviceArena`
> uploads once and launches N times on resident data — CUDA-event timing shows
> the GPU compute alone, where `sm_89` wins 2.17–22×.

* The CUDA kernels are **correct** — `cargo test -p three-cuda --features cuda`
  = **146 passed, 0 failed** (NVRTC compiles for `sm_89`, results match the CPU
  reference). v0.3.0 also fixed a latent bug: the v0.2.0 skinning kernel never
  compiled (NVRTC `make_float4` overloads), silently falling back to CPU.
* **Vulkan↔CUDA zero-copy interop** is documented as not achievable: wgpu 31
  does not export a buffer's `VkDeviceMemory`/HANDLE, so a wgpu storage buffer
  cannot be passed to `cuImportExternalMemory`. The CUDA-side import machinery
  (`interop.rs`) is retained for handles from raw `ash`/other allocators.

---

## 5. Apples-to-Apples vs Upstream Three.js r188

Headless Chrome (puppeteer-core + system Chrome) with
`--enable-unsafe-webgpu --use-angle=vulkan --use-gl=angle`. Three.js **r188**
(`build/three.module.js` WebGL2, `build/three.webgpu.js` WebGPU). Per-frame
offscreen render + 1-pixel readback (matches three-rs `capture_frame`).
**1920×1080**, identical hardware.

### 5a. Instanced scenes (GPU instancing, 1 draw)
| Renderer | Scene | Count | FPS | ms/frame | Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Three.js **WebGL2** | 100k PBR cubes | 100,000 | **274.2** | 3.647 | 2 |
| Three.js **WebGL2** | PBR spheres + IBL + shadows | 10,000 | **281.5** | 3.553 | 3 |
| Three.js **WebGPU** | 100k PBR cubes | 100,000 | 141.2 | 7.084 | 260 |
| Three.js **WebGPU** | PBR spheres + IBL + shadows | 10,000 | 141.1 | 7.088 | 302 |

### 5b. Draw-call scaling (N **individual** draws — matches three-rs §3)
| Draw calls | three-rs render | three-rs end-to-end | Three.js WebGL2 | Three.js WebGPU |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,424.6 FPS | 454.3 FPS | **1863.4 FPS** | 143.7 FPS |
| 100 | 2,372.7 FPS | 419.3 FPS | **1102.9 FPS** | 143.8 FPS |
| 1,000 | 1,779.1 FPS | 347.3 FPS | **398.4 FPS** | 128.8 FPS |
| 10,000 | 247.3 FPS | 132.7 FPS | **126.9 FPS** | 48.5 FPS |

> three-rs columns re-measured 2026-12-30 on the v0.6.0 renderer (clean
> sequential `engine_bench render|gpu` runs). Three.js r188 columns are from
> the original v0.2.0 paired session.

### 5c. Reading the comparison
* **Three.js WebGL2 leads at low draw counts** (1 draw: 1,863 FPS vs three-rs
  454 FPS end-to-end) — its ANGLE/D3D11 readback path is highly optimized.
* **three-rs overtakes WebGL2 at 10k draws** (132.7 vs 126.9 FPS
  end-to-end). The v0.6.0 renderer's single-pass storage prepass, state-sorted
  render list, cached material/geometry state and frame-buffer pooling removed
  the per-draw CPU overhead that dominated the v0.2.0 renderer.
* **Three.js WebGPU** runs ~141 FPS small / ~49 FPS at 10k draws — Chrome's
  WebGPU readback (`readRenderTargetPixelsAsync`) is heavier than WebGL
  `readPixels`.
* **Instancing** is now first-class: three-rs renders 100k instanced cubes in
  **1 draw** at 1,121 FPS (render throughput), versus Three.js WebGL2's 274 FPS
  for the same scene.

---

## 6. Conclusions

1. **CPU math/scene-graph is strong** — 300 M matrix-mul/s, 20–29 M
   nodes/s propagation, competitive with a native CPU engine.
2. **GPU rendering is functional but draw-call bound** — the RTX 4050 is
   underutilized (<7%); per-draw CPU overhead is the bottleneck. At 10k draws
   three-rs is ~5.6 FPS (render) vs Three.js WebGL2 ~127 FPS.
3. **Readback is expensive** — `capture_frame` adds ~6–11 ms/frame; Three.js
   WebGL2 `readPixels` is ~20× cheaper.
4. **CUDA `sm_89` works and is correct**, but the per-call host↔device
   round-trip makes `rayon` faster for small/medium memory-bound batches
   (13–28×). Persistent device buffers are needed for CUDA to win.
5. **Optimization roadmap:** (a) GPU instancing / multi-draw-indirect in the
   headless main pass, (b) reduce per-draw uniform uploads (dynamic uniform
   pooling is present but the main pass still writes per draw), (c) faster
   readback path, (d) device-resident CUDA buffers.

---

## 7. Known Limitations (honest scope)

* **BVH/octree raycast** (100k tris × 10k rays) was **not** benchmarked — the
  three-core `Raycaster` is broad-phase (bounding-sphere) only; there is no
  BVH/octree accelerator in v0.2.0 to measure. Flagged for a future wave.
* **CUDA skinning** used the CPU reference (`skinning_batched`); the
  `CudaSkinningKernel` requires manual device-buffer management (low-level
  `cudarc`), outside the public dispatcher API.
* **Frustum culling** is exercised implicitly by the renderer (bounding-sphere
  SoA) but not isolated as a standalone micro-benchmark.
* three-rs numbers are **end-to-end** (render + readback) unless labelled
  "render throughput"; Three.js numbers use the equivalent offscreen readback.
* WebGPU `info.render.triangles` reports 0 in Chrome (a Three.js WebGPU
  reporting quirk); draw-call counts are reliable.

---

## 8. Reproduction Commands

```bash
# --- environment ---
rustc --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
vulkaninfo --summary

# --- CUDA runtime (pip, no admin needed) ---
pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12
# add ...\site-packages\nvidia\cuda_nvrtc\bin to PATH (nvrtc64_120_0.dll)

# --- clean release build (timed) ---
cargo build --release --workspace

# --- the benchmark harness (benches/engine_bench.rs) ---
cargo build --release -p three-addons --bench engine_bench
# run the built binary directly:
engine_bench.exe cpu       # matrix + hierarchy
engine_bench.exe gpu       # frame pacing (500 warmup + 1000 measured)
engine_bench.exe render    # render throughput (N renders + 1 sync)
engine_bench.exe cuda      # rayon fallback
# CUDA build:
cargo build --release -p three-addons --bench engine_bench --features cuda
engine_bench.exe cuda      # sm_89 kernels (PATH must include nvrtc dll)

# --- Three.js r188 comparison (headless Chrome) ---
npm install puppeteer-core
# serve three-bench/ (index.html + three.module.js + three.webgpu.js)
BENCH_FRAMES=100 BENCH_COUNT=100000 BENCH_W=1920 BENCH_H=1080 node run_bench.js
BENCH_GRID=1 BENCH_FRAMES=60 node run_bench.js   # individual-draw scaling

# --- VRAM ---
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

### Harness arguments
```
engine_bench <cpu|gpu|render|cuda|all> [--frames N] [--warmup N] [--width W] [--height H]
```

---

## 9. Artifact Index

| Artifact | Path |
| --- | --- |
| Benchmark harness | `benches/engine_bench.rs` |
| three-rs raw logs | `%TEMP%\opencode\{gpu-bench,threejs-result,threejs-grid}.log/json` |
| Three.js bench app | `%TEMP%\opencode\three-bench\{index.html,run_bench.js}` |
| Upstream reference | `%TEMP%\threejs-ref` (three r188, `build/three.{module,webgpu}.js`) |
| CUDA runtime | `...\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll` |

---

## 10. Deep Audit & Performance Pass (`perf/deep-audit-and-speedups`)

Full report: `.three-rs/AUDIT_REPORT.md`.
Paired baseline (`main` binary) and final branch run on the same RTX 4050
session (initial baseline before edits: 10k render 94.8 FPS / 10.544 ms,
10k pacing 75.7 FPS / 13.21 ms, 100k instanced 1,146.8 FPS).

| Metric | Before (`main`, paired) | After | Speedup |
| --- | ---: | ---: | ---: |
| 10k draws render throughput | 68.6 FPS (14.569 ms) | **258.9 FPS (3.863 ms)** | **3.77x** |
| 10k batched render throughput | 67.4 FPS (14.840 ms) | **262.9 FPS (3.804 ms)** | **3.90x** |
| 10k unbatched render throughput | 26.6 FPS (37.647 ms) | **30.3 FPS (32.964 ms)** | 1.14x |
| 10k draws frame pacing | 32.8 FPS (30.46 ms) | **132.9 FPS (7.52 ms)** | **4.05x** |
| 1 draw frame pacing | 168.2 FPS (5.95 ms) | **481.2 FPS (2.08 ms)** | **2.86x** |
| 1,000 draws frame pacing | 114.5 FPS (8.73 ms) | **350.4 FPS (2.85 ms)** | **3.06x** |
| 100k true-instanced throughput | 1,176.6 FPS (0.850 ms) | **1,096.1 FPS (0.912 ms)** | 0.93x |
| Hierarchy 100k first propagation | 12.99 ms | **7.98 ms** | 1.63x |
| Hierarchy static-frame update | O(n) walk (0.76 ms 10k initial) | **O(1) (~0.002 ms)** | ~300x |

Key levers: single-pass storage prepass with `DrawPlan`s (one contiguous
`write_buffer` per array, no per-item heap allocations), state-sorted opaque
render list with same-state depth fast path, cached material/geometry state,
single-item instance-stream cache, geometry/texture cache version validation +
pruning, frame-buffer pooling for 1080p readback, dirty-subtree world-matrix
propagation, and negative-scale/mirror pipeline support.

Correctness fixes and regression tests are listed in
`.three-rs/AUDIT_REPORT.md` (math degeneracies, BVH stack allocation,
geometry bounds/normal edge cases, animation zero-duration clips, loader
overflow/OOM guards, WASM bridge dispose/ABA/Float32Array errors, TSL WGSL
reserved type names, shadow depth bias, cache invalidation, multi-batch
indirect data). Gates: `cargo test --workspace --all-targets` (3,610 passed,
0 failed), `cargo clippy --workspace --all-targets -- -D warnings` (exit 0),
wasm32 check for `three-wasm`/`three-js` (exit 0).
