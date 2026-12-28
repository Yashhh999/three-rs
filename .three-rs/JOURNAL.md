# three-rs — Architectural Journal (append-only)

Lead Orchestrator: **three-rs** (autonomous 50-agent swarm).
Reference: Three.js **r188** (`0.188.0`), commit `3d66caa5ff0c627d69ec4f98b8e5760491fb960b`.
Reference checkout: `C:\Users\gupta\AppData\Local\Temp\threejs-ref`.

---

## 2026-12-28 — WAVE 0: Frozen Contracts & Scaffold

### Environment
| Tool | Version |
| --- | --- |
| git | 2.52.0.windows.1 |
| gh | 2.88.1 (account `Yashhh999`, token scopes `repo`, `workflow`, `codespace`, `gist`, `read:org`) |
| cargo / rustc | 1.100.1 (3acc79c0c 2026-11-05) / 1.100.1 (20ddd0171 2026-11-25) |
| platform | windows / x86_64 |
| PowerShell | 5.1 (no `pwsh`; scripts must be ASCII-only and run with `-ExecutionPolicy Bypass`) |

### Decisions

* **D-001 — Custom generational `Arena<T>` instead of `slotmap`.**
  The spec allows `slotmap` *or* a typed `Handle<T>`. We implement a custom
  `Arena<T>` with `Handle { index: u32, generation: u32 }` because slotmap's
  keys are not dense indices, and the SoA hot arrays (`world_matrices`,
  `bounding_spheres`, `dirty`) need `handle.index()` to be a direct `Vec` index.
  `slotmap` remains a workspace dependency for auxiliary maps.
* **D-002 — Type-erased resources via `trait Resource { fn as_any(...) }`.**
  `three-core` cannot depend on `three-geometries` / `three-materials` (would
  create a cycle: materials -> tsl -> math, geometries -> core). `World` stores
  `Arena<Box<dyn Resource>>` and exposes typed `geometry::<G>()` /
  `material::<M>()` accessors that downcast. The vtable cost is paid once per
  resource, never per-vertex.
* **D-003 — AoS object graph + SoA hot arrays.**
  `Object3D` lives inline in `Arena<Object3D>` (traversal is pointer-chasing by
  nature), while the renderer's per-frame loops iterate the SoA arrays
  `world_matrices: Vec<Matrix4>`, `bounding_spheres: Vec<Sphere>`,
  `dirty: Vec<DirtyFlags>`, `visible: Vec<bool>`. This is the best of both.
* **D-004 — Native `three-math` types, `glam` interop.**
  Three.js math is *not* glam: it has `apply_euler`, `make_perspective`,
  `EulerOrder`, `SphericalHarmonics3`, `ColorManagement`, `1e-6` epsilons and
  column-major `[f32; 16]` layouts that must match byte-for-byte. We therefore
  implement the types natively (`#[repr(C)]`, `Pod`, `Zeroable`) and provide
  `From`/`Into` to `glam`. The renderer uses `glam` internally where it is
  strictly faster. This is not "rewriting glam" — it is providing the
  Three.js-compatible surface the spec demands.
* **D-005 — `#[allow(unused_imports)]` on frozen `pub use` re-exports.**
  Wave 0 ships empty module stubs so that Gate 0 is warning-free. The frozen
  `pub use x::*;` lines are annotated; the attributes are removed in Wave 4
  once every module is populated. Tracked in `.three-rs/tools/annotate_stub_reexports.ps1`.
* **D-006 — `[workspace.lints.cargo] unused_dependencies = "allow"`.**
  Crates declare their full dependency surface up-front (frozen manifests, so
  agents never edit `Cargo.toml`). Every dependency is consumed by Wave 3.
  The allow is removed in Wave 4.
* **D-007 — `edition = "2024"`, `resolver = "3"`, `rust-version = "1.85"`.**
* **D-008 — Headless-first renderer.** No `winit` dependency. `three-wgpu`
  creates offscreen adapters (Vulkan llvmpipe/lavapipe, D3D12 WARP, Metal) and
  reads back pixels for PNG export. Windowed rendering is out of scope for v0.1.0.
* **D-009 — `three-addons` uses flat modules** (`orbit_controls`, `bloom_pass`,
  ...) plus a directory module `environments/` for `RoomEnvironment`.
* **D-010 — PowerShell 5.1 constraints.** All `.ps1` files are pure ASCII, use
  single-quoted strings, and avoid backticks inside double-quoted strings.
  Scripts are run with `powershell -NoProfile -ExecutionPolicy Bypass -File`.

### Tricky Three.js edge cases noted for Wave 1
* `Matrix4::make_perspective` divides by `(right - left)`, `(top - bottom)`,
  `(far - near)`; `zfar == znear` yields `Infinity` in JS — we must match.
* `Quaternion::equals` uses `1e-6` epsilon on all four components.
* `Euler` order is a **string** in JS (`'XYZ'`); we use an enum with `FromStr`.
* `Color::set_hsl` uses `h = euclidean_modulo(h, 1)`, `s = clamp(s, 0, 1)`.
* `Ray::intersect_triangle` backface-culls when `backface_culling == true`.
* `Frustum::intersects_sphere` uses the negative-plane distance test.
* `BufferGeometry::compute_vertex_normals` normalizes with `1 / length` and
  guards `length == 0`.
* `Object3D::look_at` uses `Matrix4::make_look_at(eye, target, up)` then
  `set_from_rotation_matrix` — but for cameras the direction is negated.
* `Layers` is a 32-bit mask; `test` is `mask & other.mask != 0`.
* `Clock` uses `performance.now()`; we use `std::time::Instant`.

### Gate 0 result
```
cargo check --workspace
  Finished `dev` profile [optimized + debuginfo] target(s)
  exit code: 0
  warnings: 0
```
181 module stub files created across 10 crates. Workspace scaffold + frozen
trait contracts committed.

### Storage
* Reference clone: `C:\Users\gupta\AppData\Local\Temp\threejs-ref` (~6,077 files, depth-1).
* Workspace: `C:\Users\gupta\Documents\Qoder\2026-12-14\93ea4c3b\three-rs`.
* `target/` is git-ignored.
