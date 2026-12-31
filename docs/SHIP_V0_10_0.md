# v0.10.0 ship checklist

Preconditions: PBR (`feat/pbr-shading`) and morph (`feat/morph-targets`) agents
have reported green gates and committed to their branches.

## 1. Merge

```powershell
cd C:\Users\gupta\Documents\Qoder\2026-12-14\93ea4c3b\three-rs
git merge feat/pbr-shading     # PBR: renderer.rs shaders/uniforms, bind_groups.rs Material/Light
git merge feat/morph-targets   # morph: renderer.rs vertex buffers, bind_groups.rs ObjectUniform
```

Conflict hotspots:
- `crates/three-wgpu/src/bind_groups.rs` â€” adjacent `ObjectUniform` /
  `MaterialUniform` / `LightUniform` structs. Keep both sides.
- `crates/three-wgpu/src/renderer.rs` WGSL raw strings â€” adjacent uniform
  struct definitions. Keep both sides.

After merging, verify the merged WGSL compiles (naga) via
`cargo test -p three-wgpu --lib shader_validation -- --test-threads=1`
(or the existing naga validation test at renderer.rs ~6545).

## 2. Gates

```powershell
cargo test --workspace --all-targets -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
cargo check --workspace --target wasm32-unknown-unknown
cd packages\three-rs; npx tsc --noEmit
```

Windowed tests (`window_create` / `window_resize` / `window_render`) are
flaky under full-gate load; re-run any failure in isolation before treating
it as real.

## 3. Browser verification

```powershell
# rebuild optimized wasm
& "C:\Users\gupta\.local\bin\wasm-pack.exe" build crates/three-js --target bundler --release --out-dir "C:\Users\gupta\Documents\Qoder\2026-12-14\93ea4c3b\three-rs\packages\three-rs\pkg"
Remove-Item packages\three-rs\pkg\.gitignore -Force -ErrorAction SilentlyContinue
Copy-Item packages\three-rs\pkg\* ..\three-rs-compare\node_modules\three-rs\pkg\ -Force

# readback contract
cd ..\three-rs-compare; node compare\run_readback.js

# comparison harness (6 scenes)
node compare\harness.js --scenes=instanced_100k,draws_10k,fox,damaged_helmet,morph_primitives,transmission --engines=threers --out=compare/v092
```

Expect: readback PASSED; harness 6/6 ok; morph_primitives now shows the
morphed mesh (influence 0.5); damaged_helmet/fox PBR-shaded.

## 4. Commit + ship

```powershell
cd ..\three-rs
git add -A
git -c user.name="Yash Gupta" -c user.email="Yashhh999@users.noreply.github.com" commit -m "release: v0.10.0 â€” PBR + morph + async wasm readback"
git tag -a v0.10.0 -m "three-rs v0.10.0 â€” PBR shading, morph targets, async wasm readback"
git push origin main
git push origin v0.10.0
```

The tag push triggers `.github/workflows/release.yml` (12 crates leaf-first
+ npm). Verify with `gh run list` and `gh run view <release-run>`.

## 5. Post-ship

- Update `docs/RELEASE_NOTES_v0.10.0.md` (fill in #4 envMap section or mark
  it as a known limitation).
- Remove the temporary worktrees:
  `git worktree remove ..\three-rs-wt-pbr` / `..\three-rs-wt-morph`.
- Bump the workspace version to 0.9.3 (or 0.10.0) for the next cycle.
