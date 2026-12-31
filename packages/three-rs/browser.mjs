// Browser-ready entry point (no bundler required).
//
// The default entry (`pkg/three_js.js`) is the wasm-bindgen "bundler" target:
// it does `import * as wasm from "./three_js_bg.wasm"`, a static WebAssembly
// ESM import. Chrome rejects that import unless WebAssembly ESM integration is
// enabled, failing with:
//
//   Failed to load module script: Expected a JavaScript-or-Wasm module script
//   but the server responded with a MIME type of "application/wasm".
//
// This entry bypasses the static import and instantiates the wasm by hand:
// fetch the `.wasm`, `WebAssembly.instantiate` with the wasm-bindgen glue
// (`pkg/three_js_bg.js`) as the import object (the wasm imports all of its
// functions from the module name "./three_js_bg.js"), then call
// `__wbg_set_wasm` and `__wbindgen_start`. Top-level await guarantees the
// wasm is ready before any exported class is used.
//
// Usage (import map or direct URL):
//   import { Scene, WebGPURenderer } from "three-rs/browser";
//
// The server must serve `.wasm` as `application/wasm` (any static server
// does) and, for WebGPU, set Cross-Origin-Opener-Policy: same-origin and
// Cross-Origin-Embedder-Policy: require-corp.

import * as bg from "./pkg/three_js_bg.js";

const resp = await fetch(new URL("./pkg/three_js_bg.wasm", import.meta.url));
if (!resp.ok) {
  throw new Error("three-rs: wasm fetch failed with status " + resp.status);
}
const bytes = await resp.arrayBuffer();
const { instance } = await WebAssembly.instantiate(bytes, { "./three_js_bg.js": bg });
bg.__wbg_set_wasm(instance.exports);
instance.exports.__wbindgen_start();

export {
    AnimationAction, AnimationClip, AnimationMixer, BufferGeometry, CylinderGeometry, EffectComposer, GLTFLoader, InstancedMesh, Light, Material, Mesh, MeshBasicMaterial, MeshPhysicalMaterial, MeshStandardMaterial, Object3D, OrbitControls, OutputPass, PerspectiveCamera, PlaneGeometry, PointLight, Raycaster, Scene, ShaderMaterial, SphereGeometry, SpotLight, Texture, TextureLoader, TorusGeometry, UnrealBloomPass, WebGPURenderer, AmbientLight, BoxGeometry, DirectionalLight, Group, HemisphereLight
} from "./pkg/three_js_bg.js";

export default bg;
