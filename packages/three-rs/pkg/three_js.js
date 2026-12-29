/* @ts-self-types="./three_js.d.ts" */
import * as wasm from "./three_js_bg.wasm";
import { __wbg_set_wasm } from "./three_js_bg.js";

__wbg_set_wasm(wasm);
wasm.__wbindgen_start();
export {
    BoxGeometry, DirectionalLight, GLTFLoader, InstancedMesh, Mesh, MeshStandardMaterial, OrbitControls, PerspectiveCamera, Raycaster, Scene, SphereGeometry, WebGPURenderer
} from "./three_js_bg.js";
