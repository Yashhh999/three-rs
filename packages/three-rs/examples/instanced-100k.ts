/**
 * `instanced-100k.ts` — the three-rs JS/TS bridge, end to end.
 *
 * 100,000 instanced PBR cubes uploaded in ONE `setMatricesFromFloat32Array`
 * call, rendered with a single WebGPU draw call, orbited with `OrbitControls`.
 *
 * Run with any bundler (Vite / esbuild / webpack) after `npm install three-rs`,
 * or import the package's `pkg-web/` build directly in a `<script type=module>`.
 */
import {
  Scene,
  WebGPURenderer,
  PerspectiveCamera,
  InstancedMesh,
  BoxGeometry,
  MeshStandardMaterial,
  DirectionalLight,
  OrbitControls,
} from "../pkg/three_js.js";

const COUNT = 100_000;

/** Builds the column-major instance matrix stream (16 floats per instance). */
function buildMatrices(count: number): Float32Array {
  const out = new Float32Array(count * 16);
  const cols = Math.ceil(Math.sqrt(count));
  for (let i = 0; i < count; i++) {
    const x = (i % cols) * 1.2 - cols * 0.6;
    const z = Math.floor(i / cols) * 1.2 - cols * 0.6;
    const o = i * 16;
    // Identity rotation + scale, translation in the last column.
    out[o + 0] = 1;
    out[o + 5] = 1;
    out[o + 10] = 1;
    out[o + 15] = 1;
    out[o + 12] = x;
    out[o + 14] = z;
  }
  return out;
}

/** Mounts the live demo into `#canvas`. */
export async function main(): Promise<void> {
  const canvas = document.getElementById("canvas") as HTMLCanvasElement | null;
  if (!canvas) {
    throw new Error("missing #canvas element");
  }

  const renderer = new WebGPURenderer();
  await renderer.init(canvas);

  const scene = new Scene();
  scene.set_background(0x0b_0b_14);

  const camera = new PerspectiveCamera(
    50,
    canvas.width / Math.max(1, canvas.height),
    0.1,
    500,
  );
  camera.set_position(0, 6, 12);
  camera.look_at(0, 0, 0);
  scene.add_camera(camera);

  const geometry = new BoxGeometry(0.12, 0.12, 0.12);
  const material = new MeshStandardMaterial(0xcc_d6_e8, 0.45, 0.35);
  const instanced = new InstancedMesh(geometry, material, COUNT);
  // ONE bulk upload — no per-instance JS→WASM calls.
  instanced.set_matrices_from_float32_array(buildMatrices(COUNT));
  scene.add_instanced(instanced);

  const light = new DirectionalLight(0xff_f2_e0, 1.2);
  light.set_position(4, 8, 6);
  scene.add_light(light);

  const controls = new OrbitControls(scene, camera);
  controls.attach(canvas);

  const frame = (): void => {
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  frame();

  // Cleanup (frees Rust arena slots + GPU resources) when the page unloads.
  window.addEventListener("beforeunload", () => {
    controls.dispose();
    instanced.dispose();
    geometry.dispose();
    material.dispose();
    camera.dispose();
    light.dispose();
    scene.dispose();
    renderer.dispose();
  });
}

void main();
