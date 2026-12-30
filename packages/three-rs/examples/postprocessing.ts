/**
 * `postprocessing.ts` — the v0.8.0 post-processing chain.
 *
 * `EffectComposer` (scene render pass inserted at index 0) + `UnrealBloomPass`
 * + `OutputPass`, driven by `renderer.renderComposed(scene, camera, composer,
 * delta)`. The emissive cube blooms; the output pass tone-maps to sRGB.
 *
 * Run with any bundler (Vite / esbuild / webpack) after `npm install three-rs`.
 */
import {
  Scene,
  WebGPURenderer,
  PerspectiveCamera,
  Mesh,
  BoxGeometry,
  MeshStandardMaterial,
  DirectionalLight,
  EffectComposer,
  OutputPass,
  UnrealBloomPass,
} from "../pkg/three_js.js";

/** Mounts the live demo into `#canvas`. */
export async function main(): Promise<void> {
  const canvas = document.getElementById("canvas") as HTMLCanvasElement | null;
  if (!canvas) {
    throw new Error("missing #canvas element");
  }

  const renderer = new WebGPURenderer();
  await renderer.init(canvas);
  renderer.set_clear_color(0x00_00_00, 1.0);

  const scene = new Scene();
  scene.set_background(0x00_00_00);

  const camera = new PerspectiveCamera(
    50,
    canvas.width / Math.max(1, canvas.height),
    0.1,
    500,
  );
  camera.set_position(0, 2, 6);
  camera.look_at(0, 0, 0);
  scene.add_camera(camera);

  // An emissive cube: the bloom pass picks up everything above the threshold.
  const material = new MeshStandardMaterial(0xff_aa_00, 0.3, 0.0);
  material.set_emissive(0xff_aa_00);
  material.set_emissive_intensity(2.0);
  const cube = new Mesh(new BoxGeometry(1.5, 1.5, 1.5), material);
  scene.add(cube);

  const sun = new DirectionalLight(0xff_ff_ff, 1.0);
  sun.set_position(3, 5, 4);
  scene.add_light(sun);

  // --- Post-processing chain --------------------------------------------
  const composer = new EffectComposer(renderer, scene, camera);
  composer.add_bloom_pass(0.9, 0.5, 0.8); // strength, radius, threshold
  composer.add_output_pass(); // tone mapping + sRGB, last pass
  console.log(`composer: ${composer.pass_count()} passes`);

  // Standalone pass wrappers (config objects; add via the convenience methods
  // above, or keep for reference / future use).
  const bloom = new UnrealBloomPass(0.9, 0.5, 0.8);
  bloom.set_strength(0.9);
  bloom.dispose();
  const output = new OutputPass();
  output.set_tone_mapping(4); // ACES filmic
  output.set_exposure(1.0);
  output.dispose();

  let last = performance.now();
  const frame = (): void => {
    const now = performance.now();
    const delta = (now - last) / 1000;
    last = now;
    cube.set_rotation(delta * 0.5, delta * 0.7, 0);
    renderer.render_composed(scene, camera, composer, delta);
    requestAnimationFrame(frame);
  };
  frame();

  window.addEventListener("beforeunload", () => {
    composer.dispose();
    cube.dispose();
    material.dispose();
    camera.dispose();
    sun.dispose();
    scene.dispose();
    renderer.dispose();
  });
}

void main();
