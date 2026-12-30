/**
 * `animation.ts` — the v0.8.0 animation surface.
 *
 * `AnimationClip` (keyframe tracks) + `AnimationMixer` + `AnimationAction`
 * (play / stop / loop / weight / fade). The mixer owns the authoritative
 * actions; the bridge action handle writes through to them.
 *
 * NOTE: `three-animation`'s `PropertyMixer` writes to an internal
 * `bound_value` seam, not the scene graph (an engine-side integration task).
 * The example therefore drives the visible rotation in the render loop while
 * exercising the full clip / mixer / action API.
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
  AnimationClip,
  AnimationMixer,
} from "../pkg/three_js.js";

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
  camera.set_position(0, 2, 6);
  camera.look_at(0, 0, 0);
  scene.add_camera(camera);

  const material = new MeshStandardMaterial(0xcc_d6_e8, 0.45, 0.35);
  const cube = new Mesh(new BoxGeometry(1.2, 1.2, 1.2), material);
  cube.set_position(0, 1, 0);
  scene.add(cube);

  const sun = new DirectionalLight(0xff_f2_e0, 1.2);
  sun.set_position(4, 8, 6);
  scene.add_light(sun);

  // --- Clip: a 2-second "spin" track ------------------------------------
  const clip = new AnimationClip("spin");
  // value_size 1 = number track; the path mirrors Three.js track names.
  clip.add_track(
    ".rotation[y]",
    new Float32Array([0, 1, 2]),
    new Float32Array([0, Math.PI, Math.PI * 2]),
    1,
  );
  console.log(
    `clip "${clip.name()}": ${clip.track_count()} track(s), ${clip.duration()}s`,
  );

  // --- Mixer + action ----------------------------------------------------
  const mixer = new AnimationMixer();
  const action = mixer.clip_action(clip);
  action.set_loop(2201, 0); // LoopRepeat, forever
  action.set_effective_weight(1.0);
  action.play();
  console.log(
    `action: running=${action.is_running()} loop=${action.loop_mode()} weight=${action.weight()}`,
  );

  let last = performance.now();
  const frame = (): void => {
    const now = performance.now();
    const delta = Math.min(0.1, (now - last) / 1000);
    last = now;

    // Advance the mixer (drives the authoritative action state).
    mixer.update(delta);
    // Visible rotation (the engine's property write-back is not yet wired).
    cube.set_rotation(0, cube_time(delta), 0);

    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  let angle = 0;
  function cube_time(delta: number): number {
    angle += delta * 0.8;
    return angle;
  }
  frame();

  window.addEventListener("beforeunload", () => {
    action.dispose();
    mixer.dispose();
    clip.dispose();
    cube.dispose();
    material.dispose();
    camera.dispose();
    sun.dispose();
    scene.dispose();
    renderer.dispose();
  });
}

void main();
