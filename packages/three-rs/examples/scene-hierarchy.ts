/**
 * `scene-hierarchy.ts` — the v0.8.0 scene-graph surface.
 *
 * Custom `BufferGeometry` (triangle), procedural primitives (`PlaneGeometry`,
 * `CylinderGeometry`, `TorusGeometry`), `Group` / `Object3D` hierarchy with
 * `addMesh` / `add` / `traverse`, and the four light kinds.
 *
 * Run with any bundler (Vite / esbuild / webpack) after `npm install three-rs`.
 */
import {
  Scene,
  WebGPURenderer,
  PerspectiveCamera,
  Mesh,
  Group,
  Object3D,
  BufferGeometry,
  PlaneGeometry,
  CylinderGeometry,
  TorusGeometry,
  MeshBasicMaterial,
  MeshStandardMaterial,
  AmbientLight,
  PointLight,
  SpotLight,
  HemisphereLight,
  DirectionalLight,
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
  scene.set_background(0x10_10_18);

  const camera = new PerspectiveCamera(
    50,
    canvas.width / Math.max(1, canvas.height),
    0.1,
    500,
  );
  camera.set_position(0, 4, 11);
  camera.look_at(0, 0, 0);
  scene.add_camera(camera);

  // --- Custom buffer geometry: a single triangle -------------------------
  const tri = new BufferGeometry();
  tri.set_attribute_f32(
    "position",
    new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0]),
    3,
  );
  tri.compute_vertex_normals();
  const triMesh = new Mesh(tri, new MeshBasicMaterial(0xff_66_44));
  triMesh.set_position(-2.5, 1, 0);
  scene.add(triMesh);

  // --- Procedural primitives (all extend BufferGeometry) -----------------
  const plane = new Mesh(
    new PlaneGeometry(2, 2, 4, 4),
    new MeshStandardMaterial(0x44_88_ff, 0.6, 0.1),
  );
  plane.set_position(0, 1, 0);
  scene.add(plane);

  const cylinder = new Mesh(
    new CylinderGeometry(0.4, 0.4, 1.2, 24, 1, false, 0, Math.PI * 2),
    new MeshStandardMaterial(0x44_ff_88, 0.5, 0.2),
  );
  cylinder.set_position(2.2, 1, 0);
  scene.add(cylinder);

  const torus = new Mesh(
    new TorusGeometry(0.5, 0.18, 16, 48, Math.PI * 2),
    new MeshStandardMaterial(0xff_cc_44, 0.4, 0.6),
  );
  torus.set_position(4.4, 1, 0);
  scene.add(torus);

  // --- Group hierarchy ---------------------------------------------------
  const group = new Group();
  group.set_position(0, -1.2, 0);
  group.set_name("rig");
  scene.add_group(group);

  const child = new Mesh(
    new TorusGeometry(0.3, 0.1, 12, 32, Math.PI * 2),
    new MeshBasicMaterial(0xff_44_ff),
  );
  group.add_mesh(child);

  const nested = new Group();
  nested.set_position(1.6, 0, 0);
  group.add(nested); // Group IS an Object3D
  nested.add_mesh(
    new Mesh(new PlaneGeometry(0.8, 0.8), new MeshBasicMaterial(0x44_ff_ff)),
  );

  // --- Lights ------------------------------------------------------------
  scene.add_light(new AmbientLight(0xff_ff_ff, 0.4));
  const point = new PointLight(0xff_ff_ff, 1.2, 0, 2);
  point.set_position(2, 4, 3);
  point.set_cast_shadow(true);
  scene.add_light(point);
  const spot = new SpotLight(0xff_ff_ff, 1.5, Math.PI / 5, 0.3, 0, 2);
  spot.set_position(-3, 5, 2);
  scene.add_light(spot);
  scene.add_light(new HemisphereLight(0x88_88_ff, 0x44_22_00, 0.5));
  const sun = new DirectionalLight(0xff_f2_e0, 0.8);
  sun.set_position(4, 8, 6);
  sun.set_cast_shadow(true);
  scene.add_light(sun);

  // --- Traverse ----------------------------------------------------------
  let objects = 0;
  scene.traverse((node: Object3D) => {
    objects += 1;
    node.set_visible(true);
  });
  console.log(
    `scene: ${objects} objects, rig has ${group.child_count()} children`,
  );

  const frame = (): void => {
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  frame();

  window.addEventListener("beforeunload", () => {
    triMesh.dispose();
    plane.dispose();
    cylinder.dispose();
    torus.dispose();
    child.dispose();
    group.dispose();
    nested.dispose();
    tri.dispose();
    point.dispose();
    spot.dispose();
    sun.dispose();
    camera.dispose();
    scene.dispose();
    renderer.dispose();
  });
}

void main();
