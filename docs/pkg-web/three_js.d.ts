/* tslint:disable */
/* eslint-disable */

/**
 * A box geometry.
 */
export class BoxGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the geometry.
     */
    dispose(): void;
    /**
     * Creates a box geometry (width, height, depth).
     */
    constructor(width: number, height: number, depth: number);
}

/**
 * A directional light.
 */
export class DirectionalLight {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the light's arena slot.
     */
    dispose(): void;
    /**
     * Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
     */
    constructor(color: number, intensity: number);
    /**
     * Enables/disables shadow casting.
     */
    set_cast_shadow(cast: boolean): void;
    /**
     * Sets the light position.
     */
    set_position(x: number, y: number, z: number): void;
}

/**
 * glTF loader (byte-slice parse, works on wasm32).
 */
export class GLTFLoader {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a glTF loader.
     */
    constructor();
    /**
     * Parses a glTF from an `ArrayBuffer`/`Uint8Array` and returns its scene.
     */
    parse(data: Uint8Array | number[]): Scene;
}

/**
 * An instanced mesh: one geometry drawn `count` times via a single draw call.
 * Upload all matrices at once with [`InstancedMesh::setMatricesFromFloat32Array`].
 */
export class InstancedMesh {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Returns the instance count.
     */
    count(): number;
    /**
     * Frees the instanced mesh's arena slot.
     */
    dispose(): void;
    /**
     * Creates an instanced mesh of `count` instances of `geometry`.
     */
    constructor(geometry: BoxGeometry, material: MeshStandardMaterial, count: number);
    /**
     * **Zero-bottleneck:** uploads all instance matrices from a single
     * `Float32Array` (16 floats per instance, column-major) in ONE copy.
     */
    set_matrices_from_float32_array(data: Float32Array | number[]): void;
    /**
     * Positions the whole instanced field.
     */
    set_position(x: number, y: number, z: number): void;
}

/**
 * A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
 */
export class Mesh {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the mesh's arena slot.
     */
    dispose(): void;
    /**
     * Creates a mesh from a geometry + material.
     */
    constructor(geometry: BoxGeometry, material: MeshStandardMaterial);
    /**
     * Sets the instance count (for instanced rendering).
     */
    set_instance_count(count: number): void;
    /**
     * Positions the mesh at `(x, y, z)`.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Rotates the mesh (Euler radians).
     */
    set_rotation(x: number, y: number, z: number): void;
    /**
     * Sets a uniform scale.
     */
    set_scale(s: number): void;
}

/**
 * A standard PBR material.
 */
export class MeshStandardMaterial {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the material.
     */
    dispose(): void;
    /**
     * Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
     */
    constructor(color: number, roughness: number, metalness: number);
    /**
     * Sets the colour (`0xRRGGBB`).
     */
    set_color(color: number): void;
}

/**
 * Simple orbit controls (drag to rotate, wheel to zoom) for a camera.
 */
export class OrbitControls {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Attaches pointer/wheel listeners to the canvas.
     */
    attach(canvas: HTMLCanvasElement): void;
    /**
     * Frees the controls.
     */
    dispose(): void;
    /**
     * Creates orbit controls for `camera` (already added to `scene`).
     */
    constructor(scene: Scene, camera: PerspectiveCamera);
    /**
     * Sets the orbit target.
     */
    set_target(x: number, y: number, z: number): void;
    /**
     * Re-applies the current rig to the camera.
     */
    update(): void;
}

/**
 * A perspective camera.
 */
export class PerspectiveCamera {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the camera's arena slot.
     */
    dispose(): void;
    /**
     * Points the camera at `(x, y, z)`.
     */
    look_at(x: number, y: number, z: number): void;
    /**
     * Creates a perspective camera (call `scene.addCamera(camera)` to attach).
     */
    constructor(fov: number, aspect: number, near: number, far: number);
    /**
     * Sets the aspect ratio.
     */
    set_aspect(aspect: number): void;
    /**
     * Sets the far plane.
     */
    set_far(far: number): void;
    /**
     * Sets the field of view (degrees).
     */
    set_fov(fov: number): void;
    /**
     * Sets the near plane.
     */
    set_near(near: number): void;
    /**
     * Positions the camera at `(x, y, z)`.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Recomputes the projection matrix (call after changing fov/aspect).
     */
    update_projection_matrix(): void;
}

/**
 * A raycaster with batched BVH intersection.
 */
export class Raycaster {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the raycaster.
     */
    dispose(): void;
    /**
     * **Zero-bottleneck:** casts `origins.length/3` rays (origins + directions,
     * flat `xyz`) against the scene's BVH and returns one nearest-hit distance
     * per ray (`-1` = no hit), in a single WASM call.
     */
    intersect_batch(origins: Float32Array | number[], dirs: Float32Array | number[]): Float32Array;
    /**
     * Single-ray convenience: returns the nearest hit distance or `-1`.
     */
    intersect_ray(origin: Float32Array | number[], dir: Float32Array | number[]): number;
    /**
     * Creates a raycaster for `scene`.
     */
    constructor(scene: Scene);
}

/**
 * Shared, interior-mutable scene graph. Every wrapper that lives in a scene
 * holds an `Rc<RefCell<CoreScene>>` so it can mutate its arena slot through a
 * `&self` wasm-bindgen method.
 */
export class Scene {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Adds a [`PerspectiveCamera`].
     */
    add_camera(camera: PerspectiveCamera): void;
    /**
     * Adds a [`Mesh`] (or [`InstancedMesh`]) to the scene.
     */
    add(mesh: Mesh): void;
    /**
     * Adds an [`InstancedMesh`].
     */
    add_instanced(mesh: InstancedMesh): void;
    /**
     * Adds a [`DirectionalLight`].
     */
    add_light(light: DirectionalLight): void;
    /**
     * Creates a camera positioned to view the scene (a convenience).
     */
    create_camera(fov: number, aspect: number, near: number, far: number): PerspectiveCamera;
    /**
     * Frees the whole scene graph (all arena slots).
     */
    dispose(): void;
    /**
     * Number of meshes currently in the scene.
     */
    mesh_count(): number;
    /**
     * Creates an empty scene.
     */
    constructor();
    /**
     * Sets the background colour (`0xRRGGBB`).
     */
    set_background(hex: number): void;
}

/**
 * A sphere geometry.
 */
export class SphereGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the geometry.
     */
    dispose(): void;
    /**
     * Creates a sphere geometry (radius, width/height segments).
     */
    constructor(radius: number, width_segments: number, height_segments: number);
}

/**
 * The WebGPU renderer. `await renderer.init(canvas)` then `render(scene, camera)`.
 */
export class WebGPURenderer {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the renderer (GPU resources).
     */
    dispose(): void;
    /**
     * The drawing-buffer height.
     */
    height(): number;
    /**
     * Async initialisation: attaches a WebGPU surface to the canvas and builds
     * the renderer. Must be awaited before `render`.
     */
    init(canvas: HTMLCanvasElement): Promise<void>;
    /**
     * Creates a renderer (call `await init(canvas)` before rendering).
     */
    constructor();
    /**
     * Renders `scene` with `camera` and presents to the canvas.
     */
    render(scene: Scene, camera: PerspectiveCamera): void;
    /**
     * Resizes the drawing buffer (call on window resize).
     */
    set_size(width: number, height: number): void;
    /**
     * The drawing-buffer width.
     */
    width(): number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_boxgeometry_free: (a: number, b: number) => void;
    readonly __wbg_directionallight_free: (a: number, b: number) => void;
    readonly __wbg_gltfloader_free: (a: number, b: number) => void;
    readonly __wbg_instancedmesh_free: (a: number, b: number) => void;
    readonly __wbg_mesh_free: (a: number, b: number) => void;
    readonly __wbg_meshstandardmaterial_free: (a: number, b: number) => void;
    readonly __wbg_orbitcontrols_free: (a: number, b: number) => void;
    readonly __wbg_perspectivecamera_free: (a: number, b: number) => void;
    readonly __wbg_raycaster_free: (a: number, b: number) => void;
    readonly __wbg_scene_free: (a: number, b: number) => void;
    readonly __wbg_spheregeometry_free: (a: number, b: number) => void;
    readonly __wbg_webgpurenderer_free: (a: number, b: number) => void;
    readonly boxgeometry_dispose: (a: number) => void;
    readonly boxgeometry_new: (a: number, b: number, c: number) => number;
    readonly directionallight_dispose: (a: number) => void;
    readonly directionallight_new: (a: number, b: number) => number;
    readonly directionallight_set_cast_shadow: (a: number, b: number) => void;
    readonly directionallight_set_position: (a: number, b: number, c: number, d: number) => void;
    readonly gltfloader_new: () => number;
    readonly gltfloader_parse: (a: number, b: number, c: number) => [number, number, number];
    readonly instancedmesh_count: (a: number) => number;
    readonly instancedmesh_dispose: (a: number) => void;
    readonly instancedmesh_new: (a: number, b: number, c: number) => number;
    readonly instancedmesh_set_matrices_from_float32_array: (a: number, b: number, c: number) => void;
    readonly instancedmesh_set_position: (a: number, b: number, c: number, d: number) => void;
    readonly mesh_dispose: (a: number) => void;
    readonly mesh_new: (a: number, b: number) => number;
    readonly mesh_set_instance_count: (a: number, b: number) => void;
    readonly mesh_set_position: (a: number, b: number, c: number, d: number) => void;
    readonly mesh_set_rotation: (a: number, b: number, c: number, d: number) => void;
    readonly mesh_set_scale: (a: number, b: number) => void;
    readonly meshstandardmaterial_dispose: (a: number) => void;
    readonly meshstandardmaterial_new: (a: number, b: number, c: number) => number;
    readonly meshstandardmaterial_set_color: (a: number, b: number) => void;
    readonly orbitcontrols_attach: (a: number, b: any) => void;
    readonly orbitcontrols_dispose: (a: number) => void;
    readonly orbitcontrols_new: (a: number, b: number) => [number, number, number];
    readonly orbitcontrols_set_target: (a: number, b: number, c: number, d: number) => void;
    readonly orbitcontrols_update: (a: number) => void;
    readonly perspectivecamera_dispose: (a: number) => void;
    readonly perspectivecamera_look_at: (a: number, b: number, c: number, d: number) => void;
    readonly perspectivecamera_new: (a: number, b: number, c: number, d: number) => number;
    readonly perspectivecamera_set_aspect: (a: number, b: number) => void;
    readonly perspectivecamera_set_far: (a: number, b: number) => void;
    readonly perspectivecamera_set_fov: (a: number, b: number) => void;
    readonly perspectivecamera_set_near: (a: number, b: number) => void;
    readonly perspectivecamera_set_position: (a: number, b: number, c: number, d: number) => void;
    readonly perspectivecamera_update_projection_matrix: (a: number) => void;
    readonly raycaster_dispose: (a: number) => void;
    readonly raycaster_intersect_batch: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly raycaster_intersect_ray: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly raycaster_new: (a: number) => number;
    readonly scene_add: (a: number, b: number) => void;
    readonly scene_add_camera: (a: number, b: number) => void;
    readonly scene_add_instanced: (a: number, b: number) => void;
    readonly scene_add_light: (a: number, b: number) => void;
    readonly scene_create_camera: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly scene_dispose: (a: number) => void;
    readonly scene_mesh_count: (a: number) => number;
    readonly scene_new: () => number;
    readonly scene_set_background: (a: number, b: number) => void;
    readonly spheregeometry_dispose: (a: number) => void;
    readonly spheregeometry_new: (a: number, b: number, c: number) => number;
    readonly webgpurenderer_dispose: (a: number) => void;
    readonly webgpurenderer_height: (a: number) => number;
    readonly webgpurenderer_init: (a: number, b: any) => any;
    readonly webgpurenderer_new: () => number;
    readonly webgpurenderer_render: (a: number, b: number, c: number) => [number, number];
    readonly webgpurenderer_set_size: (a: number, b: number, c: number) => void;
    readonly webgpurenderer_width: (a: number) => number;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__63: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__64: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__62: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
