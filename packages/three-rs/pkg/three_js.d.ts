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
