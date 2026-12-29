/**
 * A box geometry.
 */
export class BoxGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        BoxGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_boxgeometry_free(ptr, 0);
    }
    /**
     * Frees the geometry.
     */
    dispose() {
        wasm.boxgeometry_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a box geometry (width, height, depth).
     * @param {number} width
     * @param {number} height
     * @param {number} depth
     */
    constructor(width, height, depth) {
        const ret = wasm.boxgeometry_new(width, height, depth);
        this.__wbg_ptr = ret;
        BoxGeometryFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) BoxGeometry.prototype[Symbol.dispose] = BoxGeometry.prototype.free;

/**
 * A directional light.
 */
export class DirectionalLight {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        DirectionalLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_directionallight_free(ptr, 0);
    }
    /**
     * Frees the light's arena slot.
     */
    dispose() {
        wasm.directionallight_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
     * @param {number} color
     * @param {number} intensity
     */
    constructor(color, intensity) {
        const ret = wasm.directionallight_new(color, intensity);
        this.__wbg_ptr = ret;
        DirectionalLightFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Enables/disables shadow casting.
     * @param {boolean} cast
     */
    set_cast_shadow(cast) {
        wasm.directionallight_set_cast_shadow(this.__wbg_ptr, cast);
    }
    /**
     * Sets the light position.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.directionallight_set_position(this.__wbg_ptr, x, y, z);
    }
}
if (Symbol.dispose) DirectionalLight.prototype[Symbol.dispose] = DirectionalLight.prototype.free;

/**
 * glTF loader (byte-slice parse, works on wasm32).
 */
export class GLTFLoader {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        GLTFLoaderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_gltfloader_free(ptr, 0);
    }
    /**
     * Creates a glTF loader.
     */
    constructor() {
        const ret = wasm.gltfloader_new();
        this.__wbg_ptr = ret;
        GLTFLoaderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Parses a glTF from an `ArrayBuffer`/`Uint8Array` and returns its scene.
     * @param {Uint8Array | number[]} data
     * @returns {Scene}
     */
    parse(data) {
        const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.gltfloader_parse(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Scene.__wrap(ret[0]);
    }
}
if (Symbol.dispose) GLTFLoader.prototype[Symbol.dispose] = GLTFLoader.prototype.free;

/**
 * An instanced mesh: one geometry drawn `count` times via a single draw call.
 * Upload all matrices at once with [`InstancedMesh::setMatricesFromFloat32Array`].
 */
export class InstancedMesh {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        InstancedMeshFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_instancedmesh_free(ptr, 0);
    }
    /**
     * Returns the instance count.
     * @returns {number}
     */
    count() {
        const ret = wasm.instancedmesh_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Frees the instanced mesh's arena slot.
     */
    dispose() {
        wasm.instancedmesh_dispose(this.__wbg_ptr);
    }
    /**
     * Creates an instanced mesh of `count` instances of `geometry`.
     * @param {BoxGeometry} geometry
     * @param {MeshStandardMaterial} material
     * @param {number} count
     */
    constructor(geometry, material, count) {
        _assertClass(geometry, BoxGeometry);
        _assertClass(material, MeshStandardMaterial);
        const ret = wasm.instancedmesh_new(geometry.__wbg_ptr, material.__wbg_ptr, count);
        this.__wbg_ptr = ret;
        InstancedMeshFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * **Zero-bottleneck:** uploads all instance matrices from a single
     * `Float32Array` (16 floats per instance, column-major) in ONE copy.
     * @param {Float32Array | number[]} data
     */
    set_matrices_from_float32_array(data) {
        const ptr0 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.instancedmesh_set_matrices_from_float32_array(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * Positions the whole instanced field.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.instancedmesh_set_position(this.__wbg_ptr, x, y, z);
    }
}
if (Symbol.dispose) InstancedMesh.prototype[Symbol.dispose] = InstancedMesh.prototype.free;

/**
 * A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
 */
export class Mesh {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        MeshFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_mesh_free(ptr, 0);
    }
    /**
     * Frees the mesh's arena slot.
     */
    dispose() {
        wasm.mesh_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a mesh from a geometry + material.
     * @param {BoxGeometry} geometry
     * @param {MeshStandardMaterial} material
     */
    constructor(geometry, material) {
        _assertClass(geometry, BoxGeometry);
        _assertClass(material, MeshStandardMaterial);
        const ret = wasm.mesh_new(geometry.__wbg_ptr, material.__wbg_ptr);
        this.__wbg_ptr = ret;
        MeshFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the instance count (for instanced rendering).
     * @param {number} count
     */
    set_instance_count(count) {
        wasm.mesh_set_instance_count(this.__wbg_ptr, count);
    }
    /**
     * Positions the mesh at `(x, y, z)`.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.mesh_set_position(this.__wbg_ptr, x, y, z);
    }
    /**
     * Rotates the mesh (Euler radians).
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_rotation(x, y, z) {
        wasm.mesh_set_rotation(this.__wbg_ptr, x, y, z);
    }
    /**
     * Sets a uniform scale.
     * @param {number} s
     */
    set_scale(s) {
        wasm.mesh_set_scale(this.__wbg_ptr, s);
    }
}
if (Symbol.dispose) Mesh.prototype[Symbol.dispose] = Mesh.prototype.free;

/**
 * A standard PBR material.
 */
export class MeshStandardMaterial {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        MeshStandardMaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_meshstandardmaterial_free(ptr, 0);
    }
    /**
     * Frees the material.
     */
    dispose() {
        wasm.meshstandardmaterial_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
     * @param {number} color
     * @param {number} roughness
     * @param {number} metalness
     */
    constructor(color, roughness, metalness) {
        const ret = wasm.meshstandardmaterial_new(color, roughness, metalness);
        this.__wbg_ptr = ret;
        MeshStandardMaterialFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_color(color) {
        wasm.meshstandardmaterial_set_color(this.__wbg_ptr, color);
    }
}
if (Symbol.dispose) MeshStandardMaterial.prototype[Symbol.dispose] = MeshStandardMaterial.prototype.free;

/**
 * Simple orbit controls (drag to rotate, wheel to zoom) for a camera.
 */
export class OrbitControls {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        OrbitControlsFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_orbitcontrols_free(ptr, 0);
    }
    /**
     * Attaches pointer/wheel listeners to the canvas.
     * @param {HTMLCanvasElement} canvas
     */
    attach(canvas) {
        wasm.orbitcontrols_attach(this.__wbg_ptr, canvas);
    }
    /**
     * Frees the controls.
     */
    dispose() {
        wasm.orbitcontrols_dispose(this.__wbg_ptr);
    }
    /**
     * Creates orbit controls for `camera` (already added to `scene`).
     * @param {Scene} scene
     * @param {PerspectiveCamera} camera
     */
    constructor(scene, camera) {
        _assertClass(scene, Scene);
        _assertClass(camera, PerspectiveCamera);
        const ret = wasm.orbitcontrols_new(scene.__wbg_ptr, camera.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        OrbitControlsFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the orbit target.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_target(x, y, z) {
        wasm.orbitcontrols_set_target(this.__wbg_ptr, x, y, z);
    }
    /**
     * Re-applies the current rig to the camera.
     */
    update() {
        wasm.orbitcontrols_update(this.__wbg_ptr);
    }
}
if (Symbol.dispose) OrbitControls.prototype[Symbol.dispose] = OrbitControls.prototype.free;

/**
 * A perspective camera.
 */
export class PerspectiveCamera {
    static __wrap(ptr) {
        const obj = Object.create(PerspectiveCamera.prototype);
        obj.__wbg_ptr = ptr;
        PerspectiveCameraFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        PerspectiveCameraFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_perspectivecamera_free(ptr, 0);
    }
    /**
     * Frees the camera's arena slot.
     */
    dispose() {
        wasm.perspectivecamera_dispose(this.__wbg_ptr);
    }
    /**
     * Points the camera at `(x, y, z)`.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    look_at(x, y, z) {
        wasm.perspectivecamera_look_at(this.__wbg_ptr, x, y, z);
    }
    /**
     * Creates a perspective camera (call `scene.addCamera(camera)` to attach).
     * @param {number} fov
     * @param {number} aspect
     * @param {number} near
     * @param {number} far
     */
    constructor(fov, aspect, near, far) {
        const ret = wasm.perspectivecamera_new(fov, aspect, near, far);
        this.__wbg_ptr = ret;
        PerspectiveCameraFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the aspect ratio.
     * @param {number} aspect
     */
    set_aspect(aspect) {
        wasm.perspectivecamera_set_aspect(this.__wbg_ptr, aspect);
    }
    /**
     * Sets the far plane.
     * @param {number} far
     */
    set_far(far) {
        wasm.perspectivecamera_set_far(this.__wbg_ptr, far);
    }
    /**
     * Sets the field of view (degrees).
     * @param {number} fov
     */
    set_fov(fov) {
        wasm.perspectivecamera_set_fov(this.__wbg_ptr, fov);
    }
    /**
     * Sets the near plane.
     * @param {number} near
     */
    set_near(near) {
        wasm.perspectivecamera_set_near(this.__wbg_ptr, near);
    }
    /**
     * Positions the camera at `(x, y, z)`.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.perspectivecamera_set_position(this.__wbg_ptr, x, y, z);
    }
    /**
     * Recomputes the projection matrix (call after changing fov/aspect).
     */
    update_projection_matrix() {
        wasm.perspectivecamera_update_projection_matrix(this.__wbg_ptr);
    }
}
if (Symbol.dispose) PerspectiveCamera.prototype[Symbol.dispose] = PerspectiveCamera.prototype.free;

/**
 * A raycaster with batched BVH intersection.
 */
export class Raycaster {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        RaycasterFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_raycaster_free(ptr, 0);
    }
    /**
     * Frees the raycaster.
     */
    dispose() {
        wasm.raycaster_dispose(this.__wbg_ptr);
    }
    /**
     * **Zero-bottleneck:** casts `origins.length/3` rays (origins + directions,
     * flat `xyz`) against the scene's BVH and returns one nearest-hit distance
     * per ray (`-1` = no hit), in a single WASM call.
     * @param {Float32Array | number[]} origins
     * @param {Float32Array | number[]} dirs
     * @returns {Float32Array}
     */
    intersect_batch(origins, dirs) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(origins, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(dirs, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.raycaster_intersect_batch(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        return ret;
    }
    /**
     * Single-ray convenience: returns the nearest hit distance or `-1`.
     * @param {Float32Array | number[]} origin
     * @param {Float32Array | number[]} dir
     * @returns {number}
     */
    intersect_ray(origin, dir) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(origin, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(dir, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.raycaster_intersect_ray(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        return ret;
    }
    /**
     * Creates a raycaster for `scene`.
     * @param {Scene} scene
     */
    constructor(scene) {
        _assertClass(scene, Scene);
        const ret = wasm.raycaster_new(scene.__wbg_ptr);
        this.__wbg_ptr = ret;
        RaycasterFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) Raycaster.prototype[Symbol.dispose] = Raycaster.prototype.free;

/**
 * Shared, interior-mutable scene graph. Every wrapper that lives in a scene
 * holds an `Rc<RefCell<CoreScene>>` so it can mutate its arena slot through a
 * `&self` wasm-bindgen method.
 */
export class Scene {
    static __wrap(ptr) {
        const obj = Object.create(Scene.prototype);
        obj.__wbg_ptr = ptr;
        SceneFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SceneFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_scene_free(ptr, 0);
    }
    /**
     * Adds a [`PerspectiveCamera`].
     * @param {PerspectiveCamera} camera
     */
    add_camera(camera) {
        _assertClass(camera, PerspectiveCamera);
        wasm.scene_add_camera(this.__wbg_ptr, camera.__wbg_ptr);
    }
    /**
     * Adds a [`Mesh`] (or [`InstancedMesh`]) to the scene.
     * @param {Mesh} mesh
     */
    add(mesh) {
        _assertClass(mesh, Mesh);
        wasm.scene_add(this.__wbg_ptr, mesh.__wbg_ptr);
    }
    /**
     * Adds an [`InstancedMesh`].
     * @param {InstancedMesh} mesh
     */
    add_instanced(mesh) {
        _assertClass(mesh, InstancedMesh);
        wasm.scene_add_instanced(this.__wbg_ptr, mesh.__wbg_ptr);
    }
    /**
     * Adds a [`DirectionalLight`].
     * @param {DirectionalLight} light
     */
    add_light(light) {
        _assertClass(light, DirectionalLight);
        wasm.scene_add_light(this.__wbg_ptr, light.__wbg_ptr);
    }
    /**
     * Creates a camera positioned to view the scene (a convenience).
     * @param {number} fov
     * @param {number} aspect
     * @param {number} near
     * @param {number} far
     * @returns {PerspectiveCamera}
     */
    create_camera(fov, aspect, near, far) {
        const ret = wasm.scene_create_camera(this.__wbg_ptr, fov, aspect, near, far);
        return PerspectiveCamera.__wrap(ret);
    }
    /**
     * Frees the whole scene graph (all arena slots).
     */
    dispose() {
        wasm.scene_dispose(this.__wbg_ptr);
    }
    /**
     * Number of meshes currently in the scene.
     * @returns {number}
     */
    mesh_count() {
        const ret = wasm.scene_mesh_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Creates an empty scene.
     */
    constructor() {
        const ret = wasm.scene_new();
        this.__wbg_ptr = ret;
        SceneFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the background colour (`0xRRGGBB`).
     * @param {number} hex
     */
    set_background(hex) {
        wasm.scene_set_background(this.__wbg_ptr, hex);
    }
}
if (Symbol.dispose) Scene.prototype[Symbol.dispose] = Scene.prototype.free;

/**
 * A sphere geometry.
 */
export class SphereGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SphereGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_spheregeometry_free(ptr, 0);
    }
    /**
     * Frees the geometry.
     */
    dispose() {
        wasm.spheregeometry_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a sphere geometry (radius, width/height segments).
     * @param {number} radius
     * @param {number} width_segments
     * @param {number} height_segments
     */
    constructor(radius, width_segments, height_segments) {
        const ret = wasm.spheregeometry_new(radius, width_segments, height_segments);
        this.__wbg_ptr = ret;
        SphereGeometryFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) SphereGeometry.prototype[Symbol.dispose] = SphereGeometry.prototype.free;

/**
 * The WebGPU renderer. `await renderer.init(canvas)` then `render(scene, camera)`.
 */
export class WebGPURenderer {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WebGPURendererFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_webgpurenderer_free(ptr, 0);
    }
    /**
     * Frees the renderer (GPU resources).
     */
    dispose() {
        wasm.webgpurenderer_dispose(this.__wbg_ptr);
    }
    /**
     * The drawing-buffer height.
     * @returns {number}
     */
    height() {
        const ret = wasm.webgpurenderer_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Async initialisation: attaches a WebGPU surface to the canvas and builds
     * the renderer. Must be awaited before `render`.
     * @param {HTMLCanvasElement} canvas
     * @returns {Promise<void>}
     */
    init(canvas) {
        const ret = wasm.webgpurenderer_init(this.__wbg_ptr, canvas);
        return ret;
    }
    /**
     * Creates a renderer (call `await init(canvas)` before rendering).
     */
    constructor() {
        const ret = wasm.webgpurenderer_new();
        this.__wbg_ptr = ret;
        WebGPURendererFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Renders `scene` with `camera` and presents to the canvas.
     * @param {Scene} scene
     * @param {PerspectiveCamera} camera
     */
    render(scene, camera) {
        _assertClass(scene, Scene);
        _assertClass(camera, PerspectiveCamera);
        const ret = wasm.webgpurenderer_render(this.__wbg_ptr, scene.__wbg_ptr, camera.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Resizes the drawing buffer (call on window resize).
     * @param {number} width
     * @param {number} height
     */
    set_size(width, height) {
        wasm.webgpurenderer_set_size(this.__wbg_ptr, width, height);
    }
    /**
     * The drawing-buffer width.
     * @returns {number}
     */
    width() {
        const ret = wasm.webgpurenderer_width(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) WebGPURenderer.prototype[Symbol.dispose] = WebGPURenderer.prototype.free;
export function __wbg_Error_562e9416b3d784fb(arg0, arg1) {
    const ret = Error(getStringFromWasm0(arg0, arg1));
    return ret;
}
export function __wbg_Window_2eea0e8c11667edf(arg0) {
    const ret = arg0.Window;
    return ret;
}
export function __wbg_WorkerGlobalScope_3c7dac1200510f9e(arg0) {
    const ret = arg0.WorkerGlobalScope;
    return ret;
}
export function __wbg___wbindgen_debug_string_dc1dadd35b3e7e2d(arg0, arg1) {
    const ret = debugString(arg1);
    const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
}
export function __wbg___wbindgen_is_function_4c000aa02c8b9599(arg0) {
    const ret = typeof(arg0) === 'function';
    return ret;
}
export function __wbg___wbindgen_is_null_8442f39dfd49072b(arg0) {
    const ret = arg0 === null;
    return ret;
}
export function __wbg___wbindgen_is_string_025f5a7e962c86ed(arg0) {
    const ret = typeof(arg0) === 'string';
    return ret;
}
export function __wbg___wbindgen_is_undefined_d7900680c4b516fa(arg0) {
    const ret = arg0 === undefined;
    return ret;
}
export function __wbg___wbindgen_string_get_79aced79d7fa0b56(arg0, arg1) {
    const obj = arg1;
    const ret = typeof(obj) === 'string' ? obj : undefined;
    var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    var len1 = WASM_VECTOR_LEN;
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
}
export function __wbg___wbindgen_throw_a69a1cfc42edeaa0(arg0, arg1) {
    throw new Error(getStringFromWasm0(arg0, arg1));
}
export function __wbg__wbg_cb_unref_9baf4a35d4541521(arg0) {
    arg0._wbg_cb_unref();
}
export function __wbg_addEventListener_a409fe8fd88372b4() { return handleError(function (arg0, arg1, arg2, arg3) {
    arg0.addEventListener(getStringFromWasm0(arg1, arg2), arg3);
}, arguments); }
export function __wbg_beginRenderPass_42a259ff4e5eca67() { return handleError(function (arg0, arg1) {
    const ret = arg0.beginRenderPass(arg1);
    return ret;
}, arguments); }
export function __wbg_call_a3262fb19e5defc3() { return handleError(function (arg0, arg1, arg2) {
    const ret = arg0.call(arg1, arg2);
    return ret;
}, arguments); }
export function __wbg_clientHeight_c63071c58c9ad0ca(arg0) {
    const ret = arg0.clientHeight;
    return ret;
}
export function __wbg_clientWidth_0b6562f8045cb810(arg0) {
    const ret = arg0.clientWidth;
    return ret;
}
export function __wbg_clientX_a6e74fd1a6c6b8f3(arg0) {
    const ret = arg0.clientX;
    return ret;
}
export function __wbg_clientY_8a27eba3bc2fbdc5(arg0) {
    const ret = arg0.clientY;
    return ret;
}
export function __wbg_configure_508f3035b606bb74() { return handleError(function (arg0, arg1) {
    arg0.configure(arg1);
}, arguments); }
export function __wbg_copyTextureToTexture_d9e6a01f80a1d38b() { return handleError(function (arg0, arg1, arg2, arg3) {
    arg0.copyTextureToTexture(arg1, arg2, arg3);
}, arguments); }
export function __wbg_createBindGroupLayout_db62c0c8d59c1362() { return handleError(function (arg0, arg1) {
    const ret = arg0.createBindGroupLayout(arg1);
    return ret;
}, arguments); }
export function __wbg_createBindGroup_e6598a031aa86476(arg0, arg1) {
    const ret = arg0.createBindGroup(arg1);
    return ret;
}
export function __wbg_createBuffer_abdff9466d60b4ee() { return handleError(function (arg0, arg1) {
    const ret = arg0.createBuffer(arg1);
    return ret;
}, arguments); }
export function __wbg_createCommandEncoder_2bf53c21b5947b1d(arg0, arg1) {
    const ret = arg0.createCommandEncoder(arg1);
    return ret;
}
export function __wbg_createPipelineLayout_cfa06d2b432b7035(arg0, arg1) {
    const ret = arg0.createPipelineLayout(arg1);
    return ret;
}
export function __wbg_createRenderPipeline_578e922ae509d0c4() { return handleError(function (arg0, arg1) {
    const ret = arg0.createRenderPipeline(arg1);
    return ret;
}, arguments); }
export function __wbg_createSampler_c47d9e091432ab0a(arg0, arg1) {
    const ret = arg0.createSampler(arg1);
    return ret;
}
export function __wbg_createShaderModule_e97d2748d02dfa91(arg0, arg1) {
    const ret = arg0.createShaderModule(arg1);
    return ret;
}
export function __wbg_createTexture_5f030a0cccdc8591() { return handleError(function (arg0, arg1) {
    const ret = arg0.createTexture(arg1);
    return ret;
}, arguments); }
export function __wbg_createView_09e0e676463cecea() { return handleError(function (arg0, arg1) {
    const ret = arg0.createView(arg1);
    return ret;
}, arguments); }
export function __wbg_deltaY_413464fac694c5b7(arg0) {
    const ret = arg0.deltaY;
    return ret;
}
export function __wbg_description_08111d97288c92de(arg0, arg1) {
    const ret = arg1.description;
    const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
}
export function __wbg_devicePixelRatio_96d662ff77b2c4ba(arg0) {
    const ret = arg0.devicePixelRatio;
    return ret;
}
export function __wbg_document_57ebcbd4f26217d1(arg0) {
    const ret = arg0.document;
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_done_41e55af55bb94b06(arg0) {
    const ret = arg0.done;
    return ret;
}
export function __wbg_drawIndexedIndirect_686d847fc932e172(arg0, arg1, arg2) {
    arg0.drawIndexedIndirect(arg1, arg2);
}
export function __wbg_drawIndexed_98ceae7826d3cf38(arg0, arg1, arg2, arg3, arg4, arg5) {
    arg0.drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
}
export function __wbg_drawIndirect_d0cbb79a4b462088(arg0, arg1, arg2) {
    arg0.drawIndirect(arg1, arg2);
}
export function __wbg_draw_1fec30819b27edeb(arg0, arg1, arg2, arg3, arg4) {
    arg0.draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
}
export function __wbg_end_c253c98163862dc7(arg0) {
    arg0.end();
}
export function __wbg_features_21b67b9db055df6a(arg0) {
    const ret = arg0.features;
    return ret;
}
export function __wbg_finish_19a97d34cce03dd8(arg0, arg1) {
    const ret = arg0.finish(arg1);
    return ret;
}
export function __wbg_finish_8642c0ffd4348612(arg0) {
    const ret = arg0.finish();
    return ret;
}
export function __wbg_getContext_4ffd840f262be757() { return handleError(function (arg0, arg1, arg2) {
    const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}, arguments); }
export function __wbg_getContext_52ce4bcb04b63dca() { return handleError(function (arg0, arg1, arg2) {
    const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}, arguments); }
export function __wbg_getCurrentTexture_9f208d94dd233dd0() { return handleError(function (arg0) {
    const ret = arg0.getCurrentTexture();
    return ret;
}, arguments); }
export function __wbg_getMappedRange_7793601815075041() { return handleError(function (arg0, arg1, arg2) {
    const ret = arg0.getMappedRange(arg1, arg2);
    return ret;
}, arguments); }
export function __wbg_getPreferredCanvasFormat_1de1aae5b9a5e3df(arg0) {
    const ret = arg0.getPreferredCanvasFormat();
    return (__wbindgen_enum_GpuTextureFormat.indexOf(ret) + 1 || 102) - 1;
}
export function __wbg_getRandomValues_abdecda20e6541f1() { return handleError(function (arg0, arg1) {
    globalThis.crypto.getRandomValues(getArrayU8FromWasm0(arg0, arg1));
}, arguments); }
export function __wbg_get_2d688887297fef9d(arg0, arg1) {
    const ret = arg0[arg1 >>> 0];
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_get_index_b16bcc185bab1405(arg0, arg1) {
    const ret = arg0[arg1 >>> 0];
    return ret;
}
export function __wbg_gpu_d3192d6ec3a8dfb0(arg0) {
    const ret = arg0.gpu;
    return ret;
}
export function __wbg_info_332523bd6a02ea1c(arg0) {
    const ret = arg0.info;
    return ret;
}
export function __wbg_instanceof_Window_e13d1aa68bf947d7(arg0) {
    let result;
    try {
        result = arg0 instanceof Window;
    } catch (_) {
        result = false;
    }
    const ret = result;
    return ret;
}
export function __wbg_isFallbackAdapter_6bc5bf5dbbfbb11d(arg0) {
    const ret = arg0.isFallbackAdapter;
    return ret;
}
export function __wbg_label_41404e58f675de82(arg0, arg1) {
    const ret = arg1.label;
    const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
    getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
}
export function __wbg_length_f910e4387e9c59ad(arg0) {
    const ret = arg0.length;
    return ret;
}
export function __wbg_limits_2a594a4714068364(arg0) {
    const ret = arg0.limits;
    return ret;
}
export function __wbg_mapAsync_ce2b6eca2cec92cb(arg0, arg1, arg2, arg3) {
    const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
    return ret;
}
export function __wbg_maxBindGroupsPlusVertexBuffers_10dc68261d86255f(arg0) {
    const ret = arg0.maxBindGroupsPlusVertexBuffers;
    return ret;
}
export function __wbg_maxBindGroups_5891004bb0ead0d3(arg0) {
    const ret = arg0.maxBindGroups;
    return ret;
}
export function __wbg_maxBindingsPerBindGroup_c923a00c206afc1d(arg0) {
    const ret = arg0.maxBindingsPerBindGroup;
    return ret;
}
export function __wbg_maxBufferSize_4dc582b84f35b452(arg0) {
    const ret = arg0.maxBufferSize;
    return ret;
}
export function __wbg_maxColorAttachmentBytesPerSample_36c5e897e052d205(arg0) {
    const ret = arg0.maxColorAttachmentBytesPerSample;
    return ret;
}
export function __wbg_maxColorAttachments_ff23b26e06544226(arg0) {
    const ret = arg0.maxColorAttachments;
    return ret;
}
export function __wbg_maxComputeInvocationsPerWorkgroup_18eefb5aa0d4729c(arg0) {
    const ret = arg0.maxComputeInvocationsPerWorkgroup;
    return ret;
}
export function __wbg_maxComputeWorkgroupSizeX_1d2702ced49c81ee(arg0) {
    const ret = arg0.maxComputeWorkgroupSizeX;
    return ret;
}
export function __wbg_maxComputeWorkgroupSizeY_e69c4a7a3dcf643b(arg0) {
    const ret = arg0.maxComputeWorkgroupSizeY;
    return ret;
}
export function __wbg_maxComputeWorkgroupSizeZ_c64537dd6d429659(arg0) {
    const ret = arg0.maxComputeWorkgroupSizeZ;
    return ret;
}
export function __wbg_maxComputeWorkgroupStorageSize_a64e2260457552c3(arg0) {
    const ret = arg0.maxComputeWorkgroupStorageSize;
    return ret;
}
export function __wbg_maxComputeWorkgroupsPerDimension_cd44fb38897441be(arg0) {
    const ret = arg0.maxComputeWorkgroupsPerDimension;
    return ret;
}
export function __wbg_maxDynamicStorageBuffersPerPipelineLayout_0f7a4ebc038d1bd5(arg0) {
    const ret = arg0.maxDynamicStorageBuffersPerPipelineLayout;
    return ret;
}
export function __wbg_maxDynamicUniformBuffersPerPipelineLayout_e206396c89eae2bc(arg0) {
    const ret = arg0.maxDynamicUniformBuffersPerPipelineLayout;
    return ret;
}
export function __wbg_maxInterStageShaderVariables_acb3b503d423a119(arg0) {
    const ret = arg0.maxInterStageShaderVariables;
    return ret;
}
export function __wbg_maxSampledTexturesPerShaderStage_9cad5010c7e6b12c(arg0) {
    const ret = arg0.maxSampledTexturesPerShaderStage;
    return ret;
}
export function __wbg_maxSamplersPerShaderStage_d374babc6b0bec10(arg0) {
    const ret = arg0.maxSamplersPerShaderStage;
    return ret;
}
export function __wbg_maxStorageBufferBindingSize_de9dac1adf65a8d9(arg0) {
    const ret = arg0.maxStorageBufferBindingSize;
    return ret;
}
export function __wbg_maxStorageBuffersInFragmentStage_d6eb21492a980305(arg0) {
    const ret = arg0.maxStorageBuffersInFragmentStage;
    return ret;
}
export function __wbg_maxStorageBuffersInVertexStage_64158125beb817cb(arg0) {
    const ret = arg0.maxStorageBuffersInVertexStage;
    return ret;
}
export function __wbg_maxStorageBuffersPerShaderStage_d6666b36d8a58c4c(arg0) {
    const ret = arg0.maxStorageBuffersPerShaderStage;
    return ret;
}
export function __wbg_maxStorageTexturesInFragmentStage_41166a530778c580(arg0) {
    const ret = arg0.maxStorageTexturesInFragmentStage;
    return ret;
}
export function __wbg_maxStorageTexturesInVertexStage_c4756948aa1dbdd0(arg0) {
    const ret = arg0.maxStorageTexturesInVertexStage;
    return ret;
}
export function __wbg_maxStorageTexturesPerShaderStage_e680d021dd03ac70(arg0) {
    const ret = arg0.maxStorageTexturesPerShaderStage;
    return ret;
}
export function __wbg_maxTextureArrayLayers_58e9d2886a4b0add(arg0) {
    const ret = arg0.maxTextureArrayLayers;
    return ret;
}
export function __wbg_maxTextureDimension1D_5a1e99864203f07b(arg0) {
    const ret = arg0.maxTextureDimension1D;
    return ret;
}
export function __wbg_maxTextureDimension2D_aa34e0d100f5a7f2(arg0) {
    const ret = arg0.maxTextureDimension2D;
    return ret;
}
export function __wbg_maxTextureDimension3D_6aaea51c6d7a9419(arg0) {
    const ret = arg0.maxTextureDimension3D;
    return ret;
}
export function __wbg_maxUniformBufferBindingSize_37848d298b8c6776(arg0) {
    const ret = arg0.maxUniformBufferBindingSize;
    return ret;
}
export function __wbg_maxUniformBuffersPerShaderStage_492a0b7cb16b7933(arg0) {
    const ret = arg0.maxUniformBuffersPerShaderStage;
    return ret;
}
export function __wbg_maxVertexAttributes_0c72c6ed8119a209(arg0) {
    const ret = arg0.maxVertexAttributes;
    return ret;
}
export function __wbg_maxVertexBufferArrayStride_4aafc891cbb65b62(arg0) {
    const ret = arg0.maxVertexBufferArrayStride;
    return ret;
}
export function __wbg_maxVertexBuffers_38953892261a41bf(arg0) {
    const ret = arg0.maxVertexBuffers;
    return ret;
}
export function __wbg_minStorageBufferOffsetAlignment_6a3c39f4ad7f4951(arg0) {
    const ret = arg0.minStorageBufferOffsetAlignment;
    return ret;
}
export function __wbg_minUniformBufferOffsetAlignment_69446cf939c0dbd6(arg0) {
    const ret = arg0.minUniformBufferOffsetAlignment;
    return ret;
}
export function __wbg_navigator_23cd02b802c98eee(arg0) {
    const ret = arg0.navigator;
    return ret;
}
export function __wbg_navigator_7fc364f1deea8613(arg0) {
    const ret = arg0.navigator;
    return ret;
}
export function __wbg_new_6c8302ee24a11b7b() {
    const ret = new Object();
    return ret;
}
export function __wbg_new_814b620467f04fed() { return handleError(function (arg0, arg1) {
    const ret = new OffscreenCanvas(arg0 >>> 0, arg1 >>> 0);
    return ret;
}, arguments); }
export function __wbg_new_from_slice_583ed92f9846c7db(arg0, arg1) {
    const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
    return ret;
}
export function __wbg_new_typed_53e9d24a6676363a() {
    const ret = new Object();
    return ret;
}
export function __wbg_new_typed_f67d2741c99cb848(arg0, arg1) {
    try {
        var state0 = {a: arg0, b: arg1};
        var cb0 = (arg0, arg1) => {
            const a = state0.a;
            state0.a = 0;
            try {
                return wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined_______true_(a, state0.b, arg0, arg1);
            } finally {
                state0.a = a;
            }
        };
        const ret = new Promise(cb0);
        return ret;
    } finally {
        state0.a = 0;
    }
}
export function __wbg_new_with_byte_offset_and_length_0449c8b02235ea1c(arg0, arg1, arg2) {
    const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
    return ret;
}
export function __wbg_next_1cc2e4027cf9472d() { return handleError(function (arg0) {
    const ret = arg0.next();
    return ret;
}, arguments); }
export function __wbg_now_6ee7c0d30965adb1() {
    const ret = Date.now();
    return ret;
}
export function __wbg_now_e7c6795a7f81e10f(arg0) {
    const ret = arg0.now();
    return ret;
}
export function __wbg_onSubmittedWorkDone_c3071df8f9e882bb(arg0) {
    const ret = arg0.onSubmittedWorkDone();
    return ret;
}
export function __wbg_performance_7e4e4494fdc9d07a(arg0) {
    const ret = arg0.performance;
    return ret;
}
export function __wbg_pointerId_1186a6c5ac75997f(arg0) {
    const ret = arg0.pointerId;
    return ret;
}
export function __wbg_preventDefault_14833ea7ff4143f8(arg0) {
    arg0.preventDefault();
}
export function __wbg_prototypesetcall_bbd428f999d16198(arg0, arg1, arg2) {
    Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
}
export function __wbg_querySelectorAll_2e8abd9a043a59cf() { return handleError(function (arg0, arg1, arg2) {
    const ret = arg0.querySelectorAll(getStringFromWasm0(arg1, arg2));
    return ret;
}, arguments); }
export function __wbg_queueMicrotask_843aafe15bfde377(arg0) {
    queueMicrotask(arg0);
}
export function __wbg_queueMicrotask_ecc9d783687d74a2(arg0) {
    const ret = arg0.queueMicrotask;
    return ret;
}
export function __wbg_queue_2fe18f51dae24ad8(arg0) {
    const ret = arg0.queue;
    return ret;
}
export function __wbg_requestAdapter_585159593620fb46(arg0, arg1) {
    const ret = arg0.requestAdapter(arg1);
    return ret;
}
export function __wbg_requestDevice_e45d8656c8ce010d(arg0, arg1) {
    const ret = arg0.requestDevice(arg1);
    return ret;
}
export function __wbg_resolve_7beb272f3dce1fba(arg0) {
    const ret = Promise.resolve(arg0);
    return ret;
}
export function __wbg_setBindGroup_1c631d224e86f4ff(arg0, arg1, arg2) {
    arg0.setBindGroup(arg1 >>> 0, arg2);
}
export function __wbg_setBindGroup_a49c15c4441b469a() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
    arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
}, arguments); }
export function __wbg_setIndexBuffer_ca6593b4735d4af1(arg0, arg1, arg2, arg3, arg4) {
    arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3, arg4);
}
export function __wbg_setPipeline_6d973f4b18cd7b1d(arg0, arg1) {
    arg0.setPipeline(arg1);
}
export function __wbg_setPointerCapture_041109749f751c42() { return handleError(function (arg0, arg1) {
    arg0.setPointerCapture(arg1);
}, arguments); }
export function __wbg_setVertexBuffer_6986cd9a499052ce(arg0, arg1, arg2, arg3, arg4) {
    arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3, arg4);
}
export function __wbg_setVertexBuffer_cde9ec4cabcf11bd(arg0, arg1, arg2, arg3) {
    arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3);
}
export function __wbg_set_3912bdb7f7ef34c4() { return handleError(function (arg0, arg1, arg2) {
    const ret = Reflect.set(arg0, arg1, arg2);
    return ret;
}, arguments); }
export function __wbg_set_97747964ef13481b(arg0, arg1, arg2) {
    arg0.set(arg1, arg2 >>> 0);
}
export function __wbg_set_a_c10584fce6626ad0(arg0, arg1) {
    arg0.a = arg1;
}
export function __wbg_set_access_765ccaa76b436f54(arg0, arg1) {
    arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
}
export function __wbg_set_address_mode_u_9d4a6b7fb12d52c7(arg0, arg1) {
    arg0.addressModeU = __wbindgen_enum_GpuAddressMode[arg1];
}
export function __wbg_set_address_mode_v_c4df7f3bcc066f7e(arg0, arg1) {
    arg0.addressModeV = __wbindgen_enum_GpuAddressMode[arg1];
}
export function __wbg_set_address_mode_w_99ce5a7913ce52d9(arg0, arg1) {
    arg0.addressModeW = __wbindgen_enum_GpuAddressMode[arg1];
}
export function __wbg_set_alpha_9c6632a72ce86d83(arg0, arg1) {
    arg0.alpha = arg1;
}
export function __wbg_set_alpha_mode_4646987756aa5ff8(arg0, arg1) {
    arg0.alphaMode = __wbindgen_enum_GpuCanvasAlphaMode[arg1];
}
export function __wbg_set_alpha_to_coverage_enabled_4bcb9e56effd3121(arg0, arg1) {
    arg0.alphaToCoverageEnabled = arg1 !== 0;
}
export function __wbg_set_array_layer_count_d5f69c3e84dbebab(arg0, arg1) {
    arg0.arrayLayerCount = arg1 >>> 0;
}
export function __wbg_set_array_stride_f64_8d8f69d2fab3e457(arg0, arg1) {
    arg0.arrayStride = arg1;
}
export function __wbg_set_aspect_537204792f1b8363(arg0, arg1) {
    arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
}
export function __wbg_set_aspect_cc2c0aaff9e71e54(arg0, arg1) {
    arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
}
export function __wbg_set_attributes_2a97cc1ef0b33ffc(arg0, arg1, arg2) {
    arg0.attributes = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_b_a82811c292445be8(arg0, arg1) {
    arg0.b = arg1;
}
export function __wbg_set_base_array_layer_e4ff992dae3d0af4(arg0, arg1) {
    arg0.baseArrayLayer = arg1 >>> 0;
}
export function __wbg_set_base_mip_level_38d21b3f72b1110b(arg0, arg1) {
    arg0.baseMipLevel = arg1 >>> 0;
}
export function __wbg_set_beginning_of_pass_write_index_5760dd556c807a29(arg0, arg1) {
    arg0.beginningOfPassWriteIndex = arg1 >>> 0;
}
export function __wbg_set_bind_group_layouts_5329f6a47819b2e9(arg0, arg1, arg2) {
    arg0.bindGroupLayouts = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_binding_2a0bed71de1fe704(arg0, arg1) {
    arg0.binding = arg1 >>> 0;
}
export function __wbg_set_binding_3d9d4b7a26fe2e2e(arg0, arg1) {
    arg0.binding = arg1 >>> 0;
}
export function __wbg_set_blend_c5091558527de73c(arg0, arg1) {
    arg0.blend = arg1;
}
export function __wbg_set_buffer_49291c4c965118d4(arg0, arg1) {
    arg0.buffer = arg1;
}
export function __wbg_set_buffer_f3cfae17d1ada91e(arg0, arg1) {
    arg0.buffer = arg1;
}
export function __wbg_set_buffers_c84a904e0bd1b2cd(arg0, arg1, arg2) {
    arg0.buffers = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_bytes_per_row_c107816902d500cd(arg0, arg1) {
    arg0.bytesPerRow = arg1 >>> 0;
}
export function __wbg_set_clear_value_gpu_color_dict_6d8d4f520f17daaf(arg0, arg1) {
    arg0.clearValue = arg1;
}
export function __wbg_set_code_b90c14daa54c8978(arg0, arg1, arg2) {
    arg0.code = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_color_6a9a7410beffe72a(arg0, arg1) {
    arg0.color = arg1;
}
export function __wbg_set_color_attachments_04ae6872abb7067a(arg0, arg1, arg2) {
    arg0.colorAttachments = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_compare_0212c3277af6a7ce(arg0, arg1) {
    arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
}
export function __wbg_set_compare_b3ab6e1379b9c302(arg0, arg1) {
    arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
}
export function __wbg_set_count_99df4fb7fab8a7e1(arg0, arg1) {
    arg0.count = arg1 >>> 0;
}
export function __wbg_set_cull_mode_e5c61bf18a070412(arg0, arg1) {
    arg0.cullMode = __wbindgen_enum_GpuCullMode[arg1];
}
export function __wbg_set_default_queue_36841423ab02cc9c(arg0, arg1) {
    arg0.defaultQueue = arg1;
}
export function __wbg_set_depth_bias_8cc1a4153fa45e08(arg0, arg1) {
    arg0.depthBias = arg1;
}
export function __wbg_set_depth_bias_clamp_adff2fd4226c3fb0(arg0, arg1) {
    arg0.depthBiasClamp = arg1;
}
export function __wbg_set_depth_bias_slope_scale_eb5780a9cdfa55c3(arg0, arg1) {
    arg0.depthBiasSlopeScale = arg1;
}
export function __wbg_set_depth_clear_value_5ddc7445f95b1e8c(arg0, arg1) {
    arg0.depthClearValue = arg1;
}
export function __wbg_set_depth_compare_7e3a3aeacdfc7d7a(arg0, arg1) {
    arg0.depthCompare = __wbindgen_enum_GpuCompareFunction[arg1];
}
export function __wbg_set_depth_fail_op_0f75cea1fbd4de95(arg0, arg1) {
    arg0.depthFailOp = __wbindgen_enum_GpuStencilOperation[arg1];
}
export function __wbg_set_depth_load_op_cd9399b2a1aeb27f(arg0, arg1) {
    arg0.depthLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
}
export function __wbg_set_depth_or_array_layers_11191d450172560c(arg0, arg1) {
    arg0.depthOrArrayLayers = arg1 >>> 0;
}
export function __wbg_set_depth_read_only_8e101643b4dc6800(arg0, arg1) {
    arg0.depthReadOnly = arg1 !== 0;
}
export function __wbg_set_depth_slice_2b16593e80eed989(arg0, arg1) {
    arg0.depthSlice = arg1 >>> 0;
}
export function __wbg_set_depth_stencil_729bfbca84f81e1d(arg0, arg1) {
    arg0.depthStencil = arg1;
}
export function __wbg_set_depth_stencil_attachment_b5435d602eae5c49(arg0, arg1) {
    arg0.depthStencilAttachment = arg1;
}
export function __wbg_set_depth_store_op_4b18cf06aca55f0d(arg0, arg1) {
    arg0.depthStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
}
export function __wbg_set_depth_write_enabled_7f0e4a32c951cb7c(arg0, arg1) {
    arg0.depthWriteEnabled = arg1 !== 0;
}
export function __wbg_set_device_e1989a9753656b32(arg0, arg1) {
    arg0.device = arg1;
}
export function __wbg_set_dimension_315cda9b2b3e0cb5(arg0, arg1) {
    arg0.dimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
}
export function __wbg_set_dimension_b2b546bc12deb9d8(arg0, arg1) {
    arg0.dimension = __wbindgen_enum_GpuTextureDimension[arg1];
}
export function __wbg_set_dst_factor_342de52a23947801(arg0, arg1) {
    arg0.dstFactor = __wbindgen_enum_GpuBlendFactor[arg1];
}
export function __wbg_set_end_of_pass_write_index_38547bb3bf00561d(arg0, arg1) {
    arg0.endOfPassWriteIndex = arg1 >>> 0;
}
export function __wbg_set_entries_83553e0d824e7225(arg0, arg1, arg2) {
    arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_entries_a81c802d23f96bf0(arg0, arg1, arg2) {
    arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_entry_point_2b818b2b46a795a3(arg0, arg1, arg2) {
    arg0.entryPoint = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_entry_point_5ae0e66efbe4160a(arg0, arg1, arg2) {
    arg0.entryPoint = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_external_texture_13401fa1bd40c47a(arg0, arg1) {
    arg0.externalTexture = arg1;
}
export function __wbg_set_fail_op_6c342d0f685f7b1e(arg0, arg1) {
    arg0.failOp = __wbindgen_enum_GpuStencilOperation[arg1];
}
export function __wbg_set_format_0e9595f136034b67(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_1bcb69a0005dc591(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_529223e60c23e379(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_595df81b8b690c02(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_866d67f28c039002(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_a5701fc343b21d86(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
}
export function __wbg_set_format_ebf9d567b8d4afc2(arg0, arg1) {
    arg0.format = __wbindgen_enum_GpuVertexFormat[arg1];
}
export function __wbg_set_fragment_fd5c7bab9a6111cf(arg0, arg1) {
    arg0.fragment = arg1;
}
export function __wbg_set_front_face_138688a8c1b3cfde(arg0, arg1) {
    arg0.frontFace = __wbindgen_enum_GpuFrontFace[arg1];
}
export function __wbg_set_g_3cd552413d0102bd(arg0, arg1) {
    arg0.g = arg1;
}
export function __wbg_set_has_dynamic_offset_164fb4a2b4721362(arg0, arg1) {
    arg0.hasDynamicOffset = arg1 !== 0;
}
export function __wbg_set_height_3ca3c1399affb821(arg0, arg1) {
    arg0.height = arg1 >>> 0;
}
export function __wbg_set_height_403ab6eba9e57b09(arg0, arg1) {
    arg0.height = arg1 >>> 0;
}
export function __wbg_set_height_44952097d31bed89(arg0, arg1) {
    arg0.height = arg1 >>> 0;
}
export function __wbg_set_label_1e222b35c5da959d(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_3128cf7873e92d5b(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_31c19a3edc4c1ffc(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_496e885ab069e462(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_510a72e0966ccd97(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_526028252d40d174(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_57f38231237c863c(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_5b17d3ac9a5e25bc(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_5ccf8db37baa30a5(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_62dea017efeb3cd5(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_7f5e4047ed2f8586(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_8b7500efde338eae(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_aa73a21a4115eae3(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_label_bf51a1d84477ec41(arg0, arg1, arg2) {
    arg0.label = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_layout_a74188e1dbdc0fe9(arg0, arg1) {
    arg0.layout = arg1;
}
export function __wbg_set_layout_d8388bf40a3a730e(arg0, arg1) {
    arg0.layout = arg1;
}
export function __wbg_set_layout_gpu_auto_layout_mode_7875511e8e2273e6(arg0, arg1) {
    arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
}
export function __wbg_set_load_op_1ecb0b9b70a47c27(arg0, arg1) {
    arg0.loadOp = __wbindgen_enum_GpuLoadOp[arg1];
}
export function __wbg_set_lod_max_clamp_a9fc529c572a529b(arg0, arg1) {
    arg0.lodMaxClamp = arg1;
}
export function __wbg_set_lod_min_clamp_73afd2563305d99e(arg0, arg1) {
    arg0.lodMinClamp = arg1;
}
export function __wbg_set_mag_filter_6ff069574e3892b0(arg0, arg1) {
    arg0.magFilter = __wbindgen_enum_GpuFilterMode[arg1];
}
export function __wbg_set_mapped_at_creation_0616361b10981ac1(arg0, arg1) {
    arg0.mappedAtCreation = arg1 !== 0;
}
export function __wbg_set_mask_d62af41b26ab9327(arg0, arg1) {
    arg0.mask = arg1 >>> 0;
}
export function __wbg_set_max_anisotropy_6a86b14f3eb2a719(arg0, arg1) {
    arg0.maxAnisotropy = arg1;
}
export function __wbg_set_min_binding_size_f64_d8b4e8185b1ce74d(arg0, arg1) {
    arg0.minBindingSize = arg1;
}
export function __wbg_set_min_filter_d96dbb8a914e7388(arg0, arg1) {
    arg0.minFilter = __wbindgen_enum_GpuFilterMode[arg1];
}
export function __wbg_set_mip_level_count_fe07e6f279d6da19(arg0, arg1) {
    arg0.mipLevelCount = arg1 >>> 0;
}
export function __wbg_set_mip_level_count_fef47599c44e4c82(arg0, arg1) {
    arg0.mipLevelCount = arg1 >>> 0;
}
export function __wbg_set_mip_level_db088ef5b22ed2c3(arg0, arg1) {
    arg0.mipLevel = arg1 >>> 0;
}
export function __wbg_set_mipmap_filter_f96145b9e64d5e29(arg0, arg1) {
    arg0.mipmapFilter = __wbindgen_enum_GpuMipmapFilterMode[arg1];
}
export function __wbg_set_mode_425a90c9485509d3(arg0, arg1) {
    arg0.mode = __wbindgen_enum_GpuCanvasToneMappingMode[arg1];
}
export function __wbg_set_module_8941a7db834daaf3(arg0, arg1) {
    arg0.module = arg1;
}
export function __wbg_set_module_8f8c2144065dccb9(arg0, arg1) {
    arg0.module = arg1;
}
export function __wbg_set_multisample_139ca36fe0605f42(arg0, arg1) {
    arg0.multisample = arg1;
}
export function __wbg_set_multisampled_d6ed016fc0043a05(arg0, arg1) {
    arg0.multisampled = arg1 !== 0;
}
export function __wbg_set_offset_f64_0a6e44a63de4bac0(arg0, arg1) {
    arg0.offset = arg1;
}
export function __wbg_set_offset_f64_bc71ee6fddd1fb17(arg0, arg1) {
    arg0.offset = arg1;
}
export function __wbg_set_offset_f64_d8651db8fd8ed00b(arg0, arg1) {
    arg0.offset = arg1;
}
export function __wbg_set_operation_db4a536bc52f6dae(arg0, arg1) {
    arg0.operation = __wbindgen_enum_GpuBlendOperation[arg1];
}
export function __wbg_set_origin_gpu_origin_3d_dict_097019584e936064(arg0, arg1) {
    arg0.origin = arg1;
}
export function __wbg_set_pass_op_b17feb07de60d284(arg0, arg1) {
    arg0.passOp = __wbindgen_enum_GpuStencilOperation[arg1];
}
export function __wbg_set_power_preference_5c924792c0b7d1a5(arg0, arg1) {
    arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
}
export function __wbg_set_primitive_a63d47cd359ade98(arg0, arg1) {
    arg0.primitive = arg1;
}
export function __wbg_set_query_set_492cb67282ac7efd(arg0, arg1) {
    arg0.querySet = arg1;
}
export function __wbg_set_r_60e468c45c11fe98(arg0, arg1) {
    arg0.r = arg1;
}
export function __wbg_set_required_features_c44faf98b88d8c08(arg0, arg1, arg2) {
    arg0.requiredFeatures = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_required_limits_e2c075dba989e66d(arg0, arg1) {
    arg0.requiredLimits = arg1;
}
export function __wbg_set_resolve_target_gpu_texture_view_8a94cc2f0fa03806(arg0, arg1) {
    arg0.resolveTarget = arg1;
}
export function __wbg_set_resource_e4f3d29c3864a285(arg0, arg1) {
    arg0.resource = arg1;
}
export function __wbg_set_resource_gpu_buffer_binding_f2479c87d3e760af(arg0, arg1) {
    arg0.resource = arg1;
}
export function __wbg_set_resource_gpu_external_texture_e8df66e0fcb42bd6(arg0, arg1) {
    arg0.resource = arg1;
}
export function __wbg_set_resource_gpu_texture_view_8bb84664b75cd0f5(arg0, arg1) {
    arg0.resource = arg1;
}
export function __wbg_set_rows_per_image_b6217b6cb2ec075d(arg0, arg1) {
    arg0.rowsPerImage = arg1 >>> 0;
}
export function __wbg_set_sample_count_f7cddcd3728eda9d(arg0, arg1) {
    arg0.sampleCount = arg1 >>> 0;
}
export function __wbg_set_sample_type_211f00b57d41bf06(arg0, arg1) {
    arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
}
export function __wbg_set_sampler_23763dc73f0bab3d(arg0, arg1) {
    arg0.sampler = arg1;
}
export function __wbg_set_shader_location_4fa3247172ad948b(arg0, arg1) {
    arg0.shaderLocation = arg1 >>> 0;
}
export function __wbg_set_size_f64_022e714b45b83beb(arg0, arg1) {
    arg0.size = arg1;
}
export function __wbg_set_size_f64_9f13972c2ee3222a(arg0, arg1) {
    arg0.size = arg1;
}
export function __wbg_set_size_gpu_extent_3d_dict_d5012481f53e341b(arg0, arg1) {
    arg0.size = arg1;
}
export function __wbg_set_src_factor_8d9aaf6b8f9272ee(arg0, arg1) {
    arg0.srcFactor = __wbindgen_enum_GpuBlendFactor[arg1];
}
export function __wbg_set_stencil_back_8326bd82f1da7921(arg0, arg1) {
    arg0.stencilBack = arg1;
}
export function __wbg_set_stencil_clear_value_46dba0a9445d0b04(arg0, arg1) {
    arg0.stencilClearValue = arg1 >>> 0;
}
export function __wbg_set_stencil_front_575bafa45e8771d7(arg0, arg1) {
    arg0.stencilFront = arg1;
}
export function __wbg_set_stencil_load_op_79497f0241045cfd(arg0, arg1) {
    arg0.stencilLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
}
export function __wbg_set_stencil_read_mask_87d971c444123137(arg0, arg1) {
    arg0.stencilReadMask = arg1 >>> 0;
}
export function __wbg_set_stencil_read_only_fa00b471cdfbdf2c(arg0, arg1) {
    arg0.stencilReadOnly = arg1 !== 0;
}
export function __wbg_set_stencil_store_op_6c546a97e2c32943(arg0, arg1) {
    arg0.stencilStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
}
export function __wbg_set_stencil_write_mask_47e59137a091b37c(arg0, arg1) {
    arg0.stencilWriteMask = arg1 >>> 0;
}
export function __wbg_set_step_mode_4282ed7515adb6ee(arg0, arg1) {
    arg0.stepMode = __wbindgen_enum_GpuVertexStepMode[arg1];
}
export function __wbg_set_storage_texture_9c4a1180856c82b6(arg0, arg1) {
    arg0.storageTexture = arg1;
}
export function __wbg_set_store_op_1fe727a8c941ca31(arg0, arg1) {
    arg0.storeOp = __wbindgen_enum_GpuStoreOp[arg1];
}
export function __wbg_set_strip_index_format_50f7945f2327bb2d(arg0, arg1) {
    arg0.stripIndexFormat = __wbindgen_enum_GpuIndexFormat[arg1];
}
export function __wbg_set_swizzle_8e43a403799f06f9(arg0, arg1, arg2) {
    arg0.swizzle = getStringFromWasm0(arg1, arg2);
}
export function __wbg_set_targets_cf244a380cf7fdbb(arg0, arg1, arg2) {
    arg0.targets = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_texture_996d791f1f9a8b68(arg0, arg1) {
    arg0.texture = arg1;
}
export function __wbg_set_texture_cb63e74fbc1881b2(arg0, arg1) {
    arg0.texture = arg1;
}
export function __wbg_set_timestamp_writes_8e405402c9aa6a30(arg0, arg1) {
    arg0.timestampWrites = arg1;
}
export function __wbg_set_tone_mapping_49e57d30c4e2b9d8(arg0, arg1) {
    arg0.toneMapping = arg1;
}
export function __wbg_set_topology_d0d6b2cf48db34a3(arg0, arg1) {
    arg0.topology = __wbindgen_enum_GpuPrimitiveTopology[arg1];
}
export function __wbg_set_type_31e20f0b61e50f2e(arg0, arg1) {
    arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
}
export function __wbg_set_type_8dbdcbfa0280e69f(arg0, arg1) {
    arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
}
export function __wbg_set_unclipped_depth_6767e627784c6031(arg0, arg1) {
    arg0.unclippedDepth = arg1 !== 0;
}
export function __wbg_set_usage_7b0866ec354636cd(arg0, arg1) {
    arg0.usage = arg1 >>> 0;
}
export function __wbg_set_usage_b2285d12a5563fad(arg0, arg1) {
    arg0.usage = arg1 >>> 0;
}
export function __wbg_set_usage_c8b7e3dd0386c7f2(arg0, arg1) {
    arg0.usage = arg1 >>> 0;
}
export function __wbg_set_usage_ca7d785db4180589(arg0, arg1) {
    arg0.usage = arg1 >>> 0;
}
export function __wbg_set_vertex_a6a70b2046ef0ae3(arg0, arg1) {
    arg0.vertex = arg1;
}
export function __wbg_set_view_dimension_5ea01bec4c723843(arg0, arg1) {
    arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
}
export function __wbg_set_view_dimension_9f23d7f33f12b18f(arg0, arg1) {
    arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
}
export function __wbg_set_view_formats_55eb8a43bfe505a8(arg0, arg1, arg2) {
    arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_view_formats_77b2cc2d6f82e949(arg0, arg1, arg2) {
    arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
}
export function __wbg_set_view_gpu_texture_view_2d1c9764e64335da(arg0, arg1) {
    arg0.view = arg1;
}
export function __wbg_set_view_gpu_texture_view_5b749199acf98274(arg0, arg1) {
    arg0.view = arg1;
}
export function __wbg_set_visibility_d8ea3574e0e137eb(arg0, arg1) {
    arg0.visibility = arg1 >>> 0;
}
export function __wbg_set_width_70125204d7bba716(arg0, arg1) {
    arg0.width = arg1 >>> 0;
}
export function __wbg_set_width_dd4c83e1ef206e79(arg0, arg1) {
    arg0.width = arg1 >>> 0;
}
export function __wbg_set_width_ecaf4b9e96183749(arg0, arg1) {
    arg0.width = arg1 >>> 0;
}
export function __wbg_set_write_mask_9b151e942e8fef96(arg0, arg1) {
    arg0.writeMask = arg1 >>> 0;
}
export function __wbg_set_x_e1dd17c522389a59(arg0, arg1) {
    arg0.x = arg1 >>> 0;
}
export function __wbg_set_y_3d6c599a88a9d48b(arg0, arg1) {
    arg0.y = arg1 >>> 0;
}
export function __wbg_set_z_44dae2609d70b666(arg0, arg1) {
    arg0.z = arg1 >>> 0;
}
export function __wbg_static_accessor_GLOBAL_5b59c807dad946c8() {
    const ret = typeof global === 'undefined' ? undefined : global;
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_static_accessor_GLOBAL_THIS_50347cf7bb427660() {
    const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_static_accessor_SELF_88fdba72e177fcf4() {
    const ret = typeof self === 'undefined' ? undefined : self;
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_static_accessor_WINDOW_7cd050778d82f47e() {
    const ret = typeof window === 'undefined' ? undefined : window;
    return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
}
export function __wbg_subgroupMaxSize_032c175c9ace1bf4(arg0) {
    const ret = arg0.subgroupMaxSize;
    return ret;
}
export function __wbg_subgroupMinSize_03ce92546475196b(arg0) {
    const ret = arg0.subgroupMinSize;
    return ret;
}
export function __wbg_submit_8d87f9cb410e6352(arg0, arg1, arg2) {
    arg0.submit(getArrayJsValueViewFromWasm0(arg1, arg2));
}
export function __wbg_then_50c4cf7c4d3bbb80(arg0, arg1, arg2) {
    const ret = arg0.then(arg1, arg2);
    return ret;
}
export function __wbg_then_e2c8d38f1d0ac48e(arg0, arg1) {
    const ret = arg0.then(arg1);
    return ret;
}
export function __wbg_unconfigure_9b44be57c8467275(arg0) {
    arg0.unconfigure();
}
export function __wbg_unmap_48f231ef442cb798(arg0) {
    arg0.unmap();
}
export function __wbg_value_0cfd08ada53ba480(arg0) {
    const ret = arg0.value;
    return ret;
}
export function __wbg_values_b379e8ec60e0ea71(arg0) {
    const ret = arg0.values();
    return ret;
}
export function __wbg_writeBuffer_9e17fa50d69736ec() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
    arg0.writeBuffer(arg1, arg2, getArrayU8FromWasm0(arg3, arg4), arg5, arg6);
}, arguments); }
export function __wbg_writeTexture_79caa0350c508976() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
    arg0.writeTexture(arg1, getArrayU8FromWasm0(arg2, arg3), arg4, arg5);
}, arguments); }
export function __wbindgen_generic_0000000000000001(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 1575, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_);
    return ret;
}
export function __wbindgen_generic_0000000000000002(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDevice")], shim_idx: 565, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_);
    return ret;
}
export function __wbindgen_generic_0000000000000003(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("PointerEvent")], shim_idx: 562, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true_);
    return ret;
}
export function __wbindgen_generic_0000000000000004(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("WheelEvent")], shim_idx: 562, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__62);
    return ret;
}
export function __wbindgen_generic_0000000000000005(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("any")], shim_idx: 565, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__63);
    return ret;
}
export function __wbindgen_generic_0000000000000006(arg0, arg1) {
    // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("undefined")], shim_idx: 565, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
    const ret = makeMutClosure(arg0, arg1, wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__64);
    return ret;
}
export function __wbindgen_generic_0000000000000007(arg0) {
    // Cast intrinsic for `F64 -> Externref`.
    const ret = arg0;
    return ret;
}
export function __wbindgen_generic_0000000000000008(arg0, arg1) {
    // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
    const ret = getArrayU8FromWasm0(arg0, arg1);
    return ret;
}
export function __wbindgen_generic_0000000000000009(arg0, arg1) {
    // Cast intrinsic for `Ref(String) -> Externref`.
    const ret = getStringFromWasm0(arg0, arg1);
    return ret;
}
export function __wbindgen_init_externref_table() {
    const table = wasm.__wbindgen_externrefs;
    table.set(0, undefined);
    table.set(1024, undefined);
    table.set(1025, null);
    table.set(1026, true);
    table.set(1027, false);
}
function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true_(arg0, arg1, arg2);
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__62(arg0, arg1, arg2) {
    wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__62(arg0, arg1, arg2);
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__63(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__63(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__64(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_a654f237641ea75c___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__64(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined___js_sys_9d7bf3dfddd2801___Function_fn_wasm_bindgen_83c7fe8d824aec2c___JsValue_____wasm_bindgen_83c7fe8d824aec2c___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
}


const __wbindgen_enum_GpuAddressMode = ["clamp-to-edge", "repeat", "mirror-repeat"];


const __wbindgen_enum_GpuAutoLayoutMode = ["auto"];


const __wbindgen_enum_GpuBlendFactor = ["zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha", "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant", "src1", "one-minus-src1", "src1-alpha", "one-minus-src1-alpha"];


const __wbindgen_enum_GpuBlendOperation = ["add", "subtract", "reverse-subtract", "min", "max"];


const __wbindgen_enum_GpuBufferBindingType = ["uniform", "storage", "read-only-storage"];


const __wbindgen_enum_GpuCanvasAlphaMode = ["opaque", "premultiplied"];


const __wbindgen_enum_GpuCanvasToneMappingMode = ["standard", "extended"];


const __wbindgen_enum_GpuCompareFunction = ["never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"];


const __wbindgen_enum_GpuCullMode = ["none", "front", "back"];


const __wbindgen_enum_GpuFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuFrontFace = ["ccw", "cw"];


const __wbindgen_enum_GpuIndexFormat = ["uint16", "uint32"];


const __wbindgen_enum_GpuLoadOp = ["load", "clear"];


const __wbindgen_enum_GpuMipmapFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuPowerPreference = ["low-power", "high-performance"];


const __wbindgen_enum_GpuPrimitiveTopology = ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"];


const __wbindgen_enum_GpuSamplerBindingType = ["filtering", "non-filtering", "comparison"];


const __wbindgen_enum_GpuStencilOperation = ["keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap"];


const __wbindgen_enum_GpuStorageTextureAccess = ["write-only", "read-only", "read-write"];


const __wbindgen_enum_GpuStoreOp = ["store", "discard"];


const __wbindgen_enum_GpuTextureAspect = ["all", "stencil-only", "depth-only"];


const __wbindgen_enum_GpuTextureDimension = ["1d", "2d", "3d"];


const __wbindgen_enum_GpuTextureFormat = ["r8unorm", "r8snorm", "r8uint", "r8sint", "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float", "rg16unorm", "rg16snorm", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float", "rgba16unorm", "rgba16snorm", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float", "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8", "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb", "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm", "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb", "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb", "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb", "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm", "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb"];


const __wbindgen_enum_GpuTextureSampleType = ["float", "unfilterable-float", "depth", "sint", "uint"];


const __wbindgen_enum_GpuTextureViewDimension = ["1d", "2d", "2d-array", "cube", "cube-array", "3d"];


const __wbindgen_enum_GpuVertexFormat = ["uint8", "uint8x2", "uint8x4", "sint8", "sint8x2", "sint8x4", "unorm8", "unorm8x2", "unorm8x4", "snorm8", "snorm8x2", "snorm8x4", "uint16", "uint16x2", "uint16x4", "sint16", "sint16x2", "sint16x4", "unorm16", "unorm16x2", "unorm16x4", "snorm16", "snorm16x2", "snorm16x4", "float16", "float16x2", "float16x4", "float32", "float32x2", "float32x3", "float32x4", "uint32", "uint32x2", "uint32x3", "uint32x4", "sint32", "sint32x2", "sint32x3", "sint32x4", "unorm10-10-10-2", "unorm8x4-bgra"];


const __wbindgen_enum_GpuVertexStepMode = ["vertex", "instance"];
const BoxGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_boxgeometry_free(ptr, 1));
const DirectionalLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_directionallight_free(ptr, 1));
const GLTFLoaderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_gltfloader_free(ptr, 1));
const InstancedMeshFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_instancedmesh_free(ptr, 1));
const MeshFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_mesh_free(ptr, 1));
const MeshStandardMaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_meshstandardmaterial_free(ptr, 1));
const OrbitControlsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_orbitcontrols_free(ptr, 1));
const PerspectiveCameraFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_perspectivecamera_free(ptr, 1));
const RaycasterFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_raycaster_free(ptr, 1));
const SceneFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_scene_free(ptr, 1));
const SphereGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_spheregeometry_free(ptr, 1));
const WebGPURendererFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_webgpurenderer_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayJsValueViewFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    return result;
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    if (len <= 12) {
        const mem = getUint8ArrayMemory0();
        const end = ptr + len;
        let str = '';
        let i = ptr;
        for (; i + 4 <= end; i += 4) {
            const a = mem[i], b = mem[i + 1], c = mem[i + 2], d = mem[i + 3];
            if ((a | b | c | d) > 0x7F) break;
            str += String.fromCharCode(a, b, c, d);
        }
        for (; i < end; i++) {
            if (mem[i] > 0x7F) break;
            str += String.fromCharCode(mem[i]);
        }
        if (i === end) return str;
    }
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
        return null;
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function makeMutClosure(arg0, arg1, f) {
    const state = { a: arg0, b: arg1, cnt: 1 };
    const real = (...args) => {

        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            state.a = a;
            real._wbg_cb_unref();
        }
    };
    real._wbg_cb_unref = () => {
        if (--state.cnt === 0) {
            wasm.__wbindgen_destroy_closure(state.a, state.b);
            state.a = 0;
            CLOSURE_DTORS.unregister(state);
        }
    };
    CLOSURE_DTORS.register(real, state, state);
    return real;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;


let wasm;
export function __wbg_set_wasm(val) {
    wasm = val;
}
