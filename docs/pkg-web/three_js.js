/* @ts-self-types="./three_js.d.ts" */

/**
 * A handle to one action inside an [`AnimationMixer`] (Three.js
 * `AnimationAction`). Mutations write through to the mixer's authoritative
 * copy.
 */
export class AnimationAction {
    static __wrap(ptr) {
        const obj = Object.create(AnimationAction.prototype);
        obj.__wbg_ptr = ptr;
        AnimationActionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        AnimationActionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_animationaction_free(ptr, 0);
    }
    /**
     * Returns `true` when playback clamps on the last frame.
     * @returns {boolean}
     */
    clamp_when_finished() {
        const ret = wasm.animationaction_clamp_when_finished(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Frees the action handle (the mixer keeps the authoritative copy until
     * `dispose`).
     */
    dispose() {
        wasm.animationaction_dispose(this.__wbg_ptr);
    }
    /**
     * Returns `true` when the action is enabled.
     * @returns {boolean}
     */
    enabled() {
        const ret = wasm.animationaction_enabled(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Starts a fade-in over `duration` seconds.
     * @param {number} duration
     */
    fade_in(duration) {
        wasm.animationaction_fade_in(this.__wbg_ptr, duration);
    }
    /**
     * Starts a fade-out over `duration` seconds.
     * @param {number} duration
     */
    fade_out(duration) {
        wasm.animationaction_fade_out(this.__wbg_ptr, duration);
    }
    /**
     * Returns `true` when the action is running.
     * @returns {boolean}
     */
    is_running() {
        const ret = wasm.animationaction_is_running(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Returns `true` when the action is scheduled on a mixer.
     * @returns {boolean}
     */
    is_scheduled() {
        const ret = wasm.animationaction_is_scheduled(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * The loop mode as a numeric constant.
     * @returns {number}
     */
    loop_mode() {
        const ret = wasm.animationaction_loop_mode(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Returns `true` when the action is paused.
     * @returns {boolean}
     */
    paused() {
        const ret = wasm.animationaction_paused(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Starts the action.
     */
    play() {
        wasm.animationaction_play(this.__wbg_ptr);
    }
    /**
     * The number of repetitions.
     * @returns {number}
     */
    repetitions() {
        const ret = wasm.animationaction_repetitions(this.__wbg_ptr);
        return ret;
    }
    /**
     * Resets the action to its initial state.
     */
    reset() {
        wasm.animationaction_reset(this.__wbg_ptr);
    }
    /**
     * Sets whether playback pauses on the last frame.
     * @param {boolean} clamp
     */
    set_clamp_when_finished(clamp) {
        wasm.animationaction_set_clamp_when_finished(this.__wbg_ptr, clamp);
    }
    /**
     * Sets the effective time scale.
     * @param {number} time_scale
     */
    set_effective_time_scale(time_scale) {
        wasm.animationaction_set_effective_time_scale(this.__wbg_ptr, time_scale);
    }
    /**
     * Sets the effective weight in `[0, 1]`.
     * @param {number} weight
     */
    set_effective_weight(weight) {
        wasm.animationaction_set_effective_weight(this.__wbg_ptr, weight);
    }
    /**
     * Sets the enabled flag.
     * @param {boolean} enabled
     */
    set_enabled(enabled) {
        wasm.animationaction_set_enabled(this.__wbg_ptr, enabled);
    }
    /**
     * Sets the loop mode (`2200` once, `2201` repeat, `2202` ping-pong).
     * @param {number} mode
     * @param {number} repetitions
     */
    set_loop(mode, repetitions) {
        wasm.animationaction_set_loop(this.__wbg_ptr, mode, repetitions);
    }
    /**
     * Sets the paused flag.
     * @param {boolean} paused
     */
    set_paused(paused) {
        wasm.animationaction_set_paused(this.__wbg_ptr, paused);
    }
    /**
     * Sets the local action time.
     * @param {number} time
     */
    set_time(time) {
        wasm.animationaction_set_time(this.__wbg_ptr, time);
    }
    /**
     * Stops the action.
     */
    stop() {
        wasm.animationaction_stop(this.__wbg_ptr);
    }
    /**
     * The local action time in seconds.
     * @returns {number}
     */
    time() {
        const ret = wasm.animationaction_time(this.__wbg_ptr);
        return ret;
    }
    /**
     * The effective time scale.
     * @returns {number}
     */
    time_scale() {
        const ret = wasm.animationaction_time_scale(this.__wbg_ptr);
        return ret;
    }
    /**
     * The effective weight.
     * @returns {number}
     */
    weight() {
        const ret = wasm.animationaction_weight(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) AnimationAction.prototype[Symbol.dispose] = AnimationAction.prototype.free;

/**
 * A reusable set of keyframe tracks (Three.js `AnimationClip`).
 */
export class AnimationClip {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        AnimationClipFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_animationclip_free(ptr, 0);
    }
    /**
     * Appends a keyframe track. `value_size` is 1 (number), 3 (color/vector),
     * 4 (quaternion) or any other vector width.
     * @param {string} name
     * @param {Float32Array} times
     * @param {Float32Array} values
     * @param {number} value_size
     */
    add_track(name, times, values, value_size) {
        const val2 = +value_size;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.animationclip_add_track(this.__wbg_ptr, ptr0, len0, times, values, val2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Frees the clip.
     */
    dispose() {
        wasm.animationclip_dispose(this.__wbg_ptr);
    }
    /**
     * The clip duration in seconds.
     * @returns {number}
     */
    duration() {
        const ret = wasm.animationclip_duration(this.__wbg_ptr);
        return ret;
    }
    /**
     * The clip name.
     * @returns {string}
     */
    name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.animationclip_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Creates an empty clip with the given name.
     * @param {string} name
     */
    constructor(name) {
        if (arguments[0] === __wbgSuperSkip) return;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.animationclip_new(ptr0, len0);
        this.__wbg_ptr = ret;
        AnimationClipFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * The number of tracks.
     * @returns {number}
     */
    track_count() {
        const ret = wasm.animationclip_track_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * The clip UUID (hex string).
     * @returns {string}
     */
    uuid() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.animationclip_uuid(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) AnimationClip.prototype[Symbol.dispose] = AnimationClip.prototype.free;

/**
 * A player for animations on a scene object (Three.js `AnimationMixer`).
 */
export class AnimationMixer {
    static __wrap(ptr) {
        const obj = Object.create(AnimationMixer.prototype);
        obj.__wbg_ptr = ptr;
        AnimationMixerFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        AnimationMixerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_animationmixer_free(ptr, 0);
    }
    /**
     * The number of actions ever created.
     * @returns {number}
     */
    action_count() {
        const ret = wasm.animationmixer_action_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Returns (or creates) the action for `clip`, activated eagerly.
     * @param {AnimationClip} clip
     * @returns {AnimationAction}
     */
    clip_action(clip) {
        _assertClass(clip, AnimationClip);
        const ret = wasm.animationmixer_clip_action(this.__wbg_ptr, clip.__wbg_ptr);
        return AnimationAction.__wrap(ret);
    }
    /**
     * Frees the mixer (actions are dropped with it).
     */
    dispose() {
        wasm.animationmixer_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a mixer with a null root.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.animationmixer_new();
        this.__wbg_ptr = ret;
        AnimationMixerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the global mixer to a specific time.
     * @param {number} time
     */
    set_time(time) {
        wasm.animationmixer_set_time(this.__wbg_ptr, time);
    }
    /**
     * Sets the global time scale.
     * @param {number} time_scale
     */
    set_time_scale(time_scale) {
        wasm.animationmixer_set_time_scale(this.__wbg_ptr, time_scale);
    }
    /**
     * Deactivates all scheduled actions.
     */
    stop_all_action() {
        wasm.animationmixer_stop_all_action(this.__wbg_ptr);
    }
    /**
     * The global mixer time in seconds.
     * @returns {number}
     */
    time() {
        const ret = wasm.animationmixer_time(this.__wbg_ptr);
        return ret;
    }
    /**
     * The global time scale.
     * @returns {number}
     */
    time_scale() {
        const ret = wasm.animationmixer_time_scale(this.__wbg_ptr);
        return ret;
    }
    /**
     * Advances the global mixer time and updates the animation.
     * @param {number} delta_time
     */
    update(delta_time) {
        wasm.animationmixer_update(this.__wbg_ptr, delta_time);
    }
    /**
     * Creates a mixer rooted at an attached node (the property binding root).
     * @param {Object3D} root
     * @returns {AnimationMixer}
     */
    static with_root(root) {
        _assertClass(root, Object3D);
        const ret = wasm.animationmixer_with_root(root.__wbg_ptr_Object3D);
        return AnimationMixer.__wrap(ret);
    }
}
if (Symbol.dispose) AnimationMixer.prototype[Symbol.dispose] = AnimationMixer.prototype.free;

/**
 * A custom buffer geometry: upload your own attributes and index buffers.
 *
 * ```ts
 * const geo = new BufferGeometry();
 * geo.set_attribute_f32("position", new Float32Array([...]), 3);
 * geo.set_index_u32(new Uint32Array([0, 1, 2]));
 * geo.compute_vertex_normals();
 * ```
 */
export class BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_BufferGeometry = 0;
        BufferGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_BufferGeometry) { throw new TypeError('BufferGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_buffergeometry_free(ptr, 0);
    }
    /**
     * Adds a draw group (multi-material rendering).
     * @param {number} start
     * @param {number} count
     * @param {number} material_index
     */
    add_group(start, count, material_index) {
        wasm.buffergeometry_add_group(this.__wbg_ptr_BufferGeometry, start, count, material_index);
    }
    /**
     * Centres the geometry on the origin.
     */
    center() {
        wasm.buffergeometry_center(this.__wbg_ptr_BufferGeometry);
    }
    /**
     * Recomputes the bounding box.
     */
    compute_bounding_box() {
        wasm.buffergeometry_compute_bounding_box(this.__wbg_ptr_BufferGeometry);
    }
    /**
     * Recomputes the bounding sphere.
     */
    compute_bounding_sphere() {
        wasm.buffergeometry_compute_bounding_sphere(this.__wbg_ptr_BufferGeometry);
    }
    /**
     * Recomputes vertex normals from the position + index attributes.
     */
    compute_vertex_normals() {
        wasm.buffergeometry_compute_vertex_normals(this.__wbg_ptr_BufferGeometry);
    }
    /**
     * Frees the geometry.
     */
    dispose() {
        wasm.buffergeometry_dispose(this.__wbg_ptr_BufferGeometry);
    }
    /**
     * The number of indices (0 when non-indexed).
     * @returns {number}
     */
    index_count() {
        const ret = wasm.buffergeometry_index_count(this.__wbg_ptr_BufferGeometry);
        return ret >>> 0;
    }
    /**
     * Creates an empty buffer geometry.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.buffergeometry_new();
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_BufferGeometry = ret >>> 0;
        BufferGeometryFinalization.register(this, { __wbg_ptr_BufferGeometry: ret >>> 0 }, this);
        return this;
    }
    /**
     * Rotates the geometry around X by `angle` radians.
     * @param {number} angle
     */
    rotate_x(angle) {
        wasm.buffergeometry_rotate_x(this.__wbg_ptr_BufferGeometry, angle);
    }
    /**
     * Scales the geometry.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    scale(x, y, z) {
        wasm.buffergeometry_scale(this.__wbg_ptr_BufferGeometry, x, y, z);
    }
    /**
     * Sets a `float32` vertex attribute (`item_size` components per vertex).
     * @param {string} name
     * @param {Float32Array} data
     * @param {number} item_size
     */
    set_attribute_f32(name, data, item_size) {
        const val2 = +item_size;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.buffergeometry_set_attribute_f32(this.__wbg_ptr_BufferGeometry, ptr0, len0, data, val2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets a `uint16` vertex attribute.
     * @param {string} name
     * @param {Uint16Array} data
     * @param {number} item_size
     */
    set_attribute_u16(name, data, item_size) {
        const val2 = +item_size;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.buffergeometry_set_attribute_u16(this.__wbg_ptr_BufferGeometry, ptr0, len0, data, val2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets a `uint32` vertex attribute.
     * @param {string} name
     * @param {Uint32Array} data
     * @param {number} item_size
     */
    set_attribute_u32(name, data, item_size) {
        const val2 = +item_size;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.buffergeometry_set_attribute_u32(this.__wbg_ptr_BufferGeometry, ptr0, len0, data, val2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets the draw range (`count == u32::MAX` means "draw all").
     * @param {number} start
     * @param {number} count
     */
    set_draw_range(start, count) {
        wasm.buffergeometry_set_draw_range(this.__wbg_ptr_BufferGeometry, start, count);
    }
    /**
     * Sets the index buffer from a `Uint16Array`.
     * @param {Uint16Array} data
     */
    set_index_u16(data) {
        const ret = wasm.buffergeometry_set_index_u16(this.__wbg_ptr_BufferGeometry, data);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets the index buffer from a `Uint32Array` (u16/u32 chosen automatically).
     * @param {Uint32Array} data
     */
    set_index_u32(data) {
        const ret = wasm.buffergeometry_set_index_u32(this.__wbg_ptr_BufferGeometry, data);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Translates the geometry by `(x, y, z)`.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    translate(x, y, z) {
        wasm.buffergeometry_translate(this.__wbg_ptr_BufferGeometry, x, y, z);
    }
    /**
     * The number of vertices.
     * @returns {number}
     */
    vertex_count() {
        const ret = wasm.buffergeometry_vertex_count(this.__wbg_ptr_BufferGeometry);
        return ret >>> 0;
    }
}
if (Symbol.dispose) BufferGeometry.prototype[Symbol.dispose] = BufferGeometry.prototype.free;

/**
 * A cylinder geometry along the Y axis (extends [`BufferGeometry`]).
 */
export class CylinderGeometry extends BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_CylinderGeometry = 0;
        const __anc_BufferGeometry = this.__wbg_ptr_BufferGeometry;
        this.__wbg_ptr_BufferGeometry = 0;
        if (__anc_BufferGeometry !== 0) wasm.__wbg_buffergeometry_free(__anc_BufferGeometry >>> 0, 1);
        CylinderGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_CylinderGeometry) { throw new TypeError('CylinderGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_cylindergeometry_free(ptr, 0);
    }
    /**
     * Creates a cylinder (radiusTop, radiusBottom, height, radialSegments,
     * heightSegments, openEnded, thetaStart, thetaLength).
     *
     * Every argument is optional (Three.js defaults: 1, 1, 1, 32, 1, false,
     * 0, 2π).
     * @param {number | null} [radius_top]
     * @param {number | null} [radius_bottom]
     * @param {number | null} [height]
     * @param {number | null} [radial_segments]
     * @param {number | null} [height_segments]
     * @param {boolean | null} [open_ended]
     * @param {number | null} [theta_start]
     * @param {number | null} [theta_length]
     */
    constructor(radius_top, radius_bottom, height, radial_segments, height_segments, open_ended, theta_start, theta_length) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.cylindergeometry_new(isLikeNone(radius_top) ? Number.MAX_SAFE_INTEGER : Math.fround(radius_top), isLikeNone(radius_bottom) ? Number.MAX_SAFE_INTEGER : Math.fround(radius_bottom), isLikeNone(height) ? Number.MAX_SAFE_INTEGER : Math.fround(height), isLikeNone(radial_segments) ? Number.MAX_SAFE_INTEGER : (radial_segments) >>> 0, isLikeNone(height_segments) ? Number.MAX_SAFE_INTEGER : (height_segments) >>> 0, isLikeNone(open_ended) ? 0xFFFFFF : open_ended ? 1 : 0, isLikeNone(theta_start) ? Number.MAX_SAFE_INTEGER : Math.fround(theta_start), isLikeNone(theta_length) ? Number.MAX_SAFE_INTEGER : Math.fround(theta_length));
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_CylinderGeometry = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_cylindergeometry_to_buffergeometry(ret >>> 0) >>> 0;
        this.__wbg_ptr_BufferGeometry = __wbg_anc_0;
        CylinderGeometryFinalization.register(this, { __wbg_ptr_CylinderGeometry: ret >>> 0, __wbg_ptr_BufferGeometry: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) CylinderGeometry.prototype[Symbol.dispose] = CylinderGeometry.prototype.free;

/**
 * A post-processing chain: scene render pass + bloom + output
 * (Three.js `EffectComposer`).
 *
 * ```ts
 * const composer = new EffectComposer(renderer, scene, camera);
 * composer.addBloomPass(0.8, 0.4, 0.85);
 * composer.addOutputPass();
 * renderer.renderComposed(scene, camera, composer, delta);
 * ```
 */
export class EffectComposer {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        EffectComposerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_effectcomposer_free(ptr, 0);
    }
    /**
     * Appends an Unreal bloom pass and returns its index.
     * @param {number} strength
     * @param {number} radius
     * @param {number} threshold
     * @returns {number}
     */
    add_bloom_pass(strength, radius, threshold) {
        const ret = wasm.effectcomposer_add_bloom_pass(this.__wbg_ptr, strength, radius, threshold);
        return ret >>> 0;
    }
    /**
     * Appends an output (tone mapping + colour space) pass and returns its index.
     * @returns {number}
     */
    add_output_pass() {
        const ret = wasm.effectcomposer_add_output_pass(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Frees the composer GPU resources.
     */
    dispose() {
        wasm.effectcomposer_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a composer for `renderer`, rendering `scene` with `camera`.
     *
     * The scene render pass is inserted at index 0; add bloom / output passes
     * with [`EffectComposer::add_bloom_pass`] / [`EffectComposer::add_output_pass`].
     * @param {WebGPURenderer} renderer
     * @param {Scene} scene
     * @param {PerspectiveCamera} camera
     */
    constructor(renderer, scene, camera) {
        if (arguments[0] === __wbgSuperSkip) return;
        _assertClass(renderer, WebGPURenderer);
        _assertClass(scene, Scene);
        _assertClass(camera, PerspectiveCamera);
        const ret = wasm.effectcomposer_new(renderer.__wbg_ptr, scene.__wbg_ptr, camera.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        EffectComposerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * The number of passes in the chain.
     * @returns {number}
     */
    pass_count() {
        const ret = wasm.effectcomposer_pass_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Removes the pass at `index`.
     * @param {number} index
     */
    remove_pass(index) {
        wasm.effectcomposer_remove_pass(this.__wbg_ptr, index);
    }
    /**
     * Runs the pass chain (does not present; use
     * `renderer.renderComposed` for a full frame).
     * @param {number} delta
     */
    render(delta) {
        const ret = wasm.effectcomposer_render(this.__wbg_ptr, delta);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Enables/disables the pass at `index`.
     * @param {number} index
     * @param {boolean} enabled
     */
    set_pass_enabled(index, enabled) {
        wasm.effectcomposer_set_pass_enabled(this.__wbg_ptr, index, enabled);
    }
    /**
     * Sets the device pixel ratio and resizes.
     * @param {number} pixel_ratio
     */
    set_pixel_ratio(pixel_ratio) {
        wasm.effectcomposer_set_pixel_ratio(this.__wbg_ptr, pixel_ratio);
    }
    /**
     * Resizes the ping-pong buffers and every pass.
     * @param {number} width
     * @param {number} height
     */
    set_size(width, height) {
        wasm.effectcomposer_set_size(this.__wbg_ptr, width, height);
    }
}
if (Symbol.dispose) EffectComposer.prototype[Symbol.dispose] = EffectComposer.prototype.free;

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
        if (arguments[0] === __wbgSuperSkip) return;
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
     * Frees the instanced mesh's arena slot. A second call is a safe no-op.
     */
    dispose() {
        wasm.instancedmesh_dispose(this.__wbg_ptr);
    }
    /**
     * Creates an instanced mesh of `count` instances of any geometry.
     *
     * Returns a `JsValue` error when `count * 16` does not fit in memory
     * instead of aborting the WASM module.
     * @param {BufferGeometry} geometry
     * @param {Material} material
     * @param {number} count
     */
    constructor(geometry, material, count) {
        if (arguments[0] === __wbgSuperSkip) return;
        _assertClass(geometry, BufferGeometry);
        _assertClass(material, Material);
        const ret = wasm.instancedmesh_new(geometry.__wbg_ptr_BufferGeometry, material.__wbg_ptr_Material, count);
        this.__wbg_ptr = ret;
        InstancedMeshFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Returns `true` when shadow receiving is enabled.
     * @returns {boolean}
     */
    receive_shadow() {
        const ret = wasm.instancedmesh_receive_shadow(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * **Zero-bottleneck:** uploads all instance matrices from a single
     * `Float32Array` (16 floats per instance, column-major) in ONE copy.
     *
     * Returns a `JsValue` error for oversized arrays instead of panicking WASM
     * memory; a trailing partial matrix is ignored by `count`.
     * @param {Float32Array} data
     */
    set_matrices_from_float32_array(data) {
        const ret = wasm.instancedmesh_set_matrices_from_float32_array(this.__wbg_ptr, data);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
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
    /**
     * Enables/disables shadow receiving (API parity).
     * @param {boolean} receive
     */
    set_receive_shadow(receive) {
        wasm.instancedmesh_set_receive_shadow(this.__wbg_ptr, receive);
    }
    /**
     * Rotates the instanced field (Euler radians).
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_rotation(x, y, z) {
        wasm.instancedmesh_set_rotation(this.__wbg_ptr, x, y, z);
    }
    /**
     * Sets a uniform scale.
     * @param {number} s
     */
    set_scale(s) {
        wasm.instancedmesh_set_scale(this.__wbg_ptr, s);
    }
    /**
     * Sets visibility.
     * @param {boolean} visible
     */
    set_visible(visible) {
        wasm.instancedmesh_set_visible(this.__wbg_ptr, visible);
    }
}
if (Symbol.dispose) InstancedMesh.prototype[Symbol.dispose] = InstancedMesh.prototype.free;

/**
 * The light base class (Three.js `Light`).
 *
 * Holds the shared [`LightNode`]; the concrete lights extend it and add their
 * typed parameters.
 */
export class Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_Light = 0;
        LightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_Light) { throw new TypeError('Light: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_light_free(ptr, 0);
    }
    /**
     * Returns `true` when the light casts shadows.
     * @returns {boolean}
     */
    cast_shadow() {
        const ret = wasm.light_cast_shadow(this.__wbg_ptr_Light);
        return ret !== 0;
    }
    /**
     * Frees the light's arena slot. A second call is a safe no-op.
     */
    dispose() {
        wasm.light_dispose(this.__wbg_ptr_Light);
    }
    /**
     * Creates a default (white ambient) light.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.light_new();
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_Light = ret >>> 0;
        LightFinalization.register(this, { __wbg_ptr_Light: ret >>> 0 }, this);
        return this;
    }
    /**
     * Enables/disables shadow casting.
     * @param {boolean} cast
     */
    set_cast_shadow(cast) {
        wasm.light_set_cast_shadow(this.__wbg_ptr_Light, cast);
    }
    /**
     * Sets the light colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_color(color) {
        wasm.light_set_color(this.__wbg_ptr_Light, color);
    }
    /**
     * Sets the light intensity.
     * @param {number} intensity
     */
    set_intensity(intensity) {
        wasm.light_set_intensity(this.__wbg_ptr_Light, intensity);
    }
    /**
     * Sets the light position.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.light_set_position(this.__wbg_ptr_Light, x, y, z);
    }
}
if (Symbol.dispose) Light.prototype[Symbol.dispose] = Light.prototype.free;

/**
 * The material base class (Three.js `Material`).
 *
 * Holds the concrete engine material; the subclasses (`MeshStandardMaterial`,
 * `MeshBasicMaterial`, `MeshPhysicalMaterial`, `ShaderMaterial`) extend it and
 * add their typed setters.
 */
export class Material {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_Material = 0;
        MaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_Material) { throw new TypeError('Material: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_material_free(ptr, 0);
    }
    /**
     * Frees the material.
     */
    dispose() {
        wasm.material_dispose(this.__wbg_ptr_Material);
    }
    /**
     * Creates a default (white standard) material.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.material_new();
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_Material = ret >>> 0;
        MaterialFinalization.register(this, { __wbg_ptr_Material: ret >>> 0 }, this);
        return this;
    }
    /**
     * Binds a colour map (must be added to the scene first).
     * @param {Texture} texture
     */
    set_map(texture) {
        _assertClass(texture, Texture);
        const ret = wasm.material_set_map(this.__wbg_ptr_Material, texture.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets opacity in `[0, 1]` (enables transparency when `< 1`).
     * @param {number} opacity
     */
    set_opacity(opacity) {
        wasm.material_set_opacity(this.__wbg_ptr_Material, opacity);
    }
    /**
     * Sets wireframe rendering.
     * @param {boolean} wireframe
     */
    set_wireframe(wireframe) {
        wasm.material_set_wireframe(this.__wbg_ptr_Material, wireframe);
    }
}
if (Symbol.dispose) Material.prototype[Symbol.dispose] = Material.prototype.free;

/**
 * A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
 *
 * The constructor accepts any [`BufferGeometry`] (including the procedural
 * primitives, which extend it) and any [`Material`] (including
 * `MeshStandardMaterial`, `MeshBasicMaterial`, `MeshPhysicalMaterial` and
 * `ShaderMaterial`, which extend it).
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
     * Frees the mesh's arena slot. A second call is a safe no-op.
     */
    dispose() {
        wasm.mesh_dispose(this.__wbg_ptr);
    }
    /**
     * Points the mesh at `(x, y, z)` in world space.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    look_at(x, y, z) {
        wasm.mesh_look_at(this.__wbg_ptr, x, y, z);
    }
    /**
     * Creates a mesh from any geometry + material.
     * @param {BufferGeometry} geometry
     * @param {Material} material
     */
    constructor(geometry, material) {
        if (arguments[0] === __wbgSuperSkip) return;
        _assertClass(geometry, BufferGeometry);
        _assertClass(material, Material);
        const ret = wasm.mesh_new(geometry.__wbg_ptr_BufferGeometry, material.__wbg_ptr_Material);
        this.__wbg_ptr = ret;
        MeshFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Returns `true` when shadow receiving is enabled.
     * @returns {boolean}
     */
    receive_shadow() {
        const ret = wasm.mesh_receive_shadow(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Sets the instance count (for instanced rendering).
     * @param {number} count
     */
    set_instance_count(count) {
        wasm.mesh_set_instance_count(this.__wbg_ptr, count);
    }
    /**
     * Sets the mesh name.
     * @param {string} name
     */
    set_name(name) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.mesh_set_name(this.__wbg_ptr, ptr0, len0);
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
     * Enables/disables shadow receiving (API parity; the renderer applies
     * shadows to every object).
     * @param {boolean} receive
     */
    set_receive_shadow(receive) {
        wasm.mesh_set_receive_shadow(this.__wbg_ptr, receive);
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
    /**
     * Sets a non-uniform scale.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_scale_xyz(x, y, z) {
        wasm.mesh_set_scale_xyz(this.__wbg_ptr, x, y, z);
    }
    /**
     * Sets visibility.
     * @param {boolean} visible
     */
    set_visible(visible) {
        wasm.mesh_set_visible(this.__wbg_ptr, visible);
    }
    /**
     * Returns `true` when the mesh is visible.
     * @returns {boolean}
     */
    visible() {
        const ret = wasm.mesh_visible(this.__wbg_ptr);
        return ret !== 0;
    }
}
if (Symbol.dispose) Mesh.prototype[Symbol.dispose] = Mesh.prototype.free;

/**
 * An unlit material (extends [`Material`], Three.js `MeshBasicMaterial`).
 */
export class MeshBasicMaterial extends Material {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_MeshBasicMaterial = 0;
        const __anc_Material = this.__wbg_ptr_Material;
        this.__wbg_ptr_Material = 0;
        if (__anc_Material !== 0) wasm.__wbg_material_free(__anc_Material >>> 0, 1);
        MeshBasicMaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_MeshBasicMaterial) { throw new TypeError('MeshBasicMaterial: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_meshbasicmaterial_free(ptr, 0);
    }
    /**
     * Creates a basic material (`color` is `0xRRGGBB`).
     * @param {number} color
     */
    constructor(color) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.meshbasicmaterial_new(color);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_MeshBasicMaterial = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_meshbasicmaterial_to_material(ret >>> 0) >>> 0;
        this.__wbg_ptr_Material = __wbg_anc_0;
        MeshBasicMaterialFinalization.register(this, { __wbg_ptr_MeshBasicMaterial: ret >>> 0, __wbg_ptr_Material: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_color(color) {
        wasm.meshbasicmaterial_set_color(this.__wbg_ptr_MeshBasicMaterial, color);
    }
}
if (Symbol.dispose) MeshBasicMaterial.prototype[Symbol.dispose] = MeshBasicMaterial.prototype.free;

/**
 * A physically based material with clearcoat / transmission / sheen (extends
 * [`Material`], Three.js `MeshPhysicalMaterial`).
 */
export class MeshPhysicalMaterial extends Material {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_MeshPhysicalMaterial = 0;
        const __anc_Material = this.__wbg_ptr_Material;
        this.__wbg_ptr_Material = 0;
        if (__anc_Material !== 0) wasm.__wbg_material_free(__anc_Material >>> 0, 1);
        MeshPhysicalMaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_MeshPhysicalMaterial) { throw new TypeError('MeshPhysicalMaterial: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_meshphysicalmaterial_free(ptr, 0);
    }
    /**
     * Creates a physical material (`color` is `0xRRGGBB`).
     * @param {number} color
     * @param {number} roughness
     * @param {number} metalness
     */
    constructor(color, roughness, metalness) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.meshphysicalmaterial_new(color, roughness, metalness);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_MeshPhysicalMaterial = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_meshphysicalmaterial_to_material(ret >>> 0) >>> 0;
        this.__wbg_ptr_Material = __wbg_anc_0;
        MeshPhysicalMaterialFinalization.register(this, { __wbg_ptr_MeshPhysicalMaterial: ret >>> 0, __wbg_ptr_Material: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the clearcoat layer intensity in `[0, 1]`.
     * @param {number} clearcoat
     */
    set_clearcoat(clearcoat) {
        wasm.meshphysicalmaterial_set_clearcoat(this.__wbg_ptr_MeshPhysicalMaterial, clearcoat);
    }
    /**
     * Sets the clearcoat roughness.
     * @param {number} roughness
     */
    set_clearcoat_roughness(roughness) {
        wasm.meshphysicalmaterial_set_clearcoat_roughness(this.__wbg_ptr_MeshPhysicalMaterial, roughness);
    }
    /**
     * Sets the colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_color(color) {
        wasm.meshphysicalmaterial_set_color(this.__wbg_ptr_MeshPhysicalMaterial, color);
    }
    /**
     * Sets the emissive colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_emissive(color) {
        wasm.meshphysicalmaterial_set_emissive(this.__wbg_ptr_MeshPhysicalMaterial, color);
    }
    /**
     * Sets the emissive intensity.
     * @param {number} intensity
     */
    set_emissive_intensity(intensity) {
        wasm.meshphysicalmaterial_set_emissive_intensity(this.__wbg_ptr_MeshPhysicalMaterial, intensity);
    }
    /**
     * Sets the index of refraction.
     * @param {number} ior
     */
    set_ior(ior) {
        wasm.meshphysicalmaterial_set_ior(this.__wbg_ptr_MeshPhysicalMaterial, ior);
    }
    /**
     * Sets metalness in `[0, 1]`.
     * @param {number} metalness
     */
    set_metalness(metalness) {
        wasm.meshphysicalmaterial_set_metalness(this.__wbg_ptr_MeshPhysicalMaterial, metalness);
    }
    /**
     * Sets roughness in `[0, 1]`.
     * @param {number} roughness
     */
    set_roughness(roughness) {
        wasm.meshphysicalmaterial_set_roughness(this.__wbg_ptr_MeshPhysicalMaterial, roughness);
    }
    /**
     * Sets the sheen intensity in `[0, 1]`.
     * @param {number} sheen
     */
    set_sheen(sheen) {
        wasm.meshphysicalmaterial_set_sheen(this.__wbg_ptr_MeshPhysicalMaterial, sheen);
    }
    /**
     * Sets the volume thickness for transmission.
     * @param {number} thickness
     */
    set_thickness(thickness) {
        wasm.meshphysicalmaterial_set_thickness(this.__wbg_ptr_MeshPhysicalMaterial, thickness);
    }
    /**
     * Sets optical transmission in `[0, 1]` (glass).
     * @param {number} transmission
     */
    set_transmission(transmission) {
        wasm.meshphysicalmaterial_set_transmission(this.__wbg_ptr_MeshPhysicalMaterial, transmission);
    }
}
if (Symbol.dispose) MeshPhysicalMaterial.prototype[Symbol.dispose] = MeshPhysicalMaterial.prototype.free;

/**
 * A standard PBR material (extends [`Material`]).
 */
export class MeshStandardMaterial extends Material {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_MeshStandardMaterial = 0;
        const __anc_Material = this.__wbg_ptr_Material;
        this.__wbg_ptr_Material = 0;
        if (__anc_Material !== 0) wasm.__wbg_material_free(__anc_Material >>> 0, 1);
        MeshStandardMaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_MeshStandardMaterial) { throw new TypeError('MeshStandardMaterial: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_meshstandardmaterial_free(ptr, 0);
    }
    /**
     * Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
     * @param {number} color
     * @param {number} roughness
     * @param {number} metalness
     */
    constructor(color, roughness, metalness) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.meshstandardmaterial_new(color, roughness, metalness);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_MeshStandardMaterial = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_meshstandardmaterial_to_material(ret >>> 0) >>> 0;
        this.__wbg_ptr_Material = __wbg_anc_0;
        MeshStandardMaterialFinalization.register(this, { __wbg_ptr_MeshStandardMaterial: ret >>> 0, __wbg_ptr_Material: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_color(color) {
        wasm.meshstandardmaterial_set_color(this.__wbg_ptr_MeshStandardMaterial, color);
    }
    /**
     * Sets the emissive colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_emissive(color) {
        wasm.meshstandardmaterial_set_emissive(this.__wbg_ptr_MeshStandardMaterial, color);
    }
    /**
     * Sets the emissive intensity.
     * @param {number} intensity
     */
    set_emissive_intensity(intensity) {
        wasm.meshstandardmaterial_set_emissive_intensity(this.__wbg_ptr_MeshStandardMaterial, intensity);
    }
    /**
     * Sets metalness in `[0, 1]`.
     * @param {number} metalness
     */
    set_metalness(metalness) {
        wasm.meshstandardmaterial_set_metalness(this.__wbg_ptr_MeshStandardMaterial, metalness);
    }
    /**
     * Sets roughness in `[0, 1]`.
     * @param {number} roughness
     */
    set_roughness(roughness) {
        wasm.meshstandardmaterial_set_roughness(this.__wbg_ptr_MeshStandardMaterial, roughness);
    }
}
if (Symbol.dispose) MeshStandardMaterial.prototype[Symbol.dispose] = MeshStandardMaterial.prototype.free;

/**
 * A plain scene-graph node (Three.js `Object3D`).
 *
 * The transform / hierarchy surface is shared with [`Group`] (which extends
 * this class). Children that are not `Object3D`s (meshes, cameras, lights) are
 * added with the typed `addMesh` / `addCamera` / `addLight` methods.
 */
export class Object3D {
    static __wrap(ptr) {
        const obj = Object.create(Object3D.prototype);
        obj.__wbg_ptr = ptr;
        obj.__wbg_ptr_Object3D = ptr;

        Object3DFinalization.register(obj, { __wbg_ptr_Object3D: obj.__wbg_ptr_Object3D }, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_Object3D = 0;
        Object3DFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_Object3D) { throw new TypeError('Object3D: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_object3d_free(ptr, 0);
    }
    /**
     * Adds `child` (an `Object3D` or `Group`) as a child of this node.
     * @param {Object3D} child
     */
    add(child) {
        _assertClass(child, Object3D);
        const ret = wasm.object3d_add(this.__wbg_ptr_Object3D, child.__wbg_ptr_Object3D);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Adds a [`crate::PerspectiveCamera`] as a child of this node.
     * @param {PerspectiveCamera} child
     */
    add_camera(child) {
        _assertClass(child, PerspectiveCamera);
        const ret = wasm.object3d_add_camera(this.__wbg_ptr_Object3D, child.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Adds an [`crate::InstancedMesh`] as a child of this node.
     * @param {InstancedMesh} child
     */
    add_instanced_mesh(child) {
        _assertClass(child, InstancedMesh);
        const ret = wasm.object3d_add_instanced_mesh(this.__wbg_ptr_Object3D, child.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Adds a [`crate::Light`] (any light kind) as a child of this node.
     * @param {Light} child
     */
    add_light(child) {
        _assertClass(child, Light);
        const ret = wasm.object3d_add_light(this.__wbg_ptr_Object3D, child.__wbg_ptr_Light);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Adds a [`crate::Mesh`] as a child of this node.
     * @param {Mesh} child
     */
    add_mesh(child) {
        _assertClass(child, Mesh);
        const ret = wasm.object3d_add_mesh(this.__wbg_ptr_Object3D, child.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Returns the number of children.
     * @returns {number}
     */
    child_count() {
        const ret = wasm.object3d_child_count(this.__wbg_ptr_Object3D);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Frees the node's arena slot. A second call is a safe no-op.
     */
    dispose() {
        wasm.object3d_dispose(this.__wbg_ptr_Object3D);
    }
    /**
     * Points the node at `(x, y, z)` in world space.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    look_at(x, y, z) {
        wasm.object3d_look_at(this.__wbg_ptr_Object3D, x, y, z);
    }
    /**
     * Returns the node name.
     * @returns {string}
     */
    name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.object3d_name(this.__wbg_ptr_Object3D);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Creates an unattached node; add it with `scene.addObject(node)`.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.object3d_new();
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_Object3D = ret >>> 0;
        Object3DFinalization.register(this, { __wbg_ptr_Object3D: ret >>> 0 }, this);
        return this;
    }
    /**
     * Removes this node from its parent (the subtree stays intact).
     */
    remove() {
        wasm.object3d_remove(this.__wbg_ptr_Object3D);
    }
    /**
     * Sets the node name (usable with `scene.getObjectByName`).
     * @param {string} name
     */
    set_name(name) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.object3d_set_name(this.__wbg_ptr_Object3D, ptr0, len0);
    }
    /**
     * Sets the local position.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_position(x, y, z) {
        wasm.object3d_set_position(this.__wbg_ptr_Object3D, x, y, z);
    }
    /**
     * Sets the local Euler rotation (radians, XYZ order).
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_rotation(x, y, z) {
        wasm.object3d_set_rotation(this.__wbg_ptr_Object3D, x, y, z);
    }
    /**
     * Sets a non-uniform local scale.
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_scale(x, y, z) {
        wasm.object3d_set_scale(this.__wbg_ptr_Object3D, x, y, z);
    }
    /**
     * Sets a uniform local scale.
     * @param {number} s
     */
    set_scale_uniform(s) {
        wasm.object3d_set_scale_uniform(this.__wbg_ptr_Object3D, s);
    }
    /**
     * Sets visibility.
     * @param {boolean} visible
     */
    set_visible(visible) {
        wasm.object3d_set_visible(this.__wbg_ptr_Object3D, visible);
    }
    /**
     * Visits this node and every descendant depth-first, calling `callback`
     * with an `Object3D` view of each node (Three.js `traverse`).
     * @param {Function} callback
     */
    traverse(callback) {
        const ret = wasm.object3d_traverse(this.__wbg_ptr_Object3D, callback);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Returns `true` when the node is visible.
     * @returns {boolean}
     */
    visible() {
        const ret = wasm.object3d_visible(this.__wbg_ptr_Object3D);
        return ret !== 0;
    }
    /**
     * Returns the world position as `[x, y, z]`.
     * @returns {Float32Array}
     */
    world_position() {
        const ret = wasm.object3d_world_position(this.__wbg_ptr_Object3D);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) Object3D.prototype[Symbol.dispose] = Object3D.prototype.free;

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
        if (arguments[0] === __wbgSuperSkip) return;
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
 * An output pass (Three.js `OutputPass`): tone mapping + colour-space
 * conversion, usually the last pass in the chain.
 */
export class OutputPass {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        OutputPassFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_outputpass_free(ptr, 0);
    }
    /**
     * Frees the pass.
     */
    dispose() {
        wasm.outputpass_dispose(this.__wbg_ptr);
    }
    /**
     * Creates an output pass (no tone mapping, sRGB output, exposure 1).
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.outputpass_new();
        this.__wbg_ptr = ret;
        OutputPassFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the tone-mapping exposure multiplier.
     * @param {number} exposure
     */
    set_exposure(exposure) {
        wasm.outputpass_set_exposure(this.__wbg_ptr, exposure);
    }
    /**
     * Sets the output colour space (`true` = sRGB, `false` = linear).
     * @param {boolean} srgb
     */
    set_output_color_space(srgb) {
        wasm.outputpass_set_output_color_space(this.__wbg_ptr, srgb);
    }
    /**
     * Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
     * `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
     * @param {number} mode
     */
    set_tone_mapping(mode) {
        wasm.outputpass_set_tone_mapping(this.__wbg_ptr, mode);
    }
}
if (Symbol.dispose) OutputPass.prototype[Symbol.dispose] = OutputPass.prototype.free;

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
     * Frees the camera's arena slot. A second call is a safe no-op.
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
        if (arguments[0] === __wbgSuperSkip) return;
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
 * A plane geometry facing +Z (extends [`BufferGeometry`]).
 */
export class PlaneGeometry extends BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_PlaneGeometry = 0;
        const __anc_BufferGeometry = this.__wbg_ptr_BufferGeometry;
        this.__wbg_ptr_BufferGeometry = 0;
        if (__anc_BufferGeometry !== 0) wasm.__wbg_buffergeometry_free(__anc_BufferGeometry >>> 0, 1);
        PlaneGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_PlaneGeometry) { throw new TypeError('PlaneGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_planegeometry_free(ptr, 0);
    }
    /**
     * Creates a plane geometry (width, height, width/height segments).
     *
     * Segment counts default to `1` (Three.js parity).
     * @param {number} width
     * @param {number} height
     * @param {number | null} [width_segments]
     * @param {number | null} [height_segments]
     */
    constructor(width, height, width_segments, height_segments) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.planegeometry_new(width, height, isLikeNone(width_segments) ? Number.MAX_SAFE_INTEGER : (width_segments) >>> 0, isLikeNone(height_segments) ? Number.MAX_SAFE_INTEGER : (height_segments) >>> 0);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_PlaneGeometry = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_planegeometry_to_buffergeometry(ret >>> 0) >>> 0;
        this.__wbg_ptr_BufferGeometry = __wbg_anc_0;
        PlaneGeometryFinalization.register(this, { __wbg_ptr_PlaneGeometry: ret >>> 0, __wbg_ptr_BufferGeometry: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) PlaneGeometry.prototype[Symbol.dispose] = PlaneGeometry.prototype.free;

/**
 * A point light (radiates in all directions from a position).
 */
export class PointLight extends Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_PointLight = 0;
        const __anc_Light = this.__wbg_ptr_Light;
        this.__wbg_ptr_Light = 0;
        if (__anc_Light !== 0) wasm.__wbg_light_free(__anc_Light >>> 0, 1);
        PointLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_PointLight) { throw new TypeError('PointLight: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_pointlight_free(ptr, 0);
    }
    /**
     * Creates a point light (`color` is `0xRRGGBB`, intensity ~1).
     * @param {number} color
     * @param {number} intensity
     * @param {number} distance
     * @param {number} decay
     */
    constructor(color, intensity, distance, decay) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.pointlight_new(color, intensity, distance, decay);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_PointLight = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_pointlight_to_light(ret >>> 0) >>> 0;
        this.__wbg_ptr_Light = __wbg_anc_0;
        PointLightFinalization.register(this, { __wbg_ptr_PointLight: ret >>> 0, __wbg_ptr_Light: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the decay exponent.
     * @param {number} decay
     */
    set_decay(decay) {
        wasm.pointlight_set_decay(this.__wbg_ptr_PointLight, decay);
    }
    /**
     * Sets the distance falloff (0 = no cutoff).
     * @param {number} distance
     */
    set_distance(distance) {
        wasm.pointlight_set_distance(this.__wbg_ptr_PointLight, distance);
    }
}
if (Symbol.dispose) PointLight.prototype[Symbol.dispose] = PointLight.prototype.free;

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
     *
     * Returns a `JsValue` error for oversized `Float32Array` inputs instead of
     * panicking WASM memory.
     * @param {Float32Array} origins
     * @param {Float32Array} dirs
     * @returns {Float32Array}
     */
    intersect_batch(origins, dirs) {
        const ret = wasm.raycaster_intersect_batch(this.__wbg_ptr, origins, dirs);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Single-ray convenience: returns the nearest hit distance or `-1`.
     * @param {Float32Array} origin
     * @param {Float32Array} dir
     * @returns {number}
     */
    intersect_ray(origin, dir) {
        const ret = wasm.raycaster_intersect_ray(this.__wbg_ptr, origin, dir);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0];
    }
    /**
     * Creates a raycaster for `scene`.
     * @param {Scene} scene
     */
    constructor(scene) {
        if (arguments[0] === __wbgSuperSkip) return;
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
     * Adds a [`Mesh`] (or [`InstancedMesh`]) to the scene.
     * @param {Mesh} mesh
     */
    add(mesh) {
        _assertClass(mesh, Mesh);
        wasm.scene_add(this.__wbg_ptr, mesh.__wbg_ptr);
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
     * Adds a [`Group`] node to the scene root.
     * @param {Group} group
     */
    add_group(group) {
        _assertClass(group, Group);
        wasm.scene_add_group(this.__wbg_ptr, group.__wbg_ptr_Group);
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
     * Adds a [`Light`] (any light kind) to the scene.
     * @param {Light} light
     */
    add_light(light) {
        _assertClass(light, Light);
        wasm.scene_add_light(this.__wbg_ptr, light.__wbg_ptr_Light);
    }
    /**
     * Adds an [`Object3D`] node to the scene root.
     * @param {Object3D} object
     */
    add_object(object) {
        _assertClass(object, Object3D);
        wasm.scene_add_object(this.__wbg_ptr, object.__wbg_ptr_Object3D);
    }
    /**
     * Adds a [`Texture`] to the scene's texture arena so materials can bind it.
     * @param {Texture} texture
     */
    add_texture(texture) {
        _assertClass(texture, Texture);
        const ret = wasm.scene_add_texture(this.__wbg_ptr, texture.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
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
     * Creates and attaches an empty [`Group`] (convenience).
     * @returns {Group}
     */
    create_group() {
        const ret = wasm.scene_create_group(this.__wbg_ptr);
        return Group.__wrap(ret);
    }
    /**
     * Frees the whole scene graph (all arena slots) and invalidates wrappers.
     */
    dispose() {
        wasm.scene_dispose(this.__wbg_ptr);
    }
    /**
     * Returns the first object in the scene whose name matches
     * (`getObjectByName`), or `null`.
     * @param {string} name
     * @returns {Object3D | undefined}
     */
    get_object_by_name(name) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.scene_get_object_by_name(this.__wbg_ptr, ptr0, len0);
        return ret === 0 ? undefined : Object3D.__wrap(ret);
    }
    /**
     * Number of live meshes currently in the scene.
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
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.scene_new();
        this.__wbg_ptr = ret;
        SceneFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Number of objects currently in the scene graph.
     * @returns {number}
     */
    object_count() {
        const ret = wasm.scene_object_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Sets the background colour (`0xRRGGBB`).
     * @param {number} hex
     */
    set_background(hex) {
        wasm.scene_set_background(this.__wbg_ptr, hex);
    }
    /**
     * Sets linear fog (`color` is `0xRRGGBB`, near/far distances).
     * @param {number} hex
     * @param {number} near
     * @param {number} far
     */
    set_fog(hex, near, far) {
        wasm.scene_set_fog(this.__wbg_ptr, hex, near, far);
    }
    /**
     * Visits every object in the scene depth-first, calling `callback` with an
     * `Object3D` view of each node.
     * @param {Function} callback
     */
    traverse(callback) {
        const ret = wasm.scene_traverse(this.__wbg_ptr, callback);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) Scene.prototype[Symbol.dispose] = Scene.prototype.free;

/**
 * A custom-shader material (extends [`Material`], Three.js `ShaderMaterial`).
 *
 * Shaders are **WGSL** source strings (the engine has no GLSL frontend);
 * `projectionMatrix` / `modelViewMatrix` are prepended automatically.
 */
export class ShaderMaterial extends Material {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_ShaderMaterial = 0;
        const __anc_Material = this.__wbg_ptr_Material;
        this.__wbg_ptr_Material = 0;
        if (__anc_Material !== 0) wasm.__wbg_material_free(__anc_Material >>> 0, 1);
        ShaderMaterialFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_ShaderMaterial) { throw new TypeError('ShaderMaterial: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_shadermaterial_free(ptr, 0);
    }
    /**
     * Creates a shader material from WGSL vertex + fragment sources.
     * @param {string} vertex_shader
     * @param {string} fragment_shader
     */
    constructor(vertex_shader, fragment_shader) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(vertex_shader, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(fragment_shader, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.shadermaterial_new(ptr0, len0, ptr1, len1);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_ShaderMaterial = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_shadermaterial_to_material(ret >>> 0) >>> 0;
        this.__wbg_ptr_Material = __wbg_anc_0;
        ShaderMaterialFinalization.register(this, { __wbg_ptr_ShaderMaterial: ret >>> 0, __wbg_ptr_Material: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Adds (or replaces) a `#define` directive.
     * @param {string} name
     * @param {string} value
     */
    set_define(name, value) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(value, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.shadermaterial_set_define(this.__wbg_ptr_ShaderMaterial, ptr0, len0, ptr1, len1);
    }
    /**
     * Replaces the fragment shader source.
     * @param {string} source
     */
    set_fragment_shader(source) {
        const ptr0 = passStringToWasm0(source, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_fragment_shader(this.__wbg_ptr_ShaderMaterial, ptr0, len0);
    }
    /**
     * Sets a `bool` uniform.
     * @param {string} name
     * @param {boolean} value
     */
    set_uniform_bool(name, value) {
        const val2 = +value;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_bool(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2);
    }
    /**
     * Sets a colour uniform (`0xRRGGBB`).
     * @param {string} name
     * @param {number} color
     */
    set_uniform_color(name, color) {
        const val2 = +color;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_color(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2);
    }
    /**
     * Sets a `float` uniform (creating it when absent).
     * @param {string} name
     * @param {number} value
     */
    set_uniform_float(name, value) {
        const val2 = +value;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_float(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2);
    }
    /**
     * Sets an `int` uniform.
     * @param {string} name
     * @param {number} value
     */
    set_uniform_int(name, value) {
        const val2 = +value;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_int(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2);
    }
    /**
     * Sets a `mat4` uniform from 16 column-major floats.
     * @param {string} name
     * @param {Float32Array} data
     */
    set_uniform_mat4(name, data) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.shadermaterial_set_uniform_mat4(this.__wbg_ptr_ShaderMaterial, ptr0, len0, data);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets a `vec3` uniform.
     * @param {string} name
     * @param {number} x
     * @param {number} y
     * @param {number} z
     */
    set_uniform_vec3(name, x, y, z) {
        const val2 = +x;
        const val3 = +y;
        const val4 = +z;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_vec3(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2, val3, val4);
    }
    /**
     * Sets a `vec4` uniform.
     * @param {string} name
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {number} w
     */
    set_uniform_vec4(name, x, y, z, w) {
        const val2 = +x;
        const val3 = +y;
        const val4 = +z;
        const val5 = +w;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_uniform_vec4(this.__wbg_ptr_ShaderMaterial, ptr0, len0, val2, val3, val4, val5);
    }
    /**
     * Replaces the vertex shader source.
     * @param {string} source
     */
    set_vertex_shader(source) {
        const ptr0 = passStringToWasm0(source, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.shadermaterial_set_vertex_shader(this.__wbg_ptr_ShaderMaterial, ptr0, len0);
    }
}
if (Symbol.dispose) ShaderMaterial.prototype[Symbol.dispose] = ShaderMaterial.prototype.free;

/**
 * A sphere geometry (extends [`BufferGeometry`]).
 */
export class SphereGeometry extends BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_SphereGeometry = 0;
        const __anc_BufferGeometry = this.__wbg_ptr_BufferGeometry;
        this.__wbg_ptr_BufferGeometry = 0;
        if (__anc_BufferGeometry !== 0) wasm.__wbg_buffergeometry_free(__anc_BufferGeometry >>> 0, 1);
        SphereGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_SphereGeometry) { throw new TypeError('SphereGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_spheregeometry_free(ptr, 0);
    }
    /**
     * Creates a sphere geometry (radius, width/height segments).
     * @param {number} radius
     * @param {number} width_segments
     * @param {number} height_segments
     */
    constructor(radius, width_segments, height_segments) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.spheregeometry_new(radius, width_segments, height_segments);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_SphereGeometry = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_spheregeometry_to_buffergeometry(ret >>> 0) >>> 0;
        this.__wbg_ptr_BufferGeometry = __wbg_anc_0;
        SphereGeometryFinalization.register(this, { __wbg_ptr_SphereGeometry: ret >>> 0, __wbg_ptr_BufferGeometry: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) SphereGeometry.prototype[Symbol.dispose] = SphereGeometry.prototype.free;

/**
 * A spotlight (a directional cone from a position).
 */
export class SpotLight extends Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_SpotLight = 0;
        const __anc_Light = this.__wbg_ptr_Light;
        this.__wbg_ptr_Light = 0;
        if (__anc_Light !== 0) wasm.__wbg_light_free(__anc_Light >>> 0, 1);
        SpotLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_SpotLight) { throw new TypeError('SpotLight: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_spotlight_free(ptr, 0);
    }
    /**
     * Creates a spotlight (`color` is `0xRRGGBB`, intensity ~1,
     * `angle` in radians, `penumbra` in `[0, 1]`).
     * @param {number} color
     * @param {number} intensity
     * @param {number} angle
     * @param {number} penumbra
     * @param {number} distance
     * @param {number} decay
     */
    constructor(color, intensity, angle, penumbra, distance, decay) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.spotlight_new(color, intensity, angle, penumbra, distance, decay);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_SpotLight = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_spotlight_to_light(ret >>> 0) >>> 0;
        this.__wbg_ptr_Light = __wbg_anc_0;
        SpotLightFinalization.register(this, { __wbg_ptr_SpotLight: ret >>> 0, __wbg_ptr_Light: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the cone half-angle in radians.
     * @param {number} angle
     */
    set_angle(angle) {
        wasm.spotlight_set_angle(this.__wbg_ptr_SpotLight, angle);
    }
    /**
     * Sets the decay exponent.
     * @param {number} decay
     */
    set_decay(decay) {
        wasm.spotlight_set_decay(this.__wbg_ptr_SpotLight, decay);
    }
    /**
     * Sets the distance falloff (0 = no cutoff).
     * @param {number} distance
     */
    set_distance(distance) {
        wasm.spotlight_set_distance(this.__wbg_ptr_SpotLight, distance);
    }
    /**
     * Sets the edge softness in `[0, 1]`.
     * @param {number} penumbra
     */
    set_penumbra(penumbra) {
        wasm.spotlight_set_penumbra(this.__wbg_ptr_SpotLight, penumbra);
    }
}
if (Symbol.dispose) SpotLight.prototype[Symbol.dispose] = SpotLight.prototype.free;

/**
 * A GPU texture resource. Add it to a scene with `scene.addTexture(texture)`
 * before binding it to a material.
 */
export class Texture {
    static __wrap(ptr) {
        const obj = Object.create(Texture.prototype);
        obj.__wbg_ptr = ptr;
        TextureFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TextureFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_texture_free(ptr, 0);
    }
    /**
     * Frees the texture (and detaches it from its scene).
     */
    dispose() {
        wasm.texture_dispose(this.__wbg_ptr);
    }
    /**
     * Returns the texture name.
     * @returns {string}
     */
    name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.texture_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Creates an empty texture (no pixel data).
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.texture_new();
        this.__wbg_ptr = ret;
        TextureFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Marks the texture as sRGB (colour maps) or linear (data maps).
     * @param {boolean} srgb
     */
    set_color_space(srgb) {
        wasm.texture_set_color_space(this.__wbg_ptr, srgb);
    }
    /**
     * Sets the vertical flip flag.
     * @param {boolean} flip
     */
    set_flip_y(flip) {
        wasm.texture_set_flip_y(this.__wbg_ptr, flip);
    }
    /**
     * Sets the texture name.
     * @param {string} name
     */
    set_name(name) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.texture_set_name(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * Flags the texture for re-upload (call after mutating pixel data).
     */
    set_needs_update() {
        wasm.texture_set_needs_update(this.__wbg_ptr);
    }
    /**
     * Sets the UV offset.
     * @param {number} x
     * @param {number} y
     */
    set_offset(x, y) {
        wasm.texture_set_offset(this.__wbg_ptr, x, y);
    }
    /**
     * Sets the repeat factors.
     * @param {number} x
     * @param {number} y
     */
    set_repeat(x, y) {
        wasm.texture_set_repeat(this.__wbg_ptr, x, y);
    }
    /**
     * Sets the UV rotation in radians.
     * @param {number} angle
     */
    set_rotation(angle) {
        wasm.texture_set_rotation(this.__wbg_ptr, angle);
    }
    /**
     * Sets clamp-to-edge wrapping on both axes.
     */
    set_wrap_clamp() {
        wasm.texture_set_wrap_clamp(this.__wbg_ptr);
    }
    /**
     * Sets repeat wrapping on both axes.
     */
    set_wrap_repeat() {
        wasm.texture_set_wrap_repeat(this.__wbg_ptr);
    }
}
if (Symbol.dispose) Texture.prototype[Symbol.dispose] = Texture.prototype.free;

/**
 * Loads image bytes / URLs into [`Texture`] resources (Three.js `TextureLoader`).
 */
export class TextureLoader {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TextureLoaderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_textureloader_free(ptr, 0);
    }
    /**
     * Frees the loader.
     */
    dispose() {
        wasm.textureloader_dispose(this.__wbg_ptr);
    }
    /**
     * Decodes image bytes (PNG / JPEG / ...) into a texture.
     * @param {Uint8Array | number[]} data
     * @returns {Texture}
     */
    load_from_bytes(data) {
        const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.textureloader_load_from_bytes(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Texture.__wrap(ret[0]);
    }
    /**
     * Fetches `url` and decodes it into a texture (async).
     * @param {string} url
     * @returns {Promise<Texture>}
     */
    load_from_url(url) {
        const ptr0 = passStringToWasm0(url, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.textureloader_load_from_url(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Creates a texture loader.
     */
    constructor() {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.textureloader_new();
        this.__wbg_ptr = ret;
        TextureLoaderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) TextureLoader.prototype[Symbol.dispose] = TextureLoader.prototype.free;

/**
 * A torus geometry (extends [`BufferGeometry`]).
 */
export class TorusGeometry extends BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_TorusGeometry = 0;
        const __anc_BufferGeometry = this.__wbg_ptr_BufferGeometry;
        this.__wbg_ptr_BufferGeometry = 0;
        if (__anc_BufferGeometry !== 0) wasm.__wbg_buffergeometry_free(__anc_BufferGeometry >>> 0, 1);
        TorusGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_TorusGeometry) { throw new TypeError('TorusGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_torusgeometry_free(ptr, 0);
    }
    /**
     * Creates a torus (radius, tube, radialSegments, tubularSegments, arc).
     *
     * Every argument is optional (Three.js defaults: 1, 0.4, 12, 48, 2π).
     * @param {number | null} [radius]
     * @param {number | null} [tube]
     * @param {number | null} [radial_segments]
     * @param {number | null} [tubular_segments]
     * @param {number | null} [arc]
     */
    constructor(radius, tube, radial_segments, tubular_segments, arc) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.torusgeometry_new(isLikeNone(radius) ? Number.MAX_SAFE_INTEGER : Math.fround(radius), isLikeNone(tube) ? Number.MAX_SAFE_INTEGER : Math.fround(tube), isLikeNone(radial_segments) ? Number.MAX_SAFE_INTEGER : (radial_segments) >>> 0, isLikeNone(tubular_segments) ? Number.MAX_SAFE_INTEGER : (tubular_segments) >>> 0, isLikeNone(arc) ? Number.MAX_SAFE_INTEGER : Math.fround(arc));
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_TorusGeometry = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_torusgeometry_to_buffergeometry(ret >>> 0) >>> 0;
        this.__wbg_ptr_BufferGeometry = __wbg_anc_0;
        TorusGeometryFinalization.register(this, { __wbg_ptr_TorusGeometry: ret >>> 0, __wbg_ptr_BufferGeometry: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) TorusGeometry.prototype[Symbol.dispose] = TorusGeometry.prototype.free;

/**
 * A bloom pass (Three.js `UnrealBloomPass`). Add it to an
 * [`EffectComposer`] with `composer.addPass(pass)` or use
 * `composer.addBloomPass(...)`.
 */
export class UnrealBloomPass {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        UnrealBloomPassFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_unrealbloompass_free(ptr, 0);
    }
    /**
     * Frees the pass.
     */
    dispose() {
        wasm.unrealbloompass_dispose(this.__wbg_ptr);
    }
    /**
     * Creates a bloom pass (`strength` ~1, `radius` in `[0, 1]`,
     * `threshold` is the luminance cutoff).
     * @param {number} strength
     * @param {number} radius
     * @param {number} threshold
     */
    constructor(strength, radius, threshold) {
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.unrealbloompass_new(strength, radius, threshold);
        this.__wbg_ptr = ret;
        UnrealBloomPassFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Sets the bloom radius in `[0, 1]`.
     * @param {number} radius
     */
    set_radius(radius) {
        wasm.unrealbloompass_set_radius(this.__wbg_ptr, radius);
    }
    /**
     * Sets the bloom strength.
     * @param {number} strength
     */
    set_strength(strength) {
        wasm.unrealbloompass_set_strength(this.__wbg_ptr, strength);
    }
    /**
     * Sets the luminance threshold.
     * @param {number} threshold
     */
    set_threshold(threshold) {
        wasm.unrealbloompass_set_threshold(this.__wbg_ptr, threshold);
    }
}
if (Symbol.dispose) UnrealBloomPass.prototype[Symbol.dispose] = UnrealBloomPass.prototype.free;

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
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.webgpurenderer_new();
        this.__wbg_ptr = ret;
        WebGPURendererFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Presents the current offscreen render target to the canvas (pair with
     * `composer.render(delta)` for manual post-processing loops).
     */
    present() {
        const ret = wasm.webgpurenderer_present(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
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
     * Renders `scene` through `composer` (post-processing) and presents the
     * composed frame to the canvas.
     * @param {Scene} scene
     * @param {PerspectiveCamera} camera
     * @param {EffectComposer} composer
     * @param {number} delta
     */
    render_composed(scene, camera, composer, delta) {
        _assertClass(scene, Scene);
        _assertClass(camera, PerspectiveCamera);
        _assertClass(composer, EffectComposer);
        const ret = wasm.webgpurenderer_render_composed(this.__wbg_ptr, scene.__wbg_ptr, camera.__wbg_ptr, composer.__wbg_ptr, delta);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Sets the clear colour (`0xRRGGBB`) and alpha.
     * @param {number} hex
     * @param {number} alpha
     */
    set_clear_color(hex, alpha) {
        wasm.webgpurenderer_set_clear_color(this.__wbg_ptr, hex, alpha);
    }
    /**
     * Sets the output colour space (`true` = sRGB, `false` = linear).
     * @param {boolean} srgb
     */
    set_output_color_space(srgb) {
        wasm.webgpurenderer_set_output_color_space(this.__wbg_ptr, srgb);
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
     * Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
     * `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
     * @param {number} mode
     */
    set_tone_mapping(mode) {
        wasm.webgpurenderer_set_tone_mapping(this.__wbg_ptr, mode);
    }
    /**
     * Sets the tone-mapping exposure multiplier.
     * @param {number} exposure
     */
    set_tone_mapping_exposure(exposure) {
        wasm.webgpurenderer_set_tone_mapping_exposure(this.__wbg_ptr, exposure);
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

/**
 * An ambient light (uniform, unlit fill).
 */
export class AmbientLight extends Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_AmbientLight = 0;
        const __anc_Light = this.__wbg_ptr_Light;
        this.__wbg_ptr_Light = 0;
        if (__anc_Light !== 0) wasm.__wbg_light_free(__anc_Light >>> 0, 1);
        AmbientLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_AmbientLight) { throw new TypeError('AmbientLight: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_ambientlight_free(ptr, 0);
    }
    /**
     * Creates an ambient light (`color` is `0xRRGGBB`, intensity ~1).
     * @param {number} color
     * @param {number} intensity
     */
    constructor(color, intensity) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.ambientlight_new(color, intensity);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_AmbientLight = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_ambientlight_to_light(ret >>> 0) >>> 0;
        this.__wbg_ptr_Light = __wbg_anc_0;
        AmbientLightFinalization.register(this, { __wbg_ptr_AmbientLight: ret >>> 0, __wbg_ptr_Light: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) AmbientLight.prototype[Symbol.dispose] = AmbientLight.prototype.free;

/**
 * A box geometry (extends [`BufferGeometry`]).
 */
export class BoxGeometry extends BufferGeometry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_BoxGeometry = 0;
        const __anc_BufferGeometry = this.__wbg_ptr_BufferGeometry;
        this.__wbg_ptr_BufferGeometry = 0;
        if (__anc_BufferGeometry !== 0) wasm.__wbg_buffergeometry_free(__anc_BufferGeometry >>> 0, 1);
        BoxGeometryFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_BoxGeometry) { throw new TypeError('BoxGeometry: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_boxgeometry_free(ptr, 0);
    }
    /**
     * Creates a box geometry (width, height, depth).
     * @param {number} width
     * @param {number} height
     * @param {number} depth
     */
    constructor(width, height, depth) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.boxgeometry_new(width, height, depth);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_BoxGeometry = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_boxgeometry_to_buffergeometry(ret >>> 0) >>> 0;
        this.__wbg_ptr_BufferGeometry = __wbg_anc_0;
        BoxGeometryFinalization.register(this, { __wbg_ptr_BoxGeometry: ret >>> 0, __wbg_ptr_BufferGeometry: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) BoxGeometry.prototype[Symbol.dispose] = BoxGeometry.prototype.free;

/**
 * A directional light (parallel rays from a direction).
 */
export class DirectionalLight extends Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_DirectionalLight = 0;
        const __anc_Light = this.__wbg_ptr_Light;
        this.__wbg_ptr_Light = 0;
        if (__anc_Light !== 0) wasm.__wbg_light_free(__anc_Light >>> 0, 1);
        DirectionalLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_DirectionalLight) { throw new TypeError('DirectionalLight: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_directionallight_free(ptr, 0);
    }
    /**
     * Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
     * @param {number} color
     * @param {number} intensity
     */
    constructor(color, intensity) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.directionallight_new(color, intensity);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_DirectionalLight = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_directionallight_to_light(ret >>> 0) >>> 0;
        this.__wbg_ptr_Light = __wbg_anc_0;
        DirectionalLightFinalization.register(this, { __wbg_ptr_DirectionalLight: ret >>> 0, __wbg_ptr_Light: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) DirectionalLight.prototype[Symbol.dispose] = DirectionalLight.prototype.free;

/**
 * A grouping node (Three.js `Group`, extends [`Object3D`]).
 */
export class Group extends Object3D {
    static __wrap(ptr) {
        const obj = Object.create(Group.prototype);
        obj.__wbg_ptr = ptr;
        obj.__wbg_ptr_Group = ptr;
        const __wbg_anc_0 = wasm.__wbg_upcast_group_to_object3d(ptr) >>> 0;
        obj.__wbg_ptr_Object3D = __wbg_anc_0;

        GroupFinalization.register(obj, { __wbg_ptr_Group: obj.__wbg_ptr_Group, __wbg_ptr_Object3D: obj.__wbg_ptr_Object3D }, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_Group = 0;
        const __anc_Object3D = this.__wbg_ptr_Object3D;
        this.__wbg_ptr_Object3D = 0;
        if (__anc_Object3D !== 0) wasm.__wbg_object3d_free(__anc_Object3D >>> 0, 1);
        GroupFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_Group) { throw new TypeError('Group: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_group_free(ptr, 0);
    }
    /**
     * Creates an unattached group; add it with `scene.addGroup(group)`.
     */
    constructor() {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.group_new();
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_Group = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_group_to_object3d(ret >>> 0) >>> 0;
        this.__wbg_ptr_Object3D = __wbg_anc_0;
        GroupFinalization.register(this, { __wbg_ptr_Group: ret >>> 0, __wbg_ptr_Object3D: __wbg_anc_0 }, this);
        return this;
    }
}
if (Symbol.dispose) Group.prototype[Symbol.dispose] = Group.prototype.free;

/**
 * A hemisphere light (sky / ground gradient).
 */
export class HemisphereLight extends Light {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        this.__wbg_ptr_HemisphereLight = 0;
        const __anc_Light = this.__wbg_ptr_Light;
        this.__wbg_ptr_Light = 0;
        if (__anc_Light !== 0) wasm.__wbg_light_free(__anc_Light >>> 0, 1);
        HemisphereLightFinalization.unregister(this);
        return ptr;
    }
    free() {
        if (this.__wbg_ptr !== this.__wbg_ptr_HemisphereLight) { throw new TypeError('HemisphereLight: free cannot be invoked through subclass prototype dispatch'); }
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_hemispherelight_free(ptr, 0);
    }
    /**
     * Creates a hemisphere light (`sky_color` / `ground_color` are `0xRRGGBB`).
     * @param {number} sky_color
     * @param {number} ground_color
     * @param {number} intensity
     */
    constructor(sky_color, ground_color, intensity) {
        super(__wbgSuperSkip);
        if (arguments[0] === __wbgSuperSkip) return;
        const ret = wasm.hemispherelight_new(sky_color, ground_color, intensity);
        this.__wbg_ptr = ret >>> 0;
        this.__wbg_ptr_HemisphereLight = ret >>> 0;
        const __wbg_anc_0 = wasm.__wbg_upcast_hemispherelight_to_light(ret >>> 0) >>> 0;
        this.__wbg_ptr_Light = __wbg_anc_0;
        HemisphereLightFinalization.register(this, { __wbg_ptr_HemisphereLight: ret >>> 0, __wbg_ptr_Light: __wbg_anc_0 }, this);
        return this;
    }
    /**
     * Sets the ground colour (`0xRRGGBB`).
     * @param {number} color
     */
    set_ground_color(color) {
        wasm.hemispherelight_set_ground_color(this.__wbg_ptr_HemisphereLight, color);
    }
}
if (Symbol.dispose) HemisphereLight.prototype[Symbol.dispose] = HemisphereLight.prototype.free;
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_562e9416b3d784fb: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_Window_2eea0e8c11667edf: function(arg0) {
            const ret = arg0.Window;
            return ret;
        },
        __wbg_WorkerGlobalScope_3c7dac1200510f9e: function(arg0) {
            const ret = arg0.WorkerGlobalScope;
            return ret;
        },
        __wbg___wbindgen_boolean_get_7ad5fa40acd34b97: function(arg0) {
            const v = arg0;
            const ret = typeof(v) === 'boolean' ? v : undefined;
            return isLikeNone(ret) ? 0xFFFFFF : ret ? 1 : 0;
        },
        __wbg___wbindgen_debug_string_dc1dadd35b3e7e2d: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_function_4c000aa02c8b9599: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_null_8442f39dfd49072b: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_string_025f5a7e962c86ed: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_is_undefined_d7900680c4b516fa: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_number_get_b43464d9a51bf96f: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'number' ? obj : undefined;
            getDataViewMemory0().setFloat64((arg0 >>> 0) + 8 * 1, isLikeNone(ret) ? 0 : ret, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_string_get_79aced79d7fa0b56: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_a69a1cfc42edeaa0: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg__wbg_cb_unref_9baf4a35d4541521: function(arg0) {
            arg0._wbg_cb_unref();
        },
        __wbg_activeTexture_3e12ac38c611238f: function(arg0, arg1) {
            arg0.activeTexture(arg1 >>> 0);
        },
        __wbg_activeTexture_5a374be44c2d9f31: function(arg0, arg1) {
            arg0.activeTexture(arg1 >>> 0);
        },
        __wbg_addEventListener_a409fe8fd88372b4: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.addEventListener(getStringFromWasm0(arg1, arg2), arg3);
        }, arguments); },
        __wbg_arrayBuffer_426679e2462fec27: function() { return handleError(function (arg0) {
            const ret = arg0.arrayBuffer();
            return ret;
        }, arguments); },
        __wbg_attachShader_1186799d96a9bb74: function(arg0, arg1, arg2) {
            arg0.attachShader(arg1, arg2);
        },
        __wbg_attachShader_d664ca32e5767d3b: function(arg0, arg1, arg2) {
            arg0.attachShader(arg1, arg2);
        },
        __wbg_beginQuery_8a395b848deae06f: function(arg0, arg1, arg2) {
            arg0.beginQuery(arg1 >>> 0, arg2);
        },
        __wbg_beginRenderPass_42a259ff4e5eca67: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.beginRenderPass(arg1);
            return ret;
        }, arguments); },
        __wbg_bindAttribLocation_989577b52f19abe4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.bindAttribLocation(arg1, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        },
        __wbg_bindAttribLocation_d30826adbc8dc624: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.bindAttribLocation(arg1, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        },
        __wbg_bindBufferRange_d5e22eff369bdf7e: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.bindBufferRange(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_bindBuffer_90edd4b70b3a0962: function(arg0, arg1, arg2) {
            arg0.bindBuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindBuffer_b51c82e7fb625d05: function(arg0, arg1, arg2) {
            arg0.bindBuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindFramebuffer_3041681326e55d9b: function(arg0, arg1, arg2) {
            arg0.bindFramebuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindFramebuffer_a274a04c15ec88b2: function(arg0, arg1, arg2) {
            arg0.bindFramebuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindRenderbuffer_0ae30fecba48dc42: function(arg0, arg1, arg2) {
            arg0.bindRenderbuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindRenderbuffer_b193fa52b4f87e25: function(arg0, arg1, arg2) {
            arg0.bindRenderbuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindSampler_3dec363495e5147d: function(arg0, arg1, arg2) {
            arg0.bindSampler(arg1 >>> 0, arg2);
        },
        __wbg_bindTexture_c7bcb67dd6757d30: function(arg0, arg1, arg2) {
            arg0.bindTexture(arg1 >>> 0, arg2);
        },
        __wbg_bindTexture_f25713fc2cf783db: function(arg0, arg1, arg2) {
            arg0.bindTexture(arg1 >>> 0, arg2);
        },
        __wbg_bindVertexArrayOES_f404307c057cff95: function(arg0, arg1) {
            arg0.bindVertexArrayOES(arg1);
        },
        __wbg_bindVertexArray_b2c1ec1266e95520: function(arg0, arg1) {
            arg0.bindVertexArray(arg1);
        },
        __wbg_blendColor_1fd7a385830760fa: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendColor(arg1, arg2, arg3, arg4);
        },
        __wbg_blendColor_c21af7a78f95983e: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendColor(arg1, arg2, arg3, arg4);
        },
        __wbg_blendEquationSeparate_7543cb9818dd5266: function(arg0, arg1, arg2) {
            arg0.blendEquationSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendEquationSeparate_c6919a30a6d9881f: function(arg0, arg1, arg2) {
            arg0.blendEquationSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendEquation_8f47c5d3b14c90f1: function(arg0, arg1) {
            arg0.blendEquation(arg1 >>> 0);
        },
        __wbg_blendEquation_d362ee6a1fe17169: function(arg0, arg1) {
            arg0.blendEquation(arg1 >>> 0);
        },
        __wbg_blendFuncSeparate_1bc13c9068cfd59c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_blendFuncSeparate_da4cba8ac34a2e4d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_blendFunc_02144295b1fefda4: function(arg0, arg1, arg2) {
            arg0.blendFunc(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendFunc_28c8e92fbdf0e4d6: function(arg0, arg1, arg2) {
            arg0.blendFunc(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blitFramebuffer_b47ee13bb7baf658: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.blitFramebuffer(arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0);
        },
        __wbg_bufferData_04df6a08a13c19b4: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_121b5996d610def9: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_41a1053db12c1d33: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_d3972c9f0cecdd7a: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferSubData_0a0189af1c3877e2: function(arg0, arg1, arg2, arg3) {
            arg0.bufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_bufferSubData_446120f4e60a853a: function(arg0, arg1, arg2, arg3) {
            arg0.bufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_call_a3262fb19e5defc3: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_clearBufferfv_33bcb9f88de0c12f: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferfv(arg1 >>> 0, arg2, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_clearBufferiv_efd36b476f4170d9: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferiv(arg1 >>> 0, arg2, getArrayI32FromWasm0(arg3, arg4));
        },
        __wbg_clearBufferuiv_1a50abce58c7f930: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferuiv(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4));
        },
        __wbg_clearDepth_1b173349b5f1ac7b: function(arg0, arg1) {
            arg0.clearDepth(arg1);
        },
        __wbg_clearDepth_2fa1cfc90d898166: function(arg0, arg1) {
            arg0.clearDepth(arg1);
        },
        __wbg_clearStencil_3155de788b2fd066: function(arg0, arg1) {
            arg0.clearStencil(arg1);
        },
        __wbg_clearStencil_46a0d8c5a7730e62: function(arg0, arg1) {
            arg0.clearStencil(arg1);
        },
        __wbg_clear_70a7f7f6fee006c4: function(arg0, arg1) {
            arg0.clear(arg1 >>> 0);
        },
        __wbg_clear_f2750d092fda23e3: function(arg0, arg1) {
            arg0.clear(arg1 >>> 0);
        },
        __wbg_clientHeight_c63071c58c9ad0ca: function(arg0) {
            const ret = arg0.clientHeight;
            return ret;
        },
        __wbg_clientWaitSync_aec19a85584fadf7: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.clientWaitSync(arg1, arg2 >>> 0, arg3 >>> 0);
            return ret;
        },
        __wbg_clientWidth_0b6562f8045cb810: function(arg0) {
            const ret = arg0.clientWidth;
            return ret;
        },
        __wbg_clientX_a6e74fd1a6c6b8f3: function(arg0) {
            const ret = arg0.clientX;
            return ret;
        },
        __wbg_clientY_8a27eba3bc2fbdc5: function(arg0) {
            const ret = arg0.clientY;
            return ret;
        },
        __wbg_colorMask_7d36664c95dfd0d4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.colorMask(arg1 !== 0, arg2 !== 0, arg3 !== 0, arg4 !== 0);
        },
        __wbg_colorMask_8ec83d62884dbc73: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.colorMask(arg1 !== 0, arg2 !== 0, arg3 !== 0, arg4 !== 0);
        },
        __wbg_compileShader_976dc442a67a9c4c: function(arg0, arg1) {
            arg0.compileShader(arg1);
        },
        __wbg_compileShader_b73d1bf649ec5e44: function(arg0, arg1) {
            arg0.compileShader(arg1);
        },
        __wbg_compressedTexSubImage2D_00c2e8e0e0aed47c: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8, arg9);
        },
        __wbg_compressedTexSubImage2D_594e1150a3fa0e78: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8);
        },
        __wbg_compressedTexSubImage2D_680e9b6072f2721a: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8);
        },
        __wbg_compressedTexSubImage3D_2c81a456151c2d34: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.compressedTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10, arg11);
        },
        __wbg_compressedTexSubImage3D_936f486ba534393d: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.compressedTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10);
        },
        __wbg_configure_508f3035b606bb74: function() { return handleError(function (arg0, arg1) {
            arg0.configure(arg1);
        }, arguments); },
        __wbg_copyBufferSubData_10f3eafc08c464f7: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.copyBufferSubData(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_copyTexSubImage2D_9f149fa1bae8b455: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.copyTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8);
        },
        __wbg_copyTexSubImage2D_c55e38bbade354fb: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.copyTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8);
        },
        __wbg_copyTexSubImage3D_1c12abc07cef2db9: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.copyTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9);
        },
        __wbg_copyTextureToTexture_d9e6a01f80a1d38b: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.copyTextureToTexture(arg1, arg2, arg3);
        }, arguments); },
        __wbg_createBindGroupLayout_db62c0c8d59c1362: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBindGroupLayout(arg1);
            return ret;
        }, arguments); },
        __wbg_createBindGroup_e6598a031aa86476: function(arg0, arg1) {
            const ret = arg0.createBindGroup(arg1);
            return ret;
        },
        __wbg_createBuffer_70bad89f58b03535: function(arg0) {
            const ret = arg0.createBuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createBuffer_abdff9466d60b4ee: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBuffer(arg1);
            return ret;
        }, arguments); },
        __wbg_createBuffer_b0577d5a4244f8eb: function(arg0) {
            const ret = arg0.createBuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createCommandEncoder_2bf53c21b5947b1d: function(arg0, arg1) {
            const ret = arg0.createCommandEncoder(arg1);
            return ret;
        },
        __wbg_createFramebuffer_14fda6a4927dde7d: function(arg0) {
            const ret = arg0.createFramebuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createFramebuffer_1cdfccfbb2105ceb: function(arg0) {
            const ret = arg0.createFramebuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createPipelineLayout_cfa06d2b432b7035: function(arg0, arg1) {
            const ret = arg0.createPipelineLayout(arg1);
            return ret;
        },
        __wbg_createProgram_1672d0e11116257d: function(arg0) {
            const ret = arg0.createProgram();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createProgram_88135b6e969c1b6d: function(arg0) {
            const ret = arg0.createProgram();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createQuery_5f9a85e5b7fd6d1a: function(arg0) {
            const ret = arg0.createQuery();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createRenderPipeline_578e922ae509d0c4: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createRenderPipeline(arg1);
            return ret;
        }, arguments); },
        __wbg_createRenderbuffer_04e3fbffb3c7d111: function(arg0) {
            const ret = arg0.createRenderbuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createRenderbuffer_676b4f56f3ee9dcc: function(arg0) {
            const ret = arg0.createRenderbuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createSampler_871e9652b4034ddc: function(arg0) {
            const ret = arg0.createSampler();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createSampler_c47d9e091432ab0a: function(arg0, arg1) {
            const ret = arg0.createSampler(arg1);
            return ret;
        },
        __wbg_createShaderModule_e97d2748d02dfa91: function(arg0, arg1) {
            const ret = arg0.createShaderModule(arg1);
            return ret;
        },
        __wbg_createShader_8b956746c223fbb1: function(arg0, arg1) {
            const ret = arg0.createShader(arg1 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createShader_ccb0c4c8352e4f9d: function(arg0, arg1) {
            const ret = arg0.createShader(arg1 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createTexture_5f030a0cccdc8591: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createTexture(arg1);
            return ret;
        }, arguments); },
        __wbg_createTexture_89f07ff9f5c58541: function(arg0) {
            const ret = arg0.createTexture();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createTexture_a82012211e6722a2: function(arg0) {
            const ret = arg0.createTexture();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createVertexArrayOES_8ddc4cbfc7a0c595: function(arg0) {
            const ret = arg0.createVertexArrayOES();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createVertexArray_36b17e449336b46c: function(arg0) {
            const ret = arg0.createVertexArray();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createView_09e0e676463cecea: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createView(arg1);
            return ret;
        }, arguments); },
        __wbg_cullFace_831da7267b729185: function(arg0, arg1) {
            arg0.cullFace(arg1 >>> 0);
        },
        __wbg_cullFace_b68e4df62b5753d9: function(arg0, arg1) {
            arg0.cullFace(arg1 >>> 0);
        },
        __wbg_deleteBuffer_12ceebebfb8262fd: function(arg0, arg1) {
            arg0.deleteBuffer(arg1);
        },
        __wbg_deleteBuffer_b2f5f688ca6758d6: function(arg0, arg1) {
            arg0.deleteBuffer(arg1);
        },
        __wbg_deleteFramebuffer_3ddf681182ff52d0: function(arg0, arg1) {
            arg0.deleteFramebuffer(arg1);
        },
        __wbg_deleteFramebuffer_5c2a46e60bfdcd25: function(arg0, arg1) {
            arg0.deleteFramebuffer(arg1);
        },
        __wbg_deleteProgram_db72e8a20c2d94e1: function(arg0, arg1) {
            arg0.deleteProgram(arg1);
        },
        __wbg_deleteProgram_e895a0f39208c804: function(arg0, arg1) {
            arg0.deleteProgram(arg1);
        },
        __wbg_deleteQuery_d35181106f6d43a6: function(arg0, arg1) {
            arg0.deleteQuery(arg1);
        },
        __wbg_deleteRenderbuffer_24b6af26ff968995: function(arg0, arg1) {
            arg0.deleteRenderbuffer(arg1);
        },
        __wbg_deleteRenderbuffer_dbe8e2e5fa374c34: function(arg0, arg1) {
            arg0.deleteRenderbuffer(arg1);
        },
        __wbg_deleteSampler_8a65679030b76b1d: function(arg0, arg1) {
            arg0.deleteSampler(arg1);
        },
        __wbg_deleteShader_742c6f2ab774714e: function(arg0, arg1) {
            arg0.deleteShader(arg1);
        },
        __wbg_deleteShader_a8b735fcbbe0924b: function(arg0, arg1) {
            arg0.deleteShader(arg1);
        },
        __wbg_deleteSync_5f6c0e7645164306: function(arg0, arg1) {
            arg0.deleteSync(arg1);
        },
        __wbg_deleteTexture_79bce92e2466840b: function(arg0, arg1) {
            arg0.deleteTexture(arg1);
        },
        __wbg_deleteTexture_d9c2b4d058146df4: function(arg0, arg1) {
            arg0.deleteTexture(arg1);
        },
        __wbg_deleteVertexArrayOES_1f5f82ae917d1160: function(arg0, arg1) {
            arg0.deleteVertexArrayOES(arg1);
        },
        __wbg_deleteVertexArray_497a349af6f0364e: function(arg0, arg1) {
            arg0.deleteVertexArray(arg1);
        },
        __wbg_deltaY_413464fac694c5b7: function(arg0) {
            const ret = arg0.deltaY;
            return ret;
        },
        __wbg_depthFunc_06117cbf1247b493: function(arg0, arg1) {
            arg0.depthFunc(arg1 >>> 0);
        },
        __wbg_depthFunc_ec60a944eb0175ac: function(arg0, arg1) {
            arg0.depthFunc(arg1 >>> 0);
        },
        __wbg_depthMask_2642483e3ca42af3: function(arg0, arg1) {
            arg0.depthMask(arg1 !== 0);
        },
        __wbg_depthMask_5abd7cab95855689: function(arg0, arg1) {
            arg0.depthMask(arg1 !== 0);
        },
        __wbg_depthRange_e0212f3d84c3a97d: function(arg0, arg1, arg2) {
            arg0.depthRange(arg1, arg2);
        },
        __wbg_depthRange_e3660203c61762c1: function(arg0, arg1, arg2) {
            arg0.depthRange(arg1, arg2);
        },
        __wbg_description_08111d97288c92de: function(arg0, arg1) {
            const ret = arg1.description;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_destroy_850d580fdc17a0f5: function(arg0) {
            arg0.destroy();
        },
        __wbg_devicePixelRatio_96d662ff77b2c4ba: function(arg0) {
            const ret = arg0.devicePixelRatio;
            return ret;
        },
        __wbg_disableVertexAttribArray_8deeac53c2155bf1: function(arg0, arg1) {
            arg0.disableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_disableVertexAttribArray_df2206a546ee44dd: function(arg0, arg1) {
            arg0.disableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_disable_8200293acb2acef2: function(arg0, arg1) {
            arg0.disable(arg1 >>> 0);
        },
        __wbg_disable_cb3792586052c86d: function(arg0, arg1) {
            arg0.disable(arg1 >>> 0);
        },
        __wbg_document_57ebcbd4f26217d1: function(arg0) {
            const ret = arg0.document;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_done_41e55af55bb94b06: function(arg0) {
            const ret = arg0.done;
            return ret;
        },
        __wbg_drawArraysInstancedANGLE_ea713c1fccdbef9c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.drawArraysInstancedANGLE(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_drawArraysInstanced_2eb432f6670e06cf: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.drawArraysInstanced(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_drawArrays_6ac8aafd654abd56: function(arg0, arg1, arg2, arg3) {
            arg0.drawArrays(arg1 >>> 0, arg2, arg3);
        },
        __wbg_drawArrays_a84b9461c60b5d98: function(arg0, arg1, arg2, arg3) {
            arg0.drawArrays(arg1 >>> 0, arg2, arg3);
        },
        __wbg_drawBuffersWEBGL_f5ba1e5b33e13434: function(arg0, arg1) {
            arg0.drawBuffersWEBGL(arg1);
        },
        __wbg_drawBuffers_e9ed57c3e39025d2: function(arg0, arg1) {
            arg0.drawBuffers(arg1);
        },
        __wbg_drawElementsInstancedANGLE_a1590bf3203e1794: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawElementsInstancedANGLE(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_drawElementsInstanced_012ff48ca030bce1: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawElementsInstanced(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_drawIndexedIndirect_686d847fc932e172: function(arg0, arg1, arg2) {
            arg0.drawIndexedIndirect(arg1, arg2);
        },
        __wbg_drawIndexed_98ceae7826d3cf38: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
        },
        __wbg_drawIndirect_d0cbb79a4b462088: function(arg0, arg1, arg2) {
            arg0.drawIndirect(arg1, arg2);
        },
        __wbg_draw_1fec30819b27edeb: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_enableVertexAttribArray_1f336bac1ea51271: function(arg0, arg1) {
            arg0.enableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_enableVertexAttribArray_e34bae2097ed397a: function(arg0, arg1) {
            arg0.enableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_enable_b27e2aaba713da98: function(arg0, arg1) {
            arg0.enable(arg1 >>> 0);
        },
        __wbg_enable_e1aec59ca459898a: function(arg0, arg1) {
            arg0.enable(arg1 >>> 0);
        },
        __wbg_endQuery_d29b311742ec94f0: function(arg0, arg1) {
            arg0.endQuery(arg1 >>> 0);
        },
        __wbg_end_c253c98163862dc7: function(arg0) {
            arg0.end();
        },
        __wbg_features_21b67b9db055df6a: function(arg0) {
            const ret = arg0.features;
            return ret;
        },
        __wbg_fenceSync_4058c9ed2811c5ae: function(arg0, arg1, arg2) {
            const ret = arg0.fenceSync(arg1 >>> 0, arg2 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_fetch_66970660f223fde4: function(arg0, arg1, arg2) {
            const ret = arg0.fetch(getStringFromWasm0(arg1, arg2));
            return ret;
        },
        __wbg_finish_19a97d34cce03dd8: function(arg0, arg1) {
            const ret = arg0.finish(arg1);
            return ret;
        },
        __wbg_finish_508c2c4980018927: function(arg0) {
            arg0.finish();
        },
        __wbg_finish_8642c0ffd4348612: function(arg0) {
            const ret = arg0.finish();
            return ret;
        },
        __wbg_finish_ce44dd364873d960: function(arg0) {
            arg0.finish();
        },
        __wbg_flush_035d534fb4a5d418: function(arg0) {
            arg0.flush();
        },
        __wbg_flush_04a07b68320459f4: function(arg0) {
            arg0.flush();
        },
        __wbg_framebufferRenderbuffer_a2ea40f8952d9ddf: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.framebufferRenderbuffer(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4);
        },
        __wbg_framebufferRenderbuffer_ab456241c15a259a: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.framebufferRenderbuffer(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4);
        },
        __wbg_framebufferTexture2D_e77f17c26e1b0e4f: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTexture2D(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5);
        },
        __wbg_framebufferTexture2D_fe71388adaab0a04: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTexture2D(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5);
        },
        __wbg_framebufferTextureLayer_073911c1ea8d823c: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTextureLayer(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_framebufferTextureMultiviewOVR_27c54ec9392ee776: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.framebufferTextureMultiviewOVR(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5, arg6);
        },
        __wbg_frontFace_19b73732a3749cdd: function(arg0, arg1) {
            arg0.frontFace(arg1 >>> 0);
        },
        __wbg_frontFace_da0c1329809faf2c: function(arg0, arg1) {
            arg0.frontFace(arg1 >>> 0);
        },
        __wbg_getBufferSubData_542a42bd06b2d7f2: function(arg0, arg1, arg2, arg3) {
            arg0.getBufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_getContext_4ffd840f262be757: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_52ce4bcb04b63dca: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_b61524f06960a3e2: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2), arg3);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_c7edce255b18cfcb: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2), arg3);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getCurrentTexture_9f208d94dd233dd0: function() { return handleError(function (arg0) {
            const ret = arg0.getCurrentTexture();
            return ret;
        }, arguments); },
        __wbg_getExtension_e97819bd35631604: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getExtension(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getIndexedParameter_4e992b42fdbb660a: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getIndexedParameter(arg1 >>> 0, arg2 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getMappedRange_7793601815075041: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getMappedRange(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_getParameter_bc948312ab5eea50: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.getParameter(arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getParameter_f2b3ae478aad4ad1: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.getParameter(arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getPreferredCanvasFormat_1de1aae5b9a5e3df: function(arg0) {
            const ret = arg0.getPreferredCanvasFormat();
            return (__wbindgen_enum_GpuTextureFormat.indexOf(ret) + 1 || 102) - 1;
        },
        __wbg_getProgramInfoLog_5f225b8988511b37: function(arg0, arg1, arg2) {
            const ret = arg1.getProgramInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getProgramInfoLog_618ab827f807d56e: function(arg0, arg1, arg2) {
            const ret = arg1.getProgramInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getProgramParameter_b0a3487738d89907: function(arg0, arg1, arg2) {
            const ret = arg0.getProgramParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getProgramParameter_f05549e8200b530e: function(arg0, arg1, arg2) {
            const ret = arg0.getProgramParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getQueryParameter_8713f4584e80bbda: function(arg0, arg1, arg2) {
            const ret = arg0.getQueryParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getRandomValues_abdecda20e6541f1: function() { return handleError(function (arg0, arg1) {
            globalThis.crypto.getRandomValues(getArrayU8FromWasm0(arg0, arg1));
        }, arguments); },
        __wbg_getShaderInfoLog_5c19f55e3dc63d2e: function(arg0, arg1, arg2) {
            const ret = arg1.getShaderInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getShaderInfoLog_81b653afeeb993cc: function(arg0, arg1, arg2) {
            const ret = arg1.getShaderInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getShaderParameter_3fd4c1d013467842: function(arg0, arg1, arg2) {
            const ret = arg0.getShaderParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getShaderParameter_8bf6962996775aef: function(arg0, arg1, arg2) {
            const ret = arg0.getShaderParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getSupportedExtensions_5e83adc75bea7d2c: function(arg0) {
            const ret = arg0.getSupportedExtensions();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getSupportedProfiles_a3fe18f1c3cf3b6b: function(arg0) {
            const ret = arg0.getSupportedProfiles();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getSyncParameter_e6acf8dc06483a80: function(arg0, arg1, arg2) {
            const ret = arg0.getSyncParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getUniformBlockIndex_914a79d011e3a89a: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformBlockIndex(arg1, getStringFromWasm0(arg2, arg3));
            return ret;
        },
        __wbg_getUniformLocation_2f748d999bc68c05: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformLocation(arg1, getStringFromWasm0(arg2, arg3));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getUniformLocation_5ee7b5188e84ed45: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformLocation(arg1, getStringFromWasm0(arg2, arg3));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_get_2d688887297fef9d: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_get_index_b16bcc185bab1405: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_get_unchecked_d336d9096ad9175f: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_gpu_d3192d6ec3a8dfb0: function(arg0) {
            const ret = arg0.gpu;
            return ret;
        },
        __wbg_includes_ff30558a33ab492e: function(arg0, arg1, arg2) {
            const ret = arg0.includes(arg1, arg2);
            return ret;
        },
        __wbg_info_332523bd6a02ea1c: function(arg0) {
            const ret = arg0.info;
            return ret;
        },
        __wbg_instanceof_HtmlCanvasElement_fd1ff43a22265e2f: function(arg0) {
            let result;
            try {
                result = arg0 instanceof HTMLCanvasElement;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Response_05e0860c17b73c19: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Response;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_WebGl2RenderingContext_039f60361c880096: function(arg0) {
            let result;
            try {
                result = arg0 instanceof WebGL2RenderingContext;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Window_e13d1aa68bf947d7: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Window;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_invalidateFramebuffer_78451ffe73f2269c: function() { return handleError(function (arg0, arg1, arg2) {
            arg0.invalidateFramebuffer(arg1 >>> 0, arg2);
        }, arguments); },
        __wbg_isFallbackAdapter_6bc5bf5dbbfbb11d: function(arg0) {
            const ret = arg0.isFallbackAdapter;
            return ret;
        },
        __wbg_is_1cee7bc35f8a4162: function(arg0, arg1) {
            const ret = Object.is(arg0, arg1);
            return ret;
        },
        __wbg_label_41404e58f675de82: function(arg0, arg1) {
            const ret = arg1.label;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_length_21c2a14fe2f3fdcd: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_94aad34b79625a4e: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_b759258cbcb7eee4: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_cd4c7e41546a8675: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_f910e4387e9c59ad: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_limits_2a594a4714068364: function(arg0) {
            const ret = arg0.limits;
            return ret;
        },
        __wbg_linkProgram_baec66a5bb081107: function(arg0, arg1) {
            arg0.linkProgram(arg1);
        },
        __wbg_linkProgram_d1bf0b7c3a3c6d07: function(arg0, arg1) {
            arg0.linkProgram(arg1);
        },
        __wbg_mapAsync_ce2b6eca2cec92cb: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
            return ret;
        },
        __wbg_maxBindGroupsPlusVertexBuffers_10dc68261d86255f: function(arg0) {
            const ret = arg0.maxBindGroupsPlusVertexBuffers;
            return ret;
        },
        __wbg_maxBindGroups_5891004bb0ead0d3: function(arg0) {
            const ret = arg0.maxBindGroups;
            return ret;
        },
        __wbg_maxBindingsPerBindGroup_c923a00c206afc1d: function(arg0) {
            const ret = arg0.maxBindingsPerBindGroup;
            return ret;
        },
        __wbg_maxBufferSize_4dc582b84f35b452: function(arg0) {
            const ret = arg0.maxBufferSize;
            return ret;
        },
        __wbg_maxColorAttachmentBytesPerSample_36c5e897e052d205: function(arg0) {
            const ret = arg0.maxColorAttachmentBytesPerSample;
            return ret;
        },
        __wbg_maxColorAttachments_ff23b26e06544226: function(arg0) {
            const ret = arg0.maxColorAttachments;
            return ret;
        },
        __wbg_maxComputeInvocationsPerWorkgroup_18eefb5aa0d4729c: function(arg0) {
            const ret = arg0.maxComputeInvocationsPerWorkgroup;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeX_1d2702ced49c81ee: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeX;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeY_e69c4a7a3dcf643b: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeY;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeZ_c64537dd6d429659: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeZ;
            return ret;
        },
        __wbg_maxComputeWorkgroupStorageSize_a64e2260457552c3: function(arg0) {
            const ret = arg0.maxComputeWorkgroupStorageSize;
            return ret;
        },
        __wbg_maxComputeWorkgroupsPerDimension_cd44fb38897441be: function(arg0) {
            const ret = arg0.maxComputeWorkgroupsPerDimension;
            return ret;
        },
        __wbg_maxDynamicStorageBuffersPerPipelineLayout_0f7a4ebc038d1bd5: function(arg0) {
            const ret = arg0.maxDynamicStorageBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxDynamicUniformBuffersPerPipelineLayout_e206396c89eae2bc: function(arg0) {
            const ret = arg0.maxDynamicUniformBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxInterStageShaderVariables_acb3b503d423a119: function(arg0) {
            const ret = arg0.maxInterStageShaderVariables;
            return ret;
        },
        __wbg_maxSampledTexturesPerShaderStage_9cad5010c7e6b12c: function(arg0) {
            const ret = arg0.maxSampledTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxSamplersPerShaderStage_d374babc6b0bec10: function(arg0) {
            const ret = arg0.maxSamplersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageBufferBindingSize_de9dac1adf65a8d9: function(arg0) {
            const ret = arg0.maxStorageBufferBindingSize;
            return ret;
        },
        __wbg_maxStorageBuffersInFragmentStage_d6eb21492a980305: function(arg0) {
            const ret = arg0.maxStorageBuffersInFragmentStage;
            return ret;
        },
        __wbg_maxStorageBuffersInVertexStage_64158125beb817cb: function(arg0) {
            const ret = arg0.maxStorageBuffersInVertexStage;
            return ret;
        },
        __wbg_maxStorageBuffersPerShaderStage_d6666b36d8a58c4c: function(arg0) {
            const ret = arg0.maxStorageBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageTexturesInFragmentStage_41166a530778c580: function(arg0) {
            const ret = arg0.maxStorageTexturesInFragmentStage;
            return ret;
        },
        __wbg_maxStorageTexturesInVertexStage_c4756948aa1dbdd0: function(arg0) {
            const ret = arg0.maxStorageTexturesInVertexStage;
            return ret;
        },
        __wbg_maxStorageTexturesPerShaderStage_e680d021dd03ac70: function(arg0) {
            const ret = arg0.maxStorageTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxTextureArrayLayers_58e9d2886a4b0add: function(arg0) {
            const ret = arg0.maxTextureArrayLayers;
            return ret;
        },
        __wbg_maxTextureDimension1D_5a1e99864203f07b: function(arg0) {
            const ret = arg0.maxTextureDimension1D;
            return ret;
        },
        __wbg_maxTextureDimension2D_aa34e0d100f5a7f2: function(arg0) {
            const ret = arg0.maxTextureDimension2D;
            return ret;
        },
        __wbg_maxTextureDimension3D_6aaea51c6d7a9419: function(arg0) {
            const ret = arg0.maxTextureDimension3D;
            return ret;
        },
        __wbg_maxUniformBufferBindingSize_37848d298b8c6776: function(arg0) {
            const ret = arg0.maxUniformBufferBindingSize;
            return ret;
        },
        __wbg_maxUniformBuffersPerShaderStage_492a0b7cb16b7933: function(arg0) {
            const ret = arg0.maxUniformBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxVertexAttributes_0c72c6ed8119a209: function(arg0) {
            const ret = arg0.maxVertexAttributes;
            return ret;
        },
        __wbg_maxVertexBufferArrayStride_4aafc891cbb65b62: function(arg0) {
            const ret = arg0.maxVertexBufferArrayStride;
            return ret;
        },
        __wbg_maxVertexBuffers_38953892261a41bf: function(arg0) {
            const ret = arg0.maxVertexBuffers;
            return ret;
        },
        __wbg_minStorageBufferOffsetAlignment_6a3c39f4ad7f4951: function(arg0) {
            const ret = arg0.minStorageBufferOffsetAlignment;
            return ret;
        },
        __wbg_minUniformBufferOffsetAlignment_69446cf939c0dbd6: function(arg0) {
            const ret = arg0.minUniformBufferOffsetAlignment;
            return ret;
        },
        __wbg_navigator_23cd02b802c98eee: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_navigator_7fc364f1deea8613: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_new_47440762304a86e7: function(arg0) {
            const ret = new Uint8Array(arg0);
            return ret;
        },
        __wbg_new_6c8302ee24a11b7b: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_814b620467f04fed: function() { return handleError(function (arg0, arg1) {
            const ret = new OffscreenCanvas(arg0 >>> 0, arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_new_faf1c9a2329cf89c: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_from_slice_583ed92f9846c7db: function(arg0, arg1) {
            const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_typed_53e9d24a6676363a: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_typed_f67d2741c99cb848: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_with_byte_offset_and_length_0449c8b02235ea1c: function(arg0, arg1, arg2) {
            const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
            return ret;
        },
        __wbg_next_1cc2e4027cf9472d: function() { return handleError(function (arg0) {
            const ret = arg0.next();
            return ret;
        }, arguments); },
        __wbg_now_6ee7c0d30965adb1: function() {
            const ret = Date.now();
            return ret;
        },
        __wbg_now_e7c6795a7f81e10f: function(arg0) {
            const ret = arg0.now();
            return ret;
        },
        __wbg_object3d_new: function(arg0) {
            const ret = Object3D.__wrap(arg0);
            return ret;
        },
        __wbg_of_298433cef350a21f: function(arg0) {
            const ret = Array.of(arg0);
            return ret;
        },
        __wbg_onSubmittedWorkDone_c3071df8f9e882bb: function(arg0) {
            const ret = arg0.onSubmittedWorkDone();
            return ret;
        },
        __wbg_performance_7e4e4494fdc9d07a: function(arg0) {
            const ret = arg0.performance;
            return ret;
        },
        __wbg_pixelStorei_3be5b49dd2f6b227: function(arg0, arg1, arg2) {
            arg0.pixelStorei(arg1 >>> 0, arg2);
        },
        __wbg_pixelStorei_4e683538ee5a404b: function(arg0, arg1, arg2) {
            arg0.pixelStorei(arg1 >>> 0, arg2);
        },
        __wbg_pointerId_1186a6c5ac75997f: function(arg0) {
            const ret = arg0.pointerId;
            return ret;
        },
        __wbg_polygonOffset_77311ad8b4c399b1: function(arg0, arg1, arg2) {
            arg0.polygonOffset(arg1, arg2);
        },
        __wbg_polygonOffset_dc8f33b7653ea718: function(arg0, arg1, arg2) {
            arg0.polygonOffset(arg1, arg2);
        },
        __wbg_preventDefault_14833ea7ff4143f8: function(arg0) {
            arg0.preventDefault();
        },
        __wbg_prototypesetcall_533889d34305bee5: function(arg0, arg1, arg2) {
            Uint32Array.prototype.set.call(getArrayU32FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_a0bee308943af86a: function(arg0, arg1, arg2) {
            Uint16Array.prototype.set.call(getArrayU16FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_bbd428f999d16198: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_cdfae22d90b032cf: function(arg0, arg1, arg2) {
            Float32Array.prototype.set.call(getArrayF32FromWasm0(arg0, arg1), arg2);
        },
        __wbg_push_21a3ecbc3ed077b5: function(arg0, arg1) {
            const ret = arg0.push(arg1);
            return ret;
        },
        __wbg_queryCounterEXT_8db68f4e461aed97: function(arg0, arg1, arg2) {
            arg0.queryCounterEXT(arg1, arg2 >>> 0);
        },
        __wbg_querySelectorAll_2e8abd9a043a59cf: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.querySelectorAll(getStringFromWasm0(arg1, arg2));
            return ret;
        }, arguments); },
        __wbg_querySelector_af13a468ff5993e7: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.querySelector(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_queueMicrotask_843aafe15bfde377: function(arg0) {
            queueMicrotask(arg0);
        },
        __wbg_queueMicrotask_ecc9d783687d74a2: function(arg0) {
            const ret = arg0.queueMicrotask;
            return ret;
        },
        __wbg_queue_2fe18f51dae24ad8: function(arg0) {
            const ret = arg0.queue;
            return ret;
        },
        __wbg_readBuffer_0b878c34d4a6b0f5: function(arg0, arg1) {
            arg0.readBuffer(arg1 >>> 0);
        },
        __wbg_readPixels_1835a87126b3f0a1: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_readPixels_42cb8027c3647df6: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_readPixels_9efcb5b548b3be4f: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_renderbufferStorageMultisample_b8b8a2ff6f7558bf: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.renderbufferStorageMultisample(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_renderbufferStorage_503dc7981b3d4f3d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.renderbufferStorage(arg1 >>> 0, arg2 >>> 0, arg3, arg4);
        },
        __wbg_renderbufferStorage_879a3a5c5c894d31: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.renderbufferStorage(arg1 >>> 0, arg2 >>> 0, arg3, arg4);
        },
        __wbg_requestAdapter_585159593620fb46: function(arg0, arg1) {
            const ret = arg0.requestAdapter(arg1);
            return ret;
        },
        __wbg_requestDevice_e45d8656c8ce010d: function(arg0, arg1) {
            const ret = arg0.requestDevice(arg1);
            return ret;
        },
        __wbg_resolve_7beb272f3dce1fba: function(arg0) {
            const ret = Promise.resolve(arg0);
            return ret;
        },
        __wbg_samplerParameterf_3aefee798e4a894e: function(arg0, arg1, arg2, arg3) {
            arg0.samplerParameterf(arg1, arg2 >>> 0, arg3);
        },
        __wbg_samplerParameteri_80f4c2bde71bd14c: function(arg0, arg1, arg2, arg3) {
            arg0.samplerParameteri(arg1, arg2 >>> 0, arg3);
        },
        __wbg_scissor_40014a41894e0f42: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.scissor(arg1, arg2, arg3, arg4);
        },
        __wbg_scissor_c69057f331472487: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.scissor(arg1, arg2, arg3, arg4);
        },
        __wbg_setBindGroup_1c631d224e86f4ff: function(arg0, arg1, arg2) {
            arg0.setBindGroup(arg1 >>> 0, arg2);
        },
        __wbg_setBindGroup_a49c15c4441b469a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
        }, arguments); },
        __wbg_setIndexBuffer_c1fc7334b72a9a91: function(arg0, arg1, arg2, arg3) {
            arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3);
        },
        __wbg_setIndexBuffer_ca6593b4735d4af1: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3, arg4);
        },
        __wbg_setPipeline_6d973f4b18cd7b1d: function(arg0, arg1) {
            arg0.setPipeline(arg1);
        },
        __wbg_setPointerCapture_041109749f751c42: function() { return handleError(function (arg0, arg1) {
            arg0.setPointerCapture(arg1);
        }, arguments); },
        __wbg_setVertexBuffer_6986cd9a499052ce: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_setVertexBuffer_cde9ec4cabcf11bd: function(arg0, arg1, arg2, arg3) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3);
        },
        __wbg_set_3912bdb7f7ef34c4: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_set_97747964ef13481b: function(arg0, arg1, arg2) {
            arg0.set(arg1, arg2 >>> 0);
        },
        __wbg_set_a_c10584fce6626ad0: function(arg0, arg1) {
            arg0.a = arg1;
        },
        __wbg_set_access_765ccaa76b436f54: function(arg0, arg1) {
            arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
        },
        __wbg_set_address_mode_u_9d4a6b7fb12d52c7: function(arg0, arg1) {
            arg0.addressModeU = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_v_c4df7f3bcc066f7e: function(arg0, arg1) {
            arg0.addressModeV = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_w_99ce5a7913ce52d9: function(arg0, arg1) {
            arg0.addressModeW = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_alpha_9c6632a72ce86d83: function(arg0, arg1) {
            arg0.alpha = arg1;
        },
        __wbg_set_alpha_mode_4646987756aa5ff8: function(arg0, arg1) {
            arg0.alphaMode = __wbindgen_enum_GpuCanvasAlphaMode[arg1];
        },
        __wbg_set_alpha_to_coverage_enabled_4bcb9e56effd3121: function(arg0, arg1) {
            arg0.alphaToCoverageEnabled = arg1 !== 0;
        },
        __wbg_set_array_layer_count_d5f69c3e84dbebab: function(arg0, arg1) {
            arg0.arrayLayerCount = arg1 >>> 0;
        },
        __wbg_set_array_stride_f64_8d8f69d2fab3e457: function(arg0, arg1) {
            arg0.arrayStride = arg1;
        },
        __wbg_set_aspect_537204792f1b8363: function(arg0, arg1) {
            arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
        },
        __wbg_set_aspect_cc2c0aaff9e71e54: function(arg0, arg1) {
            arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
        },
        __wbg_set_attributes_2a97cc1ef0b33ffc: function(arg0, arg1, arg2) {
            arg0.attributes = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_b_a82811c292445be8: function(arg0, arg1) {
            arg0.b = arg1;
        },
        __wbg_set_base_array_layer_e4ff992dae3d0af4: function(arg0, arg1) {
            arg0.baseArrayLayer = arg1 >>> 0;
        },
        __wbg_set_base_mip_level_38d21b3f72b1110b: function(arg0, arg1) {
            arg0.baseMipLevel = arg1 >>> 0;
        },
        __wbg_set_beginning_of_pass_write_index_5760dd556c807a29: function(arg0, arg1) {
            arg0.beginningOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_bind_group_layouts_5329f6a47819b2e9: function(arg0, arg1, arg2) {
            arg0.bindGroupLayouts = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_binding_2a0bed71de1fe704: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_binding_3d9d4b7a26fe2e2e: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_blend_c5091558527de73c: function(arg0, arg1) {
            arg0.blend = arg1;
        },
        __wbg_set_buffer_49291c4c965118d4: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_f3cfae17d1ada91e: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffers_c84a904e0bd1b2cd: function(arg0, arg1, arg2) {
            arg0.buffers = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_bytes_per_row_c107816902d500cd: function(arg0, arg1) {
            arg0.bytesPerRow = arg1 >>> 0;
        },
        __wbg_set_clear_value_gpu_color_dict_6d8d4f520f17daaf: function(arg0, arg1) {
            arg0.clearValue = arg1;
        },
        __wbg_set_code_b90c14daa54c8978: function(arg0, arg1, arg2) {
            arg0.code = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_color_6a9a7410beffe72a: function(arg0, arg1) {
            arg0.color = arg1;
        },
        __wbg_set_color_attachments_04ae6872abb7067a: function(arg0, arg1, arg2) {
            arg0.colorAttachments = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_compare_0212c3277af6a7ce: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_compare_b3ab6e1379b9c302: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_count_99df4fb7fab8a7e1: function(arg0, arg1) {
            arg0.count = arg1 >>> 0;
        },
        __wbg_set_cull_mode_e5c61bf18a070412: function(arg0, arg1) {
            arg0.cullMode = __wbindgen_enum_GpuCullMode[arg1];
        },
        __wbg_set_default_queue_36841423ab02cc9c: function(arg0, arg1) {
            arg0.defaultQueue = arg1;
        },
        __wbg_set_depth_bias_8cc1a4153fa45e08: function(arg0, arg1) {
            arg0.depthBias = arg1;
        },
        __wbg_set_depth_bias_clamp_adff2fd4226c3fb0: function(arg0, arg1) {
            arg0.depthBiasClamp = arg1;
        },
        __wbg_set_depth_bias_slope_scale_eb5780a9cdfa55c3: function(arg0, arg1) {
            arg0.depthBiasSlopeScale = arg1;
        },
        __wbg_set_depth_clear_value_5ddc7445f95b1e8c: function(arg0, arg1) {
            arg0.depthClearValue = arg1;
        },
        __wbg_set_depth_compare_7e3a3aeacdfc7d7a: function(arg0, arg1) {
            arg0.depthCompare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_depth_fail_op_0f75cea1fbd4de95: function(arg0, arg1) {
            arg0.depthFailOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_depth_load_op_cd9399b2a1aeb27f: function(arg0, arg1) {
            arg0.depthLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_depth_or_array_layers_11191d450172560c: function(arg0, arg1) {
            arg0.depthOrArrayLayers = arg1 >>> 0;
        },
        __wbg_set_depth_read_only_8e101643b4dc6800: function(arg0, arg1) {
            arg0.depthReadOnly = arg1 !== 0;
        },
        __wbg_set_depth_slice_2b16593e80eed989: function(arg0, arg1) {
            arg0.depthSlice = arg1 >>> 0;
        },
        __wbg_set_depth_stencil_729bfbca84f81e1d: function(arg0, arg1) {
            arg0.depthStencil = arg1;
        },
        __wbg_set_depth_stencil_attachment_b5435d602eae5c49: function(arg0, arg1) {
            arg0.depthStencilAttachment = arg1;
        },
        __wbg_set_depth_store_op_4b18cf06aca55f0d: function(arg0, arg1) {
            arg0.depthStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_depth_write_enabled_7f0e4a32c951cb7c: function(arg0, arg1) {
            arg0.depthWriteEnabled = arg1 !== 0;
        },
        __wbg_set_device_e1989a9753656b32: function(arg0, arg1) {
            arg0.device = arg1;
        },
        __wbg_set_dimension_315cda9b2b3e0cb5: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_dimension_b2b546bc12deb9d8: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureDimension[arg1];
        },
        __wbg_set_dst_factor_342de52a23947801: function(arg0, arg1) {
            arg0.dstFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_end_of_pass_write_index_38547bb3bf00561d: function(arg0, arg1) {
            arg0.endOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_entries_83553e0d824e7225: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entries_a81c802d23f96bf0: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_2b818b2b46a795a3: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_5ae0e66efbe4160a: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_external_texture_13401fa1bd40c47a: function(arg0, arg1) {
            arg0.externalTexture = arg1;
        },
        __wbg_set_fail_op_6c342d0f685f7b1e: function(arg0, arg1) {
            arg0.failOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_format_0e9595f136034b67: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_1bcb69a0005dc591: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_529223e60c23e379: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_595df81b8b690c02: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_866d67f28c039002: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_a5701fc343b21d86: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_ebf9d567b8d4afc2: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuVertexFormat[arg1];
        },
        __wbg_set_fragment_fd5c7bab9a6111cf: function(arg0, arg1) {
            arg0.fragment = arg1;
        },
        __wbg_set_front_face_138688a8c1b3cfde: function(arg0, arg1) {
            arg0.frontFace = __wbindgen_enum_GpuFrontFace[arg1];
        },
        __wbg_set_g_3cd552413d0102bd: function(arg0, arg1) {
            arg0.g = arg1;
        },
        __wbg_set_has_dynamic_offset_164fb4a2b4721362: function(arg0, arg1) {
            arg0.hasDynamicOffset = arg1 !== 0;
        },
        __wbg_set_height_3ca3c1399affb821: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_height_403ab6eba9e57b09: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_height_44952097d31bed89: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_label_1e222b35c5da959d: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_3128cf7873e92d5b: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_31c19a3edc4c1ffc: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_496e885ab069e462: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_510a72e0966ccd97: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_526028252d40d174: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_57f38231237c863c: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_5b17d3ac9a5e25bc: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_5ccf8db37baa30a5: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_62dea017efeb3cd5: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_7f5e4047ed2f8586: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_8b7500efde338eae: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_aa73a21a4115eae3: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_bf51a1d84477ec41: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_layout_a74188e1dbdc0fe9: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_d8388bf40a3a730e: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_gpu_auto_layout_mode_7875511e8e2273e6: function(arg0, arg1) {
            arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
        },
        __wbg_set_load_op_1ecb0b9b70a47c27: function(arg0, arg1) {
            arg0.loadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_lod_max_clamp_a9fc529c572a529b: function(arg0, arg1) {
            arg0.lodMaxClamp = arg1;
        },
        __wbg_set_lod_min_clamp_73afd2563305d99e: function(arg0, arg1) {
            arg0.lodMinClamp = arg1;
        },
        __wbg_set_mag_filter_6ff069574e3892b0: function(arg0, arg1) {
            arg0.magFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mapped_at_creation_0616361b10981ac1: function(arg0, arg1) {
            arg0.mappedAtCreation = arg1 !== 0;
        },
        __wbg_set_mask_d62af41b26ab9327: function(arg0, arg1) {
            arg0.mask = arg1 >>> 0;
        },
        __wbg_set_max_anisotropy_6a86b14f3eb2a719: function(arg0, arg1) {
            arg0.maxAnisotropy = arg1;
        },
        __wbg_set_min_binding_size_f64_d8b4e8185b1ce74d: function(arg0, arg1) {
            arg0.minBindingSize = arg1;
        },
        __wbg_set_min_filter_d96dbb8a914e7388: function(arg0, arg1) {
            arg0.minFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mip_level_count_fe07e6f279d6da19: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mip_level_count_fef47599c44e4c82: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mip_level_db088ef5b22ed2c3: function(arg0, arg1) {
            arg0.mipLevel = arg1 >>> 0;
        },
        __wbg_set_mipmap_filter_f96145b9e64d5e29: function(arg0, arg1) {
            arg0.mipmapFilter = __wbindgen_enum_GpuMipmapFilterMode[arg1];
        },
        __wbg_set_mode_425a90c9485509d3: function(arg0, arg1) {
            arg0.mode = __wbindgen_enum_GpuCanvasToneMappingMode[arg1];
        },
        __wbg_set_module_8941a7db834daaf3: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_module_8f8c2144065dccb9: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_multisample_139ca36fe0605f42: function(arg0, arg1) {
            arg0.multisample = arg1;
        },
        __wbg_set_multisampled_d6ed016fc0043a05: function(arg0, arg1) {
            arg0.multisampled = arg1 !== 0;
        },
        __wbg_set_offset_f64_0a6e44a63de4bac0: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_f64_bc71ee6fddd1fb17: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_f64_d8651db8fd8ed00b: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_operation_db4a536bc52f6dae: function(arg0, arg1) {
            arg0.operation = __wbindgen_enum_GpuBlendOperation[arg1];
        },
        __wbg_set_origin_gpu_origin_3d_dict_097019584e936064: function(arg0, arg1) {
            arg0.origin = arg1;
        },
        __wbg_set_pass_op_b17feb07de60d284: function(arg0, arg1) {
            arg0.passOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_power_preference_5c924792c0b7d1a5: function(arg0, arg1) {
            arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
        },
        __wbg_set_primitive_a63d47cd359ade98: function(arg0, arg1) {
            arg0.primitive = arg1;
        },
        __wbg_set_query_set_492cb67282ac7efd: function(arg0, arg1) {
            arg0.querySet = arg1;
        },
        __wbg_set_r_60e468c45c11fe98: function(arg0, arg1) {
            arg0.r = arg1;
        },
        __wbg_set_required_features_c44faf98b88d8c08: function(arg0, arg1, arg2) {
            arg0.requiredFeatures = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_required_limits_e2c075dba989e66d: function(arg0, arg1) {
            arg0.requiredLimits = arg1;
        },
        __wbg_set_resolve_target_gpu_texture_view_8a94cc2f0fa03806: function(arg0, arg1) {
            arg0.resolveTarget = arg1;
        },
        __wbg_set_resource_e4f3d29c3864a285: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_buffer_binding_f2479c87d3e760af: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_external_texture_e8df66e0fcb42bd6: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_texture_view_8bb84664b75cd0f5: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_rows_per_image_b6217b6cb2ec075d: function(arg0, arg1) {
            arg0.rowsPerImage = arg1 >>> 0;
        },
        __wbg_set_sample_count_f7cddcd3728eda9d: function(arg0, arg1) {
            arg0.sampleCount = arg1 >>> 0;
        },
        __wbg_set_sample_type_211f00b57d41bf06: function(arg0, arg1) {
            arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
        },
        __wbg_set_sampler_23763dc73f0bab3d: function(arg0, arg1) {
            arg0.sampler = arg1;
        },
        __wbg_set_shader_location_4fa3247172ad948b: function(arg0, arg1) {
            arg0.shaderLocation = arg1 >>> 0;
        },
        __wbg_set_size_f64_022e714b45b83beb: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_f64_9f13972c2ee3222a: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_gpu_extent_3d_dict_d5012481f53e341b: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_src_factor_8d9aaf6b8f9272ee: function(arg0, arg1) {
            arg0.srcFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_stencil_back_8326bd82f1da7921: function(arg0, arg1) {
            arg0.stencilBack = arg1;
        },
        __wbg_set_stencil_clear_value_46dba0a9445d0b04: function(arg0, arg1) {
            arg0.stencilClearValue = arg1 >>> 0;
        },
        __wbg_set_stencil_front_575bafa45e8771d7: function(arg0, arg1) {
            arg0.stencilFront = arg1;
        },
        __wbg_set_stencil_load_op_79497f0241045cfd: function(arg0, arg1) {
            arg0.stencilLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_stencil_read_mask_87d971c444123137: function(arg0, arg1) {
            arg0.stencilReadMask = arg1 >>> 0;
        },
        __wbg_set_stencil_read_only_fa00b471cdfbdf2c: function(arg0, arg1) {
            arg0.stencilReadOnly = arg1 !== 0;
        },
        __wbg_set_stencil_store_op_6c546a97e2c32943: function(arg0, arg1) {
            arg0.stencilStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_stencil_write_mask_47e59137a091b37c: function(arg0, arg1) {
            arg0.stencilWriteMask = arg1 >>> 0;
        },
        __wbg_set_step_mode_4282ed7515adb6ee: function(arg0, arg1) {
            arg0.stepMode = __wbindgen_enum_GpuVertexStepMode[arg1];
        },
        __wbg_set_storage_texture_9c4a1180856c82b6: function(arg0, arg1) {
            arg0.storageTexture = arg1;
        },
        __wbg_set_store_op_1fe727a8c941ca31: function(arg0, arg1) {
            arg0.storeOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_strip_index_format_50f7945f2327bb2d: function(arg0, arg1) {
            arg0.stripIndexFormat = __wbindgen_enum_GpuIndexFormat[arg1];
        },
        __wbg_set_swizzle_8e43a403799f06f9: function(arg0, arg1, arg2) {
            arg0.swizzle = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_targets_cf244a380cf7fdbb: function(arg0, arg1, arg2) {
            arg0.targets = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_texture_996d791f1f9a8b68: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_texture_cb63e74fbc1881b2: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_timestamp_writes_8e405402c9aa6a30: function(arg0, arg1) {
            arg0.timestampWrites = arg1;
        },
        __wbg_set_tone_mapping_49e57d30c4e2b9d8: function(arg0, arg1) {
            arg0.toneMapping = arg1;
        },
        __wbg_set_topology_d0d6b2cf48db34a3: function(arg0, arg1) {
            arg0.topology = __wbindgen_enum_GpuPrimitiveTopology[arg1];
        },
        __wbg_set_type_31e20f0b61e50f2e: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
        },
        __wbg_set_type_8dbdcbfa0280e69f: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
        },
        __wbg_set_unclipped_depth_6767e627784c6031: function(arg0, arg1) {
            arg0.unclippedDepth = arg1 !== 0;
        },
        __wbg_set_usage_7b0866ec354636cd: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_b2285d12a5563fad: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_c8b7e3dd0386c7f2: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_ca7d785db4180589: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_vertex_a6a70b2046ef0ae3: function(arg0, arg1) {
            arg0.vertex = arg1;
        },
        __wbg_set_view_dimension_5ea01bec4c723843: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_dimension_9f23d7f33f12b18f: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_formats_55eb8a43bfe505a8: function(arg0, arg1, arg2) {
            arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_view_formats_77b2cc2d6f82e949: function(arg0, arg1, arg2) {
            arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_view_gpu_texture_view_2d1c9764e64335da: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_view_gpu_texture_view_5b749199acf98274: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_visibility_d8ea3574e0e137eb: function(arg0, arg1) {
            arg0.visibility = arg1 >>> 0;
        },
        __wbg_set_width_70125204d7bba716: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_width_dd4c83e1ef206e79: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_width_ecaf4b9e96183749: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_write_mask_9b151e942e8fef96: function(arg0, arg1) {
            arg0.writeMask = arg1 >>> 0;
        },
        __wbg_set_x_e1dd17c522389a59: function(arg0, arg1) {
            arg0.x = arg1 >>> 0;
        },
        __wbg_set_y_3d6c599a88a9d48b: function(arg0, arg1) {
            arg0.y = arg1 >>> 0;
        },
        __wbg_set_z_44dae2609d70b666: function(arg0, arg1) {
            arg0.z = arg1 >>> 0;
        },
        __wbg_shaderSource_c022bd58fe9e4a53: function(arg0, arg1, arg2, arg3) {
            arg0.shaderSource(arg1, getStringFromWasm0(arg2, arg3));
        },
        __wbg_shaderSource_cca1415f8f306ea0: function(arg0, arg1, arg2, arg3) {
            arg0.shaderSource(arg1, getStringFromWasm0(arg2, arg3));
        },
        __wbg_static_accessor_GLOBAL_5b59c807dad946c8: function() {
            const ret = typeof global === 'undefined' ? undefined : global;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_GLOBAL_THIS_50347cf7bb427660: function() {
            const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_SELF_88fdba72e177fcf4: function() {
            const ret = typeof self === 'undefined' ? undefined : self;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_WINDOW_7cd050778d82f47e: function() {
            const ret = typeof window === 'undefined' ? undefined : window;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_stencilFuncSeparate_bb84ece7e3b3973c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3, arg4 >>> 0);
        },
        __wbg_stencilFuncSeparate_bd27387b43898bcc: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3, arg4 >>> 0);
        },
        __wbg_stencilMaskSeparate_077959bf7386f386: function(arg0, arg1, arg2) {
            arg0.stencilMaskSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_stencilMaskSeparate_bdf4cda3664cdc96: function(arg0, arg1, arg2) {
            arg0.stencilMaskSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_stencilMask_d8f6bd8e1b55318f: function(arg0, arg1) {
            arg0.stencilMask(arg1 >>> 0);
        },
        __wbg_stencilMask_f37e042ec5153e86: function(arg0, arg1) {
            arg0.stencilMask(arg1 >>> 0);
        },
        __wbg_stencilOpSeparate_1a6b75db60124110: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilOpSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_stencilOpSeparate_c6a8b7ce8bb18b20: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilOpSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_subarray_a5811154b417afba: function(arg0, arg1, arg2) {
            const ret = arg0.subarray(arg1 >>> 0, arg2 >>> 0);
            return ret;
        },
        __wbg_subgroupMaxSize_032c175c9ace1bf4: function(arg0) {
            const ret = arg0.subgroupMaxSize;
            return ret;
        },
        __wbg_subgroupMinSize_03ce92546475196b: function(arg0) {
            const ret = arg0.subgroupMinSize;
            return ret;
        },
        __wbg_submit_8d87f9cb410e6352: function(arg0, arg1, arg2) {
            arg0.submit(getArrayJsValueViewFromWasm0(arg1, arg2));
        },
        __wbg_texImage2D_74ae306252aab3cb: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage2D_9422527c5f33530c: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage2D_d5685c4ef05efc2d: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage3D_579a4179accae2fc: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.texImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8 >>> 0, arg9 >>> 0, arg10);
        }, arguments); },
        __wbg_texImage3D_57eb90a7de74e989: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.texImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8 >>> 0, arg9 >>> 0, arg10);
        }, arguments); },
        __wbg_texParameteri_18d42f7a3d861670: function(arg0, arg1, arg2, arg3) {
            arg0.texParameteri(arg1 >>> 0, arg2 >>> 0, arg3);
        },
        __wbg_texParameteri_bd714bc882f610bd: function(arg0, arg1, arg2, arg3) {
            arg0.texParameteri(arg1 >>> 0, arg2 >>> 0, arg3);
        },
        __wbg_texStorage2D_f7e9f00516277dfb: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.texStorage2D(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_texStorage3D_9cb99255b71dda44: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.texStorage3D(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5, arg6);
        },
        __wbg_texSubImage2D_1a1b2d72de5bb0a0: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_6cc165906f01db52: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_725f10cb94bd6df7: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_74a9e0cb2a870f36: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_7669569318063c4a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_ea568aedec020967: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_f42e4a97bb6987ce: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_f7d3f6f62e242a29: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_fd37a26cbfb4219b: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage3D_11e533fc7f47c55e: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_32b1a43c3135828e: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_37f07ed14486e8b9: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_4b447be4b6a69fa4: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_851b5d842c32d7ff: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_be788b6195ca6423: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_c16d7658f88c8c95: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_d4aa011a5182b43d: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_then_50c4cf7c4d3bbb80: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_e2c8d38f1d0ac48e: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_unconfigure_9b44be57c8467275: function(arg0) {
            arg0.unconfigure();
        },
        __wbg_uniform1f_818a0bc19210ac99: function(arg0, arg1, arg2) {
            arg0.uniform1f(arg1, arg2);
        },
        __wbg_uniform1f_ab3cb4f147ca90e9: function(arg0, arg1, arg2) {
            arg0.uniform1f(arg1, arg2);
        },
        __wbg_uniform1i_a7a2db6fcaf4dbca: function(arg0, arg1, arg2) {
            arg0.uniform1i(arg1, arg2);
        },
        __wbg_uniform1i_e391d5033884c865: function(arg0, arg1, arg2) {
            arg0.uniform1i(arg1, arg2);
        },
        __wbg_uniform1ui_638197e4148c578b: function(arg0, arg1, arg2) {
            arg0.uniform1ui(arg1, arg2 >>> 0);
        },
        __wbg_uniform2fv_35c5ab7858251d76: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2fv_53a8207d2f37fe46: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2iv_79bcbda64191fa4d: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2iv_82d2d9938a8cdd3f: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2uiv_74089ba0653ad1dc: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3fv_7ffd82225f7386cf: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3fv_9ea2e2aab92786ab: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3iv_1a5d587a3dab8353: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3iv_5f376cb2fcc5e8a9: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3uiv_8c53a562bf8b1b23: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4f_3f7685f8d5323bbd: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.uniform4f(arg1, arg2, arg3, arg4, arg5);
        },
        __wbg_uniform4f_6f39898bf460f232: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.uniform4f(arg1, arg2, arg3, arg4, arg5);
        },
        __wbg_uniform4fv_3d44b8a202950f0f: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4fv_902814d2bb0297e6: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4iv_4620d5ec814c718e: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4iv_59192b3e3b04bb43: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4uiv_096a27a275c80a98: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniformBlockBinding_c07352e62ab28751: function(arg0, arg1, arg2, arg3) {
            arg0.uniformBlockBinding(arg1, arg2 >>> 0, arg3 >>> 0);
        },
        __wbg_uniformMatrix2fv_9cb564b0b3e3ee59: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2fv_a56d97c08d5caca4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2x3fv_3de3a19f25337330: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2x3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2x4fv_1b36a8fb1559da83: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2x4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3fv_41b692f57851c624: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3fv_a9dd4c176a199df5: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3x2fv_2db1c793506c86a0: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3x2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3x4fv_c98919bc0870c7ca: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3x4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4fv_e13d6aa176330460: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4fv_e92521a98ad6eda6: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4x2fv_419640b1eb20bcbb: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4x2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4x3fv_03b1aba96a9fd243: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4x3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_unmap_48f231ef442cb798: function(arg0) {
            arg0.unmap();
        },
        __wbg_useProgram_dc2cd4f3e981b320: function(arg0, arg1) {
            arg0.useProgram(arg1);
        },
        __wbg_useProgram_fa367872aedba171: function(arg0, arg1) {
            arg0.useProgram(arg1);
        },
        __wbg_value_0cfd08ada53ba480: function(arg0) {
            const ret = arg0.value;
            return ret;
        },
        __wbg_values_b379e8ec60e0ea71: function(arg0) {
            const ret = arg0.values();
            return ret;
        },
        __wbg_vertexAttribDivisorANGLE_4cb7735b60926674: function(arg0, arg1, arg2) {
            arg0.vertexAttribDivisorANGLE(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_vertexAttribDivisor_bf540c41e2fb6182: function(arg0, arg1, arg2) {
            arg0.vertexAttribDivisor(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_vertexAttribIPointer_9bf1c4120e520dad: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.vertexAttribIPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_vertexAttribPointer_259dc89999825634: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.vertexAttribPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4 !== 0, arg5, arg6);
        },
        __wbg_vertexAttribPointer_5d0ba29af798f64f: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.vertexAttribPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4 !== 0, arg5, arg6);
        },
        __wbg_viewport_b61b9a7483d8b6e8: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.viewport(arg1, arg2, arg3, arg4);
        },
        __wbg_viewport_ecbea0c22578981d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.viewport(arg1, arg2, arg3, arg4);
        },
        __wbg_writeBuffer_9e17fa50d69736ec: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.writeBuffer(arg1, arg2, getArrayU8FromWasm0(arg3, arg4), arg5, arg6);
        }, arguments); },
        __wbg_writeTexture_79caa0350c508976: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.writeTexture(arg1, getArrayU8FromWasm0(arg2, arg3), arg4, arg5);
        }, arguments); },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 3290, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDevice")], shim_idx: 896, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("PointerEvent")], shim_idx: 870, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("WheelEvent")], shim_idx: 870, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true__253);
            return ret;
        },
        __wbindgen_generic_0000000000000005: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("any")], shim_idx: 895, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000006: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("undefined")], shim_idx: 895, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true__255);
            return ret;
        },
        __wbindgen_generic_0000000000000007: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000008: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(F32)) -> NamedExternref("Float32Array")`.
            const ret = getArrayF32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000009: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I16)) -> NamedExternref("Int16Array")`.
            const ret = getArrayI16FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000a: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I32)) -> NamedExternref("Int32Array")`.
            const ret = getArrayI32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000b: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I8)) -> NamedExternref("Int8Array")`.
            const ret = getArrayI8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000c: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U16)) -> NamedExternref("Uint16Array")`.
            const ret = getArrayU16FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000d: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U32)) -> NamedExternref("Uint32Array")`.
            const ret = getArrayU32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000e: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
            const ret = getArrayU8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000f: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000010: function(arg0) {
            // Cast intrinsic for `RustStruct { name: "Texture", unique_crate_identifier: "three-js-a0e35a361a074c6d" } -> Externref`.
            const ret = Texture.__wrap(arg0);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./three_js_bg.js": import0,
    };
}

const __wbgSuperSkip = Symbol('wasm-bindgen.super-skip');
function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true__253(arg0, arg1, arg2) {
    wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a59da33573b70d13___features__gen_WheelEvent__WheelEvent______true__253(arg0, arg1, arg2);
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true__255(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_2c85b87f5ee29121___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true__255(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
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
const AmbientLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_ambientlight_free(tok.__wbg_ptr_AmbientLight >>> 0, 1);
wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const AnimationActionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_animationaction_free(ptr, 1));
const AnimationClipFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_animationclip_free(ptr, 1));
const AnimationMixerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_animationmixer_free(ptr, 1));
const BoxGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_boxgeometry_free(tok.__wbg_ptr_BoxGeometry >>> 0, 1);
wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const BufferGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const CylinderGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_cylindergeometry_free(tok.__wbg_ptr_CylinderGeometry >>> 0, 1);
wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const DirectionalLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_directionallight_free(tok.__wbg_ptr_DirectionalLight >>> 0, 1);
wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const EffectComposerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_effectcomposer_free(ptr, 1));
const GLTFLoaderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_gltfloader_free(ptr, 1));
const GroupFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_group_free(tok.__wbg_ptr_Group >>> 0, 1);
wasm.__wbg_object3d_free(tok.__wbg_ptr_Object3D >>> 0, 1);
});
const HemisphereLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_hemispherelight_free(tok.__wbg_ptr_HemisphereLight >>> 0, 1);
wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const InstancedMeshFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_instancedmesh_free(ptr, 1));
const LightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const MaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_material_free(tok.__wbg_ptr_Material >>> 0, 1);
});
const MeshFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_mesh_free(ptr, 1));
const MeshBasicMaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_meshbasicmaterial_free(tok.__wbg_ptr_MeshBasicMaterial >>> 0, 1);
wasm.__wbg_material_free(tok.__wbg_ptr_Material >>> 0, 1);
});
const MeshPhysicalMaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_meshphysicalmaterial_free(tok.__wbg_ptr_MeshPhysicalMaterial >>> 0, 1);
wasm.__wbg_material_free(tok.__wbg_ptr_Material >>> 0, 1);
});
const MeshStandardMaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_meshstandardmaterial_free(tok.__wbg_ptr_MeshStandardMaterial >>> 0, 1);
wasm.__wbg_material_free(tok.__wbg_ptr_Material >>> 0, 1);
});
const Object3DFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_object3d_free(tok.__wbg_ptr_Object3D >>> 0, 1);
});
const OrbitControlsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_orbitcontrols_free(ptr, 1));
const OutputPassFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_outputpass_free(ptr, 1));
const PerspectiveCameraFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_perspectivecamera_free(ptr, 1));
const PlaneGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_planegeometry_free(tok.__wbg_ptr_PlaneGeometry >>> 0, 1);
wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const PointLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_pointlight_free(tok.__wbg_ptr_PointLight >>> 0, 1);
wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const RaycasterFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_raycaster_free(ptr, 1));
const SceneFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_scene_free(ptr, 1));
const ShaderMaterialFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_shadermaterial_free(tok.__wbg_ptr_ShaderMaterial >>> 0, 1);
wasm.__wbg_material_free(tok.__wbg_ptr_Material >>> 0, 1);
});
const SphereGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_spheregeometry_free(tok.__wbg_ptr_SphereGeometry >>> 0, 1);
wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const SpotLightFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_spotlight_free(tok.__wbg_ptr_SpotLight >>> 0, 1);
wasm.__wbg_light_free(tok.__wbg_ptr_Light >>> 0, 1);
});
const TextureFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_texture_free(ptr, 1));
const TextureLoaderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_textureloader_free(ptr, 1));
const TorusGeometryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry((tok) => { wasm.__wbg_torusgeometry_free(tok.__wbg_ptr_TorusGeometry >>> 0, 1);
wasm.__wbg_buffergeometry_free(tok.__wbg_ptr_BufferGeometry >>> 0, 1);
});
const UnrealBloomPassFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_unrealbloompass_free(ptr, 1));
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

function getArrayI16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayI32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayI8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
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

function getArrayU16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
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

let cachedInt16ArrayMemory0 = null;
function getInt16ArrayMemory0() {
    if (cachedInt16ArrayMemory0 === null || cachedInt16ArrayMemory0.byteLength === 0) {
        cachedInt16ArrayMemory0 = new Int16Array(wasm.memory.buffer);
    }
    return cachedInt16ArrayMemory0;
}

let cachedInt32ArrayMemory0 = null;
function getInt32ArrayMemory0() {
    if (cachedInt32ArrayMemory0 === null || cachedInt32ArrayMemory0.byteLength === 0) {
        cachedInt32ArrayMemory0 = new Int32Array(wasm.memory.buffer);
    }
    return cachedInt32ArrayMemory0;
}

let cachedInt8ArrayMemory0 = null;
function getInt8ArrayMemory0() {
    if (cachedInt8ArrayMemory0 === null || cachedInt8ArrayMemory0.byteLength === 0) {
        cachedInt8ArrayMemory0 = new Int8Array(wasm.memory.buffer);
    }
    return cachedInt8ArrayMemory0;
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

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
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

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedInt16ArrayMemory0 = null;
    cachedInt32ArrayMemory0 = null;
    cachedInt8ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('three_js_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
