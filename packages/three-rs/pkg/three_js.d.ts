/* tslint:disable */
/* eslint-disable */

/**
 * A handle to one action inside an [`AnimationMixer`] (Three.js
 * `AnimationAction`). Mutations write through to the mixer's authoritative
 * copy.
 */
export class AnimationAction {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Returns `true` when playback clamps on the last frame.
     */
    clamp_when_finished(): boolean;
    /**
     * Frees the action handle (the mixer keeps the authoritative copy until
     * `dispose`).
     */
    dispose(): void;
    /**
     * Returns `true` when the action is enabled.
     */
    enabled(): boolean;
    /**
     * Starts a fade-in over `duration` seconds.
     */
    fade_in(duration: number): void;
    /**
     * Starts a fade-out over `duration` seconds.
     */
    fade_out(duration: number): void;
    /**
     * Returns `true` when the action is running.
     */
    is_running(): boolean;
    /**
     * Returns `true` when the action is scheduled on a mixer.
     */
    is_scheduled(): boolean;
    /**
     * The loop mode as a numeric constant.
     */
    loop_mode(): number;
    /**
     * Returns `true` when the action is paused.
     */
    paused(): boolean;
    /**
     * Starts the action.
     */
    play(): void;
    /**
     * The number of repetitions.
     */
    repetitions(): number;
    /**
     * Resets the action to its initial state.
     */
    reset(): void;
    /**
     * Sets whether playback pauses on the last frame.
     */
    set_clamp_when_finished(clamp: boolean): void;
    /**
     * Sets the effective time scale.
     */
    set_effective_time_scale(time_scale: number): void;
    /**
     * Sets the effective weight in `[0, 1]`.
     */
    set_effective_weight(weight: number): void;
    /**
     * Sets the enabled flag.
     */
    set_enabled(enabled: boolean): void;
    /**
     * Sets the loop mode (`2200` once, `2201` repeat, `2202` ping-pong).
     */
    set_loop(mode: number, repetitions: number): void;
    /**
     * Sets the paused flag.
     */
    set_paused(paused: boolean): void;
    /**
     * Sets the local action time.
     */
    set_time(time: number): void;
    /**
     * Stops the action.
     */
    stop(): void;
    /**
     * The local action time in seconds.
     */
    time(): number;
    /**
     * The effective time scale.
     */
    time_scale(): number;
    /**
     * The effective weight.
     */
    weight(): number;
}

/**
 * A reusable set of keyframe tracks (Three.js `AnimationClip`).
 */
export class AnimationClip {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Appends a keyframe track. `value_size` is 1 (number), 3 (color/vector),
     * 4 (quaternion) or any other vector width.
     */
    add_track(name: string, times: Float32Array, values: Float32Array, value_size: number): void;
    /**
     * Frees the clip.
     */
    dispose(): void;
    /**
     * The clip duration in seconds.
     */
    duration(): number;
    /**
     * The clip name.
     */
    name(): string;
    /**
     * Creates an empty clip with the given name.
     */
    constructor(name: string);
    /**
     * The number of tracks.
     */
    track_count(): number;
    /**
     * The clip UUID (hex string).
     */
    uuid(): string;
}

/**
 * A player for animations on a scene object (Three.js `AnimationMixer`).
 *
 * When created with [`with_root`](AnimationMixer::with_root) the mixer
 * captures the scene that owns the root and writes the animated values back
 * into the scene graph on [`update`](AnimationMixer::update) /
 * [`set_time`](AnimationMixer::set_time).
 */
export class AnimationMixer {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The number of actions ever created.
     */
    action_count(): number;
    /**
     * Returns (or creates) the action for `clip`, activated eagerly.
     */
    clip_action(clip: AnimationClip): AnimationAction;
    /**
     * Frees the mixer (actions are dropped with it).
     */
    dispose(): void;
    /**
     * Creates a mixer with a null root.
     *
     * The mixer drives its actions but does not write to a scene graph (no
     * root was supplied). Use [`with_root`](AnimationMixer::with_root) to
     * animate scene objects.
     */
    constructor();
    /**
     * Sets the global mixer to a specific time.
     *
     * When the mixer was created with a root, the animated values are written
     * into the scene graph (position / rotation / scale / morph weights).
     */
    set_time(time: number): void;
    /**
     * Sets the global time scale.
     */
    set_time_scale(time_scale: number): void;
    /**
     * Deactivates all scheduled actions.
     *
     * When the mixer was created with a root, the original property values
     * are restored in the scene graph.
     */
    stop_all_action(): void;
    /**
     * The global mixer time in seconds.
     */
    time(): number;
    /**
     * The global time scale.
     */
    time_scale(): number;
    /**
     * Advances the global mixer time and updates the animation.
     *
     * When the mixer was created with a root, the animated values are written
     * into the scene graph (position / rotation / scale / morph weights).
     */
    update(delta_time: number): void;
    /**
     * Creates a mixer rooted at an attached node (the property binding root).
     *
     * The root's scene is captured so [`update`](AnimationMixer::update)
     * writes the animated values into the scene graph.
     */
    static with_root(root: Object3D): AnimationMixer;
}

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
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Adds a draw group (multi-material rendering).
     */
    add_group(start: number, count: number, material_index: number): void;
    /**
     * Centres the geometry on the origin.
     */
    center(): void;
    /**
     * Recomputes the bounding box.
     */
    compute_bounding_box(): void;
    /**
     * Recomputes the bounding sphere.
     */
    compute_bounding_sphere(): void;
    /**
     * Recomputes vertex normals from the position + index attributes.
     */
    compute_vertex_normals(): void;
    /**
     * Frees the geometry.
     */
    dispose(): void;
    /**
     * The number of indices (0 when non-indexed).
     */
    index_count(): number;
    /**
     * Creates an empty buffer geometry.
     */
    constructor();
    /**
     * Rotates the geometry around X by `angle` radians.
     */
    rotate_x(angle: number): void;
    /**
     * Scales the geometry.
     */
    scale(x: number, y: number, z: number): void;
    /**
     * Sets a `float32` vertex attribute (`item_size` components per vertex).
     */
    set_attribute_f32(name: string, data: Float32Array, item_size: number): void;
    /**
     * Sets a `uint16` vertex attribute.
     */
    set_attribute_u16(name: string, data: Uint16Array, item_size: number): void;
    /**
     * Sets a `uint32` vertex attribute.
     */
    set_attribute_u32(name: string, data: Uint32Array, item_size: number): void;
    /**
     * Sets the draw range (`count == u32::MAX` means "draw all").
     */
    set_draw_range(start: number, count: number): void;
    /**
     * Sets the index buffer from a `Uint16Array`.
     */
    set_index_u16(data: Uint16Array): void;
    /**
     * Sets the index buffer from a `Uint32Array` (u16/u32 chosen automatically).
     */
    set_index_u32(data: Uint32Array): void;
    /**
     * Translates the geometry by `(x, y, z)`.
     */
    translate(x: number, y: number, z: number): void;
    /**
     * The number of vertices.
     */
    vertex_count(): number;
}

/**
 * A cylinder geometry along the Y axis (extends [`BufferGeometry`]).
 */
export class CylinderGeometry extends BufferGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a cylinder (radiusTop, radiusBottom, height, radialSegments,
     * heightSegments, openEnded, thetaStart, thetaLength).
     *
     * Every argument is optional (Three.js defaults: 1, 1, 1, 32, 1, false,
     * 0, 2π).
     */
    constructor(radius_top?: number | null, radius_bottom?: number | null, height?: number | null, radial_segments?: number | null, height_segments?: number | null, open_ended?: boolean | null, theta_start?: number | null, theta_length?: number | null);
}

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
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Appends an Unreal bloom pass and returns its index.
     */
    add_bloom_pass(strength: number, radius: number, threshold: number): number;
    /**
     * Appends an output (tone mapping + colour space) pass and returns its index.
     */
    add_output_pass(): number;
    /**
     * Frees the composer GPU resources.
     */
    dispose(): void;
    /**
     * Creates a composer for `renderer`, rendering `scene` with `camera`.
     *
     * The scene render pass is inserted at index 0; add bloom / output passes
     * with [`EffectComposer::add_bloom_pass`] / [`EffectComposer::add_output_pass`].
     */
    constructor(renderer: WebGPURenderer, scene: Scene, camera: PerspectiveCamera);
    /**
     * The number of passes in the chain.
     */
    pass_count(): number;
    /**
     * Removes the pass at `index`.
     */
    remove_pass(index: number): void;
    /**
     * Runs the pass chain (does not present; use
     * `renderer.renderComposed` for a full frame).
     */
    render(delta: number): void;
    /**
     * Enables/disables the pass at `index`.
     */
    set_pass_enabled(index: number, enabled: boolean): void;
    /**
     * Sets the device pixel ratio and resizes.
     */
    set_pixel_ratio(pixel_ratio: number): void;
    /**
     * Resizes the ping-pong buffers and every pass.
     */
    set_size(width: number, height: number): void;
}

/**
 * glTF loader (byte-slice parse, works on wasm32).
 */
export class GLTFLoader {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the loader (no-op; the loader holds no resources). Three.js parity.
     */
    dispose(): void;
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
     * Frees the instanced mesh's arena slot. A second call is a safe no-op.
     */
    dispose(): void;
    /**
     * Creates an instanced mesh of `count` instances of any geometry.
     *
     * Returns a `JsValue` error when `count * 16` does not fit in memory
     * instead of aborting the WASM module.
     */
    constructor(geometry: BufferGeometry, material: Material, count: number);
    /**
     * Returns `true` when shadow receiving is enabled.
     */
    receive_shadow(): boolean;
    /**
     * Sets one instance's colour (`0xRRGGBB`), Three.js `setColorAt` parity.
     *
     * Works before or after the mesh is added to a scene; the colour is
     * uploaded as the `instanceColor` attribute.
     */
    set_color_at(index: number, hex: number): void;
    /**
     * Uploads all instance colours from a single `Float32Array` (3 floats per
     * instance, linear RGB), mirroring `setMatricesFromFloat32Array`.
     */
    set_colors_from_float32_array(data: Float32Array): void;
    /**
     * **Zero-bottleneck:** uploads all instance matrices from a single
     * `Float32Array` (16 floats per instance, column-major) in ONE copy.
     *
     * Returns a `JsValue` error for oversized arrays instead of panicking WASM
     * memory; a trailing partial matrix is ignored by `count`.
     */
    set_matrices_from_float32_array(data: Float32Array): void;
    /**
     * Positions the whole instanced field.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Enables/disables shadow receiving (API parity).
     */
    set_receive_shadow(receive: boolean): void;
    /**
     * Rotates the instanced field (Euler radians).
     */
    set_rotation(x: number, y: number, z: number): void;
    /**
     * Sets a uniform scale.
     */
    set_scale(s: number): void;
    /**
     * Sets visibility.
     */
    set_visible(visible: boolean): void;
}

/**
 * The light base class (Three.js `Light`).
 *
 * Holds the shared [`LightNode`]; the concrete lights extend it and add their
 * typed parameters.
 */
export class Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Returns `true` when the light casts shadows.
     */
    cast_shadow(): boolean;
    /**
     * Frees the light's arena slot. A second call is a safe no-op.
     */
    dispose(): void;
    /**
     * Creates a default (white ambient) light.
     */
    constructor();
    /**
     * Enables/disables shadow casting.
     */
    set_cast_shadow(cast: boolean): void;
    /**
     * Sets the light colour (`0xRRGGBB`).
     */
    set_color(color: number): void;
    /**
     * Sets the light intensity.
     */
    set_intensity(intensity: number): void;
    /**
     * Sets the light position.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Sets the shadow depth bias (Three.js `light.shadow.bias`).
     */
    set_shadow_bias(bias: number): void;
    /**
     * Sets the shadow camera frustum (Three.js `light.shadow.camera`).
     */
    set_shadow_camera(near: number, far: number, left: number, right: number, top: number, bottom: number): void;
    /**
     * Sets the shadow map resolution in pixels (Three.js `light.shadow.mapSize`).
     */
    set_shadow_map_size(width: number, height: number): void;
    /**
     * Sets the shadow normal offset (Three.js `light.shadow.normalBias`).
     */
    set_shadow_normal_bias(normal_bias: number): void;
    /**
     * Sets the PCF blur radius (Three.js `light.shadow.radius`).
     */
    set_shadow_radius(radius: number): void;
}

/**
 * The material base class (Three.js `Material`).
 *
 * Holds the concrete engine material; the subclasses (`MeshStandardMaterial`,
 * `MeshBasicMaterial`, `MeshPhysicalMaterial`, `ShaderMaterial`) extend it and
 * add their typed setters.
 */
export class Material {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the material.
     */
    dispose(): void;
    /**
     * Creates a default (white standard) material.
     */
    constructor();
    /**
     * Binds an emissive map (must be added to the scene first).
     *
     * The renderer samples it at the fragment UV and multiplies it by the
     * material's emissive colour × intensity (Three.js `emissiveMap`
     * parity). Materials without one sample a white fallback, so
     * `emissive * white == emissive`.
     */
    set_emissive_map(texture: Texture): void;
    /**
     * Binds an environment map (must be added to the scene first).
     *
     * The renderer prefilters the equirectangular texture into a mip chain
     * and lights `MeshStandardMaterial` / `MeshPhysicalMaterial` with it
     * (diffuse irradiance + roughness-selected specular radiance).
     */
    set_env_map(texture: Texture): void;
    /**
     * Sets the environment-map intensity (default `1.0`).
     */
    set_env_map_intensity(intensity: number): void;
    /**
     * Binds a colour map (must be added to the scene first).
     */
    set_map(texture: Texture): void;
    /**
     * Sets opacity in `[0, 1]` (enables transparency when `< 1`).
     */
    set_opacity(opacity: number): void;
    /**
     * Sets wireframe rendering.
     */
    set_wireframe(wireframe: boolean): void;
}

/**
 * A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
 *
 * The constructor accepts any [`BufferGeometry`] (including the procedural
 * primitives, which extend it) and any [`Material`] (including
 * `MeshStandardMaterial`, `MeshBasicMaterial`, `MeshPhysicalMaterial` and
 * `ShaderMaterial`, which extend it).
 */
export class Mesh {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the mesh's arena slot. A second call is a safe no-op.
     */
    dispose(): void;
    /**
     * Points the mesh at `(x, y, z)` in world space.
     */
    look_at(x: number, y: number, z: number): void;
    /**
     * Number of morph targets on this mesh (0 when not attached to a scene).
     */
    morph_target_count(): number;
    /**
     * Copies the morph target influences out as a `Float32Array`.
     */
    morph_target_influences(): Float32Array;
    /**
     * Creates a mesh from any geometry + material.
     */
    constructor(geometry: BufferGeometry, material: Material);
    /**
     * Returns `true` when shadow receiving is enabled.
     */
    receive_shadow(): boolean;
    /**
     * Sets the instance count (for instanced rendering).
     */
    set_instance_count(count: number): void;
    /**
     * Sets one morph target influence (Three.js `morphTargetInfluences[i]`).
     *
     * Grows the influence vector with zeros when `index` is past the end.
     */
    set_morph_target_influence(index: number, value: number): void;
    /**
     * Replaces the morph target influences from a `Float32Array`.
     */
    set_morph_target_influences(data: Float32Array): void;
    /**
     * Sets the mesh name.
     */
    set_name(name: string): void;
    /**
     * Positions the mesh at `(x, y, z)`.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Enables/disables shadow receiving (API parity; the renderer applies
     * shadows to every object).
     */
    set_receive_shadow(receive: boolean): void;
    /**
     * Rotates the mesh (Euler radians).
     */
    set_rotation(x: number, y: number, z: number): void;
    /**
     * Sets a uniform scale.
     */
    set_scale(s: number): void;
    /**
     * Sets a non-uniform scale.
     */
    set_scale_xyz(x: number, y: number, z: number): void;
    /**
     * Sets visibility.
     */
    set_visible(visible: boolean): void;
    /**
     * Returns `true` when the mesh is visible.
     */
    visible(): boolean;
}

/**
 * An unlit material (extends [`Material`], Three.js `MeshBasicMaterial`).
 */
export class MeshBasicMaterial extends Material {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a basic material (`color` is `0xRRGGBB`).
     */
    constructor(color: number);
    /**
     * Sets the colour (`0xRRGGBB`).
     */
    set_color(color: number): void;
}

/**
 * A physically based material with clearcoat / transmission / sheen (extends
 * [`Material`], Three.js `MeshPhysicalMaterial`).
 */
export class MeshPhysicalMaterial extends Material {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a physical material (`color` is `0xRRGGBB`).
     */
    constructor(color: number, roughness: number, metalness: number);
    /**
     * Sets the clearcoat layer intensity in `[0, 1]`.
     */
    set_clearcoat(clearcoat: number): void;
    /**
     * Sets the clearcoat roughness.
     */
    set_clearcoat_roughness(roughness: number): void;
    /**
     * Sets the colour (`0xRRGGBB`).
     */
    set_color(color: number): void;
    /**
     * Sets the emissive colour (`0xRRGGBB`).
     */
    set_emissive(color: number): void;
    /**
     * Sets the emissive intensity.
     */
    set_emissive_intensity(intensity: number): void;
    /**
     * Sets the index of refraction.
     */
    set_ior(ior: number): void;
    /**
     * Sets metalness in `[0, 1]`.
     */
    set_metalness(metalness: number): void;
    /**
     * Sets roughness in `[0, 1]`.
     */
    set_roughness(roughness: number): void;
    /**
     * Sets the sheen intensity in `[0, 1]`.
     */
    set_sheen(sheen: number): void;
    /**
     * Sets the volume thickness for transmission.
     */
    set_thickness(thickness: number): void;
    /**
     * Sets optical transmission in `[0, 1]` (glass).
     */
    set_transmission(transmission: number): void;
}

/**
 * A standard PBR material (extends [`Material`]).
 */
export class MeshStandardMaterial extends Material {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
     */
    constructor(color: number, roughness: number, metalness: number);
    /**
     * Sets the colour (`0xRRGGBB`).
     */
    set_color(color: number): void;
    /**
     * Sets the emissive colour (`0xRRGGBB`).
     */
    set_emissive(color: number): void;
    /**
     * Sets the emissive intensity.
     */
    set_emissive_intensity(intensity: number): void;
    /**
     * Sets metalness in `[0, 1]`.
     */
    set_metalness(metalness: number): void;
    /**
     * Sets roughness in `[0, 1]`.
     */
    set_roughness(roughness: number): void;
}

/**
 * A plain scene-graph node (Three.js `Object3D`).
 *
 * The transform / hierarchy surface is shared with [`Group`] (which extends
 * this class). Children that are not `Object3D`s (meshes, cameras, lights) are
 * added with the typed `addMesh` / `addCamera` / `addLight` methods.
 */
export class Object3D {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Adds a [`crate::PerspectiveCamera`] as a child of this node.
     */
    add_camera(child: PerspectiveCamera): void;
    /**
     * Adds `child` (an `Object3D` or `Group`) as a child of this node.
     */
    add(child: Object3D): void;
    /**
     * Adds an [`crate::InstancedMesh`] as a child of this node.
     */
    add_instanced_mesh(child: InstancedMesh): void;
    /**
     * Adds a [`crate::Light`] (any light kind) as a child of this node.
     */
    add_light(child: Light): void;
    /**
     * Adds a [`crate::Mesh`] as a child of this node.
     */
    add_mesh(child: Mesh): void;
    /**
     * Returns the number of children.
     */
    child_count(): number;
    /**
     * Frees the node's arena slot. A second call is a safe no-op.
     */
    dispose(): void;
    /**
     * Points the node at `(x, y, z)` in world space.
     */
    look_at(x: number, y: number, z: number): void;
    /**
     * Number of morph targets on the underlying mesh (0 when not a mesh).
     */
    morph_target_count(): number;
    /**
     * Copies the morph target influences out as a `Float32Array`.
     */
    morph_target_influences(): Float32Array;
    /**
     * Returns the node name.
     */
    name(): string;
    /**
     * Creates an unattached node; add it with `scene.addObject(node)`.
     */
    constructor();
    /**
     * Removes this node from its parent (the subtree stays intact).
     */
    remove(): void;
    /**
     * Sets one morph target influence (Three.js `morphTargetInfluences[i]`).
     *
     * Grows the influence vector with zeros when `index` is past the end; a
     * no-op for non-mesh nodes.
     */
    set_morph_target_influence(index: number, value: number): void;
    /**
     * Replaces the morph target influences from a `Float32Array`.
     */
    set_morph_target_influences(data: Float32Array): void;
    /**
     * Sets the node name (usable with `scene.getObjectByName`).
     */
    set_name(name: string): void;
    /**
     * Sets the local position.
     */
    set_position(x: number, y: number, z: number): void;
    /**
     * Sets the local Euler rotation (radians, XYZ order).
     */
    set_rotation(x: number, y: number, z: number): void;
    /**
     * Sets a non-uniform local scale.
     */
    set_scale(x: number, y: number, z: number): void;
    /**
     * Sets a uniform local scale.
     */
    set_scale_uniform(s: number): void;
    /**
     * Sets visibility.
     */
    set_visible(visible: boolean): void;
    /**
     * Visits this node and every descendant depth-first, calling `callback`
     * with an `Object3D` view of each node (Three.js `traverse`).
     */
    traverse(callback: Function): void;
    /**
     * Returns `true` when the node is visible.
     */
    visible(): boolean;
    /**
     * Returns the world position as `[x, y, z]`.
     */
    world_position(): Float32Array;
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
 * An output pass (Three.js `OutputPass`): tone mapping + colour-space
 * conversion, usually the last pass in the chain.
 */
export class OutputPass {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the pass.
     */
    dispose(): void;
    /**
     * Creates an output pass (no tone mapping, sRGB output, exposure 1).
     */
    constructor();
    /**
     * Sets the tone-mapping exposure multiplier.
     */
    set_exposure(exposure: number): void;
    /**
     * Sets the output colour space (`true` = sRGB, `false` = linear).
     */
    set_output_color_space(srgb: boolean): void;
    /**
     * Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
     * `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
     */
    set_tone_mapping(mode: number): void;
}

/**
 * A perspective camera.
 */
export class PerspectiveCamera {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the camera's arena slot. A second call is a safe no-op.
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
 * A plane geometry facing +Z (extends [`BufferGeometry`]).
 */
export class PlaneGeometry extends BufferGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a plane geometry (width, height, width/height segments).
     *
     * Segment counts default to `1` (Three.js parity).
     */
    constructor(width: number, height: number, width_segments?: number | null, height_segments?: number | null);
}

/**
 * A point light (radiates in all directions from a position).
 */
export class PointLight extends Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a point light (`color` is `0xRRGGBB`, intensity ~1).
     */
    constructor(color: number, intensity: number, distance: number, decay: number);
    /**
     * Sets the decay exponent.
     */
    set_decay(decay: number): void;
    /**
     * Sets the distance falloff (0 = no cutoff).
     */
    set_distance(distance: number): void;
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
     *
     * Returns a `JsValue` error for oversized `Float32Array` inputs instead of
     * panicking WASM memory.
     */
    intersect_batch(origins: Float32Array, dirs: Float32Array): Float32Array;
    /**
     * Single-ray convenience: returns the nearest hit distance or `-1`.
     */
    intersect_ray(origin: Float32Array, dir: Float32Array): number;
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
     * Adds a [`Group`] node to the scene root.
     */
    add_group(group: Group): void;
    /**
     * Adds an [`InstancedMesh`].
     */
    add_instanced(mesh: InstancedMesh): void;
    /**
     * Adds a [`Light`] (any light kind) to the scene.
     */
    add_light(light: Light): void;
    /**
     * Adds an [`Object3D`] node to the scene root.
     */
    add_object(object: Object3D): void;
    /**
     * Adds a [`Texture`] to the scene's texture arena so materials can bind it.
     */
    add_texture(texture: Texture): void;
    /**
     * Creates a camera positioned to view the scene (a convenience).
     */
    create_camera(fov: number, aspect: number, near: number, far: number): PerspectiveCamera;
    /**
     * Creates and attaches an empty [`Group`] (convenience).
     */
    create_group(): Group;
    /**
     * Frees the whole scene graph (all arena slots) and invalidates wrappers.
     */
    dispose(): void;
    /**
     * Returns the first object in the scene whose name matches
     * (`getObjectByName`), or `null`.
     */
    get_object_by_name(name: string): Object3D | undefined;
    /**
     * Number of live meshes currently in the scene.
     */
    mesh_count(): number;
    /**
     * Creates an empty scene.
     */
    constructor();
    /**
     * Number of objects currently in the scene graph.
     */
    object_count(): number;
    /**
     * Sets the background colour (`0xRRGGBB`).
     */
    set_background(hex: number): void;
    /**
     * Sets linear fog (`color` is `0xRRGGBB`, near/far distances).
     */
    set_fog(hex: number, near: number, far: number): void;
    /**
     * Visits every object in the scene depth-first, calling `callback` with an
     * `Object3D` view of each node.
     */
    traverse(callback: Function): void;
}

/**
 * A custom-shader material (extends [`Material`], Three.js `ShaderMaterial`).
 *
 * Shaders are **WGSL** source strings (the engine has no GLSL frontend);
 * `projectionMatrix` / `modelViewMatrix` are prepended automatically.
 */
export class ShaderMaterial extends Material {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a shader material from WGSL vertex + fragment sources.
     */
    constructor(vertex_shader: string, fragment_shader: string);
    /**
     * Adds (or replaces) a `#define` directive.
     */
    set_define(name: string, value: string): void;
    /**
     * Replaces the fragment shader source.
     */
    set_fragment_shader(source: string): void;
    /**
     * Sets a `bool` uniform.
     */
    set_uniform_bool(name: string, value: boolean): void;
    /**
     * Sets a colour uniform (`0xRRGGBB`).
     */
    set_uniform_color(name: string, color: number): void;
    /**
     * Sets a `float` uniform (creating it when absent).
     */
    set_uniform_float(name: string, value: number): void;
    /**
     * Sets an `int` uniform.
     */
    set_uniform_int(name: string, value: number): void;
    /**
     * Sets a `mat4` uniform from 16 column-major floats.
     */
    set_uniform_mat4(name: string, data: Float32Array): void;
    /**
     * Sets a `vec3` uniform.
     */
    set_uniform_vec3(name: string, x: number, y: number, z: number): void;
    /**
     * Sets a `vec4` uniform.
     */
    set_uniform_vec4(name: string, x: number, y: number, z: number, w: number): void;
    /**
     * Replaces the vertex shader source.
     */
    set_vertex_shader(source: string): void;
}

/**
 * A sphere geometry (extends [`BufferGeometry`]).
 */
export class SphereGeometry extends BufferGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a sphere geometry (radius, width/height segments).
     */
    constructor(radius: number, width_segments: number, height_segments: number);
}

/**
 * A spotlight (a directional cone from a position).
 */
export class SpotLight extends Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a spotlight (`color` is `0xRRGGBB`, intensity ~1,
     * `angle` in radians, `penumbra` in `[0, 1]`).
     */
    constructor(color: number, intensity: number, angle: number, penumbra: number, distance: number, decay: number);
    /**
     * Sets the cone half-angle in radians.
     */
    set_angle(angle: number): void;
    /**
     * Sets the decay exponent.
     */
    set_decay(decay: number): void;
    /**
     * Sets the distance falloff (0 = no cutoff).
     */
    set_distance(distance: number): void;
    /**
     * Sets the edge softness in `[0, 1]`.
     */
    set_penumbra(penumbra: number): void;
}

/**
 * A GPU texture resource. Add it to a scene with `scene.addTexture(texture)`
 * before binding it to a material.
 */
export class Texture {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the texture (and detaches it from its scene).
     */
    dispose(): void;
    /**
     * Returns the texture name.
     */
    name(): string;
    /**
     * Creates an empty texture (no pixel data).
     */
    constructor();
    /**
     * Marks the texture as sRGB (colour maps) or linear (data maps).
     */
    set_color_space(srgb: boolean): void;
    /**
     * Sets the vertical flip flag.
     */
    set_flip_y(flip: boolean): void;
    /**
     * Sets the texture name.
     */
    set_name(name: string): void;
    /**
     * Flags the texture for re-upload (call after mutating pixel data).
     */
    set_needs_update(): void;
    /**
     * Sets the UV offset.
     */
    set_offset(x: number, y: number): void;
    /**
     * Sets the repeat factors.
     */
    set_repeat(x: number, y: number): void;
    /**
     * Sets the UV rotation in radians.
     */
    set_rotation(angle: number): void;
    /**
     * Sets clamp-to-edge wrapping on both axes.
     */
    set_wrap_clamp(): void;
    /**
     * Sets repeat wrapping on both axes.
     */
    set_wrap_repeat(): void;
}

/**
 * Loads image bytes / URLs into [`Texture`] resources (Three.js `TextureLoader`).
 */
export class TextureLoader {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the loader.
     */
    dispose(): void;
    /**
     * Decodes image bytes (PNG / JPEG / ...) into a texture.
     */
    load_from_bytes(data: Uint8Array | number[]): Texture;
    /**
     * Fetches `url` and decodes it into a texture (async).
     */
    load_from_url(url: string): Promise<Texture>;
    /**
     * Creates a texture loader.
     */
    constructor();
}

/**
 * A torus geometry (extends [`BufferGeometry`]).
 */
export class TorusGeometry extends BufferGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a torus (radius, tube, radialSegments, tubularSegments, arc).
     *
     * Every argument is optional (Three.js defaults: 1, 0.4, 12, 48, 2π).
     */
    constructor(radius?: number | null, tube?: number | null, radial_segments?: number | null, tubular_segments?: number | null, arc?: number | null);
}

/**
 * A bloom pass (Three.js `UnrealBloomPass`). Add it to an
 * [`EffectComposer`] with `composer.addPass(pass)` or use
 * `composer.addBloomPass(...)`.
 */
export class UnrealBloomPass {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Frees the pass.
     */
    dispose(): void;
    /**
     * Creates a bloom pass (`strength` ~1, `radius` in `[0, 1]`,
     * `threshold` is the luminance cutoff).
     */
    constructor(strength: number, radius: number, threshold: number);
    /**
     * Sets the bloom radius in `[0, 1]`.
     */
    set_radius(radius: number): void;
    /**
     * Sets the bloom strength.
     */
    set_strength(strength: number): void;
    /**
     * Sets the luminance threshold.
     */
    set_threshold(threshold: number): void;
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
     * Returns the number of wgpu render-pass calls issued in the last frame
     * (profiling only).
     */
    draw_path_calls(): number;
    /**
     * The drawing-buffer height.
     */
    height(): number;
    /**
     * GPU render statistics (Three.js `renderer.info` parity): draw calls,
     * triangles, points, lines, and GPU memory (geometries/textures/programs).
     */
    info(): any;
    /**
     * Async initialisation: attaches a WebGPU surface to the canvas and builds
     * the renderer. Must be awaited before `render`.
     */
    init(canvas: HTMLCanvasElement): Promise<void>;
    /**
     * Returns the per-phase millisecond breakdown of the last rendered frame
     * (`[build, stage, shadow, pass_encode, finish, submit, total]`). All
     * zero unless profiling was enabled for that frame.
     */
    last_profile_ms(): Array<any>;
    /**
     * Creates a renderer (call `await init(canvas)` before rendering).
     */
    constructor();
    /**
     * Presents the current offscreen render target to the canvas (pair with
     * `composer.render(delta)` for manual post-processing loops).
     */
    present(): void;
    /**
     * Async readback of the framebuffer as RGBA8 (Three.js
     * `readRenderTargetPixelsAsync` parity). Resolves a `Promise<Uint8Array>`.
     *
     * The wasm main thread cannot block on the GPU, so the returned promise
     * polls the device and yields to the JS event loop until the buffer
     * mapping completes.
     */
    read_pixels_async(): Promise<any>;
    /**
     * Reads back the framebuffer as RGBA8 — forces a GPU sync (Three.js
     * `readRenderTargetPixels` parity). Use for screenshots and benchmarks.
     *
     * **Wasm:** the synchronous readback deadlocks the single-threaded wasm
     * main thread (blocking `device.poll`), so this method returns an error
     * on wasm. Use [`WebGPURenderer::read_pixels_async`] instead.
     */
    read_pixels(): Uint8Array;
    /**
     * Renders `scene` through `composer` (post-processing) and presents the
     * composed frame to the canvas.
     */
    render_composed(scene: Scene, camera: PerspectiveCamera, composer: EffectComposer, delta: number): void;
    /**
     * Renders `scene` with `camera` and presents to the canvas.
     */
    render(scene: Scene, camera: PerspectiveCamera): void;
    /**
     * Sets the clear colour (`0xRRGGBB`) and alpha.
     */
    set_clear_color(hex: number, alpha: number): void;
    /**
     * Sets the output colour space (`true` = sRGB, `false` = linear).
     */
    set_output_color_space(srgb: boolean): void;
    /**
     * Enables/disables per-frame profiling (prints `[profile] ...` timing
     * lines to the console). Diagnostic helper.
     */
    set_profile_render(enabled: boolean): void;
    /**
     * Enables/disables the shadow pass (Three.js `renderer.shadowMap.enabled`).
     */
    set_shadows_enabled(enabled: boolean): void;
    /**
     * Resizes the drawing buffer (call on window resize).
     */
    set_size(width: number, height: number): void;
    /**
     * Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
     * `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
     */
    set_tone_mapping(mode: number): void;
    /**
     * Sets the tone-mapping exposure multiplier.
     */
    set_tone_mapping_exposure(exposure: number): void;
    /**
     * Returns `true` when the shadow pass is enabled.
     */
    shadows_enabled(): boolean;
    /**
     * The drawing-buffer width.
     */
    width(): number;
}

/**
 * An ambient light (uniform, unlit fill).
 */
export class AmbientLight extends Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates an ambient light (`color` is `0xRRGGBB`, intensity ~1).
     */
    constructor(color: number, intensity: number);
}

/**
 * A box geometry (extends [`BufferGeometry`]).
 */
export class BoxGeometry extends BufferGeometry {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a box geometry (width, height, depth).
     */
    constructor(width: number, height: number, depth: number);
}

/**
 * A directional light (parallel rays from a direction).
 */
export class DirectionalLight extends Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
     */
    constructor(color: number, intensity: number);
}

/**
 * A grouping node (Three.js `Group`, extends [`Object3D`]).
 */
export class Group extends Object3D {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates an unattached group; add it with `scene.addGroup(group)`.
     */
    constructor();
}

/**
 * A hemisphere light (sky / ground gradient).
 */
export class HemisphereLight extends Light {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a hemisphere light (`sky_color` / `ground_color` are `0xRRGGBB`).
     */
    constructor(sky_color: number, ground_color: number, intensity: number);
    /**
     * Sets the ground colour (`0xRRGGBB`).
     */
    set_ground_color(color: number): void;
}
