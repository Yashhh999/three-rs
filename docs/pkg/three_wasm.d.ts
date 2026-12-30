/* tslint:disable */
/* eslint-disable */

/**
 * Chroma subsampling format
 */
export enum ChromaSampling {
    /**
     * Both vertically and horizontally subsampled.
     */
    Cs420 = 0,
    /**
     * Horizontally subsampled.
     */
    Cs422 = 1,
    /**
     * Not subsampled.
     */
    Cs444 = 2,
    /**
     * Monochrome.
     */
    Cs400 = 3,
}

/**
 * Returns the active animation state as JSON (`count`, `clips`, `active`,
 * `playing`, `time`, `duration`). Polled by the page's scrubber.
 */
export function animation_state(): string;

/**
 * Returns whether auto-rotate is enabled.
 */
export function auto_orbit(): boolean;

/**
 * Returns the active rendering backend (`"WebGPU"` or `"WebGL2 fallback"`).
 *
 * Exposed for HUD / smoke-test use; returns `"uninitialised"` before the
 * renderer is created.
 */
export function backend_name(): string;

/**
 * Returns the tone-mapping exposure.
 */
export function exposure(): number;

/**
 * Returns whether the grid floor is visible.
 */
export function grid_enabled(): boolean;

/**
 * Returns the inspector drawer's JSON document (hierarchy, stats, materials,
 * animation). Polled by the page while the drawer is open.
 */
export function inspector_json(): string;

/**
 * Loads a glTF / GLB model from raw bytes and switches the demo to the model
 * view. Exposed to JavaScript as `load_glb_file(bytes)`.
 *
 * `bytes` is the full file contents (JSON glTF or binary GLB). Malformed
 * assets surface a friendly message in the drop-zone status line instead of
 * panicking.
 */
export function load_glb_file(bytes: Uint8Array | number[]): void;

/**
 * Returns the active render mode (`0..=4`).
 */
export function render_mode(): number;

/**
 * Restores the active scene's initial camera rig (exposed to JS as
 * `reset_camera`, wired to the `R` key).
 */
export function reset_camera(): void;

/**
 * Reads back the current frame as tightly-packed RGBA8 bytes (async).
 *
 * Exposed to JS as `screenshot() -> Promise<{ width, height, data }>`; the
 * page encodes the bytes into a PNG via a 2D canvas. The readback is
 * asynchronous (`buffer.map_async` + a JS `Promise`): a synchronous
 * `device.poll(wait_indefinitely)` would deadlock the browser main thread,
 * whose event loop is the only thing that can deliver the map completion.
 * Rejects (or resolves `null`) when the renderer is not ready.
 */
export function screenshot(): Promise<any>;

/**
 * Selects the active animation clip (exposed to JS as `set_active_clip`).
 */
export function set_active_clip(index: number): void;

/**
 * Plays or pauses the active animation (exposed to JS as
 * `set_animation_playing`).
 */
export function set_animation_playing(playing: boolean): void;

/**
 * Scrubs the active animation to `seconds` (exposed to JS as
 * `set_animation_time`).
 */
export function set_animation_time(seconds: number): void;

/**
 * Sets auto-rotate (exposed to JS as `set_auto_orbit`).
 */
export function set_auto_orbit(enabled: boolean): void;

/**
 * Sets the tone-mapping exposure (exposed to JS as `set_exposure`).
 */
export function set_exposure(value: number): void;

/**
 * Shows or hides the grid floor (exposed to JS as `set_grid`).
 */
export function set_grid(enabled: boolean): void;

/**
 * Sets the render mode (exposed to JS as `set_render_mode`).
 */
export function set_render_mode(mode: number): void;

/**
 * The `#[wasm_bindgen(start)]` entry point.
 */
export function start(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly animation_state: () => [number, number];
    readonly auto_orbit: () => number;
    readonly backend_name: () => [number, number];
    readonly exposure: () => number;
    readonly grid_enabled: () => number;
    readonly inspector_json: () => [number, number];
    readonly load_glb_file: (a: number, b: number) => void;
    readonly render_mode: () => number;
    readonly reset_camera: () => void;
    readonly screenshot: () => any;
    readonly set_active_clip: (a: number) => void;
    readonly set_animation_playing: (a: number) => void;
    readonly set_animation_time: (a: number) => void;
    readonly set_auto_orbit: (a: number) => void;
    readonly set_exposure: (a: number) => void;
    readonly set_grid: (a: number) => void;
    readonly set_render_mode: (a: number) => void;
    readonly start: () => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___f64______true_: (a: number, b: number, c: number) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined___js_sys_cdf50150c5521ac0___Function_fn_wasm_bindgen_c333afe6b8851316___JsValue_____wasm_bindgen_c333afe6b8851316___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_d3f6742ee5860886___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wasm_bindgen_c333afe6b8851316___sys__JsNullable_wgpu_d3f6742ee5860886___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true__28: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___wgpu_d3f6742ee5860886___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_6a51abefd5362b2___result__Result_____wasm_bindgen_c333afe6b8851316___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a6bb582f28d673bc___features__gen_DragEvent__DragEvent______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a6bb582f28d673bc___features__gen_Event__Event______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a6bb582f28d673bc___features__gen_MessageEvent__MessageEvent______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a6bb582f28d673bc___features__gen_WheelEvent__WheelEvent______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_c333afe6b8851316___convert__closures_____invoke___web_sys_a6bb582f28d673bc___features__gen_WheelEvent__WheelEvent______true__26: (a: number, b: number, c: any) => void;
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
