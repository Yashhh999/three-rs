/* tslint:disable */
/* eslint-disable */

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
 * The `#[wasm_bindgen(start)]` entry point.
 */
export function start(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly load_glb_file: (a: number, b: number) => void;
    readonly start: () => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___f64______true_: (a: number, b: number, c: number) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_8b450a512bc60e2e___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_8b450a512bc60e2e___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__10: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___sys__JsNullable_wgpu_8b450a512bc60e2e___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_83c7fe8d824aec2c___JsError___true__11: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__8: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___wasm_bindgen_83c7fe8d824aec2c___JsValue______true__9: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___web_sys_8e0df9207396d23a___features__gen_DragEvent__DragEvent______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_83c7fe8d824aec2c___convert__closures_____invoke___web_sys_8e0df9207396d23a___features__gen_DragEvent__DragEvent______true__7: (a: number, b: number, c: any) => void;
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
