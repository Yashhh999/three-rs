#![cfg_attr(not(target_arch = "wasm32"), allow(missing_docs, reason = "native build is an empty stub; the wasm32 build carries the full docs"))]
#![cfg(target_arch = "wasm32")]
//! `three-wasm` — interactive browser demo for three-rs (WebGPU with WebGL2
//! fallback).
//!
//! A single `wasm32-unknown-unknown` `cdylib` that mounts a live, orbitable
//! WebGPU / WebGL2 scene into an HTML `<canvas>`, with a real-time HUD (FPS,
//! frame time, draw calls, triangles, adapter name, backend), a four-scene
//! switcher and a **glTF Inspector Studio**:
//!
//! * five render modes (Lit PBR, Wireframe, Normals, UV Checker, Base Color) —
//!   see [`overlay`] for the render-path split;
//! * scene controls: exposure, auto-rotate, grid floor, camera reset (`R`),
//!   PNG screenshot export;
//! * a collapsible inspector drawer: hierarchy tree, scene statistics,
//!   material list (base-color swatches + texture resolutions) and an
//!   animation clip selector with play/pause/scrub;
//! * glTF drag-and-drop (unchanged from the v0.4.0 demo).
//!
//! Everything is procedural — there are **zero external asset fetches**, so the
//! demo works offline and on GitHub Pages.
//!
//! # Entry point
//!
//! [`start`] is the `#[wasm_bindgen(start)]` entry. It installs the panic hook,
//! then drives the async setup on the browser main thread (no blocking polls):
//!
//! 1. Create a `wgpu::Instance` with WebGPU detection, attach a surface to the
//!    `<canvas>`, and build a [`WebGpuRenderer`] via the async `from_surface`
//!    constructor. When WebGPU is unavailable the instance falls back to
//!    WebGL2 automatically (see `three_wgpu::create_instance_async`).
//! 2. Build the scenes lazily, wire the scene switcher + pointer/wheel/resize
//!    handlers, and start a `requestAnimationFrame` render loop.

// `Box::new(closure) as Box<dyn FnMut(..)>` is the canonical `wasm-bindgen`
// `Closure::wrap` idiom: the unsizing coercion to a trait object is intentional
// and required (`Closure::wrap` consumes `Box<dyn FnMut>`).
#![allow(
    trivial_casts,
    reason = "wasm-bindgen Closure::wrap unsizing coercion is intentional"
)]

mod inspector;
mod model;
mod overlay;
mod scenes;

use std::cell::RefCell;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;
use web_sys::{
    Document, DragEvent, Element, File, HtmlCanvasElement, HtmlInputElement, PointerEvent, WheelEvent,
};

use serde_json::json;
use three_math::Color;
use three_wgpu::{RendererConfig, ToneMappingMode, WebGpuRenderer};

use inspector::{inspector_json as build_inspector_json, InspectorStats};
use model::{format_stats, load_model};
use overlay::{OverlayPass, OverlayState, ModeMaterials, RenderMode};
use scenes::{BuiltScene, Rig, SCENE_COUNT, SCENE_NAMES, apply_animation, apply_morph, update_camera};

/// Scene-vector index of the loaded glTF model view (right after the four
/// procedural scenes). The render loop and scene switcher treat it like any
/// other scene: `scenes[MODEL_INDEX]` is `None` until a model is loaded.
const MODEL_INDEX: usize = SCENE_COUNT;

/// Default global light intensities. These mirror `LightUniform::default()`
/// in `three-wgpu` (the renderer starts with the same values, so existing
/// scenes look identical); the Settings panel restores them on Reset.
const DEFAULT_AMBIENT: f32 = 0.45;
const DEFAULT_KEY_INTENSITY: f32 = 0.75;
const DEFAULT_FILL_INTENSITY: f32 = 0.3;
/// Default tone-mapping exposure (`renderer.toneMappingExposure`).
const DEFAULT_EXPOSURE: f32 = 1.0;

/// Application state, living on the single browser thread.
struct App {
    /// The shared GPU renderer.
    renderer: WebGpuRenderer,
    /// Lazily-built scenes (`None` until first shown).
    scenes: Vec<Option<BuiltScene>>,
    /// Active scene index.
    current: usize,
    // --- HUD elements ---
    fps_el: Element,
    ms_el: Element,
    draws_el: Element,
    tris_el: Element,
    adapter_el: Element,
    /// HUD line for the active rendering backend ("WebGPU" / "WebGL2 fallback").
    backend_el: Element,
    scene_el: Element,
    /// HUD line for the loaded model's mesh / triangle / material counts.
    model_el: Element,
    /// Display name of the loaded model (also the scene-switcher label).
    model_name: String,
    /// Drawing-buffer size.
    width: u32,
    height: u32,
    // --- timing ---
    last_time: f64,
    fps_accum: f64,
    fps_frames: u64,
    smoothed_ms: f64,
    /// Simulation clock (seconds).
    time: f64,
    // --- interaction ---
    dragging: bool,
    last_x: f64,
    last_y: f64,
    /// Auto-rotate when the user is not dragging.
    auto_orbit: bool,
    // --- settings (lighting + camera) ---
    /// Global ambient light intensity (mirrored to the renderer).
    ambient: f32,
    /// Key-light intensity.
    key_intensity: f32,
    /// Fill-light intensity.
    fill_intensity: f32,
    /// Tone-mapping exposure.
    exposure: f32,
    /// Initial (auto-framed) orbit rig per scene index, captured when the
    /// scene is first built. Fit restores the distance; `R` restores the rig.
    default_rigs: Vec<Rig>,
    /// Whether the render loop is uncapped (MessageChannel) vs smooth (rAF-paced).
    uncapped: bool,
    // --- inspector studio ---
    /// Active render mode (Lit PBR by default).
    render_mode: RenderMode,
    /// Grid floor visibility.
    grid_enabled: bool,
    /// Direct-wgpu render paths (wireframe / normals / grid).
    overlay: OverlayState,
    /// Material swaps for the unlit modes (UV Checker / Base Color).
    mode_materials: ModeMaterials,
    /// User lighting saved while an unlit mode forces flat lighting.
    saved_lighting: Option<(f32, f32, f32)>,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
    /// rAF callback used by Smooth mode to pace the loop to the display.
    static RAF_CB: RefCell<Option<Closure<dyn FnMut(f64)>>> = RefCell::new(None);
    /// Pending PNG readback resolve/reject pair (one in flight at a time).
    static SCREENSHOT_CB: RefCell<Option<(js_sys::Function, js_sys::Function)>> = RefCell::new(None);
}

/// The `#[wasm_bindgen(start)]` entry point.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    spawn_local(async {
        if let Err(error) = run().await {
            web_sys::console::error_1(&error);
            show_fallback(Some(&format!("Initialisation failed: {}", js_string(&error))));
        }
    });
}

/// Returns the active rendering backend (`"WebGPU"` or `"WebGL2 fallback"`).
///
/// Exposed for HUD / smoke-test use; returns `"uninitialised"` before the
/// renderer is created.
#[wasm_bindgen]
pub fn backend_name() -> String {
    APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or_else(|| "uninitialised".to_string(), |app| app.renderer.device.backend_name())
    })
}

/// Returns the current `window`.
fn get_window() -> Result<web_sys::Window, JsValue> {
    web_sys::window().ok_or_else(|| JsValue::from_str("no window"))
}

/// Stringifies a `JsValue` for logging (prefers its string form).
fn js_string(value: &JsValue) -> String {
    value
        .as_string()
        .unwrap_or_else(|| format!("{value:?}"))
}

/// High-resolution time in milliseconds (`performance.now()`).
fn now_ms() -> f64 {
    get_window()
        .and_then(|w| w.performance().ok_or_else(|| JsValue::from_str("no performance")))
        .map_or(0.0, |p| p.now())
}

/// Async setup: build the renderer, wire the UI, start the loop.
async fn run() -> Result<(), JsValue> {
    let window = get_window()?;
    let document = window.document().ok_or_else(|| JsValue::from_str("no document"))?;

    // 1. Find the canvas and size its drawing buffer to CSS size × DPR.
    let canvas = document
        .get_element_by_id("three-canvas")
        .ok_or_else(|| JsValue::from_str("missing #three-canvas"))?
        .dyn_into::<HtmlCanvasElement>()
        .map_err(|_| JsValue::from_str("#three-canvas is not a <canvas>"))?;
    let dpr = (window.device_pixel_ratio() as f32).max(1.0);
    let css_width = canvas.client_width().max(1) as u32;
    let css_height = canvas.client_height().max(1) as u32;
    let draw_width = (css_width as f32 * dpr) as u32;
    let draw_height = (css_height as f32 * dpr) as u32;
    canvas.set_width(draw_width);
    canvas.set_height(draw_height);

    set_loading(true);

    // 2. Create the instance + canvas surface, then the async renderer.
    //    `create_instance_async` probes WebGPU support on wasm32 and drops
    //    `Backends::BROWSER_WEBGPU` when no WebGPU adapter can be created,
    //    so the same code path yields a WebGL2 instance on browsers without
    //    WebGPU (the `webgl` feature is enabled on wasm32).
    let instance = three_wgpu::create_instance_async(wgpu::Backends::all()).await;
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
        .map_err(|error| JsValue::from_str(&format!("surface creation failed: {error:?}")))?;

    let config = RendererConfig {
        width: draw_width,
        height: draw_height,
        pixel_ratio: 1.0,
        backends: wgpu::Backends::all(),
        power_preference: wgpu::PowerPreference::HighPerformance,
        msaa_samples: 4,
        enable_shadows: true,
        enable_multidraw: true,
        shader_validation: false,
    };
    let renderer = WebGpuRenderer::from_surface(&instance, surface, config)
        .await
        .map_err(|error| JsValue::from_str(&format!("renderer init failed: {error}")))?;
    let adapter_name = {
        let name = renderer.device.adapter_name().trim();
        if !name.is_empty() {
            name.to_string()
        } else {
            // Headless / software WebGPU adapters often report an empty name.
            // Fall back to the backend + device type so the HUD is never blank.
            let info = renderer.device.info();
            format!("{:?} · {:?}", info.backend, info.device_type)
        }
    };

    // 3. Build the first scene and assemble the app state. The scene vector
    //    has one extra slot (`MODEL_INDEX`) for a dropped / picked glTF model.
    let first = scenes::build(0, draw_width, draw_height);
    // Capture each scene's initial (auto-framed) orbit rig so Fit / R can
    // restore it later. Scene 0 is built here; the rest are built lazily in
    // `switch_scene` / `load_model_named`.
    let mut default_rigs = vec![Rig::default(); SCENE_COUNT + 1];
    default_rigs[0] = first.rig;
    let mut scene_vec: Vec<Option<BuiltScene>> = (0..=SCENE_COUNT).map(|_| None).collect();
    scene_vec[0] = Some(first);

    let fps_el = get_element(&document, "hud-fps");
    let ms_el = get_element(&document, "hud-ms");
    let draws_el = get_element(&document, "hud-draws");
    let tris_el = get_element(&document, "hud-tris");
    let adapter_el = get_element(&document, "hud-adapter");
    let backend_el = get_element(&document, "hud-backend");
    let scene_el = get_element(&document, "hud-scene");
    let model_el = get_element(&document, "hud-model");

    let mut app = App {
        renderer,
        scenes: scene_vec,
        current: 0,
        fps_el,
        ms_el,
        draws_el,
        tris_el,
        adapter_el,
        backend_el,
        scene_el,
        model_el,
        model_name: String::new(),
        width: draw_width,
        height: draw_height,
        last_time: now_ms(),
        fps_accum: 0.0,
        fps_frames: 0,
        smoothed_ms: 0.0,
        time: 0.0,
        dragging: false,
        last_x: 0.0,
        last_y: 0.0,
        auto_orbit: true,
        ambient: DEFAULT_AMBIENT,
        key_intensity: DEFAULT_KEY_INTENSITY,
        fill_intensity: DEFAULT_FILL_INTENSITY,
        exposure: DEFAULT_EXPOSURE,
        default_rigs,
        uncapped: false,
        render_mode: RenderMode::Lit,
        grid_enabled: false,
        overlay: OverlayState::default(),
        mode_materials: ModeMaterials::default(),
        saved_lighting: None,
    };
    app.renderer.set_clear_color(Color::new_hex(0x0b_0b_14), 1.0);
    // v0.4.0: vsync OFF by default (uncapped) — the user asked for it.
    app.renderer.set_vsync(false);
    // Linear tone mapping makes the exposure slider meaningful (the post pass
    // multiplies the HDR colour by the exposure before the sRGB encode).
    app.renderer.set_tone_mapping(ToneMappingMode::Linear);
    app.renderer.set_tone_mapping_exposure(DEFAULT_EXPOSURE);
    set_text(&app.adapter_el, &adapter_name);
    set_text(&app.backend_el, &app.renderer.device.backend_name());
    set_text(&app.scene_el, SCENE_NAMES[0]);
    set_text(&app.model_el, "—");
    update_hud_static(&app);

    APP.with(|slot| *slot.borrow_mut() = Some(app));

    // 4. Wire the UI (scene switcher, pointer/wheel orbit, resize,
    //    camera controls, settings panel, glTF drop-zone, inspector studio).
    wire_scene_switcher(&document);
    wire_pointer(&canvas, &window);
    wire_resize(&canvas, &window);
    wire_loop();
    wire_zoom_controls();
    wire_settings();
    wire_gltf(&document);
    wire_render_modes(&document);
    wire_studio_controls(&document);

    set_loading(false);
    hide_fallback();

    // 5. Start the render loop.
    start_render_loop();
    Ok(())
}

/// Starts the **uncapped** render loop, driven by a `MessageChannel` (not rAF).
///
/// `requestAnimationFrame` fires at most once per display frame (e.g. 144 Hz),
/// which caps the FPS counter at the refresh rate regardless of vsync. A
/// `MessageChannel` loop yields to the event loop (so the page stays
/// responsive) but runs as fast as the renderer can, so the HUD shows the
/// engine's *true* throughput. Presents are non-blocking: when the compositor
/// is busy `get_current_texture` returns `Timeout` and the frame is skipped, so
/// the canvas still updates at the display rate while the FPS counter reflects
/// render throughput.
fn start_render_loop() {
    let Ok(channel) = web_sys::MessageChannel::new() else {
        return;
    };
    let port1 = channel.port1();
    let port2 = channel.port2();

    // Smooth-mode rAF callback: resumes the loop on the next *display* frame
    // (compositor-synced). This paces to the real refresh rate (e.g. 144 Hz),
    // not a fixed ~60 FPS timer, and yields the CPU so input stays responsive.
    let port2_raf = port2.clone();
    let raf_cb = Closure::wrap(Box::new(move |_t: f64| {
        let _ = port2_raf.post_message(&JsValue::NULL);
    }) as Box<dyn FnMut(f64)>);
    let raf_fn: js_sys::Function = raf_cb.as_ref().unchecked_ref::<js_sys::Function>().clone();
    RAF_CB.with(|r| *r.borrow_mut() = Some(raf_cb));

    let port2_cb = port2.clone();
    let closure = Closure::wrap(Box::new(move |_event: web_sys::MessageEvent| {
        let uncapped = APP.with(|slot| slot.borrow().as_ref().is_none_or(|a| a.uncapped));
        render_frame();
        if uncapped {
            // Uncapped: reschedule immediately (max render throughput).
            let _ = port2_cb.post_message(&JsValue::NULL);
        } else if let Ok(window) = get_window() {
            // Smooth: pace to the display via rAF (compositor-synced, low CPU).
            let _ = window.request_animation_frame(&raf_fn);
        }
    }) as Box<dyn FnMut(web_sys::MessageEvent)>);
    port1.set_onmessage(Some(closure.as_ref().unchecked_ref()));
    let _ = port2.post_message(&JsValue::NULL);
    closure.forget();
}

/// Renders one frame and updates the HUD.
fn render_frame() {
    let now = now_ms();
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        let dt_ms = now - app.last_time;
        app.last_time = now;
        if dt_ms > 0.0 && dt_ms < 1000.0 {
            app.smoothed_ms = app.smoothed_ms * 0.9 + dt_ms * 0.1;
        }
        let dt_s = dt_ms / 1000.0;
        app.time += dt_s;

        let Some(current) = app.scenes[app.current].as_mut() else {
            return;
        };

        // Auto-rotate when idle (gentle showcase rotation).
        if app.auto_orbit && !app.dragging {
            current.rig.yaw += (dt_s * 0.12) as f32;
        }

        // Morph-target blend (scene 3): rewrite positions + force re-upload.
        // The overlay's wireframe / grid geometry depends on the positions,
        // so it is rebuilt while the morph scene is active.
        if let Some(morph) = current.morph.as_ref() {
            let influence = (app.time * 1.4).sin() * 0.5 + 0.5;
            apply_morph(&mut current.scene, morph, influence as f32);
            app.renderer.clear_scene_caches();
            if app.grid_enabled || app.render_mode.is_direct_pass() {
                app.overlay.mark_dirty();
            }
        }

        // glTF model animation: advance the looping clip and write the
        // evaluated transforms into the scene graph. Only the model view
        // carries a clip; the procedural scenes are unaffected.
        if let Some(animation) = current.animation.as_mut() {
            animation.advance(dt_s as f32);
            apply_animation(&mut current.scene, animation);
        }

        current.rig.apply(&mut current.scene, current.camera);
        update_camera(&mut current.scene, current.camera);
        let camera = current.scene.camera(current.camera);

        // --- render path dispatch ---------------------------------------
        // Lit / UV Checker / Base Color go through the renderer's own
        // pipeline (the unlit modes use swapped materials); the grid floor
        // is a direct-wgpu overlay drawn between render and present.
        // Wireframe / Normals are full direct-wgpu passes.
        let draws;
        let triangles;
        match app.render_mode {
            RenderMode::Wireframe | RenderMode::Normals => {
                let pass = if app.render_mode == RenderMode::Wireframe {
                    OverlayPass::Wireframe
                } else {
                    OverlayPass::Normals
                };
                match app.overlay.render(&mut app.renderer, &current.scene, camera, pass) {
                    Ok((overlay_draws, overlay_tris)) => {
                        draws = overlay_draws;
                        triangles = overlay_tris;
                    }
                    Err(error) => {
                        web_sys::console::error_1(&JsValue::from_str(&format!(
                            "inspector pass failed: {error}"
                        )));
                        draws = 0;
                        triangles = 0;
                    }
                }
                if let Err(error) = app.renderer.present_frame() {
                    web_sys::console::error_1(&JsValue::from_str(&format!(
                        "present failed: {error}"
                    )));
                }
            }
            _ => {
                if let Err(error) = app.renderer.render(&current.scene, camera) {
                    web_sys::console::error_1(&JsValue::from_str(&format!(
                        "render failed: {error}"
                    )));
                }
                if app.grid_enabled {
                    if let Err(error) =
                        app.overlay.render(&mut app.renderer, &current.scene, camera, OverlayPass::GridOnly)
                    {
                        web_sys::console::error_1(&JsValue::from_str(&format!(
                            "grid pass failed: {error}"
                        )));
                    }
                }
                if let Err(error) = app.renderer.present_frame() {
                    web_sys::console::error_1(&JsValue::from_str(&format!(
                        "present failed: {error}"
                    )));
                }
                let info = &app.renderer.info.render;
                draws = info.draw_calls;
                triangles = info.triangles;
            }
        }

        // --- HUD (throttled to ~2 Hz) ---
        app.fps_frames += 1;
        app.fps_accum += dt_ms;
        if app.fps_accum >= 500.0 {
            let fps = app.fps_frames as f64 * 1000.0 / app.fps_accum;
            set_text(&app.fps_el, &format!("{fps:.0}"));
            set_text(&app.ms_el, &format!("{:.2} ms", app.smoothed_ms));
            set_text(&app.draws_el, &format!("{draws}"));
            set_text(&app.tris_el, &format!("{triangles}"));
            app.fps_accum = 0.0;
            app.fps_frames = 0;
        }
    });
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------

/// Returns the element with `id`, or a detached placeholder.
fn get_element(document: &Document, id: &str) -> Element {
    document
        .get_element_by_id(id)
        .unwrap_or_else(|| document.create_element("span").expect("create element"))
}

/// Sets `textContent` on an element.
fn set_text(element: &Element, text: &str) {
    element.set_text_content(Some(text));
}

/// Shows/hides the loading overlay.
fn set_loading(show: bool) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(overlay) = document.get_element_by_id("loading") {
                let _ = overlay.set_attribute("style", if show { "" } else { "display:none" });
            }
        }
    }
}

/// Shows the renderer-unavailable fallback banner (neither WebGPU nor
/// WebGL2 could be initialised).
fn show_fallback(detail: Option<&str>) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(banner) = document.get_element_by_id("fallback") {
                let _ = banner.set_attribute("style", "");
                if let Some(detail) = detail {
                    if let Some(el) = document.get_element_by_id("fallback-detail") {
                        set_text(&el, detail);
                    }
                }
            }
            set_loading(false);
        }
    }
}

/// Hides the fallback banner (a renderer was created).
fn hide_fallback() {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(banner) = document.get_element_by_id("fallback") {
                let _ = banner.set_attribute("style", "display:none");
            }
        }
    }
}

/// Writes the static HUD values that do not change per frame.
fn update_hud_static(app: &App) {
    set_text(&app.fps_el, "—");
    set_text(&app.ms_el, "—");
    set_text(&app.draws_el, "—");
    set_text(&app.tris_el, "—");
}

/// Wires the scene-switcher buttons (`.scene-btn[data-scene]`).
fn wire_scene_switcher(document: &Document) {
    let buttons = match document.query_selector_all(".scene-btn") {
        Ok(nodes) => nodes,
        Err(_) => return,
    };
    for index in 0..buttons.length() {
        let Some(button) = buttons.item(index) else {
            continue;
        };
        let button = match button.dyn_into::<Element>() {
            Ok(button) => button,
            Err(_) => continue,
        };
        let scene_index: usize = button
            .get_attribute("data-scene")
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
            switch_scene(scene_index);
        }) as Box<dyn FnMut(web_sys::Event)>);
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

/// Switches the active scene, building it lazily on first use.
///
/// Index [`MODEL_INDEX`] is the loaded glTF view: it is only selectable once a
/// model has been loaded (the scene-switcher button is disabled until then).
fn switch_scene(index: usize) {
    if index > SCENE_COUNT {
        return;
    }
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        // The model slot is populated by `load_model_named`, never lazily.
        if index == MODEL_INDEX && app.scenes[index].is_none() {
            return;
        }
        // Restore the previous scene's material swap before leaving it.
        if app.mode_materials.is_applied() && app.current != index {
            let old = app.current;
            if let Some(old_scene) = app.scenes[old].as_mut() {
                app.mode_materials.restore(&mut old_scene.scene);
            }
        }
        if app.scenes[index].is_none() {
            set_loading(true);
            let built = scenes::build(index, app.width, app.height);
            app.default_rigs[index] = built.rig;
            app.scenes[index] = Some(built);
            set_loading(false);
        }
        app.current = index;
        app.renderer.clear_scene_caches();
        app.overlay.clear();
        apply_render_mode(app);
        let label = if index == MODEL_INDEX {
            app.model_name.clone()
        } else {
            SCENE_NAMES[index].to_string()
        };
        set_text(&app.scene_el, &label);
        highlight_scene_button(index);
    });
}

/// Highlights the active scene-switcher button (`.scene-btn[data-scene]`).
fn highlight_scene_button(index: usize) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Ok(nodes) = document.query_selector_all(".scene-btn") {
                for i in 0..nodes.length() {
                    let Some(button) = nodes.item(i) else {
                        continue;
                    };
                    let Ok(button) = button.dyn_into::<Element>() else {
                        continue;
                    };
                    let active = (i as usize) == index;
                    let _ = button.set_attribute(
                        "class",
                        if active { "scene-btn active" } else { "scene-btn" },
                    );
                }
            }
        }
    }
}

/// Wires pointer drag (orbit) and wheel (zoom) on the canvas / window.
fn wire_pointer(canvas: &HtmlCanvasElement, window: &web_sys::Window) {
    // pointerdown on the canvas.
    let canvas_down = canvas.clone();
    let down = Closure::wrap(Box::new(move |event: PointerEvent| {
        event.prevent_default();
        canvas_down.set_pointer_capture(event.pointer_id()).ok();
        APP.with(|slot| {
            if let Some(app) = slot.borrow_mut().as_mut() {
                app.dragging = true;
                app.last_x = f64::from(event.client_x());
                app.last_y = f64::from(event.client_y());
            }
        });
    }) as Box<dyn FnMut(PointerEvent)>);
    let _ = canvas.add_event_listener_with_callback("pointerdown", down.as_ref().unchecked_ref());
    down.forget();

    // pointermove on the window (drag continues outside the canvas).
    let move_closure = Closure::wrap(Box::new(move |event: PointerEvent| {
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            if !app.dragging {
                return;
            }
            let dx = f64::from(event.client_x()) - app.last_x;
            let dy = f64::from(event.client_y()) - app.last_y;
            app.last_x = f64::from(event.client_x());
            app.last_y = f64::from(event.client_y());
            if let Some(current) = app.scenes[app.current].as_mut() {
                current.rig.orbit((dx * 0.006) as f32, (dy * 0.006) as f32);
            }
        });
    }) as Box<dyn FnMut(PointerEvent)>);
    let _ = window.add_event_listener_with_callback("pointermove", move_closure.as_ref().unchecked_ref());
    move_closure.forget();

    // pointerup on the window.
    let up = Closure::wrap(Box::new(move |_event: PointerEvent| {
        APP.with(|slot| {
            if let Some(app) = slot.borrow_mut().as_mut() {
                app.dragging = false;
            }
        });
    }) as Box<dyn FnMut(PointerEvent)>);
    let _ = window.add_event_listener_with_callback("pointerup", up.as_ref().unchecked_ref());
    up.forget();

    // wheel zoom on the canvas.
    let wheel = Closure::wrap(Box::new(move |event: WheelEvent| {
        event.prevent_default();
        let factor = 1.0 + event.delta_y() * 0.001;
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            if let Some(current) = app.scenes[app.current].as_mut() {
                current.rig.zoom(factor as f32);
            }
        });
    }) as Box<dyn FnMut(WheelEvent)>);
    let _ = canvas.add_event_listener_with_callback("wheel", wheel.as_ref().unchecked_ref());
    wheel.forget();
}

/// Re-sizes the drawing buffer + renderer on window resize (debounced via rAF).
fn wire_resize(canvas: &HtmlCanvasElement, window: &web_sys::Window) {
    let canvas = canvas.clone();
    let resize = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        let Ok(window) = get_window() else { return; };
        let dpr = (window.device_pixel_ratio() as f32).max(1.0);
        let css_width = canvas.client_width().max(1) as u32;
        let css_height = canvas.client_height().max(1) as u32;
        let draw_width = (css_width as f32 * dpr) as u32;
        let draw_height = (css_height as f32 * dpr) as u32;
        canvas.set_width(draw_width);
        canvas.set_height(draw_height);
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            app.width = draw_width;
            app.height = draw_height;
            app.renderer.set_size(draw_width, draw_height);
            app.renderer.clear_scene_caches();
            app.overlay.mark_dirty();
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = window.add_event_listener_with_callback("resize", resize.as_ref().unchecked_ref());
    resize.forget();
}

/// Wires the render-loop toggle button (`#loop-toggle`): Uncapped (max FPS) ↔
/// Smooth (rAF-paced, low CPU).
fn wire_loop() {
    let Ok(window) = get_window() else { return; };
    let Some(document) = window.document() else { return; };
    let Some(button) = document.get_element_by_id("loop-toggle") else {
        return;
    };
    let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            app.uncapped = !app.uncapped;
            if let Ok(window) = get_window() {
                if let Some(document) = window.document() {
                    if let Some(button) = document.get_element_by_id("loop-toggle") {
                        set_text(&button, if app.uncapped { "Loop: Uncapped" } else { "Loop: Smooth" });
                        let _ = button.set_attribute(
                            "class",
                            if app.uncapped { "vsync-btn" } else { "vsync-btn off" },
                        );
                    }
                }
            }
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
    closure.forget();
}

/// Wires the on-screen camera controls (`#zoom-in`, `#zoom-out`, `#fit`).
///
/// Zoom + / Zoom − dolly the current rig by the same factors as the wheel
/// (0.8 in / 1.25 out); Fit restores the scene's initial auto-framed
/// distance, captured when the scene or model was built.
fn wire_zoom_controls() {
    let Ok(window) = get_window() else { return; };
    let Some(document) = window.document() else { return; };
    wire_app_click(&document, "zoom-in", |app| {
        if let Some(current) = app.scenes[app.current].as_mut() {
            current.rig.zoom(0.8);
        }
    });
    wire_app_click(&document, "zoom-out", |app| {
        if let Some(current) = app.scenes[app.current].as_mut() {
            current.rig.zoom(1.25);
        }
    });
    wire_app_click(&document, "fit", |app| {
        let distance = app.default_rigs[app.current].distance;
        if let Some(current) = app.scenes[app.current].as_mut() {
            current.rig.reset_distance(distance);
        }
    });
}

/// Wires a click handler that mutates the app state (camera + settings
/// controls). A missing element is ignored so the demo still runs on pages
/// that omit an optional control.
fn wire_app_click(document: &Document, id: &str, action: impl Fn(&mut App) + 'static) {
    let Some(button) = document.get_element_by_id(id) else {
        return;
    };
    let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            if let Some(app) = borrow.as_mut() {
                action(app);
            }
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
    closure.forget();
}

/// Wires the collapsible Settings panel: the lighting sliders (live), the
/// exposure slider, the auto-orbit checkbox and the Reset button.
fn wire_settings() {
    let Ok(window) = get_window() else { return; };
    let Some(document) = window.document() else { return; };

    // Panel show/hide toggle (collapsed by default).
    let Some(toggle) = document.get_element_by_id("settings-toggle") else {
        return;
    };
    let toggle_closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        if let Ok(window) = get_window() {
            if let Some(document) = window.document() {
                if let Some(panel) = document.get_element_by_id("settings-panel") {
                    let open = panel
                        .get_attribute("class")
                        .is_none_or(|class| !class.split_whitespace().any(|token| token == "open"));
                    let _ = panel.set_attribute(
                        "class",
                        if open { "settings open" } else { "settings" },
                    );
                    if let Some(button) = document.get_element_by_id("settings-toggle") {
                        let _ = button.set_attribute(
                            "aria-expanded",
                            if open { "true" } else { "false" },
                        );
                    }
                }
            }
        }
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = toggle.add_event_listener_with_callback("click", toggle_closure.as_ref().unchecked_ref());
    toggle_closure.forget();

    // Lighting sliders: read the value on `input`, mirror it into the app
    // state and push it to the renderer so the next frame uses it. The
    // unlit inspector modes bypass the lighting sliders (flat lighting).
    wire_light_slider(&document, "light-ambient", "light-ambient-val", |app, value| {
        app.ambient = value;
        if let Some((ambient, _, _)) = app.saved_lighting.as_mut() {
            *ambient = value;
        }
        if !app.render_mode.is_unlit() {
            app.renderer.set_ambient(value);
        }
    });
    wire_light_slider(&document, "light-key", "light-key-val", |app, value| {
        app.key_intensity = value;
        if let Some((_, key, _)) = app.saved_lighting.as_mut() {
            *key = value;
        }
        if !app.render_mode.is_unlit() {
            app.renderer.set_key_intensity(value);
        }
    });
    wire_light_slider(&document, "light-fill", "light-fill-val", |app, value| {
        app.fill_intensity = value;
        if let Some((_, _, fill)) = app.saved_lighting.as_mut() {
            *fill = value;
        }
        if !app.render_mode.is_unlit() {
            app.renderer.set_fill_intensity(value);
        }
    });
    wire_light_slider(&document, "light-exposure", "light-exposure-val", |app, value| {
        app.exposure = value;
        app.renderer.set_tone_mapping_exposure(value);
    });

    // Reset: restore the default lighting + exposure + auto-orbit and sync
    // the controls. The unlit modes keep their flat rig (and remember the
    // restored user defaults for the switch back to a lit mode).
    let reset = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            app.ambient = DEFAULT_AMBIENT;
            app.key_intensity = DEFAULT_KEY_INTENSITY;
            app.fill_intensity = DEFAULT_FILL_INTENSITY;
            app.exposure = DEFAULT_EXPOSURE;
            app.auto_orbit = true;
            app.saved_lighting = None;
            if app.render_mode.is_unlit() {
                app.renderer.set_ambient(1.0);
                app.renderer.set_key_intensity(0.0);
                app.renderer.set_fill_intensity(0.0);
                app.saved_lighting =
                    Some((DEFAULT_AMBIENT, DEFAULT_KEY_INTENSITY, DEFAULT_FILL_INTENSITY));
            } else {
                app.renderer.set_ambient(DEFAULT_AMBIENT);
                app.renderer.set_key_intensity(DEFAULT_KEY_INTENSITY);
                app.renderer.set_fill_intensity(DEFAULT_FILL_INTENSITY);
            }
            app.renderer.set_tone_mapping_exposure(DEFAULT_EXPOSURE);
            sync_auto_orbit_ui(true);
        });
        if let Ok(window) = get_window() {
            if let Some(document) = window.document() {
                set_slider(&document, "light-ambient", "light-ambient-val", DEFAULT_AMBIENT);
                set_slider(&document, "light-key", "light-key-val", DEFAULT_KEY_INTENSITY);
                set_slider(&document, "light-fill", "light-fill-val", DEFAULT_FILL_INTENSITY);
                set_slider(&document, "light-exposure", "light-exposure-val", DEFAULT_EXPOSURE);
            }
        }
    }) as Box<dyn FnMut(web_sys::Event)>);
    let Some(reset_button) = document.get_element_by_id("settings-reset") else {
        return;
    };
    let _ = reset_button.add_event_listener_with_callback("click", reset.as_ref().unchecked_ref());
    reset.forget();

    // Auto-orbit checkbox (default on, matching `App::auto_orbit`).
    if let Some(checkbox) = document.get_element_by_id("auto-orbit") {
        if let Ok(checkbox) = checkbox.dyn_into::<HtmlInputElement>() {
            let checkbox_listener = checkbox.clone();
            let checkbox_reg = checkbox.clone();
            let orbit_closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
                let checked = checkbox_listener.checked();
                APP.with(|slot| {
                    if let Some(app) = slot.borrow_mut().as_mut() {
                        app.auto_orbit = checked;
                    }
                });
                sync_auto_orbit_ui(checked);
            }) as Box<dyn FnMut(web_sys::Event)>);
            let _ = checkbox_reg
                .add_event_listener_with_callback("change", orbit_closure.as_ref().unchecked_ref());
            orbit_closure.forget();
        }
    }
}

/// Wires one lighting slider: on `input`, parses the value, updates the app
/// state + renderer (live) and refreshes the numeric readout.
fn wire_light_slider(
    document: &Document,
    input_id: &str,
    readout_id: &str,
    apply: impl Fn(&mut App, f32) + 'static,
) {
    let Some(input) = document.get_element_by_id(input_id) else {
        return;
    };
    let Ok(input) = input.dyn_into::<HtmlInputElement>() else {
        return;
    };
    let readout = document.get_element_by_id(readout_id);
    let input_listener = input.clone();
    let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        let value: f32 = input.value().parse().unwrap_or(0.0);
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            apply(app, value);
            if let Some(readout) = &readout {
                set_text(readout, &format!("{value:.2}"));
            }
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = input_listener.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
    closure.forget();
}

/// Sets a lighting slider and its numeric readout (used by Reset).
fn set_slider(document: &Document, input_id: &str, readout_id: &str, value: f32) {
    if let Some(input) = document.get_element_by_id(input_id) {
        if let Ok(input) = input.dyn_into::<HtmlInputElement>() {
            input.set_value(&value.to_string());
        }
    }
    if let Some(readout) = document.get_element_by_id(readout_id) {
        set_text(&readout, &format!("{value:.2}"));
    }
}

/// Syncs the auto-orbit checkbox (Settings) and the bottom-bar Orbit button.
fn sync_auto_orbit_ui(enabled: bool) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(checkbox) = document.get_element_by_id("auto-orbit") {
                if let Ok(checkbox) = checkbox.dyn_into::<HtmlInputElement>() {
                    checkbox.set_checked(enabled);
                }
            }
            if let Some(button) = document.get_element_by_id("orbit-toggle") {
                set_text(&button, if enabled { "Orbit: On" } else { "Orbit: Off" });
                let _ = button.set_attribute(
                    "class",
                    if enabled { "vsync-btn" } else { "vsync-btn off" },
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inspector studio wiring
// ---------------------------------------------------------------------------

/// Wires the render-mode selector (`.mode-btn[data-mode]`).
fn wire_render_modes(document: &Document) {
    let buttons = match document.query_selector_all(".mode-btn") {
        Ok(nodes) => nodes,
        Err(_) => return,
    };
    for index in 0..buttons.length() {
        let Some(button) = buttons.item(index) else {
            continue;
        };
        let button = match button.dyn_into::<Element>() {
            Ok(button) => button,
            Err(_) => continue,
        };
        let mode: u32 = button
            .get_attribute("data-mode")
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
            set_render_mode(mode);
        }) as Box<dyn FnMut(web_sys::Event)>);
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

/// Wires the bottom-bar studio controls: grid floor, auto-rotate and camera
/// reset (`R`). The PNG export button is wired by the page script (it needs
/// the JS canvas encoder).
fn wire_studio_controls(document: &Document) {
    wire_app_click(document, "grid-toggle", |app| {
        app.grid_enabled = !app.grid_enabled;
        app.overlay.set_grid_visible(app.grid_enabled);
        app.overlay.mark_dirty();
        sync_grid_ui(app.grid_enabled);
    });
    wire_app_click(document, "orbit-toggle", |app| {
        app.auto_orbit = !app.auto_orbit;
        sync_auto_orbit_ui(app.auto_orbit);
    });
    wire_app_click(document, "reset-view", |_app| {
        restore_default_rig();
    });
}

/// Syncs the bottom-bar Grid button label / class.
fn sync_grid_ui(enabled: bool) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(button) = document.get_element_by_id("grid-toggle") {
                set_text(&button, if enabled { "Grid: On" } else { "Grid: Off" });
                let _ = button.set_attribute(
                    "class",
                    if enabled { "vsync-btn" } else { "vsync-btn off" },
                );
            }
        }
    }
}

/// Applies the active render mode to the current scene (material swap +
/// lighting) and refreshes the mode-selector UI.
fn apply_render_mode(app: &mut App) {
    // Restore the user lighting, then force flat lighting for the unlit modes.
    if let Some((ambient, key, fill)) = app.saved_lighting.take() {
        app.renderer.set_ambient(ambient);
        app.renderer.set_key_intensity(key);
        app.renderer.set_fill_intensity(fill);
    }
    let Some(current) = app.scenes[app.current].as_mut() else {
        return;
    };
    app.mode_materials
        .apply(app.current, &mut current.scene, app.render_mode);
    if app.render_mode.is_unlit() {
        app.saved_lighting = Some((app.ambient, app.key_intensity, app.fill_intensity));
        app.renderer.set_ambient(1.0);
        app.renderer.set_key_intensity(0.0);
        app.renderer.set_fill_intensity(0.0);
    }
    app.renderer.clear_scene_caches();
    app.overlay.mark_dirty();
    highlight_mode_button(app.render_mode.as_u32());
}

/// Highlights the active render-mode button (`.mode-btn[data-mode]`).
fn highlight_mode_button(mode: u32) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Ok(nodes) = document.query_selector_all(".mode-btn") {
                for i in 0..nodes.length() {
                    let Some(button) = nodes.item(i) else {
                        continue;
                    };
                    let Ok(button) = button.dyn_into::<Element>() else {
                        continue;
                    };
                    let active = button
                        .get_attribute("data-mode")
                        .and_then(|value| value.parse::<u32>().ok())
                        == Some(mode);
                    let _ = button.set_attribute(
                        "class",
                        if active { "mode-btn active" } else { "mode-btn" },
                    );
                }
            }
        }
    }
}

/// Restores the active scene's initial orbit rig (the `R` key / Reset View).
fn restore_default_rig() {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        if let Some(current) = app.scenes[app.current].as_mut() {
            current.rig = app.default_rigs[app.current];
        }
    });
}

/// Sets the render mode (exposed to JS as `set_render_mode`).
#[wasm_bindgen]
pub fn set_render_mode(mode: u32) {
    let Some(mode) = RenderMode::from_u32(mode) else {
        return;
    };
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        if app.render_mode == mode {
            return;
        }
        app.render_mode = mode;
        apply_render_mode(app);
    });
}

/// Returns the active render mode (`0..=4`).
#[wasm_bindgen]
pub fn render_mode() -> u32 {
    APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(0, |app| app.render_mode.as_u32())
    })
}

/// Sets the tone-mapping exposure (exposed to JS as `set_exposure`).
#[wasm_bindgen]
pub fn set_exposure(value: f32) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        app.exposure = value;
        app.renderer.set_tone_mapping_exposure(value);
    });
}

/// Returns the tone-mapping exposure.
#[wasm_bindgen]
pub fn exposure() -> f32 {
    APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(DEFAULT_EXPOSURE, |app| app.exposure)
    })
}

/// Shows or hides the grid floor (exposed to JS as `set_grid`).
#[wasm_bindgen]
pub fn set_grid(enabled: bool) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        app.grid_enabled = enabled;
        app.overlay.set_grid_visible(enabled);
        app.overlay.mark_dirty();
        sync_grid_ui(enabled);
    });
}

/// Returns whether the grid floor is visible.
#[wasm_bindgen]
pub fn grid_enabled() -> bool {
    APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|app| app.grid_enabled)
    })
}

/// Sets auto-rotate (exposed to JS as `set_auto_orbit`).
#[wasm_bindgen]
pub fn set_auto_orbit(enabled: bool) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        app.auto_orbit = enabled;
        sync_auto_orbit_ui(enabled);
    });
}

/// Returns whether auto-rotate is enabled.
#[wasm_bindgen]
pub fn auto_orbit() -> bool {
    APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|app| app.auto_orbit)
    })
}

/// Restores the active scene's initial camera rig (exposed to JS as
/// `reset_camera`, wired to the `R` key).
#[wasm_bindgen]
pub fn reset_camera() {
    restore_default_rig();
}

/// Reads back the current frame as tightly-packed RGBA8 bytes (async).
///
/// Exposed to JS as `screenshot() -> Promise<{ width, height, data }>`; the
/// page encodes the bytes into a PNG via a 2D canvas. The readback is
/// asynchronous (`buffer.map_async` + a JS `Promise`): a synchronous
/// `device.poll(wait_indefinitely)` would deadlock the browser main thread,
/// whose event loop is the only thing that can deliver the map completion.
/// Rejects (or resolves `null`) when the renderer is not ready.
#[wasm_bindgen]
pub fn screenshot() -> js_sys::Promise {
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        SCREENSHOT_CB.with(|cb| *cb.borrow_mut() = Some((resolve, reject)));
    });
    let size = APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|app| (app.renderer.render_target.width, app.renderer.render_target.height))
    });
    let Some((width, height)) = size else {
        SCREENSHOT_CB.with(|cb| {
            if let Some((_, reject)) = cb.borrow_mut().take() {
                let _ = reject.call1(&JsValue::NULL, &JsValue::from_str("renderer not initialised"));
            }
        });
        return promise;
    };

    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        let row_bytes = u64::from(width) * 4;
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer_size = bytes_per_row * u64::from(height);
        let buffer = app.renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("three-rs screenshot staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let readback_texture = app
            .renderer
            .render_target
            .resolve_target
            .as_ref()
            .map_or_else(
                || app.renderer.render_target.texture.clone(),
                |view| view.texture().clone(),
            );
        let mut encoder = app
            .renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs screenshot"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &readback_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        app.renderer.queue.submit(Some(encoder.finish()));

        // The map callback is `'static`: it captures a clone of the buffer and
        // re-slices it inside (a `BufferSlice` borrow cannot outlive the
        // enclosing scope).
        let map_buffer = buffer.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let cb = SCREENSHOT_CB.with(|cb| cb.borrow_mut().take());
            let Some((resolve, reject)) = cb else {
                return;
            };
            match result {
                Ok(()) => {
                    let mut data = Vec::with_capacity((row_bytes * u64::from(height)) as usize);
                    let slice = map_buffer.slice(..);
                    let mapped = slice.get_mapped_range();
                    let source: &[u8] = match &mapped {
                        Ok(view) => view,
                        Err(_) => &[],
                    };
                    for row in 0..height {
                        let start = (u64::from(row) * bytes_per_row) as usize;
                        let end = start + row_bytes as usize;
                        if end <= source.len() {
                            data.extend_from_slice(&source[start..end]);
                        }
                    }
                    drop(mapped);
                    map_buffer.unmap();
                    let array = js_sys::Uint8Array::from(data.as_slice());
                    let obj = js_sys::Object::new();
                    let _ = js_sys::Reflect::set(
                        &obj,
                        &JsValue::from_str("width"),
                        &JsValue::from_f64(f64::from(width)),
                    );
                    let _ = js_sys::Reflect::set(
                        &obj,
                        &JsValue::from_str("height"),
                        &JsValue::from_f64(f64::from(height)),
                    );
                    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("data"), array.as_ref());
                    let _ = resolve.call1(&JsValue::NULL, &obj);
                }
                Err(error) => {
                    let _ = reject.call1(
                        &JsValue::NULL,
                        &JsValue::from_str(&format!("screenshot map failed: {error}")),
                    );
                }
            }
        });
    });
    promise
}

/// Returns the inspector drawer's JSON document (hierarchy, stats, materials,
/// animation). Polled by the page while the drawer is open.
#[wasm_bindgen]
pub fn inspector_json() -> String {
    APP.with(|slot| {
        let borrow = slot.borrow();
        let Some(app) = borrow.as_ref() else {
            return "{}".to_string();
        };
        let Some(current) = app.scenes[app.current].as_ref() else {
            return "{}".to_string();
        };
        let info = &app.renderer.info;
        let stats = InspectorStats {
            draw_calls: info.render.draw_calls,
            triangles: info.render.triangles,
            geometries: info.memory.geometries,
            textures: info.memory.textures,
            programs: info.memory.programs,
        };
        let scene_name = if app.current == MODEL_INDEX {
            app.model_name.clone()
        } else {
            SCENE_NAMES[app.current].to_string()
        };
        build_inspector_json(
            &current.scene,
            &stats,
            current.animation.as_ref(),
            app.render_mode,
            &app.mode_materials,
            &scene_name,
            &app.model_name,
        )
    })
}

/// Returns the active animation state as JSON (`count`, `clips`, `active`,
/// `playing`, `time`, `duration`). Polled by the page's scrubber.
#[wasm_bindgen]
pub fn animation_state() -> String {
    APP.with(|slot| {
        let borrow = slot.borrow();
        let Some(app) = borrow.as_ref() else {
            return json!({ "count": 0 }).to_string();
        };
        let Some(current) = app.scenes[app.current].as_ref() else {
            return json!({ "count": 0 }).to_string();
        };
        let Some(animation) = current.animation.as_ref() else {
            return json!({ "count": 0 }).to_string();
        };
        let clips: Vec<serde_json::Value> = (0..animation.clip_count())
            .map(|index| {
                json!({
                    "name": animation.clip_name(index).unwrap_or("clip"),
                    "duration": animation.clip_duration(index).unwrap_or(0.0),
                })
            })
            .collect();
        json!({
            "count": animation.clip_count(),
            "clips": clips,
            "active": animation.active_clip(),
            "playing": animation.playing(),
            "time": animation.time(),
            "duration": animation.duration(),
        })
        .to_string()
    })
}

/// Selects the active animation clip (exposed to JS as `set_active_clip`).
#[wasm_bindgen]
pub fn set_active_clip(index: u32) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        let Some(current) = app.scenes[app.current].as_mut() else {
            return;
        };
        if let Some(animation) = current.animation.as_mut() {
            animation.set_active_clip(index as usize);
        }
    });
}

/// Plays or pauses the active animation (exposed to JS as
/// `set_animation_playing`).
#[wasm_bindgen]
pub fn set_animation_playing(playing: bool) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        let Some(current) = app.scenes[app.current].as_mut() else {
            return;
        };
        if let Some(animation) = current.animation.as_mut() {
            animation.set_playing(playing);
        }
    });
}

/// Scrubs the active animation to `seconds` (exposed to JS as
/// `set_animation_time`).
#[wasm_bindgen]
pub fn set_animation_time(seconds: f32) {
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        let Some(current) = app.scenes[app.current].as_mut() else {
            return;
        };
        if let Some(animation) = current.animation.as_mut() {
            animation.set_time(seconds);
        }
    });
}

// ---------------------------------------------------------------------------
// glTF drag-and-drop viewer
// ---------------------------------------------------------------------------

/// Loads a glTF / GLB model from raw bytes and switches the demo to the model
/// view. Exposed to JavaScript as `load_glb_file(bytes)`.
///
/// `bytes` is the full file contents (JSON glTF or binary GLB). Malformed
/// assets surface a friendly message in the drop-zone status line instead of
/// panicking.
#[wasm_bindgen]
pub fn load_glb_file(bytes: &[u8]) {
    load_model_named(bytes, "glTF model".to_string());
}

/// Parses `bytes` and swaps the active view to the loaded model.
///
/// On success the model slot ([`MODEL_INDEX`]) is populated, the scene
/// switcher jumps to it, the HUD shows the mesh / triangle / material counts,
/// and the model button is enabled + labelled with `name`. On failure a
/// friendly status message is shown (no panic).
fn load_model_named(bytes: &[u8], name: String) {
    let (width, height) = APP.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or((1, 1), |app| (app.width, app.height))
    });
    match load_model(bytes, width, height) {
        Ok((built, stats)) => {
            let label = format_stats(&stats);
            APP.with(|slot| {
                let mut borrow = slot.borrow_mut();
                let Some(app) = borrow.as_mut() else {
                    return;
                };
                // Restore the previous scene's material swap before leaving it.
                if app.mode_materials.is_applied() && app.current != MODEL_INDEX {
                    let old = app.current;
                    if let Some(old_scene) = app.scenes[old].as_mut() {
                        app.mode_materials.restore(&mut old_scene.scene);
                    }
                }
                app.default_rigs[MODEL_INDEX] = built.rig;
                app.scenes[MODEL_INDEX] = Some(built);
                app.current = MODEL_INDEX;
                app.model_name = name.clone();
                app.renderer.clear_scene_caches();
                app.overlay.clear();
                apply_render_mode(app);
                set_text(&app.scene_el, &name);
                set_text(&app.model_el, &label);
                highlight_scene_button(MODEL_INDEX);
            });
            enable_model_button(&name);
            show_drop_status(&format!("✓ Loaded {name} — {label}"), false);
        }
        Err(error) => {
            show_drop_status(&format!("⚠ Failed to load model: {error}"), true);
        }
    }
}

/// Reads a dropped / picked [`File`] into bytes with a [`FileReader`] and
/// hands it to [`load_model_named`].
fn read_file_and_load(file: File) {
    let name = file.name();
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".glb") && !lower.ends_with(".gltf") {
        show_drop_status("⚠ Please drop a .glb or .gltf file.", true);
        return;
    }
    let reader = match web_sys::FileReader::new() {
        Ok(reader) => reader,
        Err(_) => {
            show_drop_status("⚠ Failed to read the file.", true);
            return;
        }
    };
    let reader_for_load = reader.clone();
    let onload = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        let result = match reader_for_load.result() {
            Ok(value) => value,
            Err(_) => {
                show_drop_status("⚠ Failed to read the file.", true);
                return;
            }
        };
        let array = js_sys::Uint8Array::new(&result);
        let mut bytes = vec![0u8; array.length() as usize];
        array.copy_to(&mut bytes);
        load_model_named(&bytes, name.clone());
    }) as Box<dyn FnMut(web_sys::Event)>);
    let onerror = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        show_drop_status("⚠ Failed to read the file.", true);
    }) as Box<dyn FnMut(web_sys::Event)>);
    reader.set_onload(Some(onload.as_ref().unchecked_ref()));
    reader.set_onerror(Some(onerror.as_ref().unchecked_ref()));
    // `File` extends `Blob`; `read_as_array_buffer` takes a `&Blob`.
    let blob: &web_sys::Blob = file.unchecked_ref();
    if reader.read_as_array_buffer(blob).is_err() {
        show_drop_status("⚠ Failed to read the file.", true);
    }
    onload.forget();
    onerror.forget();
}

/// Wires the glTF drop-zone: a file-picker button + drag-and-drop. Dropped /
/// picked files are read with a [`FileReader`] and handed to
/// [`load_model_named`].
fn wire_gltf(document: &Document) {
    let Some(dropzone) = document.get_element_by_id("dropzone") else {
        return;
    };
    let Some(input) = document
        .get_element_by_id("glb-input")
        .and_then(|element| element.dyn_into::<HtmlInputElement>().ok())
    else {
        return;
    };

    // Clicking the drop-zone (or its button) opens the file picker. The
    // `<input>` is a *sibling* of the drop-zone so the synthetic click it
    // dispatches does not bubble back and recurse.
    let input_click = input.clone();
    let click = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        input_click.click();
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = dropzone.add_event_listener_with_callback("click", click.as_ref().unchecked_ref());
    click.forget();

    // File-picker selection.
    let input_change = input.clone();
    let change = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        if let Some(files) = input_change.files() {
            if let Some(file) = files.get(0) {
                read_file_and_load(file);
            }
        }
        // Allow re-picking the same file.
        input_change.set_value("");
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = input.add_event_listener_with_callback("change", change.as_ref().unchecked_ref());
    change.forget();

    // Drag-over: highlight the drop-zone.
    let dropzone_over = dropzone.clone();
    let dragover = Closure::wrap(Box::new(move |event: DragEvent| {
        event.prevent_default();
        let _ = dropzone_over.set_attribute("class", "hud dropzone dragover");
        if let Some(data_transfer) = event.data_transfer() {
            data_transfer.set_drop_effect("copy");
        }
    }) as Box<dyn FnMut(DragEvent)>);
    let _ = dropzone.add_event_listener_with_callback("dragover", dragover.as_ref().unchecked_ref());
    dragover.forget();

    // Drag-leave: restore the resting style (only when the pointer truly left
    // the drop-zone — moving onto a child also fires dragleave on the parent).
    let dropzone_leave = dropzone.clone();
    let dragleave = Closure::wrap(Box::new(move |event: DragEvent| {
        let still_inside = event
            .related_target()
            .and_then(|target| target.dyn_into::<web_sys::Node>().ok())
            .is_some_and(|node| dropzone_leave.contains(Some(&node)));
        if !still_inside {
            let _ = dropzone_leave.set_attribute("class", "hud dropzone");
        }
    }) as Box<dyn FnMut(DragEvent)>);
    let _ = dropzone.add_event_listener_with_callback("dragleave", dragleave.as_ref().unchecked_ref());
    dragleave.forget();

    // Drop: read the first file.
    let dropzone_drop = dropzone.clone();
    let drop = Closure::wrap(Box::new(move |event: DragEvent| {
        event.prevent_default();
        let _ = dropzone_drop.set_attribute("class", "hud dropzone");
        if let Some(data_transfer) = event.data_transfer() {
            if let Some(files) = data_transfer.files() {
                if let Some(file) = files.get(0) {
                    read_file_and_load(file);
                }
            }
        }
    }) as Box<dyn FnMut(DragEvent)>);
    let _ = dropzone.add_event_listener_with_callback("drop", drop.as_ref().unchecked_ref());
    drop.forget();

    // Prevent the browser from navigating away when a file is dropped
    // outside the drop-zone.
    if let Ok(window) = get_window() {
        let prevent_over = Closure::wrap(Box::new(move |event: DragEvent| {
            event.prevent_default();
        }) as Box<dyn FnMut(DragEvent)>);
        let _ = window.add_event_listener_with_callback("dragover", prevent_over.as_ref().unchecked_ref());
        prevent_over.forget();
        let prevent_drop = Closure::wrap(Box::new(move |event: DragEvent| {
            event.prevent_default();
        }) as Box<dyn FnMut(DragEvent)>);
        let _ = window.add_event_listener_with_callback("drop", prevent_drop.as_ref().unchecked_ref());
        prevent_drop.forget();
    }
}

/// Enables + labels the "Loaded Model" scene-switcher button.
fn enable_model_button(name: &str) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(button) = document.get_element_by_id("model-btn") {
                let _ = button.remove_attribute("disabled");
                let chars: Vec<char> = name.chars().collect();
                let label = if chars.len() > 24 {
                    format!("{}…", chars[..24].iter().collect::<String>())
                } else {
                    name.to_string()
                };
                set_text(&button, &label);
            }
        }
    }
}

/// Shows the drop-zone status line (green for success, red for errors).
fn show_drop_status(message: &str, is_error: bool) {
    if let Ok(window) = get_window() {
        if let Some(document) = window.document() {
            if let Some(element) = document.get_element_by_id("drop-status") {
                set_text(&element, message);
                let _ = element.set_attribute(
                    "class",
                    if is_error {
                        "hud drop-status error"
                    } else {
                        "hud drop-status ok"
                    },
                );
                let _ = element.remove_attribute("style");
            }
        }
    }
}
