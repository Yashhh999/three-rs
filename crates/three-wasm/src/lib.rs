#![cfg_attr(not(target_arch = "wasm32"), allow(missing_docs, reason = "native build is an empty stub; the wasm32 build carries the full docs"))]
#![cfg(target_arch = "wasm32")]
//! `three-wasm` — interactive WebGPU browser demo for three-rs.
//!
//! A single `wasm32-unknown-unknown` `cdylib` that mounts a live, orbitable
//! WebGPU scene into an HTML `<canvas>`, with a real-time HUD (FPS, frame time,
//! draw calls, triangles, adapter name) and a four-scene switcher. Everything
//! is procedural — there are **zero external asset fetches**, so the demo works
//! offline and on GitHub Pages.
//!
//! # Entry point
//!
//! [`start`] is the `#[wasm_bindgen(start)]` entry. It installs the panic hook,
//! then drives the async setup on the browser main thread (no blocking polls):
//!
//! 1. Probe `navigator.gpu`; if absent, show the friendly WebGPU fallback banner.
//! 2. Create a `wgpu::Instance`, attach a surface to the `<canvas>`, and build a
//!    [`WebGpuRenderer`] via the async `from_surface` constructor.
//! 3. Build the scenes lazily, wire the scene switcher + pointer/wheel/resize
//!    handlers, and start a `requestAnimationFrame` render loop.

// `Box::new(closure) as Box<dyn FnMut(..)>` is the canonical `wasm-bindgen`
// `Closure::wrap` idiom: the unsizing coercion to a trait object is intentional
// and required (`Closure::wrap` consumes `Box<dyn FnMut>`).
#![allow(
    trivial_casts,
    reason = "wasm-bindgen Closure::wrap unsizing coercion is intentional"
)]

mod scenes;

use std::cell::RefCell;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;
use web_sys::{Element, HtmlCanvasElement, PointerEvent, WheelEvent};

use three_math::Color;
use three_wgpu::{RendererConfig, WebGpuRenderer};

use scenes::{BuiltScene, SCENE_COUNT, SCENE_NAMES, apply_morph, update_camera};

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
    scene_el: Element,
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
    /// Auto-orbit when the user is not dragging.
    auto_orbit: bool,
    /// Whether vsync is locked (`Fifo`). `false` = uncapped (`Immediate`).
    vsync_on: bool,
    /// Whether the render loop is uncapped (MessageChannel) vs smooth (rAF-paced).
    uncapped: bool,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
    /// rAF callback used by Smooth mode to pace the loop to the display.
    static RAF_CB: RefCell<Option<Closure<dyn FnMut(f64)>>> = RefCell::new(None);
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

/// Async setup: probe WebGPU, build the renderer, wire the UI, start the loop.
async fn run() -> Result<(), JsValue> {
    let window = get_window()?;
    let document = window.document().ok_or_else(|| JsValue::from_str("no document"))?;

    // 1. Probe WebGPU before touching wgpu (avoids a panic on unsupported browsers).
    let navigator = window.navigator();
    let gpu = js_sys::Reflect::get(&navigator, &JsValue::from_str("gpu"))?;
    if gpu.is_undefined() || gpu.is_null() {
        show_fallback(None);
        return Ok(());
    }

    // 2. Find the canvas and size its drawing buffer to CSS size × DPR.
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

    // 3. Create the instance + canvas surface, then the async renderer.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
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
        .map_err(|error| JsValue::from_str(&format!("WebGPU init failed: {error}")))?;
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

    // 4. Build the first scene and assemble the app state.
    let first = scenes::build(0, draw_width, draw_height);
    let mut scene_vec: Vec<Option<BuiltScene>> = (0..SCENE_COUNT).map(|_| None).collect();
    scene_vec[0] = Some(first);

    let fps_el = get_element(&document, "hud-fps");
    let ms_el = get_element(&document, "hud-ms");
    let draws_el = get_element(&document, "hud-draws");
    let tris_el = get_element(&document, "hud-tris");
    let adapter_el = get_element(&document, "hud-adapter");
    let scene_el = get_element(&document, "hud-scene");

    let mut app = App {
        renderer,
        scenes: scene_vec,
        current: 0,
        fps_el,
        ms_el,
        draws_el,
        tris_el,
        adapter_el,
        scene_el,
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
        vsync_on: false,
        uncapped: false,
    };
    app.renderer.set_clear_color(Color::new_hex(0x0b_0b_14), 1.0);
    // v0.4.0: vsync OFF by default (uncapped) — the user asked for it.
    app.renderer.set_vsync(false);
    set_text(&app.adapter_el, &adapter_name);
    set_text(&app.scene_el, SCENE_NAMES[0]);
    update_hud_static(&app);

    APP.with(|slot| *slot.borrow_mut() = Some(app));

    // 5. Wire the UI (scene switcher, pointer/wheel orbit, resize, vsync).
    wire_scene_switcher(&document);
    wire_pointer(&canvas, &window);
    wire_resize(&canvas, &window);
    wire_vsync();
    wire_loop();

    set_loading(false);
    hide_fallback();

    // 6. Start the render loop.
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

        // Auto-orbit when idle (gentle showcase rotation).
        if app.auto_orbit && !app.dragging {
            current.rig.yaw += (dt_s * 0.12) as f32;
        }

        // Morph-target blend (scene 3): rewrite positions + force re-upload.
        if let Some(morph) = current.morph.as_ref() {
            let influence = (app.time * 1.4).sin() * 0.5 + 0.5;
            apply_morph(&mut current.scene, morph, influence as f32);
            app.renderer.clear_scene_caches();
        }

        current.rig.apply(&mut current.scene, current.camera);
        update_camera(&mut current.scene, current.camera);
        let camera = current.scene.camera(current.camera);
        if let Err(error) = app.renderer.render_and_present(&current.scene, camera) {
            web_sys::console::error_1(&JsValue::from_str(&format!("render failed: {error}")));
        }

        // --- HUD (throttled to ~2 Hz) ---
        app.fps_frames += 1;
        app.fps_accum += dt_ms;
        if app.fps_accum >= 500.0 {
            let fps = app.fps_frames as f64 * 1000.0 / app.fps_accum;
            set_text(&app.fps_el, &format!("{fps:.0}"));
            set_text(&app.ms_el, &format!("{:.2} ms", app.smoothed_ms));
            let info = &app.renderer.info.render;
            set_text(&app.draws_el, &format!("{}", info.draw_calls));
            set_text(&app.tris_el, &format!("{}", info.triangles));
            app.fps_accum = 0.0;
            app.fps_frames = 0;
        }
    });
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------

/// Returns the element with `id`, or a detached placeholder.
fn get_element(document: &web_sys::Document, id: &str) -> Element {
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

/// Shows the WebGPU-unsupported fallback banner.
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

/// Hides the fallback banner (WebGPU is available).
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
fn wire_scene_switcher(document: &web_sys::Document) {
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
fn switch_scene(index: usize) {
    if index >= SCENE_COUNT {
        return;
    }
    APP.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(app) = borrow.as_mut() else {
            return;
        };
        if app.scenes[index].is_none() {
            set_loading(true);
            let built = scenes::build(index, app.width, app.height);
            app.scenes[index] = Some(built);
            set_loading(false);
        }
        app.current = index;
        app.renderer.clear_scene_caches();
        set_text(&app.scene_el, SCENE_NAMES[index]);
        // Highlight the active button.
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
    });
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
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = window.add_event_listener_with_callback("resize", resize.as_ref().unchecked_ref());
    resize.forget();
}

/// Wires the VSync toggle button (`#vsync-toggle`): Fifo (locked) ↔ Immediate
/// (uncapped). The button label + colour reflect the current state.
fn wire_vsync() {
    let Ok(window) = get_window() else { return; };
    let Some(document) = window.document() else { return; };
    let Some(button) = document.get_element_by_id("vsync-toggle") else {
        return;
    };
    let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
        APP.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(app) = borrow.as_mut() else { return; };
            app.vsync_on = !app.vsync_on;
            app.renderer.set_vsync(app.vsync_on);
            if let Ok(window) = get_window() {
                if let Some(document) = window.document() {
                    if let Some(button) = document.get_element_by_id("vsync-toggle") {
                        set_text(&button, if app.vsync_on { "VSync: On" } else { "VSync: Off" });
                        let _ = button.set_attribute(
                            "class",
                            if app.vsync_on { "vsync-btn" } else { "vsync-btn off" },
                        );
                    }
                }
            }
        });
    }) as Box<dyn FnMut(web_sys::Event)>);
    let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
    closure.forget();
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
