//! Post-processing wrappers: [`EffectComposer`], [`UnrealBloomPass`] and
//! [`OutputPass`] over the `three-addons` pass chain.
//!
//! # Renderer ownership
//!
//! `three_addons::EffectComposer` owns a second `WebGpuRenderer` that shares
//! the caller's GPU device and screen target. The bridge's
//! [`crate::WebGPURenderer::render_composed`] syncs the composer's screen
//! target with the live renderer (a `set_size` recreates the render target,
//! which would otherwise stale the composer's clone), runs the pass chain and
//! presents the composed frame to the canvas.
//!
//! # The scene render pass
//!
//! `three-addons` ships no `RenderPass` (its `render_pass.rs` is a stub), so
//! the bridge provides [`SceneRenderPass`]: a thin `Pass` adapter that
//! delegates to `WebGpuRenderer::render` into the composer's write buffer. It
//! is inserted at index 0 by the [`EffectComposer`] constructor.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsValue;

use three_addons::{
    EffectComposer as CoreEffectComposer, OutputPass as CoreOutputPass, Pass,
    UnrealBloomPass as CoreUnrealBloomPass,
};
use three_core::{CameraHandle, Scene as CoreScene};
use three_math::ColorSpace;
use three_tsl::tonemapping_nodes::ToneMappingMode;
use three_wgpu::{RenderTarget, RendererError, WebGpuRenderer};

use crate::{current_scene_link, SceneLink};

/// Renders the scene into the composer's write buffer. Delegates to
/// `WebGpuRenderer::render`, temporarily retargeting the renderer at the
/// ping-pong buffer (the engine renderer always draws into its own
/// `render_target`).
struct SceneRenderPass {
    scene: Rc<RefCell<CoreScene>>,
    epoch: Rc<Cell<u64>>,
    camera: CameraHandle,
}

impl Pass for SceneRenderPass {
    fn render(
        &mut self,
        renderer: &mut WebGpuRenderer,
        write: Option<&RenderTarget>,
        _read: Option<&RenderTarget>,
        _delta: f32,
        _mask_active: bool,
    ) -> Result<(), RendererError> {
        let link = SceneLink {
            scene: self.scene.clone(),
            epoch: self.epoch.clone(),
            handle_epoch: self.epoch.get(),
        };
        if !link.is_current() {
            return Ok(());
        }
        let mut sc = self.scene.borrow_mut();
        sc.update_matrix_world(true);
        let Some(camera_world) = sc
            .world
            .object(self.camera.into())
            .map(|object| object.matrix_world)
        else {
            return Ok(());
        };
        {
            let cam = sc.camera_mut(self.camera);
            cam.update_projection_matrix();
            cam.update_matrix_world_inverse(&camera_world);
        }
        let cam = sc.camera(self.camera);
        let saved = renderer.render_target.clone();
        if let Some(write) = write {
            renderer.render_target = write.clone();
        }
        let result = renderer.render(&sc, cam);
        renderer.render_target = saved;
        result
    }

    fn set_size(&mut self, _width: u32, _height: u32) {}

    fn dispose(&mut self) {}
}

/// A post-processing chain: scene render pass + bloom + output
/// (Three.js `EffectComposer`).
///
/// ```ts
/// const composer = new EffectComposer(renderer, scene, camera);
/// composer.addBloomPass(0.8, 0.4, 0.85);
/// composer.addOutputPass();
/// renderer.renderComposed(scene, camera, composer, delta);
/// ```
#[wasm_bindgen]
pub struct EffectComposer {
    pub(crate) inner: RefCell<CoreEffectComposer>,
}

#[wasm_bindgen]
impl EffectComposer {
    /// Creates a composer for `renderer`, rendering `scene` with `camera`.
    ///
    /// The scene render pass is inserted at index 0; add bloom / output passes
    /// with [`EffectComposer::add_bloom_pass`] / [`EffectComposer::add_output_pass`].
    #[wasm_bindgen(constructor)]
    pub fn new(
        renderer: &crate::WebGPURenderer,
        scene: &crate::Scene,
        camera: &crate::PerspectiveCamera,
    ) -> Result<EffectComposer, JsValue> {
        let renderer_inner = renderer
            .inner
            .as_ref()
            .ok_or_else(|| JsValue::from_str("renderer not initialised; call init(canvas)"))?;
        let link = current_scene_link(&camera.scene)
            .filter(|link| Rc::ptr_eq(&link.scene, &scene.inner))
            .ok_or_else(|| JsValue::from_str("camera not added to this scene"))?;
        let camera_handle = camera
            .handle
            .borrow()
            .clone()
            .ok_or_else(|| JsValue::from_str("camera not added to a scene"))?;
        let mut composer = CoreEffectComposer::new(renderer_inner, None);
        composer.insert_pass(
            0,
            Box::new(SceneRenderPass {
                scene: link.scene.clone(),
                epoch: link.epoch.clone(),
                camera: camera_handle,
            }),
        );
        Ok(EffectComposer {
            inner: RefCell::new(composer),
        })
    }

    /// Appends an Unreal bloom pass and returns its index.
    pub fn add_bloom_pass(&self, strength: f32, radius: f32, threshold: f32) -> u32 {
        let mut inner = self.inner.borrow_mut();
        let index = inner.passes.len() as u32;
        inner.add_pass(Box::new(CoreUnrealBloomPass::new(
            None,
            strength,
            radius,
            threshold,
        )));
        index
    }

    /// Appends an output (tone mapping + colour space) pass and returns its index.
    pub fn add_output_pass(&self) -> u32 {
        let mut inner = self.inner.borrow_mut();
        let index = inner.passes.len() as u32;
        inner.add_pass(Box::new(CoreOutputPass::new()));
        index
    }

    /// Removes the pass at `index`.
    pub fn remove_pass(&self, index: u32) {
        self.inner.borrow_mut().remove_pass_at(index as usize);
    }

    /// Enables/disables the pass at `index`.
    pub fn set_pass_enabled(&self, index: u32, enabled: bool) {
        let mut inner = self.inner.borrow_mut();
        if let Some(pass) = inner.passes.get_mut(index as usize) {
            pass.set_enabled(enabled);
        }
    }

    /// The number of passes in the chain.
    pub fn pass_count(&self) -> u32 {
        self.inner.borrow().passes.len() as u32
    }

    /// Runs the pass chain (does not present; use
    /// `renderer.renderComposed` for a full frame).
    pub fn render(&self, delta: f32) -> Result<(), JsValue> {
        self.inner
            .borrow_mut()
            .render(delta)
            .map_err(|error| JsValue::from_str(&format!("composer render: {error}")))
    }

    /// Resizes the ping-pong buffers and every pass.
    pub fn set_size(&self, width: u32, height: u32) {
        self.inner.borrow_mut().set_size(width, height);
    }

    /// Sets the device pixel ratio and resizes.
    pub fn set_pixel_ratio(&self, pixel_ratio: f32) {
        self.inner.borrow_mut().set_pixel_ratio(pixel_ratio);
    }

    /// Frees the composer GPU resources.
    pub fn dispose(&self) {
        self.inner.borrow_mut().dispose();
    }
}

/// A bloom pass (Three.js `UnrealBloomPass`). Add it to an
/// [`EffectComposer`] with `composer.addPass(pass)` or use
/// `composer.addBloomPass(...)`.
#[wasm_bindgen]
pub struct UnrealBloomPass {
    pub(crate) inner: RefCell<Option<CoreUnrealBloomPass>>,
}

#[wasm_bindgen]
impl UnrealBloomPass {
    /// Creates a bloom pass (`strength` ~1, `radius` in `[0, 1]`,
    /// `threshold` is the luminance cutoff).
    #[wasm_bindgen(constructor)]
    pub fn new(strength: f32, radius: f32, threshold: f32) -> UnrealBloomPass {
        UnrealBloomPass {
            inner: RefCell::new(Some(CoreUnrealBloomPass::new(
                None,
                strength,
                radius,
                threshold,
            ))),
        }
    }

    /// Sets the bloom strength.
    pub fn set_strength(&self, strength: f32) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            pass.strength = strength;
        }
    }

    /// Sets the bloom radius in `[0, 1]`.
    pub fn set_radius(&self, radius: f32) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            pass.radius = radius;
        }
    }

    /// Sets the luminance threshold.
    pub fn set_threshold(&self, threshold: f32) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            pass.threshold = threshold;
        }
    }

    /// Frees the pass.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = None;
    }
}

/// An output pass (Three.js `OutputPass`): tone mapping + colour-space
/// conversion, usually the last pass in the chain.
#[wasm_bindgen]
pub struct OutputPass {
    pub(crate) inner: RefCell<Option<CoreOutputPass>>,
}

#[wasm_bindgen]
impl OutputPass {
    /// Creates an output pass (no tone mapping, sRGB output, exposure 1).
    #[wasm_bindgen(constructor)]
    pub fn new() -> OutputPass {
        OutputPass {
            inner: RefCell::new(Some(CoreOutputPass::new())),
        }
    }

    /// Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
    /// `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
    pub fn set_tone_mapping(&self, mode: u32) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            if let Some(mode) = ToneMappingMode::from_three_js(mode) {
                pass.tone_mapping = mode;
            }
        }
    }

    /// Sets the output colour space (`true` = sRGB, `false` = linear).
    pub fn set_output_color_space(&self, srgb: bool) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            pass.output_color_space = if srgb {
                ColorSpace::Srgb
            } else {
                ColorSpace::LinearSrgb
            };
        }
    }

    /// Sets the tone-mapping exposure multiplier.
    pub fn set_exposure(&self, exposure: f32) {
        if let Some(pass) = self.inner.borrow_mut().as_mut() {
            pass.tone_mapping_exposure = exposure;
        }
    }

    /// Frees the pass.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = None;
    }
}
