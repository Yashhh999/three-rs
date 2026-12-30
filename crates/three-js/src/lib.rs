//! `three-js` — a `wasm-bindgen` NPM bridge exposing **three-rs** as a drop-in
//! WebGPU engine for JavaScript / TypeScript.
//!
//! The API mirrors Three.js: construct `Scene`, `PerspectiveCamera`,
//! `WebGPURenderer`, geometries, materials, `Mesh` / `InstancedMesh`, lights,
//! then `await renderer.init(canvas)` and `renderer.render(scene, camera)`.
//!
//! # Performance
//! * [`InstancedMesh::setMatricesFromFloat32Array`] uploads 100k instance
//!   matrices in ONE JS→WASM copy (no per-instance calls).
//! * [`Raycaster::intersectBatch`] runs SAH-BVH raycasting across thousands of
//!   rays in ONE WASM call.
//!
//! # Memory
//! Every handle wrapper exposes `.dispose()`; call it (or let the `Scene`
//! `.dispose()`) to free the Rust arena slots — the JS GC does not see them.

#![cfg(target_arch = "wasm32")]
#![allow(
    trivial_casts,
    reason = "wasm-bindgen Closure::wrap unsizing coercion is intentional"
)]
#![allow(
    tail_expr_drop_order,
    reason = "wgpu handle drop-order in tail expressions is a rust-2024 compat lint, not a bug"
)]
#![allow(
    clippy::new_without_default,
    reason = "wasm-bindgen constructors; Default is not meaningful for GPU/scene handles"
)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use js_sys::Float32Array;

// NOTE: the Rust engine types are aliased (`Core*`) because the public
// wasm-bindgen wrappers reuse the Three.js names (`Scene`, `BoxGeometry`, …).
use three_core::{
    Background, CameraHandle, CameraKind, LightHandle, LightKind, MeshHandle,
    Scene as CoreScene, ShadowConfig,
};
use three_geometries::{
    Attribute, BoxGeometry as CoreBoxGeometry, BoxGeometryParameters, BufferGeometry,
    InstancedBufferGeometry, Bvh, SphereGeometry as CoreSphereGeometry, SphereGeometryParameters,
};
use three_materials::{MeshStandardMaterial as CoreMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Matrix4, Ray, Vector3};
use three_wgpu::{RendererConfig, WebGpuRenderer};

/// A link from a JS wrapper to the scene that owns its arena handle.
///
/// `handle_epoch` is compared against the scene's current epoch: `Scene::dispose`
/// bumps the epoch and resets the arena, so stale wrappers can no longer touch
/// a new object that happens to reuse the same dense arena index (ABA).
#[derive(Clone)]
struct SceneLink {
    scene: Rc<RefCell<CoreScene>>,
    epoch: Rc<Cell<u64>>,
    handle_epoch: u64,
}

impl SceneLink {
    fn is_current(&self) -> bool {
        self.handle_epoch == self.epoch.get()
    }
}

/// Returns the wrapper's scene link when its epoch still matches the scene.
fn current_scene_link(slot: &RefCell<Option<SceneLink>>) -> Option<SceneLink> {
    let link = slot.borrow().clone()?;
    if link.is_current() {
        Some(link)
    } else {
        None
    }
}

/// Returns `count * 16` floats, or `None` when it overflows `usize`.
fn instance_matrix_len(count: u32) -> Option<usize> {
    (count as usize).checked_mul(16)
}

/// Copies a JS `Float32Array` into a Rust `Vec<f32>` with fallible allocation.
///
/// `js_sys::Float32Array::to_vec` uses `Vec::with_capacity`, which aborts on
/// oversized inputs; `try_reserve_exact` lets callers return a clean `JsValue`
/// error instead.
fn copy_float32_array(data: &Float32Array, label: &str) -> Result<Vec<f32>, JsValue> {
    let len = data.length() as usize;
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(len).map_err(|error| {
        JsValue::from_str(&format!("{label}: Float32Array length {len} is too large: {error}"))
    })?;
    out.resize(len, 0.0);
    if len > 0 {
        data.copy_to(&mut out);
    }
    Ok(out)
}

/// Shared, interior-mutable scene graph. Every wrapper that lives in a scene
/// holds an `Rc<RefCell<CoreScene>>` so it can mutate its arena slot through a
/// `&self` wasm-bindgen method.
#[wasm_bindgen]
pub struct Scene {
    inner: Rc<RefCell<CoreScene>>,
    epoch: Rc<Cell<u64>>,
}

#[wasm_bindgen]
impl Scene {
    /// Creates an empty scene.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Scene {
        Scene {
            inner: Rc::new(RefCell::new(CoreScene::new())),
            epoch: Rc::new(Cell::new(0)),
        }
    }

    fn link(&self) -> SceneLink {
        SceneLink {
            scene: self.inner.clone(),
            epoch: self.epoch.clone(),
            handle_epoch: self.epoch.get(),
        }
    }

    /// Sets the background colour (`0xRRGGBB`).
    pub fn set_background(&self, hex: u32) {
        self.inner
            .borrow_mut()
            .background = Some(Background::Color(Color::new_hex(hex)));
    }

    /// Adds a [`Mesh`] (or [`InstancedMesh`]) to the scene.
    pub fn add(&self, mesh: &Mesh) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        let geo = scene.world.insert_geometry(mesh.geometry.borrow().clone());
        let mat = scene
            .world
            .insert_material(mesh.material.borrow().clone());
        let handle = scene.create_mesh(geo, mat);
        scene.add(handle);
        if let Some(count) = mesh.instance_count.get() {
            scene.mesh_mut(handle).instance_count = count;
        }
        *mesh.handle.borrow_mut() = Some(handle);
        *mesh.scene.borrow_mut() = Some(link);
    }

    /// Adds an [`InstancedMesh`].
    pub fn add_instanced(&self, mesh: &InstancedMesh) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        let base = mesh.base.borrow().clone();
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
        let matrices = mesh.matrices.borrow().clone();
        instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        instanced.set_instance_count(mesh.count.get());
        instanced.compute_bounding_sphere();
        let geo = scene.world.insert_geometry(instanced);
        let mat = scene
            .world
            .insert_material(mesh.material.borrow().clone());
        let handle = scene.create_mesh(geo, mat);
        scene.add(handle);
        scene.mesh_mut(handle).instance_count = mesh.count.get();
        scene.object_mut(handle.into()).frustum_culled = false;
        *mesh.handle.borrow_mut() = Some(handle);
        *mesh.scene.borrow_mut() = Some(link);
    }

    /// Adds a [`PerspectiveCamera`].
    pub fn add_camera(&self, camera: &PerspectiveCamera) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        let handle = scene.create_camera();
        {
            let cam = scene.camera_mut(handle);
            cam.kind = CameraKind::Perspective {
                fov: camera.fov.get(),
                aspect: camera.aspect.get(),
            };
            cam.near = camera.near.get();
            cam.far = camera.far.get();
        }
        scene.add(handle);
        *camera.handle.borrow_mut() = Some(handle);
        *camera.scene.borrow_mut() = Some(link);
    }

    /// Adds a [`DirectionalLight`].
    pub fn add_light(&self, light: &DirectionalLight) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        let handle = scene.create_light();
        {
            let l = scene.light_mut(handle);
            l.kind = LightKind::Directional;
            l.color = Color::new_hex(light.color.get());
            l.intensity = light.intensity.get();
            l.cast_shadow = light.cast_shadow.get();
            if l.cast_shadow {
                l.shadow = Some(ShadowConfig {
                    map_size: [2048, 2048],
                    ..ShadowConfig::default()
                });
            }
        }
        scene.set_position(handle, light.x.get(), light.y.get(), light.z.get());
        scene.look_at(handle, Vector3::new(0.0, 0.0, 0.0));
        scene.add(handle);
        *light.handle.borrow_mut() = Some(handle);
        *light.scene.borrow_mut() = Some(link);
    }

    /// Creates a camera positioned to view the scene (a convenience).
    pub fn create_camera(&self, fov: f32, aspect: f32, near: f32, far: f32) -> PerspectiveCamera {
        PerspectiveCamera {
            fov: Cell::new(fov),
            aspect: Cell::new(aspect),
            near: Cell::new(near),
            far: Cell::new(far),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
    }

    /// Number of live meshes currently in the scene.
    pub fn mesh_count(&self) -> u32 {
        self.inner.borrow().world.meshes.len() as u32
    }

    /// Frees the whole scene graph (all arena slots) and invalidates wrappers.
    pub fn dispose(&self) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
        *self.inner.borrow_mut() = CoreScene::new();
    }
}

/// A perspective camera.
#[wasm_bindgen]
pub struct PerspectiveCamera {
    fov: Cell<f32>,
    aspect: Cell<f32>,
    near: Cell<f32>,
    far: Cell<f32>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<CameraHandle>>,
}

#[wasm_bindgen]
impl PerspectiveCamera {
    /// Creates a perspective camera (call `scene.addCamera(camera)` to attach).
    #[wasm_bindgen(constructor)]
    pub fn new(fov: f32, aspect: f32, near: f32, far: f32) -> PerspectiveCamera {
        PerspectiveCamera {
            fov: Cell::new(fov),
            aspect: Cell::new(aspect),
            near: Cell::new(near),
            far: Cell::new(far),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
    }

    /// Sets the field of view (degrees).
    pub fn set_fov(&self, fov: f32) {
        self.fov.set(fov);
        self.apply();
    }
    /// Sets the aspect ratio.
    pub fn set_aspect(&self, aspect: f32) {
        self.aspect.set(aspect);
        self.apply();
    }
    /// Sets the near plane.
    pub fn set_near(&self, near: f32) {
        self.near.set(near);
        self.apply();
    }
    /// Sets the far plane.
    pub fn set_far(&self, far: f32) {
        self.far.set(far);
        self.apply();
    }
    /// Positions the camera at `(x, y, z)`.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().set_position(h, x, y, z);
            }
        }
    }
    /// Points the camera at `(x, y, z)`.
    pub fn look_at(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().look_at(h, Vector3::new(x, y, z));
            }
        }
    }
    /// Recomputes the projection matrix (call after changing fov/aspect).
    pub fn update_projection_matrix(&self) {
        self.apply();
    }
    /// Frees the camera's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        if let (Some(link), Some(h)) = (
            current_scene_link(&self.scene),
            self.handle.borrow_mut().take(),
        ) {
            let _ = link.scene.borrow_mut().world.remove_object(h.into());
        }
        *self.handle.borrow_mut() = None;
        *self.scene.borrow_mut() = None;
    }
}

impl PerspectiveCamera {
    fn apply(&self) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                let mut sc = link.scene.borrow_mut();
                let cam = sc.camera_mut(h);
                cam.kind = CameraKind::Perspective {
                    fov: self.fov.get(),
                    aspect: self.aspect.get(),
                };
                cam.near = self.near.get();
                cam.far = self.far.get();
                cam.update_projection_matrix();
            }
        }
    }
}

/// A box geometry.
#[wasm_bindgen]
pub struct BoxGeometry {
    inner: RefCell<BufferGeometry>,
}

#[wasm_bindgen]
impl BoxGeometry {
    /// Creates a box geometry (width, height, depth).
    #[wasm_bindgen(constructor)]
    pub fn new(width: f32, height: f32, depth: f32) -> BoxGeometry {
        BoxGeometry {
            inner: RefCell::new(
                CoreBoxGeometry::new(BoxGeometryParameters {
                    width,
                    height,
                    depth,
                    ..BoxGeometryParameters::new()
                })
                .into_buffer_geometry(),
            ),
        }
    }
    /// Frees the geometry.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = BufferGeometry::new();
    }
}

/// A sphere geometry.
#[wasm_bindgen]
pub struct SphereGeometry {
    inner: RefCell<BufferGeometry>,
}

#[wasm_bindgen]
impl SphereGeometry {
    /// Creates a sphere geometry (radius, width/height segments).
    #[wasm_bindgen(constructor)]
    pub fn new(radius: f32, width_segments: u32, height_segments: u32) -> SphereGeometry {
        SphereGeometry {
            inner: RefCell::new(
                CoreSphereGeometry::new(SphereGeometryParameters {
                    radius,
                    width_segments,
                    height_segments,
                    ..SphereGeometryParameters::new()
                })
                .into_buffer_geometry(),
            ),
        }
    }
    /// Frees the geometry.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = BufferGeometry::new();
    }
}

/// A standard PBR material.
#[wasm_bindgen]
pub struct MeshStandardMaterial {
    inner: RefCell<CoreMaterial>,
}

#[wasm_bindgen]
impl MeshStandardMaterial {
    /// Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, roughness: f32, metalness: f32) -> MeshStandardMaterial {
        MeshStandardMaterial {
            inner: RefCell::new(CoreMaterial::new(
                MeshStandardMaterialParameters {
                    color: Color::new_hex(color),
                    roughness,
                    metalness,
                    ..MeshStandardMaterialParameters::default()
                },
            )),
        }
    }
    /// Sets the colour (`0xRRGGBB`).
    pub fn set_color(&self, color: u32) {
        self.inner.borrow_mut().parameters.color = Color::new_hex(color);
    }
    /// Frees the material.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = CoreMaterial::default();
    }
}

/// A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
#[wasm_bindgen]
pub struct Mesh {
    geometry: RefCell<BufferGeometry>,
    material: RefCell<CoreMaterial>,
    instance_count: Cell<Option<u32>>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<MeshHandle>>,
}

#[wasm_bindgen]
impl Mesh {
    /// Creates a mesh from a geometry + material.
    #[wasm_bindgen(constructor)]
    pub fn new(geometry: &BoxGeometry, material: &MeshStandardMaterial) -> Mesh {
        Mesh {
            geometry: RefCell::new(geometry.inner.borrow().clone()),
            material: RefCell::new(material.inner.borrow().clone()),
            instance_count: Cell::new(None),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
    }
    /// Sets the instance count (for instanced rendering).
    pub fn set_instance_count(&self, count: u32) {
        self.instance_count.set(Some(count));
    }
    /// Positions the mesh at `(x, y, z)`.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().set_position(h, x, y, z);
            }
        }
    }
    /// Sets a uniform scale.
    pub fn set_scale(&self, s: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).scale = Vector3::new(s, s, s);
            }
        }
    }
    /// Rotates the mesh (Euler radians).
    pub fn set_rotation(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                let euler = three_math::Euler::new(x, y, z, three_math::EulerOrder::XYZ);
                link.scene
                    .borrow_mut()
                    .object_mut(h.into())
                    .set_rotation_from_euler(&euler);
            }
        }
    }
    /// Frees the mesh's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        if let (Some(link), Some(h)) = (
            current_scene_link(&self.scene),
            self.handle.borrow_mut().take(),
        ) {
            let mut sc = link.scene.borrow_mut();
            let resources = sc.world.mesh(h).map(|m| (m.geometry, m.material));
            let _ = sc.world.remove_object(h.into());
            if let Some((geometry, material)) = resources {
                let _ = sc.world.remove_geometry(geometry);
                let _ = sc.world.remove_material(material);
            }
        }
        *self.handle.borrow_mut() = None;
        *self.scene.borrow_mut() = None;
    }
}

/// An instanced mesh: one geometry drawn `count` times via a single draw call.
/// Upload all matrices at once with [`InstancedMesh::setMatricesFromFloat32Array`].
#[wasm_bindgen]
pub struct InstancedMesh {
    base: RefCell<BufferGeometry>,
    material: RefCell<CoreMaterial>,
    matrices: RefCell<Vec<f32>>,
    count: Cell<u32>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<MeshHandle>>,
}

#[wasm_bindgen]
impl InstancedMesh {
    /// Creates an instanced mesh of `count` instances of `geometry`.
    ///
    /// Returns a `JsValue` error when `count * 16` does not fit in memory
    /// instead of aborting the WASM module.
    #[wasm_bindgen(constructor)]
    pub fn new(
        geometry: &BoxGeometry,
        material: &MeshStandardMaterial,
        count: u32,
    ) -> Result<InstancedMesh, JsValue> {
        let len = instance_matrix_len(count)
            .ok_or_else(|| JsValue::from_str(&format!("instance count {count} is too large")))?;
        let mut matrices = Vec::new();
        matrices.try_reserve_exact(len).map_err(|error| {
            JsValue::from_str(&format!(
                "instance count {count} needs {len} floats: {error}"
            ))
        })?;
        matrices.resize(len, 0.0);
        Ok(InstancedMesh {
            base: RefCell::new(geometry.inner.borrow().clone()),
            material: RefCell::new(material.inner.borrow().clone()),
            matrices: RefCell::new(matrices),
            count: Cell::new(count),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        })
    }

    /// **Zero-bottleneck:** uploads all instance matrices from a single
    /// `Float32Array` (16 floats per instance, column-major) in ONE copy.
    ///
    /// Returns a `JsValue` error for oversized arrays instead of panicking WASM
    /// memory; a trailing partial matrix is ignored by `count`.
    pub fn set_matrices_from_float32_array(&self, data: &Float32Array) -> Result<(), JsValue> {
        let values = copy_float32_array(data, "instance matrices")?;
        let count = (values.len() / 16) as u32;
        *self.matrices.borrow_mut() = values;
        self.count.set(count);
        Ok(())
    }

    /// Returns the instance count.
    pub fn count(&self) -> u32 {
        self.count.get()
    }
    /// Positions the whole instanced field.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().set_position(h, x, y, z);
            }
        }
    }
    /// Frees the instanced mesh's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        if let (Some(link), Some(h)) = (
            current_scene_link(&self.scene),
            self.handle.borrow_mut().take(),
        ) {
            let mut sc = link.scene.borrow_mut();
            let resources = sc.world.mesh(h).map(|m| (m.geometry, m.material));
            let _ = sc.world.remove_object(h.into());
            if let Some((geometry, material)) = resources {
                let _ = sc.world.remove_geometry(geometry);
                let _ = sc.world.remove_material(material);
            }
        }
        *self.handle.borrow_mut() = None;
        *self.scene.borrow_mut() = None;
    }
}

/// A directional light.
#[wasm_bindgen]
pub struct DirectionalLight {
    color: Cell<u32>,
    intensity: Cell<f32>,
    x: Cell<f32>,
    y: Cell<f32>,
    z: Cell<f32>,
    cast_shadow: Cell<bool>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<LightHandle>>,
}

#[wasm_bindgen]
impl DirectionalLight {
    /// Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, intensity: f32) -> DirectionalLight {
        DirectionalLight {
            color: Cell::new(color),
            intensity: Cell::new(intensity),
            x: Cell::new(5.0),
            y: Cell::new(10.0),
            z: Cell::new(7.0),
            cast_shadow: Cell::new(false),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
    }
    /// Sets the light position.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        self.x.set(x);
        self.y.set(y);
        self.z.set(z);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                let mut sc = link.scene.borrow_mut();
                sc.set_position(h, x, y, z);
                sc.look_at(h, Vector3::new(0.0, 0.0, 0.0));
            }
        }
    }
    /// Enables/disables shadow casting.
    pub fn set_cast_shadow(&self, cast: bool) {
        self.cast_shadow.set(cast);
    }
    /// Frees the light's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        if let (Some(link), Some(h)) = (
            current_scene_link(&self.scene),
            self.handle.borrow_mut().take(),
        ) {
            let _ = link.scene.borrow_mut().world.remove_object(h.into());
        }
        *self.handle.borrow_mut() = None;
        *self.scene.borrow_mut() = None;
    }
}

/// The WebGPU renderer. `await renderer.init(canvas)` then `render(scene, camera)`.
#[wasm_bindgen]
pub struct WebGPURenderer {
    inner: Option<WebGpuRenderer>,
    width: u32,
    height: u32,
}

#[wasm_bindgen]
impl WebGPURenderer {
    /// Creates a renderer (call `await init(canvas)` before rendering).
    #[wasm_bindgen(constructor)]
    pub fn new() -> WebGPURenderer {
        WebGPURenderer {
            inner: None,
            width: 1280,
            height: 800,
        }
    }

    /// Async initialisation: attaches a WebGPU surface to the canvas and builds
    /// the renderer. Must be awaited before `render`.
    pub async fn init(&mut self, canvas: web_sys::HtmlCanvasElement) -> Result<(), JsValue> {
        let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
        let dpr = window.device_pixel_ratio().max(1.0) as f32;
        let w = canvas.client_width().max(1) as u32;
        let h = canvas.client_height().max(1) as u32;
        let dw = (w as f32 * dpr) as u32;
        let dh = (h as f32 * dpr) as u32;
        canvas.set_width(dw);
        canvas.set_height(dh);
        self.width = dw;
        self.height = dh;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("surface: {e:?}")))?;
        let config = RendererConfig {
            width: dw,
            height: dh,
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
            .map_err(|e| JsValue::from_str(&format!("WebGPU init: {e}")))?;
        self.inner = Some(renderer);
        Ok(())
    }

    /// Renders `scene` with `camera` and presents to the canvas.
    pub fn render(&mut self, scene: &Scene, camera: &PerspectiveCamera) -> Result<(), JsValue> {
        let renderer = self
            .inner
            .as_mut()
            .ok_or_else(|| JsValue::from_str("renderer not initialised; call init(canvas)"))?;
        let link = current_scene_link(&camera.scene)
            .filter(|link| Rc::ptr_eq(&link.scene, &scene.inner))
            .ok_or_else(|| JsValue::from_str("camera not added to this scene"))?;
        let handle = camera
            .handle
            .borrow()
            .clone()
            .ok_or_else(|| JsValue::from_str("camera not added to a scene"))?;
        let mut sc = link.scene.borrow_mut();
        sc.update_matrix_world(true);
        let camera_world = sc.object(handle.into()).matrix_world;
        {
            let cam = sc.camera_mut(handle);
            cam.update_projection_matrix();
            cam.update_matrix_world_inverse(&camera_world);
        }
        let cam = sc.camera(handle);
        renderer
            .render_and_present(&sc, cam)
            .map_err(|e| JsValue::from_str(&format!("render: {e}")))?;
        Ok(())
    }

    /// Resizes the drawing buffer (call on window resize).
    pub fn set_size(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        if let Some(r) = self.inner.as_mut() {
            r.set_size(self.width, self.height);
        }
    }

    /// The drawing-buffer width.
    pub fn width(&self) -> u32 {
        self.width
    }
    /// The drawing-buffer height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Frees the renderer (GPU resources).
    pub fn dispose(&mut self) {
        if let Some(r) = self.inner.as_mut() {
            r.dispose();
        }
        self.inner = None;
    }
}

/// Shared orbit rig state (mutated by the DOM closures).
struct OrbitState {
    link: SceneLink,
    handle: CameraHandle,
    target: Vector3,
    yaw: f32,
    pitch: f32,
    distance: f32,
    dragging: bool,
    last_x: f64,
    last_y: f64,
}

impl OrbitState {
    fn apply(&mut self) {
        if !self.link.is_current() {
            return;
        }
        let cos_pitch = self.pitch.cos();
        let x = self.target.x + self.distance * self.yaw.sin() * cos_pitch;
        let y = self.target.y + self.distance * self.pitch.sin();
        let z = self.target.z + self.distance * self.yaw.cos() * cos_pitch;
        let mut sc = self.link.scene.borrow_mut();
        if sc.world.object(self.handle.into()).is_none() {
            return;
        }
        sc.set_position(self.handle, x, y, z);
        sc.look_at(self.handle, self.target);
    }
}

/// Simple orbit controls (drag to rotate, wheel to zoom) for a camera.
#[wasm_bindgen]
pub struct OrbitControls {
    state: Rc<RefCell<OrbitState>>,
}

#[wasm_bindgen]
impl OrbitControls {
    /// Creates orbit controls for `camera` (already added to `scene`).
    #[wasm_bindgen(constructor)]
    pub fn new(scene: &Scene, camera: &PerspectiveCamera) -> Result<OrbitControls, JsValue> {
        let handle = camera
            .handle
            .borrow()
            .clone()
            .ok_or_else(|| JsValue::from_str("camera not added to a scene"))?;
        let link = current_scene_link(&camera.scene)
            .filter(|link| Rc::ptr_eq(&link.scene, &scene.inner))
            .ok_or_else(|| JsValue::from_str("camera not added to this scene"))?;
        let (yaw, pitch, distance) = {
            let mut sc = link.scene.borrow_mut();
            sc.update_matrix_world(true);
            let Some(object) = sc.world.object(handle.into()) else {
                return Err(JsValue::from_str("camera not added to this scene"));
            };
            let pos = object.matrix_world.extract_position();
            let distance = pos.length().max(0.001);
            let yaw = pos.z.atan2(pos.x);
            let pitch = (pos.y / distance).clamp(-1.0, 1.0).asin();
            (yaw, pitch, distance)
        };
        Ok(OrbitControls {
            state: Rc::new(RefCell::new(OrbitState {
                link,
                handle,
                target: Vector3::new(0.0, 0.0, 0.0),
                yaw,
                pitch,
                distance,
                dragging: false,
                last_x: 0.0,
                last_y: 0.0,
            })),
        })
    }

    /// Attaches pointer/wheel listeners to the canvas.
    pub fn attach(&self, canvas: web_sys::HtmlCanvasElement) {
        let window = match web_sys::window() {
            Some(w) => w,
            None => return,
        };
        // pointerdown on the canvas.
        let state = self.state.clone();
        let canvas_down = canvas.clone();
        let down = Closure::wrap(Box::new(move |e: web_sys::PointerEvent| {
            e.prevent_default();
            canvas_down.set_pointer_capture(e.pointer_id()).ok();
            let mut st = state.borrow_mut();
            st.dragging = true;
            st.last_x = f64::from(e.client_x());
            st.last_y = f64::from(e.client_y());
        }) as Box<dyn FnMut(web_sys::PointerEvent)>);
        let _ = canvas.add_event_listener_with_callback("pointerdown", down.as_ref().unchecked_ref());
        down.forget();

        // pointermove on the window (drag continues outside the canvas).
        let state = self.state.clone();
        let mv = Closure::wrap(Box::new(move |e: web_sys::PointerEvent| {
            let mut st = state.borrow_mut();
            if !st.dragging {
                return;
            }
            let dx = f64::from(e.client_x()) - st.last_x;
            let dy = f64::from(e.client_y()) - st.last_y;
            st.last_x = f64::from(e.client_x());
            st.last_y = f64::from(e.client_y());
            st.yaw += dx as f32 * 0.006;
            st.pitch = (st.pitch + dy as f32 * 0.006).clamp(-1.35, 1.35);
            st.apply();
        }) as Box<dyn FnMut(web_sys::PointerEvent)>);
        let _ = window.add_event_listener_with_callback("pointermove", mv.as_ref().unchecked_ref());
        mv.forget();

        // pointerup on the window.
        let state = self.state.clone();
        let up = Closure::wrap(Box::new(move |_e: web_sys::PointerEvent| {
            state.borrow_mut().dragging = false;
        }) as Box<dyn FnMut(web_sys::PointerEvent)>);
        let _ = window.add_event_listener_with_callback("pointerup", up.as_ref().unchecked_ref());
        up.forget();

        // wheel zoom on the canvas.
        let state = self.state.clone();
        let wh = Closure::wrap(Box::new(move |e: web_sys::WheelEvent| {
            e.prevent_default();
            let mut st = state.borrow_mut();
            st.distance = (st.distance * (1.0 + e.delta_y() as f32 * 0.001)).clamp(2.0, 200.0);
            st.apply();
        }) as Box<dyn FnMut(web_sys::WheelEvent)>);
        let _ = canvas.add_event_listener_with_callback("wheel", wh.as_ref().unchecked_ref());
        wh.forget();
    }

    /// Sets the orbit target.
    pub fn set_target(&self, x: f32, y: f32, z: f32) {
        let mut st = self.state.borrow_mut();
        st.target = Vector3::new(x, y, z);
        st.apply();
    }

    /// Re-applies the current rig to the camera.
    pub fn update(&self) {
        self.state.borrow_mut().apply();
    }

    /// Frees the controls.
    pub fn dispose(&self) {}
}

/// glTF loader (byte-slice parse, works on wasm32).
#[cfg(feature = "gltf")]
#[wasm_bindgen]
pub struct GLTFLoader;

#[wasm_bindgen]
impl GLTFLoader {
    /// Creates a glTF loader.
    #[wasm_bindgen(constructor)]
    pub fn new() -> GLTFLoader {
        GLTFLoader
    }

    /// Parses a glTF from an `ArrayBuffer`/`Uint8Array` and returns its scene.
    pub fn parse(&self, data: &[u8]) -> Result<Scene, JsValue> {
        let loader = three_loaders::gltf_loader::GltfLoader::new();
        let mut document = loader
            .parse(data)
            .map_err(|e| JsValue::from_str(&format!("gltf parse: {e}")))?;
        if document.scenes.is_empty() {
            return Err(JsValue::from_str("glTF contains no scenes"));
        }
        let idx = document.scene.min(document.scenes.len() - 1);
        let scene = std::mem::take(&mut document.scenes[idx]);
        Ok(Scene {
            inner: Rc::new(RefCell::new(scene)),
            epoch: Rc::new(Cell::new(0)),
        })
    }
}

/// A raycaster with batched BVH intersection.
#[wasm_bindgen]
pub struct Raycaster {
    scene: Rc<RefCell<CoreScene>>,
}

#[wasm_bindgen]
impl Raycaster {
    /// Creates a raycaster for `scene`.
    #[wasm_bindgen(constructor)]
    pub fn new(scene: &Scene) -> Raycaster {
        Raycaster {
            scene: scene.inner.clone(),
        }
    }

    /// **Zero-bottleneck:** casts `origins.length/3` rays (origins + directions,
    /// flat `xyz`) against the scene's BVH and returns one nearest-hit distance
    /// per ray (`-1` = no hit), in a single WASM call.
    ///
    /// Returns a `JsValue` error for oversized `Float32Array` inputs instead of
    /// panicking WASM memory.
    pub fn intersect_batch(
        &self,
        origins: &Float32Array,
        dirs: &Float32Array,
    ) -> Result<Float32Array, JsValue> {
        let origins = copy_float32_array(origins, "origins")?;
        let dirs = copy_float32_array(dirs, "directions")?;
        let n = (origins.len() / 3).min(dirs.len() / 3);
        let mut out: Vec<f32> = Vec::new();
        out.try_reserve_exact(n).map_err(|error| {
            JsValue::from_str(&format!("raycast output of {n} rays is too large: {error}"))
        })?;
        out.resize(n, -1.0);

        // Build a BVH + inverse world matrix per mesh (local-space tests).
        let mut trees: Vec<(Bvh, Matrix4)> = Vec::new();
        {
            let mut sc = self.scene.borrow_mut();
            sc.update_matrix_world(true);
            for (_idx, object) in sc.world.objects.iter() {
                let three_core::ObjectKind::Mesh(mh) = object.kind else {
                    continue;
                };
                let Some(mesh) = sc.world.mesh(mh) else {
                    continue;
                };
                let Some(geo) = sc.world.geometry::<BufferGeometry>(mesh.geometry) else {
                    continue;
                };
                let bvh = Bvh::build(geo);
                let mut inv = object.matrix_world;
                inv.invert();
                trees.push((bvh, inv));
            }
        }
        for i in 0..n {
            let o = Vector3::new(origins[i * 3], origins[i * 3 + 1], origins[i * 3 + 2]);
            let d = Vector3::new(dirs[i * 3], dirs[i * 3 + 1], dirs[i * 3 + 2]);
            let d_len = d.length();
            let mut nearest = f32::INFINITY;
            for (bvh, inv) in &trees {
                // Local ray with the unnormalized linear direction `L * d`:
                // its parameter `t` equals the world-space parameter along `d`.
                let lo = inv.apply_to_vector3(&o);
                let e = &inv.elements;
                let ld = Vector3::new(
                    e[0] * d.x + e[4] * d.y + e[8] * d.z,
                    e[1] * d.x + e[5] * d.y + e[9] * d.z,
                    e[2] * d.x + e[6] * d.y + e[10] * d.z,
                );
                let ray = Ray {
                    origin: lo,
                    direction: ld,
                };
                let mut t = 0.0..f32::INFINITY;
                if bvh.intersect(&ray, &mut t).is_some() {
                    // `intersect` shrinks `t.end` to the closest hit parameter.
                    let distance = t.end * d_len;
                    if distance.is_finite() {
                        nearest = nearest.min(distance);
                    }
                }
            }
            if nearest.is_finite() {
                out[i] = nearest;
            }
        }
        Ok(Float32Array::from(out.as_slice()))
    }

    /// Single-ray convenience: returns the nearest hit distance or `-1`.
    pub fn intersect_ray(
        &self,
        origin: &Float32Array,
        dir: &Float32Array,
    ) -> Result<f32, JsValue> {
        if origin.length() < 3 || dir.length() < 3 {
            return Ok(-1.0);
        }
        let origin = Float32Array::subarray(origin, 0, 3);
        let dir = Float32Array::subarray(dir, 0, 3);
        let r = self.intersect_batch(&origin, &dir)?;
        Ok(r.get_index(0))
    }

    /// Frees the raycaster.
    pub fn dispose(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_epoch_invalidates_stale_links() {
        let scene = CoreScene::new();
        let inner = Rc::new(RefCell::new(scene));
        let epoch = Rc::new(Cell::new(0u64));
        let link = SceneLink {
            scene: inner.clone(),
            epoch: epoch.clone(),
            handle_epoch: epoch.get(),
        };
        assert!(link.is_current());
        let slot = RefCell::new(Some(link));
        assert!(current_scene_link(&slot).is_some());
        epoch.set(1);
        assert!(current_scene_link(&slot).is_none());
        // A freshly attached wrapper is current again.
        let fresh = SceneLink {
            scene: inner,
            epoch,
            handle_epoch: 1,
        };
        assert!(fresh.is_current());
    }

    #[test]
    fn instance_matrix_len_checks_overflow() {
        assert_eq!(instance_matrix_len(0), Some(0));
        assert_eq!(instance_matrix_len(10), Some(160));
        #[cfg(target_pointer_width = "32")]
        assert_eq!(instance_matrix_len(u32::MAX), None);
    }
}
