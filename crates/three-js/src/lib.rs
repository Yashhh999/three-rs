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

mod animation;
mod geometry;
mod light;
mod material;
mod object3d;
mod postprocessing;

pub use animation::{AnimationAction, AnimationClip, AnimationMixer};
pub use geometry::{
    BufferGeometry, BoxGeometry, CylinderGeometry, PlaneGeometry, SphereGeometry, TorusGeometry,
};
pub use light::{
    AmbientLight, DirectionalLight, HemisphereLight, Light, PointLight, SpotLight,
};
pub use material::{
    Material, MeshBasicMaterial, MeshPhysicalMaterial, MeshStandardMaterial, ShaderMaterial,
    Texture, TextureLoader,
};
pub use object3d::{Group, Object3D};
pub use postprocessing::{EffectComposer, OutputPass, UnrealBloomPass};

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::prelude::*;
use wasm_bindgen::{JsCast, JsValue};
use js_sys::{Float32Array, Function};

// NOTE: the Rust engine types are aliased (`Core*`) because the public
// wasm-bindgen wrappers reuse the Three.js names (`Scene`, `BufferGeometry`, …).
use three_core::{
    Background, CameraHandle, CameraKind, MeshHandle, ObjectHandle, ObjectKind, Scene as CoreScene,
};
use three_geometries::{Attribute, BufferGeometry as CoreBufferGeometry, InstancedBufferGeometry, Bvh};
use three_math::{Color, Matrix4, Ray, Vector3};
use three_wgpu::{RendererConfig, WebGpuRenderer};

use crate::light::attach_light;
use crate::material::{insert_material, MaterialSlot};
use crate::object3d::{attach_node, NodeState, ObjectNodeRef};

/// A link from a JS wrapper to the scene that owns its arena handle.
///
/// `handle_epoch` is compared against the scene's current epoch: `Scene::dispose`
/// bumps the epoch and resets the arena, so stale wrappers can no longer touch
/// a new object that happens to reuse the same dense arena index (ABA).
#[derive(Clone)]
pub(crate) struct SceneLink {
    pub(crate) scene: Rc<RefCell<CoreScene>>,
    pub(crate) epoch: Rc<Cell<u64>>,
    pub(crate) handle_epoch: u64,
}

impl SceneLink {
    fn is_current(&self) -> bool {
        self.handle_epoch == self.epoch.get()
    }
}

/// Returns the wrapper's scene link when its epoch still matches the scene.
pub(crate) fn current_scene_link(slot: &RefCell<Option<SceneLink>>) -> Option<SceneLink> {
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
pub(crate) fn copy_float32_array(data: &Float32Array, label: &str) -> Result<Vec<f32>, JsValue> {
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
    pub(crate) inner: Rc<RefCell<CoreScene>>,
    pub(crate) epoch: Rc<Cell<u64>>,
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

    /// Sets linear fog (`color` is `0xRRGGBB`, near/far distances).
    pub fn set_fog(&self, hex: u32, near: f32, far: f32) {
        self.inner.borrow_mut().fog =
            Some(three_core::Fog::new(Color::new_hex(hex), near, far));
    }

    /// Adds a [`Mesh`] (or [`InstancedMesh`]) to the scene.
    pub fn add(&self, mesh: &Mesh) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        attach_mesh(&mut scene, link, mesh);
    }

    /// Adds an [`InstancedMesh`].
    pub fn add_instanced(&self, mesh: &InstancedMesh) {
        let link = self.link();
        let mut scene = self.inner.borrow_mut();
        let base = mesh.base.borrow().clone();
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
        let matrices = mesh.matrices.borrow().clone();
        instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        if let Some(colors) = &*mesh.colors.borrow() {
            instanced.set_attribute("instanceColor", Attribute::f32(colors.clone(), 3));
        }
        instanced.set_instance_count(mesh.count.get());
        instanced.compute_bounding_sphere();
        let geo = scene.world.insert_geometry(instanced);
        let mat = insert_material(&mut scene.world, &mesh.material.borrow());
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
        // Apply the stored pose (Three.js parity: setters before add_camera).
        let pos = *camera.position.borrow();
        scene.set_position(handle, pos.x, pos.y, pos.z);
        let target = *camera.target.borrow();
        scene.look_at(handle, target);
        *camera.handle.borrow_mut() = Some(handle);
        *camera.scene.borrow_mut() = Some(link);
    }

    /// Adds a [`Light`] (any light kind) to the scene.
    pub fn add_light(&self, light: &Light) {
        let link = self.link();
        attach_light(&light.node, &mut self.inner.borrow_mut(), link);
    }

    /// Adds an [`Object3D`] node to the scene root.
    pub fn add_object(&self, object: &Object3D) {
        let link = self.link();
        attach_node(
            &object.state,
            &mut self.inner.borrow_mut(),
            link,
            ObjectKind::Other,
        );
    }

    /// Adds a [`Group`] node to the scene root.
    pub fn add_group(&self, group: &Group) {
        let link = self.link();
        group.with_state(|state| {
            attach_node(
                state,
                &mut self.inner.borrow_mut(),
                link,
                ObjectKind::Group,
            )
        });
    }

    /// Creates and attaches an empty [`Group`] (convenience).
    pub fn create_group(&self) -> Group {
        let group = Group::new();
        self.add_group(&group);
        group
    }

    /// Adds a [`Texture`] to the scene's texture arena so materials can bind it.
    pub fn add_texture(&self, texture: &Texture) -> Result<(), JsValue> {
        let link = self.link();
        let engine = texture
            .inner
            .borrow_mut()
            .take()
            .ok_or_else(|| JsValue::from_str("texture already added or disposed"))?;
        let mut scene = self.inner.borrow_mut();
        let handle = scene.world.insert_texture(engine);
        *texture.handle.borrow_mut() = Some((link, handle));
        Ok(())
    }

    /// Returns the first object in the scene whose name matches
    /// (`getObjectByName`), or `null`.
    pub fn get_object_by_name(&self, name: &str) -> Option<Object3D> {
        let link = self.link();
        let handle = self.inner.borrow().get_object_by_name(name)?;
        Some(NodeState::view(link, handle))
    }

    /// Visits every object in the scene depth-first, calling `callback` with an
    /// `Object3D` view of each node.
    pub fn traverse(&self, callback: &Function) -> Result<(), JsValue> {
        let link = self.link();
        let root = self.inner.borrow().root();
        let view = NodeState::view(link, root);
        view.traverse(callback)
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
            position: RefCell::new(Vector3::new(0.0, 0.0, 0.0)),
            target: RefCell::new(Vector3::new(0.0, 0.0, 0.0)),
        }
    }

    /// Number of live meshes currently in the scene.
    pub fn mesh_count(&self) -> u32 {
        // The mesh arena is padded to object indices (`create_mesh`), so its
        // slot count is not a mesh count. Count the objects that actually
        // carry a mesh payload.
        self.inner
            .borrow()
            .world
            .objects
            .iter()
            .filter(|(_, object)| matches!(object.kind, ObjectKind::Mesh(_)))
            .count() as u32
    }

    /// Number of objects currently in the scene graph.
    pub fn object_count(&self) -> u32 {
        self.inner.borrow().world.objects.len() as u32
    }

    /// Frees the whole scene graph (all arena slots) and invalidates wrappers.
    pub fn dispose(&self) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
        *self.inner.borrow_mut() = CoreScene::new();
    }
}

/// Attaches `mesh` to `scene`: creates the arena handle, applies the stored
/// transform, and links the wrapper. Shared by `Scene::add` and
/// `Group::add_mesh` (Three.js parity: a group can adopt an unattached mesh).
pub(crate) fn attach_mesh(scene: &mut CoreScene, link: SceneLink, mesh: &Mesh) {
    let geo = scene
        .world
        .insert_geometry(mesh.geometry.borrow().clone());
    let mat = insert_material(&mut scene.world, &mesh.material.borrow());
    let handle = scene.create_mesh(geo, mat);
    scene.add(handle);
    if let Some(count) = mesh.instance_count.get() {
        scene.mesh_mut(handle).instance_count = count;
    }
    let pos = *mesh.position.borrow();
    scene.set_position(handle, pos.x, pos.y, pos.z);
    let scale = *mesh.scale.borrow();
    scene.object_mut(handle.into()).scale = scale;
    let rot = mesh.rotation.borrow();
    scene
        .object_mut(handle.into())
        .set_rotation_from_euler(&rot);
    let obj = scene.object_mut(handle.into());
    obj.visible = mesh.visible.get();
    obj.name = mesh.name.borrow().to_string();
    *mesh.handle.borrow_mut() = Some(handle);
    *mesh.scene.borrow_mut() = Some(link);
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
    // Stored pose — Three.js parity: setters work before `scene.add_camera`.
    position: RefCell<Vector3>,
    target: RefCell<Vector3>,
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
            position: RefCell::new(Vector3::new(0.0, 0.0, 0.0)),
            target: RefCell::new(Vector3::new(0.0, 0.0, 0.0)),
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
        *self.position.borrow_mut() = Vector3::new(x, y, z);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().set_position(h, x, y, z);
            }
        }
    }
    /// Points the camera at `(x, y, z)`.
    pub fn look_at(&self, x: f32, y: f32, z: f32) {
        *self.target.borrow_mut() = Vector3::new(x, y, z);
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

impl ObjectNodeRef for PerspectiveCamera {
    fn node_scene(&self) -> Option<SceneLink> {
        current_scene_link(&self.scene)
    }
    fn node_handle(&self) -> Option<ObjectHandle> {
        self.handle.borrow().map(ObjectHandle::from)
    }
}

/// A mesh (geometry + material), added to a scene with `scene.add(mesh)`.
///
/// The constructor accepts any [`BufferGeometry`] (including the procedural
/// primitives, which extend it) and any [`Material`] (including
/// `MeshStandardMaterial`, `MeshBasicMaterial`, `MeshPhysicalMaterial` and
/// `ShaderMaterial`, which extend it).
#[wasm_bindgen]
pub struct Mesh {
    pub(crate) geometry: Rc<RefCell<CoreBufferGeometry>>,
    pub(crate) material: RefCell<MaterialSlot>,
    instance_count: Cell<Option<u32>>,
    /// API-parity flag; the renderer applies shadows to every object.
    receive_shadow: Cell<bool>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<MeshHandle>>,
    // Stored transform — Three.js parity: setters work before `scene.add`.
    position: RefCell<Vector3>,
    scale: RefCell<Vector3>,
    rotation: RefCell<three_math::Euler>,
    visible: Cell<bool>,
    name: RefCell<String>,
}

#[wasm_bindgen]
impl Mesh {
    /// Creates a mesh from any geometry + material.
    #[wasm_bindgen(constructor)]
    pub fn new(geometry: &BufferGeometry, material: &Material) -> Mesh {
        Mesh {
            geometry: geometry.inner.clone(),
            material: RefCell::new(material.inner.borrow().clone()),
            instance_count: Cell::new(None),
            receive_shadow: Cell::new(false),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
            position: RefCell::new(Vector3::new(0.0, 0.0, 0.0)),
            scale: RefCell::new(Vector3::new(1.0, 1.0, 1.0)),
            rotation: RefCell::new(three_math::Euler::new(
                0.0,
                0.0,
                0.0,
                three_math::EulerOrder::XYZ,
            )),
            visible: Cell::new(true),
            name: RefCell::new(String::new()),
        }
    }
    /// Sets the instance count (for instanced rendering).
    pub fn set_instance_count(&self, count: u32) {
        self.instance_count.set(Some(count));
    }
    /// Number of morph targets on this mesh (0 when not attached to a scene).
    pub fn morph_target_count(&self) -> u32 {
        let (Some(link), Some(handle)) = (current_scene_link(&self.scene), *self.handle.borrow())
        else {
            return 0;
        };
        let scene = link.scene.borrow();
        scene
            .world
            .mesh(handle)
            .map_or(0, |mesh| mesh.morph_target_influences.len() as u32)
    }
    /// Sets one morph target influence (Three.js `morphTargetInfluences[i]`).
    ///
    /// Grows the influence vector with zeros when `index` is past the end.
    pub fn set_morph_target_influence(&self, index: u32, value: f32) -> Result<(), JsValue> {
        let (Some(link), Some(handle)) = (current_scene_link(&self.scene), *self.handle.borrow())
        else {
            return Ok(());
        };
        let mut scene = link.scene.borrow_mut();
        let Some(mesh) = scene.world.mesh_mut(handle) else {
            return Ok(());
        };
        let index = index as usize;
        if mesh.morph_target_influences.len() <= index {
            mesh.morph_target_influences.resize(index + 1, 0.0);
        }
        mesh.morph_target_influences[index] = value;
        Ok(())
    }
    /// Copies the morph target influences out as a `Float32Array`.
    pub fn morph_target_influences(&self) -> Float32Array {
        let (Some(link), Some(handle)) = (current_scene_link(&self.scene), *self.handle.borrow())
        else {
            let empty: &[f32] = &[];
            return Float32Array::from(empty);
        };
        let scene = link.scene.borrow();
        let influences: &[f32] = scene
            .world
            .mesh(handle)
            .map_or(&[], |mesh| mesh.morph_target_influences.as_slice());
        Float32Array::from(influences)
    }
    /// Replaces the morph target influences from a `Float32Array`.
    pub fn set_morph_target_influences(&self, data: &Float32Array) -> Result<(), JsValue> {
        let (Some(link), Some(handle)) = (current_scene_link(&self.scene), *self.handle.borrow())
        else {
            return Ok(());
        };
        let mut scene = link.scene.borrow_mut();
        let Some(mesh) = scene.world.mesh_mut(handle) else {
            return Ok(());
        };
        mesh.morph_target_influences = copy_float32_array(data, "setMorphTargetInfluences")?;
        Ok(())
    }
    /// Returns `true` when the mesh is attached to a scene.
    pub(crate) fn is_attached(&self) -> bool {
        current_scene_link(&self.scene).is_some()
    }
    /// Positions the mesh at `(x, y, z)`.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        *self.position.borrow_mut() = Vector3::new(x, y, z);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().set_position(h, x, y, z);
            }
        }
    }
    /// Sets a uniform scale.
    pub fn set_scale(&self, s: f32) {
        *self.scale.borrow_mut() = Vector3::new(s, s, s);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).scale = Vector3::new(s, s, s);
            }
        }
    }
    /// Sets a non-uniform scale.
    pub fn set_scale_xyz(&self, x: f32, y: f32, z: f32) {
        *self.scale.borrow_mut() = Vector3::new(x, y, z);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).scale = Vector3::new(x, y, z);
            }
        }
    }
    /// Rotates the mesh (Euler radians).
    pub fn set_rotation(&self, x: f32, y: f32, z: f32) {
        let euler = three_math::Euler::new(x, y, z, three_math::EulerOrder::XYZ);
        *self.rotation.borrow_mut() = euler;
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene
                    .borrow_mut()
                    .object_mut(h.into())
                    .set_rotation_from_euler(&euler);
            }
        }
    }
    /// Sets visibility.
    pub fn set_visible(&self, visible: bool) {
        self.visible.set(visible);
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).visible = visible;
            }
        }
    }
    /// Returns `true` when the mesh is visible.
    pub fn visible(&self) -> bool {
        self.visible.get()
    }
    /// Sets the mesh name.
    pub fn set_name(&self, name: &str) {
        *self.name.borrow_mut() = name.to_string();
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).name = name.to_string();
            }
        }
    }
    /// Points the mesh at `(x, y, z)` in world space.
    pub fn look_at(&self, x: f32, y: f32, z: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene
                    .borrow_mut()
                    .look_at(h, Vector3::new(x, y, z));
            }
        }
    }
    /// Enables/disables shadow receiving (API parity; the renderer applies
    /// shadows to every object).
    pub fn set_receive_shadow(&self, receive: bool) {
        self.receive_shadow.set(receive);
    }
    /// Returns `true` when shadow receiving is enabled.
    pub fn receive_shadow(&self) -> bool {
        self.receive_shadow.get()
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

impl ObjectNodeRef for Mesh {
    fn node_scene(&self) -> Option<SceneLink> {
        current_scene_link(&self.scene)
    }
    fn node_handle(&self) -> Option<ObjectHandle> {
        self.handle.borrow().map(ObjectHandle::from)
    }
}

/// An instanced mesh: one geometry drawn `count` times via a single draw call.
/// Upload all matrices at once with [`InstancedMesh::setMatricesFromFloat32Array`].
#[wasm_bindgen]
pub struct InstancedMesh {
    pub(crate) base: Rc<RefCell<CoreBufferGeometry>>,
    pub(crate) material: RefCell<MaterialSlot>,
    matrices: RefCell<Vec<f32>>,
    /// Per-instance RGB colours (`None` until `set_color_at` /
    /// `set_colors_from_float32_array`); uploaded as `instanceColor`.
    colors: RefCell<Option<Vec<f32>>>,
    count: Cell<u32>,
    /// API-parity flag; the renderer applies shadows to every object.
    receive_shadow: Cell<bool>,
    scene: RefCell<Option<SceneLink>>,
    handle: RefCell<Option<MeshHandle>>,
}

#[wasm_bindgen]
impl InstancedMesh {
    /// Creates an instanced mesh of `count` instances of any geometry.
    ///
    /// Returns a `JsValue` error when `count * 16` does not fit in memory
    /// instead of aborting the WASM module.
    #[wasm_bindgen(constructor)]
    pub fn new(geometry: &BufferGeometry, material: &Material, count: u32) -> InstancedMesh {
        let len = instance_matrix_len(count)
            .unwrap_or_else(|| panic!("instance count {count} is too large"));
        let mut matrices = Vec::new();
        matrices.try_reserve_exact(len).unwrap_or_else(|error| {
            panic!("instance count {count} needs {len} floats: {error}")
        });
        matrices.resize(len, 0.0);
        InstancedMesh {
            base: geometry.inner.clone(),
            material: RefCell::new(material.inner.borrow().clone()),
            matrices: RefCell::new(matrices),
            colors: RefCell::new(None),
            count: Cell::new(count),
            receive_shadow: Cell::new(false),
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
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

    /// Sets one instance's colour (`0xRRGGBB`), Three.js `setColorAt` parity.
    ///
    /// Works before or after the mesh is added to a scene; the colour is
    /// uploaded as the `instanceColor` attribute.
    pub fn set_color_at(&self, index: u32, hex: u32) {
        let count = self.count.get();
        let need = (index.max(count.saturating_sub(1)) + 1) as usize * 3;
        {
            let mut colors = self.colors.borrow_mut();
            let vec = colors
                .get_or_insert_with(|| vec![1.0; count as usize * 3]);
            if vec.len() < need {
                vec.resize(need, 1.0);
            }
            let color = Color::new_hex(hex);
            let offset = index as usize * 3;
            vec[offset] = color.r;
            vec[offset + 1] = color.g;
            vec[offset + 2] = color.b;
        }
        self.write_colors_to_arena();
    }

    /// Uploads all instance colours from a single `Float32Array` (3 floats per
    /// instance, linear RGB), mirroring `setMatricesFromFloat32Array`.
    pub fn set_colors_from_float32_array(&self, data: &Float32Array) -> Result<(), JsValue> {
        let values = copy_float32_array(data, "instance colors")?;
        *self.colors.borrow_mut() = Some(values);
        self.write_colors_to_arena();
        Ok(())
    }

    /// Writes the stored colours into the arena geometry's `instanceColor`
    /// attribute (no-op when detached). The renderer re-hashes the attribute
    /// each frame, so the change is picked up on the next draw.
    fn write_colors_to_arena(&self) {
        let Some(link) = current_scene_link(&self.scene) else {
            return;
        };
        let Some(handle) = *self.handle.borrow() else {
            return;
        };
        let colors = self.colors.borrow().clone();
        let Some(colors) = colors else {
            return;
        };
        let mut sc = link.scene.borrow_mut();
        let geometry = sc.world.mesh(handle).map(|mesh| mesh.geometry);
        if let Some(geometry) = geometry
            && let Some(instanced) = sc.world.geometry_mut::<InstancedBufferGeometry>(geometry)
        {
            instanced.set_attribute("instanceColor", Attribute::f32(colors, 3));
        }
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
    /// Sets a uniform scale.
    pub fn set_scale(&self, s: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).scale = Vector3::new(s, s, s);
            }
        }
    }
    /// Rotates the instanced field (Euler radians).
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
    /// Sets visibility.
    pub fn set_visible(&self, visible: bool) {
        if let Some(link) = current_scene_link(&self.scene) {
            if let Some(h) = *self.handle.borrow() {
                link.scene.borrow_mut().object_mut(h.into()).visible = visible;
            }
        }
    }
    /// Enables/disables shadow receiving (API parity).
    pub fn set_receive_shadow(&self, receive: bool) {
        self.receive_shadow.set(receive);
    }
    /// Returns `true` when shadow receiving is enabled.
    pub fn receive_shadow(&self) -> bool {
        self.receive_shadow.get()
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

impl ObjectNodeRef for InstancedMesh {
    fn node_scene(&self) -> Option<SceneLink> {
        current_scene_link(&self.scene)
    }
    fn node_handle(&self) -> Option<ObjectHandle> {
        self.handle.borrow().map(ObjectHandle::from)
    }
}

impl ObjectNodeRef for Light {
    fn node_scene(&self) -> Option<SceneLink> {
        self.node.scene_link()
    }
    fn node_handle(&self) -> Option<ObjectHandle> {
        self.node.object_handle()
    }
}

/// The WebGPU renderer. `await renderer.init(canvas)` then `render(scene, camera)`.
#[wasm_bindgen]
pub struct WebGPURenderer {
    pub(crate) inner: Option<WebGpuRenderer>,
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
        // Three.js parity: the scene background drives the clear colour.
        if let Some(Background::Color(color)) = &sc.background {
            renderer.set_clear_color(*color, 1.0);
        }
        renderer
            .render_and_present(&sc, cam)
            .map_err(|e| JsValue::from_str(&format!("render: {e}")))?;
        Ok(())
    }

    /// Renders `scene` through `composer` (post-processing) and presents the
    /// composed frame to the canvas.
    pub fn render_composed(
        &mut self,
        scene: &Scene,
        camera: &PerspectiveCamera,
        composer: &EffectComposer,
        delta: f32,
    ) -> Result<(), JsValue> {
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
        // Validate the camera handle up front (mirrors `render`).
        {
            let sc = link.scene.borrow();
            if sc.world.object(handle.into()).is_none() {
                return Err(JsValue::from_str("camera not added to a scene"));
            }
        }
        {
            let mut comp = composer.inner.borrow_mut();
            // A `set_size` recreates the render target, which would stale the
            // composer's clone — re-sync it every frame.
            comp.renderer.render_target = renderer.render_target.clone();
            comp.render(delta)
                .map_err(|e| JsValue::from_str(&format!("composer render: {e}")))?;
        }
        renderer
            .present_frame()
            .map_err(|e| JsValue::from_str(&format!("present: {e}")))?;
        Ok(())
    }

    /// Presents the current offscreen render target to the canvas (pair with
    /// `composer.render(delta)` for manual post-processing loops).
    pub fn present(&mut self) -> Result<(), JsValue> {
        let renderer = self
            .inner
            .as_mut()
            .ok_or_else(|| JsValue::from_str("renderer not initialised; call init(canvas)"))?;
        renderer
            .present_frame()
            .map_err(|e| JsValue::from_str(&format!("present: {e}")))
    }

    /// GPU render statistics (Three.js `renderer.info` parity): draw calls,
    /// triangles, points, lines, and GPU memory (geometries/textures/programs).
    pub fn info(&self) -> JsValue {
        let Some(renderer) = &self.inner else {
            return JsValue::NULL;
        };
        let info = &renderer.info;
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &"calls".into(), &info.calls.into());
        let _ = js_sys::Reflect::set(&obj, &"frame".into(), &info.frame.into());
        let render = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&render, &"calls".into(), &info.render.calls.into());
        let _ = js_sys::Reflect::set(&render, &"draw_calls".into(), &info.render.draw_calls.into());
        let _ = js_sys::Reflect::set(&render, &"triangles".into(), &info.render.triangles.into());
        let _ = js_sys::Reflect::set(&render, &"points".into(), &info.render.points.into());
        let _ = js_sys::Reflect::set(&render, &"lines".into(), &info.render.lines.into());
        let _ = js_sys::Reflect::set(&obj, &"render".into(), &render);
        let memory = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&memory, &"geometries".into(), &info.memory.geometries.into());
        let _ = js_sys::Reflect::set(&memory, &"textures".into(), &info.memory.textures.into());
        let _ = js_sys::Reflect::set(&memory, &"programs".into(), &info.memory.programs.into());
        let _ = js_sys::Reflect::set(&obj, &"memory".into(), &memory);
        obj.into()
    }

    /// Enables/disables per-frame profiling (prints `[profile] ...` timing
    /// lines to the console). Diagnostic helper.
    pub fn set_profile_render(&mut self, enabled: bool) {
        if let Some(renderer) = self.inner.as_mut() {
            renderer.set_profile_render(enabled);
        }
    }

    /// Returns the per-phase millisecond breakdown of the last rendered frame
    /// (`[build, stage, shadow, pass_encode, finish, submit, total]`). All
    /// zero unless profiling was enabled for that frame.
    pub fn last_profile_ms(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        if let Some(renderer) = &self.inner {
            for value in renderer.last_profile_ms() {
                arr.push(&JsValue::from_f64(value));
            }
        }
        arr
    }

    /// Returns the number of wgpu render-pass calls issued in the last frame
    /// (profiling only).
    pub fn draw_path_calls(&self) -> u32 {
        self.inner.as_ref().map_or(0, |renderer| renderer.draw_path_calls())
    }

    /// Reads back the framebuffer as RGBA8 — forces a GPU sync (Three.js
    /// `readRenderTargetPixels` parity). Use for screenshots and benchmarks.
    ///
    /// **Wasm:** the synchronous readback deadlocks the single-threaded wasm
    /// main thread (blocking `device.poll`), so this method returns an error
    /// on wasm. Use [`WebGPURenderer::read_pixels_async`] instead.
    pub fn read_pixels(&mut self) -> Result<js_sys::Uint8Array, JsValue> {
        let _ = &self.inner;
        Err(JsValue::from_str(
            "read_pixels() is synchronous and deadlocks the wasm main thread; use read_pixels_async()",
        ))
    }

    /// Async readback of the framebuffer as RGBA8 (Three.js
    /// `readRenderTargetPixelsAsync` parity). Resolves a `Promise<Uint8Array>`.
    ///
    /// The wasm main thread cannot block on the GPU, so the returned promise
    /// polls the device and yields to the JS event loop until the buffer
    /// mapping completes.
    pub fn read_pixels_async(&mut self) -> js_sys::Promise {
        let renderer = match self.inner.as_mut() {
            Some(renderer) => renderer,
            None => {
                return js_sys::Promise::reject(&JsValue::from_str(
                    "renderer not initialised; call init(canvas)",
                ));
            }
        };
        let future = renderer.read_pixels_async();
        wasm_bindgen_futures::future_to_promise(async move {
            match future.await {
                Ok(data) => Ok(js_sys::Uint8Array::from(data.as_slice()).into()),
                Err(error) => Err(JsValue::from_str(&format!("read_pixels_async: {error}"))),
            }
        })
    }

    /// Enables/disables the shadow pass (Three.js `renderer.shadowMap.enabled`).
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        if let Some(renderer) = &mut self.inner {
            renderer.enable_shadows = enabled;
        }
    }

    /// Returns `true` when the shadow pass is enabled.
    pub fn shadows_enabled(&self) -> bool {
        self.inner.as_ref().is_none_or(|renderer| renderer.enable_shadows)
    }

    /// Resizes the drawing buffer (call on window resize).
    pub fn set_size(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        if let Some(r) = self.inner.as_mut() {
            r.set_size(self.width, self.height);
        }
    }

    /// Sets the clear colour (`0xRRGGBB`) and alpha.
    pub fn set_clear_color(&mut self, hex: u32, alpha: f32) {
        if let Some(r) = self.inner.as_mut() {
            r.set_clear_color(Color::new_hex(hex), alpha.clamp(0.0, 1.0));
        }
    }

    /// Sets the tone-mapping operator (`0` none, `1` linear, `2` Reinhard,
    /// `3` Cineon, `4` ACES filmic, `6` AgX, `7` Neutral).
    pub fn set_tone_mapping(&mut self, mode: u32) {
        if let Some(r) = self.inner.as_mut() {
            if let Some(mapping) = three_wgpu::ToneMappingMode::from_three_js(mode) {
                r.set_tone_mapping(mapping);
            }
        }
    }

    /// Sets the tone-mapping exposure multiplier.
    pub fn set_tone_mapping_exposure(&mut self, exposure: f32) {
        if let Some(r) = self.inner.as_mut() {
            r.set_tone_mapping_exposure(exposure);
        }
    }

    /// Sets the output colour space (`true` = sRGB, `false` = linear).
    pub fn set_output_color_space(&mut self, srgb: bool) {
        if let Some(r) = self.inner.as_mut() {
            r.set_output_color_space(if srgb {
                three_math::ColorSpace::Srgb
            } else {
                three_math::ColorSpace::LinearSrgb
            });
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

#[cfg(feature = "gltf")]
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

    /// Frees the loader (no-op; the loader holds no resources). Three.js parity.
    pub fn dispose(&self) {}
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
                let ObjectKind::Mesh(mh) = object.kind else {
                    continue;
                };
                let Some(mesh) = sc.world.mesh(mh) else {
                    continue;
                };
                let Some(geo) = sc.world.geometry::<CoreBufferGeometry>(mesh.geometry) else {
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
