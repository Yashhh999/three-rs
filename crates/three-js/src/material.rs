//! Material + texture wrappers: [`Material`] (base), [`MeshStandardMaterial`],
//! [`MeshBasicMaterial`], [`MeshPhysicalMaterial`], [`ShaderMaterial`],
//! [`Texture`] and [`TextureLoader`].
//!
//! Every material **extends** [`Material`] (Three.js parity), so a `Mesh`
//! constructor accepts any of them. The base holds the internal
//! [`MaterialSlot`] enum; `Scene::add` inserts the concrete engine material
//! into the world's type-erased material arena.

use std::cell::RefCell;

use js_sys::Float32Array;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsValue;

use three_materials::{
    MeshBasicMaterial as CoreBasicMaterial, MeshBasicMaterialParameters,
    MeshPhysicalMaterial as CorePhysicalMaterial, MeshPhysicalMaterialParameters,
    MeshStandardMaterial as CoreStandardMaterial, MeshStandardMaterialParameters,
    ShaderMaterial as CoreShaderMaterial, ShaderMaterialParameters, Texture as CoreTexture,
    Uniform, UniformValue, Wrapping,
};
use three_math::{Color, ColorSpace, Matrix4, Vector2};

use crate::{copy_float32_array, SceneLink};

/// The concrete engine material carried by a [`crate::Mesh`] /
/// [`crate::InstancedMesh`].
#[derive(Clone)]
pub(crate) enum MaterialSlot {
    /// A `MeshStandardMaterial`.
    Standard(CoreStandardMaterial),
    /// A `MeshBasicMaterial`.
    Basic(CoreBasicMaterial),
    /// A `MeshPhysicalMaterial`.
    Physical(CorePhysicalMaterial),
    /// A `ShaderMaterial`.
    Shader(CoreShaderMaterial),
}

/// Inserts a [`MaterialSlot`] into the world, returning the arena handle.
pub(crate) fn insert_material(
    world: &mut three_core::World,
    slot: &MaterialSlot,
) -> three_core::MaterialHandle {
    match slot {
        MaterialSlot::Standard(m) => world.insert_material(m.clone()),
        MaterialSlot::Basic(m) => world.insert_material(m.clone()),
        MaterialSlot::Physical(m) => world.insert_material(m.clone()),
        MaterialSlot::Shader(m) => world.insert_material(m.clone()),
    }
}

/// The material base class (Three.js `Material`).
///
/// Holds the concrete engine material; the subclasses (`MeshStandardMaterial`,
/// `MeshBasicMaterial`, `MeshPhysicalMaterial`, `ShaderMaterial`) extend it and
/// add their typed setters.
#[wasm_bindgen]
pub struct Material {
    pub(crate) inner: RefCell<MaterialSlot>,
}

#[wasm_bindgen]
impl Material {
    /// Creates a default (white standard) material.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Material {
        Material::from_slot(MaterialSlot::Standard(CoreStandardMaterial::new(
            MeshStandardMaterialParameters::default(),
        )))
    }

    /// Wraps a concrete material slot (internal; used by the subclasses).
    pub(crate) fn from_slot(slot: MaterialSlot) -> Material {
        Material {
            inner: RefCell::new(slot),
        }
    }

    /// Frees the material.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = MaterialSlot::Standard(CoreStandardMaterial::default());
    }

    /// Binds a colour map (must be added to the scene first).
    pub fn set_map(&self, texture: &Texture) -> Result<(), JsValue> {
        let handle = texture.handle()?;
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => m.parameters.map = Some(handle),
            MaterialSlot::Basic(m) => m.parameters.map = Some(handle),
            MaterialSlot::Physical(m) => m.parameters.map = Some(handle),
            MaterialSlot::Shader(_) => {}
        }
        Ok(())
    }

    /// Binds an environment map (must be added to the scene first).
    ///
    /// The renderer prefilters the equirectangular texture into a mip chain
    /// and lights `MeshStandardMaterial` / `MeshPhysicalMaterial` with it
    /// (diffuse irradiance + roughness-selected specular radiance).
    pub fn set_env_map(&self, texture: &Texture) -> Result<(), JsValue> {
        let handle = texture.handle()?;
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => m.parameters.env_map = Some(handle),
            MaterialSlot::Basic(m) => m.parameters.env_map = Some(handle),
            MaterialSlot::Physical(m) => m.parameters.env_map = Some(handle),
            MaterialSlot::Shader(_) => {}
        }
        Ok(())
    }

    /// Sets the environment-map intensity (default `1.0`).
    pub fn set_env_map_intensity(&self, intensity: f32) {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => m.parameters.env_map_intensity = intensity,
            MaterialSlot::Physical(m) => m.parameters.env_map_intensity = intensity,
            MaterialSlot::Basic(_) | MaterialSlot::Shader(_) => {}
        }
    }

    /// Binds an emissive map (must be added to the scene first).
    ///
    /// The renderer samples it at the fragment UV and multiplies it by the
    /// material's emissive colour × intensity (Three.js `emissiveMap`
    /// parity). Materials without one sample a white fallback, so
    /// `emissive * white == emissive`.
    pub fn set_emissive_map(&self, texture: &Texture) -> Result<(), JsValue> {
        let handle = texture.handle()?;
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => m.parameters.emissive_map = Some(handle),
            MaterialSlot::Physical(m) => m.parameters.emissive_map = Some(handle),
            MaterialSlot::Basic(_) | MaterialSlot::Shader(_) => {}
        }
        Ok(())
    }

    /// Sets opacity in `[0, 1]` (enables transparency when `< 1`).
    pub fn set_opacity(&self, opacity: f32) {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => {
                m.parameters.opacity = opacity;
                m.parameters.transparent = opacity < 1.0;
            }
            MaterialSlot::Basic(m) => {
                m.parameters.opacity = opacity;
                m.parameters.transparent = opacity < 1.0;
            }
            MaterialSlot::Physical(m) => {
                m.parameters.opacity = opacity;
                m.parameters.transparent = opacity < 1.0;
            }
            MaterialSlot::Shader(m) => {
                m.parameters.opacity = opacity;
                m.parameters.transparent = opacity < 1.0;
            }
        }
    }

    /// Sets wireframe rendering.
    pub fn set_wireframe(&self, wireframe: bool) {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => m.parameters.wireframe = wireframe,
            MaterialSlot::Basic(m) => m.parameters.wireframe = wireframe,
            MaterialSlot::Physical(m) => m.parameters.wireframe = wireframe,
            MaterialSlot::Shader(m) => m.parameters.wireframe = wireframe,
        }
    }

    /// Runs `f` with the standard material (no-op when the slot differs).
    pub(crate) fn with_standard<R>(&self, f: impl FnOnce(&mut CoreStandardMaterial) -> R) -> Option<R> {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Standard(m) => Some(f(m)),
            _ => None,
        }
    }

    /// Runs `f` with the basic material (no-op when the slot differs).
    pub(crate) fn with_basic<R>(&self, f: impl FnOnce(&mut CoreBasicMaterial) -> R) -> Option<R> {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Basic(m) => Some(f(m)),
            _ => None,
        }
    }

    /// Runs `f` with the physical material (no-op when the slot differs).
    pub(crate) fn with_physical<R>(&self, f: impl FnOnce(&mut CorePhysicalMaterial) -> R) -> Option<R> {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Physical(m) => Some(f(m)),
            _ => None,
        }
    }

    /// Runs `f` with the shader material (no-op when the slot differs).
    pub(crate) fn with_shader<R>(&self, f: impl FnOnce(&mut CoreShaderMaterial) -> R) -> Option<R> {
        let mut inner = self.inner.borrow_mut();
        match &mut *inner {
            MaterialSlot::Shader(m) => Some(f(m)),
            _ => None,
        }
    }
}

/// A standard PBR material (extends [`Material`]).
#[wasm_bindgen(extends = Material)]
pub struct MeshStandardMaterial {}

#[wasm_bindgen]
impl MeshStandardMaterial {
    /// Creates a material. `color` is `0xRRGGBB`, roughness/metalness in `[0,1]`.
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, roughness: f32, metalness: f32) -> MeshStandardMaterial {
        MeshStandardMaterial {
            parent: Material::from_slot(MaterialSlot::Standard(
                CoreStandardMaterial::new(MeshStandardMaterialParameters {
                    color: Color::new_hex(color),
                    roughness,
                    metalness,
                    ..MeshStandardMaterialParameters::default()
                }),
            ))
            .into(),
        }
    }

    /// Sets the colour (`0xRRGGBB`).
    pub fn set_color(&self, color: u32) {
        self.parent
            .borrow()
            .with_standard(|m| m.parameters.color = Color::new_hex(color));
    }
    /// Sets roughness in `[0, 1]`.
    pub fn set_roughness(&self, roughness: f32) {
        self.parent
            .borrow()
            .with_standard(|m| m.parameters.roughness = roughness);
    }
    /// Sets metalness in `[0, 1]`.
    pub fn set_metalness(&self, metalness: f32) {
        self.parent
            .borrow()
            .with_standard(|m| m.parameters.metalness = metalness);
    }
    /// Sets the emissive colour (`0xRRGGBB`).
    pub fn set_emissive(&self, color: u32) {
        self.parent
            .borrow()
            .with_standard(|m| m.parameters.emissive = Color::new_hex(color));
    }
    /// Sets the emissive intensity.
    pub fn set_emissive_intensity(&self, intensity: f32) {
        self.parent
            .borrow()
            .with_standard(|m| m.parameters.emissive_intensity = intensity);
    }
}

/// An unlit material (extends [`Material`], Three.js `MeshBasicMaterial`).
#[wasm_bindgen(extends = Material)]
pub struct MeshBasicMaterial {}

#[wasm_bindgen]
impl MeshBasicMaterial {
    /// Creates a basic material (`color` is `0xRRGGBB`).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32) -> MeshBasicMaterial {
        MeshBasicMaterial {
            parent: Material::from_slot(MaterialSlot::Basic(
                CoreBasicMaterial::new(MeshBasicMaterialParameters {
                    color: Color::new_hex(color),
                    ..MeshBasicMaterialParameters::default()
                }),
            ))
            .into(),
        }
    }

    /// Sets the colour (`0xRRGGBB`).
    pub fn set_color(&self, color: u32) {
        self.parent
            .borrow()
            .with_basic(|m| m.parameters.color = Color::new_hex(color));
    }
}

/// A physically based material with clearcoat / transmission / sheen (extends
/// [`Material`], Three.js `MeshPhysicalMaterial`).
#[wasm_bindgen(extends = Material)]
pub struct MeshPhysicalMaterial {}

#[wasm_bindgen]
impl MeshPhysicalMaterial {
    /// Creates a physical material (`color` is `0xRRGGBB`).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, roughness: f32, metalness: f32) -> MeshPhysicalMaterial {
        MeshPhysicalMaterial {
            parent: Material::from_slot(MaterialSlot::Physical(
                CorePhysicalMaterial::new(MeshPhysicalMaterialParameters {
                    color: Color::new_hex(color),
                    roughness,
                    metalness,
                    ..MeshPhysicalMaterialParameters::default()
                }),
            ))
            .into(),
        }
    }

    /// Sets the colour (`0xRRGGBB`).
    pub fn set_color(&self, color: u32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.color = Color::new_hex(color));
    }
    /// Sets roughness in `[0, 1]`.
    pub fn set_roughness(&self, roughness: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.roughness = roughness);
    }
    /// Sets metalness in `[0, 1]`.
    pub fn set_metalness(&self, metalness: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.metalness = metalness);
    }
    /// Sets the clearcoat layer intensity in `[0, 1]`.
    pub fn set_clearcoat(&self, clearcoat: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.clearcoat = clearcoat);
    }
    /// Sets the clearcoat roughness.
    pub fn set_clearcoat_roughness(&self, roughness: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.clearcoat_roughness = roughness);
    }
    /// Sets optical transmission in `[0, 1]` (glass).
    pub fn set_transmission(&self, transmission: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.transmission = transmission);
    }
    /// Sets the index of refraction.
    pub fn set_ior(&self, ior: f32) {
        self.parent.borrow().with_physical(|m| m.parameters.ior = ior);
    }
    /// Sets the volume thickness for transmission.
    pub fn set_thickness(&self, thickness: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.thickness = thickness);
    }
    /// Sets the sheen intensity in `[0, 1]`.
    pub fn set_sheen(&self, sheen: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.sheen = sheen);
    }
    /// Sets the emissive colour (`0xRRGGBB`).
    pub fn set_emissive(&self, color: u32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.emissive = Color::new_hex(color));
    }
    /// Sets the emissive intensity.
    pub fn set_emissive_intensity(&self, intensity: f32) {
        self.parent
            .borrow()
            .with_physical(|m| m.parameters.emissive_intensity = intensity);
    }
}

/// A custom-shader material (extends [`Material`], Three.js `ShaderMaterial`).
///
/// Shaders are **WGSL** source strings (the engine has no GLSL frontend);
/// `projectionMatrix` / `modelViewMatrix` are prepended automatically.
#[wasm_bindgen(extends = Material)]
pub struct ShaderMaterial {}

#[wasm_bindgen]
impl ShaderMaterial {
    /// Creates a shader material from WGSL vertex + fragment sources.
    #[wasm_bindgen(constructor)]
    pub fn new(vertex_shader: &str, fragment_shader: &str) -> ShaderMaterial {
        ShaderMaterial {
            parent: Material::from_slot(MaterialSlot::Shader(
                CoreShaderMaterial::new(ShaderMaterialParameters {
                    vertex_shader: vertex_shader.to_string(),
                    fragment_shader: fragment_shader.to_string(),
                    ..ShaderMaterialParameters::default()
                }),
            ))
            .into(),
        }
    }

    /// Replaces the vertex shader source.
    pub fn set_vertex_shader(&self, source: &str) {
        self.parent
            .borrow()
            .with_shader(|m| m.parameters.vertex_shader = source.to_string());
    }

    /// Replaces the fragment shader source.
    pub fn set_fragment_shader(&self, source: &str) {
        self.parent
            .borrow()
            .with_shader(|m| m.parameters.fragment_shader = source.to_string());
    }

    /// Sets a `float` uniform (creating it when absent).
    pub fn set_uniform_float(&self, name: &str, value: f32) {
        self.parent
            .borrow()
            .with_shader(|m| set_uniform(m, name, UniformValue::Float(value)));
    }

    /// Sets an `int` uniform.
    pub fn set_uniform_int(&self, name: &str, value: i32) {
        self.parent
            .borrow()
            .with_shader(|m| set_uniform(m, name, UniformValue::Int(value)));
    }

    /// Sets a `bool` uniform.
    pub fn set_uniform_bool(&self, name: &str, value: bool) {
        self.parent
            .borrow()
            .with_shader(|m| set_uniform(m, name, UniformValue::Bool(value)));
    }

    /// Sets a `vec3` uniform.
    pub fn set_uniform_vec3(&self, name: &str, x: f32, y: f32, z: f32) {
        self.parent.borrow().with_shader(|m| {
            set_uniform(
                m,
                name,
                UniformValue::Vec3(three_math::Vector3::new(x, y, z)),
            )
        });
    }

    /// Sets a `vec4` uniform.
    pub fn set_uniform_vec4(&self, name: &str, x: f32, y: f32, z: f32, w: f32) {
        self.parent.borrow().with_shader(|m| {
            set_uniform(
                m,
                name,
                UniformValue::Vec4(three_math::Vector4::new(x, y, z, w)),
            )
        });
    }

    /// Sets a colour uniform (`0xRRGGBB`).
    pub fn set_uniform_color(&self, name: &str, color: u32) {
        self.parent
            .borrow()
            .with_shader(|m| set_uniform(m, name, UniformValue::Color(Color::new_hex(color))));
    }

    /// Sets a `mat4` uniform from 16 column-major floats.
    pub fn set_uniform_mat4(&self, name: &str, data: &Float32Array) -> Result<(), JsValue> {
        let values = copy_float32_array(data, "mat4 uniform")?;
        if values.len() < 16 {
            return Err(JsValue::from_str("mat4 uniform needs 16 floats"));
        }
        let mut matrix = Matrix4::identity();
        matrix.elements.copy_from_slice(&values[..16]);
        self.parent
            .borrow()
            .with_shader(|m| set_uniform(m, name, UniformValue::Mat4(matrix)));
        Ok(())
    }

    /// Adds (or replaces) a `#define` directive.
    pub fn set_define(&self, name: &str, value: &str) {
        self.parent
            .borrow()
            .with_shader(|m| m.set_define(name, value));
    }
}

/// Sets a uniform by name, preserving insertion order when it already exists.
fn set_uniform(material: &mut CoreShaderMaterial, name: &str, value: UniformValue) {
    let uniforms = &mut material.parameters.uniforms;
    if let Some(uniform) = uniforms.iter_mut().find(|uniform| uniform.name == name) {
        uniform.set_value(value);
    } else {
        uniforms.push(Uniform::new(name, value));
    }
}

/// A GPU texture resource. Add it to a scene with `scene.addTexture(texture)`
/// before binding it to a material.
#[wasm_bindgen]
pub struct Texture {
    pub(crate) inner: RefCell<Option<CoreTexture>>,
    pub(crate) handle: RefCell<Option<(SceneLink, three_core::TextureHandle)>>,
}

#[wasm_bindgen]
impl Texture {
    /// Creates an empty texture (no pixel data).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Texture {
        Texture {
            inner: RefCell::new(Some(CoreTexture::new())),
            handle: RefCell::new(None),
        }
    }

    /// Creates a texture from an engine texture (internal).
    pub(crate) fn from_engine(texture: CoreTexture) -> Texture {
        Texture {
            inner: RefCell::new(Some(texture)),
            handle: RefCell::new(None),
        }
    }

    /// Returns the arena handle when the texture is attached to a scene.
    pub(crate) fn handle(&self) -> Result<three_core::TextureHandle, JsValue> {
        let (_, handle) = self.handle.borrow().clone().ok_or_else(|| {
            JsValue::from_str("texture not added to a scene; call scene.addTexture(texture)")
        })?;
        Ok(handle)
    }

    /// Applies `f` to the engine texture (pending or world-resident).
    fn apply(&self, f: impl FnOnce(&mut CoreTexture)) -> Result<(), JsValue> {
        if let Some(texture) = self.inner.borrow_mut().as_mut() {
            f(texture);
            return Ok(());
        }
        let (link, handle) = self
            .handle
            .borrow()
            .clone()
            .ok_or_else(|| JsValue::from_str("texture not added to a scene"))?;
        let mut sc = link.scene.borrow_mut();
        let texture = sc
            .world
            .texture_mut::<CoreTexture>(handle)
            .ok_or_else(|| JsValue::from_str("texture handle is not live"))?;
        f(texture);
        Ok(())
    }

    /// Marks the texture as sRGB (colour maps) or linear (data maps).
    pub fn set_color_space(&self, srgb: bool) {
        let _ = self.apply(|texture| {
            texture.color_space = if srgb {
                ColorSpace::Srgb
            } else {
                ColorSpace::NoColorSpace
            };
        });
    }

    /// Sets repeat wrapping on both axes.
    pub fn set_wrap_repeat(&self) {
        let _ = self.apply(|texture| {
            texture.wrap_s = Wrapping::Repeat;
            texture.wrap_t = Wrapping::Repeat;
        });
    }

    /// Sets clamp-to-edge wrapping on both axes.
    pub fn set_wrap_clamp(&self) {
        let _ = self.apply(|texture| {
            texture.wrap_s = Wrapping::ClampToEdge;
            texture.wrap_t = Wrapping::ClampToEdge;
        });
    }

    /// Sets the vertical flip flag.
    pub fn set_flip_y(&self, flip: bool) {
        let _ = self.apply(|texture| texture.flip_y = flip);
    }

    /// Sets the repeat factors.
    pub fn set_repeat(&self, x: f32, y: f32) {
        let _ = self.apply(|texture| texture.repeat = Vector2::new(x, y));
    }

    /// Sets the UV offset.
    pub fn set_offset(&self, x: f32, y: f32) {
        let _ = self.apply(|texture| texture.offset = Vector2::new(x, y));
    }

    /// Sets the UV rotation in radians.
    pub fn set_rotation(&self, angle: f32) {
        let _ = self.apply(|texture| texture.rotation = angle);
    }

    /// Flags the texture for re-upload (call after mutating pixel data).
    pub fn set_needs_update(&self) {
        let _ = self.apply(|texture| texture.mark_needs_update());
    }

    /// Returns the texture name.
    pub fn name(&self) -> String {
        if let Some(texture) = self.inner.borrow().as_ref() {
            return texture.name.clone();
        }
        if let Some((link, handle)) = self.handle.borrow().clone() {
            let sc = link.scene.borrow();
            if let Some(texture) = sc.world.texture::<CoreTexture>(handle) {
                return texture.name.clone();
            }
        }
        String::new()
    }

    /// Sets the texture name.
    pub fn set_name(&self, name: &str) {
        let _ = self.apply(|texture| texture.name = name.to_string());
    }

    /// Frees the texture (and detaches it from its scene).
    pub fn dispose(&self) {
        if let Some((link, handle)) = self.handle.borrow_mut().take() {
            let _ = link.scene.borrow_mut().world.remove_texture(handle);
        }
        *self.inner.borrow_mut() = None;
    }
}

/// Loads image bytes / URLs into [`Texture`] resources (Three.js `TextureLoader`).
#[wasm_bindgen]
pub struct TextureLoader;

#[wasm_bindgen]
impl TextureLoader {
    /// Creates a texture loader.
    #[wasm_bindgen(constructor)]
    pub fn new() -> TextureLoader {
        TextureLoader
    }

    /// Decodes image bytes (PNG / JPEG / ...) into a texture.
    pub fn load_from_bytes(&self, data: &[u8]) -> Result<Texture, JsValue> {
        let loader = three_loaders::TextureLoader::new();
        let texture = loader
            .parse(data)
            .map_err(|error| JsValue::from_str(&format!("texture decode: {error}")))?;
        Ok(Texture::from_engine(texture))
    }

    /// Fetches `url` and decodes it into a texture (async).
    pub async fn load_from_url(&self, url: &str) -> Result<Texture, JsValue> {
        let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
        let promise = window.fetch_with_str(url);
        let response_value = wasm_bindgen_futures::JsFuture::from(promise)
            .await
            .map_err(|error| JsValue::from_str(&format!("fetch {url}: {error:?}")))?;
        let response: web_sys::Response = response_value
            .dyn_into()
            .map_err(|_| JsValue::from_str("fetch did not return a Response"))?;
        let array_buffer_promise = response
            .array_buffer()
            .map_err(|error| JsValue::from_str(&format!("arrayBuffer: {error:?}")))?;
        let array_buffer = wasm_bindgen_futures::JsFuture::from(array_buffer_promise)
            .await
            .map_err(|error| JsValue::from_str(&format!("arrayBuffer: {error:?}")))?;
        let bytes = js_sys::Uint8Array::new(&array_buffer).to_vec();
        let loader = three_loaders::TextureLoader::new();
        let texture = loader
            .parse(&bytes)
            .map_err(|error| JsValue::from_str(&format!("texture decode: {error}")))?;
        Ok(Texture::from_engine(texture))
    }

    /// Frees the loader.
    pub fn dispose(&self) {}
}
