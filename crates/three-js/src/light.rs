//! Light wrappers: the [`Light`] base class plus [`AmbientLight`],
//! [`PointLight`], [`SpotLight`], [`HemisphereLight`] and [`DirectionalLight`].
//!
//! Every light **extends** [`Light`] (Three.js parity), so a single
//! `scene.addLight(light)` / `object3D.addLight(light)` accepts any of them.
//!
//! The engine's `three_core::Light` payload carries `kind`, `color`,
//! `intensity`, `cast_shadow` and a shadow config; the per-kind parameters
//! (`distance`, `decay`, `angle`, `penumbra`, ground colour) are kept on the
//! wrapper for API parity. Shadow casting is honoured by the renderer; every
//! object receives shadows (the arena `Object3D` has no per-object flag).

use std::cell::{Cell, RefCell};

use three_core::{LightHandle, LightKind, ShadowConfig};
use three_math::{Color, Vector3};
use wasm_bindgen::prelude::*;

use crate::{current_scene_link, SceneLink};

/// Shared arena link + transform of every light wrapper.
#[derive(Clone)]
pub(crate) struct LightNode {
    /// Light colour (`0xRRGGBB`).
    pub color: Cell<u32>,
    /// Light intensity.
    pub intensity: Cell<f32>,
    /// Local position.
    pub x: Cell<f32>,
    pub y: Cell<f32>,
    pub z: Cell<f32>,
    /// Whether the light casts shadows.
    pub cast_shadow: Cell<bool>,
    /// Shadow map configuration (Three.js `light.shadow` parity).
    pub shadow: RefCell<ShadowConfig>,
    /// The engine light kind.
    pub kind: LightKind,
    /// The scene that owns the arena handle, once attached.
    pub scene: RefCell<Option<SceneLink>>,
    /// The arena handle, once attached.
    pub handle: RefCell<Option<LightHandle>>,
}

impl LightNode {
    pub(crate) fn new(color: u32, intensity: f32, kind: LightKind) -> Self {
        Self {
            color: Cell::new(color),
            intensity: Cell::new(intensity),
            x: Cell::new(0.0),
            y: Cell::new(1.0),
            z: Cell::new(0.0),
            cast_shadow: Cell::new(false),
            shadow: RefCell::new(ShadowConfig {
                map_size: [2048, 2048],
                ..ShadowConfig::default()
            }),
            kind,
            scene: RefCell::new(None),
            handle: RefCell::new(None),
        }
    }

    /// Writes the cached state into the arena light (no-op when detached).
    pub(crate) fn apply(&self) {
        let Some(link) = current_scene_link(&self.scene) else {
            return;
        };
        let Some(handle) = *self.handle.borrow() else {
            return;
        };
        let mut sc = link.scene.borrow_mut();
        let Some(light) = sc.world.light_mut(handle) else {
            return;
        };
        light.kind = self.kind;
        light.color = Color::new_hex(self.color.get());
        light.intensity = self.intensity.get();
        light.cast_shadow = self.cast_shadow.get();
        if light.cast_shadow {
            light.shadow = Some(*self.shadow.borrow());
        } else {
            light.shadow = None;
        }
        sc.set_position(handle, self.x.get(), self.y.get(), self.z.get());
        sc.look_at(handle, Vector3::new(0.0, 0.0, 0.0));
    }

    pub(crate) fn scene_link(&self) -> Option<SceneLink> {
        current_scene_link(&self.scene)
    }

    pub(crate) fn object_handle(&self) -> Option<three_core::ObjectHandle> {
        self.handle.borrow().map(three_core::ObjectHandle::from)
    }

    pub(crate) fn dispose(&self) {
        if let (Some(link), Some(handle)) = (
            current_scene_link(&self.scene),
            self.handle.borrow_mut().take(),
        ) {
            let _ = link.scene.borrow_mut().world.remove_object(handle.into());
        }
        *self.scene.borrow_mut() = None;
    }
}

/// Creates an arena light, applies the cached state, parents it to the scene
/// root and stores the link on `node`.
pub(crate) fn attach_light(
    node: &LightNode,
    scene: &mut three_core::Scene,
    link: SceneLink,
) -> LightHandle {
    let handle = scene.create_light();
    {
        let light = scene.light_mut(handle);
        light.kind = node.kind;
        light.color = Color::new_hex(node.color.get());
        light.intensity = node.intensity.get();
        light.cast_shadow = node.cast_shadow.get();
        if light.cast_shadow {
            light.shadow = Some(*node.shadow.borrow());
        }
    }
    scene.set_position(handle, node.x.get(), node.y.get(), node.z.get());
    scene.look_at(handle, Vector3::new(0.0, 0.0, 0.0));
    scene.add(handle);
    *node.scene.borrow_mut() = Some(link);
    *node.handle.borrow_mut() = Some(handle);
    handle
}

/// The light base class (Three.js `Light`).
///
/// Holds the shared [`LightNode`]; the concrete lights extend it and add their
/// typed parameters.
#[wasm_bindgen]
pub struct Light {
    pub(crate) node: LightNode,
}

#[wasm_bindgen]
impl Light {
    /// Creates a default (white ambient) light.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Light {
        Light {
            node: LightNode::new(0xff_ffff, 1.0, LightKind::Ambient),
        }
    }

    /// Wraps a light node (internal; used by the subclasses).
    pub(crate) fn from_node(node: LightNode) -> Light {
        Light { node }
    }

    /// Sets the light position.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        self.node.x.set(x);
        self.node.y.set(y);
        self.node.z.set(z);
        self.node.apply();
    }

    /// Sets the light colour (`0xRRGGBB`).
    pub fn set_color(&self, color: u32) {
        self.node.color.set(color);
        self.node.apply();
    }

    /// Sets the light intensity.
    pub fn set_intensity(&self, intensity: f32) {
        self.node.intensity.set(intensity);
        self.node.apply();
    }

    /// Enables/disables shadow casting.
    pub fn set_cast_shadow(&self, cast: bool) {
        self.node.cast_shadow.set(cast);
        self.node.apply();
    }

    /// Returns `true` when the light casts shadows.
    pub fn cast_shadow(&self) -> bool {
        self.node.cast_shadow.get()
    }

    /// Sets the shadow map resolution in pixels (Three.js `light.shadow.mapSize`).
    pub fn set_shadow_map_size(&self, width: u32, height: u32) {
        self.node.shadow.borrow_mut().map_size = [width, height];
        self.node.apply();
    }

    /// Sets the shadow depth bias (Three.js `light.shadow.bias`).
    pub fn set_shadow_bias(&self, bias: f32) {
        self.node.shadow.borrow_mut().bias = bias;
        self.node.apply();
    }

    /// Sets the shadow normal offset (Three.js `light.shadow.normalBias`).
    pub fn set_shadow_normal_bias(&self, normal_bias: f32) {
        self.node.shadow.borrow_mut().normal_bias = normal_bias;
        self.node.apply();
    }

    /// Sets the PCF blur radius (Three.js `light.shadow.radius`).
    pub fn set_shadow_radius(&self, radius: f32) {
        self.node.shadow.borrow_mut().radius = radius;
        self.node.apply();
    }

    /// Sets the shadow camera frustum (Three.js `light.shadow.camera`).
    pub fn set_shadow_camera(
        &self,
        near: f32,
        far: f32,
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
    ) {
        {
            let mut shadow = self.node.shadow.borrow_mut();
            shadow.camera_near = near;
            shadow.camera_far = far;
            shadow.camera_left = left;
            shadow.camera_right = right;
            shadow.camera_top = top;
            shadow.camera_bottom = bottom;
        }
        self.node.apply();
    }

    /// Frees the light's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        self.node.dispose();
    }
}

/// An ambient light (uniform, unlit fill).
#[wasm_bindgen(extends = Light)]
pub struct AmbientLight {}

#[wasm_bindgen]
impl AmbientLight {
    /// Creates an ambient light (`color` is `0xRRGGBB`, intensity ~1).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, intensity: f32) -> AmbientLight {
        AmbientLight {
            parent: Light::from_node(LightNode::new(color, intensity, LightKind::Ambient)).into(),
        }
    }
}

/// A point light (radiates in all directions from a position).
#[wasm_bindgen(extends = Light)]
pub struct PointLight {
    /// Distance falloff (0 = no cutoff); API parity only.
    distance: Cell<f32>,
    /// Physically-based decay exponent; API parity only.
    decay: Cell<f32>,
}

#[wasm_bindgen]
impl PointLight {
    /// Creates a point light (`color` is `0xRRGGBB`, intensity ~1).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, intensity: f32, distance: f32, decay: f32) -> PointLight {
        PointLight {
            parent: Light::from_node(LightNode::new(color, intensity, LightKind::Point)).into(),
            distance: Cell::new(distance),
            decay: Cell::new(decay),
        }
    }

    /// Sets the distance falloff (0 = no cutoff).
    pub fn set_distance(&self, distance: f32) {
        self.distance.set(distance);
    }

    /// Sets the decay exponent.
    pub fn set_decay(&self, decay: f32) {
        self.decay.set(decay);
    }
}

/// A spotlight (a directional cone from a position).
#[wasm_bindgen(extends = Light)]
pub struct SpotLight {
    /// Cone half-angle in radians; API parity only.
    angle: Cell<f32>,
    /// Edge softness in `[0, 1]`; API parity only.
    penumbra: Cell<f32>,
    /// Distance falloff (0 = no cutoff); API parity only.
    distance: Cell<f32>,
    /// Physically-based decay exponent; API parity only.
    decay: Cell<f32>,
}

#[wasm_bindgen]
impl SpotLight {
    /// Creates a spotlight (`color` is `0xRRGGBB`, intensity ~1,
    /// `angle` in radians, `penumbra` in `[0, 1]`).
    #[wasm_bindgen(constructor)]
    pub fn new(
        color: u32,
        intensity: f32,
        angle: f32,
        penumbra: f32,
        distance: f32,
        decay: f32,
    ) -> SpotLight {
        SpotLight {
            parent: Light::from_node(LightNode::new(color, intensity, LightKind::Spot)).into(),
            angle: Cell::new(angle),
            penumbra: Cell::new(penumbra),
            distance: Cell::new(distance),
            decay: Cell::new(decay),
        }
    }

    /// Sets the cone half-angle in radians.
    pub fn set_angle(&self, angle: f32) {
        self.angle.set(angle);
    }

    /// Sets the edge softness in `[0, 1]`.
    pub fn set_penumbra(&self, penumbra: f32) {
        self.penumbra.set(penumbra);
    }

    /// Sets the distance falloff (0 = no cutoff).
    pub fn set_distance(&self, distance: f32) {
        self.distance.set(distance);
    }

    /// Sets the decay exponent.
    pub fn set_decay(&self, decay: f32) {
        self.decay.set(decay);
    }
}

/// A hemisphere light (sky / ground gradient).
#[wasm_bindgen(extends = Light)]
pub struct HemisphereLight {
    /// Ground colour (`0xRRGGBB`); API parity only.
    ground_color: Cell<u32>,
}

#[wasm_bindgen]
impl HemisphereLight {
    /// Creates a hemisphere light (`sky_color` / `ground_color` are `0xRRGGBB`).
    #[wasm_bindgen(constructor)]
    pub fn new(sky_color: u32, ground_color: u32, intensity: f32) -> HemisphereLight {
        HemisphereLight {
            parent: Light::from_node(LightNode::new(sky_color, intensity, LightKind::Hemisphere))
                .into(),
            ground_color: Cell::new(ground_color),
        }
    }

    /// Sets the ground colour (`0xRRGGBB`).
    pub fn set_ground_color(&self, color: u32) {
        self.ground_color.set(color);
    }
}

/// A directional light (parallel rays from a direction).
#[wasm_bindgen(extends = Light)]
pub struct DirectionalLight {}

#[wasm_bindgen]
impl DirectionalLight {
    /// Creates a directional light (`color` is `0xRRGGBB`, intensity ~1).
    #[wasm_bindgen(constructor)]
    pub fn new(color: u32, intensity: f32) -> DirectionalLight {
        let node = LightNode::new(color, intensity, LightKind::Directional);
        node.x.set(5.0);
        node.y.set(10.0);
        node.z.set(7.0);
        DirectionalLight {
            parent: Light::from_node(node).into(),
        }
    }
}
