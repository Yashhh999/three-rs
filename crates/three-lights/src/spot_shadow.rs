//! `SpotLightShadow` — the shadow configuration of spot lights.
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/SpotLightShadow.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/SpotLightShadow.js).
//!
//! ```js
//! super( new PerspectiveCamera( 50, 1, 0.5, 500 ) );
//! this.isSpotLightShadow = true;
//! this.focus = 1;
//! this.aspect = 1;
//! ```
//!
//! # Field of view
//!
//! A spot light's shadow camera is a perspective camera whose field of view
//! tracks the spotlight cone. Upstream `updateMatrices(light)` computes:
//!
//! ```text
//! fov    = RAD2DEG * 2 * light.angle * focus
//! aspect = ( mapSize.width / mapSize.height ) * aspect
//! far    = light.distance || camera.far
//! ```
//!
//! and only calls `camera.updateProjectionMatrix()` when one of `fov`,
//! `aspect` or `far` actually changed. `light.angle` is in **radians** (the
//! default `SpotLight.angle` is `PI / 3`), so the camera fov is the full cone
//! angle in degrees, scaled by [`SpotLightShadow::focus`].
//!
//! # Focus
//!
//! [`SpotLightShadow::focus`] is the percentage of the spotlight's field of
//! view used by the shadow camera, in `[0, 1]`. A value of `1` (the default)
//! matches the full cone; smaller values tighten the shadow frustum (and thus
//! increase shadow resolution) at the cost of clipping the cone edges.

// 1:1 Three.js parity requires exact float comparisons (upstream uses
// `light.distance || camera.far` and `fov !== camera.fov`).
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]

use std::ops::{Deref, DerefMut};

use three_core::PerspectiveCamera;
use three_math::{Matrix4, RAD2DEG};

use crate::shadow::{LightShadow, ShadowCamera};

/// The shadow configuration of a spot light.
///
/// Wraps a perspective shadow camera (upstream `50, 1, 0.5, 500`), the shared
/// [`LightShadow`] state, and the spot-specific `focus` / `aspect` factors.
#[derive(Clone, Debug, PartialEq)]
pub struct SpotLightShadow {
    /// The perspective shadow camera. Upstream defaults: `fov: 50`,
    /// `aspect: 1`, `near: 0.5`, `far: 500`. The fov / aspect / far are
    /// overwritten by [`SpotLightShadow::update_matrices`] to track the
    /// spotlight cone.
    pub camera: PerspectiveCamera,
    /// The shared, camera-agnostic shadow state.
    pub base: LightShadow,
    /// Used to focus the shadow camera: the camera's field of view is set as a
    /// percentage of the spotlight's field of view. Range `[0, 1]`. Default
    /// `1`.
    pub focus: f32,
    /// Texture aspect ratio multiplier. Default `1`.
    pub aspect: f32,
}

impl Default for SpotLightShadow {
    /// Returns [`SpotLightShadow::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl SpotLightShadow {
    /// Constructs a new spot light shadow with the upstream perspective camera
    /// (`50, 1, 0.5, 500`), `focus: 1`, `aspect: 1` and default shared state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            camera: PerspectiveCamera::new(50.0, 1.0, 0.5, 500.0),
            base: LightShadow::new(),
            focus: 1.0,
            aspect: 1.0,
        }
    }

    /// Constructs a new spot light shadow around `camera`.
    #[must_use]
    pub fn with_camera(camera: PerspectiveCamera) -> Self {
        Self {
            camera,
            base: LightShadow::new(),
            focus: 1.0,
            aspect: 1.0,
        }
    }

    /// Returns the type-test flag (upstream `isSpotLightShadow`).
    #[must_use]
    pub fn is_spot_light_shadow(&self) -> bool {
        true
    }

    /// Returns the shadow camera as a [`ShadowCamera`] enum (by value; the
    /// camera is `Copy`).
    #[must_use]
    pub fn shadow_camera(&self) -> ShadowCamera {
        ShadowCamera::Perspective(self.camera)
    }

    /// Returns the camera field of view (degrees) for a spotlight cone of
    /// `angle` radians: `RAD2DEG * 2 * angle * focus`.
    ///
    /// This is the fov [`SpotLightShadow::update_matrices`] would apply.
    #[must_use]
    pub fn fov_for_angle(&self, angle: f32) -> f32 {
        RAD2DEG * 2.0 * angle * self.focus
    }

    /// Returns the camera aspect ratio: `(map_size.width / map_size.height) *
    /// aspect`.
    #[must_use]
    pub fn computed_aspect(&self) -> f32 {
        (self.base.map_size.x / self.base.map_size.y) * self.aspect
    }

    /// Updates the shadow camera and matrices for `light` (upstream
    /// `updateMatrices(light)`).
    ///
    /// `light_matrix_world` is the light's world matrix, `target_matrix_world`
    /// is the light target's world matrix, `angle` is the spotlight cone angle
    /// in **radians** and `distance` is the light's `distance` field (`0`
    /// means "use the camera's far plane", mirroring upstream
    /// `light.distance || camera.far`).
    ///
    /// The camera fov / aspect / far are recomputed and the projection matrix
    /// refreshed only when one of them changed, then the base look-at / shadow
    /// matrix / frustum update runs.
    pub fn update_matrices(
        &mut self,
        light_matrix_world: &Matrix4,
        target_matrix_world: &Matrix4,
        angle: f32,
        distance: f32,
    ) {
        // fov = RAD2DEG * 2 * light.angle * focus
        let fov = RAD2DEG * 2.0 * angle * self.focus;
        // aspect = (mapSize.width / mapSize.height) * aspect
        let aspect = (self.base.map_size.x / self.base.map_size.y) * self.aspect;
        // far = light.distance || camera.far
        let far = if distance == 0.0 {
            self.camera.far
        } else {
            distance
        };

        if fov != self.camera.fov || aspect != self.camera.aspect || far != self.camera.far {
            self.camera.fov = fov;
            self.camera.aspect = aspect;
            self.camera.far = far;
            self.camera.update_projection_matrix();
        }

        // super.updateMatrices(light)
        let mut camera = ShadowCamera::Perspective(self.camera);
        self.base
            .update_matrices(&mut camera, light_matrix_world, target_matrix_world);
        if let ShadowCamera::Perspective(camera) = camera {
            self.camera = camera;
        }
    }
}

impl Deref for SpotLightShadow {
    type Target = LightShadow;

    fn deref(&self) -> &LightShadow {
        &self.base
    }
}

impl DerefMut for SpotLightShadow {
    fn deref_mut(&mut self) -> &mut LightShadow {
        &mut self.base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::CoordinateSystem;
    use three_math::Vector2;

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    /// Builds a translation matrix.
    fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
        let mut m = Matrix4::identity();
        m.elements[12] = x;
        m.elements[13] = y;
        m.elements[14] = z;
        m
    }

    #[test]
    fn spot_defaults() {
        let shadow = SpotLightShadow::new();
        assert!(shadow.is_spot_light_shadow());
        // Upstream perspective camera: 50, 1, 0.5, 500.
        assert_eq!(shadow.camera.fov, 50.0);
        assert_eq!(shadow.camera.aspect, 1.0);
        assert_eq!(shadow.camera.near, 0.5);
        assert_eq!(shadow.camera.far, 500.0);
        assert_eq!(shadow.focus, 1.0);
        assert_eq!(shadow.aspect, 1.0);
        // Shared defaults are dereferenced.
        assert_eq!(shadow.intensity, 1.0);
        assert_eq!(shadow.bias, 0.0);
        assert_eq!(shadow.normal_bias, 0.0);
        assert_eq!(shadow.radius, 1.0);
        assert_eq!(shadow.blur_samples, 8);
        assert_eq!(shadow.map_size, Vector2::new(512.0, 512.0));
    }

    #[test]
    fn spot_perspective_frustum() {
        // Acceptance: spot_perspective_frustum.
        let mut shadow = SpotLightShadow::new();
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(0.0, 0.0, 0.0);

        // angle = PI / 3 (60 degrees) -> fov = 120 degrees.
        let angle = std::f32::consts::FRAC_PI_3;
        shadow.update_matrices(&light_world, &target_world, angle, 0.0);
        assert_near(shadow.camera.fov, 120.0, 1e-4);
        assert_eq!(shadow.camera.aspect, 1.0);
        assert_eq!(shadow.camera.far, 500.0);

        // The frustum is a perspective frustum (the camera is perspective).
        assert!(shadow.shadow_camera().is_perspective());
        // The shadow matrix / frustum were recomputed.
        assert_ne!(shadow.matrix, Matrix4::identity());
        for plane in &shadow.frustum.planes {
            let len = (plane.normal.x * plane.normal.x
                + plane.normal.y * plane.normal.y
                + plane.normal.z * plane.normal.z)
                .sqrt();
            assert_near(len, 1.0, 1e-4);
        }
    }

    #[test]
    fn spot_fov_tracks_angle_and_focus() {
        let mut shadow = SpotLightShadow::new();
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);

        // focus = 0.5 halves the fov.
        shadow.focus = 0.5;
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_2,
            0.0,
        );
        // angle = PI/2 (90 deg) * 2 * 0.5 = 90 deg.
        assert_near(shadow.camera.fov, 90.0, 1e-4);

        // fov_for_angle matches the applied fov.
        assert_near(
            shadow.fov_for_angle(std::f32::consts::FRAC_PI_2),
            90.0,
            1e-4,
        );
    }

    #[test]
    fn spot_aspect_tracks_map_size() {
        let mut shadow = SpotLightShadow::new();
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);

        // A 2:1 map makes the camera aspect 2.
        shadow.map_size = Vector2::new(1024.0, 512.0);
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_3,
            0.0,
        );
        assert_near(shadow.camera.aspect, 2.0, 1e-5);
        assert_near(shadow.computed_aspect(), 2.0, 1e-5);

        // The aspect multiplier stacks on top.
        shadow.aspect = 0.5;
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_3,
            0.0,
        );
        assert_near(shadow.camera.aspect, 1.0, 1e-5);
    }

    #[test]
    fn spot_distance_overrides_far() {
        let mut shadow = SpotLightShadow::new();
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);

        // distance = 0 keeps the camera far plane.
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_3,
            0.0,
        );
        assert_eq!(shadow.camera.far, 500.0);

        // distance > 0 overrides the far plane.
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_3,
            50.0,
        );
        assert_eq!(shadow.camera.far, 50.0);
    }

    #[test]
    fn spot_projection_matrix_only_updated_on_change() {
        let mut shadow = SpotLightShadow::new();
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);
        let angle = std::f32::consts::FRAC_PI_3;

        shadow.update_matrices(&light_world, &target_world, angle, 0.0);
        let projection = shadow.camera.projection_matrix;

        // A second identical update must not change the projection matrix.
        shadow.update_matrices(&light_world, &target_world, angle, 0.0);
        assert_eq!(shadow.camera.projection_matrix, projection);

        // A changed angle must refresh it.
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_4,
            0.0,
        );
        assert_ne!(shadow.camera.projection_matrix, projection);
    }

    #[test]
    fn spot_deref_and_copy() {
        let mut shadow = SpotLightShadow::new();
        shadow.bias = -0.0005;
        shadow.map_size = Vector2::new(2048.0, 2048.0);
        assert_eq!(shadow.base.bias, -0.0005);

        let mut other = SpotLightShadow::new();
        other.copy_from(&shadow.base);
        assert_eq!(other.bias, -0.0005);

        let custom = SpotLightShadow::with_camera(PerspectiveCamera::new(40.0, 1.0, 0.1, 100.0));
        assert_eq!(custom.camera.fov, 40.0);
        assert_eq!(custom.focus, 1.0);
        assert_eq!(custom.intensity, 1.0);
    }

    #[test]
    fn spot_coordinate_system_preserved() {
        let mut shadow = SpotLightShadow::new();
        shadow.camera.coordinate_system = CoordinateSystem::WebGpu;
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);
        shadow.update_matrices(
            &light_world,
            &target_world,
            std::f32::consts::FRAC_PI_3,
            0.0,
        );
        // The coordinate system is not clobbered by the update.
        assert_eq!(shadow.camera.coordinate_system, CoordinateSystem::WebGpu);
    }
}
