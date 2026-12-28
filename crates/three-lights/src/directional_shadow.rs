//! `DirectionalLightShadow` — the shadow configuration of directional lights.
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/DirectionalLightShadow.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/DirectionalLightShadow.js).
//!
//! A directional light shines from a direction (not a point), so its shadow
//! camera is orthographic. Upstream the constructor is exactly:
//!
//! ```js
//! super( new OrthographicCamera( - 5, 5, 5, - 5, 0.5, 500 ) );
//! this.isDirectionalLightShadow = true;
//! ```
//!
//! # Cascades
//!
//! Directional shadows are the only type that supports cascaded shadow maps
//! (CSM). The split schemes and per-cascade matrices live in
//! [`crate::shadow_map`] ([`CascadeSplitMode`], [`CascadeConfig`],
//! [`ShadowMap::cascade_config`]); this type exposes convenience delegates
//! ([`DirectionalLightShadow::cascade_splits`],
//! [`DirectionalLightShadow::cascade_config`]) so the common case reads
//! naturally.
//!
//! # Access
//!
//! The typed camera is a public field (`shadow.camera.left`), and the shared
//! state is dereferenced (`shadow.bias`, `shadow.map_size`, ...). See
//! [`LightShadow`](crate::shadow::LightShadow).

// 1:1 Three.js parity requires exact float comparisons (cascade split tests).
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]

use std::ops::{Deref, DerefMut};

use three_core::OrthographicCamera;
use three_math::Matrix4;

use crate::shadow::{LightShadow, ShadowCamera};
use crate::shadow_map::{CASCADE_COUNT, CascadeConfig, CascadeSplitMode};

/// The shadow configuration of a directional light.
///
/// Wraps an orthographic shadow camera (upstream `-5, 5, 5, -5, 0.5, 500`)
/// and the shared [`LightShadow`] state.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalLightShadow {
    /// The orthographic shadow camera. Upstream defaults: `left: -5`,
    /// `right: 5`, `top: 5`, `bottom: -5`, `near: 0.5`, `far: 500`.
    pub camera: OrthographicCamera,
    /// The shared, camera-agnostic shadow state.
    pub base: LightShadow,
}

impl Default for DirectionalLightShadow {
    /// Returns [`DirectionalLightShadow::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl DirectionalLightShadow {
    /// Constructs a new directional light shadow with the upstream orthographic
    /// camera (`-5, 5, 5, -5, 0.5, 500`) and default shared state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            camera: OrthographicCamera::new(-5.0, 5.0, 5.0, -5.0, 0.5, 500.0),
            base: LightShadow::new(),
        }
    }

    /// Constructs a new directional light shadow around `camera`.
    #[must_use]
    pub fn with_camera(camera: OrthographicCamera) -> Self {
        Self {
            camera,
            base: LightShadow::new(),
        }
    }

    /// Returns the type-test flag (upstream `isDirectionalLightShadow`).
    #[must_use]
    pub fn is_directional_light_shadow(&self) -> bool {
        true
    }

    /// Returns the shadow camera as a [`ShadowCamera`] enum (by value; the
    /// camera is `Copy`).
    #[must_use]
    pub fn shadow_camera(&self) -> ShadowCamera {
        ShadowCamera::Orthographic(self.camera)
    }

    /// Updates the shadow camera and matrices for `light` (upstream
    /// `updateMatrices(light)`).
    ///
    /// `light_matrix_world` is the light's world matrix and
    /// `target_matrix_world` is the light target's world matrix.
    pub fn update_matrices(&mut self, light_matrix_world: &Matrix4, target_matrix_world: &Matrix4) {
        let mut camera = ShadowCamera::Orthographic(self.camera);
        self.base
            .update_matrices(&mut camera, light_matrix_world, target_matrix_world);
        if let ShadowCamera::Orthographic(camera) = camera {
            self.camera = camera;
        }
    }

    /// Computes the `CASCADE_COUNT + 1` cascade split distances for the given
    /// `near` / `far` range and `split_mode` (see
    /// [`CascadeConfig::compute_splits`]).
    ///
    /// The default [`CascadeSplitMode::Uniform`] scheme yields
    /// `[near, near + (far - near) / 4, ..., far]`, which for `near = 0` is
    /// exactly the upstream note `[near, far / 4, far / 2, far * 3 / 4, far]`.
    #[must_use]
    pub fn cascade_splits(
        &self,
        near: f32,
        far: f32,
        split_mode: CascadeSplitMode,
    ) -> [f32; CASCADE_COUNT + 1] {
        CascadeConfig::compute_splits(near, far, split_mode)
    }

    /// Computes the full cascade configuration for this shadow (see
    /// [`CascadeConfig::compute`]).
    #[must_use]
    pub fn cascade_config(
        &self,
        resolution: u32,
        near: f32,
        far: f32,
        split_mode: CascadeSplitMode,
    ) -> CascadeConfig {
        CascadeConfig::compute(resolution, near, far, split_mode)
    }

    /// Sets up the shadow for a `CASCADE_COUNT`-cascade atlas laid out as a
    /// 2×2 grid, returning the cascade configuration.
    ///
    /// The viewports are written into [`LightShadow::viewports`] /
    /// [`LightShadow::viewport_count`] / [`LightShadow::frame_extents`] so the
    /// renderer can pass them to [`LightShadow::update_matrix`]. Following the
    /// upstream convention (see `WebGLShadowMap`), each viewport is a `1×1`
    /// rectangle in *viewport units* — the full frame spans
    /// `frame_extents = (2, 2)` units — not normalized `[0, 1]` coordinates.
    pub fn setup_cascades(
        &mut self,
        resolution: u32,
        near: f32,
        far: f32,
        split_mode: CascadeSplitMode,
    ) -> CascadeConfig {
        let config = CascadeConfig::compute(resolution, near, far, split_mode);
        // 2×2 grid: cascade i occupies column (i % 2), row (i / 2). Each
        // viewport is a 1×1 unit rectangle (upstream convention).
        let mut viewports = Vec::with_capacity(CASCADE_COUNT);
        for i in 0..CASCADE_COUNT {
            let col = (i % 2) as f32;
            let row = (i / 2) as f32;
            viewports.push(three_math::Vector4::new(col, row, 1.0, 1.0));
        }
        self.base.viewports = viewports;
        self.base.viewport_count = CASCADE_COUNT as u32;
        self.base.frame_extents = three_math::Vector2::new(2.0, 2.0);
        config
    }
}

impl Deref for DirectionalLightShadow {
    type Target = LightShadow;

    fn deref(&self) -> &LightShadow {
        &self.base
    }
}

impl DerefMut for DirectionalLightShadow {
    fn deref_mut(&mut self) -> &mut LightShadow {
        &mut self.base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn directional_defaults() {
        let shadow = DirectionalLightShadow::new();
        assert!(shadow.is_directional_light_shadow());
        // Upstream orthographic camera: -5, 5, 5, -5, 0.5, 500.
        assert_eq!(shadow.camera.left, -5.0);
        assert_eq!(shadow.camera.right, 5.0);
        assert_eq!(shadow.camera.top, 5.0);
        assert_eq!(shadow.camera.bottom, -5.0);
        assert_eq!(shadow.camera.near, 0.5);
        assert_eq!(shadow.camera.far, 500.0);
        assert_eq!(shadow.camera.zoom, 1.0);
        // Shared defaults are dereferenced.
        assert_eq!(shadow.intensity, 1.0);
        assert_eq!(shadow.bias, 0.0);
        assert_eq!(shadow.normal_bias, 0.0);
        assert_eq!(shadow.radius, 1.0);
        assert_eq!(shadow.blur_samples, 8);
        assert_eq!(shadow.map_size, Vector2::new(512.0, 512.0));
    }

    #[test]
    fn directional_shadow_camera() {
        // Acceptance: directional_shadow_camera (agent 22 mirror).
        let shadow = DirectionalLightShadow::new();
        // The camera is a directly-typed orthographic camera.
        let camera: &OrthographicCamera = &shadow.camera;
        assert_eq!(camera.left, -5.0);
        assert_eq!(camera.right, 5.0);
        // The enum view matches.
        assert!(shadow.shadow_camera().is_orthographic());
    }

    #[test]
    fn directional_update_matrices() {
        let mut shadow = DirectionalLightShadow::new();
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(0.0, 0.0, 0.0);
        shadow.update_matrices(&light_world, &target_world);
        // The typed camera's world matrix was updated in place.
        assert_near(shadow.camera.matrix_world.elements[13], 10.0, 1e-5);
        // The shared frustum / matrix were recomputed.
        assert_ne!(shadow.matrix, Matrix4::identity());
    }

    #[test]
    fn directional_cascade_split() {
        // Acceptance: directional_cascade_split.
        let shadow = DirectionalLightShadow::new();

        // Uniform split with near = 0: [0, far/4, far/2, far*3/4, far].
        let splits = shadow.cascade_splits(0.0, 1000.0, CascadeSplitMode::Uniform);
        assert_eq!(splits.len(), 5);
        assert_near(splits[0], 0.0, 1e-5);
        assert_near(splits[1], 250.0, 1e-4);
        assert_near(splits[2], 500.0, 1e-4);
        assert_near(splits[3], 750.0, 1e-4);
        assert_near(splits[4], 1000.0, 1e-4);

        // Uniform split with a non-zero near: near + (far - near) * i / 4.
        let splits = shadow.cascade_splits(10.0, 1000.0, CascadeSplitMode::Uniform);
        assert_near(splits[0], 10.0, 1e-5);
        assert_near(splits[1], 257.5, 1e-4);
        assert_near(splits[2], 505.0, 1e-4);
        assert_near(splits[3], 752.5, 1e-4);
        assert_near(splits[4], 1000.0, 1e-5);

        // Logarithmic split: near * (far / near) ^ (i / 4).
        let splits = shadow.cascade_splits(1.0, 10000.0, CascadeSplitMode::Logarithmic);
        assert_near(splits[0], 1.0, 1e-5);
        assert_near(splits[1], 10.0, 1e-3);
        assert_near(splits[2], 100.0, 1e-3);
        assert_near(splits[3], 1000.0, 1e-3);
        assert_near(splits[4], 10000.0, 1e-2);

        // Practical split (lambda = 0.5) is the average of uniform + log.
        let uniform = shadow.cascade_splits(1.0, 10000.0, CascadeSplitMode::Uniform);
        let log = shadow.cascade_splits(1.0, 10000.0, CascadeSplitMode::Logarithmic);
        let practical = shadow.cascade_splits(1.0, 10000.0, CascadeSplitMode::Practical);
        for i in 0..5 {
            assert_near(practical[i], f32::midpoint(uniform[i], log[i]), 1e-3);
        }
    }

    #[test]
    fn directional_cascade_config() {
        let shadow = DirectionalLightShadow::new();
        let config = shadow.cascade_config(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
        assert_eq!(config.resolution, 1024);
        assert_eq!(config.matrices.len(), CASCADE_COUNT);
        assert_eq!(config.splits.len(), CASCADE_COUNT + 1);
        // Each cascade matrix differs (different near / far).
        assert_ne!(config.matrices[0], config.matrices[1]);
        // The splits match the delegate.
        let splits = shadow.cascade_splits(0.5, 500.0, CascadeSplitMode::Uniform);
        assert_eq!(config.splits, splits);
    }

    #[test]
    fn directional_setup_cascades() {
        let mut shadow = DirectionalLightShadow::new();
        let config = shadow.setup_cascades(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
        assert_eq!(shadow.viewport_count, CASCADE_COUNT as u32);
        assert_eq!(shadow.viewports.len(), CASCADE_COUNT);
        assert_eq!(shadow.frame_extents, Vector2::new(2.0, 2.0));
        // 2×2 grid viewports in upstream viewport units (each 1×1).
        assert_eq!(
            shadow.viewports[0],
            three_math::Vector4::new(0.0, 0.0, 1.0, 1.0)
        );
        assert_eq!(
            shadow.viewports[1],
            three_math::Vector4::new(1.0, 0.0, 1.0, 1.0)
        );
        assert_eq!(
            shadow.viewports[2],
            three_math::Vector4::new(0.0, 1.0, 1.0, 1.0)
        );
        assert_eq!(
            shadow.viewports[3],
            three_math::Vector4::new(1.0, 1.0, 1.0, 1.0)
        );
        assert_eq!(config.splits.len(), 5);
    }

    #[test]
    fn directional_deref_and_copy() {
        let mut shadow = DirectionalLightShadow::new();
        // Deref / DerefMut expose the shared state.
        shadow.bias = -0.0005;
        shadow.map_size = Vector2::new(2048.0, 2048.0);
        assert_eq!(shadow.base.bias, -0.0005);
        assert_eq!(shadow.base.map_size, Vector2::new(2048.0, 2048.0));

        let mut other = DirectionalLightShadow::new();
        other.copy_from(&shadow.base);
        assert_eq!(other.bias, -0.0005);

        // with_camera preserves the shared defaults.
        let custom = DirectionalLightShadow::with_camera(OrthographicCamera::new(
            -10.0, 10.0, 10.0, -10.0, 0.1, 100.0,
        ));
        assert_eq!(custom.camera.left, -10.0);
        assert_eq!(custom.intensity, 1.0);
    }
}
