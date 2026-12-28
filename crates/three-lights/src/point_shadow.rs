//! `PointLightShadow` — the shadow configuration of point lights.
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/PointLightShadow.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/PointLightShadow.js)
//! plus the cube-face rendering logic of `WebGLShadowMap` / `PointShadowNode`.
//!
//! ```js
//! super( new PerspectiveCamera( 90, 1, 0.5, 500 ) );
//! this.isPointLightShadow = true;
//! ```
//!
//! A point light emits in every direction, so its shadow is a **cube map**
//! rendered from six perspective cameras, each with a 90° field of view. The
//! six faces are, in upstream order, `+X, -X, +Y, -Y, +Z, -Z`.
//!
//! # Rendering model
//!
//! Unlike directional / spot shadows, the shadow matrix of a point light is a
//! pure translation by `-lightPosition` (the shader derives the cube
//! direction from the world position and samples the cube map). The camera is
//! re-oriented per face by [`PointLightShadow::update_face`], which also
//! rebuilds the per-face frustum used for culling.
//!
//! The cube-face directions / up vectors differ between the WebGL and WebGPU
//! coordinate systems (the WebGPU variant negates the X faces); the correct
//! set is selected from the camera's [`CoordinateSystem`].

// 1:1 Three.js parity requires exact float comparisons (upstream uses
// `light.distance || camera.far` and `far !== camera.far`).
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]

use three_core::{CoordinateSystem, PerspectiveCamera};
use three_math::{Frustum, Matrix4, Vector3};

use crate::shadow::{
    LightShadow, ShadowCamera, matrix_position, set_frustum_from_projection_matrix,
};

/// The number of cube faces rendered for a point light shadow.
pub const CUBE_FACE_COUNT: usize = 6;

/// Cube face directions for the WebGL coordinate system.
///
/// Face order: `+X, -X, +Y, -Y, +Z, -Z` (upstream `_cubeDirections`).
pub const CUBE_DIRECTIONS_WEBGL: [Vector3; CUBE_FACE_COUNT] = [
    Vector3::new(1.0, 0.0, 0.0),
    Vector3::new(-1.0, 0.0, 0.0),
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, -1.0, 0.0),
    Vector3::new(0.0, 0.0, 1.0),
    Vector3::new(0.0, 0.0, -1.0),
];

/// Cube face up vectors for the WebGL coordinate system.
///
/// Face order: `+X, -X, +Y, -Y, +Z, -Z` (upstream `_cubeUps`).
pub const CUBE_UPS_WEBGL: [Vector3; CUBE_FACE_COUNT] = [
    Vector3::new(0.0, -1.0, 0.0),
    Vector3::new(0.0, -1.0, 0.0),
    Vector3::new(0.0, 0.0, 1.0),
    Vector3::new(0.0, 0.0, -1.0),
    Vector3::new(0.0, -1.0, 0.0),
    Vector3::new(0.0, -1.0, 0.0),
];

/// Cube face directions for the WebGPU coordinate system.
///
/// Same face order as the WebGL set, but the X faces are negated (upstream
/// `_cubeDirectionsWebGPU` in `PointShadowNode.js`).
pub const CUBE_DIRECTIONS_WEBGPU: [Vector3; CUBE_FACE_COUNT] = [
    Vector3::new(-1.0, 0.0, 0.0),
    Vector3::new(1.0, 0.0, 0.0),
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, -1.0, 0.0),
    Vector3::new(0.0, 0.0, 1.0),
    Vector3::new(0.0, 0.0, -1.0),
];

/// Cube face up vectors for the WebGPU coordinate system.
///
/// Face order: `+X, -X, +Y, -Y, +Z, -Z` (upstream `_cubeUpsWebGPU`).
pub const CUBE_UPS_WEBGPU: [Vector3; CUBE_FACE_COUNT] = [
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, 0.0, -1.0),
    Vector3::new(0.0, 0.0, 1.0),
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, 1.0, 0.0),
];

/// The shadow configuration of a point light.
///
/// Wraps a 90° perspective shadow camera (upstream `90, 1, 0.5, 500`) and the
/// shared [`LightShadow`] state.
#[derive(Clone, Debug, PartialEq)]
pub struct PointLightShadow {
    /// The perspective shadow camera. Upstream defaults: `fov: 90`,
    /// `aspect: 1`, `near: 0.5`, `far: 500`. Only the width of
    /// [`LightShadow::map_size`] is used (all six faces are square).
    pub camera: PerspectiveCamera,
    /// The shared, camera-agnostic shadow state.
    pub base: LightShadow,
}

impl Default for PointLightShadow {
    /// Returns [`PointLightShadow::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl PointLightShadow {
    /// Constructs a new point light shadow with the upstream 90° perspective
    /// camera (`90, 1, 0.5, 500`) and default shared state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            camera: PerspectiveCamera::new(90.0, 1.0, 0.5, 500.0),
            base: LightShadow::new(),
        }
    }

    /// Constructs a new point light shadow around `camera`.
    #[must_use]
    pub fn with_camera(camera: PerspectiveCamera) -> Self {
        Self {
            camera,
            base: LightShadow::new(),
        }
    }

    /// Returns the type-test flag (upstream `isPointLightShadow`).
    #[must_use]
    pub fn is_point_light_shadow(&self) -> bool {
        true
    }

    /// Returns the number of cube faces rendered for this shadow (`6`).
    #[must_use]
    pub fn face_count(&self) -> usize {
        CUBE_FACE_COUNT
    }

    /// Returns the shadow camera as a [`ShadowCamera`] enum (by value; the
    /// camera is `Copy`).
    #[must_use]
    pub fn shadow_camera(&self) -> ShadowCamera {
        ShadowCamera::Perspective(self.camera)
    }

    /// Returns the cube face directions for the camera's coordinate system.
    #[must_use]
    pub fn cube_directions(&self) -> &[Vector3; CUBE_FACE_COUNT] {
        if self.camera.coordinate_system == CoordinateSystem::WebGpu {
            &CUBE_DIRECTIONS_WEBGPU
        } else {
            &CUBE_DIRECTIONS_WEBGL
        }
    }

    /// Returns the cube face up vectors for the camera's coordinate system.
    #[must_use]
    pub fn cube_ups(&self) -> &[Vector3; CUBE_FACE_COUNT] {
        if self.camera.coordinate_system == CoordinateSystem::WebGpu {
            &CUBE_UPS_WEBGPU
        } else {
            &CUBE_UPS_WEBGL
        }
    }

    /// Updates the shadow camera position and the shadow matrix for `light`
    /// (upstream `updateMatrices(light)`, point-light branch).
    ///
    /// `light_matrix_world` is the light's world matrix and `distance` is the
    /// light's `distance` field (`0` means "use the camera's far plane",
    /// mirroring upstream `light.distance || camera.far`).
    ///
    /// This positions the camera at the light and sets the shadow matrix to
    /// the translation by `-lightPosition`. The per-face orientation and
    /// frustum are produced by [`PointLightShadow::update_face`].
    pub fn update_matrices(&mut self, light_matrix_world: &Matrix4, distance: f32) {
        let light_position = matrix_position(light_matrix_world);

        // far = light.distance || camera.far
        let far = if distance == 0.0 {
            self.camera.far
        } else {
            distance
        };
        if far != self.camera.far {
            self.camera.far = far;
            self.camera.update_projection_matrix();
        }

        // camera.position = lightPosition (parentless, so local == world).
        let mut matrix_world = Matrix4::identity();
        matrix_world.elements[12] = light_position.x;
        matrix_world.elements[13] = light_position.y;
        matrix_world.elements[14] = light_position.z;
        self.camera.matrix = matrix_world;
        self.camera.matrix_world = matrix_world;
        self.camera.update_matrix_world_inverse();

        // shadowMatrix.makeTranslation(-lightPosition)
        let mut shadow_matrix = Matrix4::identity();
        shadow_matrix.elements[12] = -light_position.x;
        shadow_matrix.elements[13] = -light_position.y;
        shadow_matrix.elements[14] = -light_position.z;
        self.base.matrix = shadow_matrix;
    }

    /// Updates the shadow camera and frustum for cube `face` (upstream
    /// `WebGLShadowMap` point-light branch / `PointShadowNode.renderShadow`).
    ///
    /// `light_matrix_world` is the light's world matrix, `distance` is the
    /// light's `distance` field (`0` = camera far plane) and `face` is the
    /// cube face index `0..6` (`+X, -X, +Y, -Y, +Z, -Z`). Out-of-range faces
    /// wrap modulo six.
    ///
    /// Returns the rebuilt per-face frustum (also stored in
    /// [`LightShadow::frustum`]).
    pub fn update_face(
        &mut self,
        light_matrix_world: &Matrix4,
        distance: f32,
        face: usize,
    ) -> &Frustum {
        let face = face % CUBE_FACE_COUNT;
        self.update_matrices(light_matrix_world, distance);

        let light_position = matrix_position(light_matrix_world);

        let directions = self.cube_directions();
        let ups = self.cube_ups();
        let direction = directions[face];
        let look_target = Vector3::new(
            light_position.x + direction.x,
            light_position.y + direction.y,
            light_position.z + direction.z,
        );

        // camera.position = lightPosition; camera.up = cubeUp;
        // camera.lookAt(lightPosition + direction); camera.updateMatrixWorld();
        let mut matrix_world = Matrix4::make_look_at(&light_position, &look_target, &ups[face]);
        matrix_world.elements[12] = light_position.x;
        matrix_world.elements[13] = light_position.y;
        matrix_world.elements[14] = light_position.z;
        self.camera.matrix = matrix_world;
        self.camera.matrix_world = matrix_world;
        self.camera.update_matrix_world_inverse();

        // shadowMatrix stays the pure translation (set by update_matrices).
        // Rebuild the per-face frustum from projection * viewInverse.
        let mut proj_screen_matrix = Matrix4::identity();
        proj_screen_matrix.multiply_matrices(
            &self.camera.projection_matrix,
            &self.camera.matrix_world_inverse,
        );
        set_frustum_from_projection_matrix(
            &mut self.base.frustum,
            &proj_screen_matrix,
            self.camera.coordinate_system,
            self.camera.reversed_depth,
        );

        &self.base.frustum
    }
}

impl std::ops::Deref for PointLightShadow {
    type Target = LightShadow;

    fn deref(&self) -> &LightShadow {
        &self.base
    }
}

impl std::ops::DerefMut for PointLightShadow {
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
    fn point_defaults() {
        let shadow = PointLightShadow::new();
        assert!(shadow.is_point_light_shadow());
        assert_eq!(shadow.face_count(), 6);
        // Upstream perspective camera: 90, 1, 0.5, 500.
        assert_eq!(shadow.camera.fov, 90.0);
        assert_eq!(shadow.camera.aspect, 1.0);
        assert_eq!(shadow.camera.near, 0.5);
        assert_eq!(shadow.camera.far, 500.0);
        // Shared defaults are dereferenced.
        assert_eq!(shadow.intensity, 1.0);
        assert_eq!(shadow.bias, 0.0);
        assert_eq!(shadow.normal_bias, 0.0);
        assert_eq!(shadow.radius, 1.0);
        assert_eq!(shadow.blur_samples, 8);
        assert_eq!(shadow.map_size, Vector2::new(512.0, 512.0));
    }

    #[test]
    fn point_cube_six_faces() {
        // Acceptance: point_cube_six_faces.
        let mut shadow = PointLightShadow::new();
        let light_world = translation(0.0, 5.0, 0.0);

        // Each face must produce a distinct, normalized frustum and keep the
        // shadow matrix as the pure translation by -lightPosition.
        let mut frustums = Vec::new();
        for face in 0..CUBE_FACE_COUNT {
            // Copy the planes out so the `&mut shadow` borrow ends immediately.
            let planes = shadow.update_face(&light_world, 0.0, face).planes;
            // Planes are normalized.
            for plane in &planes {
                let len = (plane.normal.x * plane.normal.x
                    + plane.normal.y * plane.normal.y
                    + plane.normal.z * plane.normal.z)
                    .sqrt();
                assert_near(len, 1.0, 1e-4);
            }
            frustums.push(planes);
        }

        // All six frusta differ (different orientations).
        for i in 0..CUBE_FACE_COUNT {
            for j in (i + 1)..CUBE_FACE_COUNT {
                assert_ne!(
                    frustums[i][0].normal, frustums[j][0].normal,
                    "faces {i} and {j} must differ"
                );
            }
        }

        // The shadow matrix is translation(-lightPosition) for every face.
        assert_near(shadow.matrix.elements[12], 0.0, 1e-5);
        assert_near(shadow.matrix.elements[13], -5.0, 1e-5);
        assert_near(shadow.matrix.elements[14], 0.0, 1e-5);

        // The camera eye is at the light position for every face.
        assert_near(shadow.camera.matrix_world.elements[12], 0.0, 1e-5);
        assert_near(shadow.camera.matrix_world.elements[13], 5.0, 1e-5);
        assert_near(shadow.camera.matrix_world.elements[14], 0.0, 1e-5);
    }

    #[test]
    fn point_update_matrices_distance() {
        let mut shadow = PointLightShadow::new();
        let light_world = translation(1.0, 2.0, 3.0);

        // distance = 0 keeps the camera far plane.
        shadow.update_matrices(&light_world, 0.0);
        assert_eq!(shadow.camera.far, 500.0);
        assert_near(shadow.matrix.elements[12], -1.0, 1e-5);
        assert_near(shadow.matrix.elements[13], -2.0, 1e-5);
        assert_near(shadow.matrix.elements[14], -3.0, 1e-5);

        // distance > 0 overrides the camera far plane and rebuilds the
        // projection matrix.
        shadow.update_matrices(&light_world, 100.0);
        assert_eq!(shadow.camera.far, 100.0);
        // The projection matrix's far-dependent term changed.
        assert_ne!(shadow.camera.projection_matrix, Matrix4::identity());
    }

    #[test]
    fn point_face_wrap() {
        let mut shadow = PointLightShadow::new();
        let light_world = translation(0.0, 0.0, 0.0);
        let f0 = shadow.update_face(&light_world, 0.0, 0);
        let f0_planes = f0.planes;
        // face 6 wraps to face 0.
        let f6 = shadow.update_face(&light_world, 0.0, 6);
        assert_eq!(f6.planes, f0_planes);
    }

    #[test]
    fn point_cube_directions_webgl() {
        let shadow = PointLightShadow::new();
        let directions = shadow.cube_directions();
        assert_eq!(directions[0], Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(directions[1], Vector3::new(-1.0, 0.0, 0.0));
        assert_eq!(directions[2], Vector3::new(0.0, 1.0, 0.0));
        assert_eq!(directions[3], Vector3::new(0.0, -1.0, 0.0));
        assert_eq!(directions[4], Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(directions[5], Vector3::new(0.0, 0.0, -1.0));
        // Up vectors match the upstream _cubeUps table.
        let ups = shadow.cube_ups();
        assert_eq!(ups[0], Vector3::new(0.0, -1.0, 0.0));
        assert_eq!(ups[2], Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(ups[3], Vector3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn point_cube_directions_webgpu() {
        let mut shadow = PointLightShadow::new();
        shadow.camera.coordinate_system = CoordinateSystem::WebGpu;
        let directions = shadow.cube_directions();
        // WebGPU negates the X faces.
        assert_eq!(directions[0], Vector3::new(-1.0, 0.0, 0.0));
        assert_eq!(directions[1], Vector3::new(1.0, 0.0, 0.0));
        let ups = shadow.cube_ups();
        assert_eq!(ups[0], Vector3::new(0.0, 1.0, 0.0));
        assert_eq!(ups[2], Vector3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn point_deref_and_copy() {
        let mut shadow = PointLightShadow::new();
        shadow.bias = -0.001;
        shadow.map_size = Vector2::new(1024.0, 1024.0);
        assert_eq!(shadow.base.bias, -0.001);
        assert_eq!(shadow.base.map_size, Vector2::new(1024.0, 1024.0));

        let mut other = PointLightShadow::new();
        other.copy_from(&shadow.base);
        assert_eq!(other.bias, -0.001);

        let custom = PointLightShadow::with_camera(PerspectiveCamera::new(80.0, 1.0, 0.1, 100.0));
        assert_eq!(custom.camera.fov, 80.0);
        assert_eq!(custom.intensity, 1.0);
    }
}
