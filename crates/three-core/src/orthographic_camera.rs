//! Orthographic camera: [`OrthographicCamera`].
//!
//! 1:1 port of Three.js r188's
//! [`src/cameras/OrthographicCamera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/OrthographicCamera.js).
//!
//! In this projection mode an object's size in the rendered image stays
//! constant regardless of its distance from the camera. Useful for 2D scenes,
//! UI elements and - in `three-rs` - shadow cameras (see the light crates).
//!
//! Like [`PerspectiveCamera`](crate::PerspectiveCamera) it is a standalone,
//! upstream-shaped struct with public fields mirroring the JavaScript
//! properties, and bridges into the arena through
//! [`OrthographicCamera::to_camera`] / [`OrthographicCamera::sync_to`] /
//! [`OrthographicCamera::from_camera`].

use crate::camera::{
    Camera, CameraKind, CoordinateSystem, ViewOffset, compose_matrix4, invert_matrix4,
    matrix_position, orthographic_projection, quaternion_from_rotation_matrix,
};
use crate::layers::Layers;
use three_math::{Matrix4, Vector3};

/// Camera that uses [orthographic projection](https://en.wikipedia.org/wiki/Orthographic_projection).
///
/// ```rust
/// # use three_core::OrthographicCamera;
/// let camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthographicCamera {
    /// The zoom factor of the camera. Default `1`.
    pub zoom: f32,
    /// The left plane of the camera's frustum. Default `-1`.
    pub left: f32,
    /// The right plane of the camera's frustum. Default `1`.
    pub right: f32,
    /// The top plane of the camera's frustum. Default `1`.
    pub top: f32,
    /// The bottom plane of the camera's frustum. Default `-1`.
    pub bottom: f32,
    /// The camera's near plane. `0` and negative values are valid (unlike the
    /// perspective camera). Default `0.1`.
    pub near: f32,
    /// The camera's far plane. Must be greater than `near`. Default `2000`.
    pub far: f32,
    /// Frustum window specification for multi-monitor setups. Edit through
    /// [`OrthographicCamera::set_view_offset`] /
    /// [`OrthographicCamera::clear_view_offset`]. Default `None`.
    pub view: Option<ViewOffset>,
    /// The coordinate system used by the projection matrix. Default
    /// [`CoordinateSystem::WebGl`].
    pub coordinate_system: CoordinateSystem,
    /// Whether the camera uses a reversed depth buffer. Default `false`.
    pub reversed_depth: bool,
    /// Layer membership (upstream `Object3D.layers`). Default layer `0`.
    pub layers: Layers,
    /// Local matrix (upstream `Object3D.matrix`). Identity by default.
    pub matrix: Matrix4,
    /// World matrix (upstream `Object3D.matrixWorld`). Identity by default.
    pub matrix_world: Matrix4,
    /// Inverse world matrix (upstream `Camera.matrixWorldInverse`). Maintained
    /// by [`OrthographicCamera::update_matrix_world_inverse`].
    pub matrix_world_inverse: Matrix4,
    /// The camera's projection matrix. Maintained by
    /// [`OrthographicCamera::update_projection_matrix`].
    pub projection_matrix: Matrix4,
    /// The inverse of the camera's projection matrix.
    pub projection_matrix_inverse: Matrix4,
}

impl Default for OrthographicCamera {
    /// Returns [`OrthographicCamera::new`] with the upstream defaults
    /// (`left: -1`, `right: 1`, `top: 1`, `bottom: -1`, `near: 0.1`,
    /// `far: 2000`).
    fn default() -> Self {
        Self::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0)
    }
}

impl OrthographicCamera {
    /// Constructs a new orthographic camera and immediately computes its
    /// projection matrix (upstream constructor behaviour).
    ///
    /// * `left` / `right` / `top` / `bottom` - frustum window boundaries.
    /// * `near` - near plane (may be `<= 0`). * `far` - far plane.
    #[must_use]
    pub fn new(left: f32, right: f32, top: f32, bottom: f32, near: f32, far: f32) -> Self {
        let mut camera = Self {
            zoom: 1.0,
            left,
            right,
            top,
            bottom,
            near,
            far,
            view: None,
            coordinate_system: CoordinateSystem::WebGl,
            reversed_depth: false,
            layers: Layers::new(),
            matrix: Matrix4::identity(),
            matrix_world: Matrix4::identity(),
            matrix_world_inverse: Matrix4::identity(),
            projection_matrix: Matrix4::identity(),
            projection_matrix_inverse: Matrix4::identity(),
        };
        camera.update_projection_matrix();
        camera
    }

    /// Updates the camera's projection matrix. Must be called after any change
    /// of camera properties.
    ///
    /// Port of upstream `OrthographicCamera.updateProjectionMatrix()`:
    ///
    /// ```text
    /// dx = (right - left)   / (2 * zoom)
    /// dy = (top  - bottom)  / (2 * zoom)
    /// cx = (right + left)   / 2
    /// cy = (top  + bottom)  / 2
    /// ```
    ///
    /// followed by the view-offset windowing (when `view.enabled`). The
    /// inverse projection matrix is refreshed too.
    pub fn update_projection_matrix(&mut self) {
        let (projection, inverse) = orthographic_projection(
            self.left,
            self.right,
            self.top,
            self.bottom,
            self.zoom,
            self.near,
            self.far,
            self.view.as_ref(),
            self.coordinate_system,
            self.reversed_depth,
        );
        self.projection_matrix = projection;
        self.projection_matrix_inverse = inverse;
    }

    /// Sets an offset in a larger frustum (multi-window / multi-monitor /
    /// multi-machine setups). Port of upstream
    /// `OrthographicCamera.setViewOffset()`.
    pub fn set_view_offset(
        &mut self,
        full_width: f32,
        full_height: f32,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) {
        let view = self.view.get_or_insert_with(ViewOffset::default);
        view.enabled = true;
        view.full_width = full_width;
        view.full_height = full_height;
        view.offset_x = x;
        view.offset_y = y;
        view.width = width;
        view.height = height;
        self.update_projection_matrix();
    }

    /// Removes the view offset from the projection matrix.
    ///
    /// Upstream quirk (preserved): only `view.enabled` is set to `false`; the
    /// other view fields are left untouched.
    pub fn clear_view_offset(&mut self) {
        if let Some(view) = self.view.as_mut() {
            view.enabled = false;
        }
        self.update_projection_matrix();
    }

    /// Recomputes [`OrthographicCamera::matrix_world_inverse`] from
    /// [`OrthographicCamera::matrix_world`], excluding scale (glTF conform).
    ///
    /// Port of upstream `Camera.updateMatrixWorld()` / `updateWorldMatrix()`.
    #[allow(clippy::float_cmp)] // upstream parity: `_scale.x === 1` exact check
    pub fn update_matrix_world_inverse(&mut self) {
        let scale = crate::camera::matrix_scale(&self.matrix_world);
        if scale.x == 1.0 && scale.y == 1.0 && scale.z == 1.0 {
            self.matrix_world_inverse = invert_matrix4(&self.matrix_world);
        } else {
            let position = matrix_position(&self.matrix_world);
            let normalized = crate::camera::normalized_rotation_matrix(&self.matrix_world);
            let quaternion = quaternion_from_rotation_matrix(&normalized);
            let rotation_only = compose_matrix4(&position, &quaternion, &Vector3::ONE);
            self.matrix_world_inverse = invert_matrix4(&rotation_only);
        }
    }

    /// Copies every field from `source` (upstream `OrthographicCamera.copy()`).
    pub fn copy_from(&mut self, source: &OrthographicCamera) {
        self.left = source.left;
        self.right = source.right;
        self.top = source.top;
        self.bottom = source.bottom;
        self.near = source.near;
        self.far = source.far;
        self.zoom = source.zoom;
        self.view = source.view;
        self.coordinate_system = source.coordinate_system;
        self.reversed_depth = source.reversed_depth;
        self.layers = source.layers;
        self.matrix = source.matrix;
        self.matrix_world = source.matrix_world;
        self.matrix_world_inverse = source.matrix_world_inverse;
        self.projection_matrix = source.projection_matrix;
        self.projection_matrix_inverse = source.projection_matrix_inverse;
    }

    /// Converts this standalone camera into the arena [`Camera`] record.
    #[must_use]
    pub fn to_camera(&self) -> Camera {
        Camera {
            kind: CameraKind::Orthographic {
                left: self.left,
                right: self.right,
                top: self.top,
                bottom: self.bottom,
            },
            zoom: self.zoom,
            near: self.near,
            far: self.far,
            view: self.view.map(|view| view.to_matrix()),
            projection_matrix: self.projection_matrix,
            projection_matrix_inverse: self.projection_matrix_inverse,
            matrix_world_inverse: self.matrix_world_inverse,
        }
    }

    /// Synchronizes this standalone camera into an arena [`Camera`] record
    /// (same data as [`OrthographicCamera::to_camera`], in place).
    pub fn sync_to(&self, camera: &mut Camera) {
        camera.kind = CameraKind::Orthographic {
            left: self.left,
            right: self.right,
            top: self.top,
            bottom: self.bottom,
        };
        camera.zoom = self.zoom;
        camera.near = self.near;
        camera.far = self.far;
        camera.view = self.view.map(|view| view.to_matrix());
        camera.projection_matrix = self.projection_matrix;
        camera.projection_matrix_inverse = self.projection_matrix_inverse;
        camera.matrix_world_inverse = self.matrix_world_inverse;
    }

    /// Extracts a standalone camera from an arena [`Camera`] record.
    ///
    /// Returns `None` when `camera.kind` is not
    /// [`CameraKind::Orthographic`]. Fields that the frozen arena record does
    /// not store default to the upstream values: `coordinate_system = WebGl`,
    /// `reversed_depth = false`, identity local/world matrices and layer `0`.
    #[must_use]
    pub fn from_camera(camera: &Camera) -> Option<Self> {
        let CameraKind::Orthographic {
            left,
            right,
            top,
            bottom,
        } = camera.kind
        else {
            return None;
        };
        let mut result = Self::new(left, right, top, bottom, camera.near, camera.far);
        result.zoom = camera.zoom;
        result.view = camera.view.as_ref().and_then(ViewOffset::from_matrix);
        result.projection_matrix = camera.projection_matrix;
        result.projection_matrix_inverse = camera.projection_matrix_inverse;
        result.matrix_world_inverse = camera.matrix_world_inverse;
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    // Hard-coded upstream parity constants are deliberate f64 copies of the
    // JavaScript values; they intentionally exceed f32 precision.
    #![allow(clippy::unreadable_literal, clippy::excessive_precision)]

    use super::*;
    use crate::CameraKind;
    use crate::camera::multiply_matrices4;

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    /// Asserts two 4x4 element arrays match within `1e-5` relative.
    fn assert_elements(actual: &[f32; 16], expected: &[f32; 16]) {
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let eps = 1e-5 * e.abs().max(1.0);
            assert!((a - e).abs() <= eps, "element[{i}] expected {e}, got {a}");
        }
    }

    #[test]
    fn orthographic_defaults() {
        let camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        assert_eq!(camera.left, -1.0);
        assert_eq!(camera.right, 1.0);
        assert_eq!(camera.top, 1.0);
        assert_eq!(camera.bottom, -1.0);
        assert_eq!(camera.zoom, 1.0);
        assert_eq!(camera.near, 0.1);
        assert_eq!(camera.far, 2000.0);
        assert!(camera.view.is_none());
        assert_eq!(camera.coordinate_system, CoordinateSystem::WebGl);
        assert!(!camera.reversed_depth);
        assert_eq!(camera.layers.mask, 0b1);
    }

    #[test]
    fn orthographic_update_projection_matrix() {
        // Parity values generated from upstream OrthographicCamera.js (node).
        // Default frustum: x = y = 1, a = b = 0 (note: a/b live in the
        // translation column, elements[12]/[13]).
        let camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        let expected = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.001000050002500125,
            0.0,
            -0.0,
            -0.0,
            -1.00010000500025,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Asymmetric frustum (-2, 2, 3, -1): x = y = 0.5, b = -0.5.
        let camera = OrthographicCamera::new(-2.0, 2.0, 3.0, -1.0, 0.1, 2000.0);
        let expected = [
            0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.001000050002500125,
            0.0,
            -0.0,
            -0.5,
            -1.00010000500025,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // WebGPU coordinate system: c = -1/(far-near), d = -near/(far-near).
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        camera.coordinate_system = CoordinateSystem::WebGpu;
        camera.update_projection_matrix();
        let expected = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.0005000250012500625,
            0.0,
            -0.0,
            -0.0,
            -0.00005000250012500625,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Reversed depth: c = 1/(far-near), d = far/(far-near).
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        camera.reversed_depth = true;
        camera.update_projection_matrix();
        let expected = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0005000250012500625,
            0.0,
            -0.0,
            -0.0,
            1.0000500025001249,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);
    }

    #[test]
    fn orthographic_zoom() {
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);

        // zoom = 2 halves dx/dy, doubling the x/y scale.
        camera.zoom = 2.0;
        camera.update_projection_matrix();
        let expected = [
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.001000050002500125,
            0.0,
            -0.0,
            -0.0,
            -1.00010000500025,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // zoom = 0.5 doubles the frustum, halving the scale.
        camera.zoom = 0.5;
        camera.update_projection_matrix();
        assert_near(camera.projection_matrix.elements[0], 0.5, 1e-6);
        assert_near(camera.projection_matrix.elements[5], 0.5, 1e-6);

        // The near/far terms are unaffected by zoom.
        assert_near(
            camera.projection_matrix.elements[10],
            -0.001000050002500125,
            1e-6,
        );
        assert_near(
            camera.projection_matrix.elements[14],
            -1.00010000500025,
            1e-6,
        );
    }

    #[test]
    fn orthographic_view_offset() {
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);

        // setViewOffset(1920, 1080, 0, 0, 640, 1080): left = -1,
        // right = -1 + (2/1920)*640 = -1/3, so x = 3 and a = 2.
        camera.set_view_offset(1920.0, 1080.0, 0.0, 0.0, 640.0, 1080.0);
        let expected = [
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.001000050002500125,
            0.0,
            2.0000000000000004,
            -0.0,
            -1.00010000500025,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // clearViewOffset restores the full frustum.
        camera.clear_view_offset();
        let expected = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.001000050002500125,
            0.0,
            -0.0,
            -0.0,
            -1.00010000500025,
            1.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Offset sub-cell: setViewOffset(1920, 1080, 640, 270, 640, 540)
        // gives x = 3, y = 2, a ~ 0, b ~ 0.
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        camera.set_view_offset(1920.0, 1080.0, 640.0, 270.0, 640.0, 540.0);
        assert_near(camera.projection_matrix.elements[0], 3.0, 1e-6);
        assert_near(camera.projection_matrix.elements[5], 2.0, 1e-6);
        assert_near(camera.projection_matrix.elements[12], 0.0, 1e-5);
        assert_near(camera.projection_matrix.elements[13], 0.0, 1e-5);
    }

    #[test]
    fn orthographic_copy_from() {
        let mut source = OrthographicCamera::new(-2.0, 2.0, 3.0, -1.0, 0.5, 500.0);
        source.zoom = 2.0;
        source.set_view_offset(100.0, 100.0, 10.0, 10.0, 50.0, 50.0);
        source.coordinate_system = CoordinateSystem::WebGpu;
        source.reversed_depth = true;

        let mut target = OrthographicCamera::default();
        target.copy_from(&source);
        assert_eq!(target, source);
    }

    #[test]
    fn orthographic_to_from_camera_roundtrip() {
        let mut standalone = OrthographicCamera::new(-2.0, 2.0, 3.0, -1.0, 0.5, 500.0);
        standalone.zoom = 2.0;
        standalone.set_view_offset(100.0, 100.0, 0.0, 0.0, 50.0, 100.0);
        standalone.matrix_world.elements[12] = 3.0;
        standalone.update_matrix_world_inverse();

        let arena = standalone.to_camera();
        assert!(arena.is_orthographic());
        assert_eq!(arena.ortho_bounds(), Some((-2.0, 2.0, 3.0, -1.0)));
        assert_eq!(arena.zoom, 2.0);
        assert_eq!(arena.near, 0.5);
        assert_eq!(arena.far, 500.0);
        assert!(arena.view.is_some());
        assert_eq!(arena.projection_matrix, standalone.projection_matrix);

        let recovered = OrthographicCamera::from_camera(&arena).expect("orthographic kind");
        assert_eq!(recovered.left, -2.0);
        assert_eq!(recovered.right, 2.0);
        assert_eq!(recovered.top, 3.0);
        assert_eq!(recovered.bottom, -1.0);
        assert_eq!(recovered.zoom, 2.0);
        assert_eq!(recovered.view, standalone.view);
        assert_eq!(recovered.projection_matrix, standalone.projection_matrix);

        let mut target = Camera::new();
        standalone.sync_to(&mut target);
        assert_eq!(target, arena);

        let perspective = Camera::new();
        assert!(OrthographicCamera::from_camera(&perspective).is_none());
    }

    #[test]
    fn orthographic_update_matrix_world_inverse() {
        let mut camera = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        camera.matrix_world.elements[12] = 1.0;
        camera.matrix_world.elements[13] = 2.0;
        camera.matrix_world.elements[14] = 3.0;
        camera.update_matrix_world_inverse();
        let expected = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -2.0, -3.0, 1.0,
        ];
        assert_elements(&camera.matrix_world_inverse.elements, &expected);
    }

    #[test]
    fn orthographic_projection_matrix_is_invertible() {
        for coordinate_system in [CoordinateSystem::WebGl, CoordinateSystem::WebGpu] {
            for reversed_depth in [false, true] {
                let mut camera = OrthographicCamera::new(-2.0, 2.0, 3.0, -1.0, 0.1, 2000.0);
                camera.coordinate_system = coordinate_system;
                camera.reversed_depth = reversed_depth;
                camera.update_projection_matrix();
                let product = multiply_matrices4(
                    &camera.projection_matrix,
                    &camera.projection_matrix_inverse,
                );
                assert_elements(&product.elements, &Matrix4::identity().elements);
            }
        }
    }

    #[test]
    fn orthographic_kind_bridge() {
        // The arena Camera must be able to round-trip an orthographic kind
        // through update_projection_matrix with identical math.
        let standalone = OrthographicCamera::new(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        let mut arena = Camera::new_with_kind(CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        });
        arena.update_projection_matrix();
        assert_elements(
            &arena.projection_matrix.elements,
            &standalone.projection_matrix.elements,
        );
    }
}
