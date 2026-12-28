//! Array camera: [`ArrayCamera`].
//!
//! 1:1 port of Three.js r188's
//! [`src/cameras/ArrayCamera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/ArrayCamera.js).
//!
//! This camera type renders a scene with a predefined set of cameras - an
//! important performance aspect for rendering VR scenes. An `ArrayCamera`
//! always has an array of sub-cameras; each sub-camera must define its
//! `viewport` (the part of the viewport rendered with that camera).
//!
//! Upstream `ArrayCamera` extends `PerspectiveCamera`; here the base state is
//! composed as the public [`ArrayCamera::perspective`] field and exposed
//! transparently through `Deref`/`DerefMut`, so `array_camera.fov` and
//! `array_camera.projection_matrix` work exactly like upstream.

use crate::camera::{Camera, CameraKind, ViewOffset};
use crate::perspective_camera::PerspectiveCamera;
use std::ops::{Deref, DerefMut};

/// Camera that renders a scene once per sub-camera (VR / multiview).
///
/// ```rust
/// # use three_core::{ArrayCamera, PerspectiveCamera};
/// let left = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
/// let right = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
/// let array = ArrayCamera::with_cameras(vec![left, right]);
/// assert_eq!(array.cameras.len(), 2);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ArrayCamera {
    /// Base perspective camera state (upstream inheritance). The array
    /// camera's own projection matrix, zoom, near/far and view offset live
    /// here.
    pub perspective: PerspectiveCamera,
    /// The sub-cameras. Each must have its viewport set (upstream
    /// `ArrayCamera.cameras`).
    pub cameras: Vec<PerspectiveCamera>,
    /// Whether this camera is used with multiview rendering. Default `false`.
    pub is_multi_view_camera: bool,
    /// Whether 3D objects are frustum culled per sub-camera. Since this
    /// requires an additional frustum test per sub-camera it should only be
    /// enabled when the sub-camera frustums barely overlap. Has no effect with
    /// multiview rendering. Default `false`.
    pub per_camera_frustum_culled: bool,
}

impl Default for ArrayCamera {
    /// Returns [`ArrayCamera::new`] (empty sub-camera list, upstream
    /// inherited perspective defaults).
    fn default() -> Self {
        Self::new()
    }
}

impl ArrayCamera {
    /// Constructs a new array camera with no sub-cameras and the upstream
    /// inherited perspective defaults (`fov: 50`, `aspect: 1`, `near: 0.1`,
    /// `far: 2000`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            perspective: PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0),
            cameras: Vec::new(),
            is_multi_view_camera: false,
            per_camera_frustum_culled: false,
        }
    }

    /// Constructs a new array camera with the given sub-cameras (upstream
    /// `new ArrayCamera(array)`).
    #[must_use]
    pub fn with_cameras(cameras: Vec<PerspectiveCamera>) -> Self {
        let mut camera = Self::new();
        camera.cameras = cameras;
        camera
    }

    /// Replaces the sub-camera list (upstream `arrayCamera.cameras = array`).
    pub fn set_cameras(&mut self, cameras: Vec<PerspectiveCamera>) {
        self.cameras = cameras;
    }

    /// Updates the base perspective projection matrix (delegates to
    /// [`PerspectiveCamera::update_projection_matrix`]).
    pub fn update_projection_matrix(&mut self) {
        self.perspective.update_projection_matrix();
    }

    /// Converts this array camera into the arena [`Camera`] record.
    ///
    /// The kind is [`CameraKind::Array`]; the base perspective state (zoom,
    /// near/far, view offset, projection matrices) is carried over. The
    /// sub-camera list is not part of the frozen arena record - the renderer
    /// iterates it on the standalone struct.
    #[must_use]
    pub fn to_camera(&self) -> Camera {
        Camera {
            kind: CameraKind::Array,
            zoom: self.perspective.zoom,
            near: self.perspective.near,
            far: self.perspective.far,
            view: self.perspective.view.map(|view| view.to_matrix()),
            projection_matrix: self.perspective.projection_matrix,
            projection_matrix_inverse: self.perspective.projection_matrix_inverse,
            matrix_world_inverse: self.perspective.matrix_world_inverse,
        }
    }

    /// Synchronizes this array camera into an arena [`Camera`] record (same
    /// data as [`ArrayCamera::to_camera`], in place).
    pub fn sync_to(&self, camera: &mut Camera) {
        camera.kind = CameraKind::Array;
        camera.zoom = self.perspective.zoom;
        camera.near = self.perspective.near;
        camera.far = self.perspective.far;
        camera.view = self.perspective.view.map(|view| view.to_matrix());
        camera.projection_matrix = self.perspective.projection_matrix;
        camera.projection_matrix_inverse = self.perspective.projection_matrix_inverse;
        camera.matrix_world_inverse = self.perspective.matrix_world_inverse;
    }

    /// Extracts an array camera from an arena [`Camera`] record.
    ///
    /// Returns `None` when `camera.kind` is not [`CameraKind::Array`]. The
    /// sub-camera list cannot be recovered from the arena record (it is not
    /// part of the frozen shape) and is left empty; populate it with
    /// [`ArrayCamera::set_cameras`].
    #[must_use]
    pub fn from_camera(camera: &Camera) -> Option<Self> {
        if camera.kind != CameraKind::Array {
            return None;
        }
        let mut perspective = PerspectiveCamera::new(50.0, 1.0, camera.near, camera.far);
        perspective.zoom = camera.zoom;
        perspective.view = camera.view.as_ref().and_then(ViewOffset::from_matrix);
        perspective.projection_matrix = camera.projection_matrix;
        perspective.projection_matrix_inverse = camera.projection_matrix_inverse;
        perspective.matrix_world_inverse = camera.matrix_world_inverse;
        Some(Self {
            perspective,
            cameras: Vec::new(),
            is_multi_view_camera: false,
            per_camera_frustum_culled: false,
        })
    }
}

impl Deref for ArrayCamera {
    type Target = PerspectiveCamera;

    /// Exposes the base perspective camera state transparently (upstream
    /// inheritance).
    fn deref(&self) -> &PerspectiveCamera {
        &self.perspective
    }
}

impl DerefMut for ArrayCamera {
    /// Exposes mutable access to the base perspective camera state
    /// transparently (upstream inheritance).
    fn deref_mut(&mut self) -> &mut PerspectiveCamera {
        &mut self.perspective
    }
}

#[cfg(test)]
mod tests {
    // Hard-coded upstream parity constants are deliberate f64 copies of the
    // JavaScript values; they intentionally exceed f32 precision.
    #![allow(clippy::unreadable_literal, clippy::excessive_precision)]

    use super::*;
    use crate::camera::multiply_matrices4;
    use three_math::Matrix4;

    /// Asserts two 4x4 element arrays match within `1e-5` relative.
    fn assert_elements(actual: &[f32; 16], expected: &[f32; 16]) {
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let eps = 1e-5 * e.abs().max(1.0);
            assert!((a - e).abs() <= eps, "element[{i}] expected {e}, got {a}");
        }
    }

    #[test]
    fn array_camera_defaults() {
        let camera = ArrayCamera::new();
        assert_eq!(camera.cameras.len(), 0);
        assert!(!camera.is_multi_view_camera);
        assert!(!camera.per_camera_frustum_culled);
        // Inherited perspective defaults.
        assert_eq!(camera.fov, 50.0);
        assert_eq!(camera.aspect, 1.0);
        assert_eq!(camera.zoom, 1.0);
        assert_eq!(camera.near, 0.1);
        assert_eq!(camera.far, 2000.0);
        let expected = [
            2.1445069205095586,
            0.0,
            0.0,
            0.0,
            0.0,
            2.1445069205095586,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.00010000500025,
            -1.0,
            0.0,
            0.0,
            -0.200010000500025,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);
    }

    #[test]
    fn array_camera_set_cameras() {
        let left = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let right = PerspectiveCamera::new(60.0, 1.0, 0.1, 2000.0);

        // Constructor with sub-cameras.
        let camera = ArrayCamera::with_cameras(vec![left, right]);
        assert_eq!(camera.cameras.len(), 2);
        assert_eq!(camera.cameras[0].fov, 50.0);
        assert_eq!(camera.cameras[1].fov, 60.0);

        // set_cameras replaces the list.
        let mut camera = ArrayCamera::new();
        assert_eq!(camera.cameras.len(), 0);
        let a = PerspectiveCamera::new(30.0, 1.0, 0.1, 2000.0);
        let b = PerspectiveCamera::new(40.0, 1.0, 0.1, 2000.0);
        let c = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera.set_cameras(vec![a, b, c]);
        assert_eq!(camera.cameras.len(), 3);
        assert_eq!(camera.cameras[0].fov, 30.0);
        assert_eq!(camera.cameras[1].fov, 40.0);
        assert_eq!(camera.cameras[2].fov, 50.0);

        // set_cameras with an empty list clears it.
        camera.set_cameras(Vec::new());
        assert_eq!(camera.cameras.len(), 0);
    }

    #[test]
    fn array_camera_deref_to_perspective() {
        let mut camera = ArrayCamera::new();
        // Field access through Deref.
        camera.fov = 75.0;
        camera.aspect = 2.0;
        camera.update_projection_matrix();
        assert_eq!(camera.perspective.fov, 75.0);
        assert_eq!(camera.perspective.aspect, 2.0);
        // fov 75, aspect 2: x = 2 * near / (aspect * 2 * top).
        let expected_x =
            2.0 * 0.1 / (2.0 * (2.0 * 0.1 * (std::f32::consts::PI / 180.0 * 0.5 * 75.0).tan()));
        assert!((camera.projection_matrix.elements[0] - expected_x).abs() <= 1e-6);
    }

    #[test]
    fn array_camera_update_projection_matrix() {
        let mut camera = ArrayCamera::new();
        camera.zoom = 2.0;
        camera.update_projection_matrix();
        let expected = [
            4.289013841019117,
            0.0,
            0.0,
            0.0,
            0.0,
            4.289013841019117,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.00010000500025,
            -1.0,
            0.0,
            0.0,
            -0.200010000500025,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);
        let product =
            multiply_matrices4(&camera.projection_matrix, &camera.projection_matrix_inverse);
        assert_elements(&product.elements, &Matrix4::identity().elements);
    }

    #[test]
    fn array_camera_to_from_camera() {
        let mut standalone = ArrayCamera::new();
        standalone.zoom = 2.0;
        standalone.set_view_offset(1920.0, 1080.0, 0.0, 0.0, 640.0, 1080.0);

        let arena = standalone.to_camera();
        assert!(arena.is_array());
        assert_eq!(arena.zoom, 2.0);
        assert!(arena.view.is_some());
        assert_eq!(arena.projection_matrix, standalone.projection_matrix);

        let recovered = ArrayCamera::from_camera(&arena).expect("array kind");
        assert_eq!(recovered.zoom, 2.0);
        assert_eq!(recovered.view, standalone.view);
        assert_eq!(recovered.projection_matrix, standalone.projection_matrix);
        // The sub-camera list is not stored on the arena record.
        assert_eq!(recovered.cameras.len(), 0);

        let mut target = Camera::new();
        standalone.sync_to(&mut target);
        assert_eq!(target, arena);

        let perspective = Camera::new();
        assert!(ArrayCamera::from_camera(&perspective).is_none());
    }

    #[test]
    fn array_camera_flags() {
        let mut camera = ArrayCamera::new();
        camera.is_multi_view_camera = true;
        camera.per_camera_frustum_culled = true;
        assert!(camera.is_multi_view_camera);
        assert!(camera.per_camera_frustum_culled);

        // Clone preserves the flags and the sub-camera list.
        let camera =
            ArrayCamera::with_cameras(vec![PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0)]);
        let cloned = camera.clone();
        assert_eq!(cloned, camera);
    }
}
