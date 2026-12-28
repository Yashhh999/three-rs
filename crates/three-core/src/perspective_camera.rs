//! Perspective camera: [`PerspectiveCamera`].
//!
//! 1:1 port of Three.js r188's
//! [`src/cameras/PerspectiveCamera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/PerspectiveCamera.js).
//!
//! A standalone, upstream-shaped struct: every public field mirrors the
//! JavaScript property of the same name (`fov`, `aspect`, `zoom`, `near`,
//! `far`, `focus`, `filmGauge`, `filmOffset`, `view`, ...). It is used
//! directly for CPU-side work (shadow cameras, stereoscopy, raycasting) and
//! bridges into the arena through [`PerspectiveCamera::to_camera`] /
//! [`PerspectiveCamera::sync_to`] / [`PerspectiveCamera::from_camera`].
//!
//! # Transform
//!
//! Upstream `PerspectiveCamera` extends `Object3D`; in `three-rs` the
//! transform of an arena-managed camera lives on its
//! [`Object3D`](crate::Object3D) entry. Standalone cameras therefore store
//! the composed local matrix ([`PerspectiveCamera::matrix`]) and world matrix
//! ([`PerspectiveCamera::matrix_world`]) directly, mirroring
//! `Object3D.matrix` / `Object3D.matrixWorld`. Call
//! [`PerspectiveCamera::update_matrix_world_inverse`] after changing
//! `matrix_world`.

use crate::camera::{
    Camera, CameraKind, CoordinateSystem, DEG2RAD, RAD2DEG, ViewOffset, apply_matrix4_to_vector3,
    compose_matrix4, film_height, film_width, invert_matrix4, matrix_position,
    perspective_projection, quaternion_from_rotation_matrix,
};
use crate::layers::Layers;
use three_math::{Matrix4, Vector2, Vector3};

/// Camera that uses [perspective projection](https://en.wikipedia.org/wiki/Perspective_(graphical)).
///
/// This projection mode is designed to mimic the way the human eye sees. It
/// is the most common projection mode used for rendering a 3D scene.
///
/// ```rust
/// # use three_core::PerspectiveCamera;
/// let camera = PerspectiveCamera::new(45.0, 16.0 / 9.0, 1.0, 1000.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerspectiveCamera {
    /// The vertical field of view, from bottom to top of view, in degrees.
    /// Default `50`.
    pub fov: f32,
    /// The aspect ratio, usually the canvas width / canvas height. Default `1`.
    pub aspect: f32,
    /// The zoom factor of the camera. Default `1`.
    pub zoom: f32,
    /// The camera's near plane. Must be greater than `0`. Default `0.1`.
    pub near: f32,
    /// The camera's far plane. Must be greater than `near`. Default `2000`.
    pub far: f32,
    /// Object distance used for stereoscopy and depth-of-field effects. Does
    /// not influence the projection matrix unless a
    /// [`StereoCamera`](crate::StereoCamera) is used. Default `10`.
    pub focus: f32,
    /// Film size used for the larger axis, in millimeters. Default `35`.
    pub film_gauge: f32,
    /// Horizontal off-center offset in the same unit as `film_gauge`. Default
    /// `0`.
    pub film_offset: f32,
    /// Frustum window specification for multi-monitor setups. Edit through
    /// [`PerspectiveCamera::set_view_offset`] /
    /// [`PerspectiveCamera::clear_view_offset`]. Default `None`.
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
    /// by [`PerspectiveCamera::update_matrix_world_inverse`].
    pub matrix_world_inverse: Matrix4,
    /// The camera's projection matrix. Maintained by
    /// [`PerspectiveCamera::update_projection_matrix`].
    pub projection_matrix: Matrix4,
    /// The inverse of the camera's projection matrix.
    pub projection_matrix_inverse: Matrix4,
}

impl Default for PerspectiveCamera {
    /// Returns [`PerspectiveCamera::new`] with the upstream defaults
    /// (`fov: 50`, `aspect: 1`, `near: 0.1`, `far: 2000`).
    fn default() -> Self {
        Self::new(50.0, 1.0, 0.1, 2000.0)
    }
}

impl PerspectiveCamera {
    /// Constructs a new perspective camera and immediately computes its
    /// projection matrix (upstream constructor behaviour).
    ///
    /// * `fov` - vertical field of view in degrees (default `50`).
    /// * `aspect` - aspect ratio (default `1`).
    /// * `near` - near plane, must be `> 0` (default `0.1`).
    /// * `far` - far plane (default `2000`).
    #[must_use]
    pub fn new(fov: f32, aspect: f32, near: f32, far: f32) -> Self {
        let mut camera = Self {
            fov,
            aspect,
            zoom: 1.0,
            near,
            far,
            focus: 10.0,
            film_gauge: 35.0,
            film_offset: 0.0,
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
    /// Port of upstream `PerspectiveCamera.updateProjectionMatrix()`:
    ///
    /// ```text
    /// top    = near * tan(DEG2RAD * 0.5 * fov) / zoom
    /// height = 2 * top
    /// width  = aspect * height
    /// left   = -0.5 * width
    /// ```
    ///
    /// followed by the view-offset windowing (when `view.enabled`) and the
    /// film-offset skew (`left += near * filmOffset / getFilmWidth()` when
    /// `filmOffset != 0`). The inverse projection matrix is refreshed too.
    pub fn update_projection_matrix(&mut self) {
        let (projection, inverse) = perspective_projection(
            self.fov,
            self.aspect,
            self.zoom,
            self.near,
            self.far,
            self.view.as_ref(),
            self.film_gauge,
            self.film_offset,
            self.coordinate_system,
            self.reversed_depth,
        );
        self.projection_matrix = projection;
        self.projection_matrix_inverse = inverse;
    }

    /// Sets the FOV by focal length in respect to the current
    /// [`PerspectiveCamera::film_gauge`].
    ///
    /// The default film gauge is 35, so the focal length can be specified for
    /// a 35mm (full frame) camera. Values for focal length and film gauge must
    /// have the same unit.
    ///
    /// Upstream: `vExtentSlope = 0.5 * getFilmHeight() / focalLength;
    /// fov = RAD2DEG * 2 * atan(vExtentSlope)`.
    pub fn set_focal_length(&mut self, focal_length: f32) {
        let v_extent_slope = 0.5 * self.get_film_height() / focal_length;
        self.fov = RAD2DEG * 2.0 * v_extent_slope.atan();
        self.update_projection_matrix();
    }

    /// Returns the focal length from the current
    /// [`PerspectiveCamera::fov`] and [`PerspectiveCamera::film_gauge`].
    ///
    /// Upstream: `0.5 * getFilmHeight() / tan(DEG2RAD * 0.5 * fov)`.
    #[must_use]
    #[inline]
    pub fn get_focal_length(&self) -> f32 {
        let v_extent_slope = (DEG2RAD * 0.5 * self.fov).tan();
        0.5 * self.get_film_height() / v_extent_slope
    }

    /// Returns the current vertical field of view angle in degrees considering
    /// [`PerspectiveCamera::zoom`].
    ///
    /// Upstream: `RAD2DEG * 2 * atan(tan(DEG2RAD * 0.5 * fov) / zoom)`.
    #[must_use]
    #[inline]
    pub fn get_effective_fov(&self) -> f32 {
        RAD2DEG * 2.0 * ((DEG2RAD * 0.5 * self.fov).tan() / self.zoom).atan()
    }

    /// Returns the width of the image on the film. If `aspect >= 1`
    /// (landscape) the result equals `film_gauge`; in portrait format the film
    /// is not completely covered.
    ///
    /// Upstream: `filmGauge * min(aspect, 1)`.
    #[must_use]
    #[inline]
    pub fn get_film_width(&self) -> f32 {
        film_width(self.film_gauge, self.aspect)
    }

    /// Returns the height of the image on the film. If `aspect <= 1`
    /// (portrait) the result equals `film_gauge`; in landscape format the film
    /// is not completely covered.
    ///
    /// Upstream: `filmGauge / max(aspect, 1)`.
    #[must_use]
    #[inline]
    pub fn get_film_height(&self) -> f32 {
        film_height(self.film_gauge, self.aspect)
    }

    /// Computes the 2D bounds of the camera's viewable rectangle at a given
    /// distance along the viewing direction.
    ///
    /// Returns `(min_target, max_target)`: the lower-left and upper-right
    /// corners of the view rectangle. Port of upstream
    /// `PerspectiveCamera.getViewBounds()`.
    #[must_use]
    pub fn get_view_bounds(&self, distance: f32) -> (Vector2, Vector2) {
        let v = apply_matrix4_to_vector3(
            &self.projection_matrix_inverse,
            &Vector3::new(-1.0, -1.0, 0.5),
        );
        let scale = -distance / v.z;
        let min_target = Vector2::new(v.x * scale, v.y * scale);
        let v = apply_matrix4_to_vector3(
            &self.projection_matrix_inverse,
            &Vector3::new(1.0, 1.0, 0.5),
        );
        let scale = -distance / v.z;
        let max_target = Vector2::new(v.x * scale, v.y * scale);
        (min_target, max_target)
    }

    /// Computes the width and height of the camera's viewable rectangle at a
    /// given distance along the viewing direction.
    ///
    /// The returned vector's `x` is the width and `y` the height. Port of
    /// upstream `PerspectiveCamera.getViewSize()`.
    #[must_use]
    pub fn get_view_size(&self, distance: f32) -> Vector2 {
        let (min_target, max_target) = self.get_view_bounds(distance);
        Vector2::new(max_target.x - min_target.x, max_target.y - min_target.y)
    }

    /// Sets an offset in a larger frustum (multi-window / multi-monitor /
    /// multi-machine setups).
    ///
    /// Sets `aspect = full_width / full_height` and stores the view-offset
    /// specification, then recomputes the projection matrix. Port of upstream
    /// `PerspectiveCamera.setViewOffset()`.
    pub fn set_view_offset(
        &mut self,
        full_width: f32,
        full_height: f32,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) {
        self.aspect = full_width / full_height;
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
    /// other view fields (and `aspect`, which `set_view_offset` overwrote) are
    /// left untouched.
    pub fn clear_view_offset(&mut self) {
        if let Some(view) = self.view.as_mut() {
            view.enabled = false;
        }
        self.update_projection_matrix();
    }

    /// Recomputes [`PerspectiveCamera::matrix_world_inverse`] from
    /// [`PerspectiveCamera::matrix_world`], excluding scale (glTF conform).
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

    /// Copies every field from `source` (upstream `PerspectiveCamera.copy()`).
    pub fn copy_from(&mut self, source: &PerspectiveCamera) {
        self.fov = source.fov;
        self.zoom = source.zoom;
        self.near = source.near;
        self.far = source.far;
        self.focus = source.focus;
        self.aspect = source.aspect;
        self.view = source.view;
        self.film_gauge = source.film_gauge;
        self.film_offset = source.film_offset;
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
    ///
    /// The returned camera has `kind = CameraKind::Perspective { fov, aspect }`
    /// and carries the projection matrices, zoom/near/far, the packed view
    /// offset and the world inverse.
    #[must_use]
    pub fn to_camera(&self) -> Camera {
        Camera {
            kind: CameraKind::Perspective {
                fov: self.fov,
                aspect: self.aspect,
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
    /// (same data as [`PerspectiveCamera::to_camera`], in place).
    pub fn sync_to(&self, camera: &mut Camera) {
        camera.kind = CameraKind::Perspective {
            fov: self.fov,
            aspect: self.aspect,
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
    /// [`CameraKind::Perspective`]. Fields that the frozen arena record does
    /// not store default to the upstream values: `focus = 10`,
    /// `film_gauge = 35`, `film_offset = 0`, `coordinate_system = WebGl`,
    /// `reversed_depth = false`, identity local/world matrices and layer `0`.
    #[must_use]
    pub fn from_camera(camera: &Camera) -> Option<Self> {
        let CameraKind::Perspective { fov, aspect } = camera.kind else {
            return None;
        };
        let mut result = Self::new(fov, aspect, camera.near, camera.far);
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
    fn perspective_defaults() {
        let camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        assert_eq!(camera.fov, 50.0);
        assert_eq!(camera.aspect, 1.0);
        assert_eq!(camera.zoom, 1.0);
        assert_eq!(camera.near, 0.1);
        assert_eq!(camera.far, 2000.0);
        assert_eq!(camera.focus, 10.0);
        assert_eq!(camera.film_gauge, 35.0);
        assert_eq!(camera.film_offset, 0.0);
        assert!(camera.view.is_none());
        assert_eq!(camera.coordinate_system, CoordinateSystem::WebGl);
        assert!(!camera.reversed_depth);
        assert_eq!(camera.layers.mask, 0b1);
        assert_elements(
            &camera.projection_matrix.elements,
            &[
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
            ],
        );
        // projection_matrix_inverse is the exact inverse.
        let product =
            multiply_matrices4(&camera.projection_matrix, &camera.projection_matrix_inverse);
        assert_elements(&product.elements, &Matrix4::identity().elements);
    }

    #[test]
    fn perspective_update_projection_matrix() {
        // Parity values generated from upstream PerspectiveCamera.js (node).
        let camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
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

        // fov 90, aspect 2, near 1, far 100.
        let camera = PerspectiveCamera::new(90.0, 2.0, 1.0, 100.0);
        let expected = [
            0.5000000000000001,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0000000000000002,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.02020202020202,
            -1.0,
            0.0,
            0.0,
            -2.0202020202020203,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // WebGPU coordinate system: c = -far/(far-near), d = -far*near/(far-near).
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera.coordinate_system = CoordinateSystem::WebGpu;
        camera.update_projection_matrix();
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
            -1.0000500025001249,
            -1.0,
            0.0,
            0.0,
            -0.1000050002500125,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Reversed depth: c = near/(far-near), d = far*near/(far-near).
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera.reversed_depth = true;
        camera.update_projection_matrix();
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
            0.00005000250012500625,
            -1.0,
            0.0,
            0.0,
            0.1000050002500125,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Reversed depth wins over the coordinate system (upstream branch order).
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera.coordinate_system = CoordinateSystem::WebGpu;
        camera.reversed_depth = true;
        camera.update_projection_matrix();
        assert_elements(
            &camera.projection_matrix.elements,
            &[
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
                0.00005000250012500625,
                -1.0,
                0.0,
                0.0,
                0.1000050002500125,
                0.0,
            ],
        );
    }

    #[test]
    fn perspective_fov_zoom() {
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);

        // zoom = 2 halves the frustum extent, doubling the x/y scale.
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

        // getEffectiveFOV accounts for zoom: 2 * atan(tan(25deg) / 2).
        // Tolerance is 1e-4: atan/tan are transcendental and the upstream
        // parity values were generated in f64 (JS), while we compute in f32.
        assert_near(camera.get_effective_fov(), 26.248536245583416, 1e-4);
        camera.zoom = 1.0;
        assert_near(camera.get_effective_fov(), 50.0, 1e-4);

        // fov 90 with zoom 1: x scale = 1 / tan(45deg) = 1.
        camera.fov = 90.0;
        camera.update_projection_matrix();
        assert_near(camera.projection_matrix.elements[0], 1.0, 1e-6);
        assert_near(camera.get_effective_fov(), 90.0, 1e-4);
    }

    #[test]
    fn perspective_get_focal_length_set_focal_length() {
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);

        // filmGauge 35, aspect 1 -> filmHeight 35; 0.5 * 35 / tan(25deg).
        assert_near(camera.get_focal_length(), 37.52887110891728, 1e-6);

        // setFocalLength(50) -> fov = RAD2DEG * 2 * atan(0.5 * 35 / 50).
        // 1e-4 tolerance: atan is transcendental (f32 vs f64 parity values).
        camera.set_focal_length(50.0);
        assert_near(camera.fov, 38.58009243837747, 1e-4);
        let expected = [
            2.857142857142857,
            0.0,
            0.0,
            0.0,
            0.0,
            2.857142857142857,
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

        // Round-trip: the focal length that produced fov 50 recovers it.
        camera.set_focal_length(37.52887110891728);
        assert_near(camera.fov, 50.0, 1e-4);

        // fov 90 -> focal length 0.5 * 35 / tan(45deg) = 17.5.
        camera.fov = 90.0;
        camera.update_projection_matrix();
        assert_near(camera.get_focal_length(), 17.500000000000004, 1e-4);
    }

    #[test]
    fn perspective_film_gauge_film_offset() {
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);

        // Landscape (aspect >= 1): width == filmGauge, height == filmGauge / aspect.
        camera.aspect = 2.0;
        assert_near(camera.get_film_width(), 35.0, 1e-6);
        assert_near(camera.get_film_height(), 17.5, 1e-6);

        // Portrait (aspect < 1): width == filmGauge * aspect, height == filmGauge.
        camera.aspect = 0.5;
        assert_near(camera.get_film_width(), 17.5, 1e-6);
        assert_near(camera.get_film_height(), 35.0, 1e-6);

        // filmGauge scales both.
        camera.aspect = 1.0;
        camera.film_gauge = 50.0;
        assert_near(camera.get_film_width(), 50.0, 1e-6);
        assert_near(camera.get_film_height(), 50.0, 1e-6);
        camera.film_gauge = 35.0;

        // filmOffset = 5 shifts `left` by near * skew / getFilmWidth()
        // = 0.1 * 5 / 35, which shows up in elements[8] (the `a` term).
        camera.film_offset = 5.0;
        camera.update_projection_matrix();
        let expected = [
            2.1445069205095586,
            0.0,
            0.0,
            0.0,
            0.0,
            2.1445069205095586,
            0.0,
            0.0,
            0.3063581315013655,
            0.0,
            -1.00010000500025,
            -1.0,
            0.0,
            0.0,
            -0.200010000500025,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // filmOffset = 0 restores the centered projection.
        camera.film_offset = 0.0;
        camera.update_projection_matrix();
        assert_near(camera.projection_matrix.elements[8], 0.0, 1e-6);
    }

    #[test]
    fn perspective_view_offset() {
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);

        // Cell A of a 3x2 monitor grid: setViewOffset(1920, 1080, 0, 0, 640, 1080).
        camera.set_view_offset(1920.0, 1080.0, 0.0, 0.0, 640.0, 1080.0);
        assert_near(camera.aspect, 1.7777777777777777, 1e-6);
        let expected = [
            3.6188554283598804,
            0.0,
            0.0,
            0.0,
            0.0,
            2.1445069205095586,
            0.0,
            0.0,
            -2.0000000000000004,
            0.0,
            -1.00010000500025,
            -1.0,
            0.0,
            0.0,
            -0.200010000500025,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // clearViewOffset keeps the view fields (disabled) and the aspect.
        camera.clear_view_offset();
        assert!(!camera.view.expect("view must exist").enabled);
        assert_near(camera.aspect, 1.7777777777777777, 1e-6);
        let expected = [
            1.2062851427866268,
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

        // Non-zero offsetX/offsetY (cell B).
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera.set_view_offset(1920.0, 1080.0, 640.0, 0.0, 640.0, 1080.0);
        assert_near(camera.projection_matrix.elements[8], 0.0, 1e-5);
        assert_near(
            camera.projection_matrix.elements[0],
            3.6188554283598804,
            1e-6,
        );
    }

    #[test]
    fn perspective_view_bounds_and_size() {
        let camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let (min_target, max_target) = camera.get_view_bounds(10.0);
        assert_near(min_target.x, -4.663076581549986, 1e-5);
        assert_near(min_target.y, -4.663076581549986, 1e-5);
        assert_near(max_target.x, 4.663076581549986, 1e-5);
        assert_near(max_target.y, 4.663076581549986, 1e-5);

        let size = camera.get_view_size(10.0);
        assert_near(size.x, 9.326153163099972, 1e-5);
        assert_near(size.y, 9.326153163099972, 1e-5);
    }

    #[test]
    fn perspective_copy_from() {
        let mut source = PerspectiveCamera::new(30.0, 1.5, 0.5, 500.0);
        source.zoom = 2.0;
        source.focus = 20.0;
        source.film_gauge = 50.0;
        source.film_offset = 1.0;
        source.set_view_offset(100.0, 100.0, 10.0, 10.0, 50.0, 50.0);
        source.coordinate_system = CoordinateSystem::WebGpu;
        source.reversed_depth = true;

        let mut target = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        target.copy_from(&source);
        assert_eq!(target, source);
        // The view offset is deep-copied (Option<ViewOffset> is Copy).
        assert_eq!(target.view, source.view);
    }

    #[test]
    fn perspective_to_from_camera_roundtrip() {
        let mut standalone = PerspectiveCamera::new(60.0, 1.5, 0.5, 500.0);
        standalone.zoom = 2.0;
        // 150/100 keeps aspect == 1.5 (set_view_offset rewrites aspect).
        standalone.set_view_offset(150.0, 100.0, 0.0, 0.0, 50.0, 100.0);
        standalone.matrix_world.elements[12] = 3.0;
        standalone.update_matrix_world_inverse();

        let arena = standalone.to_camera();
        assert!(arena.is_perspective());
        assert_eq!(arena.fov(), Some(60.0));
        assert_eq!(arena.aspect(), Some(1.5));
        assert_eq!(arena.zoom, 2.0);
        assert_eq!(arena.near, 0.5);
        assert_eq!(arena.far, 500.0);
        assert!(arena.view.is_some());
        assert_eq!(arena.projection_matrix, standalone.projection_matrix);
        assert_eq!(arena.matrix_world_inverse, standalone.matrix_world_inverse);

        let recovered = PerspectiveCamera::from_camera(&arena).expect("perspective kind");
        assert_eq!(recovered.fov, 60.0);
        assert_eq!(recovered.aspect, 1.5);
        assert_eq!(recovered.zoom, 2.0);
        assert_eq!(recovered.view, standalone.view);
        assert_eq!(recovered.projection_matrix, standalone.projection_matrix);
        // Fields not stored on the arena record default to upstream values.
        assert_eq!(recovered.focus, 10.0);
        assert_eq!(recovered.film_gauge, 35.0);
        assert_eq!(recovered.film_offset, 0.0);

        // sync_to writes the same data in place.
        let mut target = Camera::new();
        standalone.sync_to(&mut target);
        assert_eq!(target, arena);

        // from_camera rejects other kinds.
        let ortho = Camera::new_with_kind(CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        });
        assert!(PerspectiveCamera::from_camera(&ortho).is_none());
    }

    #[test]
    fn perspective_update_matrix_world_inverse() {
        let mut camera = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);

        // Translation only.
        camera.matrix_world.elements[12] = 1.0;
        camera.matrix_world.elements[13] = 2.0;
        camera.matrix_world.elements[14] = 3.0;
        camera.update_matrix_world_inverse();
        let expected = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -2.0, -3.0, 1.0,
        ];
        assert_elements(&camera.matrix_world_inverse.elements, &expected);

        // Uniform scale 2 is excluded (glTF conform).
        let mut scaled = camera;
        scaled.matrix_world.elements[0] = 2.0;
        scaled.matrix_world.elements[5] = 2.0;
        scaled.matrix_world.elements[10] = 2.0;
        scaled.update_matrix_world_inverse();
        assert_elements(&scaled.matrix_world_inverse.elements, &expected);
    }

    #[test]
    fn perspective_projection_matrix_is_invertible() {
        // For every coordinate-system / reversed-depth combination the
        // projection matrix must multiply with its inverse to identity.
        for coordinate_system in [CoordinateSystem::WebGl, CoordinateSystem::WebGpu] {
            for reversed_depth in [false, true] {
                let mut camera = PerspectiveCamera::new(50.0, 1.5, 0.1, 2000.0);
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
}
