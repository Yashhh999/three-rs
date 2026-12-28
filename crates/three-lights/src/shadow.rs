//! `LightShadow` — the shared shadow state and matrix computation.
//!
//! 1:1 port of the *state* and *math* of Three.js r188's
//! [`src/lights/LightShadow.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/LightShadow.js).
//!
//! # Design
//!
//! Upstream `LightShadow` is an abstract base class whose most important field
//! is a *polymorphic* `camera`. Rust has no inheritance, and the concrete
//! shadow types need a *typed* camera (`OrthographicCamera` for directional
//! lights, `PerspectiveCamera` for point / spot lights) so that field access
//! like `shadow.camera.left` works directly. This crate therefore splits the
//! upstream class in two:
//!
//! * [`LightShadow`] — the shared, camera-agnostic state: `intensity`, `bias`,
//!   `normal_bias`, `radius`, `blur_samples`, `map_size`, `map_type`,
//!   `matrix`, `auto_update`, `needs_update`, the atlas `viewports` and the
//!   shadow `frustum`. It owns the matrix / frustum computation
//!   ([`LightShadow::update_matrices`]) which operates on a [`ShadowCamera`].
//! * The concrete shadows — [`DirectionalLightShadow`], [`PointLightShadow`],
//!   [`SpotLightShadow`] — each own a *typed* `camera` field plus a
//!   [`LightShadow`] (accessible as `.base`, and dereferenced so
//!   `shadow.bias` / `shadow.map_size` work directly).
//!
//! [`ShadowCamera`] is the enum that erases the two standalone camera types
//! from `three-core` for the shared math.
//!
//! # Camera model
//!
//! The standalone cameras in `three-core` are *transform-less* (the transform
//! of an arena-managed camera lives on its `Object3D` entry), so the shadow
//! math drives the camera's `matrix_world` directly: it composes a look-at
//! matrix from the light position / target and refreshes
//! `matrix_world_inverse`.
//!
//! # GPU resources
//!
//! Upstream `LightShadow.map` / `mapPass` are render targets owned by the
//! renderer. `three-lights` is a CPU-side crate (it does not depend on
//! `wgpu`), so those fields are intentionally absent; the renderer allocates
//! the depth target through [`crate::shadow_map::ShadowMap`] and stores the
//! resulting [`crate::shadow_map::ShadowMapSlot`] itself.
//!
//! # Numerical parity
//!
//! Every matrix built here mirrors the JavaScript source operation-for-
//! operation, including the WebGL vs WebGPU depth-range branch of
//! `LightShadow._updateMatrix` and the `0.5 * scale + offset` atlas bias.

// 1:1 Three.js parity requires exact float comparisons (tests assert on
// normalized plane components and zero/non-zero checks).
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]

use three_core::{CoordinateSystem, OrthographicCamera, PerspectiveCamera};
use three_math::{Frustum, Matrix4, Plane, Vector2, Vector3, Vector4};

/// The shadow-map color texture type (upstream `UnsignedByteType = 1009`).
///
/// Only supported with `WebGPURenderer`, and not for point light shadows.
pub const UNSIGNED_BYTE_TYPE: u32 = 1009;

/// The camera used by a shadow map (upstream polymorphic `LightShadow.camera`).
///
/// Wraps the two standalone camera types from `three-core`. Directional light
/// shadows use [`ShadowCamera::Orthographic`]; point and spot light shadows use
/// [`ShadowCamera::Perspective`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShadowCamera {
    /// An orthographic shadow camera (directional lights).
    Orthographic(OrthographicCamera),
    /// A perspective shadow camera (point and spot lights).
    Perspective(PerspectiveCamera),
}

impl ShadowCamera {
    /// Returns the camera's projection matrix.
    #[must_use]
    pub fn projection_matrix(&self) -> &Matrix4 {
        match self {
            Self::Orthographic(camera) => &camera.projection_matrix,
            Self::Perspective(camera) => &camera.projection_matrix,
        }
    }

    /// Returns the camera's inverse projection matrix.
    #[must_use]
    pub fn projection_matrix_inverse(&self) -> &Matrix4 {
        match self {
            Self::Orthographic(camera) => &camera.projection_matrix_inverse,
            Self::Perspective(camera) => &camera.projection_matrix_inverse,
        }
    }

    /// Returns the camera's inverse world matrix (the view matrix).
    #[must_use]
    pub fn matrix_world_inverse(&self) -> &Matrix4 {
        match self {
            Self::Orthographic(camera) => &camera.matrix_world_inverse,
            Self::Perspective(camera) => &camera.matrix_world_inverse,
        }
    }

    /// Returns the camera's world matrix.
    #[must_use]
    pub fn matrix_world(&self) -> &Matrix4 {
        match self {
            Self::Orthographic(camera) => &camera.matrix_world,
            Self::Perspective(camera) => &camera.matrix_world,
        }
    }

    /// Returns the camera's coordinate system (WebGL / WebGPU depth range).
    #[must_use]
    pub fn coordinate_system(&self) -> CoordinateSystem {
        match self {
            Self::Orthographic(camera) => camera.coordinate_system,
            Self::Perspective(camera) => camera.coordinate_system,
        }
    }

    /// Returns whether the camera uses a reversed depth buffer.
    #[must_use]
    pub fn reversed_depth(&self) -> bool {
        match self {
            Self::Orthographic(camera) => camera.reversed_depth,
            Self::Perspective(camera) => camera.reversed_depth,
        }
    }

    /// Returns the camera's near plane.
    #[must_use]
    pub fn near(&self) -> f32 {
        match self {
            Self::Orthographic(camera) => camera.near,
            Self::Perspective(camera) => camera.near,
        }
    }

    /// Returns the camera's far plane.
    #[must_use]
    pub fn far(&self) -> f32 {
        match self {
            Self::Orthographic(camera) => camera.far,
            Self::Perspective(camera) => camera.far,
        }
    }

    /// Returns `true` when this is a [`ShadowCamera::Orthographic`] camera.
    #[must_use]
    pub fn is_orthographic(&self) -> bool {
        matches!(self, Self::Orthographic(_))
    }

    /// Returns `true` when this is a [`ShadowCamera::Perspective`] camera.
    #[must_use]
    pub fn is_perspective(&self) -> bool {
        matches!(self, Self::Perspective(_))
    }

    /// Recomputes the camera's projection matrix from its parameters.
    ///
    /// Mirrors upstream `camera.updateProjectionMatrix()`.
    pub fn update_projection_matrix(&mut self) {
        match self {
            Self::Orthographic(camera) => camera.update_projection_matrix(),
            Self::Perspective(camera) => camera.update_projection_matrix(),
        }
    }

    /// Recomputes the camera's inverse world matrix from its world matrix,
    /// excluding scale (glTF conform).
    ///
    /// Mirrors upstream `Camera.updateMatrixWorld()` / `updateWorldMatrix()`.
    pub fn update_matrix_world_inverse(&mut self) {
        match self {
            Self::Orthographic(camera) => camera.update_matrix_world_inverse(),
            Self::Perspective(camera) => camera.update_matrix_world_inverse(),
        }
    }

    /// Sets the camera's world matrix (and local matrix, since shadow cameras
    /// are parentless) and refreshes the world inverse.
    ///
    /// This is the standalone-camera equivalent of upstream
    /// `camera.position.copy(...) + camera.lookAt(...) + camera.updateMatrixWorld()`.
    pub fn set_matrix_world(&mut self, matrix_world: Matrix4) {
        match self {
            Self::Orthographic(camera) => {
                camera.matrix = matrix_world;
                camera.matrix_world = matrix_world;
            }
            Self::Perspective(camera) => {
                camera.matrix = matrix_world;
                camera.matrix_world = matrix_world;
            }
        }
        self.update_matrix_world_inverse();
    }

    /// Borrows the inner camera as an [`OrthographicCamera`], or `None`.
    #[must_use]
    pub fn as_orthographic(&self) -> Option<&OrthographicCamera> {
        match self {
            Self::Orthographic(camera) => Some(camera),
            Self::Perspective(_) => None,
        }
    }

    /// Borrows the inner camera mutably as an [`OrthographicCamera`], or `None`.
    #[must_use]
    pub fn as_orthographic_mut(&mut self) -> Option<&mut OrthographicCamera> {
        match self {
            Self::Orthographic(camera) => Some(camera),
            Self::Perspective(_) => None,
        }
    }

    /// Borrows the inner camera as a [`PerspectiveCamera`], or `None`.
    #[must_use]
    pub fn as_perspective(&self) -> Option<&PerspectiveCamera> {
        match self {
            Self::Perspective(camera) => Some(camera),
            Self::Orthographic(_) => None,
        }
    }

    /// Borrows the inner camera mutably as a [`PerspectiveCamera`], or `None`.
    #[must_use]
    pub fn as_perspective_mut(&mut self) -> Option<&mut PerspectiveCamera> {
        match self {
            Self::Perspective(camera) => Some(camera),
            Self::Orthographic(_) => None,
        }
    }
}

/// The shared, camera-agnostic shadow state (upstream `LightShadow` fields).
///
/// Owns the shadow-map parameters and the per-frame computed state (`matrix`,
/// `frustum`, `viewports`). The concrete shadow types pair this with a typed
/// camera; see the module documentation.
///
/// ```rust
/// # use three_lights::shadow::LightShadow;
/// let shadow = LightShadow::new();
/// assert_eq!(shadow.intensity, 1.0);
/// assert_eq!(shadow.map_size, three_math::Vector2::new(512.0, 512.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LightShadow {
    /// The intensity of the shadow. Default `1`. Valid values are in the
    /// range `[0, 1]`.
    pub intensity: f32,
    /// Shadow map bias, how much to add or subtract from the normalized depth
    /// when deciding whether a surface is in shadow. Default `0`.
    pub bias: f32,
    /// How much the position used to query the shadow map is offset along the
    /// object normal. Default `0`.
    pub normal_bias: f32,
    /// Setting this to values greater than `1` blurs the edges of the shadow.
    /// Default `1`. Has no effect with `BasicShadowMap`.
    pub radius: f32,
    /// The amount of samples to use when blurring a VSM shadow map. Default `8`.
    pub blur_samples: u32,
    /// The width and height of the shadow map. Default `(512, 512)`. Point
    /// light shadows only use the width.
    pub map_size: Vector2,
    /// The type of the shadow map's color texture. Default
    /// [`UNSIGNED_BYTE_TYPE`].
    pub map_type: u32,
    /// Model-to-shadow-camera space, used to compute location and depth in the
    /// shadow map. Computed internally during rendering.
    pub matrix: Matrix4,
    /// Enables automatic updates of the light's shadow. Default `true`.
    pub auto_update: bool,
    /// When `true`, shadow maps will be updated in the next `render` call.
    /// Default `false`.
    pub needs_update: bool,
    /// The frame extents of the shadow atlas (upstream `_frameExtents`): the
    /// number of viewports per axis. Default `(1, 1)`.
    pub frame_extents: Vector2,
    /// The number of viewports that need to be rendered for this shadow
    /// (upstream `_viewportCount`). Default `1`.
    pub viewport_count: u32,
    /// The viewport definitions within the shadow atlas (upstream `_viewports`).
    /// Each [`Vector4`] is `(x, y, z, w)` in *viewport units*: a single
    /// viewport is a `1×1` rectangle and the full frame spans
    /// `frame_extents.x × frame_extents.y` units (see `WebGLShadowMap`). The
    /// bias matrix divides by `frame_extents` to normalize. Default
    /// `[(0, 0, 1, 1)]`.
    pub viewports: Vec<Vector4>,
    /// The shadow camera's frustum, used internally by the renderer to cull
    /// objects (upstream `_frustum`).
    pub frustum: Frustum,
}

impl Default for LightShadow {
    /// Returns [`LightShadow::new`] with the upstream defaults.
    fn default() -> Self {
        Self::new()
    }
}

impl LightShadow {
    /// Constructs the shared shadow state with the upstream defaults:
    /// `intensity: 1`, `bias: 0`, `normal_bias: 0`, `radius: 1`,
    /// `blur_samples: 8`, `map_size: (512, 512)`, `map_type: UnsignedByteType`,
    /// identity `matrix`, `auto_update: true`, `needs_update: false`, one
    /// full-frame viewport and an empty frustum.
    #[must_use]
    pub fn new() -> Self {
        Self {
            intensity: 1.0,
            bias: 0.0,
            normal_bias: 0.0,
            radius: 1.0,
            blur_samples: 8,
            map_size: Vector2::new(512.0, 512.0),
            map_type: UNSIGNED_BYTE_TYPE,
            matrix: Matrix4::identity(),
            auto_update: true,
            needs_update: false,
            frame_extents: Vector2::new(1.0, 1.0),
            viewport_count: 1,
            viewports: vec![Vector4::new(0.0, 0.0, 1.0, 1.0)],
            frustum: Frustum::default(),
        }
    }

    /// Returns the number of viewports that need to be rendered for this
    /// shadow (upstream `getViewportCount()`).
    #[must_use]
    pub fn get_viewport_count(&self) -> u32 {
        self.viewport_count
    }

    /// Returns the shadow camera's frustum (upstream `getFrustum()`).
    #[must_use]
    pub fn get_frustum(&self) -> &Frustum {
        &self.frustum
    }

    /// Returns the shadow camera's frustum mutably (upstream `getFrustum()`).
    #[must_use]
    pub fn get_frustum_mut(&mut self) -> &mut Frustum {
        &mut self.frustum
    }

    /// Returns the viewport definition for `viewport_index` (upstream
    /// `getViewport(viewportIndex)`), or `None` when out of range.
    #[must_use]
    pub fn get_viewport(&self, viewport_index: usize) -> Option<&Vector4> {
        self.viewports.get(viewport_index)
    }

    /// Returns the frame extents (upstream `getFrameExtents()`).
    #[must_use]
    pub fn get_frame_extents(&self) -> &Vector2 {
        &self.frame_extents
    }

    /// Updates the matrices for the camera and shadow, used internally by the
    /// renderer (upstream `updateMatrices(light)`).
    ///
    /// `camera` is the shadow camera (positioned by the caller or by this
    /// method), `light_matrix_world` is the light's world matrix (its
    /// translation is the shadow camera's eye point) and `target_matrix_world`
    /// is the light target's world matrix (the look-at point). The camera is
    /// repositioned, re-oriented and its `matrix` / `frustum` recomputed.
    pub fn update_matrices(
        &mut self,
        camera: &mut ShadowCamera,
        light_matrix_world: &Matrix4,
        target_matrix_world: &Matrix4,
    ) {
        // Extract the translation columns directly (avoids depending on the
        // receiver style of `Vector3::set_from_matrix_position`).
        let light_position_world = matrix_position(light_matrix_world);
        let look_target = matrix_position(target_matrix_world);

        place_camera(
            camera,
            &light_position_world,
            &look_target,
            &Vector3::UNIT_Y,
        );
        self.update_matrix(camera, None);
    }

    /// Recomputes the shadow matrix and frustum (upstream `_updateMatrix`).
    ///
    /// `viewport` is the viewport within the shadow atlas, in normalized
    /// `[0, 1]` coordinates; `None` means the full frame. The frustum is built
    /// from `projectionMatrix * matrixWorldInverse` and the shadow matrix is
    /// `bias * projection * viewInverse`, where `bias` maps NDC to the
    /// normalized atlas rectangle.
    pub fn update_matrix(&mut self, camera: &ShadowCamera, viewport: Option<&Vector4>) {
        let projection_matrix = *camera.projection_matrix();
        let matrix_world_inverse = *camera.matrix_world_inverse();

        // _projScreenMatrix = projectionMatrix * matrixWorldInverse
        let mut proj_screen_matrix = Matrix4::identity();
        proj_screen_matrix.multiply_matrices(&projection_matrix, &matrix_world_inverse);

        // frustum.setFromProjectionMatrix(_projScreenMatrix, coordinateSystem, reversedDepth)
        set_frustum_from_projection_matrix(
            &mut self.frustum,
            &proj_screen_matrix,
            camera.coordinate_system(),
            camera.reversed_depth(),
        );

        // Atlas bias: scale / offset the NDC [-1, 1] range into the viewport.
        let scale_x = viewport.map_or(1.0, |v| v.z / self.frame_extents.x);
        let scale_y = viewport.map_or(1.0, |v| v.w / self.frame_extents.y);
        let offset_x = viewport.map_or(0.0, |v| v.x / self.frame_extents.x);
        let offset_y = viewport.map_or(0.0, |v| v.y / self.frame_extents.y);

        let mut shadow_matrix =
            if camera.coordinate_system() == CoordinateSystem::WebGpu || camera.reversed_depth() {
                // WebGPU / reversed depth: identity Z preserves the [0, 1] range
                // produced by the projection matrix.
                let mut m = Matrix4::identity();
                m.elements = [
                    0.5 * scale_x,
                    0.0,
                    0.0,
                    0.0, //
                    0.0,
                    0.5 * scale_y,
                    0.0,
                    0.0, //
                    0.0,
                    0.0,
                    1.0,
                    0.0, //
                    0.5 * scale_x + offset_x,
                    0.5 * scale_y + offset_y,
                    0.0,
                    1.0,
                ];
                m
            } else {
                // WebGL: map Z from [-1, 1] to [0, 1].
                let mut m = Matrix4::identity();
                m.elements = [
                    0.5 * scale_x,
                    0.0,
                    0.0,
                    0.0, //
                    0.0,
                    0.5 * scale_y,
                    0.0,
                    0.0, //
                    0.0,
                    0.0,
                    0.5,
                    0.0, //
                    0.5 * scale_x + offset_x,
                    0.5 * scale_y + offset_y,
                    0.5,
                    1.0,
                ];
                m
            };

        // `Matrix4` is `Copy`, so snapshot the bias before multiplying to
        // avoid aliasing `&mut self` with the `a` argument.
        let bias_matrix = shadow_matrix;
        shadow_matrix.multiply_matrices(&bias_matrix, &proj_screen_matrix);
        self.matrix = shadow_matrix;
    }

    /// Copies the values of `source` into this shadow (upstream `copy()`).
    ///
    /// Mirrors the upstream field list exactly: `intensity`, `bias`, `radius`,
    /// `auto_update`, `needs_update`, `normal_bias`, `blur_samples`,
    /// `map_size` and `map_type` are copied. The computed `matrix` / `frustum`
    /// / viewport state is intentionally *not* copied (upstream leaves it
    /// stale until the next update).
    pub fn copy_from(&mut self, source: &LightShadow) {
        self.intensity = source.intensity;
        self.bias = source.bias;
        self.radius = source.radius;
        self.auto_update = source.auto_update;
        self.needs_update = source.needs_update;
        self.normal_bias = source.normal_bias;
        self.blur_samples = source.blur_samples;
        self.map_size = source.map_size;
        self.map_type = source.map_type;
    }
}

/// Extracts the translation column of a column-major 4×4 matrix.
///
/// Equivalent to upstream `Vector3.setFromMatrixPosition`, but reads the
/// public `elements` field directly so the shadow code does not depend on the
/// receiver style of the math crate's vector API.
#[must_use]
pub(crate) fn matrix_position(m: &Matrix4) -> Vector3 {
    Vector3::new(m.elements[12], m.elements[13], m.elements[14])
}

/// Positions and orients a shadow camera at `eye` looking at `target` with the
/// given `up` vector, then refreshes the world inverse.
///
/// This is the standalone-camera equivalent of upstream
/// `shadowCamera.position.copy(eye); shadowCamera.lookAt(target);
/// shadowCamera.updateMatrixWorld();`.
fn place_camera(camera: &mut ShadowCamera, eye: &Vector3, target: &Vector3, up: &Vector3) {
    // `Matrix4::make_look_at` only writes the rotation part; the translation
    // column is set to the eye point (shadow cameras are parentless, so
    // local == world).
    let mut matrix_world = Matrix4::make_look_at(eye, target, up);
    matrix_world.elements[12] = eye.x;
    matrix_world.elements[13] = eye.y;
    matrix_world.elements[14] = eye.z;
    camera.set_matrix_world(matrix_world);
}

/// Rebuilds `frustum` from a projection matrix, mirroring upstream
/// `Frustum.setFromProjectionMatrix(m, coordinateSystem, reversedDepth)`.
///
/// The six planes are written in the upstream order — right, left, top,
/// bottom, far, near — and normalized to Hessian form. This is inlined (rather
/// than calling [`Frustum::set_from_projection_matrix`]) so the shadow code
/// does not depend on the exact cross-crate signature of that method while the
/// math crate is being finalized in parallel; the algorithm is identical.
///
/// Plane extraction (column-major `me = m.elements`):
///
/// ```text
/// right:  (me3 - me0, me7 - me4, me11 - me8, me15 - me12)
/// left:   (me3 + me0, me7 + me4, me11 + me8, me15 + me12)
/// top:    (me3 + me1, me7 + me5, me11 + me9, me15 + me13)
/// bottom: (me3 - me1, me7 - me5, me11 - me9, me15 - me13)
/// ```
pub(crate) fn set_frustum_from_projection_matrix(
    frustum: &mut Frustum,
    m: &Matrix4,
    coordinate_system: CoordinateSystem,
    reversed_depth: bool,
) {
    let me = &m.elements;
    frustum.planes[0] = Plane::new(
        Vector3::new(me[3] - me[0], me[7] - me[4], me[11] - me[8]),
        me[15] - me[12],
    )
    .normalize();
    frustum.planes[1] = Plane::new(
        Vector3::new(me[3] + me[0], me[7] + me[4], me[11] + me[8]),
        me[15] + me[12],
    )
    .normalize();
    frustum.planes[2] = Plane::new(
        Vector3::new(me[3] + me[1], me[7] + me[5], me[11] + me[9]),
        me[15] + me[13],
    )
    .normalize();
    frustum.planes[3] = Plane::new(
        Vector3::new(me[3] - me[1], me[7] - me[5], me[11] - me[9]),
        me[15] - me[13],
    )
    .normalize();

    if reversed_depth {
        // far / near are swapped and the near plane uses the raw Z row.
        frustum.planes[4] = Plane::new(Vector3::new(me[2], me[6], me[10]), me[14]).normalize();
        frustum.planes[5] = Plane::new(
            Vector3::new(me[3] - me[2], me[7] - me[6], me[11] - me[10]),
            me[15] - me[14],
        )
        .normalize();
    } else {
        frustum.planes[4] = Plane::new(
            Vector3::new(me[3] - me[2], me[7] - me[6], me[11] - me[10]),
            me[15] - me[14],
        )
        .normalize();
        match coordinate_system {
            CoordinateSystem::WebGl => {
                frustum.planes[5] = Plane::new(
                    Vector3::new(me[3] + me[2], me[7] + me[6], me[11] + me[10]),
                    me[15] + me[14],
                )
                .normalize();
            }
            CoordinateSystem::WebGpu => {
                frustum.planes[5] =
                    Plane::new(Vector3::new(me[2], me[6], me[10]), me[14]).normalize();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::{Matrix4, Vector2, Vector3, Vector4};

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    /// Builds a translation matrix (avoids depending on `make_translation`).
    fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
        let mut m = Matrix4::identity();
        m.elements[12] = x;
        m.elements[13] = y;
        m.elements[14] = z;
        m
    }

    /// Transforms a point by a column-major matrix with a perspective divide
    /// (avoids depending on the receiver style of `apply_matrix4`).
    fn transform_point(m: &Matrix4, p: Vector3) -> Vector3 {
        let e = &m.elements;
        let w = 1.0 / (e[3] * p.x + e[7] * p.y + e[11] * p.z + e[15]);
        Vector3::new(
            (e[0] * p.x + e[4] * p.y + e[8] * p.z + e[12]) * w,
            (e[1] * p.x + e[5] * p.y + e[9] * p.z + e[13]) * w,
            (e[2] * p.x + e[6] * p.y + e[10] * p.z + e[14]) * w,
        )
    }

    fn ortho_camera() -> ShadowCamera {
        ShadowCamera::Orthographic(OrthographicCamera::new(-5.0, 5.0, 5.0, -5.0, 0.5, 500.0))
    }

    #[test]
    fn shadow_defaults() {
        let shadow = LightShadow::new();
        assert_eq!(shadow.intensity, 1.0);
        assert_eq!(shadow.bias, 0.0);
        assert_eq!(shadow.normal_bias, 0.0);
        assert_eq!(shadow.radius, 1.0);
        assert_eq!(shadow.blur_samples, 8);
        assert_eq!(shadow.map_size, Vector2::new(512.0, 512.0));
        assert_eq!(shadow.map_type, UNSIGNED_BYTE_TYPE);
        assert_eq!(shadow.map_type, 1009);
        assert!(shadow.auto_update);
        assert!(!shadow.needs_update);
        assert_eq!(shadow.viewport_count, 1);
        assert_eq!(shadow.frame_extents, Vector2::new(1.0, 1.0));
        assert_eq!(shadow.viewports.len(), 1);
        assert_eq!(shadow.viewports[0], Vector4::new(0.0, 0.0, 1.0, 1.0));
        assert_eq!(shadow.matrix, Matrix4::identity());
    }

    #[test]
    fn shadow_bias_normal_bias_defaults() {
        // Acceptance: shadow_bias_normal_bias_defaults.
        let shadow = LightShadow::new();
        assert_eq!(shadow.bias, 0.0);
        assert_eq!(shadow.normal_bias, 0.0);
        assert_eq!(shadow.radius, 1.0);
        assert_eq!(shadow.blur_samples, 8);
    }

    #[test]
    fn shadow_camera_enum_accessors() {
        let camera = ortho_camera();
        assert!(camera.is_orthographic());
        assert!(!camera.is_perspective());
        assert!(camera.as_orthographic().is_some());
        assert!(camera.as_perspective().is_none());
        assert_eq!(camera.near(), 0.5);
        assert_eq!(camera.far(), 500.0);
        assert_eq!(camera.coordinate_system(), CoordinateSystem::WebGl);
        assert!(!camera.reversed_depth());

        let camera = ShadowCamera::Perspective(PerspectiveCamera::new(90.0, 1.0, 0.5, 500.0));
        assert!(camera.is_perspective());
        assert!(!camera.is_orthographic());
        assert!(camera.as_perspective().is_some());
        assert!(camera.as_orthographic().is_none());

        // set_matrix_world refreshes the world inverse.
        let mut camera = ortho_camera();
        camera.set_matrix_world(translation(1.0, 2.0, 3.0));
        let inv = camera.matrix_world_inverse();
        assert_near(inv.elements[12], -1.0, 1e-5);
        assert_near(inv.elements[13], -2.0, 1e-5);
        assert_near(inv.elements[14], -3.0, 1e-5);
    }

    #[test]
    fn shadow_getters() {
        let shadow = LightShadow::new();
        assert_eq!(shadow.get_viewport_count(), 1);
        assert_eq!(shadow.get_frustum().planes.len(), 6);
        assert_eq!(
            shadow.get_viewport(0),
            Some(&Vector4::new(0.0, 0.0, 1.0, 1.0))
        );
        assert_eq!(shadow.get_viewport(1), None);
        assert_eq!(shadow.get_frame_extents(), &Vector2::new(1.0, 1.0));
    }

    #[test]
    fn shadow_update_matrices() {
        // Acceptance: shadow_update_matrices.
        // Light at (0, 10, 0) looking at the origin, orthographic camera.
        let mut shadow = LightShadow::new();
        let mut camera = ortho_camera();
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(0.0, 0.0, 0.0);
        shadow.update_matrices(&mut camera, &light_world, &target_world);

        // The shadow camera eye must be at the light position.
        let eye = camera.matrix_world();
        assert_near(eye.elements[12], 0.0, 1e-5);
        assert_near(eye.elements[13], 10.0, 1e-5);
        assert_near(eye.elements[14], 0.0, 1e-5);

        // The frustum must have been rebuilt (planes normalized, non-zero).
        let frustum = shadow.get_frustum();
        let mut any_nonzero = false;
        for plane in &frustum.planes {
            let len = (plane.normal.x * plane.normal.x
                + plane.normal.y * plane.normal.y
                + plane.normal.z * plane.normal.z)
                .sqrt();
            assert_near(len, 1.0, 1e-4);
            if plane.normal.x != 0.0 || plane.normal.y != 0.0 || plane.normal.z != 0.0 {
                any_nonzero = true;
            }
        }
        assert!(any_nonzero, "frustum planes must be populated");

        // The shadow matrix maps the eye to the centre of the shadow map.
        let p = transform_point(&shadow.matrix, Vector3::new(0.0, 10.0, 0.0));
        assert!(p.x >= -1e-4 && p.x <= 1.0 + 1e-4, "x = {}", p.x);
        assert!(p.y >= -1e-4 && p.y <= 1.0 + 1e-4, "y = {}", p.y);
    }

    #[test]
    fn shadow_update_matrices_perspective() {
        let mut shadow = LightShadow::new();
        let mut camera = ShadowCamera::Perspective(PerspectiveCamera::new(90.0, 1.0, 0.5, 500.0));
        let light_world = translation(0.0, 0.0, 5.0);
        let target_world = translation(0.0, 0.0, 0.0);
        shadow.update_matrices(&mut camera, &light_world, &target_world);
        let eye = camera.matrix_world();
        assert_near(eye.elements[14], 5.0, 1e-5);
        // A point at the target (origin) projects to the centre of the map.
        let p = transform_point(&shadow.matrix, Vector3::new(0.0, 0.0, 0.0));
        assert_near(p.x, 0.5, 1e-4);
        assert_near(p.y, 0.5, 1e-4);
    }

    #[test]
    fn shadow_copy_from() {
        let mut source = LightShadow::new();
        source.intensity = 0.5;
        source.bias = -0.0001;
        source.normal_bias = 0.02;
        source.radius = 4.0;
        source.blur_samples = 16;
        source.map_size = Vector2::new(1024.0, 1024.0);
        source.map_type = 1016; // FloatType
        source.auto_update = false;
        source.needs_update = true;

        let mut target = LightShadow::new();
        target.copy_from(&source);

        assert_eq!(target.intensity, 0.5);
        assert_eq!(target.bias, -0.0001);
        assert_eq!(target.normal_bias, 0.02);
        assert_eq!(target.radius, 4.0);
        assert_eq!(target.blur_samples, 16);
        assert_eq!(target.map_size, Vector2::new(1024.0, 1024.0));
        assert_eq!(target.map_type, 1016);
        assert!(!target.auto_update);
        assert!(target.needs_update);
        // The computed state is intentionally not copied.
        assert_eq!(target.matrix, Matrix4::identity());
    }

    #[test]
    fn shadow_webgpu_bias_matrix() {
        // The WebGPU / reversed-depth branch keeps Z identity (depth [0, 1]).
        let mut camera = OrthographicCamera::new(-5.0, 5.0, 5.0, -5.0, 0.5, 500.0);
        camera.coordinate_system = CoordinateSystem::WebGpu;
        camera.update_projection_matrix();
        let mut shadow = LightShadow::new();
        let mut camera = ShadowCamera::Orthographic(camera);
        // Camera at (0, 10, 0) looking down -Y at the origin.
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(0.0, 0.0, 0.0);
        shadow.update_matrices(&mut camera, &light_world, &target_world);

        // Points along the view direction: the near plane (depth 0.5) maps to
        // z = 0 and the far plane (depth 500) maps to z = 1 in the WebGPU
        // [0, 1] depth range.
        let near_point = transform_point(&shadow.matrix, Vector3::new(0.0, 9.5, 0.0));
        let far_point = transform_point(&shadow.matrix, Vector3::new(0.0, -490.0, 0.0));
        assert_near(near_point.z, 0.0, 1e-3);
        assert_near(far_point.z, 1.0, 1e-3);
    }

    #[test]
    fn shadow_viewport_bias() {
        // A half-frame viewport scales the bias by 0.5 and offsets by 0.5.
        let mut shadow = LightShadow::new();
        shadow.frame_extents = Vector2::new(2.0, 2.0);
        let viewport = Vector4::new(1.0, 0.0, 1.0, 1.0);
        let mut camera = ortho_camera();
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(0.0, 0.0, 0.0);

        // Full-frame update for reference.
        shadow.update_matrices(&mut camera, &light_world, &target_world);
        let full = shadow.matrix;

        // Now emulate the viewport path.
        shadow.update_matrix(&camera, Some(&viewport));
        let biased = shadow.matrix;

        // The centre of the full frame maps to the centre of the viewport.
        let centre = transform_point(&full, Vector3::new(0.0, 10.0, 0.0));
        let centre_biased = transform_point(&biased, Vector3::new(0.0, 10.0, 0.0));
        assert_near(centre_biased.x, 0.5 * centre.x + 0.5, 1e-4);
        assert_near(centre_biased.y, 0.5 * centre.y + 0.0, 1e-4);
    }

    #[test]
    fn shadow_frustum_contains_light_target() {
        // The look-at target must lie in front of the rebuilt frustum.
        let mut shadow = LightShadow::new();
        let mut camera = ortho_camera();
        let light_world = translation(0.0, 10.0, 0.0);
        let target_world = translation(1.0, 0.0, 1.0);
        shadow.update_matrices(&mut camera, &light_world, &target_world);
        let target = transform_point(camera.matrix_world_inverse(), Vector3::new(1.0, 0.0, 1.0));
        assert!(
            target.z < 0.0,
            "target must be in front of the camera: z={}",
            target.z
        );
    }
}
