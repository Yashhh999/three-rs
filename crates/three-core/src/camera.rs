//! Base camera types: [`Camera`], [`CameraKind`], [`ViewOffset`], [`CoordinateSystem`]
//! and [`StereoCamera`].
//!
//! This module is the 1:1 Rust port of Three.js r188's
//! [`src/cameras/Camera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/Camera.js)
//! and [`src/cameras/StereoCamera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/StereoCamera.js).
//!
//! # Arena design
//!
//! In `three-rs` the scene graph is structure-of-arrays: the transform of a
//! camera lives on its [`Object3D`](crate::Object3D) arena entry while the
//! projection state lives on the [`Camera`] arena entry
//! (`World::cameras: Arena<Camera>`). [`Camera`] therefore has **no**
//! `matrix_world` of its own - every operation that needs the world matrix
//! takes it as an explicit argument. The concrete camera types
//! ([`PerspectiveCamera`], [`OrthographicCamera`], [`ArrayCamera`],
//! [`CubeCamera`]) are standalone, upstream-shaped structs used for
//! construction, shadow cameras, stereoscopy and cube rendering; they bridge
//! into the arena through [`Camera::sync_to`] / [`Camera::from_camera`]-style
//! conversions (defined on the concrete types).
//!
//! # View offsets
//!
//! The frozen contract stores the view offset on [`Camera::view`] as an
//! `Option<Matrix4>`. This module packs the upstream view-offset specification
//! (the `{ enabled, fullWidth, fullHeight, offsetX, offsetY, width, height }`
//! object) losslessly into a [`Matrix4`] - see [`ViewOffset::to_matrix`] and
//! [`ViewOffset::from_matrix`]. The projection matrix itself is authoritative
//! for rendering; `Camera::view` is metadata that lets the renderer recover
//! the sub-frustum specification.

use crate::handle::TextureHandle;
use crate::perspective_camera::PerspectiveCamera;
use three_math::{Matrix4, Quaternion, Vector3};

/// Degrees-to-radians conversion factor, identical to Three.js `DEG2RAD`.
///
/// Upstream: `export const DEG2RAD = Math.PI / 180;`
pub(crate) const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

/// Radians-to-degrees conversion factor, identical to Three.js `RAD2DEG`.
///
/// Upstream: `export const RAD2DEG = 180 / Math.PI;`
pub(crate) const RAD2DEG: f32 = 180.0 / std::f32::consts::PI;

/// The coordinate system used by projection matrices.
///
/// Re-exported from `three-math` (the single source of truth for math types).
/// Mirrors the upstream numeric constants `WebGLCoordinateSystem = 2000` and
/// `WebGPUCoordinateSystem = 2001` (see `src/constants.js`); the numeric values
/// are not needed at runtime - the enum carries the same information - but
/// they are documented here for parity with the JavaScript source.
///
/// * [`CoordinateSystem::WebGl`] - OpenGL / WebGL-style depth range `[-1, 1]`.
/// * [`CoordinateSystem::WebGpu`] - WebGPU-style depth range `[0, 1]`.
pub use three_math::CoordinateSystem;

/// The kind-specific projection parameters of a [`Camera`].
///
/// This is the frozen contract shape (CONTRACTS.md section 3.5). The common camera
/// state (`zoom`, `near`, `far`, `view`, matrices) lives on [`Camera`] itself;
/// only the parameters that differ per camera type live here.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CameraKind {
    /// Perspective projection: vertical field of view in degrees + aspect ratio.
    Perspective {
        /// Vertical field of view, in degrees (upstream default `50`).
        fov: f32,
        /// Aspect ratio, usually canvas width / height (upstream default `1`).
        aspect: f32,
    },
    /// Orthographic projection: frustum window boundaries.
    Orthographic {
        /// Left plane of the frustum (upstream default `-1`).
        left: f32,
        /// Right plane of the frustum (upstream default `1`).
        right: f32,
        /// Top plane of the frustum (upstream default `1`).
        top: f32,
        /// Bottom plane of the frustum (upstream default `-1`).
        bottom: f32,
    },
    /// Array camera: renders a scene once per sub-camera (VR / multiview).
    Array,
    /// Cube camera: renders six faces into a cube texture.
    Cube {
        /// The cube texture the six faces are rendered into, if any.
        texture: Option<TextureHandle>,
    },
}

/// A packed view-offset specification (upstream `camera.view` object).
///
/// Upstream stores `{ enabled, fullWidth, fullHeight, offsetX, offsetY, width,
/// height }` on `camera.view` and uses it in `updateProjectionMatrix()` to
/// render a sub-region of a larger frustum (multi-monitor / multi-window
/// setups). Because the frozen contract types [`Camera::view`] as
/// `Option<Matrix4>`, the specification is packed losslessly into the matrix
/// elements:
///
/// | elements | meaning |
/// | --- | --- |
/// | `[0]` | `full_width` |
/// | `[1]` | `full_height` |
/// | `[2]` | `offset_x` |
/// | `[3]` | `offset_y` |
/// | `[4]` | `width` |
/// | `[5]` | `height` |
/// | `[6]` | `enabled` (`1.0` / `0.0`) |
/// | `[7..16]` | `0.0` (packing marker) |
///
/// The packed matrix is **not** a transform; use [`ViewOffset::from_matrix`]
/// to unpack it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewOffset {
    /// Whether the offset is active. `clearViewOffset()` sets this to `false`
    /// without clearing the other fields (upstream quirk).
    pub enabled: bool,
    /// Full width of the multi-view setup.
    pub full_width: f32,
    /// Full height of the multi-view setup.
    pub full_height: f32,
    /// Horizontal offset of the sub-camera.
    pub offset_x: f32,
    /// Vertical offset of the sub-camera.
    pub offset_y: f32,
    /// Width of the sub-camera.
    pub width: f32,
    /// Height of the sub-camera.
    pub height: f32,
}

impl Default for ViewOffset {
    /// Returns the upstream initial view object: `enabled: false`,
    /// `fullWidth: 1`, `fullHeight: 1`, `offsetX: 0`, `offsetY: 0`,
    /// `width: 1`, `height: 1`.
    fn default() -> Self {
        Self {
            enabled: false,
            full_width: 1.0,
            full_height: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }
}

impl ViewOffset {
    /// Creates a view offset from raw components.
    #[must_use]
    pub const fn new(
        enabled: bool,
        full_width: f32,
        full_height: f32,
        offset_x: f32,
        offset_y: f32,
        width: f32,
        height: f32,
    ) -> Self {
        Self {
            enabled,
            full_width,
            full_height,
            offset_x,
            offset_y,
            width,
            height,
        }
    }

    /// Packs this specification into a [`Matrix4`] for storage on
    /// [`Camera::view`]. See the struct documentation for the layout.
    #[must_use]
    pub fn to_matrix(&self) -> Matrix4 {
        let mut matrix = Matrix4::identity();
        matrix.elements = [
            self.full_width,
            self.full_height,
            self.offset_x,
            self.offset_y,
            self.width,
            self.height,
            if self.enabled { 1.0 } else { 0.0 },
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        matrix
    }

    /// Unpacks a specification packed by [`ViewOffset::to_matrix`].
    ///
    /// Returns `None` when the matrix does not match the packed layout
    /// (elements `[7..16]` must all be zero), e.g. when the matrix is a real
    /// transform.
    #[must_use]
    pub fn from_matrix(matrix: &Matrix4) -> Option<Self> {
        let e = &matrix.elements;
        if e[7] != 0.0
            || e[8] != 0.0
            || e[9] != 0.0
            || e[10] != 0.0
            || e[11] != 0.0
            || e[12] != 0.0
            || e[13] != 0.0
            || e[14] != 0.0
            || e[15] != 0.0
        {
            return None;
        }
        Some(Self {
            enabled: e[6] != 0.0,
            full_width: e[0],
            full_height: e[1],
            offset_x: e[2],
            offset_y: e[3],
            width: e[4],
            height: e[5],
        })
    }
}

/// Base camera record stored in `World::cameras: Arena<Camera>`.
///
/// Port of Three.js `Camera` (which extends `Object3D`). The transform lives
/// on the linked [`Object3D`](crate::Object3D) entry; this record holds the
/// projection state. Field defaults match the upstream constructor:
///
/// | field | default |
/// | --- | --- |
/// | `kind` | [`CameraKind::Perspective`] with `fov: 50`, `aspect: 1` |
/// | `zoom` | `1` |
/// | `near` | `0.1` |
/// | `far` | `2000` |
/// | `view` | `None` |
/// | matrices | identity |
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// The kind-specific projection parameters.
    pub kind: CameraKind,
    /// The zoom factor of the camera. Default `1`.
    pub zoom: f32,
    /// The camera's near plane. Default `0.1`.
    pub near: f32,
    /// The camera's far plane. Default `2000`.
    pub far: f32,
    /// Packed view-offset specification (see [`ViewOffset`]), or `None`.
    pub view: Option<Matrix4>,
    /// The camera's projection matrix.
    pub projection_matrix: Matrix4,
    /// The inverse of the camera's projection matrix.
    pub projection_matrix_inverse: Matrix4,
    /// The inverse of the camera's world matrix (the view matrix).
    pub matrix_world_inverse: Matrix4,
}

impl Default for Camera {
    /// Returns [`Camera::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Camera {
    /// Constructs a new camera with the upstream defaults: perspective kind
    /// (`fov: 50`, `aspect: 1`), `zoom: 1`, `near: 0.1`, `far: 2000`, no view
    /// offset and identity matrices.
    #[must_use]
    pub fn new() -> Self {
        Self {
            kind: CameraKind::Perspective {
                fov: 50.0,
                aspect: 1.0,
            },
            zoom: 1.0,
            near: 0.1,
            far: 2000.0,
            view: None,
            projection_matrix: Matrix4::identity(),
            projection_matrix_inverse: Matrix4::identity(),
            matrix_world_inverse: Matrix4::identity(),
        }
    }

    /// Constructs a new camera with the given kind and upstream defaults for
    /// everything else.
    #[must_use]
    pub fn new_with_kind(kind: CameraKind) -> Self {
        let mut camera = Self::new();
        camera.kind = kind;
        camera
    }

    /// Returns `true` when [`CameraKind::Perspective`] (type-test parity with
    /// upstream `isPerspectiveCamera`).
    #[must_use]
    #[inline]
    pub fn is_perspective(&self) -> bool {
        matches!(self.kind, CameraKind::Perspective { .. })
    }

    /// Returns `true` when [`CameraKind::Orthographic`] (type-test parity with
    /// upstream `isOrthographicCamera`).
    #[must_use]
    #[inline]
    pub fn is_orthographic(&self) -> bool {
        matches!(self.kind, CameraKind::Orthographic { .. })
    }

    /// Returns `true` when [`CameraKind::Array`] (type-test parity with
    /// upstream `isArrayCamera`).
    #[must_use]
    #[inline]
    pub fn is_array(&self) -> bool {
        matches!(self.kind, CameraKind::Array)
    }

    /// Returns `true` when [`CameraKind::Cube`].
    #[must_use]
    #[inline]
    pub fn is_cube(&self) -> bool {
        matches!(self.kind, CameraKind::Cube { .. })
    }

    /// Returns the vertical field of view in degrees for perspective cameras,
    /// or `None` for other kinds.
    #[must_use]
    #[inline]
    pub fn fov(&self) -> Option<f32> {
        match self.kind {
            CameraKind::Perspective { fov, .. } => Some(fov),
            _ => None,
        }
    }

    /// Returns the aspect ratio for perspective cameras, or `None`.
    #[must_use]
    #[inline]
    pub fn aspect(&self) -> Option<f32> {
        match self.kind {
            CameraKind::Perspective { aspect, .. } => Some(aspect),
            _ => None,
        }
    }

    /// Returns `(left, right, top, bottom)` for orthographic cameras, or
    /// `None`.
    #[must_use]
    #[inline]
    pub fn ortho_bounds(&self) -> Option<(f32, f32, f32, f32)> {
        match self.kind {
            CameraKind::Orthographic {
                left,
                right,
                top,
                bottom,
            } => Some((left, right, top, bottom)),
            _ => None,
        }
    }

    /// Returns the cube texture for cube cameras, or `None`.
    #[must_use]
    #[inline]
    pub fn cube_texture(&self) -> Option<TextureHandle> {
        match self.kind {
            CameraKind::Cube { texture } => texture,
            _ => None,
        }
    }

    /// Recomputes [`Camera::projection_matrix`] and
    /// [`Camera::projection_matrix_inverse`] from the current
    /// kind/zoom/near/far/view state.
    ///
    /// This is the arena-level convenience used after loading or mutating a
    /// camera in place. It mirrors the upstream `updateProjectionMatrix()`
    /// math with the defaults that are not stored on [`Camera`]:
    ///
    /// * perspective / array: `filmGauge = 35`, `filmOffset = 0`,
    ///   `coordinateSystem = WebGl`, `reversedDepth = false` (array cameras
    ///   use the upstream inherited defaults `fov = 50`, `aspect = 1`);
    /// * orthographic: `coordinateSystem = WebGl`, `reversedDepth = false`;
    /// * cube: cube cameras have no single projection matrix - the six face
    ///   cameras carry their own - so both matrices are reset to identity.
    ///
    /// For full control (film gauge, film offset, coordinate system, reversed
    /// depth) use [`PerspectiveCamera`](crate::PerspectiveCamera) /
    /// [`OrthographicCamera`](crate::OrthographicCamera) and `sync_to`.
    pub fn update_projection_matrix(&mut self) {
        let view = self.view.as_ref().and_then(ViewOffset::from_matrix);
        match self.kind {
            CameraKind::Perspective { fov, aspect } => {
                // Upstream `setViewOffset()` sets `aspect = fullWidth /
                // fullHeight`; an enabled view offset therefore owns the
                // effective aspect (the packed specification is self
                // consistent even when the kind's aspect is stale).
                let aspect = match view {
                    Some(view) if view.enabled => view.full_width / view.full_height,
                    _ => aspect,
                };
                let (projection, inverse) = perspective_projection(
                    fov,
                    aspect,
                    self.zoom,
                    self.near,
                    self.far,
                    view.as_ref(),
                    35.0,
                    0.0,
                    CoordinateSystem::WebGl,
                    false,
                );
                self.projection_matrix = projection;
                self.projection_matrix_inverse = inverse;
            }
            CameraKind::Orthographic {
                left,
                right,
                top,
                bottom,
            } => {
                let (projection, inverse) = orthographic_projection(
                    left,
                    right,
                    top,
                    bottom,
                    self.zoom,
                    self.near,
                    self.far,
                    view.as_ref(),
                    CoordinateSystem::WebGl,
                    false,
                );
                self.projection_matrix = projection;
                self.projection_matrix_inverse = inverse;
            }
            CameraKind::Array => {
                // ArrayCamera extends PerspectiveCamera upstream; its own
                // projection uses the inherited defaults fov = 50, aspect = 1
                // (an enabled view offset owns the effective aspect, exactly
                // like the perspective branch above).
                let aspect = match view {
                    Some(view) if view.enabled => view.full_width / view.full_height,
                    _ => 1.0,
                };
                let (projection, inverse) = perspective_projection(
                    50.0,
                    aspect,
                    self.zoom,
                    self.near,
                    self.far,
                    view.as_ref(),
                    35.0,
                    0.0,
                    CoordinateSystem::WebGl,
                    false,
                );
                self.projection_matrix = projection;
                self.projection_matrix_inverse = inverse;
            }
            CameraKind::Cube { .. } => {
                // A cube camera renders six faces; it has no single projection.
                self.projection_matrix = Matrix4::identity();
                self.projection_matrix_inverse = Matrix4::identity();
            }
        }
    }

    /// Recomputes [`Camera::matrix_world_inverse`] from `matrix_world`.
    ///
    /// Port of upstream `Camera.updateMatrixWorld()` / `updateWorldMatrix()`:
    /// the scale is **excluded** from the view matrix to be glTF-conform. When
    /// the world matrix carries a non-unit scale, the inverse is computed from
    /// the position + rotation part only. A singular `matrix_world` yields the
    /// zero matrix (upstream `Matrix4.invert()` behaviour).
    #[allow(clippy::float_cmp)] // upstream parity: `_scale.x === 1` exact check
    pub fn update_matrix_world_inverse(&mut self, matrix_world: &Matrix4) {
        let scale = matrix_scale(matrix_world);
        if scale.x == 1.0 && scale.y == 1.0 && scale.z == 1.0 {
            self.matrix_world_inverse = invert_matrix4(matrix_world);
        } else {
            let position = matrix_position(matrix_world);
            let normalized = normalized_rotation_matrix(matrix_world);
            let quaternion = quaternion_from_rotation_matrix(&normalized);
            let rotation_only = compose_matrix4(&position, &quaternion, &Vector3::ONE);
            self.matrix_world_inverse = invert_matrix4(&rotation_only);
        }
    }

    /// Returns the camera's look direction in world space: the **negated Z
    /// axis** of `matrix_world`, normalized.
    ///
    /// Port of upstream `Camera.getWorldDirection()` (which negates
    /// `Object3D.getWorldDirection()`): cameras look down their local `-Z`.
    /// A degenerate (zero) world matrix yields the zero vector, matching
    /// upstream `Vector3.normalize()` (`length || 1`).
    #[must_use]
    #[inline]
    pub fn get_world_direction(&self, matrix_world: &Matrix4) -> Vector3 {
        let e = &matrix_world.elements;
        let z = Vector3::new(e[8], e[9], e[10]);
        let normalized = vec3_normalize(&z);
        Vector3::new(-normalized.x, -normalized.y, -normalized.z)
    }

    /// Returns the camera's world position (the translation column of
    /// `matrix_world`).
    ///
    /// Port of upstream `Object3D.getWorldPosition()` as inherited by
    /// `Camera`.
    #[must_use]
    #[inline]
    pub fn get_world_position(&self, matrix_world: &Matrix4) -> Vector3 {
        matrix_position(matrix_world)
    }

    /// Copies every field from `source` (upstream `Camera.copy()`).
    pub fn copy_from(&mut self, source: &Camera) {
        self.kind = source.kind;
        self.zoom = source.zoom;
        self.near = source.near;
        self.far = source.far;
        self.view = source.view;
        self.projection_matrix = source.projection_matrix;
        self.projection_matrix_inverse = source.projection_matrix_inverse;
        self.matrix_world_inverse = source.matrix_world_inverse;
    }
}

/// Stereoscopic camera: two off-axis perspective cameras sharing one eye
/// separation.
///
/// Port of Three.js `StereoCamera` (which is *not* an `Object3D` upstream
/// either - it is a standalone helper). Used for 3D anaglyph / parallax
/// barrier effects. `update()` derives the left/right projection matrices from
/// a main [`PerspectiveCamera`] using the off-axis stereoscopic projection
/// described in <http://paulbourke.net/stereographics/stereorender/>.
///
/// Upstream quirk (preserved deliberately): `update()` copies the computed
/// projection into `cameraL.projectionMatrix` / `cameraR.projectionMatrix` but
/// does **not** refresh their `projectionMatrixInverse`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StereoCamera {
    /// The aspect multiplier applied to the main camera's aspect. Default `1`.
    pub aspect: f32,
    /// Eye separation: distance between the left and right camera. Default
    /// `0.064`.
    pub eye_sep: f32,
    /// The left-eye camera. Layer `1` is enabled in addition to layer `0`.
    pub camera_l: PerspectiveCamera,
    /// The right-eye camera. Layer `2` is enabled in addition to layer `0`.
    pub camera_r: PerspectiveCamera,
    /// Update cache mirroring upstream `_cache` (all `None` until the first
    /// `update()`).
    cache: StereoCache,
}

/// Cached stereo parameters; `None` means "never computed" (upstream uses
/// `null`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StereoCache {
    focus: Option<f32>,
    fov: Option<f32>,
    aspect: Option<f32>,
    near: Option<f32>,
    far: Option<f32>,
    zoom: Option<f32>,
    eye_sep: Option<f32>,
}

impl Default for StereoCamera {
    /// Returns [`StereoCamera::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl StereoCamera {
    /// Constructs a new stereo camera with the upstream defaults: `aspect = 1`,
    /// `eyeSep = 0.064`, and two default [`PerspectiveCamera`]s whose layers
    /// enable `1` (left) / `2` (right) respectively.
    #[must_use]
    pub fn new() -> Self {
        let mut camera_l = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera_l.layers.enable(1);
        let mut camera_r = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        camera_r.layers.enable(2);
        Self {
            aspect: 1.0,
            eye_sep: 0.064,
            camera_l,
            camera_r,
            cache: StereoCache::default(),
        }
    }

    /// Updates the stereo camera from a main perspective camera.
    ///
    /// The left/right projection matrices are recomputed only when one of
    /// `focus`, `fov`, `aspect * self.aspect`, `near`, `far`, `zoom` or
    /// `eye_sep` changed (upstream `_cache` optimisation). The eye matrices are
    /// refreshed on **every** call: `cameraL.matrix = camera.matrixWorld *
    /// eyeLeft` with `eyeLeft` translating by `-eyeSep / 2` (and mirrored for
    /// the right eye).
    pub fn update(&mut self, camera: &PerspectiveCamera) {
        let eye_sep_half = self.eye_sep / 2.0;
        let mut eye_left = Matrix4::identity();
        eye_left.elements[12] = -eye_sep_half;
        let mut eye_right = Matrix4::identity();
        eye_right.elements[12] = eye_sep_half;

        let needs_update = self.cache.focus != Some(camera.focus)
            || self.cache.fov != Some(camera.fov)
            || self.cache.aspect != Some(camera.aspect * self.aspect)
            || self.cache.near != Some(camera.near)
            || self.cache.far != Some(camera.far)
            || self.cache.zoom != Some(camera.zoom)
            || self.cache.eye_sep != Some(self.eye_sep);

        if needs_update {
            self.cache.focus = Some(camera.focus);
            self.cache.fov = Some(camera.fov);
            self.cache.aspect = Some(camera.aspect * self.aspect);
            self.cache.near = Some(camera.near);
            self.cache.far = Some(camera.far);
            self.cache.zoom = Some(camera.zoom);
            self.cache.eye_sep = Some(self.eye_sep);

            // Off-axis stereoscopic effect based on
            // http://paulbourke.net/stereographics/stereorender/
            let mut projection = camera.projection_matrix;
            let eye_sep_on_projection = eye_sep_half * camera.near / camera.focus;
            let ymax = (camera.near * (DEG2RAD * camera.fov * 0.5).tan()) / camera.zoom;
            let aspect = camera.aspect * self.aspect;

            // Left eye.
            let xmin = -ymax * aspect + eye_sep_on_projection;
            let xmax = ymax * aspect + eye_sep_on_projection;
            projection.elements[0] = 2.0 * camera.near / (xmax - xmin);
            projection.elements[8] = (xmax + xmin) / (xmax - xmin);
            self.camera_l.projection_matrix = projection;

            // Right eye.
            let xmin = -ymax * aspect - eye_sep_on_projection;
            let xmax = ymax * aspect - eye_sep_on_projection;
            projection.elements[0] = 2.0 * camera.near / (xmax - xmin);
            projection.elements[8] = (xmax + xmin) / (xmax - xmin);
            self.camera_r.projection_matrix = projection;
        }

        // The eye cameras are parentless in upstream usage, so their world
        // matrix equals the local matrix computed here.
        self.camera_l.matrix = multiply_matrices4(&camera.matrix_world, &eye_left);
        self.camera_r.matrix = multiply_matrices4(&camera.matrix_world, &eye_right);
        self.camera_l.matrix_world = self.camera_l.matrix;
        self.camera_r.matrix_world = self.camera_r.matrix;
    }
}

/// Computes a full perspective projection matrix and its inverse.
///
/// This is the complete upstream `Matrix4.makePerspective()` including the
/// `coordinateSystem` and `reversedDepth` branches (the frozen contract's
/// `Matrix4::make_perspective` only covers the default WebGL / non-reversed
/// case). All element assignments mirror the JavaScript source exactly.
///
/// Returns `(projection, projection_inverse)`. A singular matrix (e.g.
/// `far == near`) inverts to the zero matrix, matching upstream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn perspective_projection(
    fov: f32,
    aspect: f32,
    zoom: f32,
    near: f32,
    far: f32,
    view: Option<&ViewOffset>,
    film_gauge: f32,
    film_offset: f32,
    coordinate_system: CoordinateSystem,
    reversed_depth: bool,
) -> (Matrix4, Matrix4) {
    let mut top = near * (DEG2RAD * 0.5 * fov).tan() / zoom;
    let mut height = 2.0 * top;
    let mut width = aspect * height;
    let mut left = -0.5 * width;

    if let Some(view) = view.filter(|view| view.enabled) {
        let full_width = view.full_width;
        let full_height = view.full_height;
        left += view.offset_x * width / full_width;
        top -= view.offset_y * height / full_height;
        width *= view.width / full_width;
        height *= view.height / full_height;
    }

    let skew = film_offset;
    if skew != 0.0 {
        left += near * skew / film_width(film_gauge, aspect);
    }

    let projection = make_perspective_matrix(
        left,
        left + width,
        top,
        top - height,
        near,
        far,
        coordinate_system,
        reversed_depth,
    );
    let inverse = invert_matrix4(&projection);
    (projection, inverse)
}

/// Computes a full orthographic projection matrix and its inverse.
///
/// Complete upstream `Matrix4.makeOrthographic()` including the
/// `coordinateSystem` and `reversedDepth` branches, plus the view-offset
/// windowing from upstream `OrthographicCamera.updateProjectionMatrix()`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::manual_midpoint)] // upstream parity: (right + left) / 2
pub(crate) fn orthographic_projection(
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    zoom: f32,
    near: f32,
    far: f32,
    view: Option<&ViewOffset>,
    coordinate_system: CoordinateSystem,
    reversed_depth: bool,
) -> (Matrix4, Matrix4) {
    let dx = (right - left) / (2.0 * zoom);
    let dy = (top - bottom) / (2.0 * zoom);
    let cx = (right + left) / 2.0;
    let cy = (top + bottom) / 2.0;

    let mut l = cx - dx;
    let mut r = cx + dx;
    let mut t = cy + dy;
    let mut b = cy - dy;

    if let Some(view) = view.filter(|view| view.enabled) {
        let scale_w = (right - left) / view.full_width / zoom;
        let scale_h = (top - bottom) / view.full_height / zoom;
        l += scale_w * view.offset_x;
        r = l + scale_w * view.width;
        t -= scale_h * view.offset_y;
        b = t - scale_h * view.height;
    }

    let projection =
        make_orthographic_matrix(l, r, t, b, near, far, coordinate_system, reversed_depth);
    let inverse = invert_matrix4(&projection);
    (projection, inverse)
}

/// Builds a perspective projection matrix (upstream `Matrix4.makePerspective`).
///
/// Delegates to [`Matrix4::make_perspective_with`] (the canonical three-math
/// implementation, including the `coordinateSystem` and `reversedDepth`
/// branches). Element layout (column-major, Three.js order):
/// `[x, 0, 0, 0, 0, y, 0, 0, a, b, c, -1, 0, 0, d, 0]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_perspective_matrix(
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    near: f32,
    far: f32,
    coordinate_system: CoordinateSystem,
    reversed_depth: bool,
) -> Matrix4 {
    Matrix4::make_perspective_with(
        left,
        right,
        top,
        bottom,
        near,
        far,
        coordinate_system,
        reversed_depth,
    )
}

/// Builds an orthographic projection matrix (upstream `Matrix4.makeOrthographic`).
///
/// Delegates to [`Matrix4::make_orthographic_with`] (the canonical three-math
/// implementation, including the `coordinateSystem` and `reversedDepth`
/// branches). Element layout (column-major, Three.js order):
/// `[x, 0, 0, 0, 0, y, 0, 0, 0, 0, c, 0, a, b, d, 1]` - note the `a`/`b`
/// offsets live in the translation column (`elements[12]`/`[13]`), not in
/// `elements[8]`/`[9]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_orthographic_matrix(
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    near: f32,
    far: f32,
    coordinate_system: CoordinateSystem,
    reversed_depth: bool,
) -> Matrix4 {
    Matrix4::make_orthographic_with(
        left,
        right,
        top,
        bottom,
        near,
        far,
        coordinate_system,
        reversed_depth,
    )
}

/// Inverts a 4x4 matrix (upstream `Matrix4.invert()`, gl-matrix algorithm).
///
/// Returns the **zero matrix** when the determinant is zero (upstream
/// behaviour).
#[must_use]
pub(crate) fn invert_matrix4(matrix: &Matrix4) -> Matrix4 {
    let te = &matrix.elements;
    let n11 = te[0];
    let n21 = te[1];
    let n31 = te[2];
    let n41 = te[3];
    let n12 = te[4];
    let n22 = te[5];
    let n32 = te[6];
    let n42 = te[7];
    let n13 = te[8];
    let n23 = te[9];
    let n33 = te[10];
    let n43 = te[11];
    let n14 = te[12];
    let n24 = te[13];
    let n34 = te[14];
    let n44 = te[15];

    let t1 = n11 * n22 - n21 * n12;
    let t2 = n11 * n32 - n31 * n12;
    let t3 = n11 * n42 - n41 * n12;
    let t4 = n21 * n32 - n31 * n22;
    let t5 = n21 * n42 - n41 * n22;
    let t6 = n31 * n42 - n41 * n32;
    let t7 = n13 * n24 - n23 * n14;
    let t8 = n13 * n34 - n33 * n14;
    let t9 = n13 * n44 - n43 * n14;
    let t10 = n23 * n34 - n33 * n24;
    let t11 = n23 * n44 - n43 * n24;
    let t12 = n33 * n44 - n43 * n34;

    let det = t1 * t12 - t2 * t11 + t3 * t10 + t4 * t9 - t5 * t8 + t6 * t7;
    if det == 0.0 {
        return zero_matrix4();
    }
    let det_inv = 1.0 / det;

    let mut out = Matrix4::identity();
    out.elements[0] = (n22 * t12 - n32 * t11 + n42 * t10) * det_inv;
    out.elements[1] = (n31 * t11 - n21 * t12 - n41 * t10) * det_inv;
    out.elements[2] = (n24 * t6 - n34 * t5 + n44 * t4) * det_inv;
    out.elements[3] = (n33 * t5 - n23 * t6 - n43 * t4) * det_inv;

    out.elements[4] = (n32 * t9 - n12 * t12 - n42 * t8) * det_inv;
    out.elements[5] = (n11 * t12 - n31 * t9 + n41 * t8) * det_inv;
    out.elements[6] = (n34 * t3 - n14 * t6 - n44 * t2) * det_inv;
    out.elements[7] = (n13 * t6 - n33 * t3 + n43 * t2) * det_inv;

    out.elements[8] = (n12 * t11 - n22 * t9 + n42 * t7) * det_inv;
    out.elements[9] = (n21 * t9 - n11 * t11 - n41 * t7) * det_inv;
    out.elements[10] = (n14 * t5 - n24 * t3 + n44 * t1) * det_inv;
    out.elements[11] = (n23 * t3 - n13 * t5 - n43 * t1) * det_inv;

    out.elements[12] = (n22 * t8 - n12 * t10 - n32 * t7) * det_inv;
    out.elements[13] = (n11 * t10 - n21 * t8 + n31 * t7) * det_inv;
    out.elements[14] = (n24 * t2 - n14 * t4 - n34 * t1) * det_inv;
    out.elements[15] = (n13 * t4 - n23 * t2 + n33 * t1) * det_inv;
    out
}

/// Multiplies two matrices (`a * b`, upstream `Matrix4.multiplyMatrices`).
#[must_use]
pub(crate) fn multiply_matrices4(a: &Matrix4, b: &Matrix4) -> Matrix4 {
    let ae = &a.elements;
    let be = &b.elements;
    let a11 = ae[0];
    let a12 = ae[4];
    let a13 = ae[8];
    let a14 = ae[12];
    let a21 = ae[1];
    let a22 = ae[5];
    let a23 = ae[9];
    let a24 = ae[13];
    let a31 = ae[2];
    let a32 = ae[6];
    let a33 = ae[10];
    let a34 = ae[14];
    let a41 = ae[3];
    let a42 = ae[7];
    let a43 = ae[11];
    let a44 = ae[15];

    let b11 = be[0];
    let b12 = be[4];
    let b13 = be[8];
    let b14 = be[12];
    let b21 = be[1];
    let b22 = be[5];
    let b23 = be[9];
    let b24 = be[13];
    let b31 = be[2];
    let b32 = be[6];
    let b33 = be[10];
    let b34 = be[14];
    let b41 = be[3];
    let b42 = be[7];
    let b43 = be[11];
    let b44 = be[15];

    let mut out = Matrix4::identity();
    out.elements[0] = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
    out.elements[1] = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
    out.elements[2] = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
    out.elements[3] = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;

    out.elements[4] = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
    out.elements[5] = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
    out.elements[6] = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
    out.elements[7] = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;

    out.elements[8] = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
    out.elements[9] = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
    out.elements[10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
    out.elements[11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;

    out.elements[12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;
    out.elements[13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;
    out.elements[14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;
    out.elements[15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
    out
}

/// Composes a local transform matrix (upstream `Matrix4.compose`).
#[must_use]
pub(crate) fn compose_matrix4(
    position: &Vector3,
    quaternion: &Quaternion,
    scale: &Vector3,
) -> Matrix4 {
    let x = quaternion.x;
    let y = quaternion.y;
    let z = quaternion.z;
    let w = quaternion.w;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    let sx = scale.x;
    let sy = scale.y;
    let sz = scale.z;

    let mut out = Matrix4::identity();
    out.elements[0] = (1.0 - (yy + zz)) * sx;
    out.elements[1] = (xy + wz) * sx;
    out.elements[2] = (xz - wy) * sx;
    out.elements[3] = 0.0;

    out.elements[4] = (xy - wz) * sy;
    out.elements[5] = (1.0 - (xx + zz)) * sy;
    out.elements[6] = (yz + wx) * sy;
    out.elements[7] = 0.0;

    out.elements[8] = (xz + wy) * sz;
    out.elements[9] = (yz - wx) * sz;
    out.elements[10] = (1.0 - (xx + yy)) * sz;
    out.elements[11] = 0.0;

    out.elements[12] = position.x;
    out.elements[13] = position.y;
    out.elements[14] = position.z;
    out.elements[15] = 1.0;
    out
}

/// Extracts the translation column of a matrix (upstream
/// `Vector3.setFromMatrixPosition`).
#[must_use]
#[inline]
pub(crate) fn matrix_position(matrix: &Matrix4) -> Vector3 {
    let e = &matrix.elements;
    Vector3::new(e[12], e[13], e[14])
}

/// Extracts the scale of a matrix (upstream `Matrix4.decompose` scale part).
///
/// Column lengths with the negative-determinant sign flip; a singular
/// (affine-determinant-zero) matrix yields `(1, 1, 1)` exactly like upstream
/// `decompose`.
#[must_use]
pub(crate) fn matrix_scale(matrix: &Matrix4) -> Vector3 {
    let e = &matrix.elements;
    let det = determinant_affine(matrix);
    if det == 0.0 {
        return Vector3::ONE;
    }
    let mut sx = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    let sy = (e[4] * e[4] + e[5] * e[5] + e[6] * e[6]).sqrt();
    let sz = (e[8] * e[8] + e[9] * e[9] + e[10] * e[10]).sqrt();
    if det < 0.0 {
        sx = -sx;
    }
    Vector3::new(sx, sy, sz)
}

/// Determinant of the upper-left 3x3 affine part (upstream
/// `Matrix4.determinantAffine`).
#[must_use]
#[inline]
pub(crate) fn determinant_affine(matrix: &Matrix4) -> f32 {
    let te = &matrix.elements;
    let n11 = te[0];
    let n12 = te[4];
    let n13 = te[8];
    let n21 = te[1];
    let n22 = te[5];
    let n23 = te[9];
    let n31 = te[2];
    let n32 = te[6];
    let n33 = te[10];
    n11 * (n22 * n33 - n23 * n32) - n12 * (n21 * n33 - n23 * n31) + n13 * (n21 * n32 - n22 * n31)
}

/// Returns a copy of `matrix` with the three rotation columns divided by the
/// matrix scale (upstream `Matrix4.decompose`'s "scale the rotation part"
/// step).
///
/// [`quaternion_from_rotation_matrix`] assumes a pure rotation; call this
/// first when the matrix may carry a scale. A singular matrix yields `(1,1,1)`
/// scale from [`matrix_scale`] and is returned unchanged.
#[must_use]
pub(crate) fn normalized_rotation_matrix(matrix: &Matrix4) -> Matrix4 {
    let scale = matrix_scale(matrix);
    let inv_sx = 1.0 / scale.x;
    let inv_sy = 1.0 / scale.y;
    let inv_sz = 1.0 / scale.z;
    let mut out = *matrix;
    out.elements[0] *= inv_sx;
    out.elements[1] *= inv_sx;
    out.elements[2] *= inv_sx;
    out.elements[4] *= inv_sy;
    out.elements[5] *= inv_sy;
    out.elements[6] *= inv_sy;
    out.elements[8] *= inv_sz;
    out.elements[9] *= inv_sz;
    out.elements[10] *= inv_sz;
    out
}

/// Extracts a quaternion from the (pure rotation) upper-left 3x3 of a matrix.
///
/// Upstream `Quaternion.setFromRotationMatrix`, operation-for-operation.
#[must_use]
pub(crate) fn quaternion_from_rotation_matrix(matrix: &Matrix4) -> Quaternion {
    let e = &matrix.elements;
    let m11 = e[0];
    let m12 = e[4];
    let m13 = e[8];
    let m21 = e[1];
    let m22 = e[5];
    let m23 = e[9];
    let m31 = e[2];
    let m32 = e[6];
    let m33 = e[10];

    let trace = m11 + m22 + m33;
    let mut q = Quaternion::identity();
    if trace > 0.0 {
        let s = 0.5 / (trace + 1.0).sqrt();
        q.w = 0.25 / s;
        q.x = (m32 - m23) * s;
        q.y = (m13 - m31) * s;
        q.z = (m21 - m12) * s;
    } else if m11 > m22 && m11 > m33 {
        let s = 2.0 * (1.0 + m11 - m22 - m33).sqrt();
        q.w = (m32 - m23) / s;
        q.x = 0.25 * s;
        q.y = (m12 + m21) / s;
        q.z = (m13 + m31) / s;
    } else if m22 > m33 {
        let s = 2.0 * (1.0 + m22 - m11 - m33).sqrt();
        q.w = (m13 - m31) / s;
        q.x = (m12 + m21) / s;
        q.y = 0.25 * s;
        q.z = (m23 + m32) / s;
    } else {
        let s = 2.0 * (1.0 + m33 - m11 - m22).sqrt();
        q.w = (m21 - m12) / s;
        q.x = (m13 + m31) / s;
        q.y = (m23 + m32) / s;
        q.z = 0.25 * s;
    }
    q
}

/// Applies a matrix to a 3D point **with perspective divide** (upstream
/// `Vector3.applyMatrix4`).
#[must_use]
pub(crate) fn apply_matrix4_to_vector3(matrix: &Matrix4, vector: &Vector3) -> Vector3 {
    let e = &matrix.elements;
    let x = vector.x;
    let y = vector.y;
    let z = vector.z;
    let w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
    Vector3::new(
        (e[0] * x + e[4] * y + e[8] * z + e[12]) * w,
        (e[1] * x + e[5] * y + e[9] * z + e[13]) * w,
        (e[2] * x + e[6] * y + e[10] * z + e[14]) * w,
    )
}

/// Normalizes a vector (upstream `Vector3.normalize`: divide by `length || 1`).
#[must_use]
#[inline]
pub(crate) fn vec3_normalize(vector: &Vector3) -> Vector3 {
    let length_sq = vector.x * vector.x + vector.y * vector.y + vector.z * vector.z;
    let length = length_sq.sqrt();
    let inv = if length == 0.0 { 1.0 } else { 1.0 / length };
    Vector3::new(vector.x * inv, vector.y * inv, vector.z * inv)
}

/// Cross product `a x b` (upstream `Vector3.crossVectors`).
#[must_use]
#[inline]
pub(crate) fn vec3_cross(a: &Vector3, b: &Vector3) -> Vector3 {
    Vector3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// Builds a look-at rotation matrix (upstream `Matrix4.lookAt`).
///
/// Only the rotation part is written; translation stays zero. Handles the
/// degenerate `eye == target` and `up parallel to z` cases exactly like
/// upstream (including the `0.0001` nudge).
#[must_use]
#[allow(clippy::float_cmp)] // upstream parity: `Math.abs(up.z) === 1` exact check
pub(crate) fn look_at_matrix4(eye: &Vector3, target: &Vector3, up: &Vector3) -> Matrix4 {
    let mut z = Vector3::new(eye.x - target.x, eye.y - target.y, eye.z - target.z);
    if z.x * z.x + z.y * z.y + z.z * z.z == 0.0 {
        z.z = 1.0;
    }
    z = vec3_normalize(&z);
    let mut x = vec3_cross(up, &z);
    if x.x * x.x + x.y * x.y + x.z * x.z == 0.0 {
        if up.z.abs() == 1.0 {
            z.x += 0.0001;
        } else {
            z.z += 0.0001;
        }
        z = vec3_normalize(&z);
        x = vec3_cross(up, &z);
    }
    x = vec3_normalize(&x);
    let y = vec3_cross(&z, &x);

    let mut out = Matrix4::identity();
    out.elements[0] = x.x;
    out.elements[4] = y.x;
    out.elements[8] = z.x;
    out.elements[1] = x.y;
    out.elements[5] = y.y;
    out.elements[9] = z.y;
    out.elements[2] = x.z;
    out.elements[6] = y.z;
    out.elements[10] = z.z;
    out
}

/// Film width (upstream `PerspectiveCamera.getFilmWidth`):
/// `filmGauge * min(aspect, 1)`.
#[must_use]
#[inline]
pub(crate) fn film_width(film_gauge: f32, aspect: f32) -> f32 {
    film_gauge * aspect.min(1.0)
}

/// Film height (upstream `PerspectiveCamera.getFilmHeight`):
/// `filmGauge / max(aspect, 1)`.
#[must_use]
#[inline]
pub(crate) fn film_height(film_gauge: f32, aspect: f32) -> f32 {
    film_gauge / aspect.max(1.0)
}

/// Returns the all-zero 4x4 matrix.
#[must_use]
#[inline]
pub(crate) fn zero_matrix4() -> Matrix4 {
    let mut matrix = Matrix4::identity();
    matrix.elements = [0.0; 16];
    matrix
}

#[cfg(test)]
mod tests {
    // Hard-coded upstream parity constants are deliberate f64 copies of the
    // JavaScript values; they intentionally exceed f32 precision.
    #![allow(clippy::unreadable_literal, clippy::excessive_precision)]

    use super::*;
    use crate::perspective_camera::PerspectiveCamera;
    use three_math::Vector2;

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

    /// Builds a world matrix: translation(1, 2, 3) * rotationY(90deg).
    fn translated_rotated_world() -> Matrix4 {
        let position = Vector3::new(1.0, 2.0, 3.0);
        let mut quaternion = Quaternion::identity();
        quaternion.y = (std::f32::consts::FRAC_PI_4).sin();
        quaternion.w = (std::f32::consts::FRAC_PI_4).cos();
        let scale = Vector3::ONE;
        compose_matrix4(&position, &quaternion, &scale)
    }

    #[test]
    fn camera_defaults() {
        let camera = Camera::new();
        assert_eq!(camera.zoom, 1.0);
        assert_eq!(camera.near, 0.1);
        assert_eq!(camera.far, 2000.0);
        assert!(camera.view.is_none());
        assert!(camera.is_perspective());
        assert_eq!(camera.fov(), Some(50.0));
        assert_eq!(camera.aspect(), Some(1.0));
        assert_eq!(camera.ortho_bounds(), None);
        assert!(!camera.is_orthographic());
        assert!(!camera.is_array());
        assert!(!camera.is_cube());
        assert_elements(
            &camera.projection_matrix.elements,
            &Matrix4::identity().elements,
        );
        assert_elements(
            &camera.projection_matrix_inverse.elements,
            &Matrix4::identity().elements,
        );
        assert_elements(
            &camera.matrix_world_inverse.elements,
            &Matrix4::identity().elements,
        );
    }

    #[test]
    fn camera_kind_accessors() {
        let ortho = Camera::new_with_kind(CameraKind::Orthographic {
            left: -2.0,
            right: 2.0,
            top: 3.0,
            bottom: -1.0,
        });
        assert!(ortho.is_orthographic());
        assert_eq!(ortho.ortho_bounds(), Some((-2.0, 2.0, 3.0, -1.0)));
        assert_eq!(ortho.fov(), None);

        let array = Camera::new_with_kind(CameraKind::Array);
        assert!(array.is_array());

        let cube = Camera::new_with_kind(CameraKind::Cube { texture: None });
        assert!(cube.is_cube());
        assert_eq!(cube.cube_texture(), None);
    }

    #[test]
    fn camera_get_world_direction() {
        // Identity world matrix: cameras look down -Z.
        let camera = Camera::new();
        let identity = Matrix4::identity();
        let dir = camera.get_world_direction(&identity);
        assert_near(dir.x, 0.0, 1e-6);
        assert_near(dir.y, 0.0, 1e-6);
        assert_near(dir.z, -1.0, 1e-6);

        // Pure translation does not change direction.
        let mut translated = Matrix4::identity();
        translated.elements[12] = 1.0;
        translated.elements[13] = 2.0;
        translated.elements[14] = 3.0;
        let dir = camera.get_world_direction(&translated);
        assert_near(dir.x, 0.0, 1e-6);
        assert_near(dir.y, 0.0, 1e-6);
        assert_near(dir.z, -1.0, 1e-6);

        // rotationY(90deg): the Z axis column is (1, 0, ~0), so direction is -X.
        let world = translated_rotated_world();
        let dir = camera.get_world_direction(&world);
        assert_near(dir.x, -1.0, 1e-5);
        assert_near(dir.y, 0.0, 1e-5);
        assert_near(dir.z, 0.0, 1e-5);

        // Degenerate zero matrix: normalize() divides by (length || 1).
        let zero = zero_matrix4();
        let dir = camera.get_world_direction(&zero);
        assert_near(dir.x, 0.0, 1e-6);
        assert_near(dir.y, 0.0, 1e-6);
        assert_near(dir.z, 0.0, 1e-6);
    }

    #[test]
    fn camera_get_world_position() {
        let camera = Camera::new();
        let mut world = Matrix4::identity();
        world.elements[12] = 1.0;
        world.elements[13] = 2.0;
        world.elements[14] = 3.0;
        let pos = camera.get_world_position(&world);
        assert_near(pos.x, 1.0, 1e-6);
        assert_near(pos.y, 2.0, 1e-6);
        assert_near(pos.z, 3.0, 1e-6);

        // Also correct for a rotated + translated world matrix.
        let world = translated_rotated_world();
        let pos = camera.get_world_position(&world);
        assert_near(pos.x, 1.0, 1e-5);
        assert_near(pos.y, 2.0, 1e-5);
        assert_near(pos.z, 3.0, 1e-5);
    }

    #[test]
    fn camera_matrix_world_inverse() {
        let mut camera = Camera::new();

        // Translation only: inverse is the negated translation.
        let mut world = Matrix4::identity();
        world.elements[12] = 1.0;
        world.elements[13] = 2.0;
        world.elements[14] = 3.0;
        camera.update_matrix_world_inverse(&world);
        let expected = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -2.0, -3.0, 1.0,
        ];
        assert_elements(&camera.matrix_world_inverse.elements, &expected);

        // Translation + rotationY(90deg) + uniform scale 2: the scale must be
        // excluded from the view matrix (glTF conform).
        let mut world = translated_rotated_world();
        world.elements[0] *= 2.0;
        world.elements[1] *= 2.0;
        world.elements[2] *= 2.0;
        world.elements[4] *= 2.0;
        world.elements[5] *= 2.0;
        world.elements[6] *= 2.0;
        world.elements[8] *= 2.0;
        world.elements[9] *= 2.0;
        world.elements[10] *= 2.0;
        camera.update_matrix_world_inverse(&world);
        // The inverse equals the rotation-only inverse of translated_rotated_world.
        let mut reference = Camera::new();
        reference.update_matrix_world_inverse(&translated_rotated_world());
        assert_elements(
            &camera.matrix_world_inverse.elements,
            &reference.matrix_world_inverse.elements,
        );

        // Non-uniform scale is also excluded.
        let mut world = translated_rotated_world();
        world.elements[0] *= 2.0;
        world.elements[1] *= 2.0;
        world.elements[2] *= 2.0;
        world.elements[4] *= 3.0;
        world.elements[5] *= 3.0;
        world.elements[6] *= 3.0;
        world.elements[8] *= 4.0;
        world.elements[9] *= 4.0;
        world.elements[10] *= 4.0;
        camera.update_matrix_world_inverse(&world);
        assert_elements(
            &camera.matrix_world_inverse.elements,
            &reference.matrix_world_inverse.elements,
        );

        // Singular world matrix: decompose() reports unit scale, so the plain
        // invert branch runs and yields the zero matrix.
        let singular = zero_matrix4();
        camera.update_matrix_world_inverse(&singular);
        assert_elements(&camera.matrix_world_inverse.elements, &[0.0; 16]);
    }

    #[test]
    fn camera_projection_matrix_inverse() {
        // Perspective kind: update_projection_matrix fills both matrices and
        // they are exact inverses (M * M^-1 = I).
        let mut camera = Camera::new();
        camera.update_projection_matrix();
        let product =
            multiply_matrices4(&camera.projection_matrix, &camera.projection_matrix_inverse);
        assert_elements(&product.elements, &Matrix4::identity().elements);

        // Orthographic kind.
        let mut camera = Camera::new_with_kind(CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        });
        camera.update_projection_matrix();
        let product =
            multiply_matrices4(&camera.projection_matrix, &camera.projection_matrix_inverse);
        assert_elements(&product.elements, &Matrix4::identity().elements);

        // Array kind uses the inherited perspective defaults (fov 50, aspect 1).
        let mut camera = Camera::new_with_kind(CameraKind::Array);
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
            -1.00010000500025,
            -1.0,
            0.0,
            0.0,
            -0.200010000500025,
            0.0,
        ];
        assert_elements(&camera.projection_matrix.elements, &expected);

        // Cube kind resets to identity (no single projection).
        let mut camera = Camera::new_with_kind(CameraKind::Cube { texture: None });
        camera.update_projection_matrix();
        assert_elements(
            &camera.projection_matrix.elements,
            &Matrix4::identity().elements,
        );
        assert_elements(
            &camera.projection_matrix_inverse.elements,
            &Matrix4::identity().elements,
        );
    }

    #[test]
    fn camera_update_projection_with_view_offset() {
        let mut camera = Camera::new();
        camera.view =
            Some(ViewOffset::new(true, 1920.0, 1080.0, 0.0, 0.0, 640.0, 1080.0).to_matrix());
        camera.update_projection_matrix();
        // Same values as upstream PerspectiveCamera.setViewOffset(1920,1080,0,0,640,1080).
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
    }

    #[test]
    fn camera_copy_from() {
        let mut source = Camera::new();
        source.zoom = 2.0;
        source.near = 0.5;
        source.far = 500.0;
        source.kind = CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        };
        source.view = Some(ViewOffset::default().to_matrix());
        source.update_projection_matrix();

        let mut target = Camera::new();
        target.copy_from(&source);
        assert_eq!(target, source);
    }

    #[test]
    fn view_offset_packing_roundtrip() {
        let offset = ViewOffset::new(true, 1920.0, 1080.0, 640.0, 270.0, 640.0, 540.0);
        let matrix = offset.to_matrix();
        let unpacked =
            ViewOffset::from_matrix(&matrix).expect("packed view offset must round-trip");
        assert_eq!(unpacked, offset);

        // Disabled offsets round-trip too.
        let mut disabled = offset;
        disabled.enabled = false;
        let unpacked = ViewOffset::from_matrix(&disabled.to_matrix()).expect("round-trip");
        assert_eq!(unpacked, disabled);

        // A real transform is not a packed view offset.
        assert!(ViewOffset::from_matrix(&Matrix4::identity()).is_none());

        // Default matches the upstream initial view object.
        let default = ViewOffset::default();
        assert!(!default.enabled);
        assert_eq!(default.full_width, 1.0);
        assert_eq!(default.full_height, 1.0);
        assert_eq!(default.offset_x, 0.0);
        assert_eq!(default.offset_y, 0.0);
        assert_eq!(default.width, 1.0);
        assert_eq!(default.height, 1.0);
    }

    #[test]
    fn view_offset_const_new() {
        const OFFSET: ViewOffset = ViewOffset::new(true, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let offset = OFFSET;
        assert!(offset.enabled);
        assert_eq!(offset.full_width, 2.0);
        assert_eq!(offset.height, 7.0);
    }

    #[test]
    fn stereo_camera_defaults() {
        let stereo = StereoCamera::new();
        assert_eq!(stereo.aspect, 1.0);
        assert_eq!(stereo.eye_sep, 0.064);
        assert_eq!(stereo.camera_l.layers.mask, 0b11);
        assert_eq!(stereo.camera_r.layers.mask, 0b101);
        assert_eq!(stereo.camera_l.fov, 50.0);
        assert_eq!(stereo.camera_r.fov, 50.0);
    }

    #[test]
    fn stereo_camera_update_aspect() {
        // Parity values generated from upstream StereoCamera.js (node).
        let main = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let mut stereo = StereoCamera::new();
        stereo.update(&main);

        // aspect multiplier 1: left eye x = 2.1445069205095586, offset +0.006862422145630606.
        assert_near(
            stereo.camera_l.projection_matrix.elements[0],
            2.1445069205095586,
            1e-6,
        );
        assert_near(
            stereo.camera_l.projection_matrix.elements[8],
            0.006862422145630606,
            1e-6,
        );
        assert_near(
            stereo.camera_r.projection_matrix.elements[0],
            2.1445069205095586,
            1e-6,
        );
        assert_near(
            stereo.camera_r.projection_matrix.elements[8],
            -0.006862422145630606,
            1e-6,
        );

        // aspect multiplier 2: x halves, offset halves.
        stereo.aspect = 2.0;
        stereo.update(&main);
        assert_near(
            stereo.camera_l.projection_matrix.elements[0],
            1.0722534602547793,
            1e-6,
        );
        assert_near(
            stereo.camera_l.projection_matrix.elements[8],
            0.003431211072815303,
            1e-6,
        );
        assert_near(
            stereo.camera_r.projection_matrix.elements[8],
            -0.003431211072815303,
            1e-6,
        );

        // The vertical term is unaffected by the aspect multiplier.
        assert_near(
            stereo.camera_l.projection_matrix.elements[5],
            2.1445069205095586,
            1e-6,
        );
    }

    #[test]
    fn stereo_camera_eye_sep_and_matrices() {
        let main = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let mut stereo = StereoCamera::new();
        stereo.update(&main);

        // Eye matrices translate by +/- eyeSep / 2 = +/- 0.032.
        assert_near(stereo.camera_l.matrix.elements[12], -0.032, 1e-6);
        assert_near(stereo.camera_r.matrix.elements[12], 0.032, 1e-6);
        assert_elements(
            &stereo.camera_l.matrix.elements,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.032, 0.0, 0.0, 1.0,
            ],
        );
        assert_elements(
            &stereo.camera_r.matrix.elements,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.032, 0.0, 0.0, 1.0,
            ],
        );

        // eyeSep = 0.1 -> +/- 0.05 and a larger projection offset.
        stereo.eye_sep = 0.1;
        stereo.update(&main);
        assert_near(stereo.camera_l.matrix.elements[12], -0.05, 1e-6);
        assert_near(stereo.camera_r.matrix.elements[12], 0.05, 1e-6);
        assert_near(
            stereo.camera_l.projection_matrix.elements[8],
            0.010722534602547802,
            1e-6,
        );
    }

    #[test]
    fn stereo_camera_world_matrix_propagation() {
        let mut main = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        main.matrix_world.elements[12] = 5.0;
        main.matrix_world.elements[13] = 6.0;
        main.matrix_world.elements[14] = 7.0;
        let mut stereo = StereoCamera::new();
        stereo.update(&main);
        // L = main.matrixWorld * eyeLeft: translation 5 - 0.032 = 4.968.
        assert_near(stereo.camera_l.matrix.elements[12], 4.968, 1e-5);
        assert_near(stereo.camera_l.matrix.elements[13], 6.0, 1e-6);
        assert_near(stereo.camera_l.matrix.elements[14], 7.0, 1e-6);
        assert_near(stereo.camera_r.matrix.elements[12], 5.032, 1e-5);
        // matrix_world mirrors matrix for parentless stereo cameras.
        assert_eq!(stereo.camera_l.matrix_world, stereo.camera_l.matrix);
        assert_eq!(stereo.camera_r.matrix_world, stereo.camera_r.matrix);
    }

    #[test]
    fn stereo_camera_cache_and_projection_inverse_quirk() {
        let main = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let mut stereo = StereoCamera::new();
        stereo.update(&main);
        let first = stereo.camera_l.projection_matrix;

        // Second update with unchanged parameters: cached projection reused.
        stereo.update(&main);
        assert_eq!(stereo.camera_l.projection_matrix, first);

        // Upstream quirk: projectionMatrixInverse is NOT refreshed by update().
        // It still holds the inverse of the default (construction-time)
        // projection, i.e. elements[0] = tan(25deg) = 0.4663076581549986.
        assert_near(
            stereo.camera_l.projection_matrix_inverse.elements[0],
            0.4663076581549986,
            1e-6,
        );
    }

    #[test]
    fn stereo_camera_fov_change_invalidates_cache() {
        let mut main = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let mut stereo = StereoCamera::new();
        stereo.update(&main);
        main.fov = 60.0;
        main.update_projection_matrix();
        stereo.update(&main);
        // fov 60: ymax = 0.1 * tan(30deg) = 0.05773502691896258
        assert_near(
            stereo.camera_l.projection_matrix.elements[0],
            1.7320508075688774,
            1e-6,
        );
        assert_near(
            stereo.camera_l.projection_matrix.elements[8],
            0.005542562584220422,
            1e-6,
        );
    }

    #[test]
    fn vector2_view_size_parity() {
        // getViewSize/getViewBounds parity values live in perspective_camera's
        // tests; here we just sanity-check the Vector2 import path used there.
        let v = Vector2::new(1.0, 2.0);
        assert_eq!(v.x, 1.0);
        assert_eq!(v.y, 2.0);
    }
}
