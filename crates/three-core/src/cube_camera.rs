//! Cube camera: [`CubeCamera`] and the [`CubeCameraRenderer`] hook.
//!
//! 1:1 port of Three.js r188's
//! [`src/cameras/CubeCamera.js`](https://github.com/mrdoob/three.js/blob/dev/src/cameras/CubeCamera.js).
//!
//! A cube camera is positioned in 3D space to render its surroundings into a
//! cube render target, which can then be used as an environment map for
//! realtime reflections. It owns six perspective face cameras (`+X, -X, +Y,
//! -Y, +Z, -Z`), each with the upstream quirk of a **negative** field of view
//! (`fov = -90`, `aspect = 1`) - negative fov is not an error.
//!
//! # Renderer hook
//!
//! `three-core` keeps the data model only; the actual GPU work happens in
//! `three-wgpu`. [`CubeCamera::update`] drives any renderer that implements
//! the [`CubeCameraRenderer`] trait: it selects each cube face with
//! [`CubeCameraRenderer::set_render_target`] and issues six
//! [`CubeCameraRenderer::render`] calls. The implementer is responsible for
//! the upstream state save/restore around the face renders (XR enabled flag,
//! current render target, `texture.mipmapsAutoUpdate`, `needsPMREMUpdate`).

use crate::camera::{Camera, CoordinateSystem, look_at_matrix4, multiply_matrices4};
use crate::handle::TextureHandle;
use crate::layers::Layers;
use crate::perspective_camera::PerspectiveCamera;
use crate::scene::Scene;
use three_math::{Matrix4, Vector3};

/// Upstream face-camera field of view. Negative fov is not an error.
const CUBE_FACE_FOV: f32 = -90.0;
/// Upstream face-camera aspect ratio.
const CUBE_FACE_ASPECT: f32 = 1.0;
/// Number of cube faces.
const CUBE_FACE_COUNT: usize = 6;

/// Renderer hook used by [`CubeCamera::update`] to render the six cube faces.
///
/// The concrete `three-wgpu` renderer implements this trait; `three-core` only
/// defines the data model and the face iteration order (`+X, -X, +Y, -Y, +Z,
/// -Z`).
pub trait CubeCameraRenderer {
    /// Returns the renderer's active coordinate system. When it differs from
    /// [`CubeCamera::coordinate_system`], the cube camera re-orients its face
    /// cameras (upstream `updateCoordinateSystem()`).
    fn coordinate_system(&self) -> CoordinateSystem;

    /// Selects the render target for the next [`CubeCameraRenderer::render`]
    /// call.
    ///
    /// * `target` - the cube texture to render into.
    /// * `cube_face` - face index `0..=5` in the order `+X, -X, +Y, -Y, +Z,
    ///   -Z`.
    /// * `mipmap_level` - the active mipmap level
    ///   ([`CubeCamera::active_mipmap_level`]).
    fn set_render_target(
        &mut self,
        target: Option<TextureHandle>,
        cube_face: u32,
        mipmap_level: u32,
    );

    /// Renders `scene` from one cube face camera into the current render
    /// target.
    ///
    /// * `camera` - the face camera synced into an arena [`Camera`] record
    ///   (projection matrices, zoom/near/far, view inverse).
    /// * `camera_world` - the face camera's world matrix
    ///   (`cube_camera.matrix_world * face.matrix`).
    fn render(&mut self, scene: &Scene, camera: &Camera, camera_world: &Matrix4);
}

/// A special camera that renders its surroundings into a cube render target.
///
/// ```rust
/// # use three_core::CubeCamera;
/// let cube = CubeCamera::new(1.0, 100_000.0, None);
/// assert_eq!(cube.cameras.len(), 6);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubeCamera {
    /// The cube render target texture the six faces are rendered into.
    pub render_target: Option<TextureHandle>,
    /// The current active coordinate system. `None` until the first
    /// [`CubeCamera::update`] (upstream initial value `null`).
    pub coordinate_system: Option<CoordinateSystem>,
    /// The current active mipmap level. Default `0`.
    pub active_mipmap_level: u32,
    /// The six face cameras in the order `+X, -X, +Y, -Y, +Z, -Z` (upstream
    /// `children`).
    pub cameras: [PerspectiveCamera; CUBE_FACE_COUNT],
    /// World matrix of the cube camera itself. Set it before calling
    /// [`CubeCamera::update`]; upstream calls `updateMatrixWorld()` when the
    /// cube camera is parentless.
    pub matrix_world: Matrix4,
    /// Layer membership (upstream `Object3D.layers`). The face cameras copy
    /// this mask (upstream shares the same `Layers` object).
    pub layers: Layers,
}

impl Default for CubeCamera {
    /// Returns [`CubeCamera::new`] with `near = 0.1`, `far = 2000` and no
    /// render target.
    fn default() -> Self {
        Self::new(0.1, 2000.0, None)
    }
}

impl CubeCamera {
    /// Constructs a new cube camera with six face cameras.
    ///
    /// * `near` - the face cameras' near plane.
    /// * `far` - the face cameras' far plane.
    /// * `render_target` - the cube texture to render into, if any.
    ///
    /// Each face camera is a `PerspectiveCamera` with `fov = -90`,
    /// `aspect = 1` (upstream module-level constants) and the given
    /// near/far.
    #[must_use]
    pub fn new(near: f32, far: f32, render_target: Option<TextureHandle>) -> Self {
        let layers = Layers::new();
        let mut cameras = [
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
            PerspectiveCamera::new(CUBE_FACE_FOV, CUBE_FACE_ASPECT, near, far),
        ];
        for camera in &mut cameras {
            camera.layers = layers;
        }
        Self {
            render_target,
            coordinate_system: None,
            active_mipmap_level: 0,
            cameras,
            matrix_world: Matrix4::identity(),
            layers,
        }
    }

    /// Orients the six face cameras for the active
    /// [`CubeCamera::coordinate_system`].
    ///
    /// Must be called when the coordinate system changes. Upstream throws on
    /// an invalid coordinate system; here `None` is a no-op (the method is
    /// only invoked with `Some` from [`CubeCamera::update`]).
    ///
    /// Face directions (upstream `updateCoordinateSystem()`):
    ///
    /// | face | WebGL | WebGPU |
    /// | --- | --- | --- |
    /// | 0 | `+X` | `-X` |
    /// | 1 | `-X` | `+X` |
    /// | 2 | `+Y` | `+Y` |
    /// | 3 | `-Y` | `-Y` |
    /// | 4 | `+Z` | `+Z` |
    /// | 5 | `-Z` | `-Z` |
    pub fn update_coordinate_system(&mut self) {
        let coordinate_system = match self.coordinate_system {
            Some(coordinate_system) => coordinate_system,
            None => return,
        };

        // (direction, up) per face, in the order +X, -X, +Y, -Y, +Z, -Z.
        let faces: [(Vector3, Vector3); CUBE_FACE_COUNT] = match coordinate_system {
            CoordinateSystem::WebGl => [
                (Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0)),
                (Vector3::new(-1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0)),
                (Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, -1.0)),
                (Vector3::new(0.0, -1.0, 0.0), Vector3::new(0.0, 0.0, 1.0)),
                (Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, 1.0, 0.0)),
                (Vector3::new(0.0, 0.0, -1.0), Vector3::new(0.0, 1.0, 0.0)),
            ],
            CoordinateSystem::WebGpu => [
                (Vector3::new(-1.0, 0.0, 0.0), Vector3::new(0.0, -1.0, 0.0)),
                (Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, -1.0, 0.0)),
                (Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 1.0)),
                (Vector3::new(0.0, -1.0, 0.0), Vector3::new(0.0, 0.0, -1.0)),
                (Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, -1.0, 0.0)),
                (Vector3::new(0.0, 0.0, -1.0), Vector3::new(0.0, -1.0, 0.0)),
            ],
        };

        let origin = Vector3::ZERO;
        for (face_camera, (direction, up)) in self.cameras.iter_mut().zip(faces) {
            // Upstream: face.up.set(...); face.lookAt(direction); then
            // face.updateMatrixWorld(). The face cameras sit at the cube's
            // origin, so the local matrix is the look-at rotation with zero
            // translation; the cube's matrix_world supplies the position.
            face_camera.matrix = look_at_matrix4(&origin, &direction, &up);
            face_camera.matrix_world = face_camera.matrix;
            face_camera.layers = self.layers;
        }
    }

    /// Renders the given scene into the cube render target, one face at a
    /// time.
    ///
    /// Port of upstream `CubeCamera.update(renderer, scene)`:
    ///
    /// 1. When [`CubeCamera::coordinate_system`] differs from the renderer's
    ///    coordinate system, it is updated and
    ///    [`CubeCamera::update_coordinate_system`] re-orients the faces.
    /// 2. For each face `0..=5`: the render target is selected with
    ///    [`CubeCameraRenderer::set_render_target`], the face world matrix is
    ///    computed as `self.matrix_world * face.matrix`, and the scene is
    ///    rendered through [`CubeCameraRenderer::render`].
    ///
    /// The caller must set [`CubeCamera::matrix_world`] first (upstream calls
    /// `updateMatrixWorld()` when the cube camera is parentless). The
    /// implementer restores renderer state (XR, current render target,
    /// mipmap auto-update) around the six face renders.
    pub fn update<R: CubeCameraRenderer>(&mut self, renderer: &mut R, scene: &Scene) {
        let render_target = self.render_target;
        let active_mipmap_level = self.active_mipmap_level;

        let renderer_coordinate_system = renderer.coordinate_system();
        if self.coordinate_system != Some(renderer_coordinate_system) {
            self.coordinate_system = Some(renderer_coordinate_system);
            self.update_coordinate_system();
        }

        for (face, face_camera) in self.cameras.iter_mut().enumerate() {
            renderer.set_render_target(render_target, face as u32, active_mipmap_level);

            // Face world = cube world * face local (the face local matrix is
            // a pure rotation about the cube's position).
            face_camera.matrix_world = multiply_matrices4(&self.matrix_world, &face_camera.matrix);
            face_camera.update_matrix_world_inverse();

            let camera = face_camera.to_camera();
            renderer.render(scene, &camera, &face_camera.matrix_world);
        }
    }
}

#[cfg(test)]
mod tests {
    // Hard-coded upstream parity constants are deliberate f64 copies of the
    // JavaScript values; they intentionally exceed f32 precision.
    #![allow(clippy::unreadable_literal, clippy::excessive_precision)]

    use super::*;
    use crate::camera::{CameraKind, multiply_matrices4};
    use crate::handle::Handle;
    use three_math::{Matrix4, Vector3};

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    /// Mock renderer that records every hook call.
    #[derive(Default)]
    struct MockRenderer {
        coordinate_system: CoordinateSystem,
        face_calls: Vec<(Option<TextureHandle>, u32, u32)>,
        render_calls: Vec<[f32; 16]>,
        render_camera_kinds: Vec<CameraKind>,
    }

    impl CubeCameraRenderer for MockRenderer {
        fn coordinate_system(&self) -> CoordinateSystem {
            self.coordinate_system
        }

        fn set_render_target(
            &mut self,
            target: Option<TextureHandle>,
            cube_face: u32,
            mipmap_level: u32,
        ) {
            self.face_calls.push((target, cube_face, mipmap_level));
        }

        fn render(&mut self, _scene: &Scene, camera: &Camera, camera_world: &Matrix4) {
            self.render_camera_kinds.push(camera.kind);
            self.render_calls.push(camera_world.elements);
        }
    }

    /// Returns the look direction encoded in a face matrix (negated Z column).
    fn face_direction(matrix: &Matrix4) -> Vector3 {
        let e = &matrix.elements;
        let z = Vector3::new(e[8], e[9], e[10]);
        let length = (z.x * z.x + z.y * z.y + z.z * z.z).sqrt();
        Vector3::new(-z.x / length, -z.y / length, -z.z / length)
    }

    #[test]
    fn cube_camera_new() {
        let cube = CubeCamera::new(0.1, 2000.0, None);
        assert_eq!(cube.cameras.len(), CUBE_FACE_COUNT);
        assert_eq!(cube.render_target, None);
        assert_eq!(cube.coordinate_system, None);
        assert_eq!(cube.active_mipmap_level, 0);
        assert_eq!(cube.layers.mask, 0b1);
        for camera in &cube.cameras {
            // Upstream quirk: negative fov is not an error.
            assert_eq!(camera.fov, CUBE_FACE_FOV);
            assert_eq!(camera.aspect, CUBE_FACE_ASPECT);
            assert_eq!(camera.near, 0.1);
            assert_eq!(camera.far, 2000.0);
            assert_eq!(camera.layers.mask, 0b1);
            // fov -90, aspect 1: x = y = -1.
            assert_near(
                camera.projection_matrix.elements[0],
                -1.0000000000000002,
                1e-6,
            );
            assert_near(
                camera.projection_matrix.elements[5],
                -1.0000000000000002,
                1e-6,
            );
        }
    }

    #[test]
    fn cube_camera_new_with_texture() {
        let texture = TextureHandle::from_handle(Handle::NULL);
        let cube = CubeCamera::new(1.0, 100_000.0, Some(texture));
        assert_eq!(cube.render_target, Some(texture));
        for camera in &cube.cameras {
            assert_eq!(camera.near, 1.0);
            assert_eq!(camera.far, 100_000.0);
        }
    }

    #[test]
    fn cube_camera_update() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        let scene = Scene::new();
        let mut renderer = MockRenderer {
            coordinate_system: CoordinateSystem::WebGl,
            ..MockRenderer::default()
        };

        cube.update(&mut renderer, &scene);

        // Six faces, in order 0..=5, mipmap level 0.
        assert_eq!(renderer.face_calls.len(), 6);
        for (face, (target, cube_face, mipmap)) in renderer.face_calls.iter().enumerate() {
            assert_eq!(*target, None);
            assert_eq!(*cube_face, face as u32);
            assert_eq!(*mipmap, 0);
        }
        assert_eq!(renderer.render_calls.len(), 6);
        assert_eq!(renderer.render_camera_kinds.len(), 6);
        for kind in &renderer.render_camera_kinds {
            assert!(
                matches!(kind, CameraKind::Perspective { fov, aspect } if *fov == CUBE_FACE_FOV && *aspect == CUBE_FACE_ASPECT)
            );
        }

        // The coordinate system is latched on the first update.
        assert_eq!(cube.coordinate_system, Some(CoordinateSystem::WebGl));
    }

    #[test]
    fn cube_camera_update_skips_reorientation_when_unchanged() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        let scene = Scene::new();
        let mut renderer = MockRenderer {
            coordinate_system: CoordinateSystem::WebGl,
            ..MockRenderer::default()
        };
        cube.update(&mut renderer, &scene);

        // Corrupt face 0's local matrix; a second update with the same
        // coordinate system must NOT re-orient it.
        cube.cameras[0].matrix = Matrix4::identity();
        let before = cube.cameras[0].matrix;
        cube.update(&mut renderer, &scene);
        assert_eq!(cube.cameras[0].matrix, before);

        // A renderer with a different coordinate system re-orients the faces.
        let mut renderer = MockRenderer {
            coordinate_system: CoordinateSystem::WebGpu,
            ..MockRenderer::default()
        };
        cube.update(&mut renderer, &scene);
        assert_eq!(cube.coordinate_system, Some(CoordinateSystem::WebGpu));
        assert_ne!(cube.cameras[0].matrix, Matrix4::identity());
    }

    #[test]
    fn cube_camera_update_coordinate_system_webgl() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        cube.coordinate_system = Some(CoordinateSystem::WebGl);
        cube.update_coordinate_system();

        let expected = [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, 0.0, -1.0),
        ];
        for (face, direction) in cube.cameras.iter().zip(expected) {
            let actual = face_direction(&face.matrix);
            assert_near(actual.x, direction.x, 1e-5);
            assert_near(actual.y, direction.y, 1e-5);
            assert_near(actual.z, direction.z, 1e-5);
            // Face local matrices are pure rotations about the origin.
            assert_near(face.matrix.elements[12], 0.0, 1e-6);
            assert_near(face.matrix.elements[13], 0.0, 1e-6);
            assert_near(face.matrix.elements[14], 0.0, 1e-6);
        }
    }

    #[test]
    fn cube_camera_update_coordinate_system_webgpu() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        cube.coordinate_system = Some(CoordinateSystem::WebGpu);
        cube.update_coordinate_system();

        let expected = [
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, 0.0, -1.0),
        ];
        for (face, direction) in cube.cameras.iter().zip(expected) {
            let actual = face_direction(&face.matrix);
            assert_near(actual.x, direction.x, 1e-5);
            assert_near(actual.y, direction.y, 1e-5);
            assert_near(actual.z, direction.z, 1e-5);
        }
    }

    #[test]
    fn cube_camera_update_coordinate_system_none_is_noop() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        let identity = Matrix4::identity();
        cube.update_coordinate_system();
        for camera in &cube.cameras {
            assert_eq!(camera.matrix, identity);
        }
    }

    #[test]
    fn cube_camera_matrix_world_propagation() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        cube.matrix_world.elements[12] = 1.0;
        cube.matrix_world.elements[13] = 2.0;
        cube.matrix_world.elements[14] = 3.0;

        let scene = Scene::new();
        let mut renderer = MockRenderer {
            coordinate_system: CoordinateSystem::WebGl,
            ..MockRenderer::default()
        };
        cube.update(&mut renderer, &scene);

        // Every face world matrix carries the cube's translation.
        assert_eq!(renderer.render_calls.len(), 6);
        for world in &renderer.render_calls {
            assert_near(world[12], 1.0, 1e-5);
            assert_near(world[13], 2.0, 1e-5);
            assert_near(world[14], 3.0, 1e-5);
        }

        // The face cameras' matrix_world and matrix_world_inverse are kept
        // in sync by update(). The inverse translation is -R^T * position
        // (face-dependent), so verify the product instead of the raw column.
        for camera in &cube.cameras {
            assert_near(camera.matrix_world.elements[12], 1.0, 1e-5);
            let product = multiply_matrices4(&camera.matrix_world_inverse, &camera.matrix_world);
            for (i, (actual, expected)) in product
                .elements
                .iter()
                .zip(Matrix4::identity().elements)
                .enumerate()
            {
                let eps = 1e-4 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= eps,
                    "face inverse product element[{i}] expected {expected}, got {actual}"
                );
            }
        }
    }

    #[test]
    fn cube_camera_active_mipmap_level_and_target() {
        let texture = TextureHandle::from_handle(Handle::NULL);
        let mut cube = CubeCamera::new(0.1, 2000.0, Some(texture));
        cube.active_mipmap_level = 3;

        let scene = Scene::new();
        let mut renderer = MockRenderer {
            coordinate_system: CoordinateSystem::WebGl,
            ..MockRenderer::default()
        };
        cube.update(&mut renderer, &scene);

        assert_eq!(renderer.face_calls.len(), 6);
        for (target, _, mipmap) in &renderer.face_calls {
            assert_eq!(*target, Some(texture));
            assert_eq!(*mipmap, 3);
        }
    }

    #[test]
    fn cube_camera_layers_propagation() {
        let mut cube = CubeCamera::new(0.1, 2000.0, None);
        cube.layers.enable(1);
        cube.coordinate_system = Some(CoordinateSystem::WebGl);
        cube.update_coordinate_system();
        for camera in &cube.cameras {
            assert_eq!(camera.layers.mask, cube.layers.mask);
        }
    }

    #[test]
    fn cube_camera_default() {
        let cube = CubeCamera::default();
        assert_eq!(cube.render_target, None);
        assert_eq!(cube.coordinate_system, None);
        assert_eq!(cube.active_mipmap_level, 0);
        assert_eq!(cube.cameras[0].near, 0.1);
        assert_eq!(cube.cameras[0].far, 2000.0);
    }
}
