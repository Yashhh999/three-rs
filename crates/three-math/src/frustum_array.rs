//! `FrustumArray` — frustum culling against an array of cameras.
//!
//! 1:1 port of Three.js r188
//! [`FrustumArray`](https://github.com/mrdoob/three.js/blob/dev/src/math/FrustumArray.js).
//!
//! ## Note on representation
//!
//! `FrustumArray` owns a growable pool of [`Frustum`]s, so — unlike the
//! mathematical value types — it is **not** `Copy` / `bytemuck::Pod`. It is a
//! container, not a GPU value type.
//!
//! ## Note on `setFromArrayCamera`
//!
//! r188 takes an `ArrayCamera` from `three-core`. Because `three-math` cannot
//! depend on `three-core`, this port takes a slice of [`ArraySubCamera`]
//! implementors and builds a fresh [`FrustumArray`].

use crate::box3::Box3;
use crate::frustum::{Frustum, FrustumCullable, SpriteCullable};
use crate::matrix4::{CoordinateSystem, Matrix4};
use crate::sphere::Sphere;
use crate::vector3::Vector3;

/// A sub-camera of an array camera, providing the matrices needed for frustum
/// extraction.
///
/// `three-core`'s camera types can implement this trait directly.
pub trait ArraySubCamera {
    /// The camera projection matrix.
    fn projection_matrix(&self) -> &Matrix4;
    /// The inverse of the camera world matrix.
    fn matrix_world_inverse(&self) -> &Matrix4;
    /// The camera coordinate system.
    fn coordinate_system(&self) -> CoordinateSystem;
    /// Whether the camera uses reversed depth.
    fn reversed_depth(&self) -> bool;
}

/// FrustumArray is used to determine if an object is visible in at least one
/// camera from an array of cameras. This is particularly useful for multi-view
/// renderers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrustumArray {
    /// The coordinate system. Note that it is not used by the culling tests: each
    /// frustum uses the coordinate system of its sub-camera.
    pub coordinate_system: CoordinateSystem,
    /// A pool of frustum instances. May hold more entries than are currently in
    /// use; surplus instances are kept for reuse to avoid reallocating when array
    /// cameras of different lengths are rendered.
    frustums: Vec<Frustum>,
    /// The number of frustums in `frustums` that are currently in use.
    count: usize,
}

impl FrustumArray {
    /// Constructs a new, empty frustum array.
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes and caches a frustum for each camera of the given array camera.
    pub fn from_array_camera<C: ArraySubCamera>(cameras: &[C]) -> Self {
        let mut frustums = Vec::with_capacity(cameras.len());
        for camera in cameras {
            let proj_screen =
                multiply_matrices(camera.projection_matrix(), camera.matrix_world_inverse());
            let frustum = Frustum::default().set_from_projection_matrix_with(
                &proj_screen,
                camera.coordinate_system(),
                camera.reversed_depth(),
            );
            frustums.push(frustum);
        }
        Self {
            coordinate_system: CoordinateSystem::WebGl,
            frustums,
            count: cameras.len(),
        }
    }

    /// Computes and caches a frustum for each camera of the given array camera.
    ///
    /// Functional wrapper around [`FrustumArray::from_array_camera`].
    pub fn set_from_array_camera<C: ArraySubCamera>(&self, cameras: &[C]) -> Self {
        Self::from_array_camera(cameras)
    }

    /// Returns the cached frustum for the sub-camera at the given index.
    pub fn get_frustum(&self, index: usize) -> Option<&Frustum> {
        self.frustums.get(index)
    }

    /// The number of active frustums.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if there are no active frustums.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns `true` if the 3D object's bounding sphere is intersecting any cached frustum.
    ///
    /// [`FrustumArray::from_array_camera`] must be called once per render before this method.
    pub fn intersects_object(&self, object: &dyn FrustumCullable) -> bool {
        self.frustums
            .iter()
            .take(self.count)
            .any(|f| f.intersects_object(object))
    }

    /// Returns `true` if the given sprite is intersecting any cached frustum.
    pub fn intersects_sprite(&self, sprite: &dyn SpriteCullable) -> bool {
        self.frustums
            .iter()
            .take(self.count)
            .any(|f| f.intersects_sprite(sprite))
    }

    /// Returns `true` if the given bounding sphere is intersecting any cached frustum.
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        self.frustums
            .iter()
            .take(self.count)
            .any(|f| f.intersects_sphere(sphere))
    }

    /// Returns `true` if the given bounding box is intersecting any cached frustum.
    pub fn intersects_box(&self, aabb: &Box3) -> bool {
        self.frustums
            .iter()
            .take(self.count)
            .any(|f| f.intersects_box(aabb))
    }

    /// Returns `true` if the given point lies within any cached frustum.
    pub fn contains_point(&self, point: &Vector3) -> bool {
        self.frustums
            .iter()
            .take(self.count)
            .any(|f| f.contains_point(point))
    }

    /// Copies the values of the given frustum array.
    pub fn copy(&self, source: &FrustumArray) -> Self {
        source.clone()
    }
}

/// Multiplies two 4x4 matrices (`a * b`), column-major.
///
/// Mirrors `Matrix4.multiplyMatrices` in Three.js r188.
fn multiply_matrices(a: &Matrix4, b: &Matrix4) -> Matrix4 {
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

    Matrix4 {
        elements: [
            a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41,
            a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41,
            a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41,
            a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41,
            a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42,
            a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42,
            a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42,
            a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42,
            a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43,
            a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43,
            a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43,
            a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43,
            a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44,
            a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44,
            a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44,
            a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v3(x: f32, y: f32, z: f32) -> Vector3 {
        Vector3 { x, y, z }
    }

    /// Symmetric perspective projection (x = y = 1), WebGL, normal depth.
    fn perspective(near: f32, far: f32) -> Matrix4 {
        let c = -(far + near) / (far - near);
        let d = -2.0 * far * near / (far - near);
        Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, c, -1.0, 0.0, 0.0, d, 0.0,
            ],
        }
    }

    fn identity() -> Matrix4 {
        Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    struct TestCamera {
        proj: Matrix4,
        inv: Matrix4,
        cs: CoordinateSystem,
        rd: bool,
    }

    impl ArraySubCamera for TestCamera {
        fn projection_matrix(&self) -> &Matrix4 {
            &self.proj
        }
        fn matrix_world_inverse(&self) -> &Matrix4 {
            &self.inv
        }
        fn coordinate_system(&self) -> CoordinateSystem {
            self.cs
        }
        fn reversed_depth(&self) -> bool {
            self.rd
        }
    }

    fn camera() -> TestCamera {
        TestCamera {
            proj: perspective(0.1, 100.0),
            inv: identity(),
            cs: CoordinateSystem::WebGl,
            rd: false,
        }
    }

    #[test]
    fn frustum_array_set_from_projection_matrix() {
        let cameras = [camera(), camera()];
        let fa = FrustumArray::from_array_camera(&cameras);
        assert_eq!(fa.len(), 2);
        assert!(!fa.is_empty());
        assert_eq!(fa.coordinate_system, CoordinateSystem::WebGl);

        // Each cached frustum is the perspective frustum.
        let f0 = fa.get_frustum(0).expect("frustum 0");
        let f1 = fa.get_frustum(1).expect("frustum 1");
        assert!(f0.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(f1.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(!f0.contains_point(&v3(0.0, 0.0, 1.0)));

        // Out of range.
        assert!(fa.get_frustum(2).is_none());
    }

    #[test]
    fn frustum_array_set_from_array_camera_method() {
        let cameras = [camera()];
        let fa = FrustumArray::default().set_from_array_camera(&cameras);
        assert_eq!(fa.len(), 1);
        assert!(
            fa.get_frustum(0)
                .unwrap()
                .contains_point(&v3(0.0, 0.0, -1.0))
        );
    }

    #[test]
    fn frustum_array_empty() {
        let fa = FrustumArray::new();
        assert!(fa.is_empty());
        assert_eq!(fa.len(), 0);
        assert!(fa.get_frustum(0).is_none());
        let s = Sphere {
            center: v3(0.0, 0.0, -1.0),
            radius: 0.5,
        };
        assert!(!fa.intersects_sphere(&s));
        assert!(!fa.contains_point(&v3(0.0, 0.0, -1.0)));
    }

    #[test]
    fn frustum_array_copy_clone() {
        let cameras = [camera(), camera(), camera()];
        let fa = FrustumArray::from_array_camera(&cameras);
        let c = fa.copy(&fa);
        assert_eq!(fa, c);
        let cloned = fa.clone();
        assert_eq!(fa, cloned);
        assert_eq!(cloned.len(), 3);
    }

    #[test]
    fn frustum_array_intersects_sphere_any_camera() {
        // Camera 0 looks down -z (identity world inverse); camera 1 is translated
        // so its frustum sits elsewhere. A sphere visible to only one camera is
        // still reported as visible.
        let cam0 = camera();
        // Second camera: projection * world_inverse where world_inverse translates
        // by +z, shifting the frustum away from the origin.
        let world_inv = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 1.0,
            ],
        };
        let cam1 = TestCamera {
            proj: perspective(0.1, 100.0),
            inv: world_inv,
            cs: CoordinateSystem::WebGl,
            rd: false,
        };
        let fa = FrustumArray::from_array_camera(&[cam0, cam1]);

        let s_origin = Sphere {
            center: v3(0.0, 0.0, -1.0),
            radius: 0.5,
        };
        assert!(fa.intersects_sphere(&s_origin));

        let s_far = Sphere {
            center: v3(0.0, 0.0, -200.0),
            radius: 1.0,
        };
        assert!(!fa.intersects_sphere(&s_far));

        let box_in = Box3 {
            min: v3(-0.5, -0.5, -2.0),
            max: v3(0.5, 0.5, -0.5),
        };
        assert!(fa.intersects_box(&box_in));
        assert!(fa.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(!fa.contains_point(&v3(0.0, 0.0, 1.0)));
    }
}
