//! `Frustum` — a camera frustum used for visibility culling.
//!
//! 1:1 port of Three.js r188
//! [`Frustum`](https://github.com/mrdoob/three.js/blob/dev/src/math/Frustum.js).
//!
//! The six planes are stored in the order **right, left, top, bottom, far, near**,
//! matching the JavaScript `planes` array.
//!
//! ## Note on `intersects_ray` and `equals`
//!
//! r188's `Frustum` has no `intersectsRay` or `equals` method, and it takes the
//! numeric `WebGLCoordinateSystem` / `WebGPUCoordinateSystem` constants from
//! `three-core`. This port adds `intersects_ray` and `equals` (required by the
//! frozen contract) and reuses [`CoordinateSystem`] from [`Matrix4`] so that
//! `three-math` does not depend on `three-core`.

use bytemuck::{Pod, Zeroable};

use crate::box3::Box3;
use crate::matrix4::{CoordinateSystem, Matrix4};
use crate::plane::Plane;
use crate::ray::Ray;
use crate::sphere::Sphere;
use crate::vector2::Vector2;
use crate::vector3::Vector3;

/// An object that can be culled by a [`Frustum`] without a dependency on
/// `three-core`.
///
/// Implementors provide their local-space bounding sphere and world matrix;
/// `three-core`'s `Object3D` can implement this trait directly.
pub trait FrustumCullable {
    /// The local-space bounding sphere (already computed).
    fn bounding_sphere(&self) -> Sphere;
    /// The world transformation matrix.
    fn matrix_world(&self) -> &Matrix4;
}

/// A sprite that can be culled by a [`Frustum`] without a dependency on
/// `three-core`.
pub trait SpriteCullable {
    /// The sprite center in normalized `[0, 1]` coordinates.
    fn center(&self) -> Vector2;
    /// The world transformation matrix.
    fn matrix_world(&self) -> &Matrix4;
}

/// Frustums are used to determine what is inside the camera's field of view.
/// They help speed up the rendering process - objects which lie outside a camera's
/// frustum can safely be excluded from rendering.
///
/// This class is mainly intended for use internally by a renderer.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Frustum {
    /// This array holds the planes that enclose the frustum, in the order
    /// **right, left, top, bottom, far, near**.
    pub planes: [Plane; 6],
}

impl Default for Frustum {
    /// Six default planes (normal `(1, 0, 0)`, constant `0`), matching
    /// `new Frustum()` in Three.js.
    fn default() -> Self {
        Self {
            planes: [Plane::default(); 6],
        }
    }
}

// SAFETY: `Frustum` is `#[repr(C)]`, `Copy`, and contains only `Pod` fields
// (`[Plane; 6]`) with no padding, so it is safe to view as raw bytes.
#[allow(unsafe_code)]
unsafe impl Zeroable for Frustum {}
// SAFETY: same as above; all fields are `Pod`.
#[allow(unsafe_code)]
unsafe impl Pod for Frustum {}

impl Frustum {
    /// Constructs a new frustum with six default planes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs a frustum from the six planes (right, left, top, bottom, far, near).
    pub fn from_planes(planes: [Plane; 6]) -> Self {
        Self { planes }
    }

    /// Sets the frustum planes by copying the given planes.
    pub fn set(
        &self,
        p0: &Plane,
        p1: &Plane,
        p2: &Plane,
        p3: &Plane,
        p4: &Plane,
        p5: &Plane,
    ) -> Self {
        Self {
            planes: [*p0, *p1, *p2, *p3, *p4, *p5],
        }
    }

    /// Copies the values of the given frustum.
    pub fn copy(&self, frustum: &Frustum) -> Self {
        *frustum
    }

    /// Sets the frustum planes from the given projection matrix (WebGL, normal depth).
    ///
    /// The planes are expressed in the space the matrix maps from, so pass
    /// `camera.projection_matrix * camera.matrix_world_inverse` to get world-space
    /// planes.
    pub fn set_from_projection_matrix(&self, m: &Matrix4) -> Self {
        self.set_from_projection_matrix_with(m, CoordinateSystem::WebGl, false)
    }

    /// Sets the frustum planes from the given projection matrix.
    ///
    /// The planes are expressed in the space the matrix maps from, so pass
    /// `camera.projection_matrix * camera.matrix_world_inverse` to get world-space
    /// planes. `coordinate_system` selects the WebGL vs. WebGPU near-plane
    /// convention and `reversed_depth` selects reversed-Z.
    pub fn set_from_projection_matrix_with(
        &self,
        m: &Matrix4,
        coordinate_system: CoordinateSystem,
        reversed_depth: bool,
    ) -> Self {
        let me = &m.elements;
        let me0 = me[0];
        let me1 = me[1];
        let me2 = me[2];
        let me3 = me[3];
        let me4 = me[4];
        let me5 = me[5];
        let me6 = me[6];
        let me7 = me[7];
        let me8 = me[8];
        let me9 = me[9];
        let me10 = me[10];
        let me11 = me[11];
        let me12 = me[12];
        let me13 = me[13];
        let me14 = me[14];
        let me15 = me[15];

        let p0 = Plane::default()
            .set_components(me3 - me0, me7 - me4, me11 - me8, me15 - me12)
            .normalize();
        let p1 = Plane::default()
            .set_components(me3 + me0, me7 + me4, me11 + me8, me15 + me12)
            .normalize();
        let p2 = Plane::default()
            .set_components(me3 + me1, me7 + me5, me11 + me9, me15 + me13)
            .normalize();
        let p3 = Plane::default()
            .set_components(me3 - me1, me7 - me5, me11 - me9, me15 - me13)
            .normalize();

        let (p4, p5) = if reversed_depth {
            (
                Plane::default()
                    .set_components(me2, me6, me10, me14)
                    .normalize(), // far
                Plane::default()
                    .set_components(me3 - me2, me7 - me6, me11 - me10, me15 - me14)
                    .normalize(), // near
            )
        } else {
            let p4 = Plane::default()
                .set_components(me3 - me2, me7 - me6, me11 - me10, me15 - me14)
                .normalize(); // far
            let p5 = match coordinate_system {
                CoordinateSystem::WebGl => {
                    Plane::default()
                        .set_components(me3 + me2, me7 + me6, me11 + me10, me15 + me14)
                        .normalize() // near
                }
                CoordinateSystem::WebGpu => {
                    Plane::default()
                        .set_components(me2, me6, me10, me14)
                        .normalize() // near
                }
            };
            (p4, p5)
        };

        Self {
            planes: [p0, p1, p2, p3, p4, p5],
        }
    }

    /// Returns `true` if the 3D object's bounding sphere is intersecting this frustum.
    pub fn intersects_object(&self, object: &dyn FrustumCullable) -> bool {
        let local = object.bounding_sphere();
        let world = object.matrix_world();
        let center = apply_matrix4_to_point(&local.center, world);
        let radius = local.radius * max_scale_on_axis(world);
        self.intersects_sphere(&Sphere { center, radius })
    }

    /// Returns `true` if the given sprite is intersecting this frustum.
    pub fn intersects_sprite(&self, sprite: &dyn SpriteCullable) -> bool {
        let center = sprite.center();
        let dx = center.x - 0.5;
        let dy = center.y - 0.5;
        let offset = (dx * dx + dy * dy).sqrt();
        // 0.7071067811865476 == 1 / sqrt(2), the inscribed sphere radius of a sprite.
        let radius = std::f32::consts::FRAC_1_SQRT_2 + offset;
        let world = sprite.matrix_world();
        let world_center = apply_matrix4_to_point(
            &Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            world,
        );
        let world_radius = radius * max_scale_on_axis(world);
        self.intersects_sphere(&Sphere {
            center: world_center,
            radius: world_radius,
        })
    }

    /// Returns `true` if the given bounding sphere is intersecting this frustum.
    ///
    /// This is a fast, conservative test that favors performance over precision. It
    /// can report false positives for spheres that lie outside the frustum but are
    /// not separated by a single frustum plane. It never reports false negatives,
    /// so it is safe for culling.
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        let center = sphere.center;
        let neg_radius = -sphere.radius;

        for plane in &self.planes {
            let distance = plane.distance_to_point(&center);
            if distance < neg_radius {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given bounding box is intersecting this frustum.
    ///
    /// This is a fast, conservative test that favors performance over precision. It
    /// can report false positives for large boxes that lie outside the frustum but
    /// are not separated by a single frustum plane. It never reports false
    /// negatives, so it is safe for culling.
    pub fn intersects_box(&self, aabb: &Box3) -> bool {
        for plane in &self.planes {
            // corner at max distance
            let corner = Vector3 {
                x: if plane.normal.x > 0.0 {
                    aabb.max.x
                } else {
                    aabb.min.x
                },
                y: if plane.normal.y > 0.0 {
                    aabb.max.y
                } else {
                    aabb.min.y
                },
                z: if plane.normal.z > 0.0 {
                    aabb.max.z
                } else {
                    aabb.min.z
                },
            };
            if plane.distance_to_point(&corner) < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given point lies within the frustum.
    pub fn contains_point(&self, point: &Vector3) -> bool {
        for plane in &self.planes {
            if plane.distance_to_point(point) < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given ray intersects this frustum.
    ///
    /// This is a contract addition (r188 has no `Frustum.intersectsRay`). A ray
    /// intersects a convex frustum iff it starts inside it or crosses one of its
    /// faces into the interior.
    pub fn intersects_ray(&self, ray: &Ray) -> bool {
        if self.contains_point(&ray.origin) {
            return true;
        }
        for plane in &self.planes {
            if let Some(point) = ray.intersect_plane(plane) {
                if self.contains_point(&point) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if this frustum is equal to `other` (exact comparison).
    ///
    /// This is a contract addition (r188 has no `Frustum.equals`).
    pub fn equals(&self, other: &Frustum) -> bool {
        self.planes == other.planes
    }
}

/// Transforms a point by a 4x4 matrix, including the perspective divide.
fn apply_matrix4_to_point(v: &Vector3, m: &Matrix4) -> Vector3 {
    let e = &m.elements;
    let x = v.x;
    let y = v.y;
    let z = v.z;
    let w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
    Vector3 {
        x: (e[0] * x + e[4] * y + e[8] * z + e[12]) * w,
        y: (e[1] * x + e[5] * y + e[9] * z + e[13]) * w,
        z: (e[2] * x + e[6] * y + e[10] * z + e[14]) * w,
    }
}

/// The maximum scale on any axis of a 4x4 matrix (`Matrix4.getMaxScaleOnAxis`).
fn max_scale_on_axis(m: &Matrix4) -> f32 {
    let te = &m.elements;
    let scale_x_sq = te[0] * te[0] + te[1] * te[1] + te[2] * te[2];
    let scale_y_sq = te[4] * te[4] + te[5] * te[5] + te[6] * te[6];
    let scale_z_sq = te[8] * te[8] + te[9] * te[9] + te[10] * te[10];
    scale_x_sq.max(scale_y_sq).max(scale_z_sq).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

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

    /// Symmetric orthographic projection (x = y = 1), WebGL, normal depth.
    fn orthographic(near: f32, far: f32) -> Matrix4 {
        let c = -2.0 / (far - near);
        let d = -(far + near) / (far - near);
        Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, d, 1.0,
            ],
        }
    }

    fn frustum_from_perspective() -> Frustum {
        Frustum::default().set_from_projection_matrix(&perspective(0.1, 100.0))
    }

    #[test]
    fn frustum_set_from_projection_matrix() {
        let f = frustum_from_perspective();

        // A point clearly inside the view pyramid (near = 0.1, far = 100).
        assert!(f.contains_point(&v3(0.0, 0.0, -1.0)));
        // Nearer than the near plane.
        assert!(!f.contains_point(&v3(0.0, 0.0, -0.05)));
        // Farther than the far plane.
        assert!(!f.contains_point(&v3(0.0, 0.0, -200.0)));
        // Behind the camera.
        assert!(!f.contains_point(&v3(0.0, 0.0, 1.0)));
        // Far outside the pyramid at z = -1 (half-width is 10 there).
        assert!(!f.contains_point(&v3(100.0, 0.0, -1.0)));
        // Inside but off-axis.
        assert!(f.contains_point(&v3(1.0, 1.0, -10.0)));

        // Plane normals are unit length.
        for plane in &f.planes {
            let len = (plane.normal.x * plane.normal.x
                + plane.normal.y * plane.normal.y
                + plane.normal.z * plane.normal.z)
                .sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal length {len}");
        }
    }

    #[test]
    fn frustum_set_from_projection_matrix_webgpu_and_reversed() {
        let m = perspective(0.1, 100.0);

        let webgpu =
            Frustum::default().set_from_projection_matrix_with(&m, CoordinateSystem::WebGpu, false);
        assert!(webgpu.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(!webgpu.contains_point(&v3(0.0, 0.0, 1.0)));

        let reversed =
            Frustum::default().set_from_projection_matrix_with(&m, CoordinateSystem::WebGl, true);
        assert!(reversed.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(!reversed.contains_point(&v3(0.0, 0.0, 1.0)));

        let reversed_gpu =
            Frustum::default().set_from_projection_matrix_with(&m, CoordinateSystem::WebGpu, true);
        assert!(reversed_gpu.contains_point(&v3(0.0, 0.0, -1.0)));
    }

    #[test]
    fn frustum_set_from_projection_matrix_orthographic() {
        let m = orthographic(0.1, 100.0);
        let f = Frustum::default().set_from_projection_matrix(&m);
        // Orthographic frustum is a box: x,y in [-1,1], z in [-100,-0.1].
        assert!(f.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(f.contains_point(&v3(0.9, 0.9, -50.0)));
        assert!(!f.contains_point(&v3(2.0, 0.0, -1.0)));
        assert!(!f.contains_point(&v3(0.0, 0.0, -200.0)));
        assert!(!f.contains_point(&v3(0.0, 0.0, 1.0)));
    }

    #[test]
    fn frustum_contains_point() {
        let f = frustum_from_perspective();
        assert!(f.contains_point(&v3(0.0, 0.0, -1.0)));
        assert!(!f.contains_point(&v3(0.0, 0.0, 5.0)));
    }

    #[test]
    fn frustum_intersects_sphere() {
        let f = frustum_from_perspective();
        // Inside.
        let s_in = Sphere {
            center: v3(0.0, 0.0, -1.0),
            radius: 0.5,
        };
        assert!(f.intersects_sphere(&s_in));
        // Far outside.
        let s_out = Sphere {
            center: v3(0.0, 0.0, -200.0),
            radius: 1.0,
        };
        assert!(!f.intersects_sphere(&s_out));
        // Straddling the near plane (conservative test may report true).
        let s_straddle = Sphere {
            center: v3(0.0, 0.0, -0.05),
            radius: 0.5,
        };
        assert!(f.intersects_sphere(&s_straddle));
        // Negative radius sphere is never intersecting.
        let s_neg = Sphere {
            center: v3(0.0, 0.0, -1.0),
            radius: -1.0,
        };
        assert!(!f.intersects_sphere(&s_neg));
    }

    #[test]
    fn frustum_intersects_box() {
        let f = frustum_from_perspective();
        let box_in = Box3 {
            min: v3(-0.5, -0.5, -2.0),
            max: v3(0.5, 0.5, -0.5),
        };
        assert!(f.intersects_box(&box_in));
        let box_out = Box3 {
            min: v3(-0.5, -0.5, -200.0),
            max: v3(0.5, 0.5, -150.0),
        };
        assert!(!f.intersects_box(&box_out));
        // Large box straddling the frustum.
        let box_big = Box3 {
            min: v3(-100.0, -100.0, -100.0),
            max: v3(100.0, 100.0, 100.0),
        };
        assert!(f.intersects_box(&box_big));
    }

    #[test]
    fn frustum_intersects_ray() {
        let f = frustum_from_perspective();
        // Ray starting inside.
        let r_in = Ray::new(v3(0.0, 0.0, -1.0), v3(0.0, 0.0, -1.0));
        assert!(f.intersects_ray(&r_in));
        // Ray from outside crossing into the frustum.
        let r_cross = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert!(f.intersects_ray(&r_cross));
        // Ray pointing away from the frustum.
        let r_away = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, 1.0));
        assert!(!f.intersects_ray(&r_away));
        // Ray far to the side.
        let r_side = Ray::new(v3(1000.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert!(!f.intersects_ray(&r_side));
    }

    #[test]
    fn frustum_equals() {
        let f = frustum_from_perspective();
        let g = f.copy(&f);
        assert!(f.equals(&g));
        assert_eq!(f, g);

        let other = Frustum::default();
        assert!(!f.equals(&other));
    }

    #[test]
    fn frustum_set_copy() {
        let f = frustum_from_perspective();
        let g = f.copy(&f);
        assert!(f.equals(&g));

        let p = Plane::new(v3(0.0, 1.0, 0.0), -1.0);
        let s = Frustum::default().set(&p, &p, &p, &p, &p, &p);
        assert!(s.equals(&Frustum::from_planes([p; 6])));
    }

    /// A minimal cullable object for testing.
    struct TestObject {
        sphere: Sphere,
        world: Matrix4,
    }

    impl FrustumCullable for TestObject {
        fn bounding_sphere(&self) -> Sphere {
            self.sphere
        }
        fn matrix_world(&self) -> &Matrix4 {
            &self.world
        }
    }

    /// A minimal sprite for testing.
    struct TestSprite {
        center: Vector2,
        world: Matrix4,
    }

    impl SpriteCullable for TestSprite {
        fn center(&self) -> Vector2 {
            self.center
        }
        fn matrix_world(&self) -> &Matrix4 {
            &self.world
        }
    }

    #[test]
    fn frustum_intersects_object() {
        let f = frustum_from_perspective();
        let identity = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let obj_in = TestObject {
            sphere: Sphere {
                center: v3(0.0, 0.0, -1.0),
                radius: 0.5,
            },
            world: identity,
        };
        assert!(f.intersects_object(&obj_in));
        let obj_out = TestObject {
            sphere: Sphere {
                center: v3(0.0, 0.0, -200.0),
                radius: 1.0,
            },
            world: identity,
        };
        assert!(!f.intersects_object(&obj_out));

        // Translated world matrix moves the sphere into the frustum.
        let translated = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0,
            ],
        };
        let obj_moved = TestObject {
            sphere: Sphere {
                center: v3(0.0, 0.0, 0.0),
                radius: 0.5,
            },
            world: translated,
        };
        assert!(f.intersects_object(&obj_moved));
    }

    #[test]
    fn frustum_intersects_sprite() {
        let f = frustum_from_perspective();
        let identity = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let sprite_in = TestSprite {
            center: Vector2 { x: 0.5, y: 0.5 },
            world: identity,
        };
        assert!(f.intersects_sprite(&sprite_in));
        let sprite_out = TestSprite {
            center: Vector2 { x: 0.5, y: 0.5 },
            world: Matrix4 {
                elements: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -200.0,
                    1.0,
                ],
            },
        };
        assert!(!f.intersects_sprite(&sprite_out));
    }

    #[test]
    fn frustum_pod_size() {
        assert_eq!(size_of::<Frustum>(), 6 * size_of::<Plane>());
        assert_eq!(align_of::<Frustum>(), 4);
    }
}
