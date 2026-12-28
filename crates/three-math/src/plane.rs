//! `Plane` — a two-dimensional surface in Hessian normal form.
//!
//! 1:1 port of Three.js r188
//! [`Plane`](https://github.com/mrdoob/three.js/blob/dev/src/math/Plane.js).
//!
//! Every method is functional: it borrows `self` and returns a new value,
//! matching the `Copy` value-type convention of this crate.

use bytemuck::{Pod, Zeroable};

use crate::box3::Box3;
use crate::line3::Line3;
use crate::matrix3::Matrix3;
use crate::matrix4::Matrix4;
use crate::sphere::Sphere;
use crate::vector3::Vector3;

/// A two-dimensional surface that extends infinitely in 3D space, represented
/// in [Hessian normal form](https://mathworld.wolfram.com/HessianNormalForm.html)
/// by a unit-length normal vector and a constant.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Plane {
    /// A unit-length vector defining the normal of the plane.
    pub normal: Vector3,
    /// The signed distance from the plane to the origin. The plane is the set of
    /// points `p` for which `normal.dot(p) + constant = 0`.
    pub constant: f32,
}

impl Default for Plane {
    /// The default plane has normal `(1, 0, 0)` and constant `0`, matching
    /// `new Plane()` in Three.js.
    fn default() -> Self {
        Self {
            normal: Vector3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            constant: 0.0,
        }
    }
}

// SAFETY: `Plane` is `#[repr(C)]`, `Copy`, and contains only `Pod` fields with
// no padding, so it is safe to view as raw bytes.
#[allow(unsafe_code)]
unsafe impl Zeroable for Plane {}
// SAFETY: same as above; all fields are `Pod`.
#[allow(unsafe_code)]
unsafe impl Pod for Plane {}

impl Plane {
    /// Constructs a new plane from a normal and a constant.
    pub const fn new(normal: Vector3, constant: f32) -> Self {
        Self { normal, constant }
    }

    /// Constructs a plane from a normal and a coplanar point.
    pub fn from_normal_and_coplanar_point(normal: &Vector3, point: &Vector3) -> Self {
        Self::default().set_from_normal_and_coplanar_point(normal, point)
    }

    /// Constructs a plane from three coplanar points (counter-clockwise winding).
    pub fn from_coplanar_points(a: &Vector3, b: &Vector3, c: &Vector3) -> Self {
        Self::default().set_from_coplanar_points(a, b, c)
    }

    /// Sets the plane components by copying the given values.
    pub fn set(&self, normal: &Vector3, constant: f32) -> Self {
        Self {
            normal: *normal,
            constant,
        }
    }

    /// Sets the plane components by defining `x`, `y`, `z` as the plane normal
    /// and `w` as the constant.
    pub fn set_components(&self, x: f32, y: f32, z: f32, w: f32) -> Self {
        Self {
            normal: Vector3 { x, y, z },
            constant: w,
        }
    }

    /// Sets the plane from a normal and a coplanar point.
    pub fn set_from_normal_and_coplanar_point(&self, normal: &Vector3, point: &Vector3) -> Self {
        let constant = -(point.x * normal.x + point.y * normal.y + point.z * normal.z);
        Self {
            normal: *normal,
            constant,
        }
    }

    /// Sets the plane from three coplanar points. The winding order is assumed
    /// to be counter-clockwise and determines the direction of the plane normal.
    pub fn set_from_coplanar_points(&self, a: &Vector3, b: &Vector3, c: &Vector3) -> Self {
        // normal = (c - b) x (a - b), normalized
        let cbx = c.x - b.x;
        let cby = c.y - b.y;
        let cbz = c.z - b.z;
        let abx = a.x - b.x;
        let aby = a.y - b.y;
        let abz = a.z - b.z;
        let nx = cby * abz - cbz * aby;
        let ny = cbz * abx - cbx * abz;
        let nz = cbx * aby - cby * abx;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        let normal = if len > 0.0 {
            Vector3 {
                x: nx / len,
                y: ny / len,
                z: nz / len,
            }
        } else {
            Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        };
        self.set_from_normal_and_coplanar_point(&normal, a)
    }

    /// Copies the values of the given plane.
    pub fn copy(&self, plane: &Plane) -> Self {
        *plane
    }

    /// Normalizes the plane normal and adjusts the constant accordingly.
    ///
    /// Note: leads to a divide by zero if the plane is invalid (zero normal).
    pub fn normalize(&self) -> Self {
        let inverse_normal_length = 1.0 / self.normal_length();
        Self {
            normal: Vector3 {
                x: self.normal.x * inverse_normal_length,
                y: self.normal.y * inverse_normal_length,
                z: self.normal.z * inverse_normal_length,
            },
            constant: self.constant * inverse_normal_length,
        }
    }

    /// Negates both the plane normal and the constant.
    pub fn negate(&self) -> Self {
        Self {
            normal: Vector3 {
                x: -self.normal.x,
                y: -self.normal.y,
                z: -self.normal.z,
            },
            constant: -self.constant,
        }
    }

    /// Returns the signed distance from `point` to this plane. The distance is
    /// positive if the point lies on the side of the plane the normal points to.
    pub fn distance_to_point(&self, point: &Vector3) -> f32 {
        self.normal.x * point.x + self.normal.y * point.y + self.normal.z * point.z + self.constant
    }

    /// Returns the signed distance from the given sphere to this plane.
    pub fn distance_to_sphere(&self, sphere: &Sphere) -> f32 {
        self.distance_to_point(&sphere.center) - sphere.radius
    }

    /// Projects `point` onto the plane.
    pub fn project_point(&self, point: &Vector3) -> Vector3 {
        let d = self.distance_to_point(point);
        Vector3 {
            x: point.x - self.normal.x * d,
            y: point.y - self.normal.y * d,
            z: point.z - self.normal.z * d,
        }
    }

    /// Returns the intersection point of the passed line and the plane.
    ///
    /// Returns `None` if the line does not intersect. Returns the line's starting
    /// point if the line is coplanar with the plane. When `clamp_to_line` is
    /// `true` (the Three.js default) the intersection is clamped to the segment.
    pub fn intersect_line(&self, line: &Line3, clamp_to_line: bool) -> Option<Vector3> {
        let direction = line.delta();
        let denominator =
            self.normal.x * direction.x + self.normal.y * direction.y + self.normal.z * direction.z;

        if denominator == 0.0 {
            // line is coplanar, return origin
            if self.distance_to_point(&line.start) == 0.0 {
                return Some(line.start);
            }
            return None;
        }

        let t = -(line.start.x * self.normal.x
            + line.start.y * self.normal.y
            + line.start.z * self.normal.z
            + self.constant)
            / denominator;

        if clamp_to_line && (t < 0.0 || t > 1.0) {
            return None;
        }

        Some(Vector3 {
            x: line.start.x + direction.x * t,
            y: line.start.y + direction.y * t,
            z: line.start.z + direction.z * t,
        })
    }

    /// Returns `true` if the given line segment intersects with (passes through) the plane.
    pub fn intersects_line(&self, line: &Line3) -> bool {
        // Note: this tests if a line intersects the plane, not whether it (or its
        // end-points) are coplanar with it.
        let start_sign = self.distance_to_point(&line.start);
        let end_sign = self.distance_to_point(&line.end);
        (start_sign < 0.0 && end_sign > 0.0) || (end_sign < 0.0 && start_sign > 0.0)
    }

    /// Returns `true` if the given bounding box intersects with the plane.
    pub fn intersects_box(&self, aabb: &Box3) -> bool {
        // We compute the minimum and maximum dot product values. If those values
        // are on the same side (back or front) of the plane, then there is no intersection.
        let (mut min, mut max);
        if self.normal.x > 0.0 {
            min = self.normal.x * aabb.min.x;
            max = self.normal.x * aabb.max.x;
        } else {
            min = self.normal.x * aabb.max.x;
            max = self.normal.x * aabb.min.x;
        }
        if self.normal.y > 0.0 {
            min += self.normal.y * aabb.min.y;
            max += self.normal.y * aabb.max.y;
        } else {
            min += self.normal.y * aabb.max.y;
            max += self.normal.y * aabb.min.y;
        }
        if self.normal.z > 0.0 {
            min += self.normal.z * aabb.min.z;
            max += self.normal.z * aabb.max.z;
        } else {
            min += self.normal.z * aabb.max.z;
            max += self.normal.z * aabb.min.z;
        }
        min <= -self.constant && max >= -self.constant
    }

    /// Returns `true` if the given bounding sphere intersects with the plane.
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        self.distance_to_point(&sphere.center).abs() <= sphere.radius
    }

    /// Returns a coplanar point, by calculating the projection of the normal at
    /// the origin onto the plane.
    pub fn coplanar_point(&self) -> Vector3 {
        Vector3 {
            x: self.normal.x * -self.constant,
            y: self.normal.y * -self.constant,
            z: self.normal.z * -self.constant,
        }
    }

    /// Applies a 4x4 matrix to the plane. The matrix must be an affine,
    /// homogeneous transform.
    ///
    /// The optional normal matrix can be pre-computed with
    /// `Matrix3::get_normal_matrix(matrix)`.
    pub fn apply_matrix4(
        &self,
        matrix: &Matrix4,
        optional_normal_matrix: Option<&Matrix3>,
    ) -> Self {
        let normal_matrix = match optional_normal_matrix {
            Some(m) => *m,
            None => normal_matrix_from_matrix4(matrix),
        };

        let reference_point = apply_matrix4_to_point(&self.coplanar_point(), matrix);
        let normal = normalize_vec3(apply_matrix3_to_vec3(&self.normal, &normal_matrix));
        let constant = -(reference_point.x * normal.x
            + reference_point.y * normal.y
            + reference_point.z * normal.z);

        Self { normal, constant }
    }

    /// Translates the plane by the distance defined by the given offset vector.
    /// Only affects the plane constant, not the normal vector.
    pub fn translate(&self, offset: &Vector3) -> Self {
        let constant = self.constant
            - (offset.x * self.normal.x + offset.y * self.normal.y + offset.z * self.normal.z);
        Self {
            normal: self.normal,
            constant,
        }
    }

    /// Returns `true` if this plane is equal to `plane` (exact comparison).
    // Exact `==` is intentional: it mirrors JavaScript's `===` for numerical parity.
    #[allow(clippy::float_cmp)]
    pub fn equals(&self, plane: &Plane) -> bool {
        self.normal == plane.normal && self.constant == plane.constant
    }

    /// Returns the length of the plane normal.
    fn normal_length(&self) -> f32 {
        (self.normal.x * self.normal.x
            + self.normal.y * self.normal.y
            + self.normal.z * self.normal.z)
            .sqrt()
    }
}

/// Computes the normal matrix (inverse transpose of the upper-left 3x3) of a 4x4 matrix.
fn normal_matrix_from_matrix4(matrix: &Matrix4) -> Matrix3 {
    let me = &matrix.elements;
    // setFromMatrix4: extract the upper-left 3x3 (column-major).
    let mut m = Matrix3 {
        elements: [
            me[0], me[1], me[2], me[4], me[5], me[6], me[8], me[9], me[10],
        ],
    };
    m = invert_matrix3(&m);
    m = transpose_matrix3(&m);
    m
}

/// Inverts a 3x3 matrix (analytic method). Returns a zero matrix if singular.
fn invert_matrix3(m: &Matrix3) -> Matrix3 {
    let te = &m.elements;
    let n11 = te[0];
    let n21 = te[1];
    let n31 = te[2];
    let n12 = te[3];
    let n22 = te[4];
    let n32 = te[5];
    let n13 = te[6];
    let n23 = te[7];
    let n33 = te[8];

    let t11 = n33 * n22 - n32 * n23;
    let t12 = n32 * n13 - n33 * n12;
    let t13 = n23 * n12 - n22 * n13;
    let det = n11 * t11 + n21 * t12 + n31 * t13;

    if det == 0.0 {
        return Matrix3 { elements: [0.0; 9] };
    }

    let det_inv = 1.0 / det;
    Matrix3 {
        elements: [
            t11 * det_inv,
            (n31 * n23 - n33 * n21) * det_inv,
            (n32 * n21 - n31 * n22) * det_inv,
            t12 * det_inv,
            (n33 * n11 - n31 * n13) * det_inv,
            (n31 * n12 - n32 * n11) * det_inv,
            t13 * det_inv,
            (n21 * n13 - n23 * n11) * det_inv,
            (n22 * n11 - n21 * n12) * det_inv,
        ],
    }
}

/// Transposes a 3x3 matrix.
fn transpose_matrix3(m: &Matrix3) -> Matrix3 {
    let e = &m.elements;
    Matrix3 {
        elements: [e[0], e[3], e[6], e[1], e[4], e[7], e[2], e[5], e[8]],
    }
}

/// Multiplies a vector by a 3x3 matrix (column-major `elements`).
fn apply_matrix3_to_vec3(v: &Vector3, m: &Matrix3) -> Vector3 {
    let e = &m.elements;
    let x = v.x;
    let y = v.y;
    let z = v.z;
    Vector3 {
        x: e[0] * x + e[3] * y + e[6] * z,
        y: e[1] * x + e[4] * y + e[7] * z,
        z: e[2] * x + e[5] * y + e[8] * z,
    }
}

/// Normalizes a 3-vector.
fn normalize_vec3(v: Vector3) -> Vector3 {
    let len = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if len > 0.0 {
        let inv = 1.0 / len;
        Vector3 {
            x: v.x * inv,
            y: v.y * inv,
            z: v.z * inv,
        }
    } else {
        v
    }
}

/// Transforms a point by a 4x4 matrix, including the perspective divide.
///
/// Mirrors `Vector3.applyMatrix4` in Three.js r188.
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

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    fn v3(x: f32, y: f32, z: f32) -> Vector3 {
        Vector3 { x, y, z }
    }

    fn assert_close(a: Vector3, b: Vector3, eps: f32) {
        assert!((a.x - b.x).abs() <= eps, "x: {} vs {}", a.x, b.x);
        assert!((a.y - b.y).abs() <= eps, "y: {} vs {}", a.y, b.y);
        assert!((a.z - b.z).abs() <= eps, "z: {} vs {}", a.z, b.z);
    }

    #[test]
    fn plane_default_new_set() {
        let p = Plane::default();
        assert_eq!(p.normal, v3(1.0, 0.0, 0.0));
        assert_eq!(p.constant, 0.0);

        let p2 = Plane::new(v3(0.0, 1.0, 0.0), -2.0);
        assert_eq!(p2.normal, v3(0.0, 1.0, 0.0));
        assert_eq!(p2.constant, -2.0);

        let p3 = Plane::default().set(&v3(0.0, 0.0, 1.0), 5.0);
        assert_eq!(p3.normal, v3(0.0, 0.0, 1.0));
        assert_eq!(p3.constant, 5.0);

        let p4 = Plane::default().set_components(1.0, 2.0, 3.0, 4.0);
        assert_eq!(p4.normal, v3(1.0, 2.0, 3.0));
        assert_eq!(p4.constant, 4.0);
    }

    #[test]
    fn plane_set_from_normal_and_coplanar_point() {
        let p = Plane::default()
            .set_from_normal_and_coplanar_point(&v3(0.0, 1.0, 0.0), &v3(0.0, 3.0, 0.0));
        assert_eq!(p.normal, v3(0.0, 1.0, 0.0));
        assert!((p.constant - -3.0).abs() < 1e-6);
        // The coplanar point lies on the plane.
        assert!((p.distance_to_point(&v3(0.0, 3.0, 0.0))).abs() < 1e-6);
    }

    #[test]
    fn plane_set_from_coplanar_points() {
        // Counter-clockwise triangle in the z = 0 plane -> normal +z.
        let p = Plane::default().set_from_coplanar_points(
            &v3(0.0, 0.0, 0.0),
            &v3(1.0, 0.0, 0.0),
            &v3(0.0, 1.0, 0.0),
        );
        assert_close(p.normal, v3(0.0, 0.0, 1.0), 1e-6);
        assert!((p.constant - 0.0).abs() < 1e-6);

        // Clockwise winding flips the normal.
        let p2 = Plane::default().set_from_coplanar_points(
            &v3(0.0, 0.0, 0.0),
            &v3(0.0, 1.0, 0.0),
            &v3(1.0, 0.0, 0.0),
        );
        assert_close(p2.normal, v3(0.0, 0.0, -1.0), 1e-6);
    }

    #[test]
    fn plane_normalize_negate() {
        let p = Plane::new(v3(0.0, 2.0, 0.0), -4.0);
        let n = p.normalize();
        assert_close(n.normal, v3(0.0, 1.0, 0.0), 1e-6);
        assert!((n.constant - -2.0).abs() < 1e-6);

        let neg = n.negate();
        assert_close(neg.normal, v3(0.0, -1.0, 0.0), 1e-6);
        assert!((neg.constant - 2.0).abs() < 1e-6);
    }

    #[test]
    fn plane_distance_to_point() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), -3.0); // y = 3
        assert!((p.distance_to_point(&v3(0.0, 3.0, 0.0))).abs() < 1e-6);
        assert!((p.distance_to_point(&v3(0.0, 5.0, 0.0)) - 2.0).abs() < 1e-6);
        assert!((p.distance_to_point(&v3(0.0, 0.0, 0.0)) - -3.0).abs() < 1e-6);
    }

    #[test]
    fn plane_distance_to_sphere() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0); // y = 0
        let s = Sphere {
            center: v3(0.0, 5.0, 0.0),
            radius: 2.0,
        };
        assert!((p.distance_to_sphere(&s) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn plane_project_point() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0); // y = 0
        assert_close(p.project_point(&v3(3.0, 7.0, 4.0)), v3(3.0, 0.0, 4.0), 1e-6);
    }

    #[test]
    fn plane_coplanar_point() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), -3.0); // y = 3
        assert_close(p.coplanar_point(), v3(0.0, 3.0, 0.0), 1e-6);
    }

    #[test]
    fn plane_intersect_line() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0); // y = 0

        // Crossing the plane.
        let l = Line3::new(v3(0.0, -1.0, 0.0), v3(0.0, 1.0, 0.0));
        assert_close(p.intersect_line(&l, true).unwrap(), v3(0.0, 0.0, 0.0), 1e-6);

        // Both endpoints on the same side: clamped -> None.
        let l2 = Line3::new(v3(0.0, 1.0, 0.0), v3(0.0, 2.0, 0.0));
        assert!(p.intersect_line(&l2, true).is_none());
        // Unclamped -> intersection behind the start.
        assert_close(
            p.intersect_line(&l2, false).unwrap(),
            v3(0.0, 0.0, 0.0),
            1e-6,
        );

        // Coplanar line returns the start point.
        let l3 = Line3::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        assert_close(
            p.intersect_line(&l3, true).unwrap(),
            v3(0.0, 0.0, 0.0),
            1e-6,
        );

        // Parallel, non-coplanar -> None.
        let l4 = Line3::new(v3(0.0, 1.0, 0.0), v3(1.0, 1.0, 0.0));
        assert!(p.intersect_line(&l4, true).is_none());
    }

    #[test]
    fn plane_intersects_line() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0);
        let l = Line3::new(v3(0.0, -1.0, 0.0), v3(0.0, 1.0, 0.0));
        assert!(p.intersects_line(&l));
        let l2 = Line3::new(v3(0.0, 1.0, 0.0), v3(0.0, 2.0, 0.0));
        assert!(!p.intersects_line(&l2));
    }

    #[test]
    fn plane_intersects_box() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0); // y = 0
        let box_cross = Box3 {
            min: v3(-1.0, -1.0, -1.0),
            max: v3(1.0, 1.0, 1.0),
        };
        assert!(p.intersects_box(&box_cross));
        let box_above = Box3 {
            min: v3(-1.0, 1.0, -1.0),
            max: v3(1.0, 2.0, 1.0),
        };
        assert!(!p.intersects_box(&box_above));
        let box_below = Box3 {
            min: v3(-1.0, -2.0, -1.0),
            max: v3(1.0, -1.0, 1.0),
        };
        assert!(!p.intersects_box(&box_below));
    }

    #[test]
    fn plane_intersects_sphere() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), 0.0);
        let s_cross = Sphere {
            center: v3(0.0, 0.5, 0.0),
            radius: 1.0,
        };
        assert!(p.intersects_sphere(&s_cross));
        let s_above = Sphere {
            center: v3(0.0, 5.0, 0.0),
            radius: 1.0,
        };
        assert!(!p.intersects_sphere(&s_above));
        let s_touch = Sphere {
            center: v3(0.0, 1.0, 0.0),
            radius: 1.0,
        };
        assert!(p.intersects_sphere(&s_touch));
    }

    #[test]
    fn plane_apply_matrix4_translation() {
        // Plane y = 1 translated by (0, 2, 0) becomes y = 3.
        let p = Plane::new(v3(0.0, 1.0, 0.0), -1.0);
        let translation = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0,
            ],
        };
        let t = p.apply_matrix4(&translation, None);
        assert_close(t.normal, v3(0.0, 1.0, 0.0), 1e-5);
        assert!((t.constant - -3.0).abs() < 1e-5);
    }

    #[test]
    fn plane_apply_matrix4_rotation() {
        // Rotate the plane x = 0 by +90 degrees around z -> plane y = 0.
        let p = Plane::new(v3(1.0, 0.0, 0.0), 0.0);
        let c = (std::f32::consts::FRAC_PI_2).cos();
        let s = (std::f32::consts::FRAC_PI_2).sin();
        // Row-major R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; column-major elements:
        let rotation = Matrix4 {
            elements: [
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let r = p.apply_matrix4(&rotation, None);
        assert_close(r.normal, v3(0.0, 1.0, 0.0), 1e-5);
        assert!((r.constant - 0.0).abs() < 1e-5);
    }

    #[test]
    fn plane_apply_matrix4_with_normal_matrix() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), -1.0);
        let translation = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0,
            ],
        };
        // Pre-computed normal matrix for a translation is the identity.
        let normal = Matrix3 {
            elements: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        let t = p.apply_matrix4(&translation, Some(&normal));
        assert_close(t.normal, v3(0.0, 1.0, 0.0), 1e-5);
        assert!((t.constant - -1.0).abs() < 1e-5);
    }

    #[test]
    fn plane_translate() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), -1.0); // y = 1
        let t = p.translate(&v3(0.0, 4.0, 0.0)); // y = 5
        assert_close(t.normal, v3(0.0, 1.0, 0.0), 1e-6);
        assert!((t.constant - -5.0).abs() < 1e-6);
        // Translating along the plane does not change the constant.
        let t2 = p.translate(&v3(3.0, 0.0, 0.0));
        assert!((t2.constant - -1.0).abs() < 1e-6);
    }

    #[test]
    fn plane_equals_copy() {
        let p = Plane::new(v3(0.0, 1.0, 0.0), -2.0);
        let q = Plane::new(v3(0.0, 1.0, 0.0), -2.0);
        let r = Plane::new(v3(0.0, 1.0, 0.0), -3.0);
        assert!(p.equals(&q));
        assert!(!p.equals(&r));
        assert!(p.copy(&q).equals(&p));
    }

    #[test]
    fn plane_pod_size() {
        assert_eq!(size_of::<Plane>(), 16);
        assert_eq!(align_of::<Plane>(), 4);
    }
}
