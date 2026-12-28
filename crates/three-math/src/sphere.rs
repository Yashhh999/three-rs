//! Analytical 3D sphere — 1:1 port of three.js r188
//! [`Sphere.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Sphere.js).
//!
//! ```
//! use three_math::{Sphere, Vector3};
//!
//! let sphere = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
//! assert!(sphere.contains_point(&Vector3::new(0.5, 0.0, 0.0)));
//! assert!(!sphere.contains_point(&Vector3::new(2.0, 0.0, 0.0)));
//! ```

use bytemuck::{Pod, Zeroable};

use crate::box3::Box3;
use crate::matrix4::Matrix4;
use crate::plane::Plane;
use crate::triangle::Triangle;
use crate::vector3::Vector3;

/// An analytical 3D sphere defined by a center and a radius.
///
/// This class is mainly used as a bounding sphere for 3D objects.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Sphere {
    /// The center of the sphere.
    pub center: Vector3,
    /// The radius of the sphere.
    pub radius: f32,
}

// SAFETY: `Sphere` is `#[repr(C)]` with a `Vector3` (12 bytes) followed by an
// `f32` (4 bytes), so it has no padding and every bit pattern is a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Sphere {}

// SAFETY: The all-zero bit pattern is `Sphere { center: (0, 0, 0), radius: 0 }`,
// a valid (degenerate) value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Sphere {}

impl Default for Sphere {
    fn default() -> Self {
        Self {
            center: Vector3::ZERO,
            radius: -1.0,
        }
    }
}

impl Sphere {
    /// Constructs a new sphere.
    ///
    /// The default radius is `-1` (empty), matching three.js.
    #[must_use]
    pub fn new(center: Vector3, radius: f32) -> Self {
        Self { center, radius }
    }

    /// Sets the sphere's components by copying the given values.
    pub fn set(&mut self, center: &Vector3, radius: f32) -> &mut Self {
        self.center = *center;
        self.radius = radius;
        self
    }

    /// Computes a bounding sphere for the given list of points.
    ///
    /// If `optional_center` is given, it is used as the sphere's center.
    /// Otherwise, the center of the axis-aligned bounding box encompassing the
    /// points is calculated. The radius is the distance to the farthest point,
    /// so the result is not necessarily the minimal bounding sphere.
    pub fn set_from_points(
        &mut self,
        points: &[Vector3],
        optional_center: Option<&Vector3>,
    ) -> &mut Self {
        if let Some(center) = optional_center {
            self.center = *center;
        } else {
            let mut bounding_box = Box3::default();
            let _ = bounding_box.set_from_points(points);
            let mut center = Vector3::ZERO;
            let _ = bounding_box.get_center(&mut center);
            self.center = center;
        }

        let mut max_radius_sq: f32 = 0.0;
        for point in points {
            max_radius_sq = max_radius_sq.max(self.center.distance_to_squared(point));
        }

        self.radius = max_radius_sq.sqrt();
        self
    }

    /// Sets this sphere from the given bounding box.
    ///
    /// The center is the box center and the radius is half the box diagonal.
    /// An empty box produces an empty sphere.
    ///
    /// This is a contract extension: three.js r188 does not provide
    /// `setFromBoundingBox`.
    pub fn set_from_bounding_box(&mut self, box_: &Box3) -> &mut Self {
        if box_.is_empty() {
            let _ = self.make_empty();
        } else {
            let mut center = Vector3::ZERO;
            let _ = box_.get_center(&mut center);
            self.center = center;
            let size = box_.max.sub_vectors(&box_.max, &box_.min);
            self.radius = size.length() * 0.5;
        }
        self
    }

    /// Copies the values of `sphere` into this instance.
    pub fn copy(&mut self, sphere: &Sphere) -> &mut Self {
        self.center = sphere.center;
        self.radius = sphere.radius;
        self
    }

    /// Returns `true` if the sphere is empty (the radius is negative).
    ///
    /// Spheres with a radius of `0` contain only their center point and are
    /// not considered to be empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.radius < 0.0
    }

    /// Makes this sphere empty, i.e. it encloses zero space in 3D.
    pub fn make_empty(&mut self) -> &mut Self {
        self.center = Vector3::ZERO;
        self.radius = -1.0;
        self
    }

    /// Returns `true` if this sphere contains `point`, inclusive of the
    /// surface of the sphere.
    #[must_use]
    pub fn contains_point(&self, point: &Vector3) -> bool {
        self.radius >= 0.0 && point.distance_to_squared(&self.center) <= self.radius * self.radius
    }

    /// Returns the closest distance from the boundary of the sphere to
    /// `point`.
    ///
    /// If the sphere contains the point, the distance will be negative.
    #[must_use]
    pub fn distance_to_point(&self, point: &Vector3) -> f32 {
        point.distance_to(&self.center) - self.radius
    }

    /// Returns `true` if this sphere intersects with `sphere`.
    #[must_use]
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        if self.is_empty() || sphere.is_empty() {
            return false;
        }

        let radius_sum = self.radius + sphere.radius;
        sphere.center.distance_to_squared(&self.center) <= radius_sum * radius_sum
    }

    /// Returns `true` if this sphere intersects with `box_`.
    #[must_use]
    pub fn intersects_box(&self, box_: &Box3) -> bool {
        box_.intersects_sphere(self)
    }

    /// Returns `true` if this sphere intersects with `plane`.
    #[must_use]
    pub fn intersects_plane(&self, plane: &Plane) -> bool {
        // `Plane::distance_to_point(center) == normal.dot(center) + constant`.
        let distance = self.center.dot(&plane.normal) + plane.constant;
        distance.abs() <= self.radius
    }

    /// Returns `true` if this sphere intersects with `triangle`.
    ///
    /// This is the closest-point-on-triangle test: the sphere and the triangle
    /// intersect if and only if the closest point on the triangle to the
    /// sphere center is within the sphere.
    ///
    /// This is a contract extension: three.js r188 does not provide
    /// `intersectsTriangle`.
    #[must_use]
    pub fn intersects_triangle(&self, triangle: &Triangle) -> bool {
        if self.is_empty() {
            return false;
        }

        let closest = triangle.closest_point_to_point(&self.center);
        closest.distance_to_squared(&self.center) <= self.radius * self.radius
    }

    /// Clamps `point` within the sphere.
    ///
    /// If the point is outside the sphere, it is clamped to the closest point
    /// on the edge of the sphere. Points already inside the sphere are not
    /// affected.
    pub fn clamp_point<'a>(&self, point: &Vector3, target: &'a mut Vector3) -> &'a mut Vector3 {
        let delta_length_sq = self.center.distance_to_squared(point);

        let mut result = *point;

        if delta_length_sq > self.radius * self.radius {
            result = result
                .sub(&self.center)
                .normalize()
                .multiply_scalar(self.radius)
                .add(&self.center);
        }

        *target = result;
        target
    }

    /// Returns a bounding box that encloses this sphere.
    pub fn get_bounding_box<'a>(&self, target: &'a mut Box3) -> &'a mut Box3 {
        if self.is_empty() {
            // Empty sphere produces empty bounding box.
            let _ = target.make_empty();
            return target;
        }

        let _ = target.set(&self.center, &self.center);
        let _ = target.expand_by_scalar(self.radius);

        target
    }

    /// Transforms this sphere with the given 4x4 transformation matrix.
    pub fn apply_matrix4(&mut self, matrix: &Matrix4) -> &mut Self {
        self.center = apply_matrix4_to_point(&self.center, matrix);
        self.radius *= max_scale_on_axis(matrix);
        self
    }

    /// Translates the sphere's center by the given offset.
    pub fn translate(&mut self, offset: &Vector3) -> &mut Self {
        self.center = self.center.add(offset);
        self
    }

    /// Expands the boundaries of this sphere to include `point`.
    pub fn expand_by_point(&mut self, point: &Vector3) -> &mut Self {
        if self.is_empty() {
            self.center = *point;
            self.radius = 0.0;
            return self;
        }

        let v1 = point.sub_vectors(point, &self.center);

        let length_sq = v1.length_sq();

        if length_sq > self.radius * self.radius {
            // Calculate the minimal sphere.
            let length = length_sq.sqrt();
            let delta = (length - self.radius) * 0.5;

            self.center = self.center.add_scaled_vector(&v1, delta / length);
            self.radius += delta;
        }

        self
    }

    /// Expands this sphere to enclose both the original sphere and `sphere`.
    pub fn union(&mut self, sphere: &Sphere) -> &mut Self {
        if sphere.is_empty() {
            return self;
        }

        if self.is_empty() {
            return self.copy(sphere);
        }

        if self.center.equals(&sphere.center) {
            self.radius = self.radius.max(sphere.radius);
        } else {
            let v2 = sphere
                .center
                .sub_vectors(&sphere.center, &self.center)
                .set_length(sphere.radius);

            let v1 = sphere.center.add(&v2);
            let _ = self.expand_by_point(&v1);

            let v1 = sphere.center.sub(&v2);
            let _ = self.expand_by_point(&v1);
        }

        self
    }

    /// Returns `true` if this sphere is equal to `sphere`.
    #[must_use]
    #[allow(clippy::float_cmp)] // three.js uses exact `===` comparison
    pub fn equals(&self, sphere: &Sphere) -> bool {
        sphere.center.equals(&self.center) && sphere.radius == self.radius
    }
}

/// Upstream `Vector3::applyMatrix4` (with the perspective divide).
///
/// The contract's [`Vector3::apply_matrix4`] deliberately omits the divide
/// (see `vector3.rs`), so `Sphere::apply_matrix4` — which is 1:1 with upstream
/// `Sphere.applyMatrix4` — inlines it here.
fn apply_matrix4_to_point(v: &Vector3, m: &Matrix4) -> Vector3 {
    let e = &m.elements;
    let x = v.x;
    let y = v.y;
    let z = v.z;
    let w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
    Vector3::new(
        (e[0] * x + e[4] * y + e[8] * z + e[12]) * w,
        (e[1] * x + e[5] * y + e[9] * z + e[13]) * w,
        (e[2] * x + e[6] * y + e[10] * z + e[14]) * w,
    )
}

/// `Matrix4::getMaxScaleOnAxis()` from three.js.
fn max_scale_on_axis(matrix: &Matrix4) -> f32 {
    let te = &matrix.elements;
    let column_sq = |i: usize| te[i] * te[i] + te[i + 1] * te[i + 1] + te[i + 2] * te[i + 2];
    column_sq(0).max(column_sq(4)).max(column_sq(8)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS_TEST: f32 = 1e-6;

    fn assert_close(a: f32, b: f32) {
        assert!(
            (a - b).abs() <= EPS_TEST,
            "expected {a} to be within {EPS_TEST} of {b} (diff {})",
            (a - b).abs()
        );
    }

    fn assert_vec3(v: &Vector3, expected: [f32; 3]) {
        assert_close(v.x, expected[0]);
        assert_close(v.y, expected[1]);
        assert_close(v.z, expected[2]);
    }

    fn test_points() -> [Vector3; 4] {
        [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(0.0, 2.0, 0.0),
            Vector3::new(0.0, 0.0, -3.0),
        ]
    }

    #[test]
    fn sphere_contains_point() {
        let points = test_points();
        let mut s = Sphere::default();
        let _ = s.set_from_points(&points, None);
        assert_vec3(&s.center, [0.0, 1.0, -1.5]);
        assert_close(s.radius, 2.0615528128088303);

        let mut s2 = Sphere::default();
        let _ = s2.set_from_points(&points, Some(&Vector3::new(0.0, 1.0, 0.0)));
        assert_vec3(&s2.center, [0.0, 1.0, 0.0]);
        assert_close(s2.radius, 3.1622776601683795);

        // Hard-coded three.js r188 results.
        assert!(s.contains_point(&Vector3::new(0.0, 0.0, 0.0)));
        assert!(s.contains_point(&Vector3::new(0.0, 0.0, -3.0)));
        assert!(!s.contains_point(&Vector3::new(0.0, 0.0, -4.0)));

        assert_close(
            s.distance_to_point(&Vector3::new(0.0, 0.0, 0.0)),
            -0.25877717507683573,
        );
        assert_close(
            s.distance_to_point(&Vector3::new(0.0, 0.0, -10.0)),
            6.497068571503014,
        );

        assert!(s.intersects_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 2.0)));
        assert!(!s.intersects_sphere(&Sphere::new(Vector3::new(100.0, 0.0, 0.0), 2.0)));
    }

    #[test]
    fn sphere_intersects_triangle() {
        let s = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);

        // The triangle passes through the sphere.
        let triangle = Triangle::new(
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
        );
        assert!(s.intersects_triangle(&triangle));

        // The triangle is far outside the sphere.
        let far = Triangle::new(
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(11.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 1.0),
        );
        assert!(!s.intersects_triangle(&far));

        // A triangle whose closest point is exactly on the surface.
        let tangent = Triangle::new(
            Vector3::new(2.0, 0.0, 0.0),
            Vector3::new(3.0, 0.0, 0.0),
            Vector3::new(2.0, 1.0, 0.0),
        );
        assert!(!s.intersects_triangle(&tangent));

        // A sphere of radius 2 contains the tangent triangle's closest point.
        let big = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 2.0);
        assert!(big.intersects_triangle(&tangent));

        // An empty sphere never intersects.
        assert!(!Sphere::new(Vector3::new(0.0, 0.0, 0.0), -1.0).intersects_triangle(&triangle));
    }

    #[test]
    fn sphere_intersects_plane() {
        let s = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
        let plane = Plane::new(Vector3::new(0.0, 1.0, 0.0), 0.0);
        assert!(s.intersects_plane(&plane));
        assert!(!s.intersects_plane(&Plane::new(Vector3::new(0.0, 1.0, 0.0), 100.0)));

        // Tangent plane.
        assert!(s.intersects_plane(&Plane::new(Vector3::new(0.0, 1.0, 0.0), -1.0)));

        // Plane just outside.
        assert!(!s.intersects_plane(&Plane::new(Vector3::new(0.0, 1.0, 0.0), -1.0 - 1e-3)));
    }

    #[test]
    fn sphere_apply_matrix4() {
        let points = test_points();
        let mut s = Sphere::default();
        let _ = s.set_from_points(&points, None);

        // Translation.
        let translation = Matrix4::make_translation(1.0, 2.0, 3.0);
        let mut translated = s;
        let _ = translated.apply_matrix4(&translation);
        assert_vec3(&translated.center, [1.0, 3.0, 1.5]);
        assert_close(translated.radius, 2.0615528128088303);

        // Scale.
        let scale = Matrix4::make_scale(2.0, 3.0, 4.0);
        let mut scaled = s;
        let _ = scaled.apply_matrix4(&scale);
        assert_vec3(&scaled.center, [0.0, 3.0, -6.0]);
        assert_close(scaled.radius, 8.246211251235321);

        // Translation does not change the radius.
        let mut translated = s;
        let _ = translated.translate(&Vector3::new(1.0, 1.0, 1.0));
        assert_vec3(&translated.center, [1.0, 2.0, -0.5]);
        assert_close(translated.radius, s.radius);
    }

    #[test]
    fn sphere_clamp_bounding_box_expand_union() {
        let points = test_points();
        let mut s = Sphere::default();
        let _ = s.set_from_points(&points, None);

        let mut clamped = Vector3::ZERO;
        let _ = s.clamp_point(&Vector3::new(0.0, 0.0, 0.0), &mut clamped);
        assert_vec3(&clamped, [0.0, 0.0, 0.0]);

        let mut clamped = Vector3::ZERO;
        let _ = s.clamp_point(&Vector3::new(0.0, 0.0, -10.0), &mut clamped);
        assert_vec3(&clamped, [0.0, 0.759125597, -3.547432422]);

        let mut bbox = Box3::default();
        let _ = s.get_bounding_box(&mut bbox);
        assert_vec3(&bbox.min, [-2.061552813, -1.061552813, -3.561552813]);
        assert_vec3(&bbox.max, [2.061552813, 3.061552813, 0.561552813]);

        // expandByPoint from an empty sphere.
        let mut expanded = Sphere::default();
        let _ = expanded.expand_by_point(&Vector3::new(1.0, 0.0, 0.0));
        let _ = expanded.expand_by_point(&Vector3::new(-1.0, 0.0, 0.0));
        assert_vec3(&expanded.center, [0.0, 0.0, 0.0]);
        assert_close(expanded.radius, 1.0);

        // union.
        let mut union = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
        let _ = union.union(&Sphere::new(Vector3::new(4.0, 0.0, 0.0), 1.0));
        assert_vec3(&union.center, [2.0, 0.0, 0.0]);
        assert_close(union.radius, 3.0);

        // union with an empty sphere is a no-op.
        let mut noop = Sphere::new(Vector3::new(1.0, 2.0, 3.0), 4.0);
        let _ = noop.union(&Sphere::default());
        assert_eq!(noop, Sphere::new(Vector3::new(1.0, 2.0, 3.0), 4.0));

        // union into an empty sphere copies.
        let mut into_empty = Sphere::default();
        let _ = into_empty.union(&noop);
        assert_eq!(into_empty, noop);

        // union with a concentric sphere takes the larger radius.
        let mut concentric = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
        let _ = concentric.union(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 5.0));
        assert_eq!(concentric, Sphere::new(Vector3::new(0.0, 0.0, 0.0), 5.0));
    }

    #[test]
    fn sphere_intersects_box() {
        let s = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 2.0);
        let box_ = Box3::new(Vector3::new(-1.0, -1.0, -1.0), Vector3::new(1.0, 1.0, 1.0));
        assert!(s.intersects_box(&box_));
        assert!(!s.intersects_box(&Box3::new(
            Vector3::new(100.0, 100.0, 100.0),
            Vector3::new(101.0, 101.0, 101.0)
        )));

        // Empty spheres never intersect.
        assert!(!Sphere::new(Vector3::new(0.0, 0.0, 0.0), -1.0).intersects_box(&box_));
    }

    #[test]
    fn sphere_set_from_bounding_box() {
        let mut s = Sphere::default();
        let _ = s.set_from_bounding_box(&Box3::new(
            Vector3::new(-1.0, -2.0, -3.0),
            Vector3::new(1.0, 2.0, 3.0),
        ));
        assert_vec3(&s.center, [0.0, 0.0, 0.0]);
        assert_close(s.radius, 3.7416573867739413);

        // An empty box produces an empty sphere.
        let mut empty = Sphere::new(Vector3::new(9.0, 9.0, 9.0), 9.0);
        let _ = empty.set_from_bounding_box(&Box3::default());
        assert!(empty.is_empty());
        assert_eq!(empty.radius, -1.0);
        assert_vec3(&empty.center, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn sphere_empty_equals_copy() {
        let empty = Sphere::default();
        assert!(empty.is_empty());
        assert_eq!(empty.radius, -1.0);

        let mut made_empty = Sphere::new(Vector3::new(1.0, 2.0, 3.0), 4.0);
        let _ = made_empty.make_empty();
        assert!(made_empty.is_empty());
        assert_vec3(&made_empty.center, [0.0, 0.0, 0.0]);
        assert_eq!(made_empty.radius, -1.0);

        let points = test_points();
        let mut s = Sphere::default();
        let _ = s.set_from_points(&points, None);

        let mut copy = Sphere::default();
        let _ = copy.copy(&s);
        assert!(copy.equals(&s));
        assert!(!copy.equals(&Sphere::default()));

        let mut set = Sphere::default();
        let _ = set.set(&s.center, s.radius);
        assert_eq!(set, s);

        // A zero-radius sphere is not empty.
        let point = Sphere::new(Vector3::new(1.0, 1.0, 1.0), 0.0);
        assert!(!point.is_empty());
        assert!(point.contains_point(&Vector3::new(1.0, 1.0, 1.0)));
    }

    #[test]
    fn sphere_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Sphere>(), 16);
        assert_eq!(align_of::<Sphere>(), 4);
        assert_eq!(bytemuck::bytes_of(&Sphere::default()).len(), 16);
        let zero = Sphere::zeroed();
        assert_eq!(zero.center, Vector3::ZERO);
        assert_eq!(zero.radius, 0.0);
    }
}
