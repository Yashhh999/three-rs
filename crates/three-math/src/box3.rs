//! 3D axis-aligned bounding box — 1:1 port of three.js r188
//! [`Box3.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Box3.js).
//!
//! ```
//! use three_math::{Box3, Vector3};
//!
//! let box_ = Box3::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 1.0));
//! assert!(box_.contains_point(&Vector3::new(0.5, 0.5, 0.5)));
//! assert!(!box_.contains_point(&Vector3::new(2.0, 2.0, 2.0)));
//! ```

use std::borrow::Borrow;

use bytemuck::{Pod, Zeroable};

use crate::matrix4::Matrix4;
use crate::plane::Plane;
use crate::sphere::Sphere;
use crate::triangle::Triangle;
use crate::vector3::Vector3;

/// An axis-aligned bounding box (AABB) in 3D space.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Box3 {
    /// The lower boundary of the box.
    pub min: Vector3,
    /// The upper boundary of the box.
    pub max: Vector3,
}

// SAFETY: `Box3` is `#[repr(C)]` with two `Vector3` fields (24 bytes, no
// padding) and every bit pattern is a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Box3 {}

// SAFETY: The all-zero bit pattern is a degenerate box at the origin
// (`min == max == (0, 0, 0)`), a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Box3 {}

/// A scene-graph node that [`Box3::set_from_object`] can traverse.
///
/// `three-math` must not depend on `three-core`, so the scene graph is
/// abstracted behind this trait. `three-core` implements it for `Object3D` by
/// walking its `Arena` children. The caller is responsible for keeping
/// [`BoundsObject::matrix_world`] up to date (three.js calls
/// `object.updateWorldMatrix(false, false)` before traversing).
pub trait BoundsObject {
    /// Returns the node's world matrix.
    fn matrix_world(&self) -> &Matrix4;

    /// Returns the node's local-space geometry vertices (the `position`
    /// attribute), or `None` when the node has no geometry.
    ///
    /// Only used when `precise == true`.
    fn geometry_points(&self) -> Option<&[Vector3]>;

    /// Returns the node's precomputed local bounding box (object-level or
    /// geometry-level), or `None` when the node has no geometry.
    ///
    /// Only used when `precise == false`.
    fn bounding_box(&self) -> Option<&Box3>;

    /// Visits the node's children.
    fn visit_children(&self, f: &mut dyn FnMut(&dyn BoundsObject));
}

impl Default for Box3 {
    fn default() -> Self {
        Self {
            min: Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            max: Vector3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }
}

impl Box3 {
    /// Constructs a new bounding box from the lower and upper boundaries.
    #[must_use]
    pub fn new(min: Vector3, max: Vector3) -> Self {
        Self { min, max }
    }

    /// Sets the lower and upper boundaries of this box.
    ///
    /// This only copies the values from the given objects.
    pub fn set(&mut self, min: &Vector3, max: &Vector3) -> &mut Self {
        self.min = *min;
        self.max = *max;
        self
    }

    /// Sets the upper and lower bounds of this box so it encloses the given
    /// flat array of 3D position data.
    ///
    /// Incomplete trailing triples are ignored.
    pub fn set_from_array(&mut self, array: &[f32]) -> &mut Self {
        let _ = self.make_empty();

        let mut i = 0;
        while i + 2 < array.len() {
            let point = Vector3::new(array[i], array[i + 1], array[i + 2]);
            self.min = self.min.min(&point);
            self.max = self.max.max(&point);
            i += 3;
        }

        self
    }

    /// Sets the upper and lower bounds of this box so it encloses the given
    /// points.
    pub fn set_from_points<P, I>(&mut self, points: I) -> &mut Self
    where
        P: Borrow<Vector3>,
        I: IntoIterator<Item = P>,
    {
        let _ = self.make_empty();
        for point in points {
            let point = point.borrow();
            self.min = self.min.min(point);
            self.max = self.max.max(point);
        }
        self
    }

    /// Centers this box on `center` and sets its width, height and depth to
    /// `size`.
    pub fn set_from_center_and_size(&mut self, center: &Vector3, size: &Vector3) -> &mut Self {
        let half_size = (*size).multiply_scalar(0.5);
        self.min = (*center).sub(&half_size);
        self.max = (*center).add(&half_size);
        self
    }

    /// Computes the world-axis-aligned bounding box for the given scene-graph
    /// object (including its children), accounting for the object's and
    /// children's world transforms.
    ///
    /// When `precise` is `true` the bounding box is computed from the geometry
    /// vertices; otherwise the object's (or geometry's) precomputed bounding
    /// box is used. The function may result in a larger box than strictly
    /// necessary unless `precise` is set.
    pub fn set_from_object<T: BoundsObject + ?Sized>(
        &mut self,
        object: &T,
        precise: bool,
    ) -> &mut Self {
        let _ = self.make_empty();
        self.expand_by_object(object, precise)
    }

    /// Expands this box to include the given scene-graph object and its
    /// children.
    ///
    /// See [`Box3::set_from_object`] for the meaning of `precise`.
    pub fn expand_by_object<T: BoundsObject + ?Sized>(
        &mut self,
        object: &T,
        precise: bool,
    ) -> &mut Self {
        if precise {
            if let Some(points) = object.geometry_points() {
                let matrix = object.matrix_world();
                for point in points {
                    let transformed = (*point).apply_matrix4(matrix);
                    self.min = self.min.min(&transformed);
                    self.max = self.max.max(&transformed);
                }
            }
        } else if let Some(bounding_box) = object.bounding_box() {
            let mut transformed = *bounding_box;
            let _ = transformed.apply_matrix4(object.matrix_world());
            let _ = self.union(&transformed);
        }

        object.visit_children(&mut |child| {
            let _ = self.expand_by_object(child, precise);
        });

        self
    }

    /// Copies the values of `box_` into this instance.
    pub fn copy(&mut self, box_: &Box3) -> &mut Self {
        self.min = box_.min;
        self.max = box_.max;
        self
    }

    /// Makes this box empty, i.e. it encloses zero space in 3D.
    pub fn make_empty(&mut self) -> &mut Self {
        self.min = Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        self.max = Vector3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        self
    }

    /// Returns `true` if this box includes zero points within its bounds.
    ///
    /// A box with equal lower and upper bounds still includes one point, the
    /// one both bounds share.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        // This is a more robust check for empty than (volume <= 0) because
        // volume can get positive with two negative axes.
        self.max.x < self.min.x || self.max.y < self.min.y || self.max.z < self.min.z
    }

    /// Returns the center point of this box.
    pub fn get_center<'a>(&self, target: &'a mut Vector3) -> &'a mut Vector3 {
        if self.is_empty() {
            *target = Vector3::new(0.0, 0.0, 0.0);
        } else {
            *target = self
                .min
                .add_vectors(&self.min, &self.max)
                .multiply_scalar(0.5);
        }
        target
    }

    /// Returns the dimensions of this box.
    pub fn get_size<'a>(&self, target: &'a mut Vector3) -> &'a mut Vector3 {
        if self.is_empty() {
            *target = Vector3::new(0.0, 0.0, 0.0);
        } else {
            *target = self.max.sub_vectors(&self.max, &self.min);
        }
        target
    }

    /// Expands the boundaries of this box to include `point`.
    pub fn expand_by_point(&mut self, point: &Vector3) -> &mut Self {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
        self
    }

    /// Expands this box equilaterally by the given vector.
    pub fn expand_by_vector(&mut self, vector: &Vector3) -> &mut Self {
        self.min = self.min.sub(vector);
        self.max = self.max.add(vector);
        self
    }

    /// Expands each dimension of the box by the given scalar.
    ///
    /// If negative, the dimensions of the box will be contracted.
    pub fn expand_by_scalar(&mut self, scalar: f32) -> &mut Self {
        self.min = self.min.add_scalar(-scalar);
        self.max = self.max.add_scalar(scalar);
        self
    }

    /// Returns `true` if `point` lies within or on the boundaries of this box.
    #[must_use]
    pub fn contains_point(&self, point: &Vector3) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z
    }

    /// Returns `true` if this bounding box includes the entirety of `box_`.
    ///
    /// If this box and the given one are identical, this function also returns
    /// `true`.
    #[must_use]
    pub fn contains_box(&self, box_: &Box3) -> bool {
        self.min.x <= box_.min.x
            && box_.max.x <= self.max.x
            && self.min.y <= box_.min.y
            && box_.max.y <= self.max.y
            && self.min.z <= box_.min.z
            && box_.max.z <= self.max.z
    }

    /// Returns `true` if this bounding box includes the entirety of `sphere`.
    ///
    /// This is a contract extension: three.js r188 only provides
    /// [`Box3::intersects_sphere`].
    #[must_use]
    pub fn contains_sphere(&self, sphere: &Sphere) -> bool {
        if self.is_empty() || sphere.is_empty() {
            return false;
        }

        let mut bounding_box = Box3::default();
        let _ = sphere.get_bounding_box(&mut bounding_box);
        self.contains_box(&bounding_box)
    }

    /// Returns `point` as a proportion of this box's width, height and depth.
    ///
    /// This can potentially have a divide by zero if the box has a size
    /// dimension of 0.
    pub fn get_parameter<'a>(&self, point: &Vector3, target: &'a mut Vector3) -> &'a mut Vector3 {
        *target = Vector3::new(
            (point.x - self.min.x) / (self.max.x - self.min.x),
            (point.y - self.min.y) / (self.max.y - self.min.y),
            (point.z - self.min.z) / (self.max.z - self.min.z),
        );
        target
    }

    /// Returns `true` if `box_` intersects with this bounding box.
    #[must_use]
    pub fn intersects_box(&self, box_: &Box3) -> bool {
        // Using 6 splitting planes to rule out intersections.
        box_.max.x >= self.min.x
            && box_.min.x <= self.max.x
            && box_.max.y >= self.min.y
            && box_.min.y <= self.max.y
            && box_.max.z >= self.min.z
            && box_.min.z <= self.max.z
    }

    /// Returns `true` if `sphere` intersects with this bounding box.
    #[must_use]
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        if sphere.is_empty() {
            return false;
        }

        // Find the point on the AABB closest to the sphere center.
        let closest = sphere.center.clamp(&self.min, &self.max);

        // If that point is inside the sphere, the AABB and sphere intersect.
        closest.distance_to_squared(&sphere.center) <= sphere.radius * sphere.radius
    }

    /// Returns `true` if `plane` intersects with this bounding box.
    #[must_use]
    pub fn intersects_plane(&self, plane: &Plane) -> bool {
        // We compute the minimum and maximum dot product values. If those
        // values are on the same side (back or front) of the plane, then there
        // is no intersection.
        let mut min;
        let mut max;

        if plane.normal.x > 0.0 {
            min = plane.normal.x * self.min.x;
            max = plane.normal.x * self.max.x;
        } else {
            min = plane.normal.x * self.max.x;
            max = plane.normal.x * self.min.x;
        }

        if plane.normal.y > 0.0 {
            min += plane.normal.y * self.min.y;
            max += plane.normal.y * self.max.y;
        } else {
            min += plane.normal.y * self.max.y;
            max += plane.normal.y * self.min.y;
        }

        if plane.normal.z > 0.0 {
            min += plane.normal.z * self.min.z;
            max += plane.normal.z * self.max.z;
        } else {
            min += plane.normal.z * self.max.z;
            max += plane.normal.z * self.min.z;
        }

        min <= -plane.constant && max >= -plane.constant
    }

    /// Returns `true` if `triangle` intersects with this bounding box.
    ///
    /// This is the separating-axis theorem (SAT) test from three.js.
    #[must_use]
    pub fn intersects_triangle(&self, triangle: &Triangle) -> bool {
        if self.is_empty() {
            return false;
        }

        // Compute box center and extents.
        let mut center = Vector3::ZERO;
        let _ = self.get_center(&mut center);
        let extents = self.max.sub_vectors(&self.max, &center);

        // Translate triangle to AABB origin.
        let v0 = triangle.a.sub_vectors(&triangle.a, &center);
        let v1 = triangle.b.sub_vectors(&triangle.b, &center);
        let v2 = triangle.c.sub_vectors(&triangle.c, &center);

        // Test 3 face normals from the AABB.
        let aabb_axes = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if !sat_for_axes(&aabb_axes, &v0, &v1, &v2, &extents) {
            return false;
        }

        // Compute edge vectors for the triangle.
        let f0 = v1.sub_vectors(&v1, &v0);
        let f1 = v2.sub_vectors(&v2, &v1);
        let f2 = v0.sub_vectors(&v0, &v2);

        // Test against axes that are given by cross product combinations of
        // the edges of the triangle and the edges of the AABB.
        let axes = [
            0.0, -f0.z, f0.y, 0.0, -f1.z, f1.y, 0.0, -f2.z, f2.y, f0.z, 0.0, -f0.x, f1.z, 0.0,
            -f1.x, f2.z, 0.0, -f2.x, -f0.y, f0.x, 0.0, -f1.y, f1.x, 0.0, -f2.y, f2.x, 0.0,
        ];
        if !sat_for_axes(&axes, &v0, &v1, &v2, &extents) {
            return false;
        }

        // Finally test the face normal of the triangle.
        let triangle_normal = f0.cross_vectors(&f0, &f1);
        let axes = [triangle_normal.x, triangle_normal.y, triangle_normal.z];

        sat_for_axes(&axes, &v0, &v1, &v2, &extents)
    }

    /// Clamps `point` within the bounds of this box.
    pub fn clamp_point<'a>(&self, point: &Vector3, target: &'a mut Vector3) -> &'a mut Vector3 {
        *target = (*point).clamp(&self.min, &self.max);
        target
    }

    /// Returns the euclidean distance from any edge of this box to `point`.
    ///
    /// If `point` lies inside of this box, the distance will be `0`.
    #[must_use]
    pub fn distance_to_point(&self, point: &Vector3) -> f32 {
        let clamped = (*point).clamp(&self.min, &self.max);
        clamped.distance_to(point)
    }

    /// Returns a bounding sphere that encloses this bounding box.
    pub fn get_bounding_sphere<'a>(&self, target: &'a mut Sphere) -> &'a mut Sphere {
        if self.is_empty() {
            let _ = target.make_empty();
        } else {
            let mut center = Vector3::ZERO;
            let _ = self.get_center(&mut center);
            target.center = center;
            let size = self.max.sub_vectors(&self.max, &self.min);
            target.radius = size.length() * 0.5;
        }

        target
    }

    /// Computes the intersection of this bounding box and `box_`.
    ///
    /// If there is no overlap, makes this box fully empty (not slightly empty
    /// with non-infinite values that would cause subsequent intersections to
    /// erroneously return valid values).
    pub fn intersect(&mut self, box_: &Box3) -> &mut Self {
        self.min = self.min.max(&box_.min);
        self.max = self.max.min(&box_.max);

        if self.is_empty() {
            let _ = self.make_empty();
        }

        self
    }

    /// Computes the union of this box and `box_`.
    pub fn union(&mut self, box_: &Box3) -> &mut Self {
        self.min = self.min.min(&box_.min);
        self.max = self.max.max(&box_.max);
        self
    }

    /// Transforms this bounding box by the given 4x4 transformation matrix.
    ///
    /// The transform of an empty box is an empty box.
    pub fn apply_matrix4(&mut self, matrix: &Matrix4) -> &mut Self {
        // Transform of an empty box is an empty box.
        if self.is_empty() {
            return self;
        }

        // NOTE: I am using a binary pattern to specify all 2^3 combinations
        // below.
        let mut points = [Vector3::ZERO; 8];
        points[0] =
            apply_matrix4_to_point(&Vector3::new(self.min.x, self.min.y, self.min.z), matrix); // 000
        points[1] =
            apply_matrix4_to_point(&Vector3::new(self.min.x, self.min.y, self.max.z), matrix); // 001
        points[2] =
            apply_matrix4_to_point(&Vector3::new(self.min.x, self.max.y, self.min.z), matrix); // 010
        points[3] =
            apply_matrix4_to_point(&Vector3::new(self.min.x, self.max.y, self.max.z), matrix); // 011
        points[4] =
            apply_matrix4_to_point(&Vector3::new(self.max.x, self.min.y, self.min.z), matrix); // 100
        points[5] =
            apply_matrix4_to_point(&Vector3::new(self.max.x, self.min.y, self.max.z), matrix); // 101
        points[6] =
            apply_matrix4_to_point(&Vector3::new(self.max.x, self.max.y, self.min.z), matrix); // 110
        points[7] =
            apply_matrix4_to_point(&Vector3::new(self.max.x, self.max.y, self.max.z), matrix); // 111

        let _ = self.set_from_points(&points);

        self
    }

    /// Adds `offset` to both the upper and lower bounds of this bounding box.
    pub fn translate(&mut self, offset: &Vector3) -> &mut Self {
        self.min = self.min.add(offset);
        self.max = self.max.add(offset);
        self
    }

    /// Returns `true` if this bounding box is equal to `box_`.
    #[must_use]
    pub fn equals(&self, box_: &Box3) -> bool {
        box_.min.equals(&self.min) && box_.max.equals(&self.max)
    }
}

/// Upstream `Vector3::applyMatrix4` (with the perspective divide).
///
/// The contract's [`Vector3::apply_matrix4`] deliberately omits the divide
/// (see `vector3.rs`), so `Box3::apply_matrix4` — which is 1:1 with upstream
/// `Box3.applyMatrix4` — inlines it here.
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

/// The SAT inner loop from three.js `Box3.intersectsTriangle`.
fn sat_for_axes(axes: &[f32], v0: &Vector3, v1: &Vector3, v2: &Vector3, extents: &Vector3) -> bool {
    let mut i = 0;
    while i + 3 <= axes.len() {
        let test_axis = Vector3::new(axes[i], axes[i + 1], axes[i + 2]);

        // Project the AABB onto the separating axis.
        let r = extents.x * test_axis.x.abs()
            + extents.y * test_axis.y.abs()
            + extents.z * test_axis.z.abs();

        // Project all 3 vertices of the triangle onto the separating axis.
        let p0 = v0.dot(&test_axis);
        let p1 = v1.dot(&test_axis);
        let p2 = v2.dot(&test_axis);

        // Actual test: see if either of the most extreme of the triangle
        // points intersects r.
        if (-p0.max(p1).max(p2)).max(p0.min(p1).min(p2)) > r {
            // Points of the projected triangle are outside the projected
            // half-length of the AABB: the axis is separating.
            return false;
        }

        i += 3;
    }

    true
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

    fn test_box() -> Box3 {
        Box3::new(Vector3::new(-1.0, -2.0, -3.0), Vector3::new(3.0, 4.0, 5.0))
    }

    fn test_points() -> [Vector3; 4] {
        [
            Vector3::new(1.0, 2.0, 3.0),
            Vector3::new(3.0, 4.0, 5.0),
            Vector3::new(-1.0, -2.0, -3.0),
            Vector3::new(0.0, 0.0, 0.0),
        ]
    }

    #[test]
    fn box3_set_from_points() {
        let points = test_points();
        let mut b = Box3::default();
        let _ = b.set_from_points(&points);
        assert_vec3(&b.min, [-1.0, -2.0, -3.0]);
        assert_vec3(&b.max, [3.0, 4.0, 5.0]);

        // Also accepts owned arrays, Vecs and plain iterators.
        let mut b2 = Box3::default();
        let _ = b2.set_from_points(points);
        assert_eq!(b, b2);

        let mut b3 = Box3::default();
        let _ = b3.set_from_points(points.iter().copied());
        assert_eq!(b, b3);

        // set_from_array uses the same flat layout as three.js.
        let mut b4 = Box3::default();
        let _ = b4.set_from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0, -3.0]);
        assert_vec3(&b4.min, [-1.0, -2.0, -3.0]);
        assert_vec3(&b4.max, [4.0, 5.0, 6.0]);

        // Empty input produces an empty box.
        let mut b5 = Box3::default();
        let _ = b5.set_from_points(Vec::<Vector3>::new());
        assert!(b5.is_empty());
    }

    #[test]
    fn box3_contains_point_box_sphere() {
        let b = test_box();
        let sphere = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 2.0);

        // Hard-coded three.js r188 results.
        assert!(b.contains_point(&Vector3::new(1.0, 2.0, 3.0)));
        assert!(!b.contains_point(&Vector3::new(5.0, 5.0, 5.0)));

        let b2 = Box3::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 2.0, 2.0));
        assert!(b.contains_box(&b2));
        assert!(!b.contains_box(&Box3::new(
            Vector3::new(-5.0, -5.0, -5.0),
            Vector3::new(5.0, 5.0, 5.0)
        )));

        assert!(b.intersects_box(&b2));
        assert!(!b.intersects_box(&Box3::new(
            Vector3::new(10.0, 10.0, 10.0),
            Vector3::new(20.0, 20.0, 20.0)
        )));

        assert!(b.intersects_sphere(&sphere));
        assert!(!b.intersects_sphere(&Sphere::new(Vector3::new(100.0, 0.0, 0.0), 2.0)));

        // contains_sphere is the exact dual of intersects_sphere.
        assert!(b.contains_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0)));
        assert!(!b.contains_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 100.0)));
        assert!(!b.contains_sphere(&Sphere::new(Vector3::new(100.0, 0.0, 0.0), 1.0)));
    }

    #[test]
    fn box3_intersects_sphere() {
        let b = test_box();

        // Sphere centered inside the box.
        assert!(b.intersects_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 0.5)));

        // Sphere outside but touching the box.
        assert!(b.intersects_sphere(&Sphere::new(Vector3::new(3.0, 4.0, 5.0), 0.0)));

        // Sphere just outside the box.
        assert!(!b.intersects_sphere(&Sphere::new(Vector3::new(3.0 + 1e-3, 4.0, 5.0), 0.0)));

        // Empty spheres never intersect.
        assert!(!b.intersects_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), -1.0)));

        // A sphere that contains the whole box intersects it.
        assert!(b.intersects_sphere(&Sphere::new(Vector3::new(0.0, 0.0, 0.0), 100.0)));
    }

    #[test]
    fn box3_apply_matrix4() {
        let b = test_box();

        // Translation.
        let translation = Matrix4::make_translation(1.0, 2.0, 3.0);
        let mut translated = b;
        let _ = translated.apply_matrix4(&translation);
        assert_vec3(&translated.min, [0.0, 0.0, 0.0]);
        assert_vec3(&translated.max, [4.0, 6.0, 8.0]);

        // Rotation (90 degrees about Z).
        let rotation = Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2);
        let mut rotated = b;
        let _ = rotated.apply_matrix4(&rotation);
        assert_vec3(&rotated.min, [-4.0, -1.0, -3.0]);
        assert_vec3(&rotated.max, [2.0, 3.0, 5.0]);

        // Scale.
        let scale = Matrix4::make_scale(2.0, 3.0, 4.0);
        let mut scaled = b;
        let _ = scaled.apply_matrix4(&scale);
        assert_vec3(&scaled.min, [-2.0, -6.0, -12.0]);
        assert_vec3(&scaled.max, [6.0, 12.0, 20.0]);

        // Perspective projection (hard-coded three.js r188 results).
        let perspective = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let mut projected = b;
        let _ = projected.apply_matrix4(&perspective);
        assert_vec3(&projected.min, [-0.06, -0.08, 0.935268602]);
        assert_vec3(&projected.max, [0.1, 0.133333333, 1.042042042]);

        // The transform of an empty box is an empty box.
        let mut empty = Box3::default();
        let _ = empty.apply_matrix4(&translation);
        assert!(empty.is_empty());
    }

    #[test]
    fn box3_get_bounding_sphere() {
        let b = test_box();
        let mut sphere = Sphere::new(Vector3::new(9.0, 9.0, 9.0), 9.0);
        let _ = b.get_bounding_sphere(&mut sphere);
        assert_vec3(&sphere.center, [1.0, 1.0, 1.0]);
        assert_close(sphere.radius, 5.385164807134504);

        // An empty box produces an empty sphere.
        let mut empty_sphere = Sphere::new(Vector3::new(9.0, 9.0, 9.0), 9.0);
        let _ = Box3::default().get_bounding_sphere(&mut empty_sphere);
        assert!(empty_sphere.is_empty());
        assert_eq!(empty_sphere.radius, -1.0);
        assert_vec3(&empty_sphere.center, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn box3_clamp_point_distance() {
        let b = test_box();

        let mut clamped = Vector3::ZERO;
        let _ = b.clamp_point(&Vector3::new(5.0, -5.0, 0.0), &mut clamped);
        assert_vec3(&clamped, [3.0, -2.0, 0.0]);

        assert_close(
            b.distance_to_point(&Vector3::new(5.0, 5.0, 5.0)),
            2.23606797749979,
        );
        assert_close(b.distance_to_point(&Vector3::new(0.0, 0.0, 0.0)), 0.0);

        let mut center = Vector3::ZERO;
        let _ = b.get_center(&mut center);
        assert_vec3(&center, [1.0, 1.0, 1.0]);

        let mut size = Vector3::ZERO;
        let _ = b.get_size(&mut size);
        assert_vec3(&size, [4.0, 6.0, 8.0]);

        let mut parameter = Vector3::ZERO;
        let _ = b.get_parameter(&Vector3::new(0.0, 0.0, 0.0), &mut parameter);
        assert_vec3(&parameter, [0.25, 1.0 / 3.0, 0.375]);
    }

    #[test]
    fn box3_union_intersect() {
        let b = test_box();

        let mut union = b;
        let _ = union.union(&Box3::new(
            Vector3::new(-10.0, 0.0, 0.0),
            Vector3::new(0.0, 10.0, 10.0),
        ));
        assert_vec3(&union.min, [-10.0, -2.0, -3.0]);
        assert_vec3(&union.max, [3.0, 10.0, 10.0]);

        let b2 = Box3::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 2.0, 2.0));
        let mut intersection = b;
        let _ = intersection.intersect(&b2);
        assert_vec3(&intersection.min, [0.0, 0.0, 0.0]);
        assert_vec3(&intersection.max, [2.0, 2.0, 2.0]);

        let mut empty = b;
        let _ = empty.intersect(&Box3::new(
            Vector3::new(10.0, 10.0, 10.0),
            Vector3::new(20.0, 20.0, 20.0),
        ));
        assert!(empty.is_empty());

        let mut translated = b;
        let _ = translated.translate(&Vector3::new(1.0, 1.0, 1.0));
        assert_vec3(&translated.min, [0.0, -1.0, -2.0]);
        assert_vec3(&translated.max, [4.0, 5.0, 6.0]);

        let mut expanded_point = b;
        let _ = expanded_point.expand_by_point(&Vector3::new(-5.0, -5.0, -5.0));
        let _ = expanded_point.expand_by_point(&Vector3::new(5.0, 5.0, 5.0));
        assert_vec3(&expanded_point.min, [-5.0, -5.0, -5.0]);
        assert_vec3(&expanded_point.max, [5.0, 5.0, 5.0]);

        let mut expanded_vector = b;
        let _ = expanded_vector.expand_by_vector(&Vector3::new(1.0, 2.0, 3.0));
        assert_vec3(&expanded_vector.min, [-2.0, -4.0, -6.0]);
        assert_vec3(&expanded_vector.max, [4.0, 6.0, 8.0]);

        let mut expanded_scalar = b;
        let _ = expanded_scalar.expand_by_scalar(2.0);
        assert_vec3(&expanded_scalar.min, [-3.0, -4.0, -5.0]);
        assert_vec3(&expanded_scalar.max, [5.0, 6.0, 7.0]);

        let mut center_size = Box3::default();
        let _ = center_size
            .set_from_center_and_size(&Vector3::new(1.0, 1.0, 1.0), &Vector3::new(4.0, 6.0, 8.0));
        assert_vec3(&center_size.min, [-1.0, -2.0, -3.0]);
        assert_vec3(&center_size.max, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn box3_intersects_plane_and_triangle() {
        let b = test_box();

        let plane = Plane::new(Vector3::new(0.0, 1.0, 0.0), 0.0);
        assert!(b.intersects_plane(&plane));
        assert!(!b.intersects_plane(&Plane::new(Vector3::new(0.0, 1.0, 0.0), 100.0)));

        // A triangle straddling the box.
        let triangle = Triangle::new(
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
        );
        assert!(b.intersects_triangle(&triangle));

        // A triangle far outside the box.
        let far = Triangle::new(
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(11.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 1.0),
        );
        assert!(!b.intersects_triangle(&far));

        // An empty box never intersects.
        assert!(!Box3::default().intersects_triangle(&triangle));
    }

    #[test]
    fn box3_set_from_object() {
        // A mock scene graph:
        //   root (identity)      -> points (0,0,0)..(1,1,1)
        //   +- child (translate) -> points (10,10,10)..(11,11,11)
        let child = MockNode {
            matrix: Matrix4::make_translation(10.0, 10.0, 10.0),
            points: vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 1.0)],
            bbox: Some(Box3::new(
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 1.0, 1.0),
            )),
            children: Vec::new(),
        };
        let root = MockNode {
            matrix: Matrix4::new(),
            points: vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 1.0)],
            bbox: Some(Box3::new(
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 1.0, 1.0),
            )),
            children: vec![child],
        };

        // Precise traversal transforms every vertex by its world matrix.
        let mut precise = Box3::default();
        let _ = precise.set_from_object(&root, true);
        assert_vec3(&precise.min, [0.0, 0.0, 0.0]);
        assert_vec3(&precise.max, [11.0, 11.0, 11.0]);

        // Conservative traversal unions the transformed bounding boxes.
        let mut conservative = Box3::default();
        let _ = conservative.set_from_object(&root, false);
        assert_vec3(&conservative.min, [0.0, 0.0, 0.0]);
        assert_vec3(&conservative.max, [11.0, 11.0, 11.0]);

        // A node without geometry contributes nothing.
        let empty = MockNode {
            matrix: Matrix4::new(),
            points: Vec::new(),
            bbox: None,
            children: Vec::new(),
        };
        let mut nothing = Box3::default();
        let _ = nothing.set_from_object(&empty, true);
        assert!(nothing.is_empty());
        let mut nothing = Box3::default();
        let _ = nothing.set_from_object(&empty, false);
        assert!(nothing.is_empty());
    }

    #[test]
    fn box3_empty_equals_copy() {
        let empty = Box3::default();
        assert!(empty.is_empty());
        let mut center = Vector3::new(9.0, 9.0, 9.0);
        let _ = empty.get_center(&mut center);
        assert_vec3(&center, [0.0, 0.0, 0.0]);
        let mut size = Vector3::new(9.0, 9.0, 9.0);
        let _ = empty.get_size(&mut size);
        assert_vec3(&size, [0.0, 0.0, 0.0]);

        let b = test_box();
        let mut copy = Box3::default();
        let _ = copy.copy(&b);
        assert!(copy.equals(&b));
        assert!(!copy.equals(&Box3::default()));

        let mut set = Box3::default();
        let _ = set.set(&b.min, &b.max);
        assert_eq!(set, b);

        // A degenerate box is not empty.
        let point = Box3::new(Vector3::new(1.0, 1.0, 1.0), Vector3::new(1.0, 1.0, 1.0));
        assert!(!point.is_empty());
        assert!(point.contains_point(&Vector3::new(1.0, 1.0, 1.0)));
    }

    #[test]
    fn box3_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Box3>(), 24);
        assert_eq!(align_of::<Box3>(), 4);
        assert_eq!(bytemuck::bytes_of(&Box3::default()).len(), 24);
        let zero = Box3::zeroed();
        assert_eq!(zero.min, Vector3::ZERO);
        assert_eq!(zero.max, Vector3::ZERO);
    }

    /// A minimal scene-graph node used to exercise [`Box3::set_from_object`].
    struct MockNode {
        matrix: Matrix4,
        points: Vec<Vector3>,
        bbox: Option<Box3>,
        children: Vec<MockNode>,
    }

    impl BoundsObject for MockNode {
        fn matrix_world(&self) -> &Matrix4 {
            &self.matrix
        }

        fn geometry_points(&self) -> Option<&[Vector3]> {
            Some(&self.points)
        }

        fn bounding_box(&self) -> Option<&Box3> {
            self.bbox.as_ref()
        }

        fn visit_children(&self, f: &mut dyn FnMut(&dyn BoundsObject)) {
            for child in &self.children {
                f(child);
            }
        }
    }
}
