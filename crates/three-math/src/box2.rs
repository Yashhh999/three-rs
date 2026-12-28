//! 2D axis-aligned bounding box — 1:1 port of three.js r188
//! [`Box2.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Box2.js).
//!
//! ```
//! use three_math::{Box2, Vector2};
//!
//! let box_ = Box2::new(Vector2::new(0.0, 0.0), Vector2::new(1.0, 1.0));
//! assert!(box_.contains_point(&Vector2::new(0.5, 0.5)));
//! assert!(!box_.contains_point(&Vector2::new(2.0, 2.0)));
//! ```

use std::borrow::Borrow;

use bytemuck::{Pod, Zeroable};

use crate::vector2::Vector2;

/// An axis-aligned bounding box (AABB) in 2D space.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Box2 {
    /// The lower boundary of the box.
    pub min: Vector2,
    /// The upper boundary of the box.
    pub max: Vector2,
}

// SAFETY: `Box2` is `#[repr(C)]` with two `Vector2` fields (16 bytes, no
// padding) and every bit pattern is a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Box2 {}

// SAFETY: The all-zero bit pattern is a degenerate box at the origin
// (`min == max == (0, 0)`), a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Box2 {}

impl Default for Box2 {
    fn default() -> Self {
        Self {
            min: Vector2::new(f32::INFINITY, f32::INFINITY),
            max: Vector2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }
}

impl Box2 {
    /// Constructs a new bounding box from the lower and upper boundaries.
    #[must_use]
    pub fn new(min: Vector2, max: Vector2) -> Self {
        Self { min, max }
    }

    /// Sets the lower and upper boundaries of this box.
    ///
    /// This only copies the values from the given objects.
    pub fn set(&mut self, min: &Vector2, max: &Vector2) -> &mut Self {
        self.min = *min;
        self.max = *max;
        self
    }

    /// Sets the upper and lower bounds of this box so it encloses the given
    /// points.
    pub fn set_from_points<P, I>(&mut self, points: I) -> &mut Self
    where
        P: Borrow<Vector2>,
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

    /// Centers this box on `center` and sets its width and height to `size`.
    pub fn set_from_center_and_size(&mut self, center: &Vector2, size: &Vector2) -> &mut Self {
        let half_size = (*size).multiply_scalar(0.5);
        self.min = (*center).sub(&half_size);
        self.max = (*center).add(&half_size);
        self
    }

    /// Copies the values of `box_` into this instance.
    pub fn copy(&mut self, box_: &Box2) -> &mut Self {
        self.min = box_.min;
        self.max = box_.max;
        self
    }

    /// Makes this box empty, i.e. it encloses zero space in 2D.
    pub fn make_empty(&mut self) -> &mut Self {
        self.min = Vector2::new(f32::INFINITY, f32::INFINITY);
        self.max = Vector2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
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
        self.max.x < self.min.x || self.max.y < self.min.y
    }

    /// Returns the center point of this box.
    pub fn get_center<'a>(&self, target: &'a mut Vector2) -> &'a mut Vector2 {
        if self.is_empty() {
            *target = Vector2::new(0.0, 0.0);
        } else {
            *target = self
                .min
                .add_vectors(&self.min, &self.max)
                .multiply_scalar(0.5);
        }
        target
    }

    /// Returns the dimensions of this box.
    pub fn get_size<'a>(&self, target: &'a mut Vector2) -> &'a mut Vector2 {
        if self.is_empty() {
            *target = Vector2::new(0.0, 0.0);
        } else {
            *target = self.max.sub_vectors(&self.max, &self.min);
        }
        target
    }

    /// Expands the boundaries of this box to include `point`.
    pub fn expand_by_point(&mut self, point: &Vector2) -> &mut Self {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
        self
    }

    /// Expands this box equilaterally by the given vector.
    pub fn expand_by_vector(&mut self, vector: &Vector2) -> &mut Self {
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
    pub fn contains_point(&self, point: &Vector2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }

    /// Returns `true` if this bounding box includes the entirety of `box_`.
    ///
    /// If this box and the given one are identical, this function also returns
    /// `true`.
    #[must_use]
    pub fn contains_box(&self, box_: &Box2) -> bool {
        self.min.x <= box_.min.x
            && box_.max.x <= self.max.x
            && self.min.y <= box_.min.y
            && box_.max.y <= self.max.y
    }

    /// Returns `point` as a proportion of this box's width and height.
    ///
    /// This can potentially have a divide by zero if the box has a size
    /// dimension of 0.
    pub fn get_parameter<'a>(&self, point: &Vector2, target: &'a mut Vector2) -> &'a mut Vector2 {
        *target = Vector2::new(
            (point.x - self.min.x) / (self.max.x - self.min.x),
            (point.y - self.min.y) / (self.max.y - self.min.y),
        );
        target
    }

    /// Returns `true` if `box_` intersects with this bounding box.
    #[must_use]
    pub fn intersects_box(&self, box_: &Box2) -> bool {
        // Using 4 splitting planes to rule out intersections.
        box_.max.x >= self.min.x
            && box_.min.x <= self.max.x
            && box_.max.y >= self.min.y
            && box_.min.y <= self.max.y
    }

    /// Clamps `point` within the bounds of this box.
    pub fn clamp_point<'a>(&self, point: &Vector2, target: &'a mut Vector2) -> &'a mut Vector2 {
        *target = (*point).clamp(&self.min, &self.max);
        target
    }

    /// Returns the euclidean distance from any edge of this box to `point`.
    ///
    /// If `point` lies inside of this box, the distance will be `0`.
    #[must_use]
    pub fn distance_to_point(&self, point: &Vector2) -> f32 {
        let clamped = (*point).clamp(&self.min, &self.max);
        clamped.distance_to(point)
    }

    /// Computes the intersection of this bounding box and `box_`.
    ///
    /// If there is no overlap, makes this box empty.
    pub fn intersect(&mut self, box_: &Box2) -> &mut Self {
        self.min = self.min.max(&box_.min);
        self.max = self.max.min(&box_.max);

        if self.is_empty() {
            let _ = self.make_empty();
        }

        self
    }

    /// Computes the union of this box and `box_`.
    pub fn union(&mut self, box_: &Box2) -> &mut Self {
        self.min = self.min.min(&box_.min);
        self.max = self.max.max(&box_.max);
        self
    }

    /// Adds `offset` to both the upper and lower bounds of this bounding box.
    pub fn translate(&mut self, offset: &Vector2) -> &mut Self {
        self.min = self.min.add(offset);
        self.max = self.max.add(offset);
        self
    }

    /// Returns `true` if this bounding box is equal to `box_`.
    #[must_use]
    pub fn equals(&self, box_: &Box2) -> bool {
        box_.min.equals(&self.min) && box_.max.equals(&self.max)
    }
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

    fn assert_vec2(v: &Vector2, expected: [f32; 2]) {
        assert_close(v.x, expected[0]);
        assert_close(v.y, expected[1]);
    }

    fn test_box() -> Box2 {
        Box2::new(Vector2::new(-1.0, -2.0), Vector2::new(3.0, 4.0))
    }

    #[test]
    fn box2_contains_point_intersects_box() {
        let b = test_box();

        // Hard-coded three.js r188 results.
        assert!(b.contains_point(&Vector2::new(1.0, 2.0)));
        assert!(b.contains_point(&Vector2::new(3.0, 4.0)));
        assert!(!b.contains_point(&Vector2::new(5.0, 5.0)));
        assert!(!b.contains_point(&Vector2::new(-1.0001, 0.0)));

        assert!(b.contains_box(&Box2::new(Vector2::new(0.0, 0.0), Vector2::new(2.0, 2.0))));
        assert!(!b.contains_box(&Box2::new(Vector2::new(-5.0, -5.0), Vector2::new(5.0, 5.0))));

        assert!(b.intersects_box(&Box2::new(Vector2::new(2.0, 2.0), Vector2::new(4.0, 4.0))));
        assert!(!b.intersects_box(&Box2::new(Vector2::new(5.0, 5.0), Vector2::new(6.0, 6.0))));

        // Touching edges count as intersecting.
        assert!(b.intersects_box(&Box2::new(Vector2::new(3.0, 4.0), Vector2::new(5.0, 5.0))));
    }

    #[test]
    fn box2_set_from_points() {
        let points = [
            Vector2::new(1.0, 2.0),
            Vector2::new(3.0, 4.0),
            Vector2::new(-1.0, -2.0),
            Vector2::new(0.0, 0.0),
        ];
        let mut b = Box2::default();
        let _ = b.set_from_points(&points);
        assert_eq!(b.min, Vector2::new(-1.0, -2.0));
        assert_eq!(b.max, Vector2::new(3.0, 4.0));

        // Also accepts Vec and plain iterators of owned values.
        let mut b2 = Box2::default();
        let _ = b2.set_from_points(points);
        assert_eq!(b, b2);

        let mut b3 = Box2::default();
        let _ = b3.set_from_points(points.iter().copied());
        assert_eq!(b, b3);

        // Empty input produces an empty box.
        let mut b4 = Box2::default();
        let _ = b4.set_from_points(Vec::<Vector2>::new());
        assert!(b4.is_empty());
    }

    #[test]
    fn box2_center_size_parameter() {
        let b = test_box();

        let mut center = Vector2::ZERO;
        let _ = b.get_center(&mut center);
        assert_vec2(&center, [1.0, 1.0]);

        let mut size = Vector2::ZERO;
        let _ = b.get_size(&mut size);
        assert_vec2(&size, [4.0, 6.0]);

        let mut parameter = Vector2::ZERO;
        let _ = b.get_parameter(&Vector2::new(0.0, 0.0), &mut parameter);
        assert_vec2(&parameter, [0.25, 1.0 / 3.0]);

        let mut clamped = Vector2::ZERO;
        let _ = b.clamp_point(&Vector2::new(5.0, -5.0), &mut clamped);
        assert_vec2(&clamped, [3.0, -2.0]);

        assert_close(
            b.distance_to_point(&Vector2::new(5.0, 5.0)),
            2.23606797749979,
        );
        assert_close(b.distance_to_point(&Vector2::new(0.0, 0.0)), 0.0);
    }

    #[test]
    fn box2_union_intersect_translate_expand() {
        let b = test_box();

        let mut union = b;
        let _ = union.union(&Box2::new(
            Vector2::new(-10.0, 0.0),
            Vector2::new(0.0, 10.0),
        ));
        assert_vec2(&union.min, [-10.0, -2.0]);
        assert_vec2(&union.max, [3.0, 10.0]);

        let mut intersection = b;
        let _ = intersection.intersect(&Box2::new(Vector2::new(0.0, 0.0), Vector2::new(2.0, 2.0)));
        assert_vec2(&intersection.min, [0.0, 0.0]);
        assert_vec2(&intersection.max, [2.0, 2.0]);

        let mut empty = b;
        let _ = empty.intersect(&Box2::new(
            Vector2::new(10.0, 10.0),
            Vector2::new(20.0, 20.0),
        ));
        assert!(empty.is_empty());

        let mut translated = b;
        let _ = translated.translate(&Vector2::new(1.0, 1.0));
        assert_vec2(&translated.min, [0.0, -1.0]);
        assert_vec2(&translated.max, [4.0, 5.0]);

        let mut expanded_point = b;
        let _ = expanded_point.expand_by_point(&Vector2::new(-5.0, -5.0));
        let _ = expanded_point.expand_by_point(&Vector2::new(5.0, 5.0));
        assert_vec2(&expanded_point.min, [-5.0, -5.0]);
        assert_vec2(&expanded_point.max, [5.0, 5.0]);

        let mut expanded_vector = b;
        let _ = expanded_vector.expand_by_vector(&Vector2::new(1.0, 2.0));
        assert_vec2(&expanded_vector.min, [-2.0, -4.0]);
        assert_vec2(&expanded_vector.max, [4.0, 6.0]);

        let mut expanded_scalar = b;
        let _ = expanded_scalar.expand_by_scalar(2.0);
        assert_vec2(&expanded_scalar.min, [-3.0, -4.0]);
        assert_vec2(&expanded_scalar.max, [5.0, 6.0]);

        let mut center_size = Box2::default();
        let _ =
            center_size.set_from_center_and_size(&Vector2::new(1.0, 1.0), &Vector2::new(4.0, 6.0));
        assert_vec2(&center_size.min, [-1.0, -2.0]);
        assert_vec2(&center_size.max, [3.0, 4.0]);
    }

    #[test]
    fn box2_empty_and_equals() {
        let empty = Box2::default();
        assert!(empty.is_empty());
        let mut center = Vector2::new(9.0, 9.0);
        let _ = empty.get_center(&mut center);
        assert_vec2(&center, [0.0, 0.0]);
        let mut size = Vector2::new(9.0, 9.0);
        let _ = empty.get_size(&mut size);
        assert_vec2(&size, [0.0, 0.0]);

        let b = test_box();
        let mut copy = Box2::default();
        let _ = copy.copy(&b);
        assert!(copy.equals(&b));
        assert!(!copy.equals(&Box2::default()));

        let mut set = Box2::default();
        let _ = set.set(&b.min, &b.max);
        assert_eq!(set, b);

        // A degenerate box is not empty.
        let point = Box2::new(Vector2::new(1.0, 1.0), Vector2::new(1.0, 1.0));
        assert!(!point.is_empty());
        assert!(point.contains_point(&Vector2::new(1.0, 1.0)));
    }

    #[test]
    fn box2_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Box2>(), 16);
        assert_eq!(align_of::<Box2>(), 4);
        assert_eq!(bytemuck::bytes_of(&Box2::default()).len(), 16);
        let zero = Box2::zeroed();
        assert_eq!(zero.min, Vector2::ZERO);
        assert_eq!(zero.max, Vector2::ZERO);
    }
}
