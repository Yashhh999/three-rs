//! `Line3` — an analytical line segment in 3D space.
//!
//! 1:1 port of Three.js r188
//! [`Line3`](https://github.com/mrdoob/three.js/blob/dev/src/math/Line3.js).
//!
//! Every method is functional: it borrows `self` and returns a new value,
//! matching the `Copy` value-type convention of this crate. The JavaScript
//! mutation target arguments are therefore omitted and the result is returned
//! instead.

use bytemuck::{Pod, Zeroable};

use crate::matrix4::Matrix4;
use crate::vector3::Vector3;

/// An analytical line segment in 3D space represented by a start and end point.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Line3 {
    /// Start of the line segment.
    pub start: Vector3,
    /// End of the line segment.
    pub end: Vector3,
}

// SAFETY: `Line3` is `#[repr(C)]`, `Copy`, and contains only `Pod` fields with
// no padding, so it is safe to view as raw bytes.
#[allow(unsafe_code)]
unsafe impl Zeroable for Line3 {}
// SAFETY: same as above; all fields are `Pod`.
#[allow(unsafe_code)]
unsafe impl Pod for Line3 {}

impl Line3 {
    /// Constructs a new line segment from `start` and `end`.
    pub const fn new(start: Vector3, end: Vector3) -> Self {
        Self { start, end }
    }

    /// Sets the start and end values by copying the given vectors.
    pub fn set(&self, start: &Vector3, end: &Vector3) -> Self {
        Self {
            start: *start,
            end: *end,
        }
    }

    /// Copies the values of the given line segment.
    pub fn copy(&self, line: &Line3) -> Self {
        *line
    }

    /// Returns the center of the line segment.
    // `(a + b) * 0.5` is intentional: it mirrors JavaScript's `addVectors(...).multiplyScalar(0.5)`
    // exactly, rather than using `f32::midpoint` which may round differently.
    #[allow(clippy::manual_midpoint)]
    pub fn get_center(&self) -> Vector3 {
        Vector3 {
            x: (self.start.x + self.end.x) * 0.5,
            y: (self.start.y + self.end.y) * 0.5,
            z: (self.start.z + self.end.z) * 0.5,
        }
    }

    /// Returns the delta vector (`end - start`) of the line segment.
    pub fn delta(&self) -> Vector3 {
        Vector3 {
            x: self.end.x - self.start.x,
            y: self.end.y - self.start.y,
            z: self.end.z - self.start.z,
        }
    }

    /// Returns the squared Euclidean distance between the line's start and end point.
    pub fn distance_sq(&self) -> f32 {
        let dx = self.end.x - self.start.x;
        let dy = self.end.y - self.start.y;
        let dz = self.end.z - self.start.z;
        dx * dx + dy * dy + dz * dz
    }

    /// Returns the Euclidean distance between the line's start and end point.
    pub fn distance(&self) -> f32 {
        self.distance_sq().sqrt()
    }

    /// Returns a vector at position `t` along the line segment (`t` in `[0, 1]`).
    pub fn at(&self, t: f32) -> Vector3 {
        let d = self.delta();
        Vector3 {
            x: d.x * t + self.start.x,
            y: d.y * t + self.start.y,
            z: d.z * t + self.start.z,
        }
    }

    /// Returns the point parameter of the closest point on the line segment.
    ///
    /// When `clamp_to_line` is `true` the parameter is clamped to `[0, 1]`.
    pub fn closest_point_to_point_parameter(&self, point: &Vector3, clamp_to_line: bool) -> f32 {
        let spx = point.x - self.start.x;
        let spy = point.y - self.start.y;
        let spz = point.z - self.start.z;
        let sex = self.end.x - self.start.x;
        let sey = self.end.y - self.start.y;
        let sez = self.end.z - self.start.z;

        let start_end2 = sex * sex + sey * sey + sez * sez;
        if start_end2 == 0.0 {
            return 0.0;
        }

        let start_end_start_p = sex * spx + sey * spy + sez * spz;
        let mut t = start_end_start_p / start_end2;
        if clamp_to_line {
            t = clamp_f32(t, 0.0, 1.0);
        }
        t
    }

    /// Returns the closest point on the line segment to `point`.
    ///
    /// When `clamp_to_line` is `true` the result is clamped to the segment.
    pub fn closest_point_to_point(&self, point: &Vector3, clamp_to_line: bool) -> Vector3 {
        let t = self.closest_point_to_point_parameter(point, clamp_to_line);
        self.at(t)
    }

    /// Returns the squared distance between this line segment and `line`.
    pub fn distance_sq_to_line3(&self, line: &Line3) -> f32 {
        self.distance_sq_to_line3_points(line).0
    }

    /// Returns the squared distance between this line segment and `line`,
    /// together with the closest point on each segment.
    ///
    /// This is Ericson's algorithm (Real-Time Collision Detection, chapter 5.1.9).
    pub fn distance_sq_to_line3_points(&self, line: &Line3) -> (f32, Vector3, Vector3) {
        // from Real-Time Collision Detection by Christer Ericson, chapter 5.1.9
        const EPSILON: f32 = 1e-8 * 1e-8; // must be squared since we compare squared length

        let p1 = self.start;
        let p2 = line.start;
        let q1 = self.end;
        let q2 = line.end;

        // Direction vector of segment S1
        let d1x = q1.x - p1.x;
        let d1y = q1.y - p1.y;
        let d1z = q1.z - p1.z;
        // Direction vector of segment S2
        let d2x = q2.x - p2.x;
        let d2y = q2.y - p2.y;
        let d2z = q2.z - p2.z;
        // r = p1 - p2
        let rx = p1.x - p2.x;
        let ry = p1.y - p2.y;
        let rz = p1.z - p2.z;

        let a = d1x * d1x + d1y * d1y + d1z * d1z; // squared length of S1
        let e = d2x * d2x + d2y * d2y + d2z * d2z; // squared length of S2
        let f = d2x * rx + d2y * ry + d2z * rz;

        let mut s;
        let mut t;

        if a <= EPSILON && e <= EPSILON {
            // Both segments degenerate into points.
            let c1 = p1;
            let c2 = p2;
            return (distance_sq_between(&c1, &c2), c1, c2);
        }

        if a <= EPSILON {
            // First segment degenerates into a point.
            s = 0.0;
            t = clamp_f32(f / e, 0.0, 1.0);
        } else {
            let c = d1x * rx + d1y * ry + d1z * rz;
            if e <= EPSILON {
                // Second segment degenerates into a point.
                t = 0.0;
                s = clamp_f32(-c / a, 0.0, 1.0);
            } else {
                // The general nondegenerate case starts here.
                let b = d1x * d2x + d1y * d2y + d1z * d2z;
                let denom = a * e - b * b; // always nonnegative

                // If segments not parallel, compute closest point on L1 to L2 and
                // clamp to segment S1. Else pick arbitrary s (here 0).
                s = if denom == 0.0 {
                    0.0
                } else {
                    clamp_f32((b * f - c * e) / denom, 0.0, 1.0)
                };

                // Compute point on L2 closest to S1(s) using t = (b * s + f) / e.
                t = (b * s + f) / e;

                // If t in [0,1] done. Else clamp t, recompute s for the new value
                // of t using s = (t * b - c) / a and clamp s to [0, 1].
                if t < 0.0 {
                    t = 0.0;
                    s = clamp_f32(-c / a, 0.0, 1.0);
                } else if t > 1.0 {
                    t = 1.0;
                    s = clamp_f32((b - c) / a, 0.0, 1.0);
                }
            }
        }

        let c1 = Vector3 {
            x: p1.x + d1x * s,
            y: p1.y + d1y * s,
            z: p1.z + d1z * s,
        };
        let c2 = Vector3 {
            x: p2.x + d2x * t,
            y: p2.y + d2y * t,
            z: p2.z + d2z * t,
        };
        (distance_sq_between(&c1, &c2), c1, c2)
    }

    /// Applies a 4x4 transformation matrix to this line segment.
    pub fn apply_matrix4(&self, matrix: &Matrix4) -> Self {
        Self {
            start: apply_matrix4_to_point(&self.start, matrix),
            end: apply_matrix4_to_point(&self.end, matrix),
        }
    }

    /// Returns `true` if this line segment is equal to `line` (exact comparison).
    pub fn equals(&self, line: &Line3) -> bool {
        self.start == line.start && self.end == line.end
    }
}

/// Clamps `value` into `[min, max]` with JavaScript `Math.max(min, Math.min(max, value))` semantics.
fn clamp_f32(value: f32, min: f32, max: f32) -> f32 {
    min.max(value.min(max))
}

/// Squared Euclidean distance between two points.
fn distance_sq_between(a: &Vector3, b: &Vector3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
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
    fn line3_set_copy_equals() {
        let l = Line3::new(v3(1.0, 2.0, 3.0), v3(4.0, 5.0, 6.0));
        let c = l.copy(&l);
        assert!(l.equals(&c));
        assert_eq!(l.start, v3(1.0, 2.0, 3.0));
        assert_eq!(l.end, v3(4.0, 5.0, 6.0));

        let s = Line3::default().set(&v3(0.0, 1.0, 0.0), &v3(0.0, 0.0, 1.0));
        assert_eq!(s.start, v3(0.0, 1.0, 0.0));
        assert_eq!(s.end, v3(0.0, 0.0, 1.0));
    }

    #[test]
    fn line3_default_is_zero_length() {
        let l = Line3::default();
        assert_eq!(l.start, v3(0.0, 0.0, 0.0));
        assert_eq!(l.end, v3(0.0, 0.0, 0.0));
        assert_eq!(l.distance(), 0.0);
        assert_eq!(l.distance_sq(), 0.0);
    }

    #[test]
    fn line3_get_center_delta() {
        let l = Line3::new(v3(0.0, 0.0, 0.0), v3(2.0, 4.0, 6.0));
        assert_close(l.get_center(), v3(1.0, 2.0, 3.0), 1e-6);
        assert_close(l.delta(), v3(2.0, 4.0, 6.0), 1e-6);
    }

    #[test]
    fn line3_distance() {
        let l = Line3::new(v3(1.0, 2.0, 3.0), v3(1.0, 2.0, 3.0));
        assert_eq!(l.distance(), 0.0);
        let l2 = Line3::new(v3(0.0, 0.0, 0.0), v3(3.0, 4.0, 0.0));
        assert!((l2.distance() - 5.0).abs() < 1e-6);
        assert!((l2.distance_sq() - 25.0).abs() < 1e-6);
    }

    #[test]
    fn line3_at() {
        let l = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 20.0, 30.0));
        assert_close(l.at(0.0), v3(0.0, 0.0, 0.0), 1e-6);
        assert_close(l.at(0.5), v3(5.0, 10.0, 15.0), 1e-6);
        assert_close(l.at(1.0), v3(10.0, 20.0, 30.0), 1e-6);
    }

    #[test]
    fn line3_closest_point_to_point() {
        let l = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        // Perpendicular projection onto the middle.
        assert_close(
            l.closest_point_to_point(&v3(5.0, 5.0, 0.0), true),
            v3(5.0, 0.0, 0.0),
            1e-6,
        );
        // Behind the start clamps to the start when clamping.
        assert_close(
            l.closest_point_to_point(&v3(-5.0, 0.0, 0.0), true),
            v3(0.0, 0.0, 0.0),
            1e-6,
        );
        // Without clamping the projection is outside the segment.
        assert_close(
            l.closest_point_to_point(&v3(-5.0, 0.0, 0.0), false),
            v3(-5.0, 0.0, 0.0),
            1e-6,
        );
        // Degenerate segment returns the start point.
        let d = Line3::new(v3(1.0, 1.0, 1.0), v3(1.0, 1.0, 1.0));
        assert_close(
            d.closest_point_to_point(&v3(9.0, 9.0, 9.0), true),
            v3(1.0, 1.0, 1.0),
            1e-6,
        );
    }

    #[test]
    fn line3_closest_point_to_point_parameter() {
        let l = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        assert!((l.closest_point_to_point_parameter(&v3(5.0, 3.0, 0.0), false) - 0.5).abs() < 1e-6);
        assert!((l.closest_point_to_point_parameter(&v3(20.0, 0.0, 0.0), true) - 1.0).abs() < 1e-6);
        assert!(
            (l.closest_point_to_point_parameter(&v3(-20.0, 0.0, 0.0), true) - 0.0).abs() < 1e-6
        );
        assert!(
            (l.closest_point_to_point_parameter(&v3(-20.0, 0.0, 0.0), false) - -2.0).abs() < 1e-6
        );
        let d = Line3::new(v3(2.0, 0.0, 0.0), v3(2.0, 0.0, 0.0));
        assert_eq!(
            d.closest_point_to_point_parameter(&v3(0.0, 0.0, 0.0), true),
            0.0
        );
    }

    #[test]
    fn line3_distance_sq_to_line3_parallel() {
        let a = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        let b = Line3::new(v3(0.0, 5.0, 0.0), v3(10.0, 5.0, 0.0));
        assert!((a.distance_sq_to_line3(&b) - 25.0).abs() < 1e-4);
    }

    #[test]
    fn line3_distance_sq_to_line3_skew() {
        let a = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        let b = Line3::new(v3(5.0, 5.0, 0.0), v3(5.0, 5.0, 10.0));
        // Closest points are (5,0,0) and (5,5,0), squared distance 25.
        let (d, c1, c2) = a.distance_sq_to_line3_points(&b);
        assert!((d - 25.0).abs() < 1e-4);
        assert_close(c1, v3(5.0, 0.0, 0.0), 1e-4);
        assert_close(c2, v3(5.0, 5.0, 0.0), 1e-4);
    }

    #[test]
    fn line3_distance_sq_to_line3_degenerate() {
        // Both segments are points.
        let a = Line3::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 0.0));
        let b = Line3::new(v3(3.0, 4.0, 0.0), v3(3.0, 4.0, 0.0));
        assert!((a.distance_sq_to_line3(&b) - 25.0).abs() < 1e-6);

        // First segment is a point, second is a line.
        let c = Line3::new(v3(5.0, 0.0, 0.0), v3(5.0, 0.0, 0.0));
        let d = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        assert!((c.distance_sq_to_line3(&d) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn line3_distance_sq_to_line3_endpoint() {
        // Perpendicular foot lies outside the segment: closest is an endpoint.
        let a = Line3::new(v3(0.0, 0.0, 0.0), v3(10.0, 0.0, 0.0));
        let b = Line3::new(v3(20.0, 5.0, 0.0), v3(30.0, 5.0, 0.0));
        let (d, c1, _c2) = a.distance_sq_to_line3_points(&b);
        assert_close(c1, v3(10.0, 0.0, 0.0), 1e-4);
        assert!((d - (10.0 * 10.0 + 5.0 * 5.0)).abs() < 1e-3);
    }

    #[test]
    fn line3_apply_matrix4() {
        let translation = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
            ],
        };
        let l = Line3::new(v3(0.0, 0.0, 0.0), v3(1.0, 2.0, 3.0));
        let t = l.apply_matrix4(&translation);
        assert_close(t.start, v3(10.0, 20.0, 30.0), 1e-5);
        assert_close(t.end, v3(11.0, 22.0, 33.0), 1e-5);
    }

    #[test]
    fn line3_pod_size() {
        assert_eq!(size_of::<Line3>(), 24);
        assert_eq!(align_of::<Line3>(), 4);
    }
}
