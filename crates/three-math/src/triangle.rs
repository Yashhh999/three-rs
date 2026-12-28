//! `Triangle` — a geometric triangle defined by three corner vectors.
//!
//! 1:1 port of Three.js r188
//! [`Triangle`](https://github.com/mrdoob/three.js/blob/dev/src/math/Triangle.js).
//!
//! ## Static vs. instance methods
//!
//! Three.js exposes both static (`Triangle.getNormal(a, b, c)`) and instance
//! (`triangle.getNormal()`) methods with the same name. Rust forbids an
//! associated function and a method sharing a name, so the static algorithms
//! are exposed as **module-level free functions** (`triangle::get_normal(a, b,
//! c)`) and the per-triangle operations as **instance methods**
//! (`triangle.get_normal()`). Both keep their JavaScript names.
//!
//! Every method is functional: it borrows `self` and returns a new value.

use bytemuck::{Pod, Zeroable};

use crate::box3::Box3;
use crate::plane::Plane;
use crate::vector2::Vector2;
use crate::vector3::Vector3;
use crate::vector4::Vector4;

/// A value that can be barycentrically interpolated across a triangle.
///
/// Implemented for [`Vector2`], [`Vector3`] and [`Vector4`], mirroring the
/// duck-typed `Vector2 | Vector3 | Vector4` values accepted by Three.js.
pub trait BarycentricValue: Copy {
    /// Returns the additive identity (all components zero).
    fn zero() -> Self;
    /// Adds `other` scaled by `s` to `self` (`self += other * s`).
    fn add_scaled(&mut self, other: &Self, s: f32);
}

impl BarycentricValue for Vector2 {
    fn zero() -> Self {
        Vector2 { x: 0.0, y: 0.0 }
    }
    fn add_scaled(&mut self, other: &Self, s: f32) {
        self.x += other.x * s;
        self.y += other.y * s;
    }
}

impl BarycentricValue for Vector3 {
    fn zero() -> Self {
        Vector3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }
    fn add_scaled(&mut self, other: &Self, s: f32) {
        self.x += other.x * s;
        self.y += other.y * s;
        self.z += other.z * s;
    }
}

impl BarycentricValue for Vector4 {
    fn zero() -> Self {
        Vector4 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        }
    }
    fn add_scaled(&mut self, other: &Self, s: f32) {
        self.x += other.x * s;
        self.y += other.y * s;
        self.z += other.z * s;
        self.w += other.w * s;
    }
}

/// Read-only access to a vertex attribute, decoupling `three-math` from
/// `three-geometries`' `BufferAttribute`.
///
/// `component(index, 0..4)` returns the corresponding component of vertex
/// `index` (the JavaScript `getX` / `getY` / `getZ` / `getW`).
pub trait VertexAttribute {
    /// Returns one component of the vertex at `index`.
    fn component(&self, index: u32, component: u32) -> f32;
}

/// A geometric triangle as defined by three vectors representing its three corners.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Triangle {
    /// The first corner of the triangle.
    pub a: Vector3,
    /// The second corner of the triangle.
    pub b: Vector3,
    /// The third corner of the triangle.
    pub c: Vector3,
}

// SAFETY: `Triangle` is `#[repr(C)]`, `Copy`, and contains only `Pod` fields
// with no padding, so it is safe to view as raw bytes.
#[allow(unsafe_code)]
unsafe impl Zeroable for Triangle {}
// SAFETY: same as above; all fields are `Pod`.
#[allow(unsafe_code)]
unsafe impl Pod for Triangle {}

/// Computes the normal vector of a triangle (static `Triangle.getNormal`).
///
/// Returns `(0, 0, 0)` for a degenerate (zero-area) triangle.
pub fn get_normal(a: &Vector3, b: &Vector3, c: &Vector3) -> Vector3 {
    let mut target = sub_vec3(c, b);
    let ab = sub_vec3(a, b);
    target = cross_vec3(&target, &ab);
    let target_length_sq = dot_vec3(&target, &target);
    if target_length_sq > 0.0 {
        let inv = 1.0 / target_length_sq.sqrt();
        scale_vec3(&target, inv)
    } else {
        Vector3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }
}

/// Computes the barycentric coordinates of `point` with respect to the triangle
/// `a`, `b`, `c` (static `Triangle.getBarycoord`).
///
/// Returns `None` if the triangle is degenerate (collinear / singular).
pub fn get_barycoord(point: &Vector3, a: &Vector3, b: &Vector3, c: &Vector3) -> Option<Vector3> {
    let v0 = sub_vec3(c, a);
    let v1 = sub_vec3(b, a);
    let v2 = sub_vec3(point, a);

    let dot00 = dot_vec3(&v0, &v0);
    let dot01 = dot_vec3(&v0, &v1);
    let dot02 = dot_vec3(&v0, &v2);
    let dot11 = dot_vec3(&v1, &v1);
    let dot12 = dot_vec3(&v1, &v2);

    let denom = dot00 * dot11 - dot01 * dot01;

    // collinear or singular triangle
    if denom == 0.0 {
        return None;
    }

    let inv_denom = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv_denom;
    let v = (dot00 * dot12 - dot01 * dot02) * inv_denom;

    // barycentric coordinates must always sum to 1
    Some(Vector3 {
        x: 1.0 - u - v,
        y: v,
        z: u,
    })
}

/// Returns `true` if `point`, when projected onto the plane of the triangle
/// `a`, `b`, `c`, lies within the triangle (static `Triangle.containsPoint`).
pub fn contains_point(point: &Vector3, a: &Vector3, b: &Vector3, c: &Vector3) -> bool {
    // if the triangle is degenerate then we can't contain a point
    let Some(bary) = get_barycoord(point, a, b, c) else {
        return false;
    };
    bary.x >= 0.0 && bary.y >= 0.0 && (bary.x + bary.y) <= 1.0
}

/// Computes the value barycentrically interpolated for `point` on the triangle
/// `p1`, `p2`, `p3` (static `Triangle.getInterpolation`).
///
/// Returns `None` if the triangle is degenerate.
pub fn get_interpolation<V: BarycentricValue>(
    point: &Vector3,
    p1: &Vector3,
    p2: &Vector3,
    p3: &Vector3,
    v1: &V,
    v2: &V,
    v3: &V,
) -> Option<V> {
    let bary = get_barycoord(point, p1, p2, p3)?;
    let mut target = V::zero();
    target.add_scaled(v1, bary.x);
    target.add_scaled(v2, bary.y);
    target.add_scaled(v3, bary.z);
    Some(target)
}

/// Computes the value barycentrically interpolated for the given attribute and
/// indices (static `Triangle.getInterpolatedAttribute`).
pub fn get_interpolated_attribute<A: VertexAttribute>(
    attr: &A,
    i1: u32,
    i2: u32,
    i3: u32,
    barycoord: &Vector3,
) -> Vector4 {
    let read = |i: u32| Vector4 {
        x: attr.component(i, 0),
        y: attr.component(i, 1),
        z: attr.component(i, 2),
        w: attr.component(i, 3),
    };
    let v0 = read(i1);
    let v1 = read(i2);
    let v2 = read(i3);

    let mut target = Vector4 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };
    target.add_scaled(&v0, barycoord.x);
    target.add_scaled(&v1, barycoord.y);
    target.add_scaled(&v2, barycoord.z);
    target
}

/// Returns `true` if the triangle `a`, `b`, `c` is front facing when viewed
/// along `direction` (static `Triangle.isFrontFacing`).
///
/// That is, its normal points against `direction`.
pub fn is_front_facing(a: &Vector3, b: &Vector3, c: &Vector3, direction: &Vector3) -> bool {
    let cb = sub_vec3(c, b);
    let ab = sub_vec3(a, b);
    // strictly front facing
    dot_vec3(&cross_vec3(&cb, &ab), direction) < 0.0
}

impl Triangle {
    /// Constructs a new triangle from three corners.
    pub const fn new(a: Vector3, b: Vector3, c: Vector3) -> Self {
        Self { a, b, c }
    }

    /// Sets the triangle's vertices by copying the given values.
    pub fn set(&self, a: &Vector3, b: &Vector3, c: &Vector3) -> Self {
        Self {
            a: *a,
            b: *b,
            c: *c,
        }
    }

    /// Sets the triangle's vertices by copying the given array values.
    ///
    /// Out-of-range indices yield the zero vector.
    pub fn set_from_points_and_indices(
        &self,
        points: &[Vector3],
        i0: usize,
        i1: usize,
        i2: usize,
    ) -> Self {
        let zero = Vector3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        Self {
            a: points.get(i0).copied().unwrap_or(zero),
            b: points.get(i1).copied().unwrap_or(zero),
            c: points.get(i2).copied().unwrap_or(zero),
        }
    }

    /// Sets the triangle's vertices by copying the given attribute values.
    pub fn set_from_attribute_and_indices<A: VertexAttribute>(
        &self,
        attribute: &A,
        i0: u32,
        i1: u32,
        i2: u32,
    ) -> Self {
        let read = |i: u32| Vector3 {
            x: attribute.component(i, 0),
            y: attribute.component(i, 1),
            z: attribute.component(i, 2),
        };
        Self {
            a: read(i0),
            b: read(i1),
            c: read(i2),
        }
    }

    /// Copies the values of the given triangle.
    pub fn copy(&self, triangle: &Triangle) -> Self {
        *triangle
    }

    /// Computes the area of the triangle.
    pub fn get_area(&self) -> f32 {
        let cb = sub_vec3(&self.c, &self.b);
        let ab = sub_vec3(&self.a, &self.b);
        length_vec3(&cross_vec3(&cb, &ab)) * 0.5
    }

    /// Computes the midpoint of the triangle.
    pub fn get_midpoint(&self) -> Vector3 {
        let x = (self.a.x + self.b.x) + self.c.x;
        let y = (self.a.y + self.b.y) + self.c.y;
        let z = (self.a.z + self.b.z) + self.c.z;
        Vector3 {
            x: x * (1.0 / 3.0),
            y: y * (1.0 / 3.0),
            z: z * (1.0 / 3.0),
        }
    }

    /// Computes the normal of the triangle.
    pub fn get_normal(&self) -> Vector3 {
        get_normal(&self.a, &self.b, &self.c)
    }

    /// Computes a plane the triangle lies within.
    pub fn get_plane(&self) -> Plane {
        Plane::from_coplanar_points(&self.a, &self.b, &self.c)
    }

    /// Computes the barycentric coordinates of `point`.
    ///
    /// Returns `None` if the triangle is degenerate.
    pub fn get_barycoord(&self, point: &Vector3) -> Option<Vector3> {
        get_barycoord(point, &self.a, &self.b, &self.c)
    }

    /// Computes the value barycentrically interpolated for `point` on the triangle.
    ///
    /// Returns `None` if the triangle is degenerate.
    pub fn get_interpolation<V: BarycentricValue>(
        &self,
        point: &Vector3,
        v1: &V,
        v2: &V,
        v3: &V,
    ) -> Option<V> {
        get_interpolation(point, &self.a, &self.b, &self.c, v1, v2, v3)
    }

    /// Returns `true` if `point`, when projected onto the plane of the triangle,
    /// lies within the triangle.
    pub fn contains_point(&self, point: &Vector3) -> bool {
        contains_point(point, &self.a, &self.b, &self.c)
    }

    /// Returns `true` if the triangle is front facing when viewed along `direction`.
    pub fn is_front_facing(&self, direction: &Vector3) -> bool {
        is_front_facing(&self.a, &self.b, &self.c, direction)
    }

    /// Returns `true` if this triangle intersects with the given box.
    pub fn intersects_box(&self, aabb: &Box3) -> bool {
        triangle_intersects_box(aabb, &self.a, &self.b, &self.c)
    }

    /// Returns the closest point on the triangle to `p`.
    ///
    /// This is Ericson's algorithm (Real-Time Collision Detection, chapter 5.1.5).
    pub fn closest_point_to_point(&self, p: &Vector3) -> Vector3 {
        let a = self.a;
        let b = self.b;
        let c = self.c;

        // algorithm thanks to Real-Time Collision Detection by Christer Ericson,
        // published by Morgan Kaufmann Publishers, (c) 2005 Elsevier Inc.,
        // under the accompanying license; see chapter 5.1.5 for detailed explanation.
        // basically, we're distinguishing which of the voronoi regions of the triangle
        // the point lies in with the minimum amount of redundant computation.

        let vab = sub_vec3(&b, &a);
        let vac = sub_vec3(&c, &a);
        let vap = sub_vec3(p, &a);
        let d1 = dot_vec3(&vab, &vap);
        let d2 = dot_vec3(&vac, &vap);
        if d1 <= 0.0 && d2 <= 0.0 {
            // vertex region of A; barycentric coords (1, 0, 0)
            return a;
        }

        let vbp = sub_vec3(p, &b);
        let d3 = dot_vec3(&vab, &vbp);
        let d4 = dot_vec3(&vac, &vbp);
        if d3 >= 0.0 && d4 <= d3 {
            // vertex region of B; barycentric coords (0, 1, 0)
            return b;
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0 {
            // modification of the algorithm: d1 - d3 is the squared length of AB,
            // so skip this region if a and b coincide
            let v = d1 / (d1 - d3);
            // edge region of AB; barycentric coords (1-v, v, 0)
            return add_scaled_vec3(&a, &vab, v);
        }

        let vcp = sub_vec3(p, &c);
        let d5 = dot_vec3(&vab, &vcp);
        let d6 = dot_vec3(&vac, &vcp);
        if d6 >= 0.0 && d5 <= d6 {
            // vertex region of C; barycentric coords (0, 0, 1)
            return c;
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            // edge region of AC; barycentric coords (1-w, 0, w)
            return add_scaled_vec3(&a, &vac, w);
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let vbc = sub_vec3(&c, &b);
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            // edge region of BC; barycentric coords (0, 1-w, w)
            return add_scaled_vec3(&b, &vbc, w);
        }

        // face region
        let denom = 1.0 / (va + vb + vc);
        // u = va * denom
        let v = vb * denom;
        let w = vc * denom;
        add_scaled_vec3(&add_scaled_vec3(&a, &vab, v), &vac, w)
    }

    /// Returns `true` if this triangle is equal to `triangle` (exact comparison).
    pub fn equals(&self, triangle: &Triangle) -> bool {
        self.a == triangle.a && self.b == triangle.b && self.c == triangle.c
    }
}

/// Subtracts two vectors.
fn sub_vec3(a: &Vector3, b: &Vector3) -> Vector3 {
    Vector3 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

/// Dot product of two vectors.
fn dot_vec3(a: &Vector3, b: &Vector3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

/// Cross product of two vectors (`a x b`).
fn cross_vec3(a: &Vector3, b: &Vector3) -> Vector3 {
    Vector3 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

/// Scales a vector by `s`.
fn scale_vec3(a: &Vector3, s: f32) -> Vector3 {
    Vector3 {
        x: a.x * s,
        y: a.y * s,
        z: a.z * s,
    }
}

/// Returns `a + b * s`.
fn add_scaled_vec3(a: &Vector3, b: &Vector3, s: f32) -> Vector3 {
    Vector3 {
        x: a.x + b.x * s,
        y: a.y + b.y * s,
        z: a.z + b.z * s,
    }
}

/// Euclidean length of a vector.
fn length_vec3(a: &Vector3) -> f32 {
    dot_vec3(a, a).sqrt()
}

/// SAT test for a set of separating axes (flat `[x0, y0, z0, x1, y1, z1, ...]`).
fn sat_for_axes(axes: &[f32], v0: &Vector3, v1: &Vector3, v2: &Vector3, extents: &Vector3) -> bool {
    let mut i = 0;
    while i + 3 <= axes.len() {
        let tx = axes[i];
        let ty = axes[i + 1];
        let tz = axes[i + 2];
        // project the aabb onto the separating axis
        let r = extents.x * tx.abs() + extents.y * ty.abs() + extents.z * tz.abs();
        // project all 3 vertices of the triangle onto the separating axis
        let p0 = dot_vec3(
            v0,
            &Vector3 {
                x: tx,
                y: ty,
                z: tz,
            },
        );
        let p1 = dot_vec3(
            v1,
            &Vector3 {
                x: tx,
                y: ty,
                z: tz,
            },
        );
        let p2 = dot_vec3(
            v2,
            &Vector3 {
                x: tx,
                y: ty,
                z: tz,
            },
        );
        // actual test, basically see if either of the most extreme of the triangle points intersects r
        if (-p0.max(p1).max(p2)).max(p0.min(p1).min(p2)) > r {
            // points of the projected triangle are outside the projected half-length of the aabb
            // the axis is separating and we can exit
            return false;
        }
        i += 3;
    }
    true
}

/// Testing box/triangle intersection using the separating axis theorem (SAT).
///
/// Mirrors `Box3.intersectsTriangle` in Three.js r188.
fn triangle_intersects_box(aabb: &Box3, a: &Vector3, b: &Vector3, c: &Vector3) -> bool {
    // empty box never intersects
    if aabb.max.x < aabb.min.x || aabb.max.y < aabb.min.y || aabb.max.z < aabb.min.z {
        return false;
    }

    // compute box center and extents
    // getCenter: (min + max) * 0.5, matching JavaScript exactly.
    let center = {
        #[allow(clippy::manual_midpoint)]
        let c = Vector3 {
            x: (aabb.min.x + aabb.max.x) * 0.5,
            y: (aabb.min.y + aabb.max.y) * 0.5,
            z: (aabb.min.z + aabb.max.z) * 0.5,
        };
        c
    };
    let extents = sub_vec3(&aabb.max, &center);

    // translate triangle to aabb origin
    let v0 = sub_vec3(a, &center);
    let v1 = sub_vec3(b, &center);
    let v2 = sub_vec3(c, &center);

    // test 3 face normals from the aabb
    let aabb_axes = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    if !sat_for_axes(&aabb_axes, &v0, &v1, &v2, &extents) {
        return false;
    }

    // compute edge vectors for triangle
    let f0 = sub_vec3(&v1, &v0);
    let f1 = sub_vec3(&v2, &v1);
    let f2 = sub_vec3(&v0, &v2);

    // test against axes that are given by cross product combinations of the edges
    // of the triangle and the edges of the aabb (9 axes of separation)
    let axes = [
        0.0, -f0.z, f0.y, 0.0, -f1.z, f1.y, 0.0, -f2.z, f2.y, f0.z, 0.0, -f0.x, f1.z, 0.0, -f1.x,
        f2.z, 0.0, -f2.x, -f0.y, f0.x, 0.0, -f1.y, f1.x, 0.0, -f2.y, f2.x, 0.0,
    ];
    if !sat_for_axes(&axes, &v0, &v1, &v2, &extents) {
        return false;
    }

    // finally testing the face normal of the triangle
    let triangle_normal = cross_vec3(&f0, &f1);
    let normal_axes = [triangle_normal.x, triangle_normal.y, triangle_normal.z];
    sat_for_axes(&normal_axes, &v0, &v1, &v2, &extents)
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

    /// A simple 4-component vertex attribute for testing.
    struct TestAttr {
        data: Vec<[f32; 4]>,
    }

    impl VertexAttribute for TestAttr {
        fn component(&self, index: u32, component: u32) -> f32 {
            self.data[index as usize][component as usize]
        }
    }

    fn tri() -> Triangle {
        Triangle::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0))
    }

    #[test]
    fn triangle_set_copy_equals() {
        let t = tri();
        let c = t.copy(&t);
        assert!(t.equals(&c));
        assert_eq!(t.a, v3(0.0, 0.0, 0.0));
        assert_eq!(t.b, v3(1.0, 0.0, 0.0));
        assert_eq!(t.c, v3(0.0, 1.0, 0.0));

        let s = Triangle::default().set(&v3(1.0, 2.0, 3.0), &v3(4.0, 5.0, 6.0), &v3(7.0, 8.0, 9.0));
        assert!(s.equals(&Triangle::new(
            v3(1.0, 2.0, 3.0),
            v3(4.0, 5.0, 6.0),
            v3(7.0, 8.0, 9.0)
        )));
        assert!(!t.equals(&s));
    }

    #[test]
    fn triangle_set_from_points_and_indices() {
        let points = [
            v3(0.0, 0.0, 0.0),
            v3(1.0, 0.0, 0.0),
            v3(0.0, 1.0, 0.0),
            v3(2.0, 2.0, 2.0),
        ];
        let t = Triangle::default().set_from_points_and_indices(&points, 0, 1, 2);
        assert!(t.equals(&tri()));
        // out-of-range index -> zero vector
        let t2 = Triangle::default().set_from_points_and_indices(&points, 0, 1, 99);
        assert_eq!(t2.c, v3(0.0, 0.0, 0.0));
    }

    #[test]
    fn triangle_set_from_attribute_and_indices() {
        let attr = TestAttr {
            data: vec![
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
        };
        let t = Triangle::default().set_from_attribute_and_indices(&attr, 0, 1, 2);
        assert!(t.equals(&tri()));
    }

    #[test]
    fn triangle_get_normal() {
        let n = get_normal(&v3(0.0, 0.0, 0.0), &v3(1.0, 0.0, 0.0), &v3(0.0, 1.0, 0.0));
        assert_close(n, v3(0.0, 0.0, 1.0), 1e-6);
        // Instance method delegates to the free function.
        assert_close(tri().get_normal(), n, 1e-6);
        // Degenerate triangle -> zero normal.
        let d = get_normal(&v3(0.0, 0.0, 0.0), &v3(1.0, 1.0, 1.0), &v3(2.0, 2.0, 2.0));
        assert_eq!(d, v3(0.0, 0.0, 0.0));
    }

    #[test]
    fn triangle_barycoord() {
        let a = v3(0.0, 0.0, 0.0);
        let b = v3(1.0, 0.0, 0.0);
        let c = v3(0.0, 1.0, 0.0);

        // Vertex A -> (1, 0, 0).
        let ba = get_barycoord(&a, &a, &b, &c).unwrap();
        assert_close(ba, v3(1.0, 0.0, 0.0), 1e-6);
        // Vertex B -> (0, 1, 0).
        let bb = get_barycoord(&b, &a, &b, &c).unwrap();
        assert_close(bb, v3(0.0, 1.0, 0.0), 1e-6);
        // Vertex C -> (0, 0, 1).
        let bc = get_barycoord(&c, &a, &b, &c).unwrap();
        assert_close(bc, v3(0.0, 0.0, 1.0), 1e-6);
        // Centroid -> (1/3, 1/3, 1/3).
        let centroid = get_barycoord(&v3(1.0 / 3.0, 1.0 / 3.0, 0.0), &a, &b, &c).unwrap();
        assert_close(centroid, v3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 1e-5);
        // Instance method.
        let t = Triangle::new(a, b, c);
        assert_close(t.get_barycoord(&b).unwrap(), v3(0.0, 1.0, 0.0), 1e-6);
        // Degenerate triangle -> None.
        let deg = get_barycoord(
            &v3(0.5, 0.5, 0.0),
            &a,
            &v3(1.0, 1.0, 0.0),
            &v3(2.0, 2.0, 0.0),
        );
        assert!(deg.is_none());
    }

    #[test]
    fn triangle_contains_point() {
        let a = v3(0.0, 0.0, 0.0);
        let b = v3(1.0, 0.0, 0.0);
        let c = v3(0.0, 1.0, 0.0);
        assert!(contains_point(&v3(0.2, 0.2, 0.0), &a, &b, &c));
        assert!(contains_point(&v3(0.0, 0.0, 0.0), &a, &b, &c));
        assert!(!contains_point(&v3(0.6, 0.6, 0.0), &a, &b, &c));
        assert!(!contains_point(&v3(-0.1, 0.0, 0.0), &a, &b, &c));
        // Projection onto the plane is what matters (z is ignored).
        assert!(contains_point(&v3(0.2, 0.2, 5.0), &a, &b, &c));
        // Instance method.
        let t = Triangle::new(a, b, c);
        assert!(t.contains_point(&v3(0.2, 0.2, 0.0)));
        assert!(!t.contains_point(&v3(0.6, 0.6, 0.0)));
    }

    #[test]
    fn triangle_get_interpolation() {
        let a = v3(0.0, 0.0, 0.0);
        let b = v3(1.0, 0.0, 0.0);
        let c = v3(0.0, 1.0, 0.0);
        // Interpolate a scalar-like Vector3 value at the centroid.
        let p = v3(1.0 / 3.0, 1.0 / 3.0, 0.0);
        let v1 = v3(1.0, 0.0, 0.0);
        let v2 = v3(0.0, 1.0, 0.0);
        let v3_ = v3(0.0, 0.0, 1.0);
        let r = get_interpolation(&p, &a, &b, &c, &v1, &v2, &v3_).unwrap();
        assert_close(r, v3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 1e-5);
        // Degenerate -> None.
        let deg = get_interpolation(
            &p,
            &a,
            &v3(1.0, 1.0, 0.0),
            &v3(2.0, 2.0, 0.0),
            &v1,
            &v2,
            &v3_,
        );
        assert!(deg.is_none());
        // Vector4 interpolation.
        let w1 = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let w2 = Vector4 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        };
        let w3 = Vector4 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
            w: 1.0,
        };
        let r4 = get_interpolation(&p, &a, &b, &c, &w1, &w2, &w3).unwrap();
        assert!((r4.x - 1.0 / 3.0).abs() < 1e-5);
        assert!((r4.w - 1.0 / 3.0).abs() < 1e-5);
    }

    #[test]
    fn triangle_get_interpolated_attribute() {
        let attr = TestAttr {
            data: vec![
                [0.0, 0.0, 0.0, 1.0],
                [3.0, 0.0, 0.0, 1.0],
                [0.0, 3.0, 0.0, 1.0],
            ],
        };
        // Centroid barycentric (1/3, 1/3, 1/3) -> (1, 1, 0, 1).
        let bary = v3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        let r = get_interpolated_attribute(&attr, 0, 1, 2, &bary);
        assert!((r.x - 1.0).abs() < 1e-5);
        assert!((r.y - 1.0).abs() < 1e-5);
        assert!((r.z - 0.0).abs() < 1e-5);
        assert!((r.w - 1.0).abs() < 1e-5);
    }

    #[test]
    fn triangle_is_front_facing() {
        let a = v3(0.0, 0.0, 0.0);
        let b = v3(1.0, 0.0, 0.0);
        let c = v3(0.0, 1.0, 0.0);
        // Normal is +z; viewing along -z means front facing.
        assert!(is_front_facing(&a, &b, &c, &v3(0.0, 0.0, -1.0)));
        assert!(!is_front_facing(&a, &b, &c, &v3(0.0, 0.0, 1.0)));
        let t = Triangle::new(a, b, c);
        assert!(t.is_front_facing(&v3(0.0, 0.0, -1.0)));
        assert!(!t.is_front_facing(&v3(0.0, 0.0, 1.0)));
    }

    #[test]
    fn triangle_get_area_midpoint_plane() {
        let t = tri();
        assert!((t.get_area() - 0.5).abs() < 1e-6);
        assert_close(t.get_midpoint(), v3(1.0 / 3.0, 1.0 / 3.0, 0.0), 1e-6);
        let plane = t.get_plane();
        assert_close(plane.normal, v3(0.0, 0.0, 1.0), 1e-6);
        assert!((plane.constant - 0.0).abs() < 1e-6);
        // Degenerate area.
        let d = Triangle::new(v3(0.0, 0.0, 0.0), v3(1.0, 1.0, 1.0), v3(2.0, 2.0, 2.0));
        assert!((d.get_area() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn triangle_intersects_box() {
        let t = tri();
        // Box containing the triangle.
        let big = Box3 {
            min: v3(-1.0, -1.0, -1.0),
            max: v3(2.0, 2.0, 1.0),
        };
        assert!(t.intersects_box(&big));
        // Box far away.
        let far = Box3 {
            min: v3(10.0, 10.0, 10.0),
            max: v3(11.0, 11.0, 11.0),
        };
        assert!(!t.intersects_box(&far));
        // Box that the triangle pierces (triangle in z=0, box straddles z=0).
        let pierce = Box3 {
            min: v3(0.2, 0.2, -1.0),
            max: v3(0.5, 0.5, 1.0),
        };
        assert!(t.intersects_box(&pierce));
        // Empty box.
        let empty = Box3 {
            min: v3(1.0, 1.0, 1.0),
            max: v3(0.0, 0.0, 0.0),
        };
        assert!(!t.intersects_box(&empty));
        // Box touching only an edge of the triangle.
        let edge = Box3 {
            min: v3(0.5, -1.0, -1.0),
            max: v3(0.5, 0.0, 1.0),
        };
        assert!(t.intersects_box(&edge));
    }

    #[test]
    fn triangle_closest_point_to_point() {
        let t = tri();
        // Vertex regions.
        assert_close(
            t.closest_point_to_point(&v3(-1.0, -1.0, 0.0)),
            v3(0.0, 0.0, 0.0),
            1e-6,
        );
        assert_close(
            t.closest_point_to_point(&v3(2.0, -1.0, 0.0)),
            v3(1.0, 0.0, 0.0),
            1e-6,
        );
        assert_close(
            t.closest_point_to_point(&v3(-1.0, 2.0, 0.0)),
            v3(0.0, 1.0, 0.0),
            1e-6,
        );
        // Edge regions.
        assert_close(
            t.closest_point_to_point(&v3(0.5, -1.0, 0.0)),
            v3(0.5, 0.0, 0.0),
            1e-6,
        );
        assert_close(
            t.closest_point_to_point(&v3(-1.0, 0.5, 0.0)),
            v3(0.0, 0.5, 0.0),
            1e-6,
        );
        assert_close(
            t.closest_point_to_point(&v3(1.0, 1.0, 0.0)),
            v3(0.5, 0.5, 0.0),
            1e-6,
        );
        // Face region (projection onto the plane).
        assert_close(
            t.closest_point_to_point(&v3(0.2, 0.2, 1.0)),
            v3(0.2, 0.2, 0.0),
            1e-6,
        );
        // A point already on the triangle.
        assert_close(
            t.closest_point_to_point(&v3(0.3, 0.3, 0.0)),
            v3(0.3, 0.3, 0.0),
            1e-6,
        );
    }

    #[test]
    fn triangle_closest_point_degenerate() {
        // All three corners coincide: closest point is that corner.
        let d = Triangle::new(v3(1.0, 2.0, 3.0), v3(1.0, 2.0, 3.0), v3(1.0, 2.0, 3.0));
        assert_close(
            d.closest_point_to_point(&v3(9.0, 9.0, 9.0)),
            v3(1.0, 2.0, 3.0),
            1e-6,
        );
        // Two corners coincide (a == b), point beyond the edge.
        let e = Triangle::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 0.0), v3(0.0, 1.0, 0.0));
        let p = e.closest_point_to_point(&v3(0.0, 0.5, 0.0));
        assert!((p.x - 0.0).abs() < 1e-6);
        assert!((p.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn triangle_pod_size() {
        assert_eq!(size_of::<Triangle>(), 36);
        assert_eq!(align_of::<Triangle>(), 4);
    }
}
