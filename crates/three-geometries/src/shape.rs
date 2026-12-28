//! 2D shapes, paths, curves, earcut triangulation and [`ShapeGeometry`].
//!
//! 1:1 Rust port of the Three.js r188 extras:
//!
//! * `src/extras/core/Interpolations.js` — the `catmull_rom`,
//!   `quadratic_bezier` and `cubic_bezier` scalar interpolation functions.
//! * `src/extras/core/Curve.js` — the abstract [`Curve`] base class
//!   (arc-length caching, `getUtoTmapping`, Frenet frames).
//! * `src/extras/core/CurvePath.js` — [`CurvePath`], a curve made of curves.
//! * `src/extras/core/Path.js` — [`Path`], the 2D canvas-like path builder.
//! * `src/extras/core/Shape.js` — [`Shape`], a path with holes.
//! * `src/extras/curves/*.js` — [`LineCurve`], [`LineCurve3`], [`EllipseCurve`],
//!   [`ArcCurve`], [`CubicBezierCurve`], [`CubicBezierCurve3`],
//!   [`QuadraticBezierCurve`], [`QuadraticBezierCurve3`], [`SplineCurve`] and
//!   [`CatmullRomCurve3`].
//! * `src/extras/ShapeUtils.js` — [`ShapeUtils`] (signed area, winding test,
//!   shape triangulation).
//! * `src/extras/Earcut.js` + `src/extras/lib/earcut.js` — [`Earcut`], a
//!   faithful port of mapbox/earcut v3.0.2 including the z-order hashed ear
//!   test, hole elimination, local-intersection curing and polygon splitting.
//! * `src/geometries/ShapeGeometry.js` — [`ShapeGeometry`].
//!
//! # Design notes (Rust vs JavaScript)
//!
//! * JavaScript uses inheritance (`Shape extends Path extends CurvePath extends
//!   Curve`). Rust has no inheritance, so the port uses **composition plus
//!   `Deref`**: [`Path`] owns a [`CurvePath`] and derefs to it, [`Shape`] owns
//!   a [`Path`] and derefs to it. Every inherited method is therefore available
//!   directly on the derived type.
//! * [`Curve`] is a **wrapper struct** around the [`CurveKind`] enum. The
//!   base-class state (`arc_length_divisions`, `needs_update`) lives on the
//!   wrapper exactly once, while the arc-length machinery (`get_lengths`,
//!   `get_u_to_t_mapping`, `get_tangent`, `compute_frenet_frames`) is
//!   implemented once on the wrapper and dispatches through
//!   [`Curve::get_point`]. The concrete curve structs are pure data and expose
//!   typed `get_point` / `get_tangent` methods returning `Vector2` or
//!   `Vector3`.
//! * JavaScript `getPoint` returns `Vector2` *or* `Vector3` depending on the
//!   concrete curve. The wrapper methods return [`CurvePoint`], a 2D/3D enum
//!   that mirrors that dynamic typing. Use [`CurvePoint::to_vector2`] /
//!   [`CurvePoint::to_vector3`] to recover the concrete type.
//! * The arc-length **cache** (`cacheArcLengths`) is elided: every call
//!   recomputes the cumulative lengths. The numerical results are identical
//!   (the cache is a pure memoisation of a deterministic computation); only
//!   the `needs_update` flag is kept for API parity.
//! * `ShapeUtils::triangulate_shape` does **not** mutate its inputs (the
//!   JavaScript version pops duplicate end points in place); it works on
//!   copies.
//! * Earcut uses an arena of nodes with `usize` indices instead of raw
//!   pointers; removed nodes are unlinked but never deallocated, which keeps
//!   every index valid for the lifetime of the triangulation.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::float_cmp_const)]
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::manual_midpoint)] // JS parity: `(a + b) / 2` must not become `a + (b - a) * 0.5`.
#![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better in tests than `assert_eq!(x.len(), 0)`.

use std::ops::{Deref, DerefMut};

use three_math::{Matrix4, Vector2, Vector3, clamp, generate_uuid};

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

// ============================================================================
//  Interpolations.js
// ============================================================================

/// Computes a point on a Catmull-Rom spline.
///
/// Port of `Interpolations.CatmullRom(t, p0, p1, p2, p3)`.
#[must_use]
#[inline]
pub fn catmull_rom(t: f32, p0: f32, p1: f32, p2: f32, p3: f32) -> f32 {
    let v0 = (p2 - p0) * 0.5;
    let v1 = (p3 - p1) * 0.5;
    let t2 = t * t;
    let t3 = t * t2;
    (2.0 * p1 - 2.0 * p2 + v0 + v1) * t3 + (-3.0 * p1 + 3.0 * p2 - 2.0 * v0 - v1) * t2 + v0 * t + p1
}

/// Computes a point on a Quadratic Bezier curve.
///
/// Port of `Interpolations.QuadraticBezier(t, p0, p1, p2)`.
#[must_use]
#[inline]
pub fn quadratic_bezier(t: f32, p0: f32, p1: f32, p2: f32) -> f32 {
    let k = 1.0 - t;
    k * k * p0 + 2.0 * k * t * p1 + t * t * p2
}

/// Computes a point on a Cubic Bezier curve.
///
/// Port of `Interpolations.CubicBezier(t, p0, p1, p2, p3)`.
#[must_use]
#[inline]
pub fn cubic_bezier(t: f32, p0: f32, p1: f32, p2: f32, p3: f32) -> f32 {
    let k = 1.0 - t;
    k * k * k * p0 + 3.0 * k * k * t * p1 + 3.0 * k * t * t * p2 + t * t * t * p3
}

// ============================================================================
//  CurvePoint
// ============================================================================

/// A point produced by a [`Curve`]: either 2D or 3D.
///
/// Mirrors the dynamic typing of the JavaScript source where
/// `Curve#getPoint` returns a `Vector2` or a `Vector3` depending on the
/// concrete curve. Mixed 2D/3D operations (which never occur for a single
/// curve) promote the 2D operand to 3D with `z = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurvePoint {
    /// A 2D point.
    V2(Vector2),
    /// A 3D point.
    V3(Vector3),
}

impl CurvePoint {
    /// Returns `true` for [`CurvePoint::V2`].
    #[must_use]
    #[inline]
    pub const fn is_2d(self) -> bool {
        matches!(self, Self::V2(_))
    }

    /// Returns `true` for [`CurvePoint::V3`].
    #[must_use]
    #[inline]
    pub const fn is_3d(self) -> bool {
        matches!(self, Self::V3(_))
    }

    /// Converts to a [`Vector2`]; a 3D point is projected onto the XY plane.
    #[must_use]
    #[inline]
    pub fn to_vector2(self) -> Vector2 {
        match self {
            Self::V2(v) => v,
            Self::V3(v) => Vector2::new(v.x, v.y),
        }
    }

    /// Converts to a [`Vector3`]; a 2D point is lifted with `z = 0`.
    #[must_use]
    #[inline]
    pub fn to_vector3(self) -> Vector3 {
        match self {
            Self::V2(v) => Vector3::new(v.x, v.y, 0.0),
            Self::V3(v) => v,
        }
    }

    /// Euclidean distance to `other`.
    #[must_use]
    #[inline]
    pub fn distance_to(self, other: &CurvePoint) -> f32 {
        match (self, *other) {
            (Self::V2(a), Self::V2(b)) => a.distance_to(&b),
            (Self::V3(a), Self::V3(b)) => a.distance_to(&b),
            _ => self.to_vector3().distance_to(&other.to_vector3()),
        }
    }

    /// Returns `self - other`.
    #[must_use]
    #[inline]
    pub fn sub_point(self, other: &CurvePoint) -> CurvePoint {
        match (self, *other) {
            (Self::V2(a), Self::V2(b)) => Self::V2(a - b),
            (Self::V3(a), Self::V3(b)) => Self::V3(a - b),
            _ => Self::V3(self.to_vector3() - other.to_vector3()),
        }
    }

    /// Normalizes this point (as a vector from the origin).
    #[must_use]
    #[inline]
    pub fn normalize(self) -> CurvePoint {
        match self {
            Self::V2(v) => Self::V2(v.normalize()),
            Self::V3(v) => Self::V3(v.normalize()),
        }
    }
}

/// The three Frenet frame arrays returned by [`Curve::compute_frenet_frames`].
///
/// Port of the `{ tangents, normals, binormals }` object returned by
/// `Curve#computeFrenetFrames`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrenetFrames {
    /// Tangent vectors, `segments + 1` entries.
    pub tangents: Vec<Vector3>,
    /// Normal vectors, `segments + 1` entries.
    pub normals: Vec<Vector3>,
    /// Binormal vectors, `segments + 1` entries.
    pub binormals: Vec<Vector3>,
}

// ============================================================================
//  Concrete curves (src/extras/curves/*.js)
// ============================================================================

/// A 2D line segment. Port of `src/extras/curves/LineCurve.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineCurve {
    /// The start point.
    pub v1: Vector2,
    /// The end point.
    pub v2: Vector2,
}

impl LineCurve {
    /// Constructs a new line curve from `v1` to `v2`.
    #[must_use]
    pub fn new(v1: Vector2, v2: Vector2) -> Self {
        Self { v1, v2 }
    }

    /// Returns the point at interpolation factor `t` on the line.
    ///
    /// Port of `LineCurve#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        if t == 1.0 {
            self.v2
        } else {
            (self.v2 - self.v1) * t + self.v1
        }
    }

    /// Returns the (constant) tangent of the line.
    ///
    /// Port of `LineCurve#getTangent`.
    #[must_use]
    pub fn get_tangent(&self, _t: f32) -> Vector2 {
        (self.v2 - self.v1).normalize()
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        self.v1 = source.v1;
        self.v2 = source.v2;
    }
}

/// A 3D line segment. Port of `src/extras/curves/LineCurve3.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineCurve3 {
    /// The start point.
    pub v1: Vector3,
    /// The end point.
    pub v2: Vector3,
}

impl LineCurve3 {
    /// Constructs a new 3D line curve from `v1` to `v2`.
    #[must_use]
    pub fn new(v1: Vector3, v2: Vector3) -> Self {
        Self { v1, v2 }
    }

    /// Returns the point at interpolation factor `t` on the line.
    ///
    /// Port of `LineCurve3#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector3 {
        if t == 1.0 {
            self.v2
        } else {
            (self.v2 - self.v1) * t + self.v1
        }
    }

    /// Returns the (constant) tangent of the line.
    ///
    /// Port of `LineCurve3#getTangent`.
    #[must_use]
    pub fn get_tangent(&self, _t: f32) -> Vector3 {
        (self.v2 - self.v1).normalize()
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        self.v1 = source.v1;
        self.v2 = source.v2;
    }
}

/// Shared implementation of the ellipse point equation.
///
/// Port of `EllipseCurve#getPoint`.
fn ellipse_get_point(
    a_x: f32,
    a_y: f32,
    x_radius: f32,
    y_radius: f32,
    a_start_angle: f32,
    a_end_angle: f32,
    a_clockwise: bool,
    a_rotation: f32,
    t: f32,
) -> Vector2 {
    let two_pi = std::f32::consts::PI * 2.0;
    let mut delta_angle = a_end_angle - a_start_angle;
    let same_points = delta_angle.abs() < f32::EPSILON;

    // ensures that deltaAngle is 0 .. 2 PI
    while delta_angle < 0.0 {
        delta_angle += two_pi;
    }
    while delta_angle > two_pi {
        delta_angle -= two_pi;
    }

    if delta_angle < f32::EPSILON {
        if same_points {
            delta_angle = 0.0;
        } else {
            delta_angle = two_pi;
        }
    }

    if a_clockwise && !same_points {
        if delta_angle == two_pi {
            delta_angle = -two_pi;
        } else {
            delta_angle -= two_pi;
        }
    }

    let angle = a_start_angle + t * delta_angle;
    let mut x = a_x + x_radius * angle.cos();
    let mut y = a_y + y_radius * angle.sin();

    if a_rotation != 0.0 {
        let cos = a_rotation.cos();
        let sin = a_rotation.sin();
        let tx = x - a_x;
        let ty = y - a_y;
        // Rotate the point about the center of the ellipse.
        x = tx * cos - ty * sin + a_x;
        y = tx * sin + ty * cos + a_y;
    }

    Vector2::new(x, y)
}

/// A 2D ellipse curve. Port of `src/extras/curves/EllipseCurve.js`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipseCurve {
    /// The X center of the ellipse.
    pub a_x: f32,
    /// The Y center of the ellipse.
    pub a_y: f32,
    /// The radius of the ellipse in the x direction.
    pub x_radius: f32,
    /// The radius of the ellipse in the y direction.
    pub y_radius: f32,
    /// The start angle in radians, starting from the positive X axis.
    pub a_start_angle: f32,
    /// The end angle in radians, starting from the positive X axis.
    pub a_end_angle: f32,
    /// Whether the ellipse is drawn clockwise.
    pub a_clockwise: bool,
    /// The rotation angle in radians, counterclockwise from the positive X axis.
    pub a_rotation: f32,
}

impl EllipseCurve {
    /// Constructs a new ellipse curve with explicit parameters.
    #[must_use]
    pub fn new(
        a_x: f32,
        a_y: f32,
        x_radius: f32,
        y_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
        a_rotation: f32,
    ) -> Self {
        Self {
            a_x,
            a_y,
            x_radius,
            y_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
            a_rotation,
        }
    }

    /// Returns the point at interpolation factor `t` on the ellipse.
    ///
    /// Port of `EllipseCurve#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        ellipse_get_point(
            self.a_x,
            self.a_y,
            self.x_radius,
            self.y_radius,
            self.a_start_angle,
            self.a_end_angle,
            self.a_clockwise,
            self.a_rotation,
            t,
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

impl Default for EllipseCurve {
    /// The upstream defaults: center `(0, 0)`, radii `1`, full circle,
    /// counterclockwise, no rotation.
    fn default() -> Self {
        Self {
            a_x: 0.0,
            a_y: 0.0,
            x_radius: 1.0,
            y_radius: 1.0,
            a_start_angle: 0.0,
            a_end_angle: std::f32::consts::PI * 2.0,
            a_clockwise: false,
            a_rotation: 0.0,
        }
    }
}

/// A 2D arc curve (an [`EllipseCurve`] with equal radii).
/// Port of `src/extras/curves/ArcCurve.js`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcCurve {
    /// The X center of the arc.
    pub a_x: f32,
    /// The Y center of the arc.
    pub a_y: f32,
    /// The radius of the arc.
    pub a_radius: f32,
    /// The start angle in radians.
    pub a_start_angle: f32,
    /// The end angle in radians.
    pub a_end_angle: f32,
    /// Whether the arc is drawn clockwise.
    pub a_clockwise: bool,
}

impl ArcCurve {
    /// Constructs a new arc curve with explicit parameters.
    #[must_use]
    pub fn new(
        a_x: f32,
        a_y: f32,
        a_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
    ) -> Self {
        Self {
            a_x,
            a_y,
            a_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
        }
    }

    /// Returns the point at interpolation factor `t` on the arc.
    ///
    /// Port of `ArcCurve#getPoint` (inherited from `EllipseCurve`).
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        ellipse_get_point(
            self.a_x,
            self.a_y,
            self.a_radius,
            self.a_radius,
            self.a_start_angle,
            self.a_end_angle,
            self.a_clockwise,
            0.0,
            t,
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

impl Default for ArcCurve {
    /// The upstream defaults: center `(0, 0)`, radius `1`, full circle,
    /// counterclockwise.
    fn default() -> Self {
        Self {
            a_x: 0.0,
            a_y: 0.0,
            a_radius: 1.0,
            a_start_angle: 0.0,
            a_end_angle: std::f32::consts::PI * 2.0,
            a_clockwise: false,
        }
    }
}

/// A 2D cubic Bezier curve. Port of `src/extras/curves/CubicBezierCurve.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CubicBezierCurve {
    /// The start point.
    pub v0: Vector2,
    /// The first control point.
    pub v1: Vector2,
    /// The second control point.
    pub v2: Vector2,
    /// The end point.
    pub v3: Vector2,
}

impl CubicBezierCurve {
    /// Constructs a new 2D cubic Bezier curve.
    #[must_use]
    pub fn new(v0: Vector2, v1: Vector2, v2: Vector2, v3: Vector2) -> Self {
        Self { v0, v1, v2, v3 }
    }

    /// Returns the point at interpolation factor `t` on the curve.
    ///
    /// Port of `CubicBezierCurve#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        Vector2::new(
            cubic_bezier(t, self.v0.x, self.v1.x, self.v2.x, self.v3.x),
            cubic_bezier(t, self.v0.y, self.v1.y, self.v2.y, self.v3.y),
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

/// A 3D cubic Bezier curve. Port of `src/extras/curves/CubicBezierCurve3.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CubicBezierCurve3 {
    /// The start point.
    pub v0: Vector3,
    /// The first control point.
    pub v1: Vector3,
    /// The second control point.
    pub v2: Vector3,
    /// The end point.
    pub v3: Vector3,
}

impl CubicBezierCurve3 {
    /// Constructs a new 3D cubic Bezier curve.
    #[must_use]
    pub fn new(v0: Vector3, v1: Vector3, v2: Vector3, v3: Vector3) -> Self {
        Self { v0, v1, v2, v3 }
    }

    /// Returns the point at interpolation factor `t` on the curve.
    ///
    /// Port of `CubicBezierCurve3#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector3 {
        Vector3::new(
            cubic_bezier(t, self.v0.x, self.v1.x, self.v2.x, self.v3.x),
            cubic_bezier(t, self.v0.y, self.v1.y, self.v2.y, self.v3.y),
            cubic_bezier(t, self.v0.z, self.v1.z, self.v2.z, self.v3.z),
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

/// A 2D quadratic Bezier curve. Port of `src/extras/curves/QuadraticBezierCurve.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuadraticBezierCurve {
    /// The start point.
    pub v0: Vector2,
    /// The control point.
    pub v1: Vector2,
    /// The end point.
    pub v2: Vector2,
}

impl QuadraticBezierCurve {
    /// Constructs a new 2D quadratic Bezier curve.
    #[must_use]
    pub fn new(v0: Vector2, v1: Vector2, v2: Vector2) -> Self {
        Self { v0, v1, v2 }
    }

    /// Returns the point at interpolation factor `t` on the curve.
    ///
    /// Port of `QuadraticBezierCurve#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        Vector2::new(
            quadratic_bezier(t, self.v0.x, self.v1.x, self.v2.x),
            quadratic_bezier(t, self.v0.y, self.v1.y, self.v2.y),
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

/// A 3D quadratic Bezier curve. Port of `src/extras/curves/QuadraticBezierCurve3.js`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuadraticBezierCurve3 {
    /// The start point.
    pub v0: Vector3,
    /// The control point.
    pub v1: Vector3,
    /// The end point.
    pub v2: Vector3,
}

impl QuadraticBezierCurve3 {
    /// Constructs a new 3D quadratic Bezier curve.
    #[must_use]
    pub fn new(v0: Vector3, v1: Vector3, v2: Vector3) -> Self {
        Self { v0, v1, v2 }
    }

    /// Returns the point at interpolation factor `t` on the curve.
    ///
    /// Port of `QuadraticBezierCurve3#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector3 {
        Vector3::new(
            quadratic_bezier(t, self.v0.x, self.v1.x, self.v2.x),
            quadratic_bezier(t, self.v0.y, self.v1.y, self.v2.y),
            quadratic_bezier(t, self.v0.z, self.v1.z, self.v2.z),
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = *source;
    }
}

/// A 2D spline curve through a list of points.
/// Port of `src/extras/curves/SplineCurve.js`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SplineCurve {
    /// The 2D points defining the curve.
    pub points: Vec<Vector2>,
}

impl SplineCurve {
    /// Constructs a new 2D spline curve through `points`.
    #[must_use]
    pub fn new(points: Vec<Vector2>) -> Self {
        Self { points }
    }

    /// Returns the point at interpolation factor `t` on the spline.
    ///
    /// Port of `SplineCurve#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        let points = &self.points;
        if points.is_empty() {
            return Vector2::NAN;
        }
        if points.len() == 1 {
            return points[0];
        }
        let p = (points.len() as f32 - 1.0) * t;

        let int_point = p.floor();
        let weight = p - int_point;

        let int_point = int_point as usize;
        let p0 = points[if int_point == 0 {
            int_point
        } else {
            int_point - 1
        }];
        let p1 = points[int_point];
        let p2 = points[if int_point > points.len() - 2 {
            points.len() - 1
        } else {
            int_point + 1
        }];
        let p3 = points[if int_point > points.len() - 3 {
            points.len() - 1
        } else {
            int_point + 2
        }];

        Vector2::new(
            catmull_rom(weight, p0.x, p1.x, p2.x, p3.x),
            catmull_rom(weight, p0.y, p1.y, p2.y, p3.y),
        )
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        self.points.clone_from(&source.points);
    }
}

/// The Catmull-Rom parameterization. Port of the `curveType` string.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CatmullRomCurveType {
    /// Centripetal parameterization (the upstream default).
    #[default]
    Centripetal,
    /// Chordal parameterization.
    Chordal,
    /// Uniform Catmull-Rom with a configurable tension.
    CatmullRom,
}

/// A 3D Catmull-Rom spline. Port of `src/extras/curves/CatmullRomCurve3.js`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CatmullRomCurve3 {
    /// The 3D points defining the curve.
    pub points: Vec<Vector3>,
    /// Whether the curve is closed.
    pub closed: bool,
    /// The curve type.
    pub curve_type: CatmullRomCurveType,
    /// Tension of the curve (only used for [`CatmullRomCurveType::CatmullRom`]).
    pub tension: f32,
}

/// Scratch space for the cubic polynomial coefficients used by
/// [`CatmullRomCurve3::get_point`]. Port of the `CubicPoly` closure.
#[derive(Clone, Copy, Debug, Default)]
struct CubicPoly {
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
}

impl CubicPoly {
    /// Computes the coefficients for `p(s) = c0 + c1*s + c2*s^2 + c3*s^3`
    /// with `p(0) = x0`, `p(1) = x1`, `p'(0) = t0`, `p'(1) = t1`.
    fn init(&mut self, x0: f32, x1: f32, t0: f32, t1: f32) {
        self.c0 = x0;
        self.c1 = t0;
        self.c2 = -3.0 * x0 + 3.0 * x1 - 2.0 * t0 - t1;
        self.c3 = 2.0 * x0 - 2.0 * x1 + t0 + t1;
    }

    /// Centripetal / uniform Catmull-Rom initialization.
    fn init_catmull_rom(&mut self, x0: f32, x1: f32, x2: f32, x3: f32, tension: f32) {
        self.init(x1, x2, tension * (x2 - x0), tension * (x3 - x1));
    }

    /// Non-uniform Catmull-Rom initialization.
    fn init_nonuniform_catmull_rom(
        &mut self,
        x0: f32,
        x1: f32,
        x2: f32,
        x3: f32,
        dt0: f32,
        dt1: f32,
        dt2: f32,
    ) {
        // compute tangents when parameterized in [t1,t2]
        let mut t1 = (x1 - x0) / dt0 - (x2 - x0) / (dt0 + dt1) + (x2 - x1) / dt1;
        let mut t2 = (x2 - x1) / dt1 - (x3 - x1) / (dt1 + dt2) + (x3 - x2) / dt2;

        // rescale tangents for parametrization in [0,1]
        t1 *= dt1;
        t2 *= dt1;

        self.init(x1, x2, t1, t2);
    }

    /// Evaluates the cubic polynomial at `t`.
    fn calc(&self, t: f32) -> f32 {
        let t2 = t * t;
        let t3 = t2 * t;
        self.c0 + self.c1 * t + self.c2 * t2 + self.c3 * t3
    }
}

impl CatmullRomCurve3 {
    /// Constructs a new Catmull-Rom curve through `points` with the upstream
    /// defaults (`closed = false`, centripetal, tension `0.5`).
    #[must_use]
    pub fn new(points: Vec<Vector3>) -> Self {
        Self {
            points,
            closed: false,
            curve_type: CatmullRomCurveType::Centripetal,
            tension: 0.5,
        }
    }

    /// Constructs a new Catmull-Rom curve with explicit options.
    #[must_use]
    pub fn with_options(
        points: Vec<Vector3>,
        closed: bool,
        curve_type: CatmullRomCurveType,
        tension: f32,
    ) -> Self {
        Self {
            points,
            closed,
            curve_type,
            tension,
        }
    }

    /// Returns the point at interpolation factor `t` on the curve.
    ///
    /// Port of `CatmullRomCurve3#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector3 {
        let points = &self.points;
        if points.is_empty() {
            return Vector3::NAN;
        }
        if points.len() == 1 {
            return points[0];
        }
        let l = points.len();

        let p = (l - usize::from(!self.closed)) as f32 * t;
        let mut int_point = p.floor() as i64;
        let mut weight = p - int_point as f32;

        if self.closed {
            int_point += if int_point > 0 {
                0
            } else {
                (int_point.abs() / l as i64 + 1) * l as i64
            };
        } else if weight == 0.0 && int_point == l as i64 - 1 {
            int_point = l as i64 - 2;
            weight = 1.0;
        }

        let int_point = int_point as usize;
        let l = l as i64;

        let p0 = if self.closed || int_point > 0 {
            points[(int_point as i64 - 1).rem_euclid(l) as usize]
        } else {
            // extrapolate first point
            (points[0] - points[1]) + points[0]
        };

        let p1 = points[int_point % l as usize];
        let p2 = points[(int_point + 1) % l as usize];

        let p3 = if self.closed || int_point as i64 + 2 < l {
            points[(int_point + 2) % l as usize]
        } else {
            // extrapolate last point
            (points[l as usize - 1] - points[l as usize - 2]) + points[l as usize - 1]
        };

        let mut px = CubicPoly::default();
        let mut py = CubicPoly::default();
        let mut pz = CubicPoly::default();

        match self.curve_type {
            CatmullRomCurveType::Centripetal | CatmullRomCurveType::Chordal => {
                // init Centripetal / Chordal Catmull-Rom
                let pow = if self.curve_type == CatmullRomCurveType::Chordal {
                    0.5
                } else {
                    0.25
                };
                let mut dt0 = p0.distance_sq_to(&p1).powf(pow);
                let mut dt1 = p1.distance_sq_to(&p2).powf(pow);
                let mut dt2 = p2.distance_sq_to(&p3).powf(pow);

                // safety check for repeated points
                if dt1 < 1e-4 {
                    dt1 = 1.0;
                }
                if dt0 < 1e-4 {
                    dt0 = dt1;
                }
                if dt2 < 1e-4 {
                    dt2 = dt1;
                }

                px.init_nonuniform_catmull_rom(p0.x, p1.x, p2.x, p3.x, dt0, dt1, dt2);
                py.init_nonuniform_catmull_rom(p0.y, p1.y, p2.y, p3.y, dt0, dt1, dt2);
                pz.init_nonuniform_catmull_rom(p0.z, p1.z, p2.z, p3.z, dt0, dt1, dt2);
            }
            CatmullRomCurveType::CatmullRom => {
                px.init_catmull_rom(p0.x, p1.x, p2.x, p3.x, self.tension);
                py.init_catmull_rom(p0.y, p1.y, p2.y, p3.y, self.tension);
                pz.init_catmull_rom(p0.z, p1.z, p2.z, p3.z, self.tension);
            }
        }

        Vector3::new(px.calc(weight), py.calc(weight), pz.calc(weight))
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        *self = source.clone();
    }
}

// ============================================================================
//  CurveKind + Curve (src/extras/core/Curve.js)
// ============================================================================

/// The concrete kind of a [`Curve`].
///
/// Rust has no inheritance, so the JavaScript class hierarchy
/// (`Curve` <- `CurvePath` <- `Path` <- `Shape`) is modelled as a wrapper
/// ([`Curve`]) around this enum. Each variant holds the concrete curve data.
#[derive(Clone, Debug)]
pub enum CurveKind {
    /// A 2D line segment.
    Line(LineCurve),
    /// A 3D line segment.
    Line3(LineCurve3),
    /// A 2D ellipse.
    Ellipse(EllipseCurve),
    /// A 2D arc.
    Arc(ArcCurve),
    /// A 2D cubic Bezier curve.
    CubicBezier(CubicBezierCurve),
    /// A 3D cubic Bezier curve.
    CubicBezier3(CubicBezierCurve3),
    /// A 2D quadratic Bezier curve.
    QuadraticBezier(QuadraticBezierCurve),
    /// A 3D quadratic Bezier curve.
    QuadraticBezier3(QuadraticBezierCurve3),
    /// A 2D spline curve.
    Spline(SplineCurve),
    /// A 3D Catmull-Rom curve.
    CatmullRom(CatmullRomCurve3),
    /// A curve path (a curve made of curves).
    CurvePath(CurvePath),
}

macro_rules! impl_from_curve_kind {
    ($(($ty:ident, $variant:ident)),* $(,)?) => {
        $(
            impl From<$ty> for Curve {
                /// Converts a concrete curve into the type-erased [`Curve`]
                /// wrapper.
                fn from(curve: $ty) -> Self {
                    Self::new(CurveKind::$variant(curve))
                }
            }
        )*
    };
}

impl_from_curve_kind!(
    (LineCurve, Line),
    (LineCurve3, Line3),
    (EllipseCurve, Ellipse),
    (ArcCurve, Arc),
    (CubicBezierCurve, CubicBezier),
    (CubicBezierCurve3, CubicBezier3),
    (QuadraticBezierCurve, QuadraticBezier),
    (QuadraticBezierCurve3, QuadraticBezier3),
    (SplineCurve, Spline),
    (CatmullRomCurve3, CatmullRom),
);

impl From<CurvePath> for Curve {
    /// Wraps a [`CurvePath`] into a [`Curve`].
    fn from(path: CurvePath) -> Self {
        Self::new(CurveKind::CurvePath(path))
    }
}

/// The abstract base curve. Port of `src/extras/core/Curve.js`.
///
/// The wrapper owns the base-class state (`arc_length_divisions`,
/// `needs_update`) and implements the arc-length machinery once; concrete
/// behaviour is dispatched through [`Curve::get_point`] on the
/// [`CurveKind`] enum.
#[derive(Clone, Debug)]
pub struct Curve {
    /// This value determines the amount of divisions when calculating the
    /// cumulative segment lengths of a curve via [`Curve::get_lengths`].
    /// Default `200`.
    pub arc_length_divisions: u32,
    /// Must be set to `true` if the curve parameters have changed.
    /// Default `false`.
    pub needs_update: bool,
    /// The concrete curve kind.
    pub kind: CurveKind,
}

impl Curve {
    /// Wraps `kind` into a [`Curve`] with the upstream default base state.
    #[must_use]
    pub fn new(kind: CurveKind) -> Self {
        Self {
            arc_length_divisions: 200,
            needs_update: false,
            kind,
        }
    }

    /// Returns the point at interpolation factor `t`.
    ///
    /// Port of `Curve#getPoint`. For a [`CurveKind::CurvePath`] this is the
    /// path-aware point; `None` (out of range) is mapped to the origin,
    /// mirroring the JavaScript `null` return.
    #[must_use]
    pub fn get_point(&self, t: f32) -> CurvePoint {
        match &self.kind {
            CurveKind::Line(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::Line3(c) => CurvePoint::V3(c.get_point(t)),
            CurveKind::Ellipse(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::Arc(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::CubicBezier(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::CubicBezier3(c) => CurvePoint::V3(c.get_point(t)),
            CurveKind::QuadraticBezier(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::QuadraticBezier3(c) => CurvePoint::V3(c.get_point(t)),
            CurveKind::Spline(c) => CurvePoint::V2(c.get_point(t)),
            CurveKind::CatmullRom(c) => CurvePoint::V3(c.get_point(t)),
            CurveKind::CurvePath(path) => {
                path.get_point(t).unwrap_or(CurvePoint::V2(Vector2::ZERO))
            }
        }
    }

    /// Returns the point at the arc-length parameter `u`.
    ///
    /// Port of `Curve#getPointAt`.
    #[must_use]
    pub fn get_point_at(&self, u: f32) -> CurvePoint {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_point(t)
    }

    /// Samples the curve at `divisions + 1` evenly spaced `t` values.
    ///
    /// Port of `Curve#getPoints`.
    #[must_use]
    pub fn get_points(&self, divisions: u32) -> Vec<CurvePoint> {
        if let CurveKind::CurvePath(path) = &self.kind {
            return path.get_points(divisions);
        }
        let mut points = Vec::with_capacity(divisions as usize + 1);
        for d in 0..=divisions {
            points.push(self.get_point(d as f32 / divisions as f32));
        }
        points
    }

    /// Samples the curve at `divisions + 1` arc-length equidistant points.
    ///
    /// Port of `Curve#getSpacedPoints`.
    #[must_use]
    pub fn get_spaced_points(&self, divisions: u32) -> Vec<CurvePoint> {
        if let CurveKind::CurvePath(path) = &self.kind {
            return path.get_spaced_points(divisions);
        }
        let mut points = Vec::with_capacity(divisions as usize + 1);
        for d in 0..=divisions {
            points.push(self.get_point_at(d as f32 / divisions as f32));
        }
        points
    }

    /// Returns the total arc length of the curve.
    ///
    /// Port of `Curve#getLength`.
    #[must_use]
    pub fn get_length(&self) -> f32 {
        if let CurveKind::CurvePath(path) = &self.kind {
            return path.get_length();
        }
        let lengths = self.get_lengths(self.arc_length_divisions);
        *lengths.last().unwrap_or(&0.0)
    }

    /// Returns the cumulative segment lengths of the curve.
    ///
    /// Port of `Curve#getLengths`.
    #[must_use]
    pub fn get_lengths(&self, divisions: u32) -> Vec<f32> {
        curve_get_lengths(&|t| self.get_point(t), divisions)
    }

    /// Maps an arc-length parameter `u` (and optional absolute `distance`) to
    /// the corresponding `t`.
    ///
    /// Port of `Curve#getUtoTmapping`.
    #[must_use]
    pub fn get_u_to_t_mapping(&self, u: f32, distance: Option<f32>) -> f32 {
        curve_get_u_to_t_mapping(
            &|t| self.get_point(t),
            self.arc_length_divisions,
            u,
            distance,
        )
    }

    /// Returns the unit tangent at interpolation factor `t`.
    ///
    /// Port of `Curve#getTangent`.
    #[must_use]
    pub fn get_tangent(&self, t: f32) -> CurvePoint {
        match &self.kind {
            CurveKind::Line(c) => CurvePoint::V2(c.get_tangent(t)),
            CurveKind::Line3(c) => CurvePoint::V3(c.get_tangent(t)),
            _ => curve_get_tangent(&|u| self.get_point(u), t),
        }
    }

    /// Returns the unit tangent at the arc-length parameter `u`.
    ///
    /// Port of `Curve#getTangentAt`.
    #[must_use]
    pub fn get_tangent_at(&self, u: f32) -> CurvePoint {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_tangent(t)
    }

    /// Generates the Frenet frames of the curve.
    ///
    /// Port of `Curve#computeFrenetFrames`. Requires a 3D curve; 2D curves are
    /// lifted into the XY plane (`z = 0`) exactly like the JavaScript code
    /// would when fed a `Vector2`.
    #[must_use]
    pub fn compute_frenet_frames(&self, segments: u32, closed: bool) -> FrenetFrames {
        curve_compute_frenet_frames(&|u| self.get_tangent_at(u), segments, closed)
    }

    /// Marks the arc-length cache as dirty.
    ///
    /// Port of `Curve#updateArcLengths`. The cache is elided in this port, so
    /// this only flips [`Curve::needs_update`].
    pub fn update_arc_lengths(&mut self) {
        self.needs_update = true;
        if let CurveKind::CurvePath(path) = &mut self.kind {
            path.needs_update = true;
        }
    }

    /// Returns `true` if this curve is a [`CatmullRomCurve3`].
    ///
    /// Port of the `isCatmullRomCurve3` flag.
    #[must_use]
    pub const fn is_catmull_rom_curve3(&self) -> bool {
        matches!(self.kind, CurveKind::CatmullRom(_))
    }

    /// Returns `true` if this curve is an [`EllipseCurve`].
    #[must_use]
    pub const fn is_ellipse_curve(&self) -> bool {
        matches!(self.kind, CurveKind::Ellipse(_))
    }

    /// Returns `true` if this curve is a [`LineCurve`].
    #[must_use]
    pub const fn is_line_curve(&self) -> bool {
        matches!(self.kind, CurveKind::Line(_))
    }

    /// Returns `true` if this curve is a [`LineCurve3`].
    #[must_use]
    pub const fn is_line_curve3(&self) -> bool {
        matches!(self.kind, CurveKind::Line3(_))
    }

    /// Returns `true` if this curve is a [`SplineCurve`].
    #[must_use]
    pub const fn is_spline_curve(&self) -> bool {
        matches!(self.kind, CurveKind::Spline(_))
    }

    /// Returns the number of points of a [`SplineCurve`] (0 for other kinds).
    #[must_use]
    pub fn spline_point_count(&self) -> usize {
        match &self.kind {
            CurveKind::Spline(c) => c.points.len(),
            _ => 0,
        }
    }

    /// Returns the `closed` flag of a [`CatmullRomCurve3`] (false otherwise).
    #[must_use]
    pub fn catmull_rom_closed(&self) -> bool {
        match &self.kind {
            CurveKind::CatmullRom(c) => c.closed,
            _ => false,
        }
    }

    /// Returns a reference to the inner [`CurveKind`].
    #[must_use]
    pub const fn kind(&self) -> &CurveKind {
        &self.kind
    }

    /// Copies the values of `source` into this curve.
    pub fn copy(&mut self, source: &Self) {
        self.arc_length_divisions = source.arc_length_divisions;
        self.needs_update = source.needs_update;
        self.kind = source.kind.clone();
    }
}

impl Default for Curve {
    /// A zero-length [`LineCurve`] at the origin.
    fn default() -> Self {
        Self::new(CurveKind::Line(LineCurve::default()))
    }
}

/// Shared arc-length machinery, ported once from `Curve.js`.
fn curve_get_lengths(get_point: &dyn Fn(f32) -> CurvePoint, divisions: u32) -> Vec<f32> {
    let mut cache = Vec::with_capacity(divisions as usize + 1);
    let mut sum = 0.0;
    let mut last = get_point(0.0);
    cache.push(0.0);
    for p in 1..=divisions {
        let current = get_point(p as f32 / divisions as f32);
        sum += current.distance_to(&last);
        cache.push(sum);
        last = current;
    }
    cache
}

/// Shared `getUtoTmapping` machinery, ported once from `Curve.js`.
fn curve_get_u_to_t_mapping(
    get_point: &dyn Fn(f32) -> CurvePoint,
    arc_length_divisions: u32,
    u: f32,
    distance: Option<f32>,
) -> f32 {
    let arc_lengths = curve_get_lengths(get_point, arc_length_divisions);
    let il = arc_lengths.len();
    if il == 0 {
        return 0.0;
    }

    // JavaScript `if (distance)` is falsy for 0 and NaN.
    let target_arc_length = match distance {
        Some(d) if d != 0.0 && !d.is_nan() => d,
        _ => u * arc_lengths[il - 1],
    };

    // binary search for the index with largest value smaller than target u distance
    let mut i: i64;
    let mut low: i64 = 0;
    let mut high: i64 = il as i64 - 1;
    while low <= high {
        i = low + (high - low) / 2; // Math.floor
        let comparison = arc_lengths[i as usize] - target_arc_length;
        if comparison < 0.0 {
            low = i + 1;
        } else if comparison > 0.0 {
            high = i - 1;
        } else {
            high = i;
            break;
        }
    }

    i = high;
    if i < 0 {
        // JavaScript would index with -1 and propagate NaN.
        return f32::NAN;
    }
    let i = i as usize;

    if arc_lengths[i] == target_arc_length {
        return i as f32 / (il - 1) as f32;
    }

    // we could get finer grain at lengths, or use simple interpolation between two points
    if i + 1 >= il {
        // JavaScript would read past the end and propagate NaN.
        return f32::NAN;
    }

    let length_before = arc_lengths[i];
    let length_after = arc_lengths[i + 1];

    let segment_length = length_after - length_before;

    // determine where we are between the 'before' and 'after' points
    let segment_fraction = (target_arc_length - length_before) / segment_length;

    // add that fractional amount to t
    (i as f32 + segment_fraction) / (il - 1) as f32
}

/// Shared `getTangent` machinery, ported once from `Curve.js`.
fn curve_get_tangent(get_point: &dyn Fn(f32) -> CurvePoint, t: f32) -> CurvePoint {
    let delta = 0.0001;
    let t1 = (t - delta).max(0.0);
    let t2 = (t + delta).min(1.0);
    let pt1 = get_point(t1);
    let pt2 = get_point(t2);
    pt2.sub_point(&pt1).normalize()
}

/// Shared `computeFrenetFrames` machinery, ported once from `Curve.js`.
fn curve_compute_frenet_frames(
    get_tangent_at: &dyn Fn(f32) -> CurvePoint,
    segments: u32,
    closed: bool,
) -> FrenetFrames {
    // see http://www.cs.indiana.edu/pub/techreports/TR425.pdf
    let mut tangents = Vec::with_capacity(segments as usize + 1);
    let mut normals = Vec::with_capacity(segments as usize + 1);
    let mut binormals = Vec::with_capacity(segments as usize + 1);

    // compute the tangent vectors for each segment on the curve
    for i in 0..=segments {
        let u = i as f32 / segments as f32;
        tangents.push(get_tangent_at(u).to_vector3());
    }

    // select an initial normal vector perpendicular to the first tangent vector,
    // and in the direction of the minimum tangent xyz component
    let mut normal = Vector3::ZERO;
    let mut min = f32::MAX;
    let tx = tangents[0].x.abs();
    let ty = tangents[0].y.abs();
    let tz = tangents[0].z.abs();

    if tx <= min {
        min = tx;
        normal = Vector3::new(1.0, 0.0, 0.0);
    }
    if ty <= min {
        min = ty;
        normal = Vector3::new(0.0, 1.0, 0.0);
    }
    if tz <= min {
        normal = Vector3::new(0.0, 0.0, 1.0);
    }

    let mut vec = Vector3::ZERO;
    vec = vec.cross_vectors(&tangents[0], &normal).normalize();

    let mut n0 = Vector3::ZERO;
    n0 = n0.cross_vectors(&tangents[0], &vec);
    normals.push(n0);

    let mut b0 = Vector3::ZERO;
    b0 = b0.cross_vectors(&tangents[0], &normals[0]);
    binormals.push(b0);

    // compute the slowly-varying normal and binormal vectors for each segment on the curve
    for i in 1..=segments as usize {
        let mut ni = normals[i - 1];
        let mut bi = binormals[i - 1];

        vec = vec.cross_vectors(&tangents[i - 1], &tangents[i]);

        if vec.length() > f32::EPSILON {
            vec = vec.normalize();
            let theta = clamp(tangents[i - 1].dot(&tangents[i]), -1.0, 1.0).acos(); // clamp for floating pt errors
            let mat = Matrix4::make_rotation_axis(&vec, theta);
            ni = ni.apply_matrix4(&mat);
        }

        bi = bi.cross_vectors(&tangents[i], &ni);
        normals.push(ni);
        binormals.push(bi);
    }

    // if the curve is closed, postprocess the vectors so the first and last normal vectors are the same
    if closed {
        let mut theta = clamp(normals[0].dot(&normals[segments as usize]), -1.0, 1.0).acos();
        theta /= segments as f32;

        let mut cross = Vector3::ZERO;
        cross = cross.cross_vectors(&normals[0], &normals[segments as usize]);
        if tangents[0].dot(&cross) > 0.0 {
            theta = -theta;
        }

        for i in 1..=segments as usize {
            // twist a little...
            let mat = Matrix4::make_rotation_axis(&tangents[i], theta * i as f32);
            normals[i] = normals[i].apply_matrix4(&mat);
            binormals[i] = binormals[i].cross_vectors(&tangents[i], &normals[i]);
        }
    }

    FrenetFrames {
        tangents,
        normals,
        binormals,
    }
}

// ============================================================================
//  CurvePath (src/extras/core/CurvePath.js)
// ============================================================================

/// A base class extending [`Curve`]: an array of connected curves that
/// retains the API of a curve. Port of `src/extras/core/CurvePath.js`.
#[derive(Clone, Debug)]
pub struct CurvePath {
    /// The array of curves defining the path.
    pub curves: Vec<Curve>,
    /// Whether the path should automatically be closed by a line curve.
    /// Default `false`.
    pub auto_close: bool,
    /// This value determines the amount of divisions when calculating the
    /// cumulative segment lengths. Default `200`.
    pub arc_length_divisions: u32,
    /// Must be set to `true` if the curve parameters have changed.
    pub needs_update: bool,
}

impl CurvePath {
    /// Constructs an empty curve path with the upstream default base state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            curves: Vec::new(),
            auto_close: false,
            arc_length_divisions: 200,
            needs_update: false,
        }
    }

    /// Adds a curve to this curve path.
    pub fn add(&mut self, curve: Curve) {
        self.curves.push(curve);
    }

    /// Adds a line curve to close the path.
    ///
    /// Port of `CurvePath#closePath`.
    pub fn close_path(&mut self) {
        if self.curves.is_empty() {
            return;
        }
        // Add a line curve if start and end of lines are not connected
        let start_point = self.curves[0].get_point(0.0);
        let end_point = self.curves[self.curves.len() - 1].get_point(1.0);

        if start_point != end_point {
            // JavaScript: `new Curves[ lineType ]( endPoint, startPoint )`
            let line = if start_point.is_2d() {
                Curve::from(LineCurve::new(
                    end_point.to_vector2(),
                    start_point.to_vector2(),
                ))
            } else {
                Curve::from(LineCurve3::new(
                    end_point.to_vector3(),
                    start_point.to_vector3(),
                ))
            };
            self.curves.push(line);
        }
    }

    /// Returns the point at interpolation factor `t`, or `None` when `t` is
    /// out of range (mirroring the JavaScript `null` return).
    ///
    /// Port of `CurvePath#getPoint`.
    #[must_use]
    pub fn get_point(&self, t: f32) -> Option<CurvePoint> {
        // To get accurate point with reference to
        // entire path distance at time t,
        // following has to be done:
        // 1. Length of each sub path have to be known
        // 2. Locate and identify type of curve
        // 3. Get t for the curve
        // 4. Return curve.getPointAt(t')
        let d = t * self.get_length();
        let curve_lengths = self.get_curve_lengths();
        let mut i = 0;

        // To think about boundaries points.
        while i < curve_lengths.len() {
            if curve_lengths[i] >= d {
                let diff = curve_lengths[i] - d;
                let curve = &self.curves[i];

                let segment_length = curve.get_length();
                let u = if segment_length == 0.0 {
                    0.0
                } else {
                    1.0 - diff / segment_length
                };

                return Some(curve.get_point_at(u));
            }
            i += 1;
        }

        None
    }

    /// Returns the total length of the path (sum of the sub-curve lengths).
    ///
    /// Port of `CurvePath#getLength`.
    #[must_use]
    pub fn get_length(&self) -> f32 {
        // We cannot use the default THREE.Curve getPoint() with getLength() because in
        // THREE.Curve, getLength() depends on getPoint() but in THREE.CurvePath
        // getPoint() depends on getLength
        let lens = self.get_curve_lengths();
        *lens.last().unwrap_or(&0.0)
    }

    /// Marks the curve-length cache as dirty.
    ///
    /// Port of `CurvePath#updateArcLengths`. The cache is elided in this port.
    pub fn update_arc_lengths(&mut self) {
        self.needs_update = true;
    }

    /// Returns the cumulative lengths of the defined curves.
    ///
    /// Port of `CurvePath#getCurveLengths`.
    #[must_use]
    pub fn get_curve_lengths(&self) -> Vec<f32> {
        // Compute lengths and cache them
        // We cannot overwrite getLengths() because UtoT mapping uses it.
        // We use cache values if curves and cache array are same length
        let mut lengths = Vec::with_capacity(self.curves.len());
        let mut sums = 0.0;
        for curve in &self.curves {
            sums += curve.get_length();
            lengths.push(sums);
        }
        lengths
    }

    /// Samples the path at `divisions + 1` arc-length equidistant points.
    ///
    /// Port of `CurvePath#getSpacedPoints` (default `divisions = 40`).
    #[must_use]
    pub fn get_spaced_points(&self, divisions: u32) -> Vec<CurvePoint> {
        let mut points = Vec::with_capacity(divisions as usize + 2);
        for i in 0..=divisions {
            if let Some(point) = self.get_point(i as f32 / divisions as f32) {
                points.push(point);
            }
        }
        if self.auto_close {
            if let Some(first) = points.first().copied() {
                points.push(first);
            }
        }
        points
    }

    /// Samples each curve of the path, removing consecutive duplicate points.
    ///
    /// Port of `CurvePath#getPoints` (default `divisions = 12`).
    #[must_use]
    pub fn get_points(&self, divisions: u32) -> Vec<CurvePoint> {
        let mut points: Vec<CurvePoint> = Vec::new();
        let mut last: Option<CurvePoint> = None;

        for curve in &self.curves {
            let resolution = if curve.is_ellipse_curve() {
                divisions * 2
            } else if curve.is_line_curve() || curve.is_line_curve3() {
                1
            } else if curve.is_spline_curve() {
                divisions * curve.spline_point_count() as u32
            } else {
                divisions
            };

            let pts = curve.get_points(resolution);

            for point in pts {
                if let Some(last_point) = last {
                    if last_point == point {
                        continue; // ensures no consecutive points are duplicates
                    }
                }
                points.push(point);
                last = Some(point);
            }
        }

        if self.auto_close && points.len() > 1 && points[points.len() - 1] != points[0] {
            let first = points[0];
            points.push(first);
        }

        points
    }

    /// Returns the point at the arc-length parameter `u`.
    ///
    /// Port of the inherited `Curve#getPointAt`.
    #[must_use]
    pub fn get_point_at(&self, u: f32) -> Option<CurvePoint> {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_point(t)
    }

    /// Returns the cumulative segment lengths of the path.
    ///
    /// Port of the inherited `Curve#getLengths`.
    #[must_use]
    pub fn get_lengths(&self, divisions: u32) -> Vec<f32> {
        curve_get_lengths(
            &|t| self.get_point(t).unwrap_or(CurvePoint::V2(Vector2::ZERO)),
            divisions,
        )
    }

    /// Maps an arc-length parameter `u` to the corresponding `t`.
    ///
    /// Port of the inherited `Curve#getUtoTmapping`.
    #[must_use]
    pub fn get_u_to_t_mapping(&self, u: f32, distance: Option<f32>) -> f32 {
        curve_get_u_to_t_mapping(
            &|t| self.get_point(t).unwrap_or(CurvePoint::V2(Vector2::ZERO)),
            self.arc_length_divisions,
            u,
            distance,
        )
    }

    /// Returns the unit tangent at interpolation factor `t`.
    ///
    /// Port of the inherited `Curve#getTangent`.
    #[must_use]
    pub fn get_tangent(&self, t: f32) -> Option<CurvePoint> {
        Some(curve_get_tangent(
            &|u| self.get_point(u).unwrap_or(CurvePoint::V2(Vector2::ZERO)),
            t,
        ))
    }

    /// Returns the unit tangent at the arc-length parameter `u`.
    ///
    /// Port of the inherited `Curve#getTangentAt`.
    #[must_use]
    pub fn get_tangent_at(&self, u: f32) -> Option<CurvePoint> {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_tangent(t)
    }

    /// Generates the Frenet frames of the path.
    ///
    /// Port of the inherited `Curve#computeFrenetFrames`.
    #[must_use]
    pub fn compute_frenet_frames(&self, segments: u32, closed: bool) -> FrenetFrames {
        curve_compute_frenet_frames(
            &|u| {
                self.get_tangent_at(u)
                    .unwrap_or(CurvePoint::V2(Vector2::ZERO))
            },
            segments,
            closed,
        )
    }

    /// Copies the values of `source` into this curve path.
    pub fn copy(&mut self, source: &Self) {
        self.curves.clone_from(&source.curves);
        self.auto_close = source.auto_close;
        self.arc_length_divisions = source.arc_length_divisions;
        self.needs_update = source.needs_update;
    }
}

impl Default for CurvePath {
    /// An empty curve path.
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
//  Path (src/extras/core/Path.js)
// ============================================================================

/// A 2D path representation, similar to the 2D Canvas API.
/// Port of `src/extras/core/Path.js`.
///
/// Owns a [`CurvePath`] (the JavaScript base class) and derefs to it, so all
/// inherited `CurvePath` / `Curve` methods are available directly.
#[derive(Clone, Debug)]
pub struct Path {
    /// The underlying curve path (the JavaScript base class).
    pub curve_path: CurvePath,
    /// The current offset of the path. Any new curve added will start here.
    pub current_point: Vector2,
}

impl Path {
    /// Constructs an empty path.
    #[must_use]
    pub fn new() -> Self {
        Self {
            curve_path: CurvePath::new(),
            current_point: Vector2::ZERO,
        }
    }

    /// Constructs a path from a list of points (connected by line curves).
    #[must_use]
    pub fn from_points(points: &[Vector2]) -> Self {
        let mut path = Self::new();
        path.set_from_points(points);
        path
    }

    /// Creates a path from the given list of points, added as line curves.
    ///
    /// Port of `Path#setFromPoints`.
    pub fn set_from_points(&mut self, points: &[Vector2]) {
        if points.is_empty() {
            return;
        }
        self.move_to(points[0].x, points[0].y);
        for point in &points[1..] {
            self.line_to(point.x, point.y);
        }
    }

    /// Moves [`Path::current_point`] to the given point.
    ///
    /// Port of `Path#moveTo`.
    pub fn move_to(&mut self, x: f32, y: f32) {
        self.current_point = self.current_point.set(x, y);
    }

    /// Adds a [`LineCurve`] connecting the current point with `(x, y)`.
    ///
    /// Port of `Path#lineTo`.
    pub fn line_to(&mut self, x: f32, y: f32) {
        let curve = LineCurve::new(self.current_point, Vector2::new(x, y));
        self.curve_path.curves.push(Curve::from(curve));
        self.current_point = self.current_point.set(x, y);
    }

    /// Adds a [`QuadraticBezierCurve`] from the current point to `(a_x, a_y)`.
    ///
    /// Port of `Path#quadraticCurveTo`.
    pub fn quadratic_curve_to(&mut self, a_cpx: f32, a_cpy: f32, a_x: f32, a_y: f32) {
        let curve = QuadraticBezierCurve::new(
            self.current_point,
            Vector2::new(a_cpx, a_cpy),
            Vector2::new(a_x, a_y),
        );
        self.curve_path.curves.push(Curve::from(curve));
        self.current_point = self.current_point.set(a_x, a_y);
    }

    /// Adds a [`CubicBezierCurve`] from the current point to `(a_x, a_y)`.
    ///
    /// Port of `Path#bezierCurveTo`.
    pub fn bezier_curve_to(
        &mut self,
        a_cp1x: f32,
        a_cp1y: f32,
        a_cp2x: f32,
        a_cp2y: f32,
        a_x: f32,
        a_y: f32,
    ) {
        let curve = CubicBezierCurve::new(
            self.current_point,
            Vector2::new(a_cp1x, a_cp1y),
            Vector2::new(a_cp2x, a_cp2y),
            Vector2::new(a_x, a_y),
        );
        self.curve_path.curves.push(Curve::from(curve));
        self.current_point = self.current_point.set(a_x, a_y);
    }

    /// Adds a [`SplineCurve`] from the current point through `pts`.
    ///
    /// Port of `Path#splineThru`.
    pub fn spline_thru(&mut self, pts: &[Vector2]) {
        if pts.is_empty() {
            return;
        }
        let mut npts = Vec::with_capacity(pts.len() + 1);
        npts.push(self.current_point);
        npts.extend_from_slice(pts);

        let curve = SplineCurve::new(npts);
        self.curve_path.curves.push(Curve::from(curve));
        self.current_point = pts[pts.len() - 1];
    }

    /// Adds an arc as an [`EllipseCurve`], positioned relative to the current
    /// point.
    ///
    /// Port of `Path#arc`.
    pub fn arc(
        &mut self,
        a_x: f32,
        a_y: f32,
        a_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
    ) {
        let x0 = self.current_point.x;
        let y0 = self.current_point.y;
        self.absarc(
            a_x + x0,
            a_y + y0,
            a_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
        );
    }

    /// Adds an absolutely positioned arc as an [`EllipseCurve`].
    ///
    /// Port of `Path#absarc`.
    pub fn absarc(
        &mut self,
        a_x: f32,
        a_y: f32,
        a_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
    ) {
        self.absellipse(
            a_x,
            a_y,
            a_radius,
            a_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
            0.0,
        );
    }

    /// Adds an ellipse as an [`EllipseCurve`], positioned relative to the
    /// current point.
    ///
    /// Port of `Path#ellipse`.
    pub fn ellipse(
        &mut self,
        a_x: f32,
        a_y: f32,
        x_radius: f32,
        y_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
        a_rotation: f32,
    ) {
        let x0 = self.current_point.x;
        let y0 = self.current_point.y;
        self.absellipse(
            a_x + x0,
            a_y + y0,
            x_radius,
            y_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
            a_rotation,
        );
    }

    /// Adds an absolutely positioned ellipse as an [`EllipseCurve`].
    ///
    /// Port of `Path#absellipse`.
    pub fn absellipse(
        &mut self,
        a_x: f32,
        a_y: f32,
        x_radius: f32,
        y_radius: f32,
        a_start_angle: f32,
        a_end_angle: f32,
        a_clockwise: bool,
        a_rotation: f32,
    ) {
        let curve = EllipseCurve::new(
            a_x,
            a_y,
            x_radius,
            y_radius,
            a_start_angle,
            a_end_angle,
            a_clockwise,
            a_rotation,
        );

        if !self.curve_path.curves.is_empty() {
            // if a previous curve is present, attempt to join
            let first_point = curve.get_point(0.0);

            if first_point != self.current_point {
                self.line_to(first_point.x, first_point.y);
            }
        }

        self.curve_path.curves.push(Curve::from(curve));

        let last_point = curve.get_point(1.0);
        self.current_point = last_point;
    }

    /// Returns the point at interpolation factor `t` (typed 2D).
    #[must_use]
    pub fn get_point(&self, t: f32) -> Vector2 {
        self.curve_path
            .get_point(t)
            .unwrap_or(CurvePoint::V2(Vector2::ZERO))
            .to_vector2()
    }

    /// Samples the path at `divisions + 1` points (typed 2D).
    #[must_use]
    pub fn get_points(&self, divisions: u32) -> Vec<Vector2> {
        self.curve_path
            .get_points(divisions)
            .into_iter()
            .map(CurvePoint::to_vector2)
            .collect()
    }

    /// Samples the path at `divisions + 1` arc-length equidistant points
    /// (typed 2D).
    #[must_use]
    pub fn get_spaced_points(&self, divisions: u32) -> Vec<Vector2> {
        self.curve_path
            .get_spaced_points(divisions)
            .into_iter()
            .map(CurvePoint::to_vector2)
            .collect()
    }

    /// Returns the total length of the path.
    #[must_use]
    pub fn get_length(&self) -> f32 {
        self.curve_path.get_length()
    }

    /// Returns the point at the arc-length parameter `u` (typed 2D).
    #[must_use]
    pub fn get_point_at(&self, u: f32) -> Vector2 {
        self.curve_path
            .get_point_at(u)
            .unwrap_or(CurvePoint::V2(Vector2::ZERO))
            .to_vector2()
    }

    /// Returns the unit tangent at interpolation factor `t` (typed 2D).
    #[must_use]
    pub fn get_tangent(&self, t: f32) -> Vector2 {
        self.curve_path
            .get_tangent(t)
            .unwrap_or(CurvePoint::V2(Vector2::ZERO))
            .to_vector2()
    }

    /// Returns the unit tangent at the arc-length parameter `u` (typed 2D).
    #[must_use]
    pub fn get_tangent_at(&self, u: f32) -> Vector2 {
        self.curve_path
            .get_tangent_at(u)
            .unwrap_or(CurvePoint::V2(Vector2::ZERO))
            .to_vector2()
    }

    /// Copies the values of `source` into this path.
    pub fn copy(&mut self, source: &Self) {
        self.curve_path.copy(&source.curve_path);
        self.current_point = source.current_point;
    }
}

impl Default for Path {
    /// An empty path.
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for Path {
    type Target = CurvePath;

    fn deref(&self) -> &Self::Target {
        &self.curve_path
    }
}

impl DerefMut for Path {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.curve_path
    }
}

// ============================================================================
//  Shape (src/extras/core/Shape.js)
// ============================================================================

/// The contour data returned by [`Shape::extract_points`].
///
/// Port of the `{ shape, holes }` object returned by `Shape#extractPoints`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtractPoints {
    /// The outer contour as a list of 2D points.
    pub shape: Vec<Vector2>,
    /// The holes, each as a list of 2D points.
    pub holes: Vec<Vec<Vector2>>,
}

/// Defines an arbitrary 2D shape plane using paths with optional holes.
/// Port of `src/extras/core/Shape.js`.
///
/// Owns a [`Path`] (the JavaScript base class) and derefs to it, so all
/// inherited `Path` / `CurvePath` / `Curve` methods are available directly.
#[derive(Clone, Debug)]
pub struct Shape {
    /// The underlying path (the JavaScript base class).
    pub path: Path,
    /// The UUID of the shape.
    pub uuid: String,
    /// The holes in the shape. Hole definitions must use the opposite winding
    /// order (CW/CCW) than the outer shape.
    pub holes: Vec<Path>,
}

impl Shape {
    /// Constructs an empty shape.
    #[must_use]
    pub fn new() -> Self {
        Self {
            path: Path::new(),
            uuid: generate_uuid(),
            holes: Vec::new(),
        }
    }

    /// Constructs a shape from a list of points (connected by line curves).
    #[must_use]
    pub fn from_points(points: &[Vector2]) -> Self {
        let mut shape = Self::new();
        shape.path.set_from_points(points);
        shape
    }

    /// Returns an array representing each contour of the holes as a list of
    /// 2D points.
    ///
    /// Port of `Shape#getPointsHoles`.
    #[must_use]
    pub fn get_points_holes(&self, divisions: u32) -> Vec<Vec<Vector2>> {
        self.holes
            .iter()
            .map(|hole| hole.get_points(divisions))
            .collect()
    }

    /// Returns the contour data for the shape and its holes.
    ///
    /// Port of `Shape#extractPoints`.
    #[must_use]
    pub fn extract_points(&self, divisions: u32) -> ExtractPoints {
        ExtractPoints {
            shape: self.get_points(divisions),
            holes: self.get_points_holes(divisions),
        }
    }

    /// Copies the values of `source` into this shape.
    pub fn copy(&mut self, source: &Self) {
        self.path.copy(&source.path);
        self.uuid.clone_from(&source.uuid);
        self.holes.clone_from(&source.holes);
    }
}

impl Default for Shape {
    /// An empty shape.
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for Shape {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl DerefMut for Shape {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.path
    }
}

// ============================================================================
//  ShapeUtils (src/extras/ShapeUtils.js)
// ============================================================================

/// Utility functions for shapes. Port of `src/extras/ShapeUtils.js`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShapeUtils;

impl ShapeUtils {
    /// Calculates the signed area of a 2D contour polygon. The result is
    /// negative for a clockwise winding order.
    ///
    /// Port of `ShapeUtils.area`.
    #[must_use]
    pub fn area(contour: &[Vector2]) -> f32 {
        let n = contour.len();
        let mut a = 0.0;
        if n == 0 {
            return 0.0;
        }
        let mut p = n - 1;
        for q in 0..n {
            a += contour[p].x * contour[q].y - contour[q].x * contour[p].y;
            p = q;
        }
        a * 0.5
    }

    /// Returns `true` if the given contour uses a clockwise winding order.
    ///
    /// Port of `ShapeUtils.isClockWise`.
    #[must_use]
    pub fn is_clock_wise(pts: &[Vector2]) -> bool {
        Self::area(pts) < 0.0
    }

    /// Triangulates the given shape definition.
    ///
    /// Port of `ShapeUtils.triangulateShape`. Unlike the JavaScript version,
    /// this does **not** mutate `contour` / `holes` (duplicate end points are
    /// removed on copies).
    #[must_use]
    pub fn triangulate_shape(contour: &[Vector2], holes: &[Vec<Vector2>]) -> Vec<[u32; 3]> {
        let mut vertices: Vec<f32> = Vec::new(); // flat array like [x0,y0, x1,y1, ...]
        let mut hole_indices: Vec<u32> = Vec::new(); // array of hole indices

        let contour = remove_dup_end_points(contour);
        add_contour(&mut vertices, &contour);

        let mut hole_index = contour.len() as u32;

        let holes: Vec<Vec<Vector2>> = holes.iter().map(|h| remove_dup_end_points(h)).collect();

        for hole in &holes {
            hole_indices.push(hole_index);
            hole_index += hole.len() as u32;
            add_contour(&mut vertices, hole);
        }

        let triangles = Earcut::triangulate(&vertices, &hole_indices);

        triangles
            .chunks_exact(3)
            .map(|face| [face[0], face[1], face[2]])
            .collect()
    }
}

/// Removes a duplicate end point (mirrors the private `removeDupEndPts`).
fn remove_dup_end_points(points: &[Vector2]) -> Vec<Vector2> {
    let mut points = points.to_vec();
    let l = points.len();
    if l > 2 && points[l - 1] == points[0] {
        points.pop();
    }
    points
}

/// Appends the flat `(x, y)` coordinates of `contour` (mirrors `addContour`).
fn add_contour(vertices: &mut Vec<f32>, contour: &[Vector2]) {
    for point in contour {
        vertices.push(point.x);
        vertices.push(point.y);
    }
}

// ============================================================================
//  Earcut (src/extras/Earcut.js + src/extras/lib/earcut.js)
// ============================================================================

/// The result of [`Earcut::flatten`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flattened {
    /// The flat vertex coordinates.
    pub vertices: Vec<f32>,
    /// The hole indices.
    pub holes: Vec<u32>,
    /// The number of coordinates per vertex.
    pub dimensions: usize,
}

/// An implementation of the earcut polygon triangulation algorithm.
///
/// Port of `src/extras/Earcut.js` and the bundled mapbox/earcut v3.0.2
/// (`src/extras/lib/earcut.js`). The triangulation is a faithful port: the
/// same linked-list ear slicing, z-order hashed ear test, hole elimination
/// (David Eberly's bridge algorithm), local-intersection curing and polygon
/// splitting, so the emitted triangle indices match the JavaScript port
/// exactly.
#[derive(Clone, Copy, Debug, Default)]
pub struct Earcut;

/// Sentinel for a null `prevZ` / `nextZ` link.
const NIL: usize = usize::MAX;

/// A node of the earcut doubly linked list.
#[derive(Clone, Copy, Debug)]
struct EarcutNode {
    /// Vertex index in the coordinates array.
    i: u32,
    /// Vertex coordinates.
    x: f32,
    y: f32,
    /// Previous vertex node in the polygon ring (circular).
    prev: usize,
    /// Next vertex node in the polygon ring (circular).
    next: usize,
    /// Z-order curve value.
    z: u32,
    /// Previous node in z-order (linear, `NIL` terminated).
    prev_z: usize,
    /// Next node in z-order (linear, `NIL` terminated).
    next_z: usize,
    /// Indicates whether this is a Steiner point.
    steiner: bool,
}

impl Earcut {
    /// Triangulates the given shape definition (2 coordinates per vertex).
    ///
    /// Port of `Earcut.triangulate(data, holeIndices, dim = 2)`.
    #[must_use]
    pub fn triangulate(data: &[f32], hole_indices: &[u32]) -> Vec<u32> {
        Self::triangulate_dim(data, hole_indices, 2)
    }

    /// Triangulates the given shape definition with an explicit `dim`.
    ///
    /// Port of `Earcut.triangulate(data, holeIndices, dim)`.
    #[must_use]
    pub fn triangulate_dim(data: &[f32], hole_indices: &[u32], dim: u32) -> Vec<u32> {
        let dim = dim as usize;
        if dim == 0 || data.is_empty() {
            return Vec::new();
        }
        let has_holes = !hole_indices.is_empty();
        let outer_len = if has_holes {
            hole_indices[0] as usize * dim
        } else {
            data.len()
        };

        let mut state = EarcutState {
            data,
            dim,
            nodes: Vec::new(),
        };

        let mut outer_node = match state.linked_list(0, outer_len, true) {
            Some(node) => node,
            None => return Vec::new(),
        };
        let mut triangles: Vec<u32> = Vec::new();

        if state.nodes[outer_node].next == state.nodes[outer_node].prev {
            return triangles;
        }

        let (mut min_x, mut min_y, mut inv_size) = (0.0, 0.0, 0.0);

        if has_holes {
            outer_node = state.eliminate_holes(data, hole_indices, outer_node);
        }

        // if the shape is not too simple, we'll use z-order curve hash later; calculate polygon bbox
        if data.len() > 80 * dim {
            min_x = data[0];
            min_y = data[1];
            let mut max_x = min_x;
            let mut max_y = min_y;

            let mut i = dim;
            while i < outer_len {
                let x = data[i];
                let y = data[i + 1];
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
                i += dim;
            }

            // minX, minY and invSize are later used to transform coords into integers for z-order calculation
            inv_size = (max_x - min_x).max(max_y - min_y);
            inv_size = if inv_size == 0.0 {
                0.0
            } else {
                32767.0 / inv_size
            };
        }

        state.earcut_linked(Some(outer_node), &mut triangles, min_x, min_y, inv_size, 0);

        triangles
    }

    /// Returns a percentage difference between the polygon area and its
    /// triangulation area; used to verify correctness of triangulation.
    ///
    /// Port of the mapbox/earcut `deviation` export.
    #[must_use]
    pub fn deviation(data: &[f32], hole_indices: &[u32], dim: u32, triangles: &[u32]) -> f32 {
        let dim = dim as usize;
        let has_holes = !hole_indices.is_empty();
        let outer_len = if has_holes {
            hole_indices[0] as usize * dim
        } else {
            data.len()
        };

        let mut polygon_area = signed_area(data, 0, outer_len, dim).abs();
        if has_holes {
            for i in 0..hole_indices.len() {
                let start = hole_indices[i] as usize * dim;
                let end = if i < hole_indices.len() - 1 {
                    hole_indices[i + 1] as usize * dim
                } else {
                    data.len()
                };
                polygon_area -= signed_area(data, start, end, dim).abs();
            }
        }

        let mut triangles_area = 0.0;
        let mut i = 0;
        while i + 2 < triangles.len() {
            let a = triangles[i] as usize * dim;
            let b = triangles[i + 1] as usize * dim;
            let c = triangles[i + 2] as usize * dim;
            triangles_area += ((data[a] - data[c]) * (data[b + 1] - data[a + 1])
                - (data[a] - data[b]) * (data[c + 1] - data[a + 1]))
                .abs();
            i += 3;
        }

        if polygon_area == 0.0 && triangles_area == 0.0 {
            0.0
        } else {
            ((triangles_area - polygon_area) / polygon_area).abs()
        }
    }

    /// Turns a polygon in multi-dimensional array form (e.g. GeoJSON) into the
    /// form Earcut accepts.
    ///
    /// Port of the mapbox/earcut `flatten` export.
    #[must_use]
    pub fn flatten(data: &[Vec<Vec<f32>>]) -> Flattened {
        let mut vertices = Vec::new();
        let mut holes = Vec::new();
        let dimensions = data
            .first()
            .and_then(|ring| ring.first())
            .map_or(0, Vec::len);
        let mut hole_index = 0usize;
        let mut prev_len = 0usize;

        for ring in data {
            for point in ring {
                for d in 0..dimensions {
                    vertices.push(point.get(d).copied().unwrap_or(0.0));
                }
            }
            if prev_len > 0 {
                hole_index += prev_len;
                holes.push(hole_index as u32);
            }
            prev_len = ring.len();
        }

        Flattened {
            vertices,
            holes,
            dimensions,
        }
    }
}

/// Signed area of a polygon ring (the mapbox/earcut `signedArea`).
fn signed_area(data: &[f32], start: usize, end: usize, dim: usize) -> f32 {
    let mut sum = 0.0;
    let mut j = end - dim;
    let mut i = start;
    while i < end {
        sum += (data[j] - data[i]) * (data[i + 1] + data[j + 1]);
        j = i;
        i += dim;
    }
    sum
}

/// Z-order (Morton) code of a point, ported from mapbox/earcut.
fn z_order(x: f32, y: f32, min_x: f32, min_y: f32, inv_size: f32) -> u32 {
    // coords are transformed into non-negative 15-bit integer range
    let mut x = ((x - min_x) * inv_size) as u32;
    let mut y = ((y - min_y) * inv_size) as u32;

    x = (x | x.wrapping_shl(8)) & 0x00FF_00FF;
    x = (x | x.wrapping_shl(4)) & 0x0F0F_0F0F;
    x = (x | x.wrapping_shl(2)) & 0x3333_3333;
    x = (x | x.wrapping_shl(1)) & 0x5555_5555;

    y = (y | y.wrapping_shl(8)) & 0x00FF_00FF;
    y = (y | y.wrapping_shl(4)) & 0x0F0F_0F0F;
    y = (y | y.wrapping_shl(2)) & 0x3333_3333;
    y = (y | y.wrapping_shl(1)) & 0x5555_5555;

    x | y.wrapping_shl(1)
}

/// Checks if a point lies within a convex triangle.
fn point_in_triangle(
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    cx: f32,
    cy: f32,
    px: f32,
    py: f32,
) -> bool {
    (cx - px) * (ay - py) >= (ax - px) * (cy - py)
        && (ax - px) * (by - py) >= (bx - px) * (ay - py)
        && (bx - px) * (cy - py) >= (cx - px) * (by - py)
}

/// Checks if a point lies within a convex triangle but returns false when it
/// equals the first point of the triangle.
fn point_in_triangle_except_first(
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    cx: f32,
    cy: f32,
    px: f32,
    py: f32,
) -> bool {
    !(ax == px && ay == py) && point_in_triangle(ax, ay, bx, by, cx, cy, px, py)
}

/// The mutable state of one earcut triangulation.
struct EarcutState<'a> {
    data: &'a [f32],
    dim: usize,
    nodes: Vec<EarcutNode>,
}

impl EarcutState<'_> {
    /// Creates a node and optionally links it with the previous one (in a
    /// circular doubly linked list).
    fn create_node(&mut self, i: u32, x: f32, y: f32) -> usize {
        let index = self.nodes.len();
        self.nodes.push(EarcutNode {
            i,
            x,
            y,
            prev: index,
            next: index,
            z: 0,
            prev_z: NIL,
            next_z: NIL,
            steiner: false,
        });
        index
    }

    /// Creates a node and inserts it after `last`.
    fn insert_node(&mut self, i: u32, x: f32, y: f32, last: Option<usize>) -> usize {
        let p = self.create_node(i, x, y);
        match last {
            None => {
                self.nodes[p].prev = p;
                self.nodes[p].next = p;
            }
            Some(last) => {
                let last_next = self.nodes[last].next;
                self.nodes[p].next = last_next;
                self.nodes[p].prev = last;
                self.nodes[last_next].prev = p;
                self.nodes[last].next = p;
            }
        }
        p
    }

    /// Unlinks a node from both the ring and the z-order list.
    fn remove_node(&mut self, p: usize) {
        let prev = self.nodes[p].prev;
        let next = self.nodes[p].next;
        self.nodes[next].prev = prev;
        self.nodes[prev].next = next;

        let prev_z = self.nodes[p].prev_z;
        let next_z = self.nodes[p].next_z;
        if prev_z != NIL {
            self.nodes[prev_z].next_z = next_z;
        }
        if next_z != NIL {
            self.nodes[next_z].prev_z = prev_z;
        }
    }

    /// Creates a circular doubly linked list from polygon points in the
    /// specified winding order.
    fn linked_list(&mut self, start: usize, end: usize, clockwise: bool) -> Option<usize> {
        let mut last: Option<usize> = None;

        if clockwise == (signed_area(self.data, start, end, self.dim) > 0.0) {
            let mut i = start;
            while i < end {
                let index = (i / self.dim) as u32;
                last = Some(self.insert_node(index, self.data[i], self.data[i + 1], last));
                i += self.dim;
            }
        } else {
            let mut i = end;
            while i >= self.dim {
                let prev_i = i - self.dim;
                if prev_i < start {
                    break;
                }
                let index = (prev_i / self.dim) as u32;
                last =
                    Some(self.insert_node(index, self.data[prev_i], self.data[prev_i + 1], last));
                i = prev_i;
            }
        }

        if let Some(last_node) = last {
            if self.equals(last_node, self.nodes[last_node].next) {
                self.remove_node(last_node);
                last = Some(self.nodes[last_node].next);
            }
        }

        last
    }

    /// Eliminates colinear or duplicate points.
    fn filter_points(&mut self, start: Option<usize>, end: Option<usize>) -> Option<usize> {
        let start = start?;
        let mut end = end.unwrap_or(start);
        let mut p = start;

        loop {
            let mut again = false;
            let steiner = self.nodes[p].steiner;
            let next = self.nodes[p].next;
            let prev = self.nodes[p].prev;

            if !steiner && (self.equals(p, next) || self.area(prev, p, next) == 0.0) {
                self.remove_node(p);
                p = self.nodes[p].prev;
                end = p;
                if p == self.nodes[p].next {
                    break;
                }
                again = true;
            } else {
                p = self.nodes[p].next;
            }

            if !again && p == end {
                break;
            }
        }

        Some(end)
    }

    /// The main ear slicing loop which triangulates a polygon.
    #[allow(clippy::too_many_arguments)]
    fn earcut_linked(
        &mut self,
        ear: Option<usize>,
        triangles: &mut Vec<u32>,
        min_x: f32,
        min_y: f32,
        inv_size: f32,
        pass: u32,
    ) {
        let mut ear = match ear {
            Some(ear) => ear,
            None => return,
        };

        // interlink polygon nodes in z-order
        if pass == 0 && inv_size != 0.0 {
            self.index_curve(ear, min_x, min_y, inv_size);
        }

        let mut stop = ear;

        // iterate through ears, slicing them one by one
        while self.nodes[ear].prev != self.nodes[ear].next {
            let prev = self.nodes[ear].prev;
            let next = self.nodes[ear].next;

            let is_ear = if inv_size == 0.0 {
                self.is_ear(ear)
            } else {
                self.is_ear_hashed(ear, min_x, min_y, inv_size)
            };

            if is_ear {
                triangles.push(self.nodes[prev].i); // cut off the triangle
                triangles.push(self.nodes[ear].i);
                triangles.push(self.nodes[next].i);

                self.remove_node(ear);

                // skipping the next vertex leads to less sliver triangles
                ear = self.nodes[next].next;
                stop = self.nodes[next].next;

                continue;
            }

            ear = next;

            // if we looped through the whole remaining polygon and can't find any more ears
            if ear == stop {
                // try filtering points and slicing again
                if pass == 0 {
                    let filtered = self.filter_points(Some(ear), None);
                    self.earcut_linked(filtered, triangles, min_x, min_y, inv_size, 1);
                // if this didn't work, try curing all small self-intersections locally
                } else if pass == 1 {
                    let filtered = self.filter_points(Some(ear), None);
                    let cured = self.cure_local_intersections(filtered, triangles);
                    self.earcut_linked(cured, triangles, min_x, min_y, inv_size, 2);
                // as a last resort, try splitting the remaining polygon into two
                } else if pass == 2 {
                    self.split_earcut(ear, triangles, min_x, min_y, inv_size);
                }
                break;
            }
        }
    }

    /// Checks whether a polygon node forms a valid ear with adjacent nodes.
    fn is_ear(&self, ear: usize) -> bool {
        let a = self.nodes[ear].prev;
        let b = ear;
        let c = self.nodes[ear].next;

        if self.area(a, b, c) >= 0.0 {
            return false; // reflex, can't be an ear
        }

        // now make sure we don't have other points inside the potential ear
        let ax = self.nodes[a].x;
        let bx = self.nodes[b].x;
        let cx = self.nodes[c].x;
        let ay = self.nodes[a].y;
        let by = self.nodes[b].y;
        let cy = self.nodes[c].y;

        // triangle bbox
        let x0 = ax.min(bx).min(cx);
        let y0 = ay.min(by).min(cy);
        let x1 = ax.max(bx).max(cx);
        let y1 = ay.max(by).max(cy);

        let mut p = self.nodes[c].next;
        while p != a {
            if self.nodes[p].x >= x0
                && self.nodes[p].x <= x1
                && self.nodes[p].y >= y0
                && self.nodes[p].y <= y1
                && point_in_triangle_except_first(
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                    self.nodes[p].x,
                    self.nodes[p].y,
                )
                && self.area(self.nodes[p].prev, p, self.nodes[p].next) >= 0.0
            {
                return false;
            }
            p = self.nodes[p].next;
        }

        true
    }

    /// Z-order hashed variant of [`EarcutState::is_ear`].
    fn is_ear_hashed(&self, ear: usize, min_x: f32, min_y: f32, inv_size: f32) -> bool {
        let a = self.nodes[ear].prev;
        let b = ear;
        let c = self.nodes[ear].next;

        if self.area(a, b, c) >= 0.0 {
            return false; // reflex, can't be an ear
        }

        let ax = self.nodes[a].x;
        let bx = self.nodes[b].x;
        let cx = self.nodes[c].x;
        let ay = self.nodes[a].y;
        let by = self.nodes[b].y;
        let cy = self.nodes[c].y;

        // triangle bbox
        let x0 = ax.min(bx).min(cx);
        let y0 = ay.min(by).min(cy);
        let x1 = ax.max(bx).max(cx);
        let y1 = ay.max(by).max(cy);

        // z-order range for the current triangle bbox;
        let min_z = z_order(x0, y0, min_x, min_y, inv_size);
        let max_z = z_order(x1, y1, min_x, min_y, inv_size);

        let mut p = self.nodes[ear].prev_z;
        let mut n = self.nodes[ear].next_z;

        // look for points inside the triangle in both directions
        while p != NIL && n != NIL && self.nodes[p].z >= min_z && self.nodes[n].z <= max_z {
            if self.nodes[p].x >= x0
                && self.nodes[p].x <= x1
                && self.nodes[p].y >= y0
                && self.nodes[p].y <= y1
                && p != a
                && p != c
                && point_in_triangle_except_first(
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                    self.nodes[p].x,
                    self.nodes[p].y,
                )
                && self.area(self.nodes[p].prev, p, self.nodes[p].next) >= 0.0
            {
                return false;
            }
            p = self.nodes[p].prev_z;

            if self.nodes[n].x >= x0
                && self.nodes[n].x <= x1
                && self.nodes[n].y >= y0
                && self.nodes[n].y <= y1
                && n != a
                && n != c
                && point_in_triangle_except_first(
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                    self.nodes[n].x,
                    self.nodes[n].y,
                )
                && self.area(self.nodes[n].prev, n, self.nodes[n].next) >= 0.0
            {
                return false;
            }
            n = self.nodes[n].next_z;
        }

        // look for remaining points in decreasing z-order
        while p != NIL && self.nodes[p].z >= min_z {
            if self.nodes[p].x >= x0
                && self.nodes[p].x <= x1
                && self.nodes[p].y >= y0
                && self.nodes[p].y <= y1
                && p != a
                && p != c
                && point_in_triangle_except_first(
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                    self.nodes[p].x,
                    self.nodes[p].y,
                )
                && self.area(self.nodes[p].prev, p, self.nodes[p].next) >= 0.0
            {
                return false;
            }
            p = self.nodes[p].prev_z;
        }

        // look for remaining points in increasing z-order
        while n != NIL && self.nodes[n].z <= max_z {
            if self.nodes[n].x >= x0
                && self.nodes[n].x <= x1
                && self.nodes[n].y >= y0
                && self.nodes[n].y <= y1
                && n != a
                && n != c
                && point_in_triangle_except_first(
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                    self.nodes[n].x,
                    self.nodes[n].y,
                )
                && self.area(self.nodes[n].prev, n, self.nodes[n].next) >= 0.0
            {
                return false;
            }
            n = self.nodes[n].next_z;
        }

        true
    }

    /// Goes through all polygon nodes and cures small local self-intersections.
    fn cure_local_intersections(
        &mut self,
        start: Option<usize>,
        triangles: &mut Vec<u32>,
    ) -> Option<usize> {
        let mut start = start?;
        let mut p = start;

        loop {
            let a = self.nodes[p].prev;
            let b = self.nodes[self.nodes[p].next].next;

            if !self.equals(a, b)
                && self.intersects(a, p, self.nodes[p].next, b)
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                triangles.push(self.nodes[a].i);
                triangles.push(self.nodes[p].i);
                triangles.push(self.nodes[b].i);

                // remove two nodes involved
                self.remove_node(p);
                let p_next = self.nodes[p].next;
                self.remove_node(p_next);

                p = b;
                start = b;
            }
            p = self.nodes[p].next;
            if p == start {
                break;
            }
        }

        self.filter_points(Some(p), None)
    }

    /// Tries to split the polygon into two and triangulate them independently.
    #[allow(clippy::too_many_arguments)]
    fn split_earcut(
        &mut self,
        start: usize,
        triangles: &mut Vec<u32>,
        min_x: f32,
        min_y: f32,
        inv_size: f32,
    ) {
        // look for a valid diagonal that divides the polygon into two
        let mut a = start;
        loop {
            let mut b = self.nodes[self.nodes[a].next].next;
            let a_prev = self.nodes[a].prev;
            while b != a_prev {
                if self.nodes[a].i != self.nodes[b].i && self.is_valid_diagonal(a, b) {
                    // split the polygon in two by the diagonal
                    let c = self.split_polygon(a, b);

                    // filter colinear points around the cuts
                    let a_next = self.nodes[a].next;
                    a = self.filter_points(Some(a), Some(a_next)).unwrap_or(a);
                    let c_next = self.nodes[c].next;
                    let c = self.filter_points(Some(c), Some(c_next)).unwrap_or(c);

                    // run earcut on each half
                    self.earcut_linked(Some(a), triangles, min_x, min_y, inv_size, 0);
                    self.earcut_linked(Some(c), triangles, min_x, min_y, inv_size, 0);
                    return;
                }
                b = self.nodes[b].next;
            }
            a = self.nodes[a].next;
            if a == start {
                break;
            }
        }
    }

    /// Links every hole into the outer loop, producing a single-ring polygon
    /// without holes.
    fn eliminate_holes(&mut self, data: &[f32], hole_indices: &[u32], outer_node: usize) -> usize {
        let mut queue: Vec<usize> = Vec::new();

        for i in 0..hole_indices.len() {
            let start = hole_indices[i] as usize * self.dim;
            let end = if i < hole_indices.len() - 1 {
                hole_indices[i + 1] as usize * self.dim
            } else {
                data.len()
            };
            let list = self.linked_list(start, end, false);
            if let Some(list) = list {
                if list == self.nodes[list].next {
                    self.nodes[list].steiner = true;
                }
                queue.push(self.get_leftmost(list));
            }
        }

        queue.sort_by(|&a, &b| self.compare_xy_slope(a, b));

        // process holes from left to right
        let mut outer_node = outer_node;
        for hole in queue {
            outer_node = self.eliminate_hole(hole, outer_node);
        }

        outer_node
    }

    /// Comparator for the hole queue (mirrors `compareXYSlope`).
    fn compare_xy_slope(&self, a: usize, b: usize) -> std::cmp::Ordering {
        let mut result = self.nodes[a].x - self.nodes[b].x;
        // when the left-most point of 2 holes meet at a vertex, sort the holes
        // counterclockwise so that when we find the bridge to the outer shell
        // is always the point that they meet at.
        if result == 0.0 {
            result = self.nodes[a].y - self.nodes[b].y;
            if result == 0.0 {
                let a_next = self.nodes[a].next;
                let b_next = self.nodes[b].next;
                let a_slope = (self.nodes[a_next].y - self.nodes[a].y)
                    / (self.nodes[a_next].x - self.nodes[a].x);
                let b_slope = (self.nodes[b_next].y - self.nodes[b].y)
                    / (self.nodes[b_next].x - self.nodes[b].x);
                result = a_slope - b_slope;
            }
        }
        // JavaScript sorts NaN as equal.
        if result < 0.0 {
            std::cmp::Ordering::Less
        } else if result > 0.0 {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }

    /// Finds a bridge between vertices that connects a hole with an outer ring
    /// and links it.
    fn eliminate_hole(&mut self, hole: usize, outer_node: usize) -> usize {
        let bridge = match self.find_hole_bridge(hole, outer_node) {
            Some(bridge) => bridge,
            None => return outer_node,
        };

        let bridge_reverse = self.split_polygon(bridge, hole);

        // filter collinear points around the cuts
        let bridge_reverse_next = self.nodes[bridge_reverse].next;
        self.filter_points(Some(bridge_reverse), Some(bridge_reverse_next));
        let bridge_next = self.nodes[bridge].next;
        self.filter_points(Some(bridge), Some(bridge_next))
            .unwrap_or(bridge)
    }

    /// David Eberly's algorithm for finding a bridge between a hole and an
    /// outer polygon.
    fn find_hole_bridge(&self, hole: usize, outer_node: usize) -> Option<usize> {
        let mut p = outer_node;
        let hx = self.nodes[hole].x;
        let hy = self.nodes[hole].y;
        let mut qx = f32::NEG_INFINITY;
        let mut m: Option<usize> = None;

        // find a segment intersected by a ray from the hole's leftmost point to the left;
        // segment's endpoint with lesser x will be potential connection point
        // unless they intersect at a vertex, then choose the vertex
        if self.equals(hole, p) {
            return Some(p);
        }
        loop {
            let p_next = self.nodes[p].next;
            if self.equals(hole, p_next) {
                return Some(p_next);
            } else if hy <= self.nodes[p].y
                && hy >= self.nodes[p_next].y
                && self.nodes[p_next].y != self.nodes[p].y
            {
                let x = self.nodes[p].x
                    + (hy - self.nodes[p].y) * (self.nodes[p_next].x - self.nodes[p].x)
                        / (self.nodes[p_next].y - self.nodes[p].y);
                if x <= hx && x > qx {
                    qx = x;
                    m = Some(if self.nodes[p].x < self.nodes[p_next].x {
                        p
                    } else {
                        p_next
                    });
                    if x == hx {
                        return m; // hole touches outer segment; pick leftmost endpoint
                    }
                }
            }
            p = p_next;
            if p == outer_node {
                break;
            }
        }

        let mut m = m?;

        // look for points inside the triangle of hole point, segment intersection and endpoint;
        // if there are no points found, we have a valid connection;
        // otherwise choose the point of the minimum angle with the ray as connection point
        let stop = m;
        let mx = self.nodes[m].x;
        let my = self.nodes[m].y;
        let mut tan_min = f32::INFINITY;

        p = m;
        loop {
            if hx >= self.nodes[p].x
                && self.nodes[p].x >= mx
                && hx != self.nodes[p].x
                && point_in_triangle(
                    if hy < my { hx } else { qx },
                    hy,
                    mx,
                    my,
                    if hy < my { qx } else { hx },
                    hy,
                    self.nodes[p].x,
                    self.nodes[p].y,
                )
            {
                let tan = ((hy - self.nodes[p].y) / (hx - self.nodes[p].x)).abs(); // tangential

                if self.locally_inside(p, hole)
                    && (tan < tan_min
                        || (tan == tan_min
                            && (self.nodes[p].x > self.nodes[m].x
                                || (self.nodes[p].x == self.nodes[m].x
                                    && self.sector_contains_sector(m, p)))))
                {
                    m = p;
                    tan_min = tan;
                }
            }

            p = self.nodes[p].next;
            if p == stop {
                break;
            }
        }

        Some(m)
    }

    /// Whether the sector in vertex `m` contains the sector in vertex `p`.
    fn sector_contains_sector(&self, m: usize, p: usize) -> bool {
        self.area(self.nodes[m].prev, m, self.nodes[p].prev) < 0.0
            && self.area(self.nodes[p].next, m, self.nodes[m].next) < 0.0
    }

    /// Interlinks polygon nodes in z-order.
    fn index_curve(&mut self, start: usize, min_x: f32, min_y: f32, inv_size: f32) {
        let mut p = start;
        loop {
            if self.nodes[p].z == 0 {
                self.nodes[p].z = z_order(self.nodes[p].x, self.nodes[p].y, min_x, min_y, inv_size);
            }
            let prev = self.nodes[p].prev;
            let next = self.nodes[p].next;
            self.nodes[p].prev_z = prev;
            self.nodes[p].next_z = next;
            p = next;
            if p == start {
                break;
            }
        }

        // p == start
        let last_prev_z = self.nodes[p].prev_z;
        self.nodes[last_prev_z].next_z = NIL;
        self.nodes[p].prev_z = NIL;

        self.sort_linked(p);
    }

    /// Simon Tatham's linked list merge sort algorithm.
    ///
    /// <http://www.chiark.greenend.org.uk/~sgtatham/algorithms/listsort.html>
    fn sort_linked(&mut self, list: usize) -> usize {
        let mut list = list;
        let mut in_size = 1usize;

        loop {
            let mut p = list;
            list = NIL;
            let mut tail = NIL;
            let mut num_merges = 0usize;

            while p != NIL {
                num_merges += 1;
                let mut q = p;
                let mut p_size = 0usize;
                for _ in 0..in_size {
                    p_size += 1;
                    q = self.nodes[q].next_z;
                    if q == NIL {
                        break;
                    }
                }
                let mut q_size = in_size;

                while p_size > 0 || (q_size > 0 && q != NIL) {
                    let e;
                    if p_size != 0
                        && (q_size == 0 || q == NIL || self.nodes[p].z <= self.nodes[q].z)
                    {
                        e = p;
                        p = self.nodes[p].next_z;
                        p_size -= 1;
                    } else {
                        e = q;
                        q = self.nodes[q].next_z;
                        q_size -= 1;
                    }

                    if tail == NIL {
                        list = e;
                    } else {
                        self.nodes[tail].next_z = e;
                    }
                    self.nodes[e].prev_z = tail;
                    tail = e;
                }

                p = q;
            }

            if tail != NIL {
                self.nodes[tail].next_z = NIL;
            }
            in_size *= 2;

            if num_merges <= 1 {
                break;
            }
        }

        list
    }

    /// Finds the leftmost node of a polygon ring.
    fn get_leftmost(&self, start: usize) -> usize {
        let mut p = start;
        let mut leftmost = start;
        loop {
            if self.nodes[p].x < self.nodes[leftmost].x
                || (self.nodes[p].x == self.nodes[leftmost].x
                    && self.nodes[p].y < self.nodes[leftmost].y)
            {
                leftmost = p;
            }
            p = self.nodes[p].next;
            if p == start {
                break;
            }
        }
        leftmost
    }

    /// Checks if a diagonal between two polygon nodes is valid (lies in the
    /// polygon interior).
    fn is_valid_diagonal(&self, a: usize, b: usize) -> bool {
        let a_next_i = self.nodes[self.nodes[a].next].i;
        let a_prev_i = self.nodes[self.nodes[a].prev].i;
        let b_i = self.nodes[b].i;
        if a_next_i == b_i || a_prev_i == b_i || self.intersects_polygon(a, b) {
            return false;
        }

        let locally_visible = self.locally_inside(a, b)
            && self.locally_inside(b, a)
            && self.middle_inside(a, b)
            && (self.area(self.nodes[a].prev, a, self.nodes[b].prev) != 0.0
                || self.area(a, self.nodes[b].prev, b) != 0.0);

        let zero_length = self.equals(a, b)
            && self.area(self.nodes[a].prev, a, self.nodes[a].next) > 0.0
            && self.area(self.nodes[b].prev, b, self.nodes[b].next) > 0.0;

        locally_visible || zero_length
    }

    /// Signed area of a triangle.
    fn area(&self, p: usize, q: usize, r: usize) -> f32 {
        (self.nodes[q].y - self.nodes[p].y) * (self.nodes[r].x - self.nodes[q].x)
            - (self.nodes[q].x - self.nodes[p].x) * (self.nodes[r].y - self.nodes[q].y)
    }

    /// Checks if two points are equal.
    fn equals(&self, p1: usize, p2: usize) -> bool {
        self.nodes[p1].x == self.nodes[p2].x && self.nodes[p1].y == self.nodes[p2].y
    }

    /// Checks if two segments intersect.
    fn intersects(&self, p1: usize, q1: usize, p2: usize, q2: usize) -> bool {
        let o1 = sign(self.area(p1, q1, p2));
        let o2 = sign(self.area(p1, q1, q2));
        let o3 = sign(self.area(p2, q2, p1));
        let o4 = sign(self.area(p2, q2, q1));

        if o1 != o2 && o3 != o4 {
            return true; // general case
        }

        if o1 == 0 && self.on_segment(p1, p2, q1) {
            return true; // p1, q1 and p2 are collinear and p2 lies on p1q1
        }
        if o2 == 0 && self.on_segment(p1, q2, q1) {
            return true; // p1, q1 and q2 are collinear and q2 lies on p1q1
        }
        if o3 == 0 && self.on_segment(p2, p1, q2) {
            return true; // p2, q2 and p1 are collinear and p1 lies on p2q2
        }
        if o4 == 0 && self.on_segment(p2, q1, q2) {
            return true; // p2, q2 and q1 are collinear and q1 lies on p2q2
        }

        false
    }

    /// For collinear points `p, q, r`, checks if point `q` lies on segment `pr`.
    fn on_segment(&self, p: usize, q: usize, r: usize) -> bool {
        self.nodes[q].x <= self.nodes[p].x.max(self.nodes[r].x)
            && self.nodes[q].x >= self.nodes[p].x.min(self.nodes[r].x)
            && self.nodes[q].y <= self.nodes[p].y.max(self.nodes[r].y)
            && self.nodes[q].y >= self.nodes[p].y.min(self.nodes[r].y)
    }

    /// Checks if a polygon diagonal intersects any polygon segment.
    fn intersects_polygon(&self, a: usize, b: usize) -> bool {
        let mut p = a;
        loop {
            if self.nodes[p].i != self.nodes[a].i
                && self.nodes[self.nodes[p].next].i != self.nodes[a].i
                && self.nodes[p].i != self.nodes[b].i
                && self.nodes[self.nodes[p].next].i != self.nodes[b].i
                && self.intersects(p, self.nodes[p].next, a, b)
            {
                return true;
            }
            p = self.nodes[p].next;
            if p == a {
                break;
            }
        }
        false
    }

    /// Checks if a polygon diagonal is locally inside the polygon.
    fn locally_inside(&self, a: usize, b: usize) -> bool {
        if self.area(self.nodes[a].prev, a, self.nodes[a].next) < 0.0 {
            self.area(a, b, self.nodes[a].next) >= 0.0 && self.area(a, self.nodes[a].prev, b) >= 0.0
        } else {
            self.area(a, b, self.nodes[a].prev) < 0.0 || self.area(a, self.nodes[a].next, b) < 0.0
        }
    }

    /// Checks if the middle point of a polygon diagonal is inside the polygon.
    fn middle_inside(&self, a: usize, b: usize) -> bool {
        let mut p = a;
        let mut inside = false;
        // JavaScript parity: `(a.x + b.x) / 2` must not be rewritten as
        // `f32::midpoint` (which uses `a + (b - a) * 0.5`).
        let px = (self.nodes[a].x + self.nodes[b].x) / 2.0;
        let py = (self.nodes[a].y + self.nodes[b].y) / 2.0;
        loop {
            if ((self.nodes[p].y > py) != (self.nodes[self.nodes[p].next].y > py))
                && self.nodes[self.nodes[p].next].y != self.nodes[p].y
                && (px
                    < (self.nodes[self.nodes[p].next].x - self.nodes[p].x) * (py - self.nodes[p].y)
                        / (self.nodes[self.nodes[p].next].y - self.nodes[p].y)
                        + self.nodes[p].x)
            {
                inside = !inside;
            }
            p = self.nodes[p].next;
            if p == a {
                break;
            }
        }
        inside
    }

    /// Links two polygon vertices with a bridge; if the vertices belong to the
    /// same ring, it splits the polygon into two; if one belongs to the outer
    /// ring and another to a hole, it merges it into a single ring.
    fn split_polygon(&mut self, a: usize, b: usize) -> usize {
        let a_i = self.nodes[a].i;
        let a_x = self.nodes[a].x;
        let a_y = self.nodes[a].y;
        let b_i = self.nodes[b].i;
        let b_x = self.nodes[b].x;
        let b_y = self.nodes[b].y;

        let a2 = self.create_node(a_i, a_x, a_y);
        let b2 = self.create_node(b_i, b_x, b_y);
        let an = self.nodes[a].next;
        let bp = self.nodes[b].prev;

        self.nodes[a].next = b;
        self.nodes[b].prev = a;

        self.nodes[a2].next = an;
        self.nodes[an].prev = a2;

        self.nodes[b2].next = a2;
        self.nodes[a2].prev = b2;

        self.nodes[bp].next = b2;
        self.nodes[b2].prev = bp;

        b2
    }
}

/// JavaScript `Math.sign` for the earcut orientation test.
fn sign(num: f32) -> i32 {
    if num > 0.0 {
        1
    } else if num < 0.0 {
        -1
    } else {
        0
    }
}

// ============================================================================
//  ShapeGeometry (src/geometries/ShapeGeometry.js)
// ============================================================================

/// Parameters for [`ShapeGeometry`].
///
/// Field names match the upstream JavaScript object `{ shapes, curveSegments }`.
///
/// **Note:** [`Default`] is derived and therefore yields an empty shape list
/// and `curve_segments = 0`, as required by the frozen contract. Use
/// [`ShapeGeometryParameters::new`] for the upstream Three.js defaults.
#[derive(Default, Clone, Debug)]
pub struct ShapeGeometryParameters {
    /// A shape or an array of shapes.
    pub shapes: Vec<Shape>,
    /// Number of segments per curve of the shape.
    pub curve_segments: u32,
}

impl ShapeGeometryParameters {
    /// Returns the upstream Three.js defaults (the default triangle,
    /// `curveSegments = 12`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            shapes: vec![Shape::from_points(&[
                Vector2::new(0.0, 0.5),
                Vector2::new(-0.5, -0.5),
                Vector2::new(0.5, -0.5),
            ])],
            curve_segments: 12,
        }
    }
}

/// Creates an one-sided polygonal geometry from one or more path shapes.
///
/// Port of `src/geometries/ShapeGeometry.js`. Wraps a [`BufferGeometry`] and
/// exposes it through [`Deref`].
pub struct ShapeGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: ShapeGeometryParameters,
}

impl ShapeGeometry {
    /// Constructs a new shape geometry from `parameters`.
    ///
    /// Mirrors the upstream array semantics: one material group per shape is
    /// added (enabling multi-material support). Use [`ShapeGeometry::from_shape`]
    /// for the single-shape (group-less) constructor.
    pub fn new(parameters: ShapeGeometryParameters) -> Self {
        let geometry = build_shape_geometry(&parameters, true);
        Self {
            geometry,
            parameters,
        }
    }

    /// Constructs a new shape geometry from a single shape (no material group).
    #[must_use]
    pub fn from_shape(shape: Shape, curve_segments: u32) -> Self {
        let parameters = ShapeGeometryParameters {
            shapes: vec![shape],
            curve_segments,
        };
        let geometry = build_shape_geometry(&parameters, false);
        Self {
            geometry,
            parameters,
        }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for ShapeGeometry {
    /// The upstream default: a single triangle with `curveSegments = 12`.
    fn default() -> Self {
        Self::from_shape(
            Shape::from_points(&[
                Vector2::new(0.0, 0.5),
                Vector2::new(-0.5, -0.5),
                Vector2::new(0.5, -0.5),
            ]),
            12,
        )
    }
}

impl Deref for ShapeGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for ShapeGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for ShapeGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for ShapeGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Builds the [`BufferGeometry`] for a [`ShapeGeometry`].
///
/// When `add_groups` is true (the upstream array-constructor semantics) one
/// material group per shape is added, enabling multi-material support.
fn build_shape_geometry(parameters: &ShapeGeometryParameters, add_groups: bool) -> BufferGeometry {
    let mut indices: Vec<u32> = Vec::new();
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut group_counts: Vec<u32> = Vec::new();

    let curve_segments = parameters.curve_segments;
    for shape in &parameters.shapes {
        let group_count = add_shape(
            shape,
            curve_segments,
            &mut indices,
            &mut vertices,
            &mut normals,
            &mut uvs,
        );
        if add_groups {
            group_counts.push(group_count);
        }
    }

    let mut geometry = BufferGeometry::new();
    geometry.set_index(make_index_array(indices));
    geometry.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(flatten_v3(&vertices), 3)),
    );
    geometry.set_attribute(
        "normal",
        Attribute::F32(BufferAttribute::new(flatten_v3(&normals), 3)),
    );
    geometry.set_attribute(
        "uv",
        Attribute::F32(BufferAttribute::new(flatten_v2(&uvs), 2)),
    );

    if add_groups {
        let mut group_start = 0_u32;
        for (material_index, count) in group_counts.iter().enumerate() {
            geometry.add_group(group_start, *count, material_index as u32);
            group_start += *count;
        }
    }

    geometry
}

/// Adds one shape to the vertex/index buffers and returns the number of
/// indices contributed. Mirrors the inner `addShape` of `ShapeGeometry.js`.
fn add_shape(
    shape: &Shape,
    curve_segments: u32,
    indices: &mut Vec<u32>,
    vertices: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
) -> u32 {
    let index_offset = vertices.len() as u32;
    let points = shape.extract_points(curve_segments);

    let mut shape_vertices = points.shape;
    let mut shape_holes = points.holes;

    // check direction of vertices
    if !ShapeUtils::is_clock_wise(&shape_vertices) {
        shape_vertices.reverse();
    }

    for shape_hole in &mut shape_holes {
        if ShapeUtils::is_clock_wise(shape_hole) {
            shape_hole.reverse();
        }
    }

    let faces = ShapeUtils::triangulate_shape(&shape_vertices, &shape_holes);

    // join vertices of inner and outer paths to a single array
    let mut all_vertices = shape_vertices;
    for shape_hole in &shape_holes {
        all_vertices.extend_from_slice(shape_hole);
    }

    // vertices, normals, uvs
    for vertex in &all_vertices {
        vertices.push([vertex.x, vertex.y, 0.0]);
        normals.push([0.0, 0.0, 1.0]);
        uvs.push([vertex.x, vertex.y]); // world uvs
    }

    // indices
    let mut group_count = 0_u32;
    for face in &faces {
        let a = face[0] + index_offset;
        let b = face[1] + index_offset;
        let c = face[2] + index_offset;

        indices.push(a);
        indices.push(b);
        indices.push(c);
        group_count += 3;
    }

    group_count
}

/// Creates an index buffer, choosing `U32` when any index exceeds `u16::MAX`.
///
/// Mirrors upstream `BufferGeometry.setIndex`, which uses a `Uint32BufferAttribute`
/// when any index exceeds `u16::MAX` and a `Uint16BufferAttribute` otherwise.
pub(crate) fn make_index_array(indices: Vec<u32>) -> IndexArray {
    if indices.iter().any(|&index| index > u16::MAX as u32) {
        IndexArray::U32(BufferAttribute::new(indices, 1))
    } else {
        let widened: Vec<u16> = indices.into_iter().map(|index| index as u16).collect();
        IndexArray::U16(BufferAttribute::new(widened, 1))
    }
}

/// Flattens a slice of 3D vectors into a flat `f32` array.
///
/// The crate stores position / normal attributes as flat `Attribute::F32`
/// buffers (see `buffer_geometry.rs`), so vector data is flattened before
/// upload.
pub(crate) fn flatten_v3(data: &[[f32; 3]]) -> Vec<f32> {
    data.iter()
        .flat_map(|vertex| [vertex[0], vertex[1], vertex[2]])
        .collect()
}

/// Flattens a slice of 2D vectors into a flat `f32` array.
pub(crate) fn flatten_v2(data: &[[f32; 2]]) -> Vec<f32> {
    data.iter()
        .flat_map(|vertex| [vertex[0], vertex[1]])
        .collect()
}

// ============================================================================
//  Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const EPSILON: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32, message: &str) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "{message}: expected {expected}, got {actual}"
        );
    }

    fn assert_vec2(actual: Vector2, expected: Vector2, message: &str) {
        assert_close(actual.x, expected.x, &format!("{message}.x"));
        assert_close(actual.y, expected.y, &format!("{message}.y"));
    }

    fn assert_vec3(actual: Vector3, expected: Vector3, message: &str) {
        assert_close(actual.x, expected.x, &format!("{message}.x"));
        assert_close(actual.y, expected.y, &format!("{message}.y"));
        assert_close(actual.z, expected.z, &format!("{message}.z"));
    }

    // ------------------------------------------------------------------
    //  Interpolations
    // ------------------------------------------------------------------

    #[test]
    fn interpolations_endpoints() {
        assert_close(catmull_rom(0.0, 1.0, 2.0, 3.0, 4.0), 2.0, "catmull_rom(0)");
        assert_close(catmull_rom(1.0, 1.0, 2.0, 3.0, 4.0), 3.0, "catmull_rom(1)");
        assert_close(quadratic_bezier(0.0, 1.0, 2.0, 3.0), 1.0, "quadratic(0)");
        assert_close(quadratic_bezier(1.0, 1.0, 2.0, 3.0), 3.0, "quadratic(1)");
        assert_close(cubic_bezier(0.0, 1.0, 2.0, 3.0, 4.0), 1.0, "cubic(0)");
        assert_close(cubic_bezier(1.0, 1.0, 2.0, 3.0, 4.0), 4.0, "cubic(1)");
    }

    #[test]
    fn quadratic_bezier_midpoint() {
        // B(0.5) = 0.25*p0 + 0.5*p1 + 0.25*p2
        assert_close(
            quadratic_bezier(0.5, 0.0, 10.0, 0.0),
            5.0,
            "quadratic midpoint",
        );
    }

    #[test]
    fn cubic_bezier_midpoint() {
        // B(0.5) = 0.125*p0 + 0.375*p1 + 0.375*p2 + 0.125*p3
        assert_close(
            cubic_bezier(0.5, 0.0, 0.0, 10.0, 10.0),
            5.0,
            "cubic midpoint",
        );
    }

    // ------------------------------------------------------------------
    //  Concrete curves
    // ------------------------------------------------------------------

    #[test]
    fn line_curve_get_point() {
        let curve = LineCurve::new(Vector2::new(0.0, 0.0), Vector2::new(10.0, 20.0));
        assert_vec2(curve.get_point(0.0), Vector2::new(0.0, 0.0), "t=0");
        assert_vec2(curve.get_point(1.0), Vector2::new(10.0, 20.0), "t=1");
        assert_vec2(curve.get_point(0.5), Vector2::new(5.0, 10.0), "t=0.5");
    }

    #[test]
    fn line_curve3_get_point() {
        let curve = LineCurve3::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 4.0, 6.0));
        assert_vec3(curve.get_point(0.25), Vector3::new(0.5, 1.0, 1.5), "t=0.25");
        assert_vec3(curve.get_point(1.0), Vector3::new(2.0, 4.0, 6.0), "t=1");
    }

    #[test]
    fn ellipse_curve_get_point() {
        let curve = EllipseCurve::default();
        assert_vec2(curve.get_point(0.0), Vector2::new(1.0, 0.0), "t=0");
        assert_vec2(curve.get_point(0.25), Vector2::new(0.0, 1.0), "t=0.25");
        assert_vec2(curve.get_point(0.5), Vector2::new(-1.0, 0.0), "t=0.5");
        assert_vec2(curve.get_point(0.75), Vector2::new(0.0, -1.0), "t=0.75");
    }

    #[test]
    fn ellipse_curve_clockwise() {
        let curve = EllipseCurve::new(0.0, 0.0, 1.0, 1.0, 0.0, PI * 2.0, true, 0.0);
        assert_vec2(curve.get_point(0.25), Vector2::new(0.0, -1.0), "cw t=0.25");
    }

    #[test]
    fn ellipse_curve_rotation() {
        let curve = EllipseCurve::new(0.0, 0.0, 2.0, 1.0, 0.0, PI * 2.0, false, PI / 2.0);
        // At t=0 the unrotated point is (2, 0); rotating by 90 degrees gives (0, 2).
        assert_vec2(curve.get_point(0.0), Vector2::new(0.0, 2.0), "rotated t=0");
    }

    #[test]
    fn arc_curve_get_point() {
        let curve = ArcCurve::new(0.0, 0.0, 5.0, 0.0, PI, false);
        assert_vec2(curve.get_point(0.0), Vector2::new(5.0, 0.0), "t=0");
        assert_vec2(curve.get_point(0.5), Vector2::new(0.0, 5.0), "t=0.5");
        assert_vec2(curve.get_point(1.0), Vector2::new(-5.0, 0.0), "t=1");
    }

    #[test]
    fn cubic_bezier_curve_get_point() {
        let curve = CubicBezierCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 10.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(10.0, 0.0),
        );
        assert_vec2(curve.get_point(0.0), Vector2::new(0.0, 0.0), "t=0");
        assert_vec2(curve.get_point(1.0), Vector2::new(10.0, 0.0), "t=1");
        // B(0.5) = (0.125*0 + 0.375*0 + 0.375*10 + 0.125*10, 0.375*10 + 0.375*10)
        assert_vec2(curve.get_point(0.5), Vector2::new(5.0, 7.5), "t=0.5");
    }

    #[test]
    fn cubic_bezier_curve3() {
        let curve = CubicBezierCurve3::new(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(10.0, 20.0, 30.0),
        );
        assert_vec3(curve.get_point(0.0), Vector3::new(0.0, 0.0, 0.0), "t=0");
        assert_vec3(curve.get_point(1.0), Vector3::new(10.0, 20.0, 30.0), "t=1");
    }

    #[test]
    fn quadratic_bezier_curve_get_point() {
        let curve = QuadraticBezierCurve::new(
            Vector2::new(-10.0, 0.0),
            Vector2::new(20.0, 15.0),
            Vector2::new(10.0, 0.0),
        );
        assert_vec2(curve.get_point(0.0), Vector2::new(-10.0, 0.0), "t=0");
        assert_vec2(curve.get_point(1.0), Vector2::new(10.0, 0.0), "t=1");
    }

    #[test]
    fn quadratic_bezier_curve3_get_point() {
        let curve = QuadraticBezierCurve3::new(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(5.0, 5.0, 5.0),
            Vector3::new(10.0, 0.0, 10.0),
        );
        assert_vec3(curve.get_point(0.0), Vector3::new(0.0, 0.0, 0.0), "t=0");
        assert_vec3(curve.get_point(1.0), Vector3::new(10.0, 0.0, 10.0), "t=1");
    }

    #[test]
    fn spline_curve_get_point() {
        let curve = SplineCurve::new(vec![
            Vector2::new(-10.0, 0.0),
            Vector2::new(-5.0, 5.0),
            Vector2::new(0.0, 0.0),
            Vector2::new(5.0, -5.0),
            Vector2::new(10.0, 0.0),
        ]);
        assert_vec2(curve.get_point(0.0), Vector2::new(-10.0, 0.0), "t=0");
        assert_vec2(curve.get_point(1.0), Vector2::new(10.0, 0.0), "t=1");
    }

    #[test]
    fn catmull_rom_curve3() {
        let curve = CatmullRomCurve3::new(vec![
            Vector3::new(-10.0, 0.0, 10.0),
            Vector3::new(-5.0, 5.0, 5.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(5.0, -5.0, 5.0),
            Vector3::new(10.0, 0.0, 10.0),
        ]);
        assert_vec3(curve.get_point(0.0), Vector3::new(-10.0, 0.0, 10.0), "t=0");
        assert_vec3(curve.get_point(1.0), Vector3::new(10.0, 0.0, 10.0), "t=1");
    }

    #[test]
    fn catmull_rom_curve3_collinear_midpoint() {
        // For collinear points the centripetal Catmull-Rom passes through the
        // midpoint of the segment: (1.5, 0, 0).
        let curve = CatmullRomCurve3::new(vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(2.0, 0.0, 0.0),
            Vector3::new(3.0, 0.0, 0.0),
        ]);
        assert_vec3(curve.get_point(0.5), Vector3::new(1.5, 0.0, 0.0), "t=0.5");
    }

    #[test]
    fn catmull_rom_curve3_closed() {
        let curve = CatmullRomCurve3::with_options(
            vec![
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(-1.0, 0.0, 0.0),
                Vector3::new(0.0, -1.0, 0.0),
            ],
            true,
            CatmullRomCurveType::Centripetal,
            0.5,
        );
        // A closed curve wraps around: t=0 and t=1 both hit the first point.
        assert_vec3(
            curve.get_point(0.0),
            Vector3::new(1.0, 0.0, 0.0),
            "closed t=0",
        );
        assert_vec3(
            curve.get_point(1.0),
            Vector3::new(1.0, 0.0, 0.0),
            "closed t=1",
        );
    }

    // ------------------------------------------------------------------
    //  Curve wrapper
    // ------------------------------------------------------------------

    #[test]
    fn curve_get_point_get_points() {
        let curve = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(4.0, 0.0),
        ));
        assert_eq!(curve.get_point(0.5), CurvePoint::V2(Vector2::new(2.0, 0.0)));
        let points = curve.get_points(4);
        assert_eq!(points.len(), 5);
        assert_eq!(points[0], CurvePoint::V2(Vector2::new(0.0, 0.0)));
        assert_eq!(points[4], CurvePoint::V2(Vector2::new(4.0, 0.0)));
    }

    #[test]
    fn curve_get_length() {
        let curve = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(3.0, 4.0),
        ));
        assert_close(curve.get_length(), 5.0, "3-4-5 line");
    }

    #[test]
    fn curve_get_spaced_points() {
        let curve = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        ));
        let points = curve.get_spaced_points(4);
        assert_eq!(points.len(), 5);
        for (i, point) in points.iter().enumerate() {
            assert_close(
                point.to_vector2().x,
                i as f32 * 2.5,
                &format!("spaced point {i}"),
            );
        }
    }

    #[test]
    fn curve_get_u_to_t_mapping_linear() {
        let curve = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        ));
        // A linear curve maps u to t identically.
        for u in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0] {
            assert_close(curve.get_u_to_t_mapping(u, None), u, &format!("u={u}"));
        }
    }

    #[test]
    fn curve_get_tangent() {
        let curve = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        ));
        let tangent = curve.get_tangent(0.5).to_vector2();
        assert_vec2(tangent, Vector2::new(1.0, 0.0), "line tangent");
    }

    #[test]
    fn curve_compute_frenet_frames() {
        let curve = Curve::from(CatmullRomCurve3::new(vec![
            Vector3::new(-10.0, 0.0, 10.0),
            Vector3::new(-5.0, 5.0, 5.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(5.0, -5.0, 5.0),
            Vector3::new(10.0, 0.0, 10.0),
        ]));
        let frames = curve.compute_frenet_frames(10, false);
        assert_eq!(frames.tangents.len(), 11);
        assert_eq!(frames.normals.len(), 11);
        assert_eq!(frames.binormals.len(), 11);
        // Tangents are unit vectors.
        for tangent in &frames.tangents {
            assert_close(tangent.length(), 1.0, "unit tangent");
        }
        // Normals are unit vectors and orthogonal to the tangents.
        for i in 0..frames.normals.len() {
            assert_close(frames.normals[i].length(), 1.0, "unit normal");
            assert_close(
                frames.normals[i].dot(&frames.tangents[i]).abs(),
                0.0,
                "normal orthogonal to tangent",
            );
            assert_close(frames.binormals[i].length(), 1.0, "unit binormal");
        }
    }

    #[test]
    fn curve_compute_frenet_frames_closed() {
        let curve = Curve::from(CatmullRomCurve3::with_options(
            vec![
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(-1.0, 0.0, 0.0),
                Vector3::new(0.0, -1.0, 0.0),
            ],
            true,
            CatmullRomCurveType::Centripetal,
            0.5,
        ));
        let frames = curve.compute_frenet_frames(8, true);
        assert_eq!(frames.normals.len(), 9);
        // The closed postprocess makes the first and last normals match (up to
        // f32 rounding in the acos / rotation-matrix chain, which is ~1e-3).
        let first = frames.normals[0];
        let last = frames.normals[8];
        assert!(
            first.distance_to(&last) < 1e-3,
            "closed first/last normals differ: {first:?} vs {last:?}"
        );
    }

    #[test]
    fn curve_predicates() {
        let line = Curve::from(LineCurve::default());
        assert!(line.is_line_curve());
        assert!(!line.is_line_curve3());
        assert!(!line.is_ellipse_curve());
        assert!(!line.is_spline_curve());
        assert!(!line.is_catmull_rom_curve3());

        let catmull = Curve::from(CatmullRomCurve3::new(vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]));
        assert!(catmull.is_catmull_rom_curve3());
        assert!(!catmull.catmull_rom_closed());

        let ellipse = Curve::from(EllipseCurve::default());
        assert!(ellipse.is_ellipse_curve());

        let spline = Curve::from(SplineCurve::new(vec![
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(2.0, 0.0),
        ]));
        assert!(spline.is_spline_curve());
        assert_eq!(spline.spline_point_count(), 3);
    }

    #[test]
    fn curve_default() {
        let curve = Curve::default();
        assert_eq!(curve.arc_length_divisions, 200);
        assert!(!curve.needs_update);
        assert_eq!(curve.get_point(0.0), CurvePoint::V2(Vector2::ZERO));
    }

    // ------------------------------------------------------------------
    //  CurvePath
    // ------------------------------------------------------------------

    #[test]
    fn curve_path_get_points() {
        let mut path = CurvePath::new();
        path.add(Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        )));
        path.add(Curve::from(LineCurve::new(
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
        )));
        let points = path.get_points(1);
        // 2 line curves, resolution 1 each, consecutive duplicates removed.
        assert_eq!(points.len(), 3);
        assert_eq!(points[0], CurvePoint::V2(Vector2::new(0.0, 0.0)));
        assert_eq!(points[1], CurvePoint::V2(Vector2::new(10.0, 0.0)));
        assert_eq!(points[2], CurvePoint::V2(Vector2::new(10.0, 10.0)));
    }

    #[test]
    fn curve_path_get_length() {
        let mut path = CurvePath::new();
        path.add(Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(3.0, 0.0),
        )));
        path.add(Curve::from(LineCurve::new(
            Vector2::new(3.0, 0.0),
            Vector2::new(3.0, 4.0),
        )));
        assert_close(path.get_length(), 7.0, "path length");
    }

    #[test]
    fn curve_path_close_path() {
        let mut path = CurvePath::new();
        path.add(Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        )));
        path.close_path();
        assert_eq!(path.curves.len(), 2);
        assert_eq!(
            path.get_point(1.0),
            Some(CurvePoint::V2(Vector2::new(0.0, 0.0)))
        );
    }

    #[test]
    fn curve_path_auto_close_spaced_points() {
        let mut path = CurvePath::new();
        path.auto_close = true;
        path.add(Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        )));
        let points = path.get_spaced_points(2);
        assert_eq!(points.len(), 4); // 3 samples + first point appended
        assert_eq!(points[3], points[0]);
    }

    // ------------------------------------------------------------------
    //  Path
    // ------------------------------------------------------------------

    #[test]
    fn shape_move_to_line_to_quadratic_bezier() {
        let mut path = Path::new();
        path.move_to(0.0, 0.0);
        path.line_to(10.0, 0.0);
        path.quadratic_curve_to(10.0, 10.0, 0.0, 10.0);
        assert_eq!(path.current_point, Vector2::new(0.0, 10.0));
        assert_eq!(path.curves.len(), 2);
        let points = path.get_points(4);
        assert_eq!(points.len(), 6); // 2 points for the line + 5 for the bezier - 1 duplicate
        assert_vec2(points[0], Vector2::new(0.0, 0.0), "first");
        assert_vec2(points[1], Vector2::new(10.0, 0.0), "line end");
        assert_vec2(points[5], Vector2::new(0.0, 10.0), "last");
    }

    #[test]
    fn path_bezier_curve_to() {
        let mut path = Path::new();
        path.move_to(0.0, 0.0);
        path.bezier_curve_to(0.0, 10.0, 10.0, 10.0, 10.0, 0.0);
        assert_eq!(path.curves.len(), 1);
        assert_eq!(path.current_point, Vector2::new(10.0, 0.0));
    }

    #[test]
    fn path_spline_thru() {
        let mut path = Path::new();
        path.move_to(0.0, 0.0);
        path.spline_thru(&[Vector2::new(5.0, 5.0), Vector2::new(10.0, 0.0)]);
        assert_eq!(path.curves.len(), 1);
        assert_eq!(path.current_point, Vector2::new(10.0, 0.0));
    }

    #[test]
    fn path_absarc() {
        let mut path = Path::new();
        path.absarc(0.0, 0.0, 1.0, 0.0, PI * 2.0, false);
        assert_eq!(path.curves.len(), 1);
        // Ellipse curves use twice the divisions (CurvePath#getPoints).
        let points = path.get_points(4);
        assert_eq!(points.len(), 9);
        assert_vec2(points[0], Vector2::new(1.0, 0.0), "arc start");
        assert_vec2(points[4], Vector2::new(-1.0, 0.0), "arc half");
    }

    #[test]
    fn path_absellipse_joins_previous_curve() {
        let mut path = Path::new();
        path.move_to(1.0, 0.0);
        path.line_to(5.0, 0.0);
        // Ellipse starting at (0, 1) is not connected to (5, 0): a line is inserted.
        path.absellipse(0.0, 0.0, 1.0, 1.0, PI / 2.0, PI * 2.0, false, 0.0);
        assert_eq!(path.curves.len(), 3); // lineTo + joining lineTo + ellipse
    }

    #[test]
    fn path_get_points() {
        let path = Path::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(1.0, 1.0),
        ]);
        let points = path.get_points(2);
        assert_eq!(points.len(), 3);
        assert_vec2(points[0], Vector2::new(0.0, 0.0), "p0");
        assert_vec2(points[1], Vector2::new(1.0, 0.0), "p1");
        assert_vec2(points[2], Vector2::new(1.0, 1.0), "p2");
    }

    #[test]
    fn path_from_points() {
        let path = Path::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(1.0, 1.0),
        ]);
        assert_eq!(path.curves.len(), 2);
        assert_eq!(path.current_point, Vector2::new(1.0, 1.0));
    }

    #[test]
    fn path_deref_exposes_curve_path() {
        let mut path = Path::new();
        path.add(Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
        )));
        assert_eq!(path.curves.len(), 1);
        assert_eq!(path.get_length(), 1.0);
        path.close_path();
    }

    // ------------------------------------------------------------------
    //  Shape
    // ------------------------------------------------------------------

    #[test]
    fn shape_holes() {
        let mut shape = Shape::new();
        shape.move_to(0.0, 0.0);
        shape.line_to(10.0, 0.0);
        shape.line_to(10.0, 10.0);
        shape.line_to(0.0, 10.0);
        shape.line_to(0.0, 0.0);

        let mut hole = Path::new();
        hole.move_to(2.0, 2.0);
        hole.line_to(8.0, 2.0);
        hole.line_to(8.0, 8.0);
        hole.line_to(2.0, 8.0);
        hole.line_to(2.0, 2.0);
        shape.holes.push(hole);

        let points = shape.extract_points(1);
        assert_eq!(points.shape.len(), 5);
        assert_eq!(points.holes.len(), 1);
        assert_eq!(points.holes[0].len(), 5);
    }

    #[test]
    fn shape_extract_points_triangle() {
        let shape = Shape::from_points(&[
            Vector2::new(0.0, 0.5),
            Vector2::new(-0.5, -0.5),
            Vector2::new(0.5, -0.5),
        ]);
        let points = shape.extract_points(12);
        assert_eq!(points.shape.len(), 3);
        assert!(points.holes.is_empty());
    }

    #[test]
    fn shape_uuid_is_non_empty() {
        let shape = Shape::new();
        assert!(!shape.uuid.is_empty());
        let other = Shape::new();
        assert_ne!(shape.uuid, other.uuid);
    }

    // ------------------------------------------------------------------
    //  ShapeUtils
    // ------------------------------------------------------------------

    #[test]
    fn shape_utils_area() {
        let square = [
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(0.0, 1.0),
        ];
        assert_close(ShapeUtils::area(&square), 1.0, "unit square");
        let triangle = [
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(0.0, 1.0),
        ];
        assert_close(ShapeUtils::area(&triangle), 0.5, "right triangle");
        assert_close(ShapeUtils::area(&[]), 0.0, "empty");
    }

    #[test]
    fn shape_utils_is_clock_wise() {
        let ccw = [
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(0.0, 1.0),
        ];
        let cw = [
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(1.0, 0.0),
        ];
        assert!(!ShapeUtils::is_clock_wise(&ccw));
        assert!(ShapeUtils::is_clock_wise(&cw));
    }

    #[test]
    fn shape_utils_triangulate_shape() {
        let square = [
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(0.0, 1.0),
        ];
        let faces = ShapeUtils::triangulate_shape(&square, &[]);
        assert_eq!(faces.len(), 2);
        // The two triangles must cover the square exactly.
        let mut area = 0.0;
        for face in &faces {
            let a = square[face[0] as usize];
            let b = square[face[1] as usize];
            let c = square[face[2] as usize];
            area += ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs() * 0.5;
        }
        assert_close(area, 1.0, "triangulated area");
    }

    #[test]
    fn shape_utils_triangulate_shape_with_hole() {
        let outer = [
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(0.0, 10.0),
        ];
        let hole = vec![
            Vector2::new(2.0, 2.0),
            Vector2::new(8.0, 2.0),
            Vector2::new(8.0, 8.0),
            Vector2::new(2.0, 8.0),
        ];
        // Every face index must be within the concatenated vertex range.
        let total = outer.len() + hole.len();
        let faces = ShapeUtils::triangulate_shape(&outer, &[hole]);
        assert!(!faces.is_empty());
        for face in &faces {
            assert!(face[0] < total as u32);
            assert!(face[1] < total as u32);
            assert!(face[2] < total as u32);
        }
    }

    // ------------------------------------------------------------------
    //  Earcut
    // ------------------------------------------------------------------

    #[test]
    fn earcut_triangulate_polygon() {
        let data = [0.0, 0.0, 10.0, 0.0, 0.0, 10.0];
        let triangles = Earcut::triangulate(&data, &[]);
        // The port starts from the last inserted node, so the single triangle
        // is emitted as the rotation [1, 2, 0] (same winding as [0, 1, 2]).
        assert_eq!(triangles, vec![1, 2, 0]);
    }

    #[test]
    fn earcut_triangulate_polygon_square() {
        let data = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0];
        let triangles = Earcut::triangulate(&data, &[]);
        assert_eq!(triangles.len(), 6);
        let deviation = Earcut::deviation(&data, &[], 2, &triangles);
        assert_close(deviation, 0.0, "square deviation");
    }

    #[test]
    fn earcut_triangulate_polygon_with_hole() {
        // Outer square (0,0)-(10,10) with a centered hole (2,2)-(8,8).
        let data = [
            0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0, // outer
            2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0, // hole
        ];
        let hole_indices = [4u32];
        let triangles = Earcut::triangulate(&data, &hole_indices);
        assert!(!triangles.is_empty());
        let deviation = Earcut::deviation(&data, &hole_indices, 2, &triangles);
        assert_close(deviation, 0.0, "square with hole deviation");
        // Every triangle must lie inside the outer square and outside the hole.
        for triangle in triangles.chunks_exact(3) {
            let mut cx = 0.0;
            let mut cy = 0.0;
            for &index in triangle {
                cx += data[index as usize * 2];
                cy += data[index as usize * 2 + 1];
            }
            cx /= 3.0;
            cy /= 3.0;
            assert!(
                !(cx > 2.0 && cx < 8.0 && cy > 2.0 && cy < 8.0),
                "triangle centroid ({cx}, {cy}) inside the hole"
            );
        }
    }

    #[test]
    fn earcut_triangulate_concave_polygon() {
        // L-shaped polygon.
        let data = [0.0, 0.0, 4.0, 0.0, 4.0, 2.0, 2.0, 2.0, 2.0, 4.0, 0.0, 4.0];
        let triangles = Earcut::triangulate(&data, &[]);
        assert_eq!(triangles.len(), 12); // 6 vertices -> 4 triangles
        let deviation = Earcut::deviation(&data, &[], 2, &triangles);
        assert_close(deviation, 0.0, "L-shape deviation");
    }

    #[test]
    fn earcut_triangulate_empty() {
        assert!(Earcut::triangulate(&[], &[]).is_empty());
        let data = [0.0, 0.0];
        assert!(Earcut::triangulate(&data, &[]).is_empty());
    }

    #[test]
    fn earcut_triangulate_dim_3() {
        // 3D coordinates are accepted; only x/y are used by the triangulation.
        let data = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0];
        let triangles = Earcut::triangulate_dim(&data, &[], 3);
        assert_eq!(triangles, vec![1, 2, 0]);
    }

    #[test]
    fn earcut_flatten() {
        let data = vec![
            vec![vec![0.0, 0.0], vec![10.0, 0.0], vec![0.0, 10.0]],
            vec![vec![2.0, 2.0], vec![8.0, 2.0], vec![2.0, 8.0]],
        ];
        let flattened = Earcut::flatten(&data);
        assert_eq!(flattened.dimensions, 2);
        assert_eq!(flattened.vertices.len(), 12);
        assert_eq!(flattened.holes, vec![3]);
    }

    #[test]
    fn earcut_z_order_matches_reference() {
        // zOrder(0, 0, 0, 0, 1) interleaves the bits of x and y.
        assert_eq!(z_order(0.0, 0.0, 0.0, 0.0, 1.0), 0);
        assert_eq!(z_order(1.0, 0.0, 0.0, 0.0, 1.0), 1);
        assert_eq!(z_order(0.0, 1.0, 0.0, 0.0, 1.0), 2);
        assert_eq!(z_order(1.0, 1.0, 0.0, 0.0, 1.0), 3);
    }

    // ------------------------------------------------------------------
    //  ShapeGeometry
    // ------------------------------------------------------------------

    #[test]
    fn shape_geometry_triangulate() {
        let shape = Shape::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(0.0, 10.0),
        ]);
        let geometry = ShapeGeometry::from_shape(shape, 12);
        assert_eq!(geometry.geometry.vertex_count(), 4);
        assert_eq!(geometry.geometry.index_count(), 6);
        // Normals point along +Z.
        match geometry.geometry.get_attribute("normal") {
            Some(Attribute::F32(normals)) => {
                for normal in normals.array.chunks_exact(3) {
                    assert_eq!(normal, &[0.0, 0.0, 1.0]);
                }
            }
            other => panic!("expected F32 normal attribute, got {other:?}"),
        }
        // UVs are world-space: uv[i] == (position.x, position.y).
        match (
            geometry.geometry.get_attribute("uv"),
            geometry.geometry.get_attribute("position"),
        ) {
            (Some(Attribute::F32(uvs)), Some(Attribute::F32(pos))) => {
                for (uv, position) in uvs.array.chunks_exact(2).zip(pos.array.chunks_exact(3)) {
                    assert_close(uv[0], position[0], "uv x == position x");
                    assert_close(uv[1], position[1], "uv y == position y");
                }
            }
            other => panic!("expected F32 uv/position attributes, got {other:?}"),
        }
    }

    #[test]
    fn shape_geometry_default_parameters() {
        let parameters = ShapeGeometryParameters::default();
        assert!(parameters.shapes.is_empty());
        assert_eq!(parameters.curve_segments, 0);

        let upstream = ShapeGeometryParameters::new();
        assert_eq!(upstream.shapes.len(), 1);
        assert_eq!(upstream.curve_segments, 12);
    }

    #[test]
    fn shape_geometry_default_triangle() {
        let geometry = ShapeGeometry::default();
        assert_eq!(geometry.geometry.vertex_count(), 3);
        assert_eq!(geometry.geometry.index_count(), 3);
    }

    #[test]
    fn shape_geometry_array_adds_groups() {
        let shape = Shape::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(0.0, 1.0),
        ]);
        let parameters = ShapeGeometryParameters {
            shapes: vec![shape.clone(), shape],
            curve_segments: 12,
        };
        let geometry = ShapeGeometry::new(parameters);
        assert_eq!(geometry.geometry.groups.len(), 2);
        assert_eq!(geometry.geometry.groups[0].material_index, 0);
        assert_eq!(geometry.geometry.groups[1].material_index, 1);
    }

    #[test]
    fn shape_geometry_deref_exposes_buffer_geometry() {
        let geometry = ShapeGeometry::default();
        assert_eq!(geometry.vertex_count(), 3);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 3);
    }

    #[test]
    fn shape_geometry_with_hole() {
        let mut shape = Shape::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(0.0, 10.0),
        ]);
        let hole = Path::from_points(&[
            Vector2::new(2.0, 2.0),
            Vector2::new(8.0, 2.0),
            Vector2::new(8.0, 8.0),
            Vector2::new(2.0, 8.0),
        ]);
        shape.holes.push(hole);
        let geometry = ShapeGeometry::from_shape(shape, 12);
        assert_eq!(geometry.geometry.vertex_count(), 8);
        assert_eq!(geometry.geometry.index_count(), 24); // 8 triangles
    }
}
