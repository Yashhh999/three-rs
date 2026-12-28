//! `Ray` — a ray that emits from an origin in a certain direction.
//!
//! 1:1 port of Three.js r188
//! [`Ray`](https://github.com/mrdoob/three.js/blob/dev/src/math/Ray.js).
//!
//! Every method is functional: it borrows `self` and returns a new value,
//! matching the `Copy` value-type convention of this crate. The JavaScript
//! mutation target arguments are omitted and the result is returned instead.
//!
//! ## Note on `set_from_camera`
//!
//! In r188 `Ray.setFromCamera` lives on `Raycaster` (not `Ray`) and takes a
//! `Camera` from `three-core`. Because `three-math` cannot depend on
//! `three-core`, this port exposes the camera data explicitly:
//! [`Ray::set_from_camera`] takes the NDC coordinates, a perspective flag, the
//! projection matrix, its inverse and the camera world matrix.

use bytemuck::{Pod, Zeroable};

use crate::box3::Box3;
use crate::matrix4::Matrix4;
use crate::plane::Plane;
use crate::sphere::Sphere;
use crate::vector2::Vector2;
use crate::vector3::Vector3;

/// A ray that emits from an origin in a certain direction.
///
/// The class is used by `Raycaster` to assist with raycasting. Raycasting is
/// used for mouse picking (working out what objects in the 3D space the mouse is
/// over) amongst other things.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Ray {
    /// The origin of the ray.
    pub origin: Vector3,
    /// The (normalized) direction of the ray.
    pub direction: Vector3,
}

impl Default for Ray {
    /// The default ray has origin `(0, 0, 0)` and direction `(0, 0, -1)`,
    /// matching `new Ray()` in Three.js.
    fn default() -> Self {
        Self {
            origin: Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            direction: Vector3 {
                x: 0.0,
                y: 0.0,
                z: -1.0,
            },
        }
    }
}

// SAFETY: `Ray` is `#[repr(C)]`, `Copy`, and contains only `Pod` fields with
// no padding, so it is safe to view as raw bytes.
#[allow(unsafe_code)]
unsafe impl Zeroable for Ray {}
// SAFETY: same as above; all fields are `Pod`.
#[allow(unsafe_code)]
unsafe impl Pod for Ray {}

impl Ray {
    /// Constructs a new ray from an origin and a (normalized) direction.
    pub const fn new(origin: Vector3, direction: Vector3) -> Self {
        Self { origin, direction }
    }

    /// Sets the ray's components by copying the given values.
    pub fn set(&self, origin: &Vector3, direction: &Vector3) -> Self {
        Self {
            origin: *origin,
            direction: *direction,
        }
    }

    /// Copies the values of the given ray.
    pub fn copy(&self, ray: &Ray) -> Self {
        *ray
    }

    /// Returns a vector that is located at a given distance along this ray.
    pub fn at(&self, t: f32) -> Vector3 {
        Vector3 {
            x: self.origin.x + self.direction.x * t,
            y: self.origin.y + self.direction.y * t,
            z: self.origin.z + self.direction.z * t,
        }
    }

    /// Adjusts the direction of the ray to point at the given vector in world space.
    pub fn look_at(&self, v: &Vector3) -> Self {
        let dx = v.x - self.origin.x;
        let dy = v.y - self.origin.y;
        let dz = v.z - self.origin.z;
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let direction = if len > 0.0 {
            let inv = 1.0 / len;
            Vector3 {
                x: dx * inv,
                y: dy * inv,
                z: dz * inv,
            }
        } else {
            Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        };
        Self {
            origin: self.origin,
            direction,
        }
    }

    /// Shifts the origin of this ray along its direction by the given distance.
    pub fn recast(&self, t: f32) -> Self {
        Self {
            origin: self.at(t),
            direction: self.direction,
        }
    }

    /// Returns the point along this ray that is closest to the given point.
    pub fn closest_point_to_point(&self, point: &Vector3) -> Vector3 {
        let dx = point.x - self.origin.x;
        let dy = point.y - self.origin.y;
        let dz = point.z - self.origin.z;
        let direction_distance =
            self.direction.x * dx + self.direction.y * dy + self.direction.z * dz;

        if direction_distance < 0.0 {
            return self.origin;
        }

        Vector3 {
            x: self.origin.x + self.direction.x * direction_distance,
            y: self.origin.y + self.direction.y * direction_distance,
            z: self.origin.z + self.direction.z * direction_distance,
        }
    }

    /// Returns the distance of the closest approach between this ray and the given point.
    pub fn distance_to_point(&self, point: &Vector3) -> f32 {
        self.distance_sq_to_point(point).sqrt()
    }

    /// Returns the squared distance of the closest approach between this ray and the given point.
    pub fn distance_sq_to_point(&self, point: &Vector3) -> f32 {
        let dx = point.x - self.origin.x;
        let dy = point.y - self.origin.y;
        let dz = point.z - self.origin.z;
        let direction_distance =
            self.direction.x * dx + self.direction.y * dy + self.direction.z * dz;

        // point behind the ray
        if direction_distance < 0.0 {
            let ox = self.origin.x - point.x;
            let oy = self.origin.y - point.y;
            let oz = self.origin.z - point.z;
            return ox * ox + oy * oy + oz * oz;
        }

        let cx = self.origin.x + self.direction.x * direction_distance;
        let cy = self.origin.y + self.direction.y * direction_distance;
        let cz = self.origin.z + self.direction.z * direction_distance;
        let px = cx - point.x;
        let py = cy - point.y;
        let pz = cz - point.z;
        px * px + py * py + pz * pz
    }

    /// Returns the squared distance between this ray and the given line segment.
    pub fn distance_sq_to_segment(&self, v0: &Vector3, v1: &Vector3) -> f32 {
        self.distance_sq_to_segment_with_points(v0, v1).0
    }

    /// Returns the squared distance between this ray and the given line segment,
    /// together with the closest point on the ray and on the segment.
    ///
    /// This is the GTE `DistRaySegment` algorithm.
    // `(a + b) * 0.5` is intentional: it mirrors JavaScript's `.add(v1).multiplyScalar(0.5)`.
    #[allow(clippy::manual_midpoint)]
    pub fn distance_sq_to_segment_with_points(
        &self,
        v0: &Vector3,
        v1: &Vector3,
    ) -> (f32, Vector3, Vector3) {
        // from https://github.com/pmjoniak/GeometricTools/blob/master/GTEngine/Include/Mathematics/GteDistRaySegment.h
        let seg_center = Vector3 {
            x: (v0.x + v1.x) * 0.5,
            y: (v0.y + v1.y) * 0.5,
            z: (v0.z + v1.z) * 0.5,
        };
        let sdx = v1.x - v0.x;
        let sdy = v1.y - v0.y;
        let sdz = v1.z - v0.z;
        let seg_len = (sdx * sdx + sdy * sdy + sdz * sdz).sqrt();
        let seg_dir = if seg_len > 0.0 {
            let inv = 1.0 / seg_len;
            Vector3 {
                x: sdx * inv,
                y: sdy * inv,
                z: sdz * inv,
            }
        } else {
            Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        };
        let diff = Vector3 {
            x: self.origin.x - seg_center.x,
            y: self.origin.y - seg_center.y,
            z: self.origin.z - seg_center.z,
        };

        let seg_extent = seg_len * 0.5;
        let a01 = -(self.direction.x * seg_dir.x
            + self.direction.y * seg_dir.y
            + self.direction.z * seg_dir.z);
        let b0 = diff.x * self.direction.x + diff.y * self.direction.y + diff.z * self.direction.z;
        let b1 = -(diff.x * seg_dir.x + diff.y * seg_dir.y + diff.z * seg_dir.z);
        let c = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
        let det = (1.0 - a01 * a01).abs();

        let s0;
        let s1;
        let sqr_dist;

        if det > 0.0 {
            // The ray and segment are not parallel.
            let mut s0_ = a01 * b1 - b0;
            let mut s1_ = a01 * b0 - b1;
            let ext_det = seg_extent * det;

            if s0_ >= 0.0 {
                if s1_ >= -ext_det {
                    if s1_ <= ext_det {
                        // region 0: minimum at interior points of ray and segment.
                        let inv_det = 1.0 / det;
                        s0_ *= inv_det;
                        s1_ *= inv_det;
                        sqr_dist = s0_ * (s0_ + a01 * s1_ + 2.0 * b0)
                            + s1_ * (a01 * s0_ + s1_ + 2.0 * b1)
                            + c;
                    } else {
                        // region 1
                        s1_ = seg_extent;
                        s0_ = 0.0f32.max(-(a01 * s1_ + b0));
                        sqr_dist = -s0_ * s0_ + s1_ * (s1_ + 2.0 * b1) + c;
                    }
                } else {
                    // region 5
                    s1_ = -seg_extent;
                    s0_ = 0.0f32.max(-(a01 * s1_ + b0));
                    sqr_dist = -s0_ * s0_ + s1_ * (s1_ + 2.0 * b1) + c;
                }
            } else if s1_ <= -ext_det {
                // region 4
                s0_ = 0.0f32.max(-(-a01 * seg_extent + b0));
                s1_ = if s0_ > 0.0 {
                    -seg_extent
                } else {
                    (-seg_extent).max(-b1).min(seg_extent)
                };
                sqr_dist = -s0_ * s0_ + s1_ * (s1_ + 2.0 * b1) + c;
            } else if s1_ <= ext_det {
                // region 3
                s0_ = 0.0;
                s1_ = (-seg_extent).max(-b1).min(seg_extent);
                sqr_dist = s1_ * (s1_ + 2.0 * b1) + c;
            } else {
                // region 2
                s0_ = 0.0f32.max(-(a01 * seg_extent + b0));
                s1_ = if s0_ > 0.0 {
                    seg_extent
                } else {
                    (-seg_extent).max(-b1).min(seg_extent)
                };
                sqr_dist = -s0_ * s0_ + s1_ * (s1_ + 2.0 * b1) + c;
            }
            s0 = s0_;
            s1 = s1_;
        } else {
            // Ray and segment are parallel.
            s1 = if a01 > 0.0 { -seg_extent } else { seg_extent };
            s0 = 0.0f32.max(-(a01 * s1 + b0));
            sqr_dist = -s0 * s0 + s1 * (s1 + 2.0 * b1) + c;
        }

        let point_on_ray = Vector3 {
            x: self.origin.x + self.direction.x * s0,
            y: self.origin.y + self.direction.y * s0,
            z: self.origin.z + self.direction.z * s0,
        };
        let point_on_segment = Vector3 {
            x: seg_center.x + seg_dir.x * s1,
            y: seg_center.y + seg_dir.y * s1,
            z: seg_center.z + seg_dir.z * s1,
        };
        (sqr_dist, point_on_ray, point_on_segment)
    }

    /// Intersects this ray with the given sphere, returning the intersection
    /// point or `None` if there is no intersection.
    pub fn intersect_sphere(&self, sphere: &Sphere) -> Option<Vector3> {
        if sphere.radius < 0.0 {
            return None; // handle empty spheres, see #31187
        }

        let dx = sphere.center.x - self.origin.x;
        let dy = sphere.center.y - self.origin.y;
        let dz = sphere.center.z - self.origin.z;
        let tca = self.direction.x * dx + self.direction.y * dy + self.direction.z * dz;
        let d2 = (dx * dx + dy * dy + dz * dz) - tca * tca;
        let radius2 = sphere.radius * sphere.radius;

        if d2 > radius2 {
            return None;
        }

        let thc = (radius2 - d2).sqrt();

        // t0 = first intersect point - entrance on front of sphere
        let t0 = tca - thc;
        // t1 = second intersect point - exit point on back of sphere
        let t1 = tca + thc;

        // test to see if t1 is behind the ray - if so, return null
        if t1 < 0.0 {
            return None;
        }

        // test to see if t0 is behind the ray:
        // if it is, the ray is inside the sphere, so return the second exit point
        // scaled by t1, in order to always return an intersect point that is in front of the ray.
        if t0 < 0.0 {
            return Some(self.at(t1));
        }

        // else t0 is in front of the ray, so return the first collision point scaled by t0
        Some(self.at(t0))
    }

    /// Returns `true` if this ray intersects with the given sphere.
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        if sphere.radius < 0.0 {
            return false; // handle empty spheres, see #31187
        }
        self.distance_sq_to_point(&sphere.center) <= sphere.radius * sphere.radius
    }

    /// Computes the distance from the ray's origin to the given plane. Returns
    /// `None` if the ray does not intersect with the plane.
    pub fn distance_to_plane(&self, plane: &Plane) -> Option<f32> {
        let denominator = plane.normal.x * self.direction.x
            + plane.normal.y * self.direction.y
            + plane.normal.z * self.direction.z;

        if denominator == 0.0 {
            // line is coplanar, return origin
            if plane.distance_to_point(&self.origin) == 0.0 {
                return Some(0.0);
            }
            // Null is preferable to undefined since undefined means.... it is undefined
            return None;
        }

        let t = -(self.origin.x * plane.normal.x
            + self.origin.y * plane.normal.y
            + self.origin.z * plane.normal.z
            + plane.constant)
            / denominator;

        // Return if the ray never intersects the plane
        if t >= 0.0 { Some(t) } else { None }
    }

    /// Intersects this ray with the given plane, returning the intersection
    /// point or `None` if there is no intersection.
    pub fn intersect_plane(&self, plane: &Plane) -> Option<Vector3> {
        let t = self.distance_to_plane(plane)?;
        Some(self.at(t))
    }

    /// Returns `true` if this ray intersects with the given plane.
    pub fn intersects_plane(&self, plane: &Plane) -> bool {
        // check if the ray lies on the plane first
        let dist_to_point = plane.distance_to_point(&self.origin);
        if dist_to_point == 0.0 {
            return true;
        }

        let denominator = plane.normal.x * self.direction.x
            + plane.normal.y * self.direction.y
            + plane.normal.z * self.direction.z;

        if denominator * dist_to_point < 0.0 {
            return true;
        }

        // ray origin is behind the plane (and is pointing behind it)
        false
    }

    /// Intersects this ray with the given bounding box, returning the intersection
    /// point or `None` if there is no intersection.
    ///
    /// Returns the near intersection point.
    pub fn intersect_box(&self, aabb: &Box3) -> Option<Vector3> {
        let invdirx = 1.0 / self.direction.x;
        let invdiry = 1.0 / self.direction.y;
        let invdirz = 1.0 / self.direction.z;

        let origin = self.origin;

        let mut tmin = if invdirx >= 0.0 {
            (aabb.min.x - origin.x) * invdirx
        } else {
            (aabb.max.x - origin.x) * invdirx
        };
        let mut tmax = if invdirx >= 0.0 {
            (aabb.max.x - origin.x) * invdirx
        } else {
            (aabb.min.x - origin.x) * invdirx
        };
        let tymin = if invdiry >= 0.0 {
            (aabb.min.y - origin.y) * invdiry
        } else {
            (aabb.max.y - origin.y) * invdiry
        };
        let tymax = if invdiry >= 0.0 {
            (aabb.max.y - origin.y) * invdiry
        } else {
            (aabb.min.y - origin.y) * invdiry
        };

        if (tmin > tymax) || (tymin > tmax) {
            return None;
        }
        if tymin > tmin || tmin.is_nan() {
            tmin = tymin;
        }
        if tymax < tmax || tmax.is_nan() {
            tmax = tymax;
        }

        let tzmin = if invdirz >= 0.0 {
            (aabb.min.z - origin.z) * invdirz
        } else {
            (aabb.max.z - origin.z) * invdirz
        };
        let tzmax = if invdirz >= 0.0 {
            (aabb.max.z - origin.z) * invdirz
        } else {
            (aabb.min.z - origin.z) * invdirz
        };

        if (tmin > tzmax) || (tzmin > tmax) {
            return None;
        }
        if tzmin > tmin || tmin.is_nan() {
            tmin = tzmin;
        }
        if tzmax < tmax || tmax.is_nan() {
            tmax = tzmax;
        }

        // return point closest to the ray (positive side)
        if tmax < 0.0 {
            return None;
        }

        Some(self.at(if tmin >= 0.0 { tmin } else { tmax }))
    }

    /// Returns `true` if this ray intersects with the given box.
    pub fn intersects_box(&self, aabb: &Box3) -> bool {
        self.intersect_box(aabb).is_some()
    }

    /// Intersects this ray with the given triangle, returning the intersection
    /// point or `None` if there is no intersection.
    ///
    /// This is the watertight ray/triangle intersection of Woop, Benthin & Wald,
    /// "Watertight Ray/Triangle Intersection", JCGT vol. 2 no. 1 (2013),
    /// Appendix A. <https://jcgt.org/published/0002/01/05/>
    ///
    /// When `backface_culling` is `true`, hits on the back face are rejected.
    pub fn intersect_triangle(
        &self,
        a: &Vector3,
        b: &Vector3,
        c: &Vector3,
        backface_culling: bool,
    ) -> Option<Vector3> {
        let origin = self.origin;
        let direction = self.direction;

        let dx = direction.x;
        let dy = direction.y;
        let dz = direction.z;

        // triangle vertices relative to the ray origin
        let aox = a.x - origin.x;
        let aoy = a.y - origin.y;
        let aoz = a.z - origin.z;
        let b_ox = b.x - origin.x;
        let b_oy = b.y - origin.y;
        let b_oz = b.z - origin.z;
        let cox = c.x - origin.x;
        let coy = c.y - origin.y;
        let coz = c.z - origin.z;

        // Use the dimension where the ray direction is maximal as the projection
        // axis (kz) and read every component already permuted into (kx, ky, kz).
        // kx and ky are swapped when the direction's kz component is negative, to
        // preserve the winding order of triangles.
        let adx = dx.abs();
        let ady = dy.abs();
        let adz = dz.abs();

        let dkx;
        let dky;
        let dkz;
        let akx;
        let aky;
        let akz;
        let bkx;
        let bky;
        let bkz;
        let ckx;
        let cky;
        let ckz;

        if adx >= ady && adx >= adz {
            dkz = dx;
            akz = aox;
            bkz = b_ox;
            ckz = cox;
            if dx >= 0.0 {
                dkx = dy;
                dky = dz;
                akx = aoy;
                aky = aoz;
                bkx = b_oy;
                bky = b_oz;
                ckx = coy;
                cky = coz;
            } else {
                dkx = dz;
                dky = dy;
                akx = aoz;
                aky = aoy;
                bkx = b_oz;
                bky = b_oy;
                ckx = coz;
                cky = coy;
            }
        } else if ady >= adz {
            dkz = dy;
            akz = aoy;
            bkz = b_oy;
            ckz = coy;
            if dy >= 0.0 {
                dkx = dz;
                dky = dx;
                akx = aoz;
                aky = aox;
                bkx = b_oz;
                bky = b_ox;
                ckx = coz;
                cky = cox;
            } else {
                dkx = dx;
                dky = dz;
                akx = aox;
                aky = aoz;
                bkx = b_ox;
                bky = b_oz;
                ckx = cox;
                cky = coz;
            }
        } else {
            dkz = dz;
            akz = aoz;
            bkz = b_oz;
            ckz = coz;
            if dz >= 0.0 {
                dkx = dx;
                dky = dy;
                akx = aox;
                aky = aoy;
                bkx = b_ox;
                bky = b_oy;
                ckx = cox;
                cky = coy;
            } else {
                dkx = dy;
                dky = dx;
                akx = aoy;
                aky = aox;
                bkx = b_oy;
                bky = b_ox;
                ckx = coy;
                cky = cox;
            }
        }

        // a zero direction has no maximal axis and cannot intersect
        if dkz == 0.0 {
            return None;
        }

        // shear constants that align the ray with the +kz axis
        let sx = dkx / dkz;
        let sy = dky / dkz;
        let sz = 1.0 / dkz;

        // sheared and scaled vertices
        let ax = akx - sx * akz;
        let ay = aky - sy * akz;
        let bx = bkx - sx * bkz;
        let by = bky - sy * bkz;
        let cx = ckx - sx * ckz;
        let cy = cky - sy * ckz;

        // scaled barycentric coordinates (signed edge functions); the shear makes a
        // shared edge evaluate identically for both adjacent triangles, so the ray
        // can never fall between them
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;

        if backface_culling {
            if u < 0.0 || v < 0.0 || w < 0.0 {
                return None;
            }
        } else if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return None;
        }

        let det = u + v + w;

        // ray is co-planar with the triangle
        if det == 0.0 {
            return None;
        }

        // scaled hit distance; t = tScaled / det must lie in front of the origin
        let t_scaled = sz * (u * akz + v * bkz + w * ckz);

        if det > 0.0 && t_scaled < 0.0 {
            return None;
        }
        if det < 0.0 && t_scaled > 0.0 {
            return None;
        }

        Some(self.at(t_scaled / det))
    }

    /// Intersects this ray with the given triangle using backface culling.
    ///
    /// Convenience wrapper around [`Ray::intersect_triangle`] with
    /// `backface_culling = true`.
    pub fn intersect_triangle_backface(
        &self,
        a: &Vector3,
        b: &Vector3,
        c: &Vector3,
    ) -> Option<Vector3> {
        self.intersect_triangle(a, b, c, true)
    }

    /// Transforms this ray with the given 4x4 transformation matrix.
    pub fn apply_matrix4(&self, matrix: &Matrix4) -> Self {
        Self {
            origin: apply_matrix4_to_point(&self.origin, matrix),
            direction: transform_direction(&self.direction, matrix),
        }
    }

    /// Returns `true` if this ray is equal to `ray` (exact comparison).
    pub fn equals(&self, ray: &Ray) -> bool {
        self.origin == ray.origin && self.direction == ray.direction
    }

    /// Sets the ray from a camera and normalized device coordinates (NDC).
    ///
    /// This is the r188 `Raycaster.setFromCamera` math, decoupled from
    /// `three-core`'s `Camera`:
    ///
    /// * `coords` — NDC coordinates, `x` and `y` between `-1` and `1`.
    /// * `is_perspective` — selects the perspective vs. orthographic branch.
    /// * `projection_matrix` — the camera projection matrix (only the orthographic
    ///   branch reads `elements[14]`).
    /// * `projection_matrix_inverse` — its inverse (used by `unproject`).
    /// * `matrix_world` — the camera world matrix.
    pub fn set_from_camera(
        &self,
        coords: &Vector2,
        is_perspective: bool,
        projection_matrix: &Matrix4,
        projection_matrix_inverse: &Matrix4,
        matrix_world: &Matrix4,
    ) -> Self {
        if is_perspective {
            let origin = Vector3 {
                x: matrix_world.elements[12],
                y: matrix_world.elements[13],
                z: matrix_world.elements[14],
            };
            let ndc = Vector3 {
                x: coords.x,
                y: coords.y,
                z: 0.5,
            };
            let unprojected = unproject(&ndc, projection_matrix_inverse, matrix_world);
            let dx = unprojected.x - origin.x;
            let dy = unprojected.y - origin.y;
            let dz = unprojected.z - origin.z;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            let direction = if len > 0.0 {
                let inv = 1.0 / len;
                Vector3 {
                    x: dx * inv,
                    y: dy * inv,
                    z: dz * inv,
                }
            } else {
                Vector3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                }
            };
            Self { origin, direction }
        } else {
            // set origin in plane of camera
            let ndc = Vector3 {
                x: coords.x,
                y: coords.y,
                z: projection_matrix.elements[14],
            };
            let origin = unproject(&ndc, projection_matrix_inverse, matrix_world);
            let direction = transform_direction(
                &Vector3 {
                    x: 0.0,
                    y: 0.0,
                    z: -1.0,
                },
                matrix_world,
            );
            Self { origin, direction }
        }
    }
}

/// Unprojects an NDC point into world space:
/// `v.applyMatrix4(projectionMatrixInverse).applyMatrix4(matrixWorld)`.
fn unproject(v: &Vector3, projection_matrix_inverse: &Matrix4, matrix_world: &Matrix4) -> Vector3 {
    apply_matrix4_to_point(
        &apply_matrix4_to_point(v, projection_matrix_inverse),
        matrix_world,
    )
}

/// Transforms a direction by the upper-left 3x3 sub-matrix of `m` and normalizes.
///
/// Mirrors `Vector3.transformDirection` in Three.js r188.
fn transform_direction(v: &Vector3, m: &Matrix4) -> Vector3 {
    let e = &m.elements;
    let x = v.x;
    let y = v.y;
    let z = v.z;
    let dx = e[0] * x + e[4] * y + e[8] * z;
    let dy = e[1] * x + e[5] * y + e[9] * z;
    let dz = e[2] * x + e[6] * y + e[10] * z;
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len > 0.0 {
        let inv = 1.0 / len;
        Vector3 {
            x: dx * inv,
            y: dy * inv,
            z: dz * inv,
        }
    } else {
        Vector3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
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
    use crate::triangle::Triangle;
    use core::mem::{align_of, size_of};

    fn v3(x: f32, y: f32, z: f32) -> Vector3 {
        Vector3 { x, y, z }
    }

    fn assert_close(a: Vector3, b: Vector3, eps: f32) {
        assert!((a.x - b.x).abs() <= eps, "x: {} vs {}", a.x, b.x);
        assert!((a.y - b.y).abs() <= eps, "y: {} vs {}", a.y, b.y);
        assert!((a.z - b.z).abs() <= eps, "z: {} vs {}", a.z, b.z);
    }

    fn tri() -> Triangle {
        Triangle::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0))
    }

    /// Symmetric perspective projection (x = y = 1) and its inverse.
    fn perspective(near: f32, far: f32) -> (Matrix4, Matrix4) {
        let c = -(far + near) / (far - near);
        let d = -2.0 * far * near / (far - near);
        let m = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, c, -1.0, 0.0, 0.0, d, 0.0,
            ],
        };
        let mi = Matrix4 {
            elements: [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / d,
                0.0,
                0.0,
                -1.0,
                c / d,
            ],
        };
        (m, mi)
    }

    /// Symmetric orthographic projection (x = y = 1) and its inverse.
    fn orthographic(near: f32, far: f32) -> (Matrix4, Matrix4) {
        let c = -2.0 / (far - near);
        let d = -(far + near) / (far - near);
        let m = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, d, 1.0,
            ],
        };
        let mi = Matrix4 {
            elements: [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / c,
                0.0,
                0.0,
                0.0,
                -d / c,
                1.0,
            ],
        };
        (m, mi)
    }

    #[test]
    fn ray_default_new_set_copy_equals() {
        let r = Ray::default();
        assert_eq!(r.origin, v3(0.0, 0.0, 0.0));
        assert_eq!(r.direction, v3(0.0, 0.0, -1.0));

        let r2 = Ray::new(v3(1.0, 2.0, 3.0), v3(0.0, 1.0, 0.0));
        assert_eq!(r2.origin, v3(1.0, 2.0, 3.0));
        assert_eq!(r2.direction, v3(0.0, 1.0, 0.0));
        assert!(r2.equals(&r2.copy(&r2)));
        assert!(!r.equals(&r2));

        let s = Ray::default().set(&v3(0.0, 0.0, 0.0), &v3(1.0, 0.0, 0.0));
        assert_eq!(s.direction, v3(1.0, 0.0, 0.0));
    }

    #[test]
    fn ray_at_look_at() {
        let r = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        assert_close(r.at(0.0), v3(0.0, 0.0, 0.0), 1e-6);
        assert_close(r.at(5.0), v3(5.0, 0.0, 0.0), 1e-6);

        let l = Ray::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, -1.0)).look_at(&v3(0.0, 10.0, 0.0));
        assert_close(l.direction, v3(0.0, 1.0, 0.0), 1e-6);
    }

    #[test]
    fn ray_recast() {
        let rc = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0)).recast(3.0);
        assert_close(rc.origin, v3(3.0, 0.0, 0.0), 1e-6);
        assert_close(rc.direction, v3(1.0, 0.0, 0.0), 1e-6);
    }

    #[test]
    fn ray_closest_point_to_point() {
        let r = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        // Perpendicular projection.
        assert_close(
            r.closest_point_to_point(&v3(5.0, 5.0, 0.0)),
            v3(5.0, 0.0, 0.0),
            1e-6,
        );
        // Behind the origin clamps to the origin.
        assert_close(
            r.closest_point_to_point(&v3(-5.0, 0.0, 0.0)),
            v3(0.0, 0.0, 0.0),
            1e-6,
        );
    }

    #[test]
    fn ray_distance_sq_to_point() {
        let r = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        assert!((r.distance_sq_to_point(&v3(5.0, 5.0, 0.0)) - 25.0).abs() < 1e-5);
        assert!((r.distance_to_point(&v3(5.0, 5.0, 0.0)) - 5.0).abs() < 1e-5);
        // Behind the ray: distance to the origin.
        assert!((r.distance_sq_to_point(&v3(-3.0, 4.0, 0.0)) - 25.0).abs() < 1e-5);
        // On the ray.
        assert!((r.distance_sq_to_point(&v3(5.0, 0.0, 0.0)) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn ray_distance_sq_to_segment() {
        // Ray along +x from origin; segment along +y at x=5.
        let r = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        let v0 = v3(5.0, 0.0, 0.0);
        let v1 = v3(5.0, 10.0, 0.0);
        let (d, on_ray, on_seg) = r.distance_sq_to_segment_with_points(&v0, &v1);
        assert!((d - 0.0).abs() < 1e-4);
        assert_close(on_ray, v3(5.0, 0.0, 0.0), 1e-4);
        assert_close(on_seg, v3(5.0, 0.0, 0.0), 1e-4);

        // Skew: ray along +x, segment along +z at (5, 5, *).
        let v2 = v3(5.0, 5.0, 0.0);
        let v3_ = v3(5.0, 5.0, 10.0);
        let (d2, on_ray2, on_seg2) = r.distance_sq_to_segment_with_points(&v2, &v3_);
        assert!((d2 - 25.0).abs() < 1e-4);
        assert_close(on_ray2, v3(5.0, 0.0, 0.0), 1e-4);
        assert_close(on_seg2, v3(5.0, 5.0, 0.0), 1e-4);

        // Simple accessor.
        assert!((r.distance_sq_to_segment(&v0, &v1) - 0.0).abs() < 1e-4);
    }

    #[test]
    fn ray_intersect_sphere() {
        let r = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        let s = Sphere {
            center: v3(0.0, 0.0, 0.0),
            radius: 1.0,
        };
        // Entrance at z = 1.
        assert_close(r.intersect_sphere(&s).unwrap(), v3(0.0, 0.0, 1.0), 1e-5);

        // Origin inside the sphere -> exit point.
        let r2 = Ray::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, -1.0));
        assert_close(r2.intersect_sphere(&s).unwrap(), v3(0.0, 0.0, -1.0), 1e-5);

        // Miss.
        let r3 = Ray::new(v3(5.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert!(r3.intersect_sphere(&s).is_none());

        // Behind the ray.
        let r4 = Ray::new(v3(0.0, 0.0, -5.0), v3(0.0, 0.0, -1.0));
        assert!(r4.intersect_sphere(&s).is_none());

        // Negative radius -> None.
        let s_neg = Sphere {
            center: v3(0.0, 0.0, 0.0),
            radius: -1.0,
        };
        assert!(r.intersect_sphere(&s_neg).is_none());
    }

    #[test]
    fn ray_intersects_sphere() {
        let r = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        let s = Sphere {
            center: v3(0.0, 0.0, 0.0),
            radius: 1.0,
        };
        assert!(r.intersects_sphere(&s));
        let r2 = Ray::new(v3(5.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert!(!r2.intersects_sphere(&s));
        let s_neg = Sphere {
            center: v3(0.0, 0.0, 0.0),
            radius: -1.0,
        };
        assert!(!r.intersects_sphere(&s_neg));
    }

    #[test]
    fn ray_intersect_plane() {
        let plane = Plane::new(v3(0.0, 0.0, 1.0), 0.0); // z = 0
        let r = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert_close(r.intersect_plane(&plane).unwrap(), v3(0.0, 0.0, 0.0), 1e-6);
        assert!(r.intersects_plane(&plane));

        // Parallel plane (ray in xy plane, plane normal z) -> denominator 0.
        let r2 = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        assert!(r2.intersects_plane(&plane));

        // Parallel, not coplanar.
        let r3 = Ray::new(v3(0.0, 0.0, 5.0), v3(1.0, 0.0, 0.0));
        assert!(!r3.intersects_plane(&plane));

        // Pointing away from the plane.
        let r4 = Ray::new(v3(0.0, 0.0, -5.0), v3(0.0, 0.0, -1.0));
        assert!(!r4.intersects_plane(&plane));
    }

    #[test]
    fn ray_distance_to_plane() {
        let plane = Plane::new(v3(0.0, 0.0, 1.0), 0.0); // z = 0
        let r = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert!((r.distance_to_plane(&plane).unwrap() - 5.0).abs() < 1e-6);

        // Coplanar ray -> distance 0.
        let r2 = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        assert_eq!(r2.distance_to_plane(&plane), Some(0.0));

        // Parallel, not coplanar.
        let r3 = Ray::new(v3(0.0, 0.0, 5.0), v3(1.0, 0.0, 0.0));
        assert!(r3.distance_to_plane(&plane).is_none());

        // Pointing away from the plane.
        let r4 = Ray::new(v3(0.0, 0.0, -5.0), v3(0.0, 0.0, -1.0));
        assert!(r4.distance_to_plane(&plane).is_none());
    }

    #[test]
    fn ray_intersect_box() {
        let aabb = Box3 {
            min: v3(-1.0, -1.0, -1.0),
            max: v3(1.0, 1.0, 1.0),
        };

        // Through the box.
        let r = Ray::new(v3(0.0, 0.0, -5.0), v3(0.0, 0.0, 1.0));
        assert_close(r.intersect_box(&aabb).unwrap(), v3(0.0, 0.0, -1.0), 1e-5);
        assert!(r.intersects_box(&aabb));

        // Origin inside the box: tmin < 0, so the slab method returns the exit
        // point (tmax), matching the Three.js quirk `at(tmin >= 0 ? tmin : tmax)`.
        let r2 = Ray::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 1.0));
        assert_close(r2.intersect_box(&aabb).unwrap(), v3(0.0, 0.0, 1.0), 1e-5);

        // Miss.
        let r3 = Ray::new(v3(5.0, 0.0, -5.0), v3(0.0, 0.0, 1.0));
        assert!(r3.intersect_box(&aabb).is_none());
        assert!(!r3.intersects_box(&aabb));

        // Behind the box.
        let r4 = Ray::new(v3(0.0, 0.0, -5.0), v3(0.0, 0.0, -1.0));
        assert!(r4.intersect_box(&aabb).is_none());

        // Negative direction.
        let r5 = Ray::new(v3(0.0, 0.0, 5.0), v3(0.0, 0.0, -1.0));
        assert_close(r5.intersect_box(&aabb).unwrap(), v3(0.0, 0.0, 1.0), 1e-5);
    }

    #[test]
    fn ray_intersect_triangle_backface_culling() {
        let t = tri(); // normal +z
        // Front-face hit: ray from +z going -z.
        let front = Ray::new(v3(0.2, 0.2, 1.0), v3(0.0, 0.0, -1.0));
        let hit = front.intersect_triangle(&t.a, &t.b, &t.c, true);
        assert!(hit.is_some());
        assert_close(hit.unwrap(), v3(0.2, 0.2, 0.0), 1e-5);

        // Back-face hit: ray from -z going +z, culled.
        let back = Ray::new(v3(0.2, 0.2, -1.0), v3(0.0, 0.0, 1.0));
        assert!(back.intersect_triangle(&t.a, &t.b, &t.c, true).is_none());

        // Convenience wrapper.
        assert!(
            front
                .intersect_triangle_backface(&t.a, &t.b, &t.c)
                .is_some()
        );
        assert!(back.intersect_triangle_backface(&t.a, &t.b, &t.c).is_none());
    }

    #[test]
    fn ray_intersect_triangle_double_sided() {
        let t = tri();
        // Back-face hit is accepted when backface culling is off.
        let back = Ray::new(v3(0.2, 0.2, -1.0), v3(0.0, 0.0, 1.0));
        let hit = back.intersect_triangle(&t.a, &t.b, &t.c, false);
        assert!(hit.is_some());
        assert_close(hit.unwrap(), v3(0.2, 0.2, 0.0), 1e-5);

        // Miss (outside the triangle).
        let miss = Ray::new(v3(2.0, 2.0, 1.0), v3(0.0, 0.0, -1.0));
        assert!(miss.intersect_triangle(&t.a, &t.b, &t.c, false).is_none());

        // Zero direction cannot intersect.
        let zero = Ray::new(v3(0.2, 0.2, 1.0), v3(0.0, 0.0, 0.0));
        assert!(zero.intersect_triangle(&t.a, &t.b, &t.c, false).is_none());
    }

    #[test]
    fn ray_intersect_triangle_axis_permutation() {
        // Exercise the +x and +y maximal-axis branches of the Woop algorithm.
        let t = tri();
        // Ray along +x hitting the triangle edge-on should miss (coplanar-ish).
        let rx = Ray::new(v3(-1.0, 0.25, 0.0), v3(1.0, 0.0, 0.0));
        // The triangle lies in z=0; a ray in z=0 is coplanar -> det == 0 -> None.
        assert!(rx.intersect_triangle(&t.a, &t.b, &t.c, false).is_none());

        // Ray along +y from below the triangle plane, offset in z.
        let ry = Ray::new(v3(0.25, -1.0, 0.0), v3(0.0, 1.0, 0.0));
        assert!(ry.intersect_triangle(&t.a, &t.b, &t.c, false).is_none());

        // A genuine +x-maximal hit: triangle in the yz plane.
        let t2 = Triangle::new(v3(0.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
        let r = Ray::new(v3(-1.0, 0.25, 0.25), v3(1.0, 0.0, 0.0));
        let hit = r.intersect_triangle(&t2.a, &t2.b, &t2.c, false);
        assert!(hit.is_some());
        assert_close(hit.unwrap(), v3(0.0, 0.25, 0.25), 1e-4);
    }

    #[test]
    fn ray_apply_matrix4() {
        let translation = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
            ],
        };
        let r = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        let t = r.apply_matrix4(&translation);
        assert_close(t.origin, v3(10.0, 20.0, 30.0), 1e-5);
        assert_close(t.direction, v3(1.0, 0.0, 0.0), 1e-5);

        // Rotation: +90 degrees around z maps +x direction to +y.
        let c = (std::f32::consts::FRAC_PI_2).cos();
        let s = (std::f32::consts::FRAC_PI_2).sin();
        let rotation = Matrix4 {
            elements: [
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let r2 = Ray::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0));
        let t2 = r2.apply_matrix4(&rotation);
        assert_close(t2.direction, v3(0.0, 1.0, 0.0), 1e-5);
    }

    #[test]
    fn ray_set_from_camera_perspective() {
        let (proj, proj_inv) = perspective(0.1, 100.0);
        let world = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let r = Ray::default().set_from_camera(
            &Vector2 { x: 0.0, y: 0.0 },
            true,
            &proj,
            &proj_inv,
            &world,
        );
        assert_close(r.origin, v3(0.0, 0.0, 0.0), 1e-4);
        assert_close(r.direction, v3(0.0, 0.0, -1.0), 1e-4);

        // Translated camera: origin follows the world matrix translation.
        let world_t = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -5.0, 1.0,
            ],
        };
        let r2 = Ray::default().set_from_camera(
            &Vector2 { x: 0.0, y: 0.0 },
            true,
            &proj,
            &proj_inv,
            &world_t,
        );
        assert_close(r2.origin, v3(0.0, 0.0, -5.0), 1e-4);
        assert_close(r2.direction, v3(0.0, 0.0, -1.0), 1e-4);
    }

    #[test]
    fn ray_set_from_camera_orthographic() {
        let (proj, proj_inv) = orthographic(0.1, 100.0);
        let world = Matrix4 {
            elements: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        };
        let r = Ray::default().set_from_camera(
            &Vector2 { x: 0.0, y: 0.0 },
            false,
            &proj,
            &proj_inv,
            &world,
        );
        assert_close(r.origin, v3(0.0, 0.0, 0.0), 1e-4);
        assert_close(r.direction, v3(0.0, 0.0, -1.0), 1e-4);
    }

    #[test]
    fn ray_pod_size() {
        assert_eq!(size_of::<Ray>(), 24);
        assert_eq!(align_of::<Ray>(), 4);
    }
}
