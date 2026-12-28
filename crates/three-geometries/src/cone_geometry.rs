//! `ConeGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/ConeGeometry.js`.
//!
//! A cone is a [`CylinderGeometry`] with `radiusTop = 0`. Upstream
//! `ConeGeometry extends CylinderGeometry` and calls
//! `super(0, radius, height, radialSegments, heightSegments, openEnded,
//! thetaStart, thetaLength)`; this port does the same by delegating to
//! [`CylinderGeometry::new`] and keeping the cone-shaped `parameters` object.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::cylinder_geometry::{CylinderGeometry, CylinderGeometryParameters};

/// Parameters for [`ConeGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ radius, height, radialSegments, heightSegments, openEnded, thetaStart,
/// thetaLength }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`ConeGeometryParameters::new`] for the
/// upstream Three.js defaults (`1, 1, 32, 1, false, 0, 2Ï€`).
#[derive(Default, Clone, Debug)]
pub struct ConeGeometryParameters {
    /// Radius of the cone base.
    pub radius: f32,
    /// Height of the cone.
    pub height: f32,
    /// Number of segmented faces around the circumference of the cone.
    pub radial_segments: u32,
    /// Number of rows of faces along the height of the cone.
    pub height_segments: u32,
    /// Whether the base of the cone is open or capped.
    pub open_ended: bool,
    /// Start angle for first segment, in radians.
    pub theta_start: f32,
    /// The central angle, often called theta, of the circular sector, in
    /// radians. The default value results in a complete cone.
    pub theta_length: f32,
}

impl ConeGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            radius: 1.0,
            height: 1.0,
            radial_segments: 32,
            height_segments: 1,
            open_ended: false,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        }
    }
}

/// A cone geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`ConeGeometry::new`].
pub struct ConeGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: ConeGeometryParameters,
}

impl ConeGeometry {
    /// Constructs a new cone geometry from `parameters`.
    ///
    /// The cone is exactly a [`CylinderGeometry`] with `radius_top = 0` and
    /// `radius_bottom = radius`; the generated buffers are identical.
    pub fn new(parameters: ConeGeometryParameters) -> Self {
        let cylinder_parameters = CylinderGeometryParameters {
            radius_top: 0.0,
            radius_bottom: parameters.radius,
            height: parameters.height,
            radial_segments: parameters.radial_segments,
            height_segments: parameters.height_segments,
            open_ended: parameters.open_ended,
            theta_start: parameters.theta_start,
            theta_length: parameters.theta_length,
        };

        let cylinder = CylinderGeometry::new(cylinder_parameters);
        let geometry = cylinder.geometry;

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

impl Deref for ConeGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for ConeGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for ConeGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for ConeGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box_geometry::prim_test_support::{groups, indices, normals, positions, uvs};

    /// Returns the cylinder parameters that produce the same buffers as `cone`.
    fn equivalent_cylinder_parameters(
        parameters: &ConeGeometryParameters,
    ) -> CylinderGeometryParameters {
        CylinderGeometryParameters {
            radius_top: 0.0,
            radius_bottom: parameters.radius,
            height: parameters.height,
            radial_segments: parameters.radial_segments,
            height_segments: parameters.height_segments,
            open_ended: parameters.open_ended,
            theta_start: parameters.theta_start,
            theta_length: parameters.theta_length,
        }
    }

    const EPSILON: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32, message: &str) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "{message}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn cone_geometry_is_cylinder() {
        let parameters = ConeGeometryParameters::new();
        let cone = ConeGeometry::new(parameters.clone());
        let cylinder = CylinderGeometry::new(equivalent_cylinder_parameters(&parameters));

        assert_eq!(positions(&cone), positions(&cylinder));
        assert_eq!(normals(&cone), normals(&cylinder));
        assert_eq!(uvs(&cone), uvs(&cylinder));
        assert_eq!(indices(&cone), indices(&cylinder));
        assert_eq!(groups(&cone), groups(&cylinder));
    }

    #[test]
    fn cone_geometry_vertex_counts() {
        let geometry = ConeGeometry::new(ConeGeometryParameters::new());
        // torso (32 + 1) * (1 + 1) = 66, bottom cap 32 + 33 = 65, no top cap.
        assert_eq!(positions(&geometry).len(), 131);
        assert_eq!(normals(&geometry).len(), 131);
        assert_eq!(uvs(&geometry).len(), 131);
        // torso 32 * 3 = 96 (top row skipped), bottom cap 32 * 3 = 96.
        assert_eq!(indices(&geometry).len(), 192);
        assert_eq!(groups(&geometry), vec![(0, 96, 0), (96, 96, 2)]);
    }

    #[test]
    fn cone_geometry_open_ended() {
        let geometry = ConeGeometry::new(ConeGeometryParameters {
            open_ended: true,
            ..ConeGeometryParameters::new()
        });
        assert_eq!(groups(&geometry).len(), 1);
        assert_eq!(positions(&geometry).len(), 66);
        assert_eq!(indices(&geometry).len(), 96);
    }

    #[test]
    fn cone_geometry_apex_and_base() {
        let geometry = ConeGeometry::new(ConeGeometryParameters::new());
        let p = positions(&geometry);

        // Apex is the first torso vertex (v = 0, radius = 0).
        assert_close(p[0][0], 0.0, "apex x");
        assert_close(p[0][1], 0.5, "apex y");
        assert_close(p[0][2], 0.0, "apex z");

        // Base circle is the bottom torso row plus the cap ring.
        let base = p[33];
        assert_close(
            (base[0] * base[0] + base[2] * base[2]).sqrt(),
            1.0,
            "base radius",
        );
        assert_close(base[1], -0.5, "base y");
    }

    #[test]
    fn cone_geometry_parameters_default() {
        let default = ConeGeometryParameters::default();
        assert_eq!(default.radius, 0.0);
        assert_eq!(default.height, 0.0);
        assert_eq!(default.radial_segments, 0);
        assert_eq!(default.height_segments, 0);
        assert!(!default.open_ended);
        assert_eq!(default.theta_start, 0.0);
        assert_eq!(default.theta_length, 0.0);

        let upstream = ConeGeometryParameters::new();
        assert_eq!(upstream.radius, 1.0);
        assert_eq!(upstream.height, 1.0);
        assert_eq!(upstream.radial_segments, 32);
        assert_eq!(upstream.height_segments, 1);
        assert!(!upstream.open_ended);
        assert_eq!(upstream.theta_start, 0.0);
        assert_close(upstream.theta_length, PI * 2.0, "theta_length");
    }

    #[test]
    fn cone_geometry_bounding_sphere() {
        let mut geometry = ConeGeometry::new(ConeGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.118_034, "unit cone bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }

    #[test]
    fn cone_geometry_deref_exposes_buffer_geometry() {
        let geometry = ConeGeometry::new(ConeGeometryParameters::new());
        // `Deref<Target = BufferGeometry>` exposes both methods and fields.
        assert!(geometry.get_attribute("position").is_some());
        assert!(geometry.index().is_some());
        assert_eq!(geometry.parameters.radius, 1.0);
        assert_eq!(positions(&geometry).len(), 131);
        assert_eq!(indices(&geometry).len(), 192);
    }
}
