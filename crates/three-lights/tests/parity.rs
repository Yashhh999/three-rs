//! Upstream parity tests for `three-lights` shadow modules.
//!
//! Test names follow `parity_<upstream_file>_<behavior>` as required by
//! CONTRACTS.md. The upstream references are Three.js r188
//! `src/lights/LightShadow.js`, `src/lights/DirectionalLightShadow.js`,
//! `src/lights/PointLightShadow.js`, `src/lights/SpotLightShadow.js`,
//! `src/renderers/common/ShadowMap.js` and the cascade helpers of
//! `examples/jsm/csm/CSMShadowNode.js`.
//!
//! These are *integration* tests: they exercise the public prelude surface
//! across module boundaries (shadow base + concrete shadows + atlas) rather
//! than the per-module unit tests.

use three_lights::prelude::*;
use three_math::{Matrix4, Vector2, Vector3, Vector4};

/// Epsilon for all floating-point comparisons (Three.js uses 1e-6 in places;
/// f32 accumulation needs a little more headroom).
const EPS: f32 = 1e-4;

fn assert_near(a: f32, b: f32) {
    assert!((a - b).abs() <= EPS, "{a} != {b} (eps {EPS})");
}

/// Builds a translation matrix (avoids depending on `make_translation`).
fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
    let mut m = Matrix4::identity();
    m.elements[12] = x;
    m.elements[13] = y;
    m.elements[14] = z;
    m
}

/// Transforms a point by a column-major 4x4 matrix with a perspective divide.
fn transform_point(m: &Matrix4, p: Vector3) -> Vector3 {
    let e = &m.elements;
    let w = e[3] * p.x + e[7] * p.y + e[11] * p.z + e[15];
    Vector3::new(
        (e[0] * p.x + e[4] * p.y + e[8] * p.z + e[12]) / w,
        (e[1] * p.x + e[5] * p.y + e[9] * p.z + e[13]) / w,
        (e[2] * p.x + e[6] * p.y + e[10] * p.z + e[14]) / w,
    )
}

/// Asserts every frustum plane is normalized (Hessian form).
fn assert_normalized_frustum(frustum: &three_math::Frustum) {
    for plane in &frustum.planes {
        let len = (plane.normal.x * plane.normal.x
            + plane.normal.y * plane.normal.y
            + plane.normal.z * plane.normal.z)
            .sqrt();
        assert_near(len, 1.0);
    }
}

// ---------------------------------------------------------------------------
// LightShadow.js
// ---------------------------------------------------------------------------

/// `LightShadow.js` constructor defaults (acceptance:
/// `shadow_bias_normal_bias_defaults`).
#[test]
fn parity_light_shadow_defaults() {
    let shadow = LightShadow::new();
    assert_eq!(shadow.intensity, 1.0);
    assert_eq!(shadow.bias, 0.0);
    assert_eq!(shadow.normal_bias, 0.0);
    assert_eq!(shadow.radius, 1.0);
    assert_eq!(shadow.blur_samples, 8);
    assert_eq!(shadow.map_size, Vector2::new(512.0, 512.0));
    assert_eq!(shadow.map_type, UNSIGNED_BYTE_TYPE);
    assert!(shadow.auto_update);
    assert!(!shadow.needs_update);
    assert_eq!(shadow.viewport_count, 1);
    assert_eq!(shadow.frame_extents, Vector2::new(1.0, 1.0));
    assert_eq!(shadow.viewports, vec![Vector4::new(0.0, 0.0, 1.0, 1.0)]);
    assert_eq!(shadow.matrix, Matrix4::identity());
}

/// `LightShadow.js` `updateMatrices` + `getFrustum` (acceptance:
/// `shadow_update_matrices`, `shadow_get_frustum`).
#[test]
fn parity_light_shadow_update_matrices_and_frustum() {
    let mut shadow = DirectionalLightShadow::new();
    let light_world = translation(0.0, 10.0, 0.0);
    let target_world = translation(0.0, 0.0, 0.0);
    shadow.update_matrices(&light_world, &target_world);

    // The camera eye is at the light position.
    assert_near(shadow.camera.matrix_world.elements[13], 10.0);

    // getFrustum returns the rebuilt, normalized frustum.
    let frustum = shadow.get_frustum();
    assert_eq!(frustum.planes.len(), 6);
    assert_normalized_frustum(frustum);

    // The shadow matrix maps the eye into the [0, 1] atlas range.
    let eye = transform_point(&shadow.matrix, Vector3::new(0.0, 10.0, 0.0));
    assert!((-EPS..=1.0 + EPS).contains(&eye.x));
    assert!((-EPS..=1.0 + EPS).contains(&eye.y));
}

/// `LightShadow.js` `copy` copies exactly the upstream field set.
#[test]
fn parity_light_shadow_copy() {
    let mut source = LightShadow::new();
    source.intensity = 0.25;
    source.bias = -0.0002;
    source.normal_bias = 0.05;
    source.radius = 2.0;
    source.blur_samples = 32;
    source.map_size = Vector2::new(2048.0, 2048.0);
    source.auto_update = false;
    source.needs_update = true;

    let mut target = LightShadow::new();
    target.copy_from(&source);
    assert_eq!(target.intensity, 0.25);
    assert_eq!(target.bias, -0.0002);
    assert_eq!(target.normal_bias, 0.05);
    assert_eq!(target.radius, 2.0);
    assert_eq!(target.blur_samples, 32);
    assert_eq!(target.map_size, Vector2::new(2048.0, 2048.0));
    assert!(!target.auto_update);
    assert!(target.needs_update);
}

// ---------------------------------------------------------------------------
// DirectionalLightShadow.js + CSM
// ---------------------------------------------------------------------------

/// `DirectionalLightShadow.js` constructor: orthographic `-5, 5, 5, -5,
/// 0.5, 500`.
#[test]
fn parity_directional_light_shadow_camera() {
    let shadow = DirectionalLightShadow::new();
    assert!(shadow.is_directional_light_shadow());
    assert_eq!(shadow.camera.left, -5.0);
    assert_eq!(shadow.camera.right, 5.0);
    assert_eq!(shadow.camera.top, 5.0);
    assert_eq!(shadow.camera.bottom, -5.0);
    assert_eq!(shadow.camera.near, 0.5);
    assert_eq!(shadow.camera.far, 500.0);
}

/// CSM uniform split (acceptance: `directional_cascade_split`).
#[test]
fn parity_directional_cascade_split() {
    let shadow = DirectionalLightShadow::new();

    // near = 0 -> [0, far/4, far/2, far*3/4, far].
    let splits = shadow.cascade_splits(0.0, 800.0, CascadeSplitMode::Uniform);
    assert_eq!(splits.len(), 5);
    assert_near(splits[0], 0.0);
    assert_near(splits[1], 200.0);
    assert_near(splits[2], 400.0);
    assert_near(splits[3], 600.0);
    assert_near(splits[4], 800.0);

    // Practical is the average of uniform and logarithmic (lambda = 0.5).
    let uniform = shadow.cascade_splits(1.0, 1000.0, CascadeSplitMode::Uniform);
    let log = shadow.cascade_splits(1.0, 1000.0, CascadeSplitMode::Logarithmic);
    let practical = shadow.cascade_splits(1.0, 1000.0, CascadeSplitMode::Practical);
    for i in 0..5 {
        assert_near(practical[i], f32::midpoint(uniform[i], log[i]));
    }
}

/// The cascade matrices differ per cascade and encode the split depth range.
#[test]
fn parity_directional_cascade_matrices() {
    let atlas = ShadowMap::new(2048, 2048);
    let matrices = atlas.cascade_config(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
    assert_eq!(matrices.len(), CASCADE_COUNT);
    for i in 0..CASCADE_COUNT {
        for j in (i + 1)..CASCADE_COUNT {
            assert_ne!(matrices[i], matrices[j]);
        }
    }
    // The XY bias is 0.5 and the translation is 0.5 (full-frame viewport).
    let m = &matrices[0].elements;
    assert_near(m[0], 0.5);
    assert_near(m[5], 0.5);
    assert_near(m[12], 0.5);
    assert_near(m[13], 0.5);
}

// ---------------------------------------------------------------------------
// PointLightShadow.js
// ---------------------------------------------------------------------------

/// `PointLightShadow.js` constructor: perspective `90, 1, 0.5, 500`.
#[test]
fn parity_point_light_shadow_camera() {
    let shadow = PointLightShadow::new();
    assert!(shadow.is_point_light_shadow());
    assert_eq!(shadow.camera.fov, 90.0);
    assert_eq!(shadow.camera.aspect, 1.0);
    assert_eq!(shadow.camera.near, 0.5);
    assert_eq!(shadow.camera.far, 500.0);
    assert_eq!(shadow.face_count(), 6);
}

/// Point shadows render a six-face cube (acceptance: `point_cube_six_faces`).
#[test]
fn parity_point_cube_six_faces() {
    let mut shadow = PointLightShadow::new();
    let light_world = translation(0.0, 3.0, 0.0);

    let mut first_planes = None;
    for face in 0..CUBE_FACE_COUNT {
        let frustum = shadow.update_face(&light_world, 0.0, face);
        assert_normalized_frustum(frustum);
        if face == 0 {
            first_planes = Some(frustum.planes);
        } else {
            // Every face has a different +X-ish plane orientation.
            assert_ne!(frustum.planes[0].normal, first_planes.unwrap()[0].normal);
        }
    }

    // The shadow matrix is the pure translation by -lightPosition.
    assert_near(shadow.matrix.elements[12], 0.0);
    assert_near(shadow.matrix.elements[13], -3.0);
    assert_near(shadow.matrix.elements[14], 0.0);
}

/// The cube-face tables match the upstream `_cubeDirections` / `_cubeUps`.
#[test]
fn parity_point_cube_tables() {
    assert_eq!(
        CUBE_DIRECTIONS_WEBGL,
        [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, 0.0, -1.0),
        ]
    );
    assert_eq!(
        CUBE_UPS_WEBGL,
        [
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, 0.0, -1.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
        ]
    );
    // WebGPU negates the X faces.
    assert_eq!(CUBE_DIRECTIONS_WEBGPU[0], Vector3::new(-1.0, 0.0, 0.0));
    assert_eq!(CUBE_DIRECTIONS_WEBGPU[1], Vector3::new(1.0, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// SpotLightShadow.js
// ---------------------------------------------------------------------------

/// `SpotLightShadow.js` constructor: perspective `50, 1, 0.5, 500`, focus 1,
/// aspect 1.
#[test]
fn parity_spot_light_shadow_camera() {
    let shadow = SpotLightShadow::new();
    assert!(shadow.is_spot_light_shadow());
    assert_eq!(shadow.camera.fov, 50.0);
    assert_eq!(shadow.camera.aspect, 1.0);
    assert_eq!(shadow.camera.near, 0.5);
    assert_eq!(shadow.camera.far, 500.0);
    assert_eq!(shadow.focus, 1.0);
    assert_eq!(shadow.aspect, 1.0);
}

/// Spot shadow fov = 2 * angle (acceptance: `spot_perspective_frustum`).
#[test]
fn parity_spot_perspective_frustum() {
    let mut shadow = SpotLightShadow::new();
    let light_world = translation(0.0, 10.0, 0.0);
    let target_world = translation(0.0, 0.0, 0.0);

    // angle = PI/3 -> fov = 120 degrees.
    shadow.update_matrices(
        &light_world,
        &target_world,
        std::f32::consts::FRAC_PI_3,
        0.0,
    );
    assert_near(shadow.camera.fov, 120.0);
    assert!(shadow.shadow_camera().is_perspective());
    assert_normalized_frustum(shadow.get_frustum());

    // focus = 0.5 halves the cone.
    shadow.focus = 0.5;
    shadow.update_matrices(
        &light_world,
        &target_world,
        std::f32::consts::FRAC_PI_2,
        0.0,
    );
    assert_near(shadow.camera.fov, 90.0);
}

// ---------------------------------------------------------------------------
// ShadowMap atlas
// ---------------------------------------------------------------------------

/// Atlas slot allocation (acceptance: `shadow_map_allocate_slot`).
#[test]
fn parity_shadow_map_allocate_slot() {
    let mut atlas = ShadowMap::new(2048, 2048);
    let slot = atlas.allocate(ShadowLightType::Directional, 1024);
    assert_eq!(
        (slot.x, slot.y, slot.width, slot.height),
        (0, 0, 1024, 1024)
    );
    assert_eq!(slot.face_count, 1);
    assert!(slot.is_valid());
    assert_eq!(slot.light_type, ShadowLightType::Directional);
}

/// Atlas shelf layout (acceptance: `shadow_map_atlas_layout`).
#[test]
fn parity_shadow_map_atlas_layout() {
    let mut atlas = ShadowMap::new(2048, 2048);
    let a = atlas.allocate(ShadowLightType::Directional, 1024);
    let b = atlas.allocate(ShadowLightType::Directional, 1024);
    let c = atlas.allocate(ShadowLightType::Directional, 1024);
    assert_eq!((a.x, a.y), (0, 0));
    assert_eq!((b.x, b.y), (1024, 0));
    assert_eq!((c.x, c.y), (0, 1024));
    assert_eq!(atlas.len(), 3);
    assert_eq!(atlas.atlas_size(), (2048, 2048));
}

/// Point-light slots span a 3x2 cube-face grid.
#[test]
fn parity_shadow_map_point_grid() {
    let mut atlas = ShadowMap::new(2048, 2048);
    let slot = atlas.allocate(ShadowLightType::Point, 512);
    assert_eq!((slot.width, slot.height), (1536, 1024));
    assert_eq!(slot.face_count, 6);
    assert_eq!(slot.face_rect(0), Some((0, 0, 512, 512)));
    assert_eq!(slot.face_rect(5), Some((1024, 512, 512, 512)));
    assert_eq!(slot.face_rect(6), None);
}

// ---------------------------------------------------------------------------
// prelude
// ---------------------------------------------------------------------------

/// The prelude re-exports the shadow + atlas surface (acceptance:
/// `shadow_map_prelude`).
#[test]
fn parity_shadow_map_prelude() {
    // Everything used below comes from `three_lights::prelude::*`.
    let shadow = DirectionalLightShadow::new();
    assert_eq!(shadow.camera.left, -5.0);

    let mut atlas = ShadowMap::new(2048, 2048);
    let slot: ShadowMapSlot = atlas.allocate(ShadowLightType::Directional, 512);
    assert!(slot.is_valid());

    let mode: CascadeSplitMode = CascadeSplitMode::Uniform;
    let config: CascadeConfig = CascadeConfig::compute(512, 0.5, 500.0, mode);
    assert_eq!(config.splits.len(), CASCADE_COUNT + 1);

    let base = LightShadow::new();
    assert_eq!(base.intensity, 1.0);

    let camera = ShadowCamera::Orthographic(shadow.camera);
    assert!(camera.is_orthographic());
}
