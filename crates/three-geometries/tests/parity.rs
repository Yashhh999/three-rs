//! Integration parity tests for the shape / extrude / helper geometries.
//!
//! Every test is named `parity_<upstream_file>_<behavior>` and exercises the
//! public API against hard-coded values derived from the Three.js r188
//! JavaScript source. These tests only use the crate's public surface, so they
//! also verify that the frozen re-exports (`lib.rs`) are complete.

#![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better than `assert_eq!(x.len(), 0)`.

use three_geometries::{
    Attribute, BufferGeometry, CatmullRomCurve3, CatmullRomCurveType, CubicBezierCurve3, Curve,
    Earcut, EdgesGeometry, EdgesGeometryParameters, ExtrudeGeometry, ExtrudeGeometryOptions,
    ExtrudeGeometryParameters, LineCurve, Path, Shape, ShapeGeometry, ShapeGeometryParameters,
    ShapeUtils, WireframeGeometry, WireframeGeometryParameters,
};
use three_math::{Vector2, Vector3};

const EPSILON: f32 = 1e-4;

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

fn position_list(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
    match geometry.get_attribute("position") {
        Some(Attribute::F32(attribute)) => attribute
            .array
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect(),
        Some(Attribute::V3(attribute)) => attribute.array.clone(),
        other => panic!("expected position attribute, got {other:?}"),
    }
}

fn indices(geometry: &BufferGeometry) -> Vec<u32> {
    match geometry.index() {
        Some(three_geometries::IndexArray::U16(array)) => {
            array.array.iter().map(|&index| u32::from(index)).collect()
        }
        Some(three_geometries::IndexArray::U32(array)) => array.array.clone(),
        None => Vec::new(),
    }
}

fn square_shape() -> Shape {
    Shape::from_points(&[
        Vector2::new(0.0, 0.0),
        Vector2::new(10.0, 0.0),
        Vector2::new(10.0, 10.0),
        Vector2::new(0.0, 10.0),
    ])
}

// ---------------------------------------------------------------------------
//  Shape.js
// ---------------------------------------------------------------------------

#[test]
fn parity_shape_move_to_line_to_quadratic_bezier() {
    let mut shape = Shape::new();
    shape.move_to(0.0, 0.0);
    shape.line_to(10.0, 0.0);
    shape.quadratic_curve_to(10.0, 10.0, 0.0, 10.0);

    assert_eq!(shape.curves.len(), 2);
    assert_eq!(shape.current_point, Vector2::new(0.0, 10.0));

    let points = shape.get_points(4);
    assert_eq!(points.len(), 6);
    assert_vec2(points[0], Vector2::new(0.0, 0.0), "first point");
    assert_vec2(points[1], Vector2::new(10.0, 0.0), "line end");
    assert_vec2(points[5], Vector2::new(0.0, 10.0), "bezier end");
}

#[test]
fn parity_shape_holes() {
    let mut shape = square_shape();
    let hole = Path::from_points(&[
        Vector2::new(2.0, 2.0),
        Vector2::new(8.0, 2.0),
        Vector2::new(8.0, 8.0),
        Vector2::new(2.0, 8.0),
    ]);
    shape.holes.push(hole);

    let points = shape.extract_points(1);
    // `set_from_points` builds N-1 line curves; `auto_close` is false (upstream
    // default), so a 4-corner contour samples to 4 points, not 5.
    assert_eq!(points.shape.len(), 4);
    assert_eq!(points.holes.len(), 1);
    assert_eq!(points.holes[0].len(), 4);
    assert!(!shape.uuid.is_empty());
}

// ---------------------------------------------------------------------------
//  Path.js
// ---------------------------------------------------------------------------

#[test]
fn parity_path_get_points() {
    let path = Path::from_points(&[
        Vector2::new(0.0, 0.0),
        Vector2::new(1.0, 0.0),
        Vector2::new(1.0, 1.0),
    ]);
    let points = path.get_points(2);
    // 2 line curves, resolution 1 each, consecutive duplicates removed.
    assert_eq!(points.len(), 3);
    assert_vec2(points[0], Vector2::new(0.0, 0.0), "p0");
    assert_vec2(points[1], Vector2::new(1.0, 0.0), "p1");
    assert_vec2(points[2], Vector2::new(1.0, 1.0), "p2");
}

#[test]
fn parity_path_absarc() {
    let mut path = Path::new();
    path.absarc(0.0, 0.0, 1.0, 0.0, std::f32::consts::PI * 2.0, false);
    let points = path.get_points(4);
    // `CurvePath::get_points` uses `divisions * 2` resolution for EllipseCurve
    // (upstream parity), so 4 divisions -> 8 segments -> 9 samples.
    assert_eq!(points.len(), 9);
    assert_vec2(points[0], Vector2::new(1.0, 0.0), "arc start");
    assert_vec2(points[4], Vector2::new(-1.0, 0.0), "arc half");
}

// ---------------------------------------------------------------------------
//  Curve.js
// ---------------------------------------------------------------------------

#[test]
fn parity_curve_get_point_get_points() {
    let curve = Curve::from(LineCurve::new(
        Vector2::new(0.0, 0.0),
        Vector2::new(4.0, 0.0),
    ));
    assert_eq!(
        curve.get_point(0.5),
        three_geometries::CurvePoint::V2(Vector2::new(2.0, 0.0))
    );
    let points = curve.get_points(4);
    assert_eq!(points.len(), 5);
    assert_eq!(
        points[0],
        three_geometries::CurvePoint::V2(Vector2::new(0.0, 0.0))
    );
    assert_eq!(
        points[4],
        three_geometries::CurvePoint::V2(Vector2::new(4.0, 0.0))
    );
}

#[test]
fn parity_curve_get_length_and_tangent() {
    let curve = Curve::from(LineCurve::new(
        Vector2::new(0.0, 0.0),
        Vector2::new(3.0, 4.0),
    ));
    assert_close(curve.get_length(), 5.0, "3-4-5 line");
    let tangent = curve.get_tangent(0.5).to_vector2();
    assert_vec2(tangent, Vector2::new(0.6, 0.8), "line tangent");
}

// ---------------------------------------------------------------------------
//  CatmullRomCurve3.js
// ---------------------------------------------------------------------------

#[test]
fn parity_catmull_rom_curve3() {
    let curve = CatmullRomCurve3::new(vec![
        Vector3::new(-10.0, 0.0, 10.0),
        Vector3::new(-5.0, 5.0, 5.0),
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(5.0, -5.0, 5.0),
        Vector3::new(10.0, 0.0, 10.0),
    ]);
    assert_vec3(curve.get_point(0.0), Vector3::new(-10.0, 0.0, 10.0), "t=0");
    assert_vec3(curve.get_point(1.0), Vector3::new(10.0, 0.0, 10.0), "t=1");

    // Collinear points: the centripetal Catmull-Rom passes through (1.5, 0, 0).
    let collinear = CatmullRomCurve3::new(vec![
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(2.0, 0.0, 0.0),
        Vector3::new(3.0, 0.0, 0.0),
    ]);
    assert_vec3(
        collinear.get_point(0.5),
        Vector3::new(1.5, 0.0, 0.0),
        "midpoint",
    );

    // Closed curves wrap around.
    let closed = CatmullRomCurve3::with_options(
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
    assert_vec3(
        closed.get_point(1.0),
        Vector3::new(1.0, 0.0, 0.0),
        "closed t=1",
    );
}

// ---------------------------------------------------------------------------
//  CubicBezierCurve3.js
// ---------------------------------------------------------------------------

#[test]
fn parity_cubic_bezier_curve3() {
    let curve = CubicBezierCurve3::new(
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(10.0, 20.0, 30.0),
    );
    assert_vec3(curve.get_point(0.0), Vector3::new(0.0, 0.0, 0.0), "t=0");
    assert_vec3(curve.get_point(1.0), Vector3::new(10.0, 20.0, 30.0), "t=1");
    // B(0.5) = 0.125 * p3 when p0 = p1 = p2 = 0.
    assert_vec3(curve.get_point(0.5), Vector3::new(1.25, 2.5, 3.75), "t=0.5");
}

// ---------------------------------------------------------------------------
//  ShapeGeometry.js
// ---------------------------------------------------------------------------

#[test]
fn parity_shape_geometry_triangulate() {
    let geometry = ShapeGeometry::from_shape(square_shape(), 12);
    assert_eq!(geometry.vertex_count(), 4);
    assert_eq!(geometry.index_count(), 6);

    // The two triangles must cover the square exactly.
    let positions = position_list(&geometry);
    let index = indices(&geometry);
    let mut area = 0.0;
    for triangle in index.chunks_exact(3) {
        let a = positions[triangle[0] as usize];
        let b = positions[triangle[1] as usize];
        let c = positions[triangle[2] as usize];
        area += ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5;
    }
    assert_close(area, 100.0, "triangulated area");
}

#[test]
fn parity_shape_geometry_parameters() {
    let parameters = ShapeGeometryParameters::new();
    assert_eq!(parameters.shapes.len(), 1);
    assert_eq!(parameters.curve_segments, 12);

    let geometry = ShapeGeometry::new(parameters);
    assert_eq!(geometry.geometry.groups.len(), 1);
}

// ---------------------------------------------------------------------------
//  ExtrudeGeometry.js
// ---------------------------------------------------------------------------

#[test]
fn parity_extrude_geometry_depth_bevel() {
    // No bevel: z spans 0..depth.
    let options = ExtrudeGeometryOptions {
        bevel_enabled: false,
        steps: 1,
        depth: 5.0,
        ..ExtrudeGeometryOptions::new()
    };
    let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
    let positions = position_list(&geometry);
    let z_min = positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let z_max = positions
        .iter()
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    assert_close(z_min, 0.0, "z min");
    assert_close(z_max, 5.0, "z max");
    assert_eq!(geometry.groups.len(), 2);

    // Bevel: z spans -bevelThickness..depth + bevelThickness and the contour
    // is contracted by bevelSize.
    let options = ExtrudeGeometryOptions {
        bevel_enabled: true,
        bevel_thickness: 1.0,
        bevel_size: 1.0,
        bevel_offset: 0.0,
        bevel_segments: 2,
        steps: 1,
        depth: 5.0,
        ..ExtrudeGeometryOptions::new()
    };
    let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
    let positions = position_list(&geometry);
    let z_min = positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let z_max = positions
        .iter()
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    let x_min = positions.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let x_max = positions
        .iter()
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert_close(z_min, -1.0, "bevel z min");
    assert_close(z_max, 6.0, "bevel z max");
    assert_close(x_min, -1.0, "bevel x min");
    assert_close(x_max, 11.0, "bevel x max");
}

#[test]
fn parity_extrude_geometry_parameters() {
    let parameters = ExtrudeGeometryParameters::new();
    assert_eq!(parameters.shapes.len(), 1);
    assert_eq!(parameters.options.curve_segments, 12);
    assert_eq!(parameters.options.steps, 1);
    assert_eq!(parameters.options.depth, 1.0);
    assert!(parameters.options.bevel_enabled);
}

// ---------------------------------------------------------------------------
//  EdgesGeometry.js
// ---------------------------------------------------------------------------

#[test]
fn parity_edges_geometry_threshold_angle() {
    use three_geometries::{BoxGeometry, BoxGeometryParameters};

    let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
    let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 1.0);
    // A box has 12 feature edges (all face angles are 90 degrees).
    assert_eq!(position_list(&edges).len(), 24);

    // A threshold above 90 degrees drops every box edge.
    let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
    let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 100.0);
    assert!(position_list(&edges).is_empty());
}

#[test]
fn parity_edges_geometry_parameters() {
    let parameters = EdgesGeometryParameters::new();
    assert_eq!(parameters.threshold_angle, 1.0);
}

// ---------------------------------------------------------------------------
//  WireframeGeometry.js
// ---------------------------------------------------------------------------

#[test]
fn parity_wireframe_geometry() {
    use three_geometries::{BoxGeometry, BoxGeometryParameters};

    let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
    let wireframe = WireframeGeometry::from_geometry(box_geometry.into_buffer_geometry());
    // A box has 12 box edges + 6 coplanar face diagonals = 18 unique edges
    // (WireframeGeometry does not threshold by angle).
    assert_eq!(position_list(&wireframe).len(), 36);

    let parameters = WireframeGeometryParameters::new();
    assert_eq!(parameters.geometry.vertex_count(), 0);
}

// ---------------------------------------------------------------------------
//  Earcut.js
// ---------------------------------------------------------------------------

#[test]
fn parity_earcut_triangulate_polygon() {
    // Square.
    let data = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0];
    let triangles = Earcut::triangulate(&data, &[]);
    assert_eq!(triangles.len(), 6);
    assert_close(
        Earcut::deviation(&data, &[], 2, &triangles),
        0.0,
        "square deviation",
    );

    // Square with a hole.
    let data = [
        0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0, //
        2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0, //
    ];
    let hole_indices = [4u32];
    let triangles = Earcut::triangulate(&data, &hole_indices);
    assert!(!triangles.is_empty());
    assert_close(
        Earcut::deviation(&data, &hole_indices, 2, &triangles),
        0.0,
        "hole deviation",
    );
}

// ---------------------------------------------------------------------------
//  ShapeUtils.js
// ---------------------------------------------------------------------------

#[test]
fn parity_shape_utils_is_clock_wise() {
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
    assert_close(ShapeUtils::area(&ccw), 1.0, "signed area");
}

// ---------------------------------------------------------------------------
//  prelude.rs
// ---------------------------------------------------------------------------

#[test]
fn parity_prelude_reexports() {
    // Every item below must be reachable through `three_geometries::prelude::*`.
    use three_geometries::prelude::*;

    let shape = Shape::from_points(&[
        Vector2::new(0.0, 0.0),
        Vector2::new(1.0, 0.0),
        Vector2::new(0.0, 1.0),
    ]);
    let geometry = ShapeGeometry::from_shape(shape, 12);
    assert_eq!(geometry.vertex_count(), 3);

    let _: Option<BufferGeometry> = None;
    let _: ExtrudeGeometryOptions = ExtrudeGeometryOptions::new();
    let _: EdgesGeometryParameters = EdgesGeometryParameters::new();
    let _: WireframeGeometryParameters = WireframeGeometryParameters::new();
    let _: ShapeGeometryParameters = ShapeGeometryParameters::new();
    let _: ExtrudeGeometryParameters = ExtrudeGeometryParameters::new();
    let _: Curve = Curve::default();
    let _: Path = Path::new();
    let _: LineCurve = LineCurve::default();
    let _: CatmullRomCurve3 = CatmullRomCurve3::default();
    let _: CubicBezierCurve3 = CubicBezierCurve3::default();
    let _: Earcut = Earcut;
    let _: ShapeUtils = ShapeUtils;
    let _: Attribute = Attribute::f32(vec![], 3);
}
