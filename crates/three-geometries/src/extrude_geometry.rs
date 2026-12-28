//! `ExtrudeGeometry` — 1:1 Rust port of Three.js r188
//! `src/geometries/ExtrudeGeometry.js`.
//!
//! Extrudes a 2D [`Shape`] (with optional holes) along the Z axis, with
//! optional bevels. The port is operation-for-operation faithful, including:
//!
//! * the `getBevelVec` line-intersection bevel vector computation,
//! * the `mergeOverlappingPoints` threshold de-duplication,
//! * the winding-order normalisation of the contour and holes,
//! * the `WorldUVGenerator` top / side-wall UV rules,
//! * the two material groups per shape (lid = 0, sides = 1),
//! * extrusion along an arbitrary 3D [`Curve`] path (`extrudePath`), which
//!   disables bevels and uses the Frenet frames of the path.
//!
//! The bevel uses `bevelThickness` / `bevelSize` / `bevelOffset` exactly like
//! the upstream: the front and back lids are contracted by
//! `bevelSize * sin(t * PI / 2) + bevelOffset` and displaced by
//! `bevelThickness * cos(t * PI / 2)`.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::too_many_arguments)]

use std::f32::consts::FRAC_PI_2;
use std::fmt::Debug;
use std::ops::{Deref, DerefMut};

use three_math::{Vector2, Vector3};

use crate::shape::{Curve, FrenetFrames, Shape, ShapeUtils};
use crate::{Attribute, BufferAttribute, BufferGeometry};

/// Generates the UV coordinates of an extruded geometry.
///
/// Port of the `UVGenerator` option object of `ExtrudeGeometry.js`. A custom
/// generator receives the geometry under construction (which has no attributes
/// yet, exactly like the JavaScript `scope` at that point) and the flat
/// `placeholder` vertex buffer, and returns the UVs of one triangle / quad.
///
/// The trait is object-safe; [`UVGenerator::clone_box`] plus the manual
/// [`Clone`] / [`Debug`] impls on `Box<dyn UVGenerator>` make
/// [`ExtrudeGeometryOptions`] clonable and debuggable.
pub trait UVGenerator {
    /// Returns a heap-cloned trait object (used by `Box<dyn UVGenerator>`).
    fn clone_box(&self) -> Box<dyn UVGenerator>;

    /// Generates the UVs of a top (lid) triangle.
    ///
    /// Port of `UVGenerator.generateTopUV(geometry, vertices, indexA, indexB, indexC)`.
    fn generate_top_uv(
        &self,
        geometry: &BufferGeometry,
        vertices: &[[f32; 3]],
        index_a: u32,
        index_b: u32,
        index_c: u32,
    ) -> [Vector2; 3];

    /// Generates the UVs of a side-wall quad.
    ///
    /// Port of `UVGenerator.generateSideWallUV(geometry, vertices, indexA, indexB, indexC, indexD)`.
    fn generate_side_wall_uv(
        &self,
        geometry: &BufferGeometry,
        vertices: &[[f32; 3]],
        index_a: u32,
        index_b: u32,
        index_c: u32,
        index_d: u32,
    ) -> [Vector2; 4];
}

impl Clone for Box<dyn UVGenerator> {
    fn clone(&self) -> Box<dyn UVGenerator> {
        self.clone_box()
    }
}

impl Debug for Box<dyn UVGenerator> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UVGenerator").finish_non_exhaustive()
    }
}

/// The default world-space UV generator.
///
/// Port of the `WorldUVGenerator` constant of `ExtrudeGeometry.js`.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorldUVGenerator;

impl UVGenerator for WorldUVGenerator {
    fn clone_box(&self) -> Box<dyn UVGenerator> {
        Box::new(*self)
    }

    fn generate_top_uv(
        &self,
        _geometry: &BufferGeometry,
        vertices: &[[f32; 3]],
        index_a: u32,
        index_b: u32,
        index_c: u32,
    ) -> [Vector2; 3] {
        let a = vertices[index_a as usize];
        let b = vertices[index_b as usize];
        let c = vertices[index_c as usize];
        [
            Vector2::new(a[0], a[1]),
            Vector2::new(b[0], b[1]),
            Vector2::new(c[0], c[1]),
        ]
    }

    fn generate_side_wall_uv(
        &self,
        _geometry: &BufferGeometry,
        vertices: &[[f32; 3]],
        index_a: u32,
        index_b: u32,
        index_c: u32,
        index_d: u32,
    ) -> [Vector2; 4] {
        let a = vertices[index_a as usize];
        let b = vertices[index_b as usize];
        let c = vertices[index_c as usize];
        let d = vertices[index_d as usize];

        if (a[1] - b[1]).abs() < (a[0] - b[0]).abs() {
            [
                Vector2::new(a[0], 1.0 - a[2]),
                Vector2::new(b[0], 1.0 - b[2]),
                Vector2::new(c[0], 1.0 - c[2]),
                Vector2::new(d[0], 1.0 - d[2]),
            ]
        } else {
            [
                Vector2::new(a[1], 1.0 - a[2]),
                Vector2::new(b[1], 1.0 - b[2]),
                Vector2::new(c[1], 1.0 - c[2]),
                Vector2::new(d[1], 1.0 - d[2]),
            ]
        }
    }
}

/// The extrude settings. Port of the `ExtrudeGeometry~Options` typedef.
///
/// **Note:** [`Default`] is derived and therefore yields zero / `false` /
/// `None` values, as required by the frozen contract. Use
/// [`ExtrudeGeometryOptions::new`] for the upstream Three.js defaults.
#[derive(Default, Clone, Debug)]
pub struct ExtrudeGeometryOptions {
    /// Number of points on the curves. Upstream default `12`.
    pub curve_segments: u32,
    /// Number of points used for subdividing segments along the depth of the
    /// extruded spline. Upstream default `1`.
    pub steps: u32,
    /// Depth to extrude the shape. Upstream default `1`.
    pub depth: f32,
    /// Whether to bevel the shape. Upstream default `true`.
    pub bevel_enabled: bool,
    /// How far the bevel extends along the extrusion axis, below `z = 0` and
    /// beyond `depth`. Upstream default `0.2`.
    pub bevel_thickness: f32,
    /// Distance from the shape outline that the bevel extends. Upstream
    /// default `bevelThickness - 0.1`.
    pub bevel_size: f32,
    /// Distance from the shape outline that the bevel starts. Upstream
    /// default `0`.
    pub bevel_offset: f32,
    /// Number of bevel layers. Upstream default `3`.
    pub bevel_segments: u32,
    /// A 3D spline path along which the shape should be extruded. Bevels are
    /// not supported for path extrusion.
    pub extrude_path: Option<Curve>,
    /// A custom UV generator. Defaults to [`WorldUVGenerator`].
    pub uv_generator: Option<Box<dyn UVGenerator>>,
}

impl ExtrudeGeometryOptions {
    /// Returns the upstream Three.js defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            curve_segments: 12,
            steps: 1,
            depth: 1.0,
            bevel_enabled: true,
            bevel_thickness: 0.2,
            bevel_size: 0.1,
            bevel_offset: 0.0,
            bevel_segments: 3,
            extrude_path: None,
            uv_generator: None,
        }
    }
}

/// Parameters for [`ExtrudeGeometry`].
///
/// Field names match the upstream JavaScript object `{ shapes, options }`.
///
/// **Note:** [`Default`] is derived and therefore yields an empty shape list
/// and zeroed options, as required by the frozen contract. Use
/// [`ExtrudeGeometryParameters::new`] for the upstream Three.js defaults.
#[derive(Default, Clone, Debug)]
pub struct ExtrudeGeometryParameters {
    /// A shape or an array of shapes.
    pub shapes: Vec<Shape>,
    /// The extrude settings.
    pub options: ExtrudeGeometryOptions,
}

impl ExtrudeGeometryParameters {
    /// Returns the upstream Three.js defaults (a unit square, default
    /// extrude settings).
    #[must_use]
    pub fn new() -> Self {
        Self {
            shapes: vec![Shape::from_points(&[
                Vector2::new(0.5, 0.5),
                Vector2::new(-0.5, 0.5),
                Vector2::new(-0.5, -0.5),
                Vector2::new(0.5, -0.5),
            ])],
            options: ExtrudeGeometryOptions::new(),
        }
    }
}

/// Creates extruded geometry from a path shape.
///
/// Port of `src/geometries/ExtrudeGeometry.js`. Wraps a [`BufferGeometry`] and
/// exposes it through [`Deref`].
pub struct ExtrudeGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: ExtrudeGeometryParameters,
}

impl ExtrudeGeometry {
    /// Constructs a new extrude geometry from `parameters`.
    pub fn new(parameters: ExtrudeGeometryParameters) -> Self {
        let geometry = build_extrude_geometry(&parameters);
        Self { geometry, parameters }
    }

    /// Constructs a new extrude geometry from a single shape.
    #[must_use]
    pub fn from_shape(shape: Shape, options: ExtrudeGeometryOptions) -> Self {
        let parameters = ExtrudeGeometryParameters {
            shapes: vec![shape],
            options,
        };
        Self::new(parameters)
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for ExtrudeGeometry {
    /// The upstream default: a unit square extruded with the default settings.
    fn default() -> Self {
        Self::new(ExtrudeGeometryParameters::new())
    }
}

impl Deref for ExtrudeGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for ExtrudeGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for ExtrudeGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for ExtrudeGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Builds the [`BufferGeometry`] for an [`ExtrudeGeometry`].
fn build_extrude_geometry(parameters: &ExtrudeGeometryParameters) -> BufferGeometry {
    let mut extruder = ShapeExtruder::default();
    for shape in &parameters.shapes {
        extruder.add_shape(shape, &parameters.options);
    }
    extruder.finish()
}

/// Merges index-adjacent points that are within a threshold distance of each
/// other. Array is modified in-place.
///
/// Port of the inner `mergeOverlappingPoints` of `ExtrudeGeometry.js`. The
/// threshold distance is empirical, and scaled based on the magnitude of point
/// coordinates.
fn merge_overlapping_points(points: &mut Vec<Vector2>) {
    const THRESHOLD: f32 = 1e-10;
    let threshold_sq = THRESHOLD * THRESHOLD;
    if points.is_empty() {
        return;
    }
    let mut prev_pos = points[0];
    let mut i: usize = 1;
    while i <= points.len() {
        let current_index = i % points.len();
        let current_pos = points[current_index];
        let dx = current_pos.x - prev_pos.x;
        let dy = current_pos.y - prev_pos.y;
        let dist_sq = dx * dx + dy * dy;

        let scaling_factor_sqrt = current_pos
            .x
            .abs()
            .max(current_pos.y.abs())
            .max(prev_pos.x.abs())
            .max(prev_pos.y.abs());
        let threshold_sq_scaled = threshold_sq * scaling_factor_sqrt * scaling_factor_sqrt;
        if dist_sq <= threshold_sq_scaled {
            points.remove(current_index);
            // JavaScript does `i --; continue;` inside a `for` loop whose
            // increment cancels the decrement, so `i` is unchanged here.
            continue;
        }

        prev_pos = current_pos;
        i += 1;
    }
}

/// Computes for `in_pt` the corresponding point on a new contour shifted by 1
/// unit to the left.
///
/// Port of the inner `getBevelVec` of `ExtrudeGeometry.js`.
fn get_bevel_vec(in_pt: Vector2, in_prev: Vector2, in_next: Vector2) -> Vector2 {
    // good reading for geometry algorithms (here: line-line intersection)
    // http://geomalgorithms.com/a05-_intersect-1.html
    let v_prev_x = in_pt.x - in_prev.x;
    let v_prev_y = in_pt.y - in_prev.y;
    let v_next_x = in_next.x - in_pt.x;
    let v_next_y = in_next.y - in_pt.y;

    let v_prev_lensq = v_prev_x * v_prev_x + v_prev_y * v_prev_y;

    // check for collinear edges
    let collinear0 = v_prev_x * v_next_y - v_prev_y * v_next_x;

    let v_trans_x;
    let v_trans_y;
    let shrink_by;

    if collinear0.abs() > f32::EPSILON {
        // not collinear
        // length of vectors for normalizing
        let v_prev_len = v_prev_lensq.sqrt();
        let v_next_len = (v_next_x * v_next_x + v_next_y * v_next_y).sqrt();

        // shift adjacent points by unit vectors to the left
        let pt_prev_shift_x = in_prev.x - v_prev_y / v_prev_len;
        let pt_prev_shift_y = in_prev.y + v_prev_x / v_prev_len;

        let pt_next_shift_x = in_next.x - v_next_y / v_next_len;
        let pt_next_shift_y = in_next.y + v_next_x / v_next_len;

        // scaling factor for v_prev to intersection point
        let sf = ((pt_next_shift_x - pt_prev_shift_x) * v_next_y
            - (pt_next_shift_y - pt_prev_shift_y) * v_next_x)
            / (v_prev_x * v_next_y - v_prev_y * v_next_x);

        // vector from inPt to intersection point
        v_trans_x = pt_prev_shift_x + v_prev_x * sf - in_pt.x;
        v_trans_y = pt_prev_shift_y + v_prev_y * sf - in_pt.y;

        // Don't normalize!, otherwise sharp corners become ugly
        // but prevent crazy spikes
        let v_trans_lensq = v_trans_x * v_trans_x + v_trans_y * v_trans_y;
        if v_trans_lensq <= 2.0 {
            return Vector2::new(v_trans_x, v_trans_y);
        }
        shrink_by = (v_trans_lensq / 2.0).sqrt();
    } else {
        // handle special case of collinear edges
        let mut direction_eq = false; // assumes: opposite

        if v_prev_x > f32::EPSILON {
            if v_next_x > f32::EPSILON {
                direction_eq = true;
            }
        } else if v_prev_x < -f32::EPSILON {
            if v_next_x < -f32::EPSILON {
                direction_eq = true;
            }
        } else if v_prev_y.signum() == v_next_y.signum() {
            direction_eq = true;
        }

        if direction_eq {
            // log("Warning: lines are a straight sequence");
            v_trans_x = -v_prev_y;
            v_trans_y = v_prev_x;
            shrink_by = v_prev_lensq.sqrt();
        } else {
            // log("Warning: lines are a straight spike");
            v_trans_x = v_prev_x;
            v_trans_y = v_prev_y;
            shrink_by = (v_prev_lensq / 2.0).sqrt();
        }
    }

    Vector2::new(v_trans_x / shrink_by, v_trans_y / shrink_by)
}

/// The per-shape state of the extrusion builder.
///
/// Mirrors the closure state of the JavaScript `addShape` function:
/// `placeholder` is the flat per-shape vertex buffer, `vertices_array` /
/// `uv_array` are the indexed outputs, and `groups` accumulates the two
/// material groups per shape.
#[derive(Default)]
struct ShapeExtruder {
    geometry: BufferGeometry,
    placeholder: Vec<[f32; 3]>,
    vertices_array: Vec<[f32; 3]>,
    uv_array: Vec<[f32; 2]>,
    groups: Vec<(u32, u32, u32)>,
    /// The triangulated lid faces of the shape currently being extruded.
    faces: Vec<[u32; 3]>,
}

impl ShapeExtruder {
    /// Pushes a vertex onto the placeholder buffer. Port of `v(x, y, z)`.
    fn v(&mut self, x: f32, y: f32, z: f32) {
        self.placeholder.push([x, y, z]);
    }

    /// Copies `placeholder[index]` into the output vertex buffer.
    /// Port of `addVertex(index)`.
    fn add_vertex(&mut self, index: u32) {
        let vertex = self.placeholder[index as usize];
        self.vertices_array.push(vertex);
    }

    /// Pushes a UV into the output UV buffer. Port of `addUV(vector2)`.
    fn add_uv(&mut self, uv: Vector2) {
        self.uv_array.push([uv.x, uv.y]);
    }

    /// Emits a triangle and its UVs. Port of `f3(a, b, c)`.
    ///
    /// The UV generator indexes into `vertices_array` (the indexed output),
    /// exactly like the JavaScript `f3` passes `verticesArray`.
    fn f3(&mut self, a: u32, b: u32, c: u32, uvgen: &dyn UVGenerator) {
        self.add_vertex(a);
        self.add_vertex(b);
        self.add_vertex(c);

        let next_index = self.vertices_array.len() as u32;
        let uvs = uvgen.generate_top_uv(
            &self.geometry,
            &self.vertices_array,
            next_index - 3,
            next_index - 2,
            next_index - 1,
        );

        self.add_uv(uvs[0]);
        self.add_uv(uvs[1]);
        self.add_uv(uvs[2]);
    }

    /// Emits a quad (two triangles) and its UVs. Port of `f4(a, b, c, d)`.
    fn f4(&mut self, a: u32, b: u32, c: u32, d: u32, uvgen: &dyn UVGenerator) {
        self.add_vertex(a);
        self.add_vertex(b);
        self.add_vertex(d);

        self.add_vertex(b);
        self.add_vertex(c);
        self.add_vertex(d);

        let next_index = self.vertices_array.len() as u32;
        let uvs = uvgen.generate_side_wall_uv(
            &self.geometry,
            &self.vertices_array,
            next_index - 6,
            next_index - 3,
            next_index - 2,
            next_index - 1,
        );

        self.add_uv(uvs[0]);
        self.add_uv(uvs[1]);
        self.add_uv(uvs[3]);

        self.add_uv(uvs[1]);
        self.add_uv(uvs[2]);
        self.add_uv(uvs[3]);
    }

    /// Adds one shape to the extrusion. Port of the inner `addShape`.
    fn add_shape(&mut self, shape: &Shape, options: &ExtrudeGeometryOptions) {
        // options
        let curve_segments = options.curve_segments;
        let steps = options.steps;
        let depth = options.depth;

        let mut bevel_enabled = options.bevel_enabled;
        let mut bevel_thickness = options.bevel_thickness;
        let mut bevel_size = options.bevel_size;
        let mut bevel_offset = options.bevel_offset;
        let mut bevel_segments = options.bevel_segments;

        let world_uvgen = WorldUVGenerator;
        let uvgen: &dyn UVGenerator = match &options.uv_generator {
            Some(generator) => generator.as_ref(),
            None => &world_uvgen,
        };

        let mut extrude_pts: Option<Vec<Vector3>> = None;
        let mut extrude_by_path = false;
        let mut spline_tube: Option<FrenetFrames> = None;

        if let Some(extrude_path) = &options.extrude_path {
            extrude_pts = Some(
                extrude_path
                    .get_spaced_points(steps)
                    .into_iter()
                    .map(|point| point.to_vector3())
                    .collect(),
            );

            extrude_by_path = true;
            bevel_enabled = false; // bevels not supported for path extrusion

            // SETUP TNB variables
            let is_closed = extrude_path.catmull_rom_closed();
            spline_tube = Some(extrude_path.compute_frenet_frames(steps, is_closed));
        }

        // Safeguards if bevels are not enabled
        if !bevel_enabled {
            bevel_segments = 0;
            bevel_thickness = 0.0;
            bevel_size = 0.0;
            bevel_offset = 0.0;
        }

        // Variables initialization
        let shape_points = shape.extract_points(curve_segments);

        let mut vertices = shape_points.shape;
        let mut holes = shape_points.holes;

        let reverse = !ShapeUtils::is_clock_wise(&vertices);

        if reverse {
            vertices.reverse();
        }

        // Holes must wind opposite to the shape, whatever direction the shape was drawn in
        for ahole in holes.iter_mut() {
            if ShapeUtils::is_clock_wise(ahole) {
                ahole.reverse();
            }
        }

        merge_overlapping_points(&mut vertices);
        for hole in holes.iter_mut() {
            merge_overlapping_points(hole);
        }

        let num_holes = holes.len();

        /* Vertices */

        let contour = vertices; // vertices has all points but contour has only points of circumference

        let mut vertices = contour.clone();
        for ahole in &holes {
            vertices.extend_from_slice(ahole);
        }

        let vlen = vertices.len();

        // Find directions for point movement
        let il = contour.len();
        let mut contour_movements: Vec<Vector2> = Vec::with_capacity(il);
        for i in 0..il {
            let j = (i + il - 1) % il;
            let k = (i + 1) % il;
            //  (j)---(i)---(k)
            contour_movements.push(get_bevel_vec(contour[i], contour[j], contour[k]));
        }

        let mut holes_movements: Vec<Vec<Vector2>> = Vec::with_capacity(num_holes);
        let mut vertices_movements: Vec<Vector2> = contour_movements.clone();

        for ahole in &holes {
            let mut one_hole_movements: Vec<Vector2> = Vec::with_capacity(ahole.len());
            let il = ahole.len();
            for i in 0..il {
                let j = (i + il - 1) % il;
                let k = (i + 1) % il;
                //  (j)---(i)---(k)
                one_hole_movements.push(get_bevel_vec(ahole[i], ahole[j], ahole[k]));
            }
            holes_movements.push(one_hole_movements.clone());
            vertices_movements.extend_from_slice(&one_hole_movements);
        }

        let faces: Vec<[u32; 3]>;

        if bevel_segments == 0 {
            faces = ShapeUtils::triangulate_shape(&contour, &holes);
        } else {
            let mut contracted_contour_vertices: Vec<Vector2> = Vec::new();
            let mut expanded_hole_vertices: Vec<Vec<Vector2>> = Vec::new();

            // Loop bevelSegments, 1 for the front, 1 for the back
            for b in 0..bevel_segments {
                let t = b as f32 / bevel_segments as f32;
                let z = bevel_thickness * (t * FRAC_PI_2).cos();
                let bs = bevel_size * (t * FRAC_PI_2).sin() + bevel_offset;

                // contract shape
                for i in 0..contour.len() {
                    let vert = scale_pt2(contour[i], contour_movements[i], bs);
                    self.v(vert.x, vert.y, -z);
                    if t == 0.0 {
                        contracted_contour_vertices.push(vert);
                    }
                }

                // expand holes
                for (h, ahole) in holes.iter().enumerate() {
                    let one_hole_movements = &holes_movements[h];
                    let mut one_hole_vertices: Vec<Vector2> = Vec::new();
                    for i in 0..ahole.len() {
                        let vert = scale_pt2(ahole[i], one_hole_movements[i], bs);
                        self.v(vert.x, vert.y, -z);
                        if t == 0.0 {
                            one_hole_vertices.push(vert);
                        }
                    }
                    if t == 0.0 {
                        expanded_hole_vertices.push(one_hole_vertices);
                    }
                }
            }

            faces = ShapeUtils::triangulate_shape(&contracted_contour_vertices, &expanded_hole_vertices);
        }

        let flen = faces.len();

        let bs = bevel_size + bevel_offset;

        // Back facing vertices
        for i in 0..vlen {
            let vert = if bevel_enabled {
                scale_pt2(vertices[i], vertices_movements[i], bs)
            } else {
                vertices[i]
            };

            if !extrude_by_path {
                self.v(vert.x, vert.y, 0.0);
            } else {
                let tube = spline_tube.as_ref().expect("frenet frames");
                let pts = extrude_pts.as_ref().expect("extrude points");
                let normal = tube.normals[0].multiply_scalar(vert.x);
                let binormal = tube.binormals[0].multiply_scalar(vert.y);
                let position2 = pts[0] + normal + binormal;
                self.v(position2.x, position2.y, position2.z);
            }
        }

        // Add stepped vertices...
        // Including front facing vertices
        for s in 1..=steps {
            for i in 0..vlen {
                let vert = if bevel_enabled {
                    scale_pt2(vertices[i], vertices_movements[i], bs)
                } else {
                    vertices[i]
                };

                if !extrude_by_path {
                    self.v(vert.x, vert.y, depth / steps as f32 * s as f32);
                } else {
                    let tube = spline_tube.as_ref().expect("frenet frames");
                    let pts = extrude_pts.as_ref().expect("extrude points");
                    let normal = tube.normals[s as usize].multiply_scalar(vert.x);
                    let binormal = tube.binormals[s as usize].multiply_scalar(vert.y);
                    let position2 = pts[s as usize] + normal + binormal;
                    self.v(position2.x, position2.y, position2.z);
                }
            }
        }

        // Add bevel segments planes
        for b in (0..bevel_segments).rev() {
            let t = b as f32 / bevel_segments as f32;
            let z = bevel_thickness * (t * FRAC_PI_2).cos();
            let bs = bevel_size * (t * FRAC_PI_2).sin() + bevel_offset;

            // contract shape
            for i in 0..contour.len() {
                let vert = scale_pt2(contour[i], contour_movements[i], bs);
                self.v(vert.x, vert.y, depth + z);
            }

            // expand holes
            for (h, ahole) in holes.iter().enumerate() {
                let one_hole_movements = &holes_movements[h];
                for i in 0..ahole.len() {
                    let vert = scale_pt2(ahole[i], one_hole_movements[i], bs);
                    if !extrude_by_path {
                        self.v(vert.x, vert.y, depth + z);
                    } else {
                        let pts = extrude_pts.as_ref().expect("extrude points");
                        let last = &pts[steps as usize - 1];
                        self.v(vert.x, vert.y + last.y, last.x + z);
                    }
                }
            }
        }

        /* Faces */

        self.faces = faces;

        // Top and bottom faces
        self.build_lid_faces(flen, vlen, steps, bevel_segments, bevel_enabled, uvgen);

        // Sides faces
        self.build_side_faces(&contour, &holes, vlen, steps, bevel_segments, uvgen);
    }

    /// Top and bottom faces. Port of the inner `buildLidFaces`.
    #[allow(clippy::too_many_arguments)]
    fn build_lid_faces(
        &mut self,
        flen: usize,
        vlen: usize,
        steps: u32,
        bevel_segments: u32,
        bevel_enabled: bool,
        uvgen: &dyn UVGenerator,
    ) {
        let start = self.vertices_array.len() as u32;

        if bevel_enabled {
            let mut layer = 0_u32; // steps + 1
            let mut offset = vlen as u32 * layer;

            // Bottom faces
            for i in 0..flen {
                let face = self.faces[i];
                self.f3(
                    face[2] + offset,
                    face[1] + offset,
                    face[0] + offset,
                    uvgen,
                );
            }

            layer = steps + bevel_segments * 2;
            offset = vlen as u32 * layer;

            // Top faces
            for i in 0..flen {
                let face = self.faces[i];
                self.f3(
                    face[0] + offset,
                    face[1] + offset,
                    face[2] + offset,
                    uvgen,
                );
            }
        } else {
            // Bottom faces
            for i in 0..flen {
                let face = self.faces[i];
                self.f3(face[2], face[1], face[0], uvgen);
            }

            // Top faces
            for i in 0..flen {
                let face = self.faces[i];
                self.f3(
                    face[0] + vlen as u32 * steps,
                    face[1] + vlen as u32 * steps,
                    face[2] + vlen as u32 * steps,
                    uvgen,
                );
            }
        }

        let count = self.vertices_array.len() as u32 - start;
        self.groups.push((start, count, 0));
    }

    /// Create faces for the z-sides of the shape. Port of `buildSideFaces`.
    #[allow(clippy::too_many_arguments)]
    fn build_side_faces(
        &mut self,
        contour: &[Vector2],
        holes: &[Vec<Vector2>],
        vlen: usize,
        steps: u32,
        bevel_segments: u32,
        uvgen: &dyn UVGenerator,
    ) {
        let start = self.vertices_array.len() as u32;
        let mut layeroffset = 0_u32;
        self.sidewalls(contour, layeroffset, vlen, steps, bevel_segments, uvgen);
        layeroffset += contour.len() as u32;

        for ahole in holes {
            self.sidewalls(ahole, layeroffset, vlen, steps, bevel_segments, uvgen);
            layeroffset += ahole.len() as u32;
        }

        let count = self.vertices_array.len() as u32 - start;
        self.groups.push((start, count, 1));
    }

    /// The side walls of one ring. Port of the inner `sidewalls`.
    #[allow(clippy::too_many_arguments)]
    fn sidewalls(
        &mut self,
        contour: &[Vector2],
        layeroffset: u32,
        vlen: usize,
        steps: u32,
        bevel_segments: u32,
        uvgen: &dyn UVGenerator,
    ) {
        let mut i = contour.len();
        while i > 0 {
            i -= 1;
            let j = i;
            let mut k = i as i64 - 1;
            if k < 0 {
                k = contour.len() as i64 - 1;
            }

            for s in 0..(steps + bevel_segments * 2) {
                let slen1 = vlen as u32 * s;
                let slen2 = vlen as u32 * (s + 1);

                let a = layeroffset + j as u32 + slen1;
                let b = layeroffset + k as u32 + slen1;
                let c = layeroffset + k as u32 + slen2;
                let d = layeroffset + j as u32 + slen2;

                self.f4(a, b, c, d, uvgen);
            }
        }
    }

    /// Assembles the final [`BufferGeometry`].
    fn finish(mut self) -> BufferGeometry {
        self.geometry.set_attribute(
            "position",
            Attribute::F32(BufferAttribute::new(
                crate::shape::flatten_v3(&self.vertices_array),
                3,
            )),
        );
        self.geometry.set_attribute(
            "uv",
            Attribute::F32(BufferAttribute::new(
                crate::shape::flatten_v2(&self.uv_array),
                2,
            )),
        );
        for (start, count, material_index) in self.groups {
            self.geometry.add_group(start, count, material_index);
        }
        self.geometry.compute_vertex_normals();
        self.geometry
    }
}

/// Scales `pt` by `vec` and adds it. Port of the inner `scalePt2`.
fn scale_pt2(pt: Vector2, vec: Vector2, size: f32) -> Vector2 {
    pt + vec * size
}

// ============================================================================
//  Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::LineCurve;
    use std::f32::consts::PI;

    const EPSILON: f32 = 1e-4;

    fn assert_close(actual: f32, expected: f32, message: &str) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "{message}: expected {expected}, got {actual}"
        );
    }

    fn square_shape() -> Shape {
        Shape::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(0.0, 10.0),
        ])
    }

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            other => panic!("expected F32 position attribute, got {other:?}"),
        }
    }

    fn normals(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("normal") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            other => panic!("expected F32 normal attribute, got {other:?}"),
        }
    }

    fn uvs(geometry: &BufferGeometry) -> Vec<[f32; 2]> {
        match geometry.get_attribute("uv") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(2)
                .map(|chunk| [chunk[0], chunk[1]])
                .collect(),
            other => panic!("expected F32 uv attribute, got {other:?}"),
        }
    }

    fn indices(geometry: &BufferGeometry) -> Vec<u32> {
        match geometry.index() {
            Some(crate::IndexArray::U16(array)) => {
                array.array.iter().map(|&index| u32::from(index)).collect()
            }
            Some(crate::IndexArray::U32(array)) => array.array.clone(),
            None => Vec::new(),
        }
    }

    #[test]
    fn extrude_geometry_depth_bevel() {
        // A square extruded with bevels disabled has 4 side vertices per
        // layer and (steps + 1) layers.
        let options = ExtrudeGeometryOptions {
            bevel_enabled: false,
            steps: 1,
            depth: 5.0,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
        let positions = positions(&geometry.geometry);
        // Non-indexed output: 4 lid triangles + 4 side quads = 12 triangles.
        assert_eq!(positions.len(), 36);
        // z ranges from 0 to depth
        let z_min = positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let z_max = positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
        assert_close(z_min, 0.0, "z min");
        assert_close(z_max, 5.0, "z max");
        // 4 side quads * 2 triangles * 3 indices + 2 lids * 2 triangles * 3 = 36
        assert_eq!(indices(&geometry.geometry).len(), 36);
        // Two groups: lid (0) and sides (1)
        assert_eq!(geometry.geometry.groups.len(), 2);
        assert_eq!(geometry.geometry.groups[0].material_index, 0);
        assert_eq!(geometry.geometry.groups[1].material_index, 1);
    }

    #[test]
    fn extrude_geometry_bevel_enabled() {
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
        let positions = positions(&geometry.geometry);
        // The bevel extends below z=0 and above z=depth.
        let z_min = positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let z_max = positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
        assert_close(z_min, -1.0, "bevel z min");
        assert_close(z_max, 6.0, "bevel z max");
        // The bevel contracts the contour: the minimum x/y is bevel_size away
        // from the original outline.
        let x_min = positions.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let x_max = positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        assert_close(x_min, -1.0, "bevel x min");
        assert_close(x_max, 11.0, "bevel x max");
        // Normals must be unit length.
        for normal in normals(&geometry.geometry) {
            let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert_close(length, 1.0, "unit normal");
        }
    }

    #[test]
    fn extrude_geometry_bevel_offset() {
        let options = ExtrudeGeometryOptions {
            bevel_enabled: true,
            bevel_thickness: 0.5,
            bevel_size: 0.5,
            bevel_offset: 1.0,
            bevel_segments: 1,
            steps: 1,
            depth: 2.0,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
        let positions = positions(&geometry.geometry);
        // bevelOffset shifts the bevel start outward by 1.0.
        let x_min = positions.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        assert_close(x_min, -1.5, "bevel offset x min");
    }

    #[test]
    fn extrude_geometry_steps() {
        let options = ExtrudeGeometryOptions {
            bevel_enabled: false,
            steps: 4,
            depth: 4.0,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
        let positions = positions(&geometry.geometry);
        // Non-indexed output: 4 lid triangles + 4 * steps side quads.
        assert_eq!(positions.len(), 108);
        let z_values: Vec<f32> = positions.iter().map(|p| p[2]).collect();
        for expected in [0.0, 1.0, 2.0, 3.0, 4.0] {
            assert!(
                z_values.iter().any(|&z| (z - expected).abs() < EPSILON),
                "missing z layer {expected}"
            );
        }
    }

    #[test]
    fn extrude_geometry_with_hole() {
        let mut shape = square_shape();
        let hole = crate::shape::Path::from_points(&[
            Vector2::new(2.0, 2.0),
            Vector2::new(8.0, 2.0),
            Vector2::new(8.0, 8.0),
            Vector2::new(2.0, 8.0),
        ]);
        shape.holes.push(hole);
        let options = ExtrudeGeometryOptions {
            bevel_enabled: false,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(shape, options);
        let positions = positions(&geometry.geometry);
        // Non-indexed output: 8 lid triangles + 8 side quads = 24 triangles.
        assert_eq!(positions.len(), 72);
        // The hole must be empty: no triangle centroid inside (2,2)-(8,8) at z=0.
        let index = indices(&geometry.geometry);
        for triangle in index.chunks_exact(3) {
            let mut cx = 0.0;
            let mut cy = 0.0;
            let mut cz = 0.0;
            for &i in triangle {
                cx += positions[i as usize][0];
                cy += positions[i as usize][1];
                cz += positions[i as usize][2];
            }
            cx /= 3.0;
            cy /= 3.0;
            cz /= 3.0;
            if cz.abs() < EPSILON {
                assert!(
                    !(cx > 2.0 && cx < 8.0 && cy > 2.0 && cy < 8.0),
                    "lid triangle centroid ({cx}, {cy}) inside the hole"
                );
            }
        }
    }

    #[test]
    fn extrude_geometry_uv_generator() {
        let options = ExtrudeGeometryOptions {
            bevel_enabled: false,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
        let uvs = uvs(&geometry.geometry);
        assert!(!uvs.is_empty());
        // World UVs: top lid UVs equal the x/y coordinates.
        let positions = positions(&geometry.geometry);
        let index = indices(&geometry.geometry);
        // First lid triangle (bottom face) uses vertices 2,1,0.
        for &vertex_index in &index[0..3] {
            let position = positions[vertex_index as usize];
            let uv = uvs[vertex_index as usize];
            assert_close(uv[0], position[0], "uv x == position x");
            assert_close(uv[1], position[1], "uv y == position y");
        }
    }

    #[test]
    fn extrude_geometry_extrude_path() {
        // Extruding along a straight 3D line path disables bevels and places
        // the shape along the path.
        let path = Curve::from(LineCurve::new(
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
        ));
        let _ = path; // 2D path is not a valid extrudePath; use a 3D curve below.
        let path = Curve::from(crate::shape::CatmullRomCurve3::new(vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 10.0),
        ]));
        let options = ExtrudeGeometryOptions {
            extrude_path: Some(path),
            steps: 2,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(square_shape(), options);
        let positions = positions(&geometry.geometry);
        assert!(!positions.is_empty());
        // The extrusion follows the path: z spans roughly 0..10.
        let z_min = positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let z_max = positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
        assert!(z_max - z_min > 5.0, "path extrusion spans z: {z_min}..{z_max}");
    }

    #[test]
    fn extrude_geometry_defaults() {
        let options = ExtrudeGeometryOptions::default();
        assert_eq!(options.curve_segments, 0);
        assert_eq!(options.steps, 0);
        assert_eq!(options.depth, 0.0);
        assert!(!options.bevel_enabled);
        assert!(options.extrude_path.is_none());
        assert!(options.uv_generator.is_none());

        let upstream = ExtrudeGeometryOptions::new();
        assert_eq!(upstream.curve_segments, 12);
        assert_eq!(upstream.steps, 1);
        assert_eq!(upstream.depth, 1.0);
        assert!(upstream.bevel_enabled);
        assert_close(upstream.bevel_thickness, 0.2, "bevelThickness");
        assert_close(upstream.bevel_size, 0.1, "bevelSize");
        assert_eq!(upstream.bevel_segments, 3);
    }

    #[test]
    fn extrude_geometry_default_geometry() {
        let geometry = ExtrudeGeometry::default();
        assert!(!positions(&geometry.geometry).is_empty());
        assert_eq!(geometry.geometry.groups.len(), 2);
    }

    #[test]
    fn extrude_geometry_deref_exposes_buffer_geometry() {
        let geometry = ExtrudeGeometry::default();
        let _: &BufferGeometry = &geometry;
        assert!(geometry.vertex_count() > 0);
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert!(into.vertex_count() > 0);
    }

    #[test]
    fn world_uv_generator_side_wall() {
        let generator = WorldUVGenerator;
        let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let empty = BufferGeometry::new();
        // |a_y - b_y| < |a_x - b_x| -> use x
        let uvs = generator.generate_side_wall_uv(&empty, &vertices, 0, 1, 2, 3);
        assert_close(uvs[0].x, 0.0, "x branch a.x");
        assert_close(uvs[0].y, 1.0, "x branch a 1-z");
        // |a_y - b_y| >= |a_x - b_x| -> use y
        let vertices = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]];
        let uvs = generator.generate_side_wall_uv(&empty, &vertices, 0, 1, 2, 3);
        assert_close(uvs[0].x, 0.0, "y branch a.y");
        assert_close(uvs[0].y, 1.0, "y branch a 1-z");
    }

    #[test]
    fn extrude_geometry_pi_rotation_symmetric() {
        // A full circle extruded must produce a closed tube.
        let mut shape = Shape::new();
        shape.absarc(0.0, 0.0, 5.0, 0.0, PI * 2.0, false);
        let options = ExtrudeGeometryOptions {
            bevel_enabled: false,
            curve_segments: 8,
            ..ExtrudeGeometryOptions::new()
        };
        let geometry = ExtrudeGeometry::from_shape(shape, options);
        let positions = positions(&geometry.geometry);
        assert!(!positions.is_empty());
        // All vertices lie on the circle of radius 5 (within epsilon).
        for position in &positions {
            let radius = (position[0] * position[0] + position[1] * position[1]).sqrt();
            assert_close(radius, 5.0, "circle radius");
        }
    }
}
