//! Surface Area Heuristic (SAH) bounding volume hierarchy for `BufferGeometry`.
//!
//! [`Bvh`] accelerates ray/triangle intersection queries from `O(n)` to
//! `O(log n)` by recursively partitioning the triangle set along the split
//! plane that minimises the expected ray traversal cost (the surface area
//! heuristic). The tree is stored in a flat [`Vec`] of [`BvhNode`]s, so the
//! whole structure is one contiguous allocation with no per-node boxing.
//!
//! # Build
//!
//! [`Bvh::build`] (or [`BufferGeometry::compute_bounds_tree`]) extracts the
//! triangle soup from a [`BufferGeometry`] — indexed or non-indexed — and
//! recursively splits it with 16-bin SAH binning. Leaves hold at most
//! [`MAX_LEAF_TRIANGLES`] triangles.
//!
//! # Query
//!
//! [`Bvh::intersect`] / [`Bvh::intersect_side`] traverse the tree with a
//! priority-ordered depth-first search (nearer child first), pruning any node
//! whose AABB is behind the current best hit. The closest triangle is returned
//! with its ray parameter, barycentric coordinates and source vertex indices.
//!
//! # Thread safety
//!
//! [`Bvh`] owns all of its data and contains no interior mutability, so it is
//! `Send + Sync` and can be shared across threads (for example with `rayon`).
//!
//! # Example
//!
//! ```
//! use three_geometries::{Attribute, BufferGeometry};
//! use three_math::{Ray, Vector3};
//!
//! let mut geometry = BufferGeometry::new();
//! geometry.set_attribute(
//!     "position",
//!     Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3),
//! );
//! let bvh = geometry.compute_bounds_tree();
//! let ray = Ray::new(Vector3::new(0.25, 0.25, 1.0), Vector3::NEG_UNIT_Z);
//! let mut range = 0.0..f32::INFINITY;
//! let hit = bvh.intersect(&ray, &mut range).expect("ray hits the triangle");
//! assert!((hit.t - 1.0).abs() < 1e-5);
//! ```

#![allow(clippy::float_cmp)]
#![allow(clippy::float_cmp_const)]
#![allow(clippy::imprecise_flops)]
#![allow(clippy::suboptimal_flops)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::too_many_lines)]

use std::ops::Range;

use three_core::raycaster::{GeometryGroup, GeometryRaycast, RaycastSide};
pub use three_core::raycaster::{BoundsTree, BoundsTreeHit};
use three_math::triangle::get_barycoord;
use three_math::{Box3, Ray, Sphere, Vector2, Vector3};

use crate::attributes::Attribute;
use crate::buffer_geometry::BufferGeometry;

/// Number of SAH bins used to approximate the optimal split plane.
const SAH_BINS: usize = 16;

/// Maximum number of triangles in a leaf node.
const MAX_LEAF_TRIANGLES: usize = 4;

/// Capacity of the inline BVH traversal stack.
///
/// A 64-entry stack covers trees with branching depth up to 64; deeper
/// (pathological) trees spill into the overflow vector.
const STACK_CAPACITY: usize = 64;

/// Relative epsilon used to inflate node AABBs.
///
/// A ray that hits a triangle exactly on a shared edge or corner can land a
/// few ulps outside the triangle's AABB because of floating-point round-off in
/// the slab test. Inflating every node by a small relative margin keeps the
/// broad phase conservative (it may admit a few extra nodes, never reject a
/// real hit).
const AABB_EPSILON: f32 = 1e-6;

/// A triangle stored in a [`Bvh`], in leaf order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhTriangle {
    /// The triangle's three vertex positions, in local space.
    pub positions: [Vector3; 3],
    /// The triangle's three vertex indices in the source geometry.
    pub vertices: [u32; 3],
    /// The triangle's index in the source geometry's triangle order.
    pub triangle: u32,
}

/// A node of the flat binary [`Bvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhNode {
    /// The node's axis-aligned bounding box.
    pub bounds: Box3,
    /// Internal node: index of the left child. Leaf: offset into
    /// [`Bvh::triangles`].
    pub left: u32,
    /// Internal node: index of the right child. Leaf: number of triangles.
    pub right: u32,
    /// `true` when the node is an internal node with two children.
    pub internal: bool,
}

/// A surface-area-heuristic bounding volume hierarchy over a triangle mesh.
///
/// The tree is stored as a flat [`Vec`] of [`BvhNode`]s (node `0` is the
/// root) plus the triangle soup in leaf order. See the [module documentation]
/// for build and query details.
///
/// [module documentation]: self
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bvh {
    /// The flat binary tree; node `0` is the root.
    pub nodes: Vec<BvhNode>,
    /// The triangles in leaf order.
    pub triangles: Vec<BvhTriangle>,
}

impl Bvh {
    /// Builds a SAH bounding volume hierarchy over `geometry`'s triangles.
    ///
    /// Both indexed and non-indexed geometries are supported. Degenerate
    /// triangles (zero area) are kept in the tree but never produce a hit.
    /// An empty geometry (or one without a `position` attribute) produces an
    /// empty [`Bvh`].
    #[must_use]
    pub fn build(geometry: &BufferGeometry) -> Self {
        let triangles = geometry_triangles(geometry);
        if triangles.is_empty() {
            return Self::default();
        }
        let mut builder = Builder {
            triangles,
            nodes: Vec::new(),
        };
        let mut order: Vec<u32> = (0..builder.triangles.len() as u32).collect();
        let _ = builder.build(&mut order, 0);
        let mut ordered = Vec::with_capacity(builder.triangles.len());
        for &index in &order {
            ordered.push(builder.triangles[index as usize]);
        }
        Self {
            nodes: builder.nodes,
            triangles: ordered,
        }
    }

    /// Returns `true` when the tree contains no triangles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The number of triangles in the tree.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Intersects `ray` with the tree, returning the closest triangle hit.
    ///
    /// Both faces of every triangle are tested (no backface culling). `ray_t`
    /// is the valid `t` range; on success its `end` is shrunk to the hit
    /// parameter. Returns `None` when the ray misses or the tree is empty.
    #[must_use]
    pub fn intersect(&self, ray: &Ray, ray_t: &mut Range<f32>) -> Option<BoundsTreeHit> {
        self.intersect_side(ray, ray_t, RaycastSide::Double)
    }

    /// Like [`Bvh::intersect`], but honours `side` (front / back face culling).
    ///
    /// `ray_t` is the valid `t` range; on success its `end` is shrunk to the
    /// hit parameter. Returns `None` when the ray misses or the tree is empty.
    #[must_use]
    pub fn intersect_side(
        &self,
        ray: &Ray,
        ray_t: &mut Range<f32>,
        side: RaycastSide,
    ) -> Option<BoundsTreeHit> {
        let root = self.nodes.first()?;
        if !ray.origin.is_finite() || !ray.direction.is_finite() {
            return None;
        }
        let near = ray_t.start;
        let far = ray_t.end;
        if near.is_nan() || far.is_nan() || near > far {
            return None;
        }
        intersect_aabb(ray, &root.bounds, near, far)?;

        let mut best_t = far;
        let mut best: Option<BoundsTreeHit> = None;
        let mut stack = TraversalStack::new();
        stack.push(0);
        while let Some(node_index) = stack.pop() {
            let Some(node) = self.nodes.get(node_index as usize) else {
                continue;
            };
            if node.internal {
                let (Some(left), Some(right)) = (
                    self.nodes.get(node.left as usize),
                    self.nodes.get(node.right as usize),
                ) else {
                    continue;
                };
                let left_hit = intersect_aabb(ray, &left.bounds, near, best_t);
                let right_hit = intersect_aabb(ray, &right.bounds, near, best_t);
                match (left_hit, right_hit) {
                    (Some((left_near, _)), Some((right_near, _))) => {
                        // Push the farther child first so the nearer child is
                        // popped (and resolved) first.
                        if left_near < right_near {
                            stack.push(node.right);
                            stack.push(node.left);
                        } else {
                            stack.push(node.left);
                            stack.push(node.right);
                        }
                    }
                    (Some(_), None) => stack.push(node.left),
                    (None, Some(_)) => stack.push(node.right),
                    (None, None) => {}
                }
            } else {
                let start = node.left as usize;
                let end = start.saturating_add(node.right as usize);
                for index in start..end.min(self.triangles.len()) {
                    let Some(tri) = self.triangles.get(index) else {
                        continue;
                    };
                    let (a, b, c) = (tri.positions[0], tri.positions[1], tri.positions[2]);
                    let (ta, tb, tc, cull) = match side {
                        RaycastSide::Front => (a, b, c, true),
                        RaycastSide::Back => (c, b, a, true),
                        RaycastSide::Double => (a, b, c, false),
                    };
                    let Some(point) = ray.intersect_triangle(&ta, &tb, &tc, cull) else {
                        continue;
                    };
                    let t = (point - ray.origin).dot(&ray.direction)
                        / ray.direction.dot(&ray.direction);
                    if t < near || t > best_t {
                        continue;
                    }
                    let Some(barycentric) = get_barycoord(&point, &a, &b, &c) else {
                        continue;
                    };
                    best_t = t;
                    best = Some(BoundsTreeHit {
                        triangle: tri.triangle,
                        vertices: tri.vertices,
                        t,
                        barycentric,
                    });
                }
            }
        }
        if best.is_some() {
            ray_t.end = best_t;
        }
        best
    }
}

impl BoundsTree for Bvh {
    fn intersect(
        &self,
        ray: &Ray,
        ray_t: &mut Range<f32>,
        side: RaycastSide,
    ) -> Option<BoundsTreeHit> {
        self.intersect_side(ray, ray_t, side)
    }
}

impl GeometryRaycast for BufferGeometry {
    fn vertex_count(&self) -> u32 {
        BufferGeometry::vertex_count(self)
    }

    fn position(&self, index: u32) -> Option<Vector3> {
        let position = self.attributes.get("position")?;
        if index >= position.count() {
            return None;
        }
        Some(Vector3::new(
            position.get_component(index, 0),
            position.get_component(index, 1),
            position.get_component(index, 2),
        ))
    }

    fn normal(&self, index: u32) -> Option<Vector3> {
        let normal = self.attributes.get("normal")?;
        if index >= normal.count() {
            return None;
        }
        Some(Vector3::new(
            normal.get_component(index, 0),
            normal.get_component(index, 1),
            normal.get_component(index, 2),
        ))
    }

    fn uv(&self, index: u32) -> Option<Vector2> {
        let uv = self.attributes.get("uv")?;
        if index >= uv.count() {
            return None;
        }
        Some(Vector2::new(
            uv.get_component(index, 0),
            uv.get_component(index, 1),
        ))
    }

    fn index(&self, i: u32) -> Option<u32> {
        let index = self.index.as_ref()?;
        if i >= index.count() {
            return None;
        }
        Some(index.get(i))
    }

    fn index_count(&self) -> u32 {
        BufferGeometry::index_count(self)
    }

    fn draw_count(&self) -> u32 {
        BufferGeometry::draw_count(self)
    }

    fn bounding_sphere(&self) -> Option<Sphere> {
        self.bounding_sphere
    }

    fn bounding_box(&self) -> Option<Box3> {
        self.bounding_box
    }

    fn group_count(&self) -> u32 {
        self.groups.len() as u32
    }

    fn group(&self, i: u32) -> Option<GeometryGroup> {
        let group = self.groups.get(i as usize)?;
        Some(GeometryGroup {
            start: group.start,
            count: group.count,
            material_index: group.material_index,
        })
    }

    fn bounds_tree(&self) -> Option<&dyn BoundsTree> {
        let tree = self.bounds_tree.as_ref()?;
        Some(tree)
    }
}

/// Extracts the triangle soup from `geometry` in triangle order.
fn geometry_triangles(geometry: &BufferGeometry) -> Vec<BvhTriangle> {
    let Some(position) = geometry.get_attribute("position") else {
        return Vec::new();
    };
    if position.item_size() < 3 {
        return Vec::new();
    }
    let position_count = position.count();
    let mut triangles = Vec::new();
    match &geometry.index {
        Some(index) => {
            let index_count = index.count();
            let mut i = 0;
            while i + 2 < index_count {
                let a = index.get(i);
                let b = index.get(i + 1);
                let c = index.get(i + 2);
                if a < position_count && b < position_count && c < position_count {
                    triangles.push(BvhTriangle {
                        positions: [
                            vertex_xyz(position, a),
                            vertex_xyz(position, b),
                            vertex_xyz(position, c),
                        ],
                        vertices: [a, b, c],
                        triangle: i / 3,
                    });
                }
                i += 3;
            }
        }
        None => {
            let mut i = 0;
            while i + 2 < position_count {
                triangles.push(BvhTriangle {
                    positions: [
                        vertex_xyz(position, i),
                        vertex_xyz(position, i + 1),
                        vertex_xyz(position, i + 2),
                    ],
                    vertices: [i, i + 1, i + 2],
                    triangle: i / 3,
                });
                i += 3;
            }
        }
    }
    triangles
}

/// Returns the xyz of `position` at `index`.
#[inline]
fn vertex_xyz(position: &Attribute, index: u32) -> Vector3 {
    Vector3::new(
        position.get_component(index, 0),
        position.get_component(index, 1),
        position.get_component(index, 2),
    )
}

/// Recursive SAH builder.
struct Builder {
    triangles: Vec<BvhTriangle>,
    nodes: Vec<BvhNode>,
}

impl Builder {
    /// Builds the subtree covering `order[..]` and returns its node index.
    ///
    /// `base` is the index of `order[0]` within the root order buffer, so leaf
    /// nodes can record a contiguous `(offset, count)` range.
    fn build(&mut self, order: &mut [u32], base: usize) -> u32 {
        let mut bounds = Box3::default();
        let mut centroid_min = [f32::INFINITY; 3];
        let mut centroid_max = [f32::NEG_INFINITY; 3];
        for &index in order.iter() {
            let tri = &self.triangles[index as usize];
            for position in &tri.positions {
                bounds.min.x = bounds.min.x.min(position.x);
                bounds.min.y = bounds.min.y.min(position.y);
                bounds.min.z = bounds.min.z.min(position.z);
                bounds.max.x = bounds.max.x.max(position.x);
                bounds.max.y = bounds.max.y.max(position.y);
                bounds.max.z = bounds.max.z.max(position.z);
            }
            let centroid = centroid_of(&tri.positions);
            for axis in 0..3 {
                centroid_min[axis] = centroid_min[axis].min(centroid[axis]);
                centroid_max[axis] = centroid_max[axis].max(centroid[axis]);
            }
        }

        let node_index = self.nodes.len() as u32;
        let mut node_bounds = bounds;
        inflate(&mut node_bounds);
        self.nodes.push(BvhNode {
            bounds: node_bounds,
            left: 0,
            right: 0,
            internal: false,
        });

        let count = order.len();
        if count <= MAX_LEAF_TRIANGLES {
            self.set_leaf(node_index, base, count);
            return node_index;
        }

        // Split along the axis with the largest centroid extent.
        let mut axis = 0;
        let mut extent = centroid_max[0] - centroid_min[0];
        for a in 1..3 {
            let e = centroid_max[a] - centroid_min[a];
            if e > extent {
                extent = e;
                axis = a;
            }
        }
        if !extent.is_finite() || extent <= 0.0 {
            // All centroids coincide: no split can separate them.
            self.set_leaf(node_index, base, count);
            return node_index;
        }

        // Bin the centroids along the split axis.
        let mut bin_bounds = [Box3::default(); SAH_BINS];
        let mut bin_count = [0usize; SAH_BINS];
        let inv_extent = 1.0 / extent;
        let bins = SAH_BINS as f32;
        for &index in order.iter() {
            let tri = &self.triangles[index as usize];
            let centroid = centroid_of(&tri.positions);
            let bin = bin_of(centroid[axis], centroid_min[axis], inv_extent, bins);
            bin_count[bin] += 1;
            let bb = &mut bin_bounds[bin];
            for position in &tri.positions {
                bb.min.x = bb.min.x.min(position.x);
                bb.min.y = bb.min.y.min(position.y);
                bb.min.z = bb.min.z.min(position.z);
                bb.max.x = bb.max.x.max(position.x);
                bb.max.y = bb.max.y.max(position.y);
                bb.max.z = bb.max.z.max(position.z);
            }
        }

        // Prefix / suffix bounds and counts for every bin boundary.
        let mut prefix_bounds = [Box3::default(); SAH_BINS];
        let mut prefix_count = [0usize; SAH_BINS];
        let mut running = Box3::default();
        let mut running_count = 0usize;
        for b in 0..SAH_BINS {
            if bin_count[b] > 0 {
                running = merge_box(running, bin_bounds[b]);
                running_count += bin_count[b];
            }
            prefix_bounds[b] = running;
            prefix_count[b] = running_count;
        }
        let mut suffix_bounds = [Box3::default(); SAH_BINS];
        let mut suffix_count = [0usize; SAH_BINS];
        let mut running = Box3::default();
        let mut running_count = 0usize;
        for b in (0..SAH_BINS).rev() {
            if bin_count[b] > 0 {
                running = merge_box(running, bin_bounds[b]);
                running_count += bin_count[b];
            }
            suffix_bounds[b] = running;
            suffix_count[b] = running_count;
        }

        // Pick the split with the lowest SAH cost. A split after bin `b` puts
        // bins `0..=b` on the left and bins `b+1..` on the right.
        let leaf_cost = count as f32 * surface_area(&bounds);
        let mut best_cost = f32::INFINITY;
        let mut best_bin = 0usize;
        for b in 0..SAH_BINS - 1 {
            let left_count = prefix_count[b];
            let right_count = suffix_count[b + 1];
            if left_count == 0 || right_count == 0 {
                continue;
            }
            let cost = left_count as f32 * surface_area(&prefix_bounds[b])
                + right_count as f32 * surface_area(&suffix_bounds[b + 1]);
            if cost < best_cost {
                best_cost = cost;
                best_bin = b;
            }
        }
        if !best_cost.is_finite() || best_cost >= leaf_cost {
            self.set_leaf(node_index, base, count);
            return node_index;
        }

        // In-place partition: bins <= best_bin go left.
        let mut write = 0usize;
        for read in 0..count {
            let index = order[read];
            let tri = &self.triangles[index as usize];
            let centroid = centroid_of(&tri.positions);
            let bin = bin_of(centroid[axis], centroid_min[axis], inv_extent, bins);
            if bin <= best_bin {
                order.swap(write, read);
                write += 1;
            }
        }
        debug_assert_eq!(write, prefix_count[best_bin]);

        self.nodes[node_index as usize].internal = true;
        let (left_order, right_order) = order.split_at_mut(write);
        let left_child = self.build(left_order, base);
        let right_child = self.build(right_order, base + write);
        let node = &mut self.nodes[node_index as usize];
        node.left = left_child;
        node.right = right_child;
        node_index
    }

    /// Marks `node_index` as a leaf covering `count` triangles at `base`.
    fn set_leaf(&mut self, node_index: u32, base: usize, count: usize) {
        let node = &mut self.nodes[node_index as usize];
        node.internal = false;
        node.left = base as u32;
        node.right = count as u32;
    }
}

/// A LIFO stack for BVH traversal.
///
/// Balanced trees never exceed [`STACK_CAPACITY`] and allocate nothing;
/// pathological trees spill into a `Vec`.
struct TraversalStack {
    fixed: [u32; STACK_CAPACITY],
    len: usize,
    overflow: Vec<u32>,
}

impl TraversalStack {
    fn new() -> Self {
        Self {
            fixed: [0; STACK_CAPACITY],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, node: u32) {
        if self.len < STACK_CAPACITY {
            self.fixed[self.len] = node;
            self.len += 1;
        } else {
            self.overflow.push(node);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        if let Some(node) = self.overflow.pop() {
            return Some(node);
        }
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.fixed[self.len])
    }
}

/// Returns the centroid of `positions`.
#[inline]
fn centroid_of(positions: &[Vector3; 3]) -> [f32; 3] {
    [
        (positions[0].x + positions[1].x + positions[2].x) / 3.0,
        (positions[0].y + positions[1].y + positions[2].y) / 3.0,
        (positions[0].z + positions[1].z + positions[2].z) / 3.0,
    ]
}

/// Returns the SAH bin of `centroid` along the split axis.
#[inline]
fn bin_of(centroid: f32, min: f32, inv_extent: f32, bins: f32) -> usize {
    let bin = ((centroid - min) * inv_extent * bins) as usize;
    if bin >= SAH_BINS {
        SAH_BINS - 1
    } else {
        bin
    }
}

/// Returns the union of `a` and `b`.
#[inline]
fn merge_box(a: Box3, b: Box3) -> Box3 {
    Box3 {
        min: Vector3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        max: Vector3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    }
}

/// Inflates `bounds` by a relative [`AABB_EPSILON`] margin.
#[inline]
fn inflate(bounds: &mut Box3) {
    let d = bounds.max - bounds.min;
    let extent = d.x.max(d.y).max(d.z);
    let eps = extent * AABB_EPSILON;
    bounds.min.x -= eps;
    bounds.min.y -= eps;
    bounds.min.z -= eps;
    bounds.max.x += eps;
    bounds.max.y += eps;
    bounds.max.z += eps;
}

/// Returns the surface area of `bounds` (zero for an empty box).
#[inline]
fn surface_area(bounds: &Box3) -> f32 {
    let d = bounds.max - bounds.min;
    let x = d.x.max(0.0);
    let y = d.y.max(0.0);
    let z = d.z.max(0.0);
    2.0 * (x * y + y * z + z * x)
}

/// Slab-method ray/AABB intersection, returning the `(t_near, t_far)` interval.
#[inline]
fn intersect_aabb(ray: &Ray, bounds: &Box3, t_min: f32, t_max: f32) -> Option<(f32, f32)> {
    let mut tmin = t_min;
    let mut tmax = t_max;
    if !slab(
        ray.origin.x,
        ray.direction.x,
        bounds.min.x,
        bounds.max.x,
        &mut tmin,
        &mut tmax,
    ) {
        return None;
    }
    if !slab(
        ray.origin.y,
        ray.direction.y,
        bounds.min.y,
        bounds.max.y,
        &mut tmin,
        &mut tmax,
    ) {
        return None;
    }
    if !slab(
        ray.origin.z,
        ray.direction.z,
        bounds.min.z,
        bounds.max.z,
        &mut tmin,
        &mut tmax,
    ) {
        return None;
    }
    Some((tmin, tmax))
}

/// Intersects one axis-aligned slab, updating the running `t` interval.
#[inline]
fn slab(
    origin: f32,
    direction: f32,
    min: f32,
    max: f32,
    tmin: &mut f32,
    tmax: &mut f32,
) -> bool {
    let inv = 1.0 / direction;
    let mut t1 = (min - origin) * inv;
    let mut t2 = (max - origin) * inv;
    if t1 > t2 {
        std::mem::swap(&mut t1, &mut t2);
    }
    *tmin = tmin.max(t1);
    *tmax = tmax.min(t2);
    *tmin <= *tmax
}

#[cfg(test)]
mod tests {
    #![allow(unused_results)]
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use crate::attributes::Attribute;
    use three_math::Ray;

    /// A CCW quad in the `z = 0` plane: 4 vertices, 6 indices.
    fn quad() -> BufferGeometry {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::f32(
                vec![
                    0.0, 0.0, 0.0, //
                    1.0, 0.0, 0.0, //
                    1.0, 1.0, 0.0, //
                    0.0, 1.0, 0.0,
                ],
                3,
            ),
        );
        geometry.set_index_from_slice(&[0, 1, 2, 0, 2, 3]);
        geometry
    }

    /// A `n x n` grid of unit quads in the `z = 0` plane.
    fn grid(n: u32) -> BufferGeometry {
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                positions.push(x as f32);
                positions.push(y as f32);
                positions.push(0.0);
            }
        }
        let stride = n + 1;
        for y in 0..n {
            for x in 0..n {
                let a = y * stride + x;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(positions, 3));
        geometry.set_index_from_slice(&indices);
        geometry
    }

    /// Brute-force closest hit over `triangles`, for cross-checking.
    fn brute_force(triangles: &[BvhTriangle], ray: &Ray) -> Option<(u32, f32, Vector3)> {
        let mut best: Option<(u32, f32, Vector3)> = None;
        for tri in triangles {
            let Some(point) =
                ray.intersect_triangle(&tri.positions[0], &tri.positions[1], &tri.positions[2], false)
            else {
                continue;
            };
            let t = (point - ray.origin).dot(&ray.direction) / ray.direction.dot(&ray.direction);
            if best.is_none_or(|(_, best_t, _)| t < best_t) {
                best = Some((tri.triangle, t, point));
            }
        }
        best
    }

    #[test]
    fn bvh_build_empty() {
        let geometry = BufferGeometry::new();
        let bvh = Bvh::build(&geometry);
        assert!(bvh.is_empty());
        assert_eq!(bvh.triangle_count(), 0);
        assert!(bvh.nodes.is_empty());
        assert!(bvh.triangles.is_empty());
        let ray = Ray::new(Vector3::new(0.0, 0.0, 1.0), Vector3::NEG_UNIT_Z);
        let mut range = 0.0..f32::INFINITY;
        assert!(bvh.intersect(&ray, &mut range).is_none());
    }

    #[test]
    fn bvh_quad_hit() {
        let geometry = quad();
        let bvh = Bvh::build(&geometry);
        assert!(!bvh.is_empty());
        assert_eq!(bvh.triangle_count(), 2);
        assert!(!bvh.nodes.is_empty());

        let ray = Ray::new(Vector3::new(0.25, 0.25, 1.0), Vector3::NEG_UNIT_Z);
        let mut range = 0.0..f32::INFINITY;
        let hit = bvh.intersect(&ray, &mut range).expect("ray hits the quad");
        assert!((hit.t - 1.0).abs() < 1e-5, "t = {}", hit.t);
        assert!((range.end - hit.t).abs() < 1e-6);
        // Barycentric coordinates sum to one.
        let bary = hit.barycentric;
        assert!((bary.x + bary.y + bary.z - 1.0).abs() < 1e-5);
        assert!(bary.x >= 0.0 && bary.y >= 0.0 && bary.z >= 0.0);
        // The hit point is (0.25, 0.25, 0).
        let point = ray.at(hit.t);
        assert!((point.x - 0.25).abs() < 1e-5);
        assert!((point.y - 0.25).abs() < 1e-5);
        assert!(point.z.abs() < 1e-5);
    }

    #[test]
    fn bvh_miss() {
        let geometry = quad();
        let bvh = Bvh::build(&geometry);
        let ray = Ray::new(Vector3::new(5.0, 5.0, 1.0), Vector3::NEG_UNIT_Z);
        let mut range = 0.0..f32::INFINITY;
        assert!(bvh.intersect(&ray, &mut range).is_none());
        // Pointing away from the quad.
        let ray = Ray::new(Vector3::new(0.25, 0.25, -1.0), Vector3::NEG_UNIT_Z);
        assert!(bvh.intersect(&ray, &mut range).is_none());
    }

    #[test]
    fn bvh_t_range_prunes() {
        let geometry = quad();
        let bvh = Bvh::build(&geometry);
        let ray = Ray::new(Vector3::new(0.25, 0.25, 1.0), Vector3::NEG_UNIT_Z);
        // The hit is at t = 1; a range that ends before it must miss.
        let mut range = 0.0..0.5;
        assert!(bvh.intersect(&ray, &mut range).is_none());
        // A range that starts after the hit must miss.
        let mut range = 2.0..f32::INFINITY;
        assert!(bvh.intersect(&ray, &mut range).is_none());
        // A range that contains the hit succeeds.
        let mut range = 0.5..2.0;
        let hit = bvh.intersect(&ray, &mut range).expect("hit");
        assert!((hit.t - 1.0).abs() < 1e-5);
    }

    #[test]
    fn bvh_backface_culling() {
        let geometry = quad();
        let bvh = Bvh::build(&geometry);
        // From behind the quad, looking towards +Z.
        let ray = Ray::new(Vector3::new(0.25, 0.25, -1.0), Vector3::UNIT_Z);

        let mut range = 0.0..f32::INFINITY;
        assert!(
            bvh.intersect_side(&ray, &mut range, RaycastSide::Front).is_none(),
            "front side must cull the back face"
        );
        let mut range = 0.0..f32::INFINITY;
        let back = bvh
            .intersect_side(&ray, &mut range, RaycastSide::Back)
            .expect("back side must hit");
        assert!((back.t - 1.0).abs() < 1e-5);
        let mut range = 0.0..f32::INFINITY;
        let double = bvh
            .intersect_side(&ray, &mut range, RaycastSide::Double)
            .expect("double side must hit");
        assert!((double.t - 1.0).abs() < 1e-5);
    }

    #[test]
    fn bvh_non_indexed() {
        let indexed = quad();
        let non_indexed = indexed.to_non_indexed();
        let indexed_bvh = Bvh::build(&indexed);
        let non_indexed_bvh = Bvh::build(&non_indexed);
        assert_eq!(indexed_bvh.triangle_count(), 2);
        assert_eq!(non_indexed_bvh.triangle_count(), 2);

        let ray = Ray::new(Vector3::new(0.75, 0.25, 1.0), Vector3::NEG_UNIT_Z);
        let mut a = 0.0..f32::INFINITY;
        let mut b = 0.0..f32::INFINITY;
        let left = indexed_bvh.intersect(&ray, &mut a);
        let right = non_indexed_bvh.intersect(&ray, &mut b);
        assert!(left.is_some() && right.is_some());
        let (left, right) = (left.unwrap(), right.unwrap());
        assert!((left.t - right.t).abs() < 1e-6);
        assert!((left.barycentric.x - right.barycentric.x).abs() < 1e-5);
        assert!((left.barycentric.y - right.barycentric.y).abs() < 1e-5);
    }

    /// Asserts that `hit` is the closest hit and that its triangle contains
    /// the hit point. The triangle *index* is not compared: shared edges and
    /// corners are ambiguous (two triangles tie at the same `t`), so only the
    /// geometry of the hit is checked.
    fn assert_closest(
        triangles: &[BvhTriangle],
        ray: &Ray,
        expected: Option<(u32, f32, Vector3)>,
        actual: Option<BoundsTreeHit>,
        context: &str,
    ) {
        match (expected, actual) {
            (None, None) => {}
            (Some((_, t, point)), Some(hit)) => {
                assert!((t - hit.t).abs() < 1e-4, "t mismatch {context}: {t} vs {}", hit.t);
                let actual_point = ray.at(hit.t);
                assert!(
                    (point - actual_point).dot(&(point - actual_point)) < 1e-8,
                    "point mismatch {context}"
                );
                let tri = &triangles[hit.triangle as usize];
                let bary = get_barycoord(
                    &actual_point,
                    &tri.positions[0],
                    &tri.positions[1],
                    &tri.positions[2],
                )
                .expect("non-degenerate triangle");
                // A shared-edge tie can land a few ulps outside the reported
                // triangle, so allow a small epsilon.
                let eps = 1e-5;
                assert!(
                    bary.x >= -eps && bary.y >= -eps && bary.z >= -eps,
                    "reported triangle does not contain the hit point {context}: {bary:?}"
                );
            }
            (expected, actual) => panic!("mismatch {context}: {expected:?} vs {actual:?}"),
        }
    }

    #[test]
    fn bvh_grid_matches_brute_force() {
        let geometry = grid(10);
        let bvh = Bvh::build(&geometry);
        let triangles = geometry_triangles(&geometry);
        assert_eq!(bvh.triangle_count(), triangles.len());
        assert_eq!(bvh.triangle_count(), 200);

        // Rays straight down -Z at a spread of (x, y) positions. The offsets
        // keep every ray off the cell edges and diagonals.
        for y in 0..20 {
            for x in 0..20 {
                let px = x as f32 * 0.5 + 0.3;
                let py = y as f32 * 0.5 + 0.7;
                let ray = Ray::new(Vector3::new(px, py, 3.0), Vector3::NEG_UNIT_Z);
                let expected = brute_force(&triangles, &ray);
                let mut range = 0.0..f32::INFINITY;
                let actual = bvh.intersect(&ray, &mut range);
                assert_closest(&triangles, &ray, expected, actual, &format!("at ({px}, {py})"));
            }
        }
    }

    #[test]
    fn bvh_oblique_rays_match_brute_force() {
        let geometry = grid(6);
        let bvh = Bvh::build(&geometry);
        let triangles = geometry_triangles(&geometry);

        // Oblique rays from a point above the grid towards the origin.
        for i in 0..40 {
            let angle = i as f32 * 0.1;
            let origin = Vector3::new(angle.sin() * 4.0, 3.0, angle.cos() * 4.0);
            let direction = (Vector3::ZERO - origin).normalize();
            let ray = Ray::new(origin, direction);
            let expected = brute_force(&triangles, &ray);
            let mut range = 0.0..f32::INFINITY;
            let actual = bvh.intersect(&ray, &mut range);
            assert_closest(&triangles, &ray, expected, actual, &format!("at angle {angle}"));
        }
    }

    #[test]
    fn bvh_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Bvh>();
        assert_send_sync::<BvhNode>();
        assert_send_sync::<BvhTriangle>();
    }

    #[test]
    fn bvh_compute_bounds_tree_stores_and_invalidates() {
        let mut geometry = quad();
        assert!(geometry.bounds_tree.is_none());
        let bvh = geometry.compute_bounds_tree();
        assert_eq!(bvh.triangle_count(), 2);
        assert!(geometry.bounds_tree.is_some());
        assert_eq!(geometry.bounds_tree.as_ref().unwrap().triangle_count(), 2);

        // Mutating the position attribute invalidates the tree.
        geometry.translate(1.0, 0.0, 0.0);
        assert!(geometry.bounds_tree.is_none());

        // Re-building after a mutation works.
        let bvh = geometry.compute_bounds_tree();
        assert_eq!(bvh.triangle_count(), 2);
        let ray = Ray::new(Vector3::new(1.25, 0.25, 1.0), Vector3::NEG_UNIT_Z);
        let mut range = 0.0..f32::INFINITY;
        let hit = bvh.intersect(&ray, &mut range).expect("translated quad");
        assert!((hit.t - 1.0).abs() < 1e-5);
    }

    #[test]
    fn bvh_geometry_raycast_trait() {
        let mut geometry = quad();
        geometry.compute_bounding_box();
        geometry.compute_bounding_sphere();
        let _ = geometry.compute_bounds_tree();

        assert_eq!(geometry.vertex_count(), 4);
        assert_eq!(geometry.index_count(), 6);
        assert_eq!(geometry.draw_count(), 6);
        assert_eq!(geometry.position(0), Some(Vector3::ZERO));
        assert_eq!(geometry.position(4), None);
        assert_eq!(geometry.normal(0), None);
        assert_eq!(geometry.uv(0), None);
        assert_eq!(
            <BufferGeometry as GeometryRaycast>::index(&geometry, 0),
            Some(0)
        );
        assert_eq!(
            <BufferGeometry as GeometryRaycast>::index(&geometry, 6),
            None
        );
        assert!(geometry.bounding_box().is_some());
        assert!(geometry.bounding_sphere().is_some());
        assert_eq!(geometry.group_count(), 0);
        assert!(geometry.group(0).is_none());
        assert!(geometry.bounds_tree().is_some());
    }

    #[test]
    fn bvh_builds_a_binary_tree() {
        let geometry = grid(10); // 200 triangles
        let bvh = Bvh::build(&geometry);
        // 200 triangles with a leaf size of 4 need at least 50 leaves and
        // therefore at least 49 internal nodes.
        assert!(bvh.nodes.len() >= 99, "nodes = {}", bvh.nodes.len());
        assert!(
            bvh.nodes[0].internal,
            "a 200-triangle grid must be split at the root"
        );

        // Every triangle appears in exactly one leaf range.
        let mut seen = vec![0u32; bvh.triangle_count()];
        for node in &bvh.nodes {
            if !node.internal {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for count in &mut seen[start..end] {
                    *count += 1;
                }
            }
        }
        assert!(seen.iter().all(|&count| count == 1));
    }

    #[test]
    fn bvh_traversal_stack_spills_and_pops_in_lifo_order() {
        let mut stack = TraversalStack::new();
        assert_eq!(stack.pop(), None);
        for node in 0..130u32 {
            stack.push(node);
        }
        assert_eq!(stack.len, STACK_CAPACITY);
        assert_eq!(stack.overflow.len(), 130 - STACK_CAPACITY);
        for node in (0..130u32).rev() {
            assert_eq!(stack.pop(), Some(node));
        }
        assert_eq!(stack.pop(), None);

        // Interleaved pop/push across the fixed/overflow boundary preserves
        // strict LIFO ordering.
        let mut stack = TraversalStack::new();
        for node in 0..70u32 {
            stack.push(node);
        }
        for _ in 0..5 {
            let _ = stack.pop();
        }
        stack.push(1000);
        stack.push(1001);
        assert_eq!(stack.pop(), Some(1001));
        assert_eq!(stack.pop(), Some(1000));
        assert_eq!(stack.pop(), Some(64));
        for node in (0..64u32).rev() {
            assert_eq!(stack.pop(), Some(node));
        }
        assert_eq!(stack.pop(), None);
    }

    #[test]
    fn bvh_stress_matches_brute_force_on_deep_grid() {
        let geometry = grid(30); // 1800 triangles
        let bvh = Bvh::build(&geometry);
        assert_eq!(bvh.triangle_count(), 1800);
        let triangles = geometry_triangles(&geometry);

        // Check the tree depth fits the inline traversal stack for this grid.
        fn depth(nodes: &[BvhNode], index: usize) -> usize {
            let node = &nodes[index];
            if node.internal {
                1 + depth(nodes, node.left as usize).max(depth(nodes, node.right as usize))
            } else {
                1
            }
        }
        assert!(depth(&bvh.nodes, 0) <= STACK_CAPACITY);

        for i in 0..60 {
            let f = i as f32;
            let ray = Ray::new(
                Vector3::new(0.37 + f * 0.49, 0.61 + f * 0.23, 4.0),
                Vector3::new(-0.13 + f * 0.01, -0.07, -1.0),
            );
            let expected = brute_force(&triangles, &ray);
            let mut range = 0.0..f32::INFINITY;
            let actual = bvh.intersect(&ray, &mut range);
            assert_closest(&triangles, &ray, expected, actual, &format!("stress ray {i}"));
        }
    }

    #[test]
    fn bvh_degenerate_and_non_finite_inputs_do_not_panic() {
        // Empty position attribute (0 vertices) produces an empty tree.
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(Vec::new(), 3));
        geometry.set_index_from_slice(&[]);
        let bvh = Bvh::build(&geometry);
        assert!(bvh.is_empty());
        assert_eq!(bvh.triangle_count(), 0);

        // Degenerate (zero-area, collinear) triangles never produce a hit.
        let mut degenerate = BufferGeometry::new();
        degenerate.set_attribute(
            "position",
            Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0], 3),
        );
        let bvh = Bvh::build(&degenerate);
        assert_eq!(bvh.triangle_count(), 1);
        let ray = Ray::new(Vector3::new(1.0, 1.0, 0.0), Vector3::NEG_UNIT_Z);
        let mut range = 0.0..f32::INFINITY;
        assert!(bvh.intersect(&ray, &mut range).is_none());

        // NaN/Inf vertices, zero-length directions and invalid ranges return
        // None without panicking.
        let mut nan_geo = BufferGeometry::new();
        nan_geo.set_attribute(
            "position",
            Attribute::f32(vec![f32::NAN, 0.0, 0.0, 1.0, f32::INFINITY, 0.0, 0.0, 1.0, 0.0], 3),
        );
        let nan_bvh = Bvh::build(&nan_geo);
        for ray in [
            Ray::new(Vector3::new(0.2, 0.2, 1.0), Vector3::ZERO),
            Ray::new(Vector3::new(f32::NAN, 0.0, 0.0), Vector3::NEG_UNIT_Z),
            Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(f32::INFINITY, 0.0, 0.0)),
        ] {
            let mut range = 0.0..f32::INFINITY;
            let _ = nan_bvh.intersect(&ray, &mut range);
        }
        let ray = Ray::new(Vector3::new(0.25, 0.25, 1.0), Vector3::NEG_UNIT_Z);
        for mut range in [0.0..0.0, 0.0..f32::NAN, f32::INFINITY..0.0] {
            let _ = bvh.intersect(&ray, &mut range);
        }
        // A ray with zero direction through a finite geometry must not hit.
        let zero_ray = Ray::new(Vector3::new(0.25, 0.25, 0.0), Vector3::ZERO);
        let mut range = 0.0..f32::INFINITY;
        assert!(bvh.intersect(&zero_ray, &mut range).is_none());
    }

    /// A/B micro-benchmark: inline traversal stack vs a heap `Vec<u32>` stack
    /// implementing the identical front-to-back traversal. Run with:
    /// `cargo test -p three-geometries --release bvh_traversal_micro_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "micro-benchmark; run explicitly in release mode"]
    fn bvh_traversal_micro_bench() {
        use std::time::Instant;

        fn vec_stack_intersect(bvh: &Bvh, ray: &Ray) -> Option<BoundsTreeHit> {
            let root = bvh.nodes.first()?;
            let near = 0.0f32;
            let far = f32::INFINITY;
            intersect_aabb(ray, &root.bounds, near, far)?;
            let mut best_t = far;
            let mut best = None;
            let mut stack: Vec<u32> = Vec::new();
            stack.push(0);
            while let Some(node_index) = stack.pop() {
                let Some(node) = bvh.nodes.get(node_index as usize) else {
                    continue;
                };
                if node.internal {
                    let (Some(left), Some(right)) = (
                        bvh.nodes.get(node.left as usize),
                        bvh.nodes.get(node.right as usize),
                    ) else {
                        continue;
                    };
                    let left_hit = intersect_aabb(ray, &left.bounds, near, best_t);
                    let right_hit = intersect_aabb(ray, &right.bounds, near, best_t);
                    match (left_hit, right_hit) {
                        (Some((ln, _)), Some((rn, _))) => {
                            if ln < rn {
                                stack.push(node.right);
                                stack.push(node.left);
                            } else {
                                stack.push(node.left);
                                stack.push(node.right);
                            }
                        }
                        (Some(_), None) => stack.push(node.left),
                        (None, Some(_)) => stack.push(node.right),
                        (None, None) => {}
                    }
                } else {
                    let start = node.left as usize;
                    let end = start.saturating_add(node.right as usize);
                    for index in start..end.min(bvh.triangles.len()) {
                        let Some(tri) = bvh.triangles.get(index) else {
                            continue;
                        };
                        let (a, b, c) = (tri.positions[0], tri.positions[1], tri.positions[2]);
                        let Some(point) =
                            ray.intersect_triangle(&a, &b, &c, false)
                        else {
                            continue;
                        };
                        let d2 = ray.direction.dot(&ray.direction);
                        let t = (point - ray.origin).dot(&ray.direction) / d2;
                        if t < near || t > best_t {
                            continue;
                        }
                        let Some(barycentric) = get_barycoord(&point, &a, &b, &c) else {
                            continue;
                        };
                        best_t = t;
                        best = Some(BoundsTreeHit {
                            triangle: tri.triangle,
                            vertices: tri.vertices,
                            t,
                            barycentric,
                        });
                    }
                }
            }
            best
        }

        let geometry = grid(40); // 3200 triangles
        let bvh = Bvh::build(&geometry);
        let rays: Vec<Ray> = (0..2048)
            .map(|i| {
                let f = i as f32;
                Ray::new(
                    Vector3::new((f * 0.731).sin() * 20.0 + 20.0, (f * 0.317).cos() * 20.0 + 20.0, 30.0),
                    Vector3::new((f * 0.13).sin() * 0.1, (f * 0.17).cos() * 0.1, -1.0),
                )
            })
            .collect();

        let mut hits = 0usize;
        for ray in &rays {
            let mut range = 0.0..f32::INFINITY;
            if bvh.intersect(ray, &mut range).is_some() {
                hits += 1;
            }
        }
        assert!(hits > 0);

        let rounds = 20;
        let start = Instant::now();
        let mut checksum = 0u32;
        for _ in 0..rounds {
            for ray in &rays {
                let mut range = 0.0..f32::INFINITY;
                if let Some(hit) = bvh.intersect(ray, &mut range) {
                    checksum = checksum.wrapping_add(hit.triangle);
                }
            }
        }
        let inline = start.elapsed();

        let start = Instant::now();
        let mut checksum2 = 0u32;
        for _ in 0..rounds {
            for ray in &rays {
                if let Some(hit) = vec_stack_intersect(&bvh, ray) {
                    checksum2 = checksum2.wrapping_add(hit.triangle);
                }
            }
        }
        let heap = start.elapsed();
        assert_eq!(checksum, checksum2);

        let total = (rounds * rays.len()) as f64;
        println!(
            "BVH traversal micro-benchmark ({} rays/round x {} rounds, {} tris): inline={:.1} ns/ray heap_vec={:.1} ns/ray speedup={:.2}x",
            rays.len(),
            rounds,
            3200,
            inline.as_nanos() as f64 / total,
            heap.as_nanos() as f64 / total,
            heap.as_nanos() as f64 / inline.as_nanos().max(1) as f64,
        );
    }

    #[test]
    fn bvh_groups_report_material_index() {
        let mut geometry = quad();
        geometry.add_group(0, 3, 7);
        geometry.add_group(3, 3, 9);
        let _ = geometry.compute_bounds_tree();
        assert_eq!(geometry.group_count(), 2);
        let first = geometry.group(0).expect("group 0");
        assert_eq!((first.start, first.count, first.material_index), (0, 3, 7));
        let second = geometry.group(1).expect("group 1");
        assert_eq!((second.start, second.count, second.material_index), (3, 3, 9));
        assert!(geometry.group(2).is_none());
    }
}
