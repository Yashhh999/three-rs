//! `BufferGeometry` — 1:1 Rust port of Three.js r188 `src/core/BufferGeometry.js`.
//!
//! A geometry holds a map of named [`Attribute`]s, an optional [`IndexArray`],
//! morph attributes, draw groups and lazily-computed bounds. All attribute
//! storage is `bytemuck::Pod`, so a whole geometry can be uploaded to `wgpu`
//! with a handful of `queue.write_buffer` calls.
//!
//! # Numerical parity
//!
//! Every algorithm mirrors the JavaScript source operation-for-operation,
//! including its quirks:
//!
//! * `compute_vertex_normals` accumulates `(C - B) × (A - B)` (not the more
//!   common `(B - A) × (C - A)`), then normalizes with `length() || 1`.
//! * `compute_bounding_box` / `compute_bounding_sphere` process morph
//!   attributes with the `morphTargetsRelative` add-then-expand trick.
//! * `compute_tangents` uses the Terathon per-vertex tangent algorithm with
//!   Gram-Schmidt orthogonalization and the degenerate-UV fallback.
//! * `Math.min` / `Math.max` NaN propagation is reproduced by [`js_min`] /
//!   [`js_max`] (Rust's `f32::min` / `f32::max` ignore NaN).
//!
//! # Differences from the JavaScript source
//!
//! * `EventDispatcher` is not ported; `dispose()` is a no-op.
//! * `indirect` / `indirectOffset` (WebGPU indirect draws) are omitted.
//! * `toJSON` is omitted (no `serde` dependency in this crate).
//! * `lookAt` is omitted (it needs `three_core::Object3D`).
//! * `userData` is the crate-local JSON-like [`Value`] enum.
//! * `drawRange.count` uses `u32::MAX` for the JavaScript `Infinity`.
//! * `uuid` / `name` / `morphTargetsRelative` / `_transformed` are exposed as
//!   public fields (`transformed` is the snake_case `_transformed`).

#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::float_cmp)]
#![allow(clippy::float_cmp_const)]
#![allow(clippy::imprecise_flops)]
#![allow(clippy::suboptimal_flops)]
#![allow(clippy::op_ref)]
#![allow(clippy::multiple_inherent_impl)]
// The frozen workspace lints allow these, but `cargo clippy -- -D warnings`
// overrides workspace-level allows; restate them at the source level.
#![allow(clippy::too_many_lines)] // `compute_tangents` is a 1:1 port of a long JS function.
#![allow(clippy::similar_names)] // `p_ax` / `p_ay` / `p_az` mirror the JS local names.
#![allow(clippy::manual_midpoint, reason = "JS parity: (min + max) * 0.5")]

use std::collections::{HashMap, HashSet};

use bytemuck::Pod;
use thiserror::Error;
use three_math::{Box3, Matrix4, Quaternion, Sphere, Vector3, generate_uuid};

use crate::attributes::Attribute;
use crate::buffer_attribute::{BufferAttribute, Usage, normal_matrix_from_matrix4, normalize_vec};
use crate::bvh::Bvh;

/// Errors produced by [`BufferGeometry`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GeoError {
    /// A required attribute (`index`, `position`, `normal`, `uv`, ...) is absent.
    #[error("BufferGeometry: missing required attribute '{0}'")]
    MissingAttribute(String),
    /// Two attributes that must share an item size do not.
    #[error("BufferGeometry: attribute '{name}' has item size {found}, expected {expected}")]
    ItemSizeMismatch {
        /// The attribute name.
        name: String,
        /// The found item size.
        found: u32,
        /// The expected item size.
        expected: u32,
    },
    /// Two attributes that must share a variant / normalization flag do not.
    #[error("BufferGeometry: attribute '{name}' has type {found}, expected {expected}")]
    AttributeTypeMismatch {
        /// The attribute name.
        name: String,
        /// The found variant name.
        found: &'static str,
        /// The expected variant name.
        expected: &'static str,
    },
    /// An index is larger than the referenced attribute count.
    #[error("BufferGeometry: index {index} out of range for attribute with count {count}")]
    IndexOutOfRange {
        /// The offending index.
        index: u32,
        /// The attribute count.
        count: u32,
    },
    /// The geometries being merged do not expose the same attribute names.
    #[error("BufferGeometry: cannot merge geometries with different attribute sets")]
    AttributeSetMismatch,
    /// One geometry is indexed and the other is not.
    #[error("BufferGeometry: cannot merge indexed and non-indexed geometries")]
    IndexStateMismatch,
    /// Interleaved attributes with different stride/offset cannot be merged.
    #[error("BufferGeometry: cannot merge interleaved attributes with different stride/offset")]
    InterleavedMergeUnsupported,
    /// A catch-all for geometry errors not covered by the variants above.
    #[error("BufferGeometry: {0}")]
    Other(String),
}

/// Convenience alias for geometry results.
pub type GeoResult<T> = Result<T, GeoError>;

/// A draw group: a contiguous index/vertex range rendered with one material.
///
/// Mirrors the `{ start, count, materialIndex }` objects pushed by
/// `BufferGeometry.addGroup`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Group {
    /// The first element in this draw call (vertex for non-indexed, index
    /// offset for indexed geometry).
    pub start: u32,
    /// The number of vertices (non-indexed) or indices (indexed) in the group.
    pub count: u32,
    /// The material array index to use.
    pub material_index: u32,
}

impl Group {
    /// Constructs a new draw group.
    #[must_use]
    pub const fn new(start: u32, count: u32, material_index: u32) -> Self {
        Self {
            start,
            count,
            material_index,
        }
    }
}

/// The index buffer of a [`BufferGeometry`].
///
/// Mirrors the JavaScript `Uint16BufferAttribute` / `Uint32BufferAttribute`
/// choice: [`IndexArray::from_slice`] picks `U32` when any value is
/// `>= 65535` (the `PRIMITIVE_RESTART_FIXED_INDEX` account from
/// `arrayNeedsUint32`).
#[derive(Clone, Debug, PartialEq)]
pub enum IndexArray {
    /// A `u16` index buffer.
    U16(BufferAttribute<u16>),
    /// A `u32` index buffer.
    U32(BufferAttribute<u32>),
}

impl IndexArray {
    /// Constructs a `U16` index buffer.
    #[must_use]
    pub fn from_u16(attribute: BufferAttribute<u16>) -> Self {
        Self::U16(attribute)
    }

    /// Constructs a `U32` index buffer.
    #[must_use]
    pub fn from_u32(attribute: BufferAttribute<u32>) -> Self {
        Self::U32(attribute)
    }

    /// Builds an index buffer from `values`, choosing `U16` or `U32`.
    #[must_use]
    pub fn from_slice(values: &[u32]) -> Self {
        if array_needs_uint32(values) {
            Self::U32(BufferAttribute::new(values.to_vec(), 1))
        } else {
            Self::U16(BufferAttribute::new(
                values.iter().map(|&v| v as u16).collect(),
                1,
            ))
        }
    }

    /// Builds an index buffer from `values`, choosing `U16` or `U32`.
    #[must_use]
    pub fn from_vec(values: Vec<u32>) -> Self {
        Self::from_slice(&values)
    }

    /// The number of indices.
    #[must_use]
    pub fn count(&self) -> u32 {
        match self {
            Self::U16(a) => a.count(),
            Self::U32(a) => a.count(),
        }
    }

    /// The item size (always `1`).
    #[must_use]
    pub const fn item_size(&self) -> u32 {
        1
    }

    /// Returns `true` for [`IndexArray::U32`].
    #[must_use]
    pub const fn is_u32(&self) -> bool {
        matches!(self, Self::U32(_))
    }

    /// Returns the raw index at `index`.
    ///
    /// # Panics
    /// Panics if `index` is out of range.
    #[must_use]
    pub fn get(&self, index: u32) -> u32 {
        match self {
            Self::U16(a) => a.array[index as usize] as u32,
            Self::U32(a) => a.array[index as usize],
        }
    }

    /// Alias of [`IndexArray::get`] matching `BufferAttribute.getX`.
    ///
    /// # Panics
    /// Panics if `index` is out of range.
    #[must_use]
    pub fn get_x(&self, index: u32) -> u32 {
        self.get(index)
    }

    /// Sets the raw index at `index` (truncating for `U16`).
    ///
    /// # Panics
    /// Panics if `index` is out of range.
    pub fn set(&mut self, index: u32, value: u32) {
        match self {
            Self::U16(a) => a.array[index as usize] = value as u16,
            Self::U32(a) => a.array[index as usize] = value,
        }
    }

    /// Returns the indices as `u32` values.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::U16(a) => a.array.iter().map(|&v| v as u32).collect(),
            Self::U32(a) => a.array.clone(),
        }
    }

    /// Returns the raw bytes of the underlying array.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::U16(a) => a.as_bytes(),
            Self::U32(a) => a.as_bytes(),
        }
    }

    /// The number of scalar components in the underlying array.
    #[must_use]
    pub fn array_len(&self) -> usize {
        match self {
            Self::U16(a) => a.array.len(),
            Self::U32(a) => a.array.len(),
        }
    }

    /// Returns the attribute version.
    #[must_use]
    pub fn version(&self) -> u32 {
        match self {
            Self::U16(a) => a.version,
            Self::U32(a) => a.version,
        }
    }

    /// Flags the index buffer as changed.
    pub fn needs_update(&mut self) {
        match self {
            Self::U16(a) => a.needs_update(),
            Self::U32(a) => a.needs_update(),
        }
    }

    /// Returns the intended usage pattern.
    #[must_use]
    pub fn usage(&self) -> Usage {
        match self {
            Self::U16(a) => a.usage,
            Self::U32(a) => a.usage,
        }
    }

    /// Sets the intended usage pattern.
    pub fn set_usage(&mut self, usage: Usage) {
        match self {
            Self::U16(a) => {
                let _ = a.set_usage(usage);
            }
            Self::U32(a) => {
                let _ = a.set_usage(usage);
            }
        }
    }

    /// Adds a GPU update range (in scalar components).
    pub fn add_update_range(&mut self, start: u32, count: u32) {
        match self {
            Self::U16(a) => a.add_update_range(start, count),
            Self::U32(a) => a.add_update_range(start, count),
        }
    }

    /// Clears all pending GPU update ranges.
    pub fn clear_update_ranges(&mut self) {
        match self {
            Self::U16(a) => a.clear_update_ranges(),
            Self::U32(a) => a.clear_update_ranges(),
        }
    }

    /// Returns a new index buffer with `offset` added to every index.
    ///
    /// The result is `U32` when any shifted value no longer fits in `u16`.
    #[must_use]
    pub fn shifted(&self, offset: u32) -> Self {
        match self {
            Self::U16(a) => {
                let mut needs_u32 = false;
                let mut out = Vec::with_capacity(a.array.len());
                for &v in &a.array {
                    let s = (v as u32).wrapping_add(offset);
                    if s > u16::MAX as u32 {
                        needs_u32 = true;
                    }
                    out.push(s);
                }
                if needs_u32 {
                    Self::U32(BufferAttribute::new(out, 1))
                } else {
                    Self::U16(BufferAttribute::new(
                        out.into_iter().map(|v| v as u16).collect(),
                        1,
                    ))
                }
            }
            Self::U32(a) => Self::U32(BufferAttribute::new(
                a.array.iter().map(|&v| v.wrapping_add(offset)).collect(),
                1,
            )),
        }
    }

    /// Returns the inner `U16` attribute, if this is [`IndexArray::U16`].
    #[must_use]
    pub const fn as_u16(&self) -> Option<&BufferAttribute<u16>> {
        match self {
            Self::U16(a) => Some(a),
            Self::U32(_) => None,
        }
    }

    /// Returns the inner `U32` attribute, if this is [`IndexArray::U32`].
    #[must_use]
    pub const fn as_u32(&self) -> Option<&BufferAttribute<u32>> {
        match self {
            Self::U32(a) => Some(a),
            Self::U16(_) => None,
        }
    }
}

/// A JSON-like value used for [`BufferGeometry::user_data`].
///
/// Three.js stores `userData` as a plain object; this crate has no `serde`
/// dependency, so a small self-contained enum is used instead.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64` for full JavaScript number parity).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<Value>),
    /// JSON object.
    Object(HashMap<String, Value>),
}

impl Default for Value {
    fn default() -> Self {
        Self::Object(HashMap::new())
    }
}

impl Value {
    /// A [`Value::Number`].
    #[must_use]
    pub const fn number(value: f64) -> Self {
        Self::Number(value)
    }

    /// A [`Value::Bool`].
    #[must_use]
    pub const fn boolean(value: bool) -> Self {
        Self::Bool(value)
    }

    /// A [`Value::String`].
    #[must_use]
    pub fn string(value: &str) -> Self {
        Self::String(value.to_owned())
    }

    /// An empty [`Value::Object`].
    #[must_use]
    pub fn object() -> Self {
        Self::Object(HashMap::new())
    }

    /// Returns `true` for [`Value::Null`].
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the object map, if this is [`Value::Object`].
    #[must_use]
    pub const fn as_object(&self) -> Option<&HashMap<String, Value>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns the object map, if this is [`Value::Object`].
    #[must_use]
    pub fn as_object_mut(&mut self) -> Option<&mut HashMap<String, Value>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }
}

/// A representation of mesh, line or point geometry.
///
/// See the [module docs](self) for the parity notes.
#[derive(Clone, Debug)]
pub struct BufferGeometry {
    /// The named vertex attributes.
    pub attributes: HashMap<String, Attribute>,
    /// The optional index buffer.
    pub index: Option<IndexArray>,
    /// The morph target attributes, keyed by name.
    pub morph_attributes: HashMap<String, Vec<Attribute>>,
    /// The draw groups.
    pub groups: Vec<Group>,
    /// The lazily-computed bounding box.
    pub bounding_box: Option<Box3>,
    /// The lazily-computed bounding sphere.
    pub bounding_sphere: Option<Sphere>,
    /// The optional SAH bounds tree, built by [`BufferGeometry::compute_bounds_tree`].
    ///
    /// Invalidated (set to `None`) whenever the `position` attribute or the
    /// index buffer is mutated.
    pub bounds_tree: Option<Bvh>,
    /// `(start, count)` of the drawn range; `count == u32::MAX` means `Infinity`.
    pub draw_range: (u32, u32),
    /// Arbitrary user data.
    pub user_data: Value,
    /// When `true`, morph target data is treated as relative offsets.
    pub morph_targets_relative: bool,
    /// The geometry UUID.
    pub uuid: String,
    /// The geometry name.
    pub name: String,
    /// `true` once the geometry has been transformed (upstream `_transformed`).
    pub transformed: bool,
}

impl Default for BufferGeometry {
    fn default() -> Self {
        Self {
            attributes: HashMap::new(),
            index: None,
            morph_attributes: HashMap::new(),
            groups: Vec::new(),
            bounding_box: None,
            bounding_sphere: None,
            bounds_tree: None,
            draw_range: (0, u32::MAX),
            user_data: Value::default(),
            morph_targets_relative: false,
            uuid: generate_uuid(),
            name: String::new(),
            transformed: false,
        }
    }
}

impl BufferGeometry {
    /// Constructs a new, empty geometry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the attribute `name` to `attribute`.
    ///
    /// Replacing the `position` attribute invalidates any bounds tree built by
    /// [`BufferGeometry::compute_bounds_tree`].
    pub fn set_attribute(&mut self, name: &str, attribute: Attribute) {
        if name == "position" {
            self.bounds_tree = None;
        }
        let _ = self.attributes.insert(name.to_owned(), attribute);
    }

    /// Returns the attribute `name`, if present.
    #[must_use]
    pub fn get_attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.get(name)
    }

    /// Returns an exclusive reference to the attribute `name`, if present.
    #[must_use]
    pub fn get_attribute_mut(&mut self, name: &str) -> Option<&mut Attribute> {
        self.attributes.get_mut(name)
    }

    /// Removes and returns the attribute `name`, if present.
    #[must_use]
    pub fn delete_attribute(&mut self, name: &str) -> Option<Attribute> {
        self.attributes.remove(name)
    }

    /// Returns `true` when the attribute `name` is present.
    #[must_use]
    pub fn has_attribute(&self, name: &str) -> bool {
        self.attributes.contains_key(name)
    }

    /// Sets the index buffer.
    ///
    /// Invalidates any bounds tree built by
    /// [`BufferGeometry::compute_bounds_tree`].
    pub fn set_index(&mut self, index: IndexArray) {
        self.bounds_tree = None;
        self.index = Some(index);
    }

    /// Returns the index buffer, if present.
    #[must_use]
    pub const fn index(&self) -> Option<&IndexArray> {
        self.index.as_ref()
    }

    /// Alias of [`BufferGeometry::index`] matching `getIndex`.
    #[must_use]
    pub const fn get_index(&self) -> Option<&IndexArray> {
        self.index.as_ref()
    }

    /// Builds an index buffer from `values` (choosing `U16` or `U32`) and sets it.
    ///
    /// Invalidates any bounds tree built by
    /// [`BufferGeometry::compute_bounds_tree`].
    pub fn set_index_from_slice(&mut self, values: &[u32]) {
        self.bounds_tree = None;
        self.index = Some(IndexArray::from_slice(values));
    }

    /// Builds an index buffer from `values` (choosing `U16` or `U32`) and sets it.
    ///
    /// Invalidates any bounds tree built by
    /// [`BufferGeometry::compute_bounds_tree`].
    pub fn set_index_from_vec(&mut self, values: Vec<u32>) {
        self.bounds_tree = None;
        self.index = Some(IndexArray::from_vec(values));
    }

    /// Sets the draw range `(start, count)`.
    pub fn set_draw_range(&mut self, start: u32, count: u32) {
        self.draw_range = (start, count);
    }

    /// Returns the draw range `(start, count)`.
    #[must_use]
    pub const fn draw_range(&self) -> (u32, u32) {
        self.draw_range
    }

    /// Adds a draw group.
    pub fn add_group(&mut self, start: u32, count: u32, material_index: u32) {
        self.groups.push(Group::new(start, count, material_index));
    }

    /// Removes all draw groups.
    pub fn clear_groups(&mut self) {
        self.groups.clear();
    }

    /// Computes the bounding box from the `position` attribute (and morph
    /// attributes) and stores it in [`BufferGeometry::bounding_box`].
    ///
    /// When the `position` attribute is absent the box is left empty
    /// (`min = +Inf`, `max = -Inf`), matching `Box3.makeEmpty()`.
    pub fn compute_bounding_box(&mut self) {
        let mut box_ = empty_box();
        if let Some(position) = self.attributes.get("position") {
            expand_box_by_attribute(&mut box_, position);
            if let Some(morphs) = self.morph_attributes.get("position") {
                for morph in morphs {
                    let mut morph_box = empty_box();
                    expand_box_by_attribute(&mut morph_box, morph);
                    if self.morph_targets_relative {
                        let min = Vector3::new(
                            box_.min.x + morph_box.min.x,
                            box_.min.y + morph_box.min.y,
                            box_.min.z + morph_box.min.z,
                        );
                        let max = Vector3::new(
                            box_.max.x + morph_box.max.x,
                            box_.max.y + morph_box.max.y,
                            box_.max.z + morph_box.max.z,
                        );
                        expand_box_point(&mut box_, &min);
                        expand_box_point(&mut box_, &max);
                    } else {
                        expand_box_point(&mut box_, &morph_box.min);
                        expand_box_point(&mut box_, &morph_box.max);
                    }
                }
            }
        }
        // Upstream logs an error when the result contains NaN; the value is
        // kept as-is so that the parity is preserved.
        self.bounding_box = Some(box_);
    }

    /// Computes the bounding sphere from the `position` attribute (and morph
    /// attributes) and stores it in [`BufferGeometry::bounding_sphere`].
    ///
    /// When the `position` attribute is absent the sphere is left at
    /// `center = (0, 0, 0)`, `radius = 0`.
    pub fn compute_bounding_sphere(&mut self) {
        let mut sphere = Sphere {
            center: Vector3::ZERO,
            radius: 0.0,
        };
        if let Some(position) = self.attributes.get("position") {
            let mut box_ = empty_box();
            expand_box_by_attribute(&mut box_, position);
            if let Some(morphs) = self.morph_attributes.get("position") {
                for morph in morphs {
                    let mut morph_box = empty_box();
                    expand_box_by_attribute(&mut morph_box, morph);
                    if self.morph_targets_relative {
                        let min = Vector3::new(
                            box_.min.x + morph_box.min.x,
                            box_.min.y + morph_box.min.y,
                            box_.min.z + morph_box.min.z,
                        );
                        let max = Vector3::new(
                            box_.max.x + morph_box.max.x,
                            box_.max.y + morph_box.max.y,
                            box_.max.z + morph_box.max.z,
                        );
                        expand_box_point(&mut box_, &min);
                        expand_box_point(&mut box_, &max);
                    } else {
                        expand_box_point(&mut box_, &morph_box.min);
                        expand_box_point(&mut box_, &morph_box.max);
                    }
                }
            }
            let center = if box_is_empty(&box_) {
                Vector3::ZERO
            } else {
                Vector3::new(
                    (box_.min.x + box_.max.x) * 0.5,
                    (box_.min.y + box_.max.y) * 0.5,
                    (box_.min.z + box_.max.z) * 0.5,
                )
            };
            sphere.center = center;
            let mut max_radius_sq = 0.0f32;
            for i in 0..position.count() {
                let dx = center.x - attribute_component(position, i, 0);
                let dy = center.y - attribute_component(position, i, 1);
                let dz = center.z - attribute_component(position, i, 2);
                max_radius_sq = js_max(max_radius_sq, dx * dx + dy * dy + dz * dz);
            }
            if let Some(morphs) = self.morph_attributes.get("position") {
                for morph in morphs {
                    for j in 0..morph.count() {
                        let mut x = attribute_component(morph, j, 0);
                        let mut y = attribute_component(morph, j, 1);
                        let mut z = attribute_component(morph, j, 2);
                        if self.morph_targets_relative {
                            x += attribute_component(position, j, 0);
                            y += attribute_component(position, j, 1);
                            z += attribute_component(position, j, 2);
                        }
                        let dx = center.x - x;
                        let dy = center.y - y;
                        let dz = center.z - z;
                        max_radius_sq = js_max(max_radius_sq, dx * dx + dy * dy + dz * dz);
                    }
                }
            }
            sphere.radius = max_radius_sq.sqrt();
        }
        self.bounding_sphere = Some(sphere);
    }

    /// Builds a surface-area-heuristic bounding volume hierarchy over the
    /// geometry's triangles and stores it in [`BufferGeometry::bounds_tree`].
    ///
    /// The returned [`Bvh`] is a clone of the stored tree; keep it when you
    /// need a handle that outlives mutable borrows of the geometry. Building
    /// is `O(n log n)` in the number of triangles.
    ///
    /// The tree is invalidated (set to `None`) by any operation that mutates
    /// the `position` attribute or the index buffer.
    pub fn compute_bounds_tree(&mut self) -> Bvh {
        let tree = Bvh::build(self);
        self.bounds_tree = Some(tree.clone());
        // Register the concrete type so `three-core`'s raycaster can recover a
        // `&dyn GeometryRaycast` from the type-erased resource arena.
        three_core::raycaster::register_raycast_type::<BufferGeometry>();
        tree
    }

    /// Computes per-vertex normals.
    ///
    /// Indexed geometry averages the face normals of every face sharing a
    /// vertex; non-indexed geometry assigns the face normal to each of the
    /// triangle's three vertices. Existing normals are zeroed first. The
    /// `normal` attribute is created when absent or the wrong size.
    pub fn compute_vertex_normals(&mut self) {
        let position_count = match self.attributes.get("position") {
            Some(position) => position.count(),
            None => return,
        };
        let needs_normal = match self.attributes.get("normal") {
            Some(normal) => normal.count() != position_count,
            None => true,
        };
        if needs_normal {
            let _ = self.attributes.insert(
                "normal".to_owned(),
                Attribute::f32(vec![0.0; position_count as usize * 3], 3),
            );
        } else if let Some(normal) = self.attributes.get_mut("normal") {
            for i in 0..position_count {
                normal.set_xyz(i, 0.0, 0.0, 0.0);
            }
        }

        // Take the index array out so the loop can borrow `self` mutably for
        // normal accumulation without cloning the index buffer.
        let index = self.index.take();
        if let Some(index) = &index {
            let index_count = index.count();
            let mut i = 0;
            while i + 2 < index_count {
                let v_a = index.get(i);
                let v_b = index.get(i + 1);
                let v_c = index.get(i + 2);
                // Guard malformed index buffers that reference absent vertices.
                if v_a >= position_count || v_b >= position_count || v_c >= position_count {
                    i += 3;
                    continue;
                }
                let (p_ax, p_ay, p_az) = self.position_xyz(v_a);
                let (p_bx, p_by, p_bz) = self.position_xyz(v_b);
                let (p_cx, p_cy, p_cz) = self.position_xyz(v_c);
                // cb = (pC - pB) × (pA - pB)
                let ab_x = p_ax - p_bx;
                let ab_y = p_ay - p_by;
                let ab_z = p_az - p_bz;
                let cb_x = p_cx - p_bx;
                let cb_y = p_cy - p_by;
                let cb_z = p_cz - p_bz;
                let n_x = cb_y * ab_z - cb_z * ab_y;
                let n_y = cb_z * ab_x - cb_x * ab_z;
                let n_z = cb_x * ab_y - cb_y * ab_x;
                self.add_normal(v_a, n_x, n_y, n_z);
                self.add_normal(v_b, n_x, n_y, n_z);
                self.add_normal(v_c, n_x, n_y, n_z);
                i += 3;
            }
        } else {
            let mut i = 0;
            while i + 2 < position_count {
                let (p_ax, p_ay, p_az) = self.position_xyz(i);
                let (p_bx, p_by, p_bz) = self.position_xyz(i + 1);
                let (p_cx, p_cy, p_cz) = self.position_xyz(i + 2);
                let ab_x = p_ax - p_bx;
                let ab_y = p_ay - p_by;
                let ab_z = p_az - p_bz;
                let cb_x = p_cx - p_bx;
                let cb_y = p_cy - p_by;
                let cb_z = p_cz - p_bz;
                let n_x = cb_y * ab_z - cb_z * ab_y;
                let n_y = cb_z * ab_x - cb_x * ab_z;
                let n_z = cb_x * ab_y - cb_y * ab_x;
                self.set_normal(i, n_x, n_y, n_z);
                self.set_normal(i + 1, n_x, n_y, n_z);
                self.set_normal(i + 2, n_x, n_y, n_z);
                i += 3;
            }
        }
        self.index = index;

        self.normalize_normals();
        if let Some(normal) = self.attributes.get_mut("normal") {
            normal.needs_update();
        }
    }

    /// Normalizes every normal vector to unit length.
    pub fn normalize_normals(&mut self) {
        let Some(normal) = self.attributes.get_mut("normal") else {
            return;
        };
        for i in 0..normal.count() {
            let mut n_x = attribute_component(normal, i, 0);
            let mut n_y = attribute_component(normal, i, 1);
            let mut n_z = attribute_component(normal, i, 2);
            normalize_vec(&mut n_x, &mut n_y, &mut n_z);
            normal.set_xyz(i, n_x, n_y, n_z);
        }
    }

    /// Computes the per-vertex tangent attribute (item size 4: `xyz` + handedness `w`).
    ///
    /// Requires an index buffer plus `position`, `normal` and `uv` attributes;
    /// returns [`GeoError::MissingAttribute`] otherwise. The Terathon
    /// algorithm is used, with Gram-Schmidt orthogonalization and the
    /// degenerate-UV fallback from the JavaScript source.
    pub fn compute_tangents(&mut self) -> GeoResult<()> {
        let index = match self.index.clone() {
            Some(index) => index,
            None => return Err(GeoError::MissingAttribute("index".to_owned())),
        };
        for name in ["position", "normal", "uv"] {
            if !self.attributes.contains_key(name) {
                return Err(GeoError::MissingAttribute(name.to_owned()));
            }
        }
        let position_count = self.attributes.get("position").map_or(0, Attribute::count);
        let tangent_ok = self
            .attributes
            .get("tangent")
            .is_some_and(|t| t.count() == position_count);
        if !tangent_ok {
            let _ = self.attributes.insert(
                "tangent".to_owned(),
                Attribute::f32(vec![0.0; position_count as usize * 4], 4),
            );
        }

        let mut tan1 = vec![[0.0f32; 3]; position_count as usize];
        let mut tan2 = vec![[0.0f32; 3]; position_count as usize];
        let mut used = vec![0u8; position_count as usize];

        let indices = index.to_vec();
        let index_count = index.count();
        let groups: Vec<Group> = if self.groups.is_empty() {
            vec![Group::new(0, index_count, 0)]
        } else {
            self.groups.clone()
        };

        for group in &groups {
            let start = group.start;
            let end = index_count.min(start.saturating_add(group.count));
            let mut j = start;
            // The JavaScript loop reads j + 1 / j + 2 unconditionally; guard
            // against a count that is not a multiple of three.
            while j + 2 < end {
                let a = indices[j as usize];
                let b = indices[j as usize + 1];
                let c = indices[j as usize + 2];
                // Guard against malformed index buffers (upstream would read
                // `undefined` and produce NaN / throw).
                if a >= position_count || b >= position_count || c >= position_count {
                    j += 3;
                    continue;
                }
                used[a as usize] = 1;
                used[b as usize] = 1;
                used[c as usize] = 1;

                let (p_ax, p_ay, p_az) = self.position_xyz(a);
                let (p_bx, p_by, p_bz) = self.position_xyz(b);
                let (p_cx, p_cy, p_cz) = self.position_xyz(c);
                let (u_ax, u_ay) = self.uv_xy(a);
                let (u_bx, u_by) = self.uv_xy(b);
                let (u_cx, u_cy) = self.uv_xy(c);

                let v_bx = p_bx - p_ax;
                let v_by = p_by - p_ay;
                let v_bz = p_bz - p_az;
                let v_cx = p_cx - p_ax;
                let v_cy = p_cy - p_ay;
                let v_cz = p_cz - p_az;
                let uv_bx = u_bx - u_ax;
                let uv_by = u_by - u_ay;
                let uv_cx = u_cx - u_ax;
                let uv_cy = u_cy - u_ay;

                let r = 1.0 / (uv_bx * uv_cy - uv_cx * uv_by);
                if !r.is_finite() {
                    j += 3;
                    continue;
                }
                let s_x = (v_bx * uv_cy + v_cx * -uv_by) * r;
                let s_y = (v_by * uv_cy + v_cy * -uv_by) * r;
                let s_z = (v_bz * uv_cy + v_cz * -uv_by) * r;
                let t_x = (v_cx * uv_bx + v_bx * -uv_cx) * r;
                let t_y = (v_cy * uv_bx + v_by * -uv_cx) * r;
                let t_z = (v_cz * uv_bx + v_bz * -uv_cx) * r;

                for v in [a, b, c] {
                    let slot = &mut tan1[v as usize];
                    slot[0] += s_x;
                    slot[1] += s_y;
                    slot[2] += s_z;
                    let slot = &mut tan2[v as usize];
                    slot[0] += t_x;
                    slot[1] += t_y;
                    slot[2] += t_z;
                }
                j += 3;
            }
        }

        for v in 0..position_count {
            if used[v as usize] == 0 {
                continue;
            }
            let (n_x, n_y, n_z) = self.normal_xyz(v);
            let n2 = [n_x, n_y, n_z];
            let t = tan1[v as usize];
            let n_dot_t = n_x * t[0] + n_y * t[1] + n_z * t[2];
            // n.multiplyScalar(n.dot(t)) mutates n in the JS source; n2 keeps
            // the original normal for the fallback and handedness tests.
            let n_scaled = [n_x * n_dot_t, n_y * n_dot_t, n_z * n_dot_t];
            let mut tmp = [t[0] - n_scaled[0], t[1] - n_scaled[1], t[2] - n_scaled[2]];
            normalize_vec3(&mut tmp);
            if tmp[0] * tmp[0] + tmp[1] * tmp[1] + tmp[2] * tmp[2] == 0.0 {
                let fallback = if n2[0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                tmp = cross(&n2, &fallback);
                normalize_vec3(&mut tmp);
            }
            let tmp2 = cross(&n2, &t);
            let test = tmp2[0] * tan2[v as usize][0]
                + tmp2[1] * tan2[v as usize][1]
                + tmp2[2] * tan2[v as usize][2];
            let w = if test < 0.0 { -1.0 } else { 1.0 };
            if let Some(tangent) = self.attributes.get_mut("tangent") {
                tangent.set_xyzw(v, tmp[0], tmp[1], tmp[2], w);
            }
        }

        self.transformed = true;
        Ok(())
    }

    /// Merges `other` into `self`, shifting `other`'s indices by `offset`
    /// (the number of vertices already in `self`).
    ///
    /// Both geometries must agree on which attributes exist and on the
    /// indexed/non-indexed state. Interleaved attributes are only merged when
    /// their stride and offset match. Bounds are cleared (recompute them after
    /// merging).
    pub fn merge(&mut self, other: &BufferGeometry, offset: u32) -> GeoResult<()> {
        if self.attributes.is_empty() && self.index.is_none() {
            *self = other.clone();
            if offset > 0 {
                if let Some(index) = &mut self.index {
                    *index = index.shifted(offset);
                } else {
                    // Non-indexed: group starts are vertex-space.
                    for group in &mut self.groups {
                        group.start = group.start.saturating_add(offset);
                    }
                }
            }
            return Ok(());
        }

        if self.index.is_some() != other.index.is_some() {
            return Err(GeoError::IndexStateMismatch);
        }

        for (name, other_attr) in &other.attributes {
            match self.attributes.get_mut(name) {
                Some(self_attr) => merge_attribute(name, self_attr, other_attr)?,
                None => {
                    let _ = self.attributes.insert(name.clone(), other_attr.clone());
                }
            }
        }

        let index_offset = if self.index.is_some() && other.index.is_some() {
            let before = self.index.as_ref().map_or(0, IndexArray::count);
            let shifted = other.index.as_ref().map_or_else(
                || IndexArray::U16(BufferAttribute::new(Vec::new(), 1)),
                |i| i.shifted(offset),
            );
            if let Some(self_index) = &mut self.index {
                append_index(self_index, shifted);
            }
            before
        } else {
            0
        };

        for group in &other.groups {
            let start = if self.index.is_some() {
                group.start.saturating_add(index_offset)
            } else {
                group.start.saturating_add(offset)
            };
            self.add_group(start, group.count, group.material_index);
        }

        self.bounding_box = None;
        self.bounding_sphere = None;
        self.bounds_tree = None;
        Ok(())
    }

    /// Centers the geometry on its bounding box.
    ///
    /// A no-op when the bounding box is empty or its center is non-finite
    /// (upstream would translate by `NaN`).
    pub fn center(&mut self) {
        self.compute_bounding_box();
        if let Some(box_) = &self.bounding_box {
            if !box_is_empty(box_) {
                let c_x = (box_.min.x + box_.max.x) * 0.5;
                let c_y = (box_.min.y + box_.max.y) * 0.5;
                let c_z = (box_.min.z + box_.max.z) * 0.5;
                if c_x.is_finite() && c_y.is_finite() && c_z.is_finite() {
                    self.translate(-c_x, -c_y, -c_z);
                }
            }
        }
    }

    /// Applies the 4x4 transformation `m` to `position`, `normal` and `tangent`.
    ///
    /// Bounds are recomputed only when they were already present. The bounds
    /// tree is invalidated because the `position` attribute changes.
    pub fn apply_matrix4(&mut self, m: &Matrix4) {
        self.bounds_tree = None;
        if let Some(position) = self.attributes.get_mut("position") {
            position.apply_matrix4(m);
            position.needs_update();
        }
        if let Some(normal) = self.attributes.get_mut("normal") {
            let normal_matrix = normal_matrix_from_matrix4(m);
            normal.apply_normal_matrix(&normal_matrix);
            normal.needs_update();
        }
        if let Some(tangent) = self.attributes.get_mut("tangent") {
            tangent.transform_direction(m);
            tangent.needs_update();
        }
        if self.bounding_box.is_some() {
            self.compute_bounding_box();
        }
        if self.bounding_sphere.is_some() {
            self.compute_bounding_sphere();
        }
        self.transformed = true;
    }

    /// Applies the rotation represented by `q`.
    pub fn apply_quaternion(&mut self, q: &Quaternion) {
        self.apply_matrix4(&Matrix4::make_rotation_from_quaternion(q));
    }

    /// Rotates the geometry about the X axis.
    pub fn rotate_x(&mut self, angle: f32) {
        self.apply_matrix4(&Matrix4::make_rotation_x(angle));
    }

    /// Rotates the geometry about the Y axis.
    pub fn rotate_y(&mut self, angle: f32) {
        self.apply_matrix4(&Matrix4::make_rotation_y(angle));
    }

    /// Rotates the geometry about the Z axis.
    pub fn rotate_z(&mut self, angle: f32) {
        self.apply_matrix4(&Matrix4::make_rotation_z(angle));
    }

    /// Translates the geometry by `(x, y, z)`.
    pub fn translate(&mut self, x: f32, y: f32, z: f32) {
        self.apply_matrix4(&Matrix4::make_translation(x, y, z));
    }

    /// Scales the geometry by `(x, y, z)`.
    pub fn scale(&mut self, x: f32, y: f32, z: f32) {
        self.apply_matrix4(&Matrix4::make_scale(x, y, z));
    }

    /// Defines the `position` attribute from `points` (3D points; the
    /// JavaScript `z || 0` fallback for 2D points is not needed).
    ///
    /// Invalidates any bounds tree built by
    /// [`BufferGeometry::compute_bounds_tree`].
    pub fn set_from_points(&mut self, points: &[Vector3]) {
        self.bounds_tree = None;
        if let Some(position) = self.attributes.get_mut("position") {
            let len = points.len().min(position.count() as usize);
            for (i, point) in points.iter().take(len).enumerate() {
                position.set_xyz(i as u32, point.x, point.y, point.z);
            }
            position.needs_update();
        } else {
            let mut array = Vec::with_capacity(points.len() * 3);
            for point in points {
                array.push(point.x);
                array.push(point.y);
                array.push(point.z);
            }
            self.set_attribute("position", Attribute::f32(array, 3));
        }
    }

    /// Returns a non-indexed copy of this geometry.
    ///
    /// Already non-indexed geometries are cloned unchanged (upstream warns and
    /// returns `this`).
    #[must_use]
    pub fn to_non_indexed(&self) -> BufferGeometry {
        let indices = match &self.index {
            Some(index) => index.to_vec(),
            None => return self.clone(),
        };
        let mut geometry = BufferGeometry::new();
        for (name, attribute) in &self.attributes {
            let _ = geometry
                .attributes
                .insert(name.clone(), convert_attribute(attribute, &indices));
        }
        for (name, morphs) in &self.morph_attributes {
            let mut array = Vec::with_capacity(morphs.len());
            for morph in morphs {
                array.push(convert_attribute(morph, &indices));
            }
            let _ = geometry.morph_attributes.insert(name.clone(), array);
        }
        geometry.morph_targets_relative = self.morph_targets_relative;
        for group in &self.groups {
            geometry.add_group(group.start, group.count, group.material_index);
        }
        geometry
    }

    /// Returns a wireframe (line-segment) copy of this geometry.
    ///
    /// Every triangle edge is emitted once (deduplicated by endpoint
    /// coordinates, matching `WireframeGeometry`). Only the `position`
    /// attribute is copied.
    #[must_use]
    pub fn to_wireframe(&self) -> BufferGeometry {
        let mut vertices: Vec<f32> = Vec::new();
        let mut edges: HashSet<[u32; 6]> = HashSet::new();
        let position = match self.attributes.get("position") {
            Some(position) => position,
            None => return BufferGeometry::new(),
        };

        if let Some(index) = &self.index {
            let index_count = index.count();
            let groups: Vec<Group> = if self.groups.is_empty() {
                vec![Group::new(0, index_count, 0)]
            } else {
                self.groups.clone()
            };
            for group in &groups {
                let start = group.start;
                let end = index_count.min(start.saturating_add(group.count));
                let mut i = start;
                while i + 2 < end {
                    for j in 0..3 {
                        let i1 = index.get(i + j);
                        let i2 = index.get(i + (j + 1) % 3);
                        push_wireframe_edge(&mut vertices, &mut edges, position, i1, i2);
                    }
                    i += 3;
                }
            }
        } else {
            let count = position.count();
            let mut i = 0;
            while i + 2 < count {
                for j in 0..3 {
                    push_wireframe_edge(
                        &mut vertices,
                        &mut edges,
                        position,
                        i + j,
                        i + (j + 1) % 3,
                    );
                }
                i += 3;
            }
        }

        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(vertices, 3));
        geometry
    }

    /// Copies the values of `source` into this instance.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.index.clone_from(&source.index);
        self.attributes.clone_from(&source.attributes);
        self.morph_attributes.clone_from(&source.morph_attributes);
        self.groups.clone_from(&source.groups);
        self.bounding_box = source.bounding_box;
        self.bounding_sphere = source.bounding_sphere;
        self.bounds_tree.clone_from(&source.bounds_tree);
        self.name.clone_from(&source.name);
        self.morph_targets_relative = source.morph_targets_relative;
        self.draw_range = source.draw_range;
        self.user_data.clone_from(&source.user_data);
        self.transformed = source.transformed;
        self
    }

    /// The number of vertices: the `position` count, or the largest attribute
    /// count when no `position` attribute is present.
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        if let Some(position) = self.attributes.get("position") {
            return position.count();
        }
        self.attributes
            .values()
            .map(Attribute::count)
            .max()
            .unwrap_or(0)
    }

    /// The number of indices: the index-buffer length when indexed, otherwise
    /// **`0`**.
    ///
    /// This mirrors Three.js, where `geometry.index` is `null` for non-indexed
    /// geometry. Use [`BufferGeometry::draw_count`] for the number of indices
    /// (or vertices, when non-indexed) that a draw call consumes.
    #[must_use]
    pub fn index_count(&self) -> u32 {
        match &self.index {
            Some(index) => index.count(),
            None => 0,
        }
    }

    /// The number of indices (or vertices, when non-indexed) that a draw call
    /// consumes — the WebGL `drawElements` / `drawArrays` count.
    #[must_use]
    pub fn draw_count(&self) -> u32 {
        match &self.index {
            Some(index) => index.count(),
            None => self.vertex_count(),
        }
    }

    /// Frees GPU-related resources. No-op on the CPU side.
    pub fn dispose(&mut self) {}

    /// Returns the `position` attribute's xyz at `index`.
    fn position_xyz(&self, index: u32) -> (f32, f32, f32) {
        match self.attributes.get("position") {
            Some(position) => (
                attribute_component(position, index, 0),
                attribute_component(position, index, 1),
                attribute_component(position, index, 2),
            ),
            None => (0.0, 0.0, 0.0),
        }
    }

    /// Returns the `normal` attribute's xyz at `index`.
    fn normal_xyz(&self, index: u32) -> (f32, f32, f32) {
        match self.attributes.get("normal") {
            Some(normal) => (
                attribute_component(normal, index, 0),
                attribute_component(normal, index, 1),
                attribute_component(normal, index, 2),
            ),
            None => (0.0, 0.0, 0.0),
        }
    }

    /// Returns the `uv` attribute's xy at `index`.
    fn uv_xy(&self, index: u32) -> (f32, f32) {
        match self.attributes.get("uv") {
            Some(uv) => (
                attribute_component(uv, index, 0),
                attribute_component(uv, index, 1),
            ),
            None => (0.0, 0.0),
        }
    }

    /// Adds `(x, y, z)` to the normal at `index`.
    fn add_normal(&mut self, index: u32, x: f32, y: f32, z: f32) {
        if let Some(normal) = self.attributes.get_mut("normal") {
            let n_x = normal.get_component(index, 0) + x;
            let n_y = normal.get_component(index, 1) + y;
            let n_z = normal.get_component(index, 2) + z;
            normal.set_xyz(index, n_x, n_y, n_z);
        }
    }

    /// Sets the normal at `index` to `(x, y, z)`.
    fn set_normal(&mut self, index: u32, x: f32, y: f32, z: f32) {
        if let Some(normal) = self.attributes.get_mut("normal") {
            normal.set_xyz(index, x, y, z);
        }
    }
}

/// Returns an empty `Box3` (`min = +Inf`, `max = -Inf`).
#[must_use]
pub(crate) fn empty_box() -> Box3 {
    Box3 {
        min: Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        max: Vector3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    }
}

/// Returns `true` when the box is empty (`max < min` on any axis).
#[must_use]
pub(crate) fn box_is_empty(box_: &Box3) -> bool {
    box_.max.x < box_.min.x || box_.max.y < box_.min.y || box_.max.z < box_.min.z
}

/// Expands `box_` to include `point` (JavaScript `Math.min` / `Math.max`).
pub(crate) fn expand_box_point(box_: &mut Box3, point: &Vector3) {
    box_.min.x = js_min(box_.min.x, point.x);
    box_.min.y = js_min(box_.min.y, point.y);
    box_.min.z = js_min(box_.min.z, point.z);
    box_.max.x = js_max(box_.max.x, point.x);
    box_.max.y = js_max(box_.max.y, point.y);
    box_.max.z = js_max(box_.max.z, point.z);
}

/// Expands `box_` to include every vertex of `attribute`.
pub(crate) fn expand_box_by_attribute(box_: &mut Box3, attribute: &Attribute) {
    for i in 0..attribute.count() {
        let x = attribute_component(attribute, i, 0);
        let y = attribute_component(attribute, i, 1);
        let z = attribute_component(attribute, i, 2);
        box_.min.x = js_min(box_.min.x, x);
        box_.min.y = js_min(box_.min.y, y);
        box_.min.z = js_min(box_.min.z, z);
        box_.max.x = js_max(box_.max.x, x);
        box_.max.y = js_max(box_.max.y, y);
        box_.max.z = js_max(box_.max.z, z);
    }
}

/// Reads `component` of vertex `index`, returning `0.0` for missing components
/// or out-of-range vertices instead of panicking on undersized attributes.
#[inline]
pub(crate) fn attribute_component(attribute: &Attribute, index: u32, component: u32) -> f32 {
    if index >= attribute.count() || component >= attribute.item_size() {
        return 0.0;
    }
    attribute.get_component(index, component)
}

/// JavaScript `Math.min` (NaN-propagating, `-0`-aware).
#[inline]
pub(crate) fn js_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// JavaScript `Math.max` (NaN-propagating, `-0`-aware).
#[inline]
pub(crate) fn js_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a || a.is_sign_negative() {
        b
    } else {
        a
    }
}

/// JavaScript `a × b`.
#[inline]
pub(crate) fn cross(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalizes a 3-vector in place, mirroring `Vector3.normalize`.
#[inline]
fn normalize_vec3(v: &mut [f32; 3]) {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let divisor = if len > 0.0 { len } else { 1.0 };
    v[0] /= divisor;
    v[1] /= divisor;
    v[2] /= divisor;
}

/// Returns `true` when any value is `>= 65535` (the JavaScript
/// `arrayNeedsUint32`, which scans backwards for the common case).
#[must_use]
pub fn array_needs_uint32(values: &[u32]) -> bool {
    for &value in values.iter().rev() {
        if value >= 65_535 {
            return true;
        }
    }
    false
}

/// Appends `shifted` to `self_index`, widening `U16` to `U32` when needed.
fn append_index(self_index: &mut IndexArray, shifted: IndexArray) {
    match shifted {
        IndexArray::U32(b) => {
            if matches!(&*self_index, IndexArray::U16(_)) {
                // Widen: take the old U16 buffer out, merge, put a U32 back.
                let old = std::mem::replace(
                    self_index,
                    IndexArray::U16(BufferAttribute::new(Vec::new(), 1)),
                );
                if let IndexArray::U16(a) = old {
                    let mut merged: Vec<u32> = a.array.iter().map(|&v| v as u32).collect();
                    merged.extend_from_slice(&b.array);
                    *self_index = IndexArray::U32(BufferAttribute::new(merged, 1));
                }
            } else if let IndexArray::U32(a) = self_index {
                a.array.extend_from_slice(&b.array);
            }
        }
        IndexArray::U16(b) => {
            if let IndexArray::U16(a) = self_index {
                a.array.extend_from_slice(&b.array);
            } else if let IndexArray::U32(a) = self_index {
                a.array.extend(b.array.iter().map(|&v| v as u32));
            }
        }
    }
}

/// Merges `other` into `self` (attribute arrays are appended).
fn merge_attribute(name: &str, self_attr: &mut Attribute, other: &Attribute) -> GeoResult<()> {
    if self_attr.item_size() != other.item_size() {
        return Err(GeoError::ItemSizeMismatch {
            name: name.to_owned(),
            found: other.item_size(),
            expected: self_attr.item_size(),
        });
    }
    if self_attr.normalized() != other.normalized() {
        return Err(GeoError::AttributeTypeMismatch {
            name: name.to_owned(),
            found: variant_name(other),
            expected: variant_name(self_attr),
        });
    }
    let found = variant_name(other);
    let expected = variant_name(self_attr);
    match (self_attr, other) {
        (Attribute::F32(a), Attribute::F32(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::V2(a), Attribute::V2(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::V3(a), Attribute::V3(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::V4(a), Attribute::V4(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::U8(a), Attribute::U8(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::U16(a), Attribute::U16(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::U32(a), Attribute::U32(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::I8(a), Attribute::I8(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::I16(a), Attribute::I16(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::I32(a), Attribute::I32(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::NormU8(a), Attribute::NormU8(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::NormU16(a), Attribute::NormU16(b)) => a.array.extend_from_slice(&b.array),
        (Attribute::Interleaved(a), Attribute::Interleaved(b)) => {
            if a.data.stride == b.data.stride && a.offset == b.offset {
                a.data.array.extend_from_slice(&b.data.array);
            } else {
                return Err(GeoError::InterleavedMergeUnsupported);
            }
        }
        _ => {
            return Err(GeoError::AttributeTypeMismatch {
                name: name.to_owned(),
                found,
                expected,
            });
        }
    }
    Ok(())
}

/// The variant name of an [`Attribute`] (for error messages).
#[must_use]
pub(crate) fn variant_name(attribute: &Attribute) -> &'static str {
    match attribute {
        Attribute::F32(_) => "F32",
        Attribute::V2(_) => "V2",
        Attribute::V3(_) => "V3",
        Attribute::V4(_) => "V4",
        Attribute::U8(_) => "U8",
        Attribute::U16(_) => "U16",
        Attribute::U32(_) => "U32",
        Attribute::I8(_) => "I8",
        Attribute::I16(_) => "I16",
        Attribute::I32(_) => "I32",
        Attribute::NormU8(_) => "NormU8",
        Attribute::NormU16(_) => "NormU16",
        Attribute::Interleaved(_) => "Interleaved",
    }
}

/// Converts a (possibly interleaved) attribute into a flat, non-indexed copy.
fn convert_attribute(attribute: &Attribute, indices: &[u32]) -> Attribute {
    match attribute {
        Attribute::F32(a) => {
            Attribute::F32(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::V2(a) => {
            Attribute::V2(convert_vector(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::V3(a) => {
            Attribute::V3(convert_vector(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::V4(a) => {
            Attribute::V4(convert_vector(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::U8(a) => {
            Attribute::U8(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::U16(a) => {
            Attribute::U16(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::U32(a) => {
            Attribute::U32(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::I8(a) => {
            Attribute::I8(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::I16(a) => {
            Attribute::I16(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::I32(a) => {
            Attribute::I32(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::NormU8(a) => {
            Attribute::NormU8(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::NormU16(a) => {
            Attribute::NormU16(convert_scalar(&a.array, a.item_size, a.normalized, indices))
        }
        Attribute::Interleaved(a) => {
            let item_size = a.item_size as usize;
            let mut array = Vec::with_capacity(indices.len() * item_size);
            for &i in indices {
                let base = (i * a.data.stride + a.offset) as usize;
                array.extend_from_slice(&a.data.array[base..base + item_size]);
            }
            // Upstream de-interleaves into a plain BufferAttribute.
            Attribute::F32(BufferAttribute::with_normalized(
                array,
                a.item_size,
                a.normalized,
            ))
        }
    }
}

/// Copies the scalar components referenced by `indices`.
fn convert_scalar<T: Pod + Copy>(
    array: &[T],
    item_size: u32,
    normalized: bool,
    indices: &[u32],
) -> BufferAttribute<T> {
    let item_size = item_size as usize;
    let mut out = Vec::with_capacity(indices.len() * item_size);
    for &i in indices {
        let base = i as usize * item_size;
        out.extend_from_slice(&array[base..base + item_size]);
    }
    BufferAttribute::with_normalized(out, item_size as u32, normalized)
}

/// Copies the vector elements referenced by `indices`.
fn convert_vector<T: Pod + Copy>(
    array: &[T],
    item_size: u32,
    normalized: bool,
    indices: &[u32],
) -> BufferAttribute<T> {
    let out: Vec<T> = indices.iter().map(|&i| array[i as usize]).collect();
    BufferAttribute::with_normalized(out, item_size, normalized)
}

/// Pushes a deduplicated wireframe edge into `vertices`.
fn push_wireframe_edge(
    vertices: &mut Vec<f32>,
    edges: &mut HashSet<[u32; 6]>,
    position: &Attribute,
    a: u32,
    b: u32,
) {
    let count = position.count();
    if a >= count || b >= count {
        return;
    }
    let a_x = attribute_component(position, a, 0);
    let a_y = attribute_component(position, a, 1);
    let a_z = attribute_component(position, a, 2);
    let b_x = attribute_component(position, b, 0);
    let b_y = attribute_component(position, b, 1);
    let b_z = attribute_component(position, b, 2);
    let key1 = [
        a_x.to_bits(),
        a_y.to_bits(),
        a_z.to_bits(),
        b_x.to_bits(),
        b_y.to_bits(),
        b_z.to_bits(),
    ];
    let key2 = [
        b_x.to_bits(),
        b_y.to_bits(),
        b_z.to_bits(),
        a_x.to_bits(),
        a_y.to_bits(),
        a_z.to_bits(),
    ];
    if edges.contains(&key1) || edges.contains(&key2) {
        return;
    }
    let _ = edges.insert(key1);
    let _ = edges.insert(key2);
    vertices.push(a_x);
    vertices.push(a_y);
    vertices.push(a_z);
    vertices.push(b_x);
    vertices.push(b_y);
    vertices.push(b_z);
}

#[cfg(test)]
mod tests {
    #![allow(unused_results)] // tests intentionally discard builder-style returns
    #![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` is clearer than `assert_eq!(x.len(), 0)`

    use super::*;
    use crate::attributes::InterleavedBuffer;
    use three_math::Quaternion;

    /// A CCW quad in the XY plane: 4 vertices, 6 indices.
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
        geometry.set_attribute(
            "normal",
            Attribute::f32(
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                3,
            ),
        );
        geometry.set_attribute(
            "uv",
            Attribute::f32(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], 2),
        );
        geometry.set_index_from_slice(&[0, 1, 2, 0, 2, 3]);
        geometry
    }

    #[test]
    fn buffer_geometry_new_defaults() {
        let geometry = BufferGeometry::new();
        assert!(geometry.attributes.is_empty());
        assert!(geometry.index.is_none());
        assert!(geometry.morph_attributes.is_empty());
        assert!(geometry.groups.is_empty());
        assert!(geometry.bounding_box.is_none());
        assert!(geometry.bounding_sphere.is_none());
        assert_eq!(geometry.draw_range, (0, u32::MAX));
        assert_eq!(geometry.user_data, Value::default());
        assert!(!geometry.morph_targets_relative);
        assert!(!geometry.transformed);
        assert!(!geometry.uuid.is_empty());
        assert_eq!(geometry.name, "");
        assert_eq!(geometry.vertex_count(), 0);
        assert_eq!(geometry.index_count(), 0);
    }

    #[test]
    fn buffer_geometry_set_get_attribute() {
        let mut geometry = BufferGeometry::new();
        let attr = Attribute::f32(vec![1.0, 2.0, 3.0], 3);
        geometry.set_attribute("position", attr);
        assert!(geometry.has_attribute("position"));
        assert!(!geometry.has_attribute("normal"));
        let got = geometry.get_attribute("position").unwrap();
        assert_eq!(got.count(), 1);
        assert_eq!(got.get_x(0), 1.0);

        {
            let mutable = geometry.get_attribute_mut("position").unwrap();
            mutable.set_x(0, 10.0);
        }
        assert_eq!(geometry.get_attribute("position").unwrap().get_x(0), 10.0);

        let removed = geometry.delete_attribute("position");
        assert!(removed.is_some());
        assert!(!geometry.has_attribute("position"));
        assert!(geometry.delete_attribute("position").is_none());
    }

    #[test]
    fn buffer_geometry_set_index() {
        let mut geometry = BufferGeometry::new();
        assert!(geometry.index().is_none());
        assert!(geometry.get_index().is_none());

        geometry.set_index_from_slice(&[0, 1, 2]);
        let index = geometry.index().unwrap();
        assert!(!index.is_u32());
        assert_eq!(index.count(), 3);
        assert_eq!(index.get(0), 0);
        assert_eq!(index.get(2), 2);
        assert_eq!(index.to_vec(), [0, 1, 2]);
        assert_eq!(index.item_size(), 1);
        assert_eq!(index.array_len(), 3);

        geometry.set_index_from_slice(&[0, 1, 70_000]);
        let index = geometry.index().unwrap();
        assert!(index.is_u32());
        assert_eq!(index.get(2), 70_000);

        geometry.set_index(IndexArray::from_u32(BufferAttribute::new(vec![5u32, 6], 1)));
        assert_eq!(geometry.index().unwrap().get(1), 6);
    }

    #[test]
    fn index_array_shifted() {
        let u16 = IndexArray::from_slice(&[0, 1, 2]);
        let shifted = u16.shifted(10);
        assert!(!shifted.is_u32());
        assert_eq!(shifted.to_vec(), [10, 11, 12]);

        let overflowing = u16.shifted(u16::MAX as u32);
        assert!(overflowing.is_u32());
        assert_eq!(overflowing.to_vec(), [65_535, 65_536, 65_537]);

        let u32 = IndexArray::from_u32(BufferAttribute::new(vec![1u32, 2], 1));
        assert_eq!(u32.shifted(3).to_vec(), [4, 5]);

        assert_eq!(u16.as_u16().unwrap().array, [0, 1, 2]);
        assert!(u16.as_u32().is_none());
        assert!(u32.as_u16().is_none());
        assert!(u32.as_u32().is_some());
    }

    #[test]
    fn array_needs_uint32_detection() {
        assert!(!array_needs_uint32(&[]));
        assert!(!array_needs_uint32(&[0, 1, 65_534]));
        assert!(array_needs_uint32(&[0, 1, 65_535]));
        assert!(array_needs_uint32(&[70_000, 0, 0]));
    }

    #[test]
    fn buffer_geometry_compute_bounding_box_sphere() {
        let mut geometry = quad();
        assert!(geometry.bounding_box.is_none());
        geometry.compute_bounding_box();
        let box_ = geometry.bounding_box.as_ref().unwrap();
        assert_eq!(box_.min, Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(box_.max, Vector3::new(1.0, 1.0, 0.0));

        geometry.compute_bounding_sphere();
        let sphere = geometry.bounding_sphere.as_ref().unwrap();
        assert_eq!(sphere.center, Vector3::new(0.5, 0.5, 0.0));
        assert!((sphere.radius - 0.5f32.sqrt()).abs() < 1e-6);

        // Empty geometry: empty box, zero sphere.
        let mut empty = BufferGeometry::new();
        empty.compute_bounding_box();
        let box_ = empty.bounding_box.as_ref().unwrap();
        assert!(box_is_empty(box_));
        empty.compute_bounding_sphere();
        let sphere = empty.bounding_sphere.as_ref().unwrap();
        assert_eq!(sphere.center, Vector3::ZERO);
        assert_eq!(sphere.radius, 0.0);
    }

    #[test]
    fn buffer_geometry_compute_bounding_box_morph() {
        let mut geometry = quad();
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
        geometry.morph_attributes.insert(
            "position".to_owned(),
            vec![Attribute::f32(
                vec![2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                3,
            )],
        );
        geometry.compute_bounding_box();
        let box_ = geometry.bounding_box.as_ref().unwrap();
        assert_eq!(box_.max.x, 2.0);

        geometry.morph_targets_relative = true;
        geometry.compute_bounding_box();
        let box_ = geometry.bounding_box.as_ref().unwrap();
        // Relative: _min = base.min + morph.min = (2,0,0), _max = base.max +
        // morph.max = (3,1,0); expanding by both leaves min at 0 and raises
        // max to 3.
        assert_eq!(box_.min.x, 0.0);
        assert_eq!(box_.max.x, 3.0);
    }

    #[test]
    fn buffer_geometry_compute_vertex_normals_indexed() {
        let mut geometry = quad();
        geometry.compute_vertex_normals();
        let normal = geometry.get_attribute("normal").unwrap();
        assert_eq!(normal.count(), 4);
        for i in 0..4 {
            let n = (
                normal.get_component(i, 0),
                normal.get_component(i, 1),
                normal.get_component(i, 2),
            );
            assert!((n.0 - 0.0).abs() < 1e-6, "n={n:?}");
            assert!((n.1 - 0.0).abs() < 1e-6, "n={n:?}");
            assert!((n.2 - 1.0).abs() < 1e-6, "n={n:?}");
        }
    }

    #[test]
    fn buffer_geometry_compute_vertex_normals_non_indexed() {
        let mut geometry = quad().to_non_indexed();
        assert!(geometry.index.is_none());
        geometry.compute_vertex_normals();
        let normal = geometry.get_attribute("normal").unwrap();
        assert_eq!(normal.count(), 6);
        for i in 0..6 {
            assert!((normal.get_component(i, 2) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn buffer_geometry_compute_vertex_normals_creates_attribute() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3),
        );
        geometry.compute_vertex_normals();
        let normal = geometry.get_attribute("normal").unwrap();
        assert_eq!(normal.count(), 3);
        assert!((normal.get_component(0, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn buffer_geometry_normalize_normals() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "normal",
            Attribute::f32(vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0], 3),
        );
        geometry.normalize_normals();
        let normal = geometry.get_attribute("normal").unwrap();
        assert!((normal.get_component(0, 0) - 1.0).abs() < 1e-6);
        assert_eq!(normal.get_component(1, 0), 0.0);
    }

    #[test]
    fn buffer_geometry_compute_tangents() {
        let mut geometry = quad();
        geometry.compute_tangents().unwrap();
        let tangent = geometry.get_attribute("tangent").unwrap();
        assert_eq!(tangent.count(), 4);
        assert_eq!(tangent.item_size(), 4);
        // Triangle (0,1,2) has sdir = (1,0,0), tdir = (0,1,0), normal (0,0,1).
        let t = (
            tangent.get_component(0, 0),
            tangent.get_component(0, 1),
            tangent.get_component(0, 2),
            tangent.get_component(0, 3),
        );
        assert!((t.0 - 1.0).abs() < 1e-6, "t={t:?}");
        assert!((t.1 - 0.0).abs() < 1e-6, "t={t:?}");
        assert!((t.2 - 0.0).abs() < 1e-6, "t={t:?}");
        assert_eq!(t.3, 1.0);
        assert!(geometry.transformed);
    }

    #[test]
    fn buffer_geometry_compute_tangents_missing_attributes() {
        let mut geometry = BufferGeometry::new();
        let err = geometry.compute_tangents().unwrap_err();
        assert_eq!(err, GeoError::MissingAttribute("index".to_owned()));

        let mut geometry = quad();
        let _ = geometry.delete_attribute("uv");
        let err = geometry.compute_tangents().unwrap_err();
        assert_eq!(err, GeoError::MissingAttribute("uv".to_owned()));

        let mut geometry = quad();
        let _ = geometry.delete_attribute("normal");
        let err = geometry.compute_tangents().unwrap_err();
        assert_eq!(err, GeoError::MissingAttribute("normal".to_owned()));

        let mut geometry = quad();
        let _ = geometry.delete_attribute("position");
        let err = geometry.compute_tangents().unwrap_err();
        assert_eq!(err, GeoError::MissingAttribute("position".to_owned()));
    }

    #[test]
    fn buffer_geometry_compute_tangents_degenerate_uv() {
        let mut geometry = quad();
        // All UVs coincide -> r is infinite -> tangents stay zero.
        geometry.set_attribute(
            "uv",
            Attribute::f32(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2),
        );
        geometry.compute_tangents().unwrap();
        let tangent = geometry.get_attribute("tangent").unwrap();
        // Degenerate UVs fall back to a direction perpendicular to the normal.
        let t = (
            tangent.get_component(0, 0),
            tangent.get_component(0, 1),
            tangent.get_component(0, 2),
        );
        let len = (t.0 * t.0 + t.1 * t.1 + t.2 * t.2).sqrt();
        assert!((len - 1.0).abs() < 1e-6, "t={t:?}");
    }

    #[test]
    fn buffer_geometry_add_group_draw_range() {
        let mut geometry = BufferGeometry::new();
        geometry.add_group(0, 3, 0);
        geometry.add_group(3, 3, 1);
        assert_eq!(geometry.groups.len(), 2);
        assert_eq!(geometry.groups[0], Group::new(0, 3, 0));
        assert_eq!(geometry.groups[1], Group::new(3, 3, 1));
        geometry.clear_groups();
        assert!(geometry.groups.is_empty());

        geometry.set_draw_range(1, 2);
        assert_eq!(geometry.draw_range(), (1, 2));
        assert_eq!(geometry.draw_range, (1, 2));
    }

    #[test]
    fn buffer_geometry_apply_matrix4() {
        let mut geometry = quad();
        geometry.compute_bounding_box();
        geometry.compute_bounding_sphere();
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        geometry.apply_matrix4(&m);

        let position = geometry.get_attribute("position").unwrap();
        assert_eq!(position.get_x(0), 1.0);
        assert_eq!(position.get_y(0), 2.0);
        assert_eq!(position.get_z(0), 3.0);
        assert_eq!(position.get_x(1), 2.0);
        assert_eq!(position.get_y(1), 2.0);
        assert_eq!(position.get_z(1), 3.0);

        // Normals are unchanged by a pure translation.
        let normal = geometry.get_attribute("normal").unwrap();
        assert!((normal.get_component(0, 2) - 1.0).abs() < 1e-6);

        // Bounds were recomputed because they were present.
        let box_ = geometry.bounding_box.as_ref().unwrap();
        assert_eq!(box_.min, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(box_.max, Vector3::new(2.0, 3.0, 3.0));
        let sphere = geometry.bounding_sphere.as_ref().unwrap();
        assert_eq!(sphere.center, Vector3::new(1.5, 2.5, 3.0));
        assert!(geometry.transformed);

        // Non-uniform scale: normals use the inverse transpose.
        let mut geometry = quad();
        geometry.scale(2.0, 1.0, 1.0);
        let normal = geometry.get_attribute("normal").unwrap();
        assert!((normal.get_component(0, 0) - 0.0).abs() < 1e-6);
        assert!((normal.get_component(0, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn buffer_geometry_rotate_scale_translate() {
        let mut geometry = quad();
        geometry.translate(1.0, 0.0, 0.0);
        assert_eq!(geometry.get_attribute("position").unwrap().get_x(0), 1.0);
        geometry.scale(2.0, 2.0, 2.0);
        assert_eq!(geometry.get_attribute("position").unwrap().get_x(0), 2.0);
        assert_eq!(geometry.get_attribute("position").unwrap().get_x(1), 4.0);

        let mut geometry = quad();
        geometry.rotate_z(std::f32::consts::FRAC_PI_2);
        let position = geometry.get_attribute("position").unwrap();
        // (1, 0, 0) -> (0, 1, 0).
        assert!((position.get_x(1) - 0.0).abs() < 1e-6);
        assert!((position.get_y(1) - 1.0).abs() < 1e-6);

        let mut geometry = quad();
        geometry.apply_quaternion(&Quaternion::from_axis_angle(
            &Vector3::UNIT_Z,
            std::f32::consts::FRAC_PI_2,
        ));
        let position = geometry.get_attribute("position").unwrap();
        assert!((position.get_x(1) - 0.0).abs() < 1e-6);
        assert!((position.get_y(1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn buffer_geometry_center() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::f32(
                vec![1.0, 1.0, 0.0, 3.0, 1.0, 0.0, 3.0, 3.0, 0.0, 1.0, 3.0, 0.0],
                3,
            ),
        );
        geometry.set_index_from_slice(&[0, 1, 2, 0, 2, 3]);
        geometry.center();
        let position = geometry.get_attribute("position").unwrap();
        assert!((position.get_x(0) - -1.0).abs() < 1e-6);
        assert!((position.get_y(0) - -1.0).abs() < 1e-6);
        assert!((position.get_x(2) - 1.0).abs() < 1e-6);
        assert!((position.get_y(2) - 1.0).abs() < 1e-6);

        // Empty geometry is a no-op.
        let mut empty = BufferGeometry::new();
        empty.center();
        assert!(empty.attributes.is_empty());
    }

    #[test]
    fn buffer_geometry_to_non_indexed() {
        let geometry = quad();
        let non_indexed = geometry.to_non_indexed();
        assert!(non_indexed.index.is_none());
        let position = non_indexed.get_attribute("position").unwrap();
        assert_eq!(position.count(), 6);
        // Vertex order follows the index buffer: 0,1,2,0,2,3.
        assert_eq!(position.get_x(0), 0.0);
        assert_eq!(position.get_x(1), 1.0);
        assert_eq!(position.get_x(2), 1.0);
        assert_eq!(position.get_x(3), 0.0);
        assert_eq!(position.get_x(4), 1.0);
        assert_eq!(position.get_x(5), 0.0);
        // Normals and UVs are expanded too.
        assert_eq!(non_indexed.get_attribute("normal").unwrap().count(), 6);
        assert_eq!(non_indexed.get_attribute("uv").unwrap().count(), 6);

        // Already non-indexed: clone.
        let again = non_indexed.to_non_indexed();
        assert_eq!(again.get_attribute("position").unwrap().count(), 6);
    }

    #[test]
    fn buffer_geometry_to_non_indexed_interleaved() {
        let data = InterleavedBuffer::new(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], 3);
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::interleaved(data, 3, 0));
        geometry.set_index_from_slice(&[0, 1, 2]);
        let non_indexed = geometry.to_non_indexed();
        let position = non_indexed.get_attribute("position").unwrap();
        assert!(matches!(position, Attribute::F32(_)));
        assert_eq!(position.count(), 3);
        assert_eq!(position.get_x(1), 1.0);
        assert_eq!(position.get_y(2), 1.0);
    }

    #[test]
    fn buffer_geometry_to_wireframe() {
        let geometry = quad();
        let wireframe = geometry.to_wireframe();
        let position = wireframe.get_attribute("position").unwrap();
        // 4 boundary edges + 1 diagonal = 5 unique edges * 2 endpoints.
        assert_eq!(position.count(), 10);
        assert!(wireframe.index.is_none());

        let non_indexed = quad().to_non_indexed();
        let wireframe2 = non_indexed.to_wireframe();
        assert_eq!(wireframe2.get_attribute("position").unwrap().count(), 10);

        let empty = BufferGeometry::new();
        assert!(empty.to_wireframe().attributes.is_empty());
    }

    #[test]
    fn buffer_geometry_merge() {
        let mut merged = BufferGeometry::new();
        let a = quad();
        merged.merge(&a, 0).unwrap();
        assert_eq!(merged.vertex_count(), 4);
        assert_eq!(merged.index_count(), 6);

        let b = quad();
        merged.merge(&b, 4).unwrap();
        assert_eq!(merged.vertex_count(), 8);
        assert_eq!(merged.index_count(), 12);
        let index = merged.index().unwrap().to_vec();
        assert_eq!(&index[..6], &[0, 1, 2, 0, 2, 3]);
        assert_eq!(&index[6..], &[4, 5, 6, 4, 6, 7]);
        let position = merged.get_attribute("position").unwrap();
        assert_eq!(position.count(), 8);
        assert_eq!(position.get_x(4), 0.0);

        // Groups are shifted into index space.
        let mut merged = BufferGeometry::new();
        let mut a = quad();
        a.add_group(0, 3, 0);
        let mut b = quad();
        b.add_group(0, 3, 1);
        merged.merge(&a, 0).unwrap();
        merged.merge(&b, 4).unwrap();
        assert_eq!(
            merged.groups,
            vec![Group::new(0, 3, 0), Group::new(6, 3, 1)]
        );

        // Indexed + non-indexed is an error.
        let mut merged = quad();
        let non_indexed = quad().to_non_indexed();
        let err = merged.merge(&non_indexed, 0).unwrap_err();
        assert_eq!(err, GeoError::IndexStateMismatch);
    }

    #[test]
    fn buffer_geometry_merge_attribute_mismatch() {
        let mut a = quad();
        let mut b = quad();
        b.set_attribute("position", Attribute::v3(vec![[0.0f32; 3]; 4]));
        let err = a.merge(&b, 0).unwrap_err();
        assert!(matches!(
            err,
            GeoError::ItemSizeMismatch { .. } | GeoError::AttributeTypeMismatch { .. }
        ));
    }

    #[test]
    fn buffer_geometry_vertex_count_index_count() {
        let geometry = quad();
        assert_eq!(geometry.vertex_count(), 4);
        assert_eq!(geometry.index_count(), 6);

        let non_indexed = quad().to_non_indexed();
        assert_eq!(non_indexed.vertex_count(), 6);
        assert_eq!(non_indexed.index_count(), 0);
        assert_eq!(non_indexed.draw_count(), 6);

        let mut no_position = BufferGeometry::new();
        no_position.set_attribute("uv", Attribute::f32(vec![0.0, 0.0, 1.0, 1.0], 2));
        assert_eq!(no_position.vertex_count(), 2);
    }

    #[test]
    fn buffer_geometry_copy_and_clone() {
        let geometry = quad();
        let mut copy = BufferGeometry::new();
        copy.copy(&geometry);
        assert_eq!(copy.vertex_count(), 4);
        assert_eq!(
            copy.index().unwrap().to_vec(),
            geometry.index().unwrap().to_vec()
        );
        assert_eq!(
            copy.get_attribute("position").unwrap(),
            geometry.get_attribute("position").unwrap()
        );

        let cloned = geometry.clone();
        assert_eq!(cloned.vertex_count(), 4);
        assert_eq!(cloned.uuid, geometry.uuid);
    }

    #[test]
    fn buffer_geometry_set_from_points() {
        let mut geometry = BufferGeometry::new();
        let points = [Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 2.0, 3.0)];
        geometry.set_from_points(&points);
        let position = geometry.get_attribute("position").unwrap();
        assert_eq!(position.count(), 2);
        assert_eq!(position.get_y(1), 2.0);
        assert_eq!(position.get_z(1), 3.0);

        // Existing attribute is overwritten in place.
        geometry.set_from_points(&[Vector3::new(9.0, 9.0, 9.0)]);
        assert_eq!(geometry.get_attribute("position").unwrap().get_x(0), 9.0);
        assert_eq!(geometry.get_attribute("position").unwrap().count(), 2);
    }

    #[test]
    fn group_and_value() {
        let group = Group::new(1, 2, 3);
        assert_eq!(group.start, 1);
        assert_eq!(group.count, 2);
        assert_eq!(group.material_index, 3);
        assert_eq!(Group::default(), Group::new(0, 0, 0));

        let mut value = Value::default();
        assert!(!value.is_null());
        assert!(value.as_object().is_some());
        let _ = value
            .as_object_mut()
            .unwrap()
            .insert("key".to_owned(), Value::number(1.5));
        assert_eq!(
            value.as_object().unwrap().get("key"),
            Some(&Value::number(1.5))
        );
        assert_eq!(Value::string("hi"), Value::String("hi".to_owned()));
        assert_eq!(Value::boolean(true), Value::Bool(true));
        assert!(Value::Null.is_null());
        assert_eq!(Value::Array(vec![Value::number(1.0)]).as_object(), None);
    }

    #[test]
    fn geo_error_display() {
        assert_eq!(
            GeoError::MissingAttribute("uv".to_owned()).to_string(),
            "BufferGeometry: missing required attribute 'uv'"
        );
        assert_eq!(
            GeoError::IndexStateMismatch.to_string(),
            "BufferGeometry: cannot merge indexed and non-indexed geometries"
        );
    }

    #[test]
    fn js_min_max_parity() {
        assert!(js_min(f32::NAN, 1.0).is_nan());
        assert!(js_max(1.0, f32::NAN).is_nan());
        assert_eq!(js_min(1.0, 2.0), 1.0);
        assert_eq!(js_max(1.0, 2.0), 2.0);
        assert!(js_min(-0.0, 0.0).is_sign_negative());
        assert!(!js_max(-0.0, 0.0).is_sign_negative());
    }

    #[test]
    fn pod_attribute_upload_sizes() {
        // A whole geometry uploads as raw bytes with no marshalling.
        let geometry = quad();
        let position = geometry.get_attribute("position").unwrap();
        assert_eq!(position.as_bytes().len(), 4 * 3 * 4);
        let index = geometry.index().unwrap();
        assert_eq!(index.as_bytes().len(), 6 * 2);
        assert_eq!(bytemuck::bytes_of(&1.0f32).len(), 4);
    }

    #[test]
    fn empty_geometry_bounds_normals_and_wireframe_are_safe() {
        let mut empty = BufferGeometry::new();
        empty.set_attribute("position", Attribute::f32(Vec::new(), 3));
        empty.set_index_from_slice(&[]);
        empty.compute_bounding_box();
        assert!(box_is_empty(empty.bounding_box.as_ref().unwrap()));
        empty.compute_bounding_sphere();
        let sphere = empty.bounding_sphere.as_ref().unwrap();
        assert_eq!(sphere.center, Vector3::ZERO);
        assert_eq!(sphere.radius, 0.0);
        empty.compute_vertex_normals();
        assert_eq!(empty.get_attribute("normal").unwrap().count(), 0);
        empty.normalize_normals();
        let wire = empty.to_wireframe();
        assert_eq!(wire.get_attribute("position").unwrap().count(), 0);
        let tree = empty.compute_bounds_tree();
        assert!(tree.is_empty());
    }

    #[test]
    fn undersized_position_attribute_does_not_panic() {
        // item_size 2 means the z component is absent; bounds/normals must
        // treat it as zero instead of indexing past the array.
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(vec![1.0, 2.0, 3.0, 4.0], 2));
        geometry.compute_bounding_box();
        let box_ = geometry.bounding_box.as_ref().unwrap();
        assert_eq!(box_.min, Vector3::new(1.0, 2.0, 0.0));
        assert_eq!(box_.max, Vector3::new(3.0, 4.0, 0.0));
        geometry.compute_bounding_sphere();
        assert!(geometry.bounding_sphere.as_ref().unwrap().radius.is_finite());
        geometry.compute_vertex_normals();
        geometry.normalize_normals();
        let normals = geometry.get_attribute("normal").unwrap();
        for i in 0..normals.count() {
            assert!(normals.get_component(i, 2).is_finite());
        }
        let _ = geometry.to_wireframe();
    }

    #[test]
    fn malformed_indices_do_not_panic_in_normals_or_wireframe() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3),
        );
        // 9 is out of range for a 3-vertex position attribute.
        geometry.set_index_from_slice(&[0, 1, 9, 0, 1, 2]);
        geometry.compute_vertex_normals();
        let normal = geometry.get_attribute("normal").unwrap();
        assert_eq!(normal.count(), 3);
        // The valid triangle still contributes a +Z normal.
        assert!((normal.get_component(0, 2) - 1.0).abs() < 1e-5);
        // Out-of-range wireframe edges are skipped instead of panicking.
        let wire = geometry.to_wireframe();
        assert_eq!(wire.get_attribute("position").unwrap().count(), 6);
        // Index is preserved by normal computation.
        assert_eq!(geometry.index().unwrap().count(), 6);
    }

    #[test]
    fn mirrored_transform_keeps_normals_oriented() {
        let mut geometry = quad();
        geometry.compute_vertex_normals();
        geometry.compute_bounding_box();
        geometry.compute_bounding_sphere();
        geometry.apply_matrix4(&Matrix4::make_scale(-1.0, 1.0, 1.0));
        let normal = geometry.get_attribute("normal").unwrap();
        for i in 0..normal.count() {
            assert!((normal.get_component(i, 0)).abs() < 1e-6);
            assert!((normal.get_component(i, 1)).abs() < 1e-6);
            assert!((normal.get_component(i, 2) - 1.0).abs() < 1e-6);
        }
        let box_ = geometry.bounding_box.as_ref().unwrap();
        assert_eq!(box_.min, Vector3::new(-1.0, 0.0, 0.0));
        assert_eq!(box_.max, Vector3::new(0.0, 1.0, 0.0));
    }
}
