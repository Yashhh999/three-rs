//! `BufferAttribute` — 1:1 Rust port of Three.js r188 `src/core/BufferAttribute.js`.
//!
//! A `BufferAttribute` stores vertex data (positions, normals, UVs, colours and
//! custom attributes) in a contiguous `bytemuck::Pod` array so that the renderer
//! can upload it to the GPU with a single `queue.write_buffer` call — no
//! marshalling, no copies.
//!
//! # Differences from the JavaScript source
//!
//! * The typed array is replaced by a generic `Vec<T>` where `T: bytemuck::Pod`.
//! * `count` is a method (`array.len() / itemSize`) instead of a cached field.
//! * `version` is stored explicitly so that [`BufferAttribute::needs_update`]
//!   can bump it (the frozen contract omits the field but requires the method).
//! * `updateRanges: []` is collapsed to the contract's single
//!   `update_range: Option<(u32, u32)>`. [`BufferAttribute::add_update_range`]
//!   unions the new range with any pending one (a conservative superset, which
//!   is always safe for an upload) and [`BufferAttribute::clear_update_ranges`]
//!   clears it.
//! * `EventDispatcher` is not ported; there is no `dispose()` event.
//! * `gpuType` and `name` are omitted (not part of the frozen contract).
//! * `Float16BufferAttribute` / `Uint8ClampedBufferAttribute` are omitted: the
//!   workspace has no `half` dependency in this crate and `u8` clamping is
//!   represented by [`Attribute::NormU8`](crate::Attribute::NormU8).

#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::float_cmp)]
#![allow(clippy::float_cmp_const)]
#![allow(clippy::imprecise_flops)]
#![allow(clippy::suboptimal_flops)]
#![allow(clippy::op_ref)]
#![allow(clippy::multiple_inherent_impl)]

use std::ops::{Deref, DerefMut};

use bytemuck::Pod;
use three_math::{BufferAttributeView, ComponentType, Matrix3, Matrix4, denormalize, normalize};

/// The intended usage pattern of a buffer's data store.
///
/// Mirrors the `StaticDrawUsage` / `DynamicDrawUsage` / `StreamDrawUsage` family
/// from Three.js `src/constants.js`. The read/copy variants are provided for
/// completeness even though the frozen contract only names the three draw
/// usages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Usage {
    /// Data is specified once and used many times (`gl.STATIC_DRAW`).
    #[default]
    StaticDraw,
    /// Data is modified occasionally and used many times (`gl.DYNAMIC_DRAW`).
    DynamicDraw,
    /// Data is modified every frame and used a few times (`gl.STREAM_DRAW`).
    StreamDraw,
    /// Data is specified once and read many times (`gl.STATIC_READ`).
    StaticRead,
    /// Data is modified occasionally and read many times (`gl.DYNAMIC_READ`).
    DynamicRead,
    /// Data is modified every frame and read a few times (`gl.STREAM_READ`).
    StreamRead,
    /// Data is specified once and copied many times (`gl.STATIC_COPY`).
    StaticCopy,
    /// Data is modified occasionally and copied many times (`gl.DYNAMIC_COPY`).
    DynamicCopy,
    /// Data is modified every frame and copied a few times (`gl.STREAM_COPY`).
    StreamCopy,
}

impl Usage {
    /// Returns the WebGL usage constant for this usage (`gl.STATIC_DRAW`, ...).
    ///
    /// The numeric values match `three_core::constants::{StaticDrawUsage,
    /// DynamicDrawUsage, StreamDrawUsage}` and the rest of the GL enum.
    #[must_use]
    pub const fn as_gl_constant(self) -> u32 {
        match self {
            Self::StaticDraw => 35_044,
            Self::DynamicDraw => 35_048,
            Self::StreamDraw => 35_040,
            Self::StaticRead => 35_045,
            Self::DynamicRead => 35_049,
            Self::StreamRead => 35_041,
            Self::StaticCopy => 35_046,
            Self::DynamicCopy => 35_050,
            Self::StreamCopy => 35_042,
        }
    }
}

/// A scalar `bytemuck::Pod` type with Three.js typed-array normalization
/// semantics.
///
/// Implemented for the seven scalar component types used by
/// [`BufferAttribute`]. The trait is public because it appears in the bounds of
/// the component-accessor impl blocks; it is sealed by convention (do not
/// implement it for foreign types).
pub trait PodScalar: Pod + Copy + 'static {
    /// Returns the [`ComponentType`] this scalar maps to.
    fn component_type() -> ComponentType;
    /// Converts the raw stored value to `f32` (no denormalization).
    fn to_f32(self) -> f32;
    /// Converts an `f32` back to the stored type, replicating the JavaScript
    /// typed-array assignment (modulo wrap, not Rust saturating casts).
    fn from_f32(value: f32) -> Self;
}

impl PodScalar for f32 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::F32
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        value
    }
}

impl PodScalar for u8 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::U8
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_u8(value)
    }
}

impl PodScalar for u16 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::U16
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_u16(value)
    }
}

impl PodScalar for u32 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::U32
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_u32(value)
    }
}

impl PodScalar for i8 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::I8
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_i8(value)
    }
}

impl PodScalar for i16 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::I16
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_i16(value)
    }
}

impl PodScalar for i32 {
    #[inline]
    fn component_type() -> ComponentType {
        ComponentType::I32
    }
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(value: f32) -> Self {
        js_to_i32(value)
    }
}

/// Returns the number of scalar components per item for `T`.
///
/// Scalar types (`f32`, `u8`, ...) store one scalar per item; the vector types
/// `[f32; 2]`, `[f32; 3]`, `[f32; 4]` store `N` scalars per item. This is the
/// "specialization lite" that lets the single generic
/// [`BufferAttribute::count`] serve both layouts.
fn scalars_per_item<T: 'static>() -> usize {
    let id = core::any::TypeId::of::<T>();
    if id == core::any::TypeId::of::<[f32; 2]>() {
        2
    } else if id == core::any::TypeId::of::<[f32; 3]>() {
        3
    } else if id == core::any::TypeId::of::<[f32; 4]>() {
        4
    } else {
        1
    }
}

/// ECMAScript `ToUint8` / `ToUint16` / `ToUint32` conversion of a float.
///
/// JavaScript typed-array assignment truncates toward zero and then wraps
/// modulo `2^bits` (two's complement for the signed types). Rust's `as` casts
/// *saturate*, which is not parity, so the conversion is spelled out.
#[inline]
fn js_to_uint(value: f32, bits: u32) -> u64 {
    if !value.is_finite() {
        return 0;
    }
    let truncated = value.trunc();
    let modulus = 1u64 << bits;
    // `i64` saturates for |value| > i64::MAX; `rem_euclid` still yields a
    // deterministic two's-complement-style wrap for every realistic input.
    (truncated as i64).rem_euclid(modulus as i64) as u64
}

/// ECMAScript `ToUint8`.
#[inline]
fn js_to_u8(value: f32) -> u8 {
    js_to_uint(value, 8) as u8
}

/// ECMAScript `ToUint16`.
#[inline]
fn js_to_u16(value: f32) -> u16 {
    js_to_uint(value, 16) as u16
}

/// ECMAScript `ToUint32`.
#[inline]
fn js_to_u32(value: f32) -> u32 {
    js_to_uint(value, 32) as u32
}

/// ECMAScript `ToInt8`.
#[inline]
fn js_to_i8(value: f32) -> i8 {
    js_to_uint(value, 8) as u8 as i8
}

/// ECMAScript `ToInt16`.
#[inline]
fn js_to_i16(value: f32) -> i16 {
    js_to_uint(value, 16) as u16 as i16
}

/// ECMAScript `ToInt32`.
#[inline]
fn js_to_i32(value: f32) -> i32 {
    js_to_uint(value, 32) as u32 as i32
}

/// A contiguous, `Pod` vertex-attribute buffer.
///
/// The generic parameter `T` is the scalar component type (`f32`, `u8`, ...).
/// Vector-valued attributes are stored either as a flat `f32` array with
/// `item_size == 2/3/4` (the direct translation of `Float32BufferAttribute`) or
/// as an array of `[f32; N]` (see [`crate::Attribute::V2`], [`crate::Attribute::V3`]
/// and [`crate::Attribute::V4`]).
#[derive(Clone, Debug, PartialEq)]
pub struct BufferAttribute<T: Pod> {
    /// The contiguous array holding the attribute data. It should have
    /// `item_size * num_vertices` elements.
    pub array: Vec<T>,
    /// The number of values of the array associated with a particular vertex.
    pub item_size: u32,
    /// Applies to integer data only: how the underlying data maps to GLSL.
    pub normalized: bool,
    /// The intended usage pattern of the data store.
    pub usage: Usage,
    /// The pending GPU update range, in scalar components.
    pub update_range: Option<(u32, u32)>,
    /// Incremented every time [`BufferAttribute::needs_update`] is called.
    pub version: u32,
}

impl<T: Pod> Default for BufferAttribute<T> {
    fn default() -> Self {
        Self {
            array: Vec::new(),
            item_size: 0,
            normalized: false,
            usage: Usage::StaticDraw,
            update_range: None,
            version: 0,
        }
    }
}

impl<T: Pod> BufferAttribute<T> {
    /// Constructs a new buffer attribute from `array` and `item_size`.
    ///
    /// `normalized` defaults to `false` and `usage` to [`Usage::StaticDraw`],
    /// matching the JavaScript constructor.
    #[must_use]
    pub fn new(array: Vec<T>, item_size: u32) -> Self {
        Self {
            array,
            item_size,
            normalized: false,
            usage: Usage::StaticDraw,
            update_range: None,
            version: 0,
        }
    }

    /// Constructs a new buffer attribute with explicit normalization.
    #[must_use]
    pub fn with_normalized(array: Vec<T>, item_size: u32, normalized: bool) -> Self {
        Self {
            array,
            item_size,
            normalized,
            usage: Usage::StaticDraw,
            update_range: None,
            version: 0,
        }
    }

    /// The number of items (vertices) stored in this attribute.
    ///
    /// Computed as `array.len() * scalars_per_item / item_size`. Scalar types
    /// (`f32`, `u8`, ...) store one scalar per item; the vector types
    /// `[f32; 2]` / `[f32; 3]` / `[f32; 4]` store `N` scalars per item, so the
    /// same formula is correct for both layouts. Returns `0` when
    /// `item_size == 0` (the JavaScript source would produce `Infinity` /
    /// `NaN`).
    #[must_use]
    pub fn count(&self) -> u32 {
        if self.item_size == 0 {
            return 0;
        }
        ((self.array.len() * scalars_per_item::<T>()) / self.item_size as usize) as u32
    }

    /// The number of scalar components in [`BufferAttribute::array`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.array.len()
    }

    /// Returns `true` when the underlying array is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.array.is_empty()
    }

    /// Returns the number of values associated with a particular vertex.
    #[must_use]
    pub fn item_size(&self) -> u32 {
        self.item_size
    }

    /// Returns `true` when integer data is normalized on upload.
    #[must_use]
    pub const fn normalized(&self) -> bool {
        self.normalized
    }

    /// Returns the intended usage pattern.
    #[must_use]
    pub const fn usage(&self) -> Usage {
        self.usage
    }

    /// Sets the intended usage pattern.
    pub fn set_usage(&mut self, usage: Usage) -> &mut Self {
        self.usage = usage;
        self
    }

    /// Returns the attribute version (bumped by [`BufferAttribute::needs_update`]).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the pending GPU update range, if any.
    #[must_use]
    pub const fn update_range(&self) -> Option<(u32, u32)> {
        self.update_range
    }

    /// Writes `value` at vertex `index`.
    ///
    /// # Panics
    /// Panics if `index * item_size + value.len()` exceeds the array length.
    pub fn set(&mut self, index: u32, value: &[T]) {
        let base = index as usize * self.item_size as usize;
        self.array[base..base + value.len()].copy_from_slice(value);
    }

    /// Returns a copy of the `item_size` values at vertex `index`.
    ///
    /// # Panics
    /// Panics if `index` is out of range.
    #[must_use]
    pub fn get(&self, index: u32) -> Vec<T>
    where
        T: Clone,
    {
        let base = index as usize * self.item_size as usize;
        self.array[base..base + self.item_size as usize].to_vec()
    }

    /// Returns the raw bytes of the underlying array (zero-copy GPU upload).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.array)
    }

    /// Returns a deep copy of the underlying array.
    #[must_use]
    pub fn clone_array(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.array.clone()
    }

    /// Returns a shared slice of the underlying array.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.array
    }

    /// Returns an exclusive slice of the underlying array.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.array
    }

    /// Flags the attribute as changed; increments [`BufferAttribute::version`].
    pub fn needs_update(&mut self) {
        self.version += 1;
    }

    /// Adds a range of scalar components to be uploaded on the next
    /// [`BufferAttribute::needs_update`].
    ///
    /// The frozen contract exposes a single `update_range`, so the new range is
    /// unioned with any pending range (a conservative superset, which is always
    /// safe for an upload).
    pub fn add_update_range(&mut self, start: u32, count: u32) {
        let end = start.saturating_add(count);
        self.update_range = Some(match self.update_range {
            Some((prev_start, prev_count)) => {
                let prev_end = prev_start.saturating_add(prev_count);
                (
                    prev_start.min(start),
                    prev_end.max(end) - prev_start.min(start),
                )
            }
            None => (start, count),
        });
    }

    /// Clears all pending GPU update ranges.
    pub fn clear_update_ranges(&mut self) {
        self.update_range = None;
    }

    /// Copies `value` into the underlying array at scalar `offset`.
    ///
    /// Mirrors the JavaScript `array.set(value, offset)`.
    ///
    /// # Panics
    /// Panics if `offset + value.len()` exceeds the array length.
    pub fn set_array(&mut self, value: &[T], offset: u32) {
        let offset = offset as usize;
        self.array[offset..offset + value.len()].copy_from_slice(value);
    }

    /// Copies the item at `index2` of `attribute` to the item at `index1` of
    /// this attribute.
    ///
    /// # Panics
    /// Panics if either index is out of range.
    pub fn copy_at(&mut self, index1: u32, attribute: &Self, index2: u32) {
        let dst = index1 as usize * self.item_size as usize;
        let src = index2 as usize * attribute.item_size as usize;
        let len = self.item_size as usize;
        self.array[dst..dst + len].copy_from_slice(&attribute.array[src..src + len]);
    }

    /// Copies `array` into the underlying array (same length).
    ///
    /// # Panics
    /// Panics if the lengths differ.
    pub fn copy_array(&mut self, array: &[T]) {
        self.array.copy_from_slice(array);
    }

    /// Copies the values of `source` into this instance.
    pub fn copy(&mut self, source: &Self) -> &mut Self
    where
        T: Clone,
    {
        self.array.clone_from(&source.array);
        self.item_size = source.item_size;
        self.normalized = source.normalized;
        self.usage = source.usage;
        self.version = source.version;
        self.update_range = source.update_range;
        self
    }

    /// Resizes the underlying array to `count * item_size` elements.
    pub fn resize(&mut self, count: u32, value: T)
    where
        T: Clone,
    {
        self.array
            .resize(count as usize * self.item_size as usize, value);
    }

    /// Fills the underlying array with `value`.
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.array.fill(value);
    }
}

/// Component-level access used by the matrix-transform helpers.
///
/// Implemented for every concrete scalar/vector instantiation of
/// [`BufferAttribute`] by the macros below, and for
/// [`crate::InterleavedBufferAttribute`].
pub(crate) trait ComponentAccess {
    fn count(&self) -> u32;
    fn item_size(&self) -> u32;
    fn get_component(&self, index: u32, component: u32) -> f32;
    fn set_component(&mut self, index: u32, component: u32, value: f32);
}

/// Computes the normal matrix (inverse transpose of the upper-left 3x3) of
/// `m`, mirroring `Matrix3.getNormalMatrix` operation-for-operation.
///
/// Implemented from the raw `elements` arrays so that the geometry code does
/// not depend on the exact receiver style of the `three-math` matrix API.
#[must_use]
pub(crate) fn normal_matrix_from_matrix4(m: &Matrix4) -> Matrix3 {
    let e = m.elements;
    // Matrix3.setFromMatrix4: upper-left 3x3, column-major.
    let mut te = [e[0], e[1], e[2], e[4], e[5], e[6], e[8], e[9], e[10]];
    // Matrix3.invert (column-major).
    let n11 = te[0];
    let n21 = te[1];
    let n31 = te[2];
    let n12 = te[3];
    let n22 = te[4];
    let n32 = te[5];
    let n13 = te[6];
    let n23 = te[7];
    let n33 = te[8];
    let t11 = n33 * n22 - n32 * n23;
    let t12 = n32 * n13 - n33 * n12;
    let t13 = n23 * n12 - n22 * n13;
    let det = n11 * t11 + n21 * t12 + n31 * t13;
    if det == 0.0 {
        return Matrix3 { elements: [0.0; 9] };
    }
    let det_inv = 1.0 / det;
    te[0] = t11 * det_inv;
    te[1] = (n31 * n23 - n33 * n21) * det_inv;
    te[2] = (n32 * n21 - n31 * n22) * det_inv;
    te[3] = t12 * det_inv;
    te[4] = (n33 * n11 - n31 * n13) * det_inv;
    te[5] = (n31 * n12 - n32 * n11) * det_inv;
    te[6] = t13 * det_inv;
    te[7] = (n21 * n13 - n23 * n11) * det_inv;
    te[8] = (n22 * n11 - n21 * n12) * det_inv;
    // Matrix3.transpose.
    te.swap(1, 3);
    te.swap(2, 6);
    te.swap(5, 7);
    Matrix3 { elements: te }
}

/// Normalizes `(x, y, z)` in place, mirroring `Vector3.normalize`
/// (`divideScalar(length() || 1)`).
#[inline]
pub(crate) fn normalize_vec(x: &mut f32, y: &mut f32, z: &mut f32) {
    let len = ((*x) * (*x) + (*y) * (*y) + (*z) * (*z)).sqrt();
    // `length() || 1`: NaN and 0 both fall back to a divisor of 1.
    let divisor = if len > 0.0 { len } else { 1.0 };
    *x /= divisor;
    *y /= divisor;
    *z /= divisor;
}

pub(crate) fn apply_matrix3_access<A: ComponentAccess>(attr: &mut A, m: &Matrix3) {
    let e = m.elements;
    match attr.item_size() {
        2 => {
            for i in 0..attr.count() {
                let x = attr.get_component(i, 0);
                let y = attr.get_component(i, 1);
                let w = 1.0 / (e[2] * x + e[5] * y + e[8]);
                let nx = (e[0] * x + e[3] * y + e[6]) * w;
                let ny = (e[1] * x + e[4] * y + e[7]) * w;
                attr.set_component(i, 0, nx);
                attr.set_component(i, 1, ny);
            }
        }
        3 => {
            for i in 0..attr.count() {
                let x = attr.get_component(i, 0);
                let y = attr.get_component(i, 1);
                let z = attr.get_component(i, 2);
                attr.set_component(i, 0, e[0] * x + e[3] * y + e[6] * z);
                attr.set_component(i, 1, e[1] * x + e[4] * y + e[7] * z);
                attr.set_component(i, 2, e[2] * x + e[5] * y + e[8] * z);
            }
        }
        _ => {}
    }
}

pub(crate) fn apply_matrix4_access<A: ComponentAccess>(attr: &mut A, m: &Matrix4) {
    if attr.item_size() < 3 {
        return;
    }
    let e = m.elements;
    for i in 0..attr.count() {
        let x = attr.get_component(i, 0);
        let y = attr.get_component(i, 1);
        let z = attr.get_component(i, 2);
        // Vector3.applyMatrix4 without the perspective divide (CONTRACTS.md
        // §4.3: the divide belongs to transform_vector4_array).
        attr.set_component(i, 0, e[0] * x + e[4] * y + e[8] * z + e[12]);
        attr.set_component(i, 1, e[1] * x + e[5] * y + e[9] * z + e[13]);
        attr.set_component(i, 2, e[2] * x + e[6] * y + e[10] * z + e[14]);
    }
}

pub(crate) fn apply_normal_matrix_access<A: ComponentAccess>(attr: &mut A, m: &Matrix3) {
    if attr.item_size() < 3 {
        return;
    }
    let e = m.elements;
    for i in 0..attr.count() {
        let x = attr.get_component(i, 0);
        let y = attr.get_component(i, 1);
        let z = attr.get_component(i, 2);
        // Vector3.applyNormalMatrix == applyMatrix3(m).normalize().
        let mut nx = e[0] * x + e[3] * y + e[6] * z;
        let mut ny = e[1] * x + e[4] * y + e[7] * z;
        let mut nz = e[2] * x + e[5] * y + e[8] * z;
        normalize_vec(&mut nx, &mut ny, &mut nz);
        attr.set_component(i, 0, nx);
        attr.set_component(i, 1, ny);
        attr.set_component(i, 2, nz);
    }
}

pub(crate) fn transform_direction_access<A: ComponentAccess>(attr: &mut A, m: &Matrix4) {
    if attr.item_size() < 3 {
        return;
    }
    let e = m.elements;
    for i in 0..attr.count() {
        let x = attr.get_component(i, 0);
        let y = attr.get_component(i, 1);
        let z = attr.get_component(i, 2);
        // Vector3.transformDirection: upper-left 3x3, then normalize.
        let mut nx = e[0] * x + e[4] * y + e[8] * z;
        let mut ny = e[1] * x + e[5] * y + e[9] * z;
        let mut nz = e[2] * x + e[6] * y + e[10] * z;
        normalize_vec(&mut nx, &mut ny, &mut nz);
        attr.set_component(i, 0, nx);
        attr.set_component(i, 1, ny);
        attr.set_component(i, 2, nz);
    }
}

/// Generates the inherent component accessors and the [`BufferAttributeView`]
/// impl for a concrete `BufferAttribute<T>`.
macro_rules! impl_component_methods {
    ($t:ty) => {
        impl BufferAttribute<$t> {
            /// Returns the denormalized component `component` of vertex `index`.
            ///
            /// # Panics
            /// Panics if the component index is out of range.
            #[inline]
            #[must_use]
            pub fn get_component(&self, index: u32, component: u32) -> f32 {
                <Self as ComponentAccess>::get_component(self, index, component)
            }

            /// Sets component `component` of vertex `index` to `value`.
            ///
            /// # Panics
            /// Panics if the component index is out of range.
            #[inline]
            pub fn set_component(&mut self, index: u32, component: u32, value: f32) {
                <Self as ComponentAccess>::set_component(self, index, component, value);
            }

            /// Returns the x component of vertex `index`.
            #[inline]
            #[must_use]
            pub fn get_x(&self, index: u32) -> f32 {
                self.get_component(index, 0)
            }

            /// Returns the y component of vertex `index`.
            #[inline]
            #[must_use]
            pub fn get_y(&self, index: u32) -> f32 {
                self.get_component(index, 1)
            }

            /// Returns the z component of vertex `index`.
            #[inline]
            #[must_use]
            pub fn get_z(&self, index: u32) -> f32 {
                self.get_component(index, 2)
            }

            /// Returns the w component of vertex `index`.
            #[inline]
            #[must_use]
            pub fn get_w(&self, index: u32) -> f32 {
                self.get_component(index, 3)
            }

            /// Sets the x component of vertex `index`.
            #[inline]
            pub fn set_x(&mut self, index: u32, x: f32) -> &mut Self {
                self.set_component(index, 0, x);
                self
            }

            /// Sets the y component of vertex `index`.
            #[inline]
            pub fn set_y(&mut self, index: u32, y: f32) -> &mut Self {
                self.set_component(index, 1, y);
                self
            }

            /// Sets the z component of vertex `index`.
            #[inline]
            pub fn set_z(&mut self, index: u32, z: f32) -> &mut Self {
                self.set_component(index, 2, z);
                self
            }

            /// Sets the w component of vertex `index`.
            #[inline]
            pub fn set_w(&mut self, index: u32, w: f32) -> &mut Self {
                self.set_component(index, 3, w);
                self
            }

            /// Sets the x and y components of vertex `index`.
            #[inline]
            pub fn set_xy(&mut self, index: u32, x: f32, y: f32) -> &mut Self {
                self.set_component(index, 0, x);
                self.set_component(index, 1, y);
                self
            }

            /// Sets the x, y and z components of vertex `index`.
            #[inline]
            pub fn set_xyz(&mut self, index: u32, x: f32, y: f32, z: f32) -> &mut Self {
                self.set_component(index, 0, x);
                self.set_component(index, 1, y);
                self.set_component(index, 2, z);
                self
            }

            /// Sets the x, y, z and w components of vertex `index`.
            #[inline]
            pub fn set_xyzw(&mut self, index: u32, x: f32, y: f32, z: f32, w: f32) -> &mut Self {
                self.set_component(index, 0, x);
                self.set_component(index, 1, y);
                self.set_component(index, 2, z);
                self.set_component(index, 3, w);
                self
            }

            /// Applies the 3x3 matrix `m` to every vertex (item size 2 or 3).
            pub fn apply_matrix3(&mut self, m: &Matrix3) -> &mut Self {
                apply_matrix3_access(self, m);
                self
            }

            /// Applies the 4x4 matrix `m` to every vertex (item size >= 3).
            pub fn apply_matrix4(&mut self, m: &Matrix4) -> &mut Self {
                apply_matrix4_access(self, m);
                self
            }

            /// Applies the 3x3 normal matrix `m` to every vertex (item size >= 3).
            pub fn apply_normal_matrix(&mut self, m: &Matrix3) -> &mut Self {
                apply_normal_matrix_access(self, m);
                self
            }

            /// Applies the 4x4 matrix `m` to every direction vector (item size >= 3).
            pub fn transform_direction(&mut self, m: &Matrix4) -> &mut Self {
                transform_direction_access(self, m);
                self
            }
        }

        impl BufferAttributeView for BufferAttribute<$t> {
            #[inline]
            fn get_x(&self, index: u32) -> f32 {
                BufferAttribute::<$t>::get_x(self, index)
            }
            #[inline]
            fn get_y(&self, index: u32) -> f32 {
                BufferAttribute::<$t>::get_y(self, index)
            }
            #[inline]
            fn get_z(&self, index: u32) -> f32 {
                BufferAttribute::<$t>::get_z(self, index)
            }
            #[inline]
            fn get_w(&self, index: u32) -> f32 {
                BufferAttribute::<$t>::get_w(self, index)
            }
        }
    };
}

/// Generates the [`ComponentAccess`] impl for a scalar `BufferAttribute<T>`.
macro_rules! impl_scalar_attribute {
    ($t:ty, $ct:path) => {
        impl ComponentAccess for BufferAttribute<$t> {
            #[inline]
            fn count(&self) -> u32 {
                BufferAttribute::<$t>::count(self)
            }
            #[inline]
            fn item_size(&self) -> u32 {
                self.item_size
            }
            #[inline]
            fn get_component(&self, index: u32, component: u32) -> f32 {
                let idx = (index * self.item_size + component) as usize;
                let raw = self.array[idx];
                let value = raw.to_f32();
                if self.normalized {
                    denormalize(value, $ct)
                } else {
                    value
                }
            }
            #[inline]
            fn set_component(&mut self, index: u32, component: u32, value: f32) {
                let idx = (index * self.item_size + component) as usize;
                let value = if self.normalized {
                    normalize(value, $ct)
                } else {
                    value
                };
                self.array[idx] = <$t as PodScalar>::from_f32(value);
            }
        }
        impl_component_methods!($t);
    };
}

/// Generates the [`ComponentAccess`] impl for a vector `BufferAttribute<[f32; N]>`.
macro_rules! impl_vector_attribute {
    ($t:ty) => {
        impl ComponentAccess for BufferAttribute<$t> {
            #[inline]
            fn count(&self) -> u32 {
                BufferAttribute::<$t>::count(self)
            }
            #[inline]
            fn item_size(&self) -> u32 {
                self.item_size
            }
            #[inline]
            fn get_component(&self, index: u32, component: u32) -> f32 {
                self.array[index as usize][component as usize]
            }
            #[inline]
            fn set_component(&mut self, index: u32, component: u32, value: f32) {
                self.array[index as usize][component as usize] = value;
            }
        }
        impl_component_methods!($t);
    };
}

impl_scalar_attribute!(f32, ComponentType::F32);
impl_scalar_attribute!(u8, ComponentType::U8);
impl_scalar_attribute!(u16, ComponentType::U16);
impl_scalar_attribute!(u32, ComponentType::U32);
impl_scalar_attribute!(i8, ComponentType::I8);
impl_scalar_attribute!(i16, ComponentType::I16);
impl_scalar_attribute!(i32, ComponentType::I32);

impl_vector_attribute!([f32; 2]);
impl_vector_attribute!([f32; 3]);
impl_vector_attribute!([f32; 4]);

/// Convenient type alias for a `Float32BufferAttribute`.
pub type Float32BufferAttribute = BufferAttribute<f32>;
/// Convenient type alias for a `Uint16BufferAttribute`.
pub type Uint16BufferAttribute = BufferAttribute<u16>;
/// Convenient type alias for a `Uint32BufferAttribute`.
pub type Uint32BufferAttribute = BufferAttribute<u32>;
/// Convenient type alias for an `Int8BufferAttribute`.
pub type Int8BufferAttribute = BufferAttribute<i8>;
/// Convenient type alias for a `Uint8BufferAttribute`.
pub type Uint8BufferAttribute = BufferAttribute<u8>;
/// Convenient type alias for an `Int16BufferAttribute`.
pub type Int16BufferAttribute = BufferAttribute<i16>;
/// Convenient type alias for an `Int32BufferAttribute`.
pub type Int32BufferAttribute = BufferAttribute<i32>;

/// An instanced version of a [`BufferAttribute`].
///
/// Mirrors Three.js `src/core/InstancedBufferAttribute.js`. `mesh_per_attribute`
/// defines how often a value of this attribute is repeated: `1` means each
/// value is used for a single instance, `2` means each value is used for two
/// consecutive instances, and so on.
///
/// The frozen [`crate::Attribute`] enum has no instanced variant, so instanced
/// attributes are stored standalone (or wrapped by the renderer) rather than
/// inside a geometry's attribute map.
#[derive(Clone, Debug, PartialEq)]
pub struct InstancedBufferAttribute<T: Pod> {
    /// The underlying buffer attribute.
    pub attribute: BufferAttribute<T>,
    /// How often a value of this attribute is repeated across instances.
    pub mesh_per_attribute: u32,
}

impl<T: Pod> Deref for InstancedBufferAttribute<T> {
    type Target = BufferAttribute<T>;

    fn deref(&self) -> &Self::Target {
        &self.attribute
    }
}

impl<T: Pod> DerefMut for InstancedBufferAttribute<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.attribute
    }
}

impl<T: Pod> InstancedBufferAttribute<T> {
    /// Constructs a new instanced buffer attribute.
    #[must_use]
    pub fn new(array: Vec<T>, item_size: u32, mesh_per_attribute: u32) -> Self {
        Self {
            attribute: BufferAttribute::new(array, item_size),
            mesh_per_attribute,
        }
    }

    /// Constructs a new instanced buffer attribute with explicit normalization.
    #[must_use]
    pub fn with_normalized(
        array: Vec<T>,
        item_size: u32,
        normalized: bool,
        mesh_per_attribute: u32,
    ) -> Self {
        Self {
            attribute: BufferAttribute::with_normalized(array, item_size, normalized),
            mesh_per_attribute,
        }
    }

    /// Returns how often a value of this attribute is repeated.
    #[must_use]
    pub const fn mesh_per_attribute(&self) -> u32 {
        self.mesh_per_attribute
    }

    /// Sets how often a value of this attribute is repeated.
    pub fn set_mesh_per_attribute(&mut self, mesh_per_attribute: u32) -> &mut Self {
        self.mesh_per_attribute = mesh_per_attribute;
        self
    }

    /// Returns the raw bytes of the underlying array.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.attribute.as_bytes()
    }

    /// Consumes this attribute and returns the inner [`BufferAttribute`].
    #[must_use]
    pub fn into_attribute(self) -> BufferAttribute<T> {
        self.attribute
    }

    /// Copies the values of `source` into this instance.
    pub fn copy(&mut self, source: &Self) -> &mut Self
    where
        T: Clone,
    {
        let _ = self.attribute.copy(&source.attribute);
        self.mesh_per_attribute = source.mesh_per_attribute;
        self
    }
}

#[cfg(test)]
mod tests {
    #![allow(unused_results)] // tests intentionally discard builder-style returns
    #![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` is clearer than `assert_eq!(x.len(), 0)`

    use super::*;
    use std::mem::size_of;
    use three_math::Matrix4;

    #[test]
    fn buffer_attribute_count_set_get() {
        let mut attr = BufferAttribute::new(vec![0.0f32; 9], 3);
        assert_eq!(attr.count(), 3);
        assert_eq!(attr.item_size(), 3);
        assert_eq!(attr.len(), 9);
        assert!(!attr.is_empty());

        attr.set(1, &[1.0, 2.0, 3.0]);
        assert_eq!(attr.get(1), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            attr.array,
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
        );

        // item_size == 0 guards the division.
        let empty = BufferAttribute::<f32>::new(Vec::new(), 0);
        assert_eq!(empty.count(), 0);
    }

    #[test]
    fn buffer_attribute_vector_count() {
        // Vector-typed attributes store one element per vertex.
        let v3 = BufferAttribute::new(vec![[0.0f32; 3]; 4], 3);
        assert_eq!(v3.count(), 4);
        let v2 = BufferAttribute::new(vec![[0.0f32; 2]; 5], 2);
        assert_eq!(v2.count(), 5);
        let v4 = BufferAttribute::new(vec![[0.0f32; 4]; 3], 4);
        assert_eq!(v4.count(), 3);
        // Flat / scalar attributes store item_size scalars per vertex.
        let f32attr = BufferAttribute::new(vec![0.0f32; 12], 3);
        assert_eq!(f32attr.count(), 4);
        let u8attr = BufferAttribute::new(vec![0u8; 12], 3);
        assert_eq!(u8attr.count(), 4);
        let u16attr = BufferAttribute::new(vec![0u16; 6], 2);
        assert_eq!(u16attr.count(), 3);
    }

    #[test]
    fn buffer_attribute_component_access() {
        let mut attr = BufferAttribute::new(vec![0.0f32; 6], 3);
        attr.set_xyz(0, 1.0, 2.0, 3.0);
        attr.set_xyz(1, 4.0, 5.0, 6.0);
        assert_eq!(attr.get_x(0), 1.0);
        assert_eq!(attr.get_y(0), 2.0);
        assert_eq!(attr.get_z(0), 3.0);
        assert_eq!(attr.get_component(1, 2), 6.0);

        attr.set_component(0, 1, 20.0);
        assert_eq!(attr.get_component(0, 1), 20.0);
        attr.set_x(1, 40.0);
        assert_eq!(attr.get_x(1), 40.0);
        attr.set_xy(1, 41.0, 42.0);
        assert_eq!(attr.get_component(1, 0), 41.0);
        assert_eq!(attr.get_component(1, 1), 42.0);

        // Vector-typed attributes.
        let mut v3 = BufferAttribute::new(vec![[0.0f32; 3]; 2], 3);
        v3.set_xyz(0, 1.0, 2.0, 3.0);
        assert_eq!(v3.get_x(0), 1.0);
        assert_eq!(v3.get_component(0, 2), 3.0);
        v3.set_component(1, 0, 9.0);
        assert_eq!(v3.array[1], [9.0, 0.0, 0.0]);

        let mut v2 = BufferAttribute::new(vec![[0.0f32; 2]; 2], 2);
        v2.set_xy(0, 1.0, 2.0);
        assert_eq!(v2.get_y(0), 2.0);

        let mut v4 = BufferAttribute::new(vec![[0.0f32; 4]; 1], 4);
        v4.set_xyzw(0, 1.0, 2.0, 3.0, 4.0);
        assert_eq!(v4.get_w(0), 4.0);
    }

    #[test]
    fn buffer_attribute_normalized_roundtrip() {
        // u8 normalized: 1.0 -> 255, 0.5 -> 128 (Math.round(127.5) == 128).
        let mut attr = BufferAttribute::<u8>::with_normalized(vec![0u8; 3], 1, true);
        attr.set_component(0, 0, 1.0);
        attr.set_component(1, 0, 0.5);
        attr.set_component(2, 0, 0.0);
        assert_eq!(attr.array, [255, 128, 0]);
        assert!((attr.get_component(0, 0) - 1.0).abs() < 1e-6);
        assert!((attr.get_component(1, 0) - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(attr.get_component(2, 0), 0.0);

        // Non-normalized u8 returns the raw integer as f32.
        let mut raw = BufferAttribute::<u8>::new(vec![0u8; 1], 1);
        raw.set_component(0, 0, 255.0);
        assert_eq!(raw.get_component(0, 0), 255.0);

        // i8 normalized: -1.0 -> -128 (round(-127) == -127, wrap -> -127).
        let mut i8attr = BufferAttribute::<i8>::with_normalized(vec![0i8; 1], 1, true);
        i8attr.set_component(0, 0, -1.0);
        assert_eq!(i8attr.array[0], -127);
        assert!((i8attr.get_component(0, 0) - (-127.0 / 127.0)).abs() < 1e-6);
    }

    #[test]
    fn buffer_attribute_needs_update_ranges() {
        let mut attr = BufferAttribute::new(vec![0.0f32; 3], 1);
        assert_eq!(attr.version(), 0);
        assert_eq!(attr.update_range(), None);

        attr.needs_update();
        attr.needs_update();
        assert_eq!(attr.version(), 2);

        attr.add_update_range(2, 4);
        assert_eq!(attr.update_range(), Some((2, 4)));
        // Union with the pending range.
        attr.add_update_range(0, 1);
        assert_eq!(attr.update_range(), Some((0, 6)));
        attr.add_update_range(10, 2);
        assert_eq!(attr.update_range(), Some((0, 12)));

        attr.clear_update_ranges();
        assert_eq!(attr.update_range(), None);
    }

    #[test]
    fn buffer_attribute_as_bytes() {
        let attr = BufferAttribute::new(vec![1.0f32, 2.0, 3.0], 3);
        let bytes = attr.as_bytes();
        assert_eq!(bytes.len(), 12);
        let expected: Vec<u8> = [
            &1.0f32.to_le_bytes()[..],
            &2.0f32.to_le_bytes()[..],
            &3.0f32.to_le_bytes()[..],
        ]
        .concat();
        assert_eq!(bytes, &expected[..]);

        let u16attr = BufferAttribute::new(vec![1u16, 2, 3], 1);
        assert_eq!(u16attr.as_bytes().len(), 6);

        // bytemuck::Pod size matches size_of for every scalar type.
        assert_eq!(bytemuck::bytes_of(&1.0f32).len(), size_of::<f32>());
        assert_eq!(bytemuck::bytes_of(&1u16).len(), size_of::<u16>());
        assert_eq!(bytemuck::bytes_of(&1u32).len(), size_of::<u32>());
        assert_eq!(bytemuck::bytes_of(&1i8).len(), size_of::<i8>());
        assert_eq!(bytemuck::bytes_of(&1i16).len(), size_of::<i16>());
        assert_eq!(bytemuck::bytes_of(&1i32).len(), size_of::<i32>());
        assert_eq!(bytemuck::bytes_of(&[1.0f32; 3]).len(), 12);
    }

    #[test]
    fn buffer_attribute_clone_array_copy() {
        let attr = BufferAttribute::new(vec![1.0f32, 2.0, 3.0], 3);
        let mut cloned = attr.clone_array();
        assert_eq!(cloned, vec![1.0, 2.0, 3.0]);
        cloned[0] = 99.0;
        assert_eq!(attr.array[0], 1.0);

        let mut other = BufferAttribute::new(vec![0.0f32; 3], 3);
        other.copy_array(&[4.0, 5.0, 6.0]);
        assert_eq!(other.array, [4.0, 5.0, 6.0]);
        other.copy(&attr);
        assert_eq!(other, attr);

        let mut dst = BufferAttribute::new(vec![0.0f32; 6], 3);
        dst.copy_at(1, &attr, 0);
        assert_eq!(dst.array, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);

        let mut resized = BufferAttribute::new(vec![1.0f32; 3], 3);
        resized.resize(2, 0.0);
        assert_eq!(resized.count(), 2);
        resized.fill(7.0);
        assert_eq!(resized.array, [7.0; 6]);
    }

    #[test]
    fn buffer_attribute_apply_matrix4() {
        let mut attr = BufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], 3);
        let m = Matrix4::make_translation(10.0, 20.0, 30.0);
        attr.apply_matrix4(&m);
        assert_eq!(attr.get_x(0), 11.0);
        assert_eq!(attr.get_y(0), 22.0);
        assert_eq!(attr.get_z(0), 33.0);
        assert_eq!(attr.get_x(1), 14.0);
        assert_eq!(attr.get_y(1), 25.0);
        assert_eq!(attr.get_z(1), 36.0);

        // item_size < 3 is a no-op.
        let mut vec2 = BufferAttribute::new(vec![1.0f32, 2.0], 2);
        vec2.apply_matrix4(&m);
        assert_eq!(vec2.array, [1.0, 2.0]);
    }

    #[test]
    fn buffer_attribute_apply_matrix3() {
        // 3D: pure translation-free scaling (column-major).
        let mut attr = BufferAttribute::new(vec![1.0f32, 2.0, 3.0], 3);
        let m = Matrix3::from_array(&[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        attr.apply_matrix3(&m);
        assert_eq!(attr.array, [2.0, 6.0, 12.0]);

        // 2D: Vector2.applyMatrix3 perspective divide.
        let mut attr2 = BufferAttribute::new(vec![1.0f32, 0.0], 2);
        let m2 = Matrix3::identity();
        attr2.apply_matrix3(&m2);
        assert_eq!(attr2.array, [1.0, 0.0]);
    }

    #[test]
    fn buffer_attribute_apply_normal_matrix() {
        let mut attr = BufferAttribute::new(vec![1.0f32, 1.0, 1.0], 3);
        // Non-uniform scale: the normal matrix is the inverse transpose.
        let m4 = Matrix4::make_scale(2.0, 1.0, 1.0);
        let nm = normal_matrix_from_matrix4(&m4);
        attr.apply_normal_matrix(&nm);
        // diag(0.5, 1, 1) applied to (1,1,1) = (0.5,1,1), then normalized.
        let x = attr.get_x(0);
        let y = attr.get_y(0);
        let z = attr.get_z(0);
        let len = (x * x + y * y + z * z).sqrt();
        assert!((len - 1.0).abs() < 1e-6, "len={len}");
        assert!((x / y - 0.5).abs() < 1e-6, "x={x} y={y}");
        assert!((y - z).abs() < 1e-6, "y={y} z={z}");
    }

    #[test]
    fn buffer_attribute_transform_direction() {
        let mut attr = BufferAttribute::new(vec![0.0f32, 1.0, 0.0], 3);
        let m = Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2);
        attr.transform_direction(&m);
        assert!((attr.get_x(0) - -1.0).abs() < 1e-6);
        assert!((attr.get_y(0)).abs() < 1e-6);
        // Direction vectors are normalized.
        assert!(
            (attr.get_x(0).powi(2) + attr.get_y(0).powi(2) + attr.get_z(0).powi(2) - 1.0).abs()
                < 1e-6
        );
    }

    #[test]
    fn buffer_attribute_js_typed_array_conversion() {
        // JavaScript typed-array assignment wraps modulo 2^bits.
        assert_eq!(js_to_u8(255.0), 255);
        assert_eq!(js_to_u8(256.0), 0);
        assert_eq!(js_to_u8(-1.0), 255);
        assert_eq!(js_to_u8(383.0), 127);
        assert_eq!(js_to_u8(f32::NAN), 0);
        assert_eq!(js_to_u8(f32::INFINITY), 0);

        assert_eq!(js_to_i8(127.0), 127);
        assert_eq!(js_to_i8(128.0), -128);
        assert_eq!(js_to_i8(-129.0), 127);

        assert_eq!(js_to_u16(65_535.0), 65_535);
        assert_eq!(js_to_u16(65_536.0), 0);
        // 2^32 - 1 is not representable in f32 (it rounds to 2^32); use a
        // representable value near the top of the range.
        assert_eq!(js_to_u32(4_294_967_040.0), 4_294_967_040);
        assert_eq!(js_to_u32(-1.0), u32::MAX);
        assert_eq!(js_to_i32(-1.0), -1);
    }

    #[test]
    fn usage_gl_constants() {
        assert_eq!(Usage::StaticDraw.as_gl_constant(), 35_044);
        assert_eq!(Usage::DynamicDraw.as_gl_constant(), 35_048);
        assert_eq!(Usage::StreamDraw.as_gl_constant(), 35_040);
        assert_eq!(Usage::default(), Usage::StaticDraw);
    }

    #[test]
    fn instanced_buffer_attribute_mesh_per_attribute() {
        let mut attr = InstancedBufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0], 3, 1);
        assert_eq!(attr.mesh_per_attribute(), 1);
        assert_eq!(attr.count(), 1);
        attr.set_mesh_per_attribute(2);
        assert_eq!(attr.mesh_per_attribute(), 2);
        attr.set_xyz(0, 5.0, 6.0, 7.0);
        assert_eq!(attr.get_component(0, 0), 5.0);

        let inner = attr.into_attribute();
        assert_eq!(inner.array, [5.0, 6.0, 7.0, 4.0]);

        let mut normalized =
            InstancedBufferAttribute::<u8>::with_normalized(vec![0u8; 2], 1, true, 1);
        normalized.set_component(0, 0, 1.0);
        assert_eq!(normalized.array[0], 255);
    }

    #[test]
    fn buffer_attribute_view_trait() {
        // The `BufferAttributeView` trait is the integration point with
        // `three_math::Vector3::from_buffer_attribute`.
        let attr = BufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], 3);
        assert_eq!(BufferAttributeView::get_x(&attr, 1), 4.0);
        assert_eq!(BufferAttributeView::get_y(&attr, 1), 5.0);
        assert_eq!(BufferAttributeView::get_z(&attr, 1), 6.0);

        let v3 = BufferAttribute::new(vec![[1.0f32, 2.0, 3.0]], 3);
        assert_eq!(BufferAttributeView::get_x(&v3, 0), 1.0);
        assert_eq!(BufferAttributeView::get_y(&v3, 0), 2.0);
        assert_eq!(BufferAttributeView::get_z(&v3, 0), 3.0);
    }
}
