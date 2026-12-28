//! Type-erased vertex attributes: the [`Attribute`] enum, [`InterleavedBuffer`]
//! and [`InterleavedBufferAttribute`].
//!
//! 1:1 Rust port of Three.js r188 `src/core/InterleavedBuffer.js` and
//! `src/core/InterleavedBufferAttribute.js`, plus the frozen-contract
//! [`Attribute`] enum that lets a [`crate::BufferGeometry`] store every
//! component type in one map.
//!
//! # Interleaved storage
//!
//! Three.js shares one [`InterleavedBuffer`] between several
//! `InterleavedBufferAttribute` views (position / normal / uv packed into a
//! single stride). The scene-graph rules forbid `Rc<RefCell<T>>`, so this port
//! gives every attribute its **own** copy of the interleaved array. Use
//! [`InterleavedBufferAttribute::deinterleave`] to obtain a flat
//! [`crate::BufferAttribute`] when sharing is not required.
//!
//! # Normalization
//!
//! [`InterleavedBuffer`] stores `f32` components, so [`ComponentType`] is always
//! `F32` and normalization is the identity; the `normalized` flag is still
//! honoured for API parity with the JavaScript source.

#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::float_cmp)]
#![allow(clippy::float_cmp_const)]
#![allow(clippy::imprecise_flops)]
#![allow(clippy::suboptimal_flops)]
#![allow(clippy::op_ref)]
#![allow(clippy::multiple_inherent_impl)]

use three_math::{
    BufferAttributeView, ComponentType, Matrix3, Matrix4, denormalize, generate_uuid, normalize,
};

use crate::buffer_attribute::{
    BufferAttribute, ComponentAccess, Usage, apply_matrix3_access, apply_matrix4_access,
    apply_normal_matrix_access, transform_direction_access,
};

/// A typed vertex attribute stored in a [`crate::BufferGeometry`].
///
/// The enum mirrors the frozen contract (CONTRACTS.md §5.2). `F32` is the flat
/// `Float32BufferAttribute` translation (arbitrary `item_size`); `V2` / `V3` /
/// `V4` store arrays of `[f32; N]` and require `item_size == N`; `NormU8` /
/// `NormU16` are the normalized integer variants.
#[derive(Clone, Debug, PartialEq)]
pub enum Attribute {
    /// A flat `f32` array with an arbitrary `item_size`.
    F32(BufferAttribute<f32>),
    /// An array of 2D vectors (`item_size == 2`).
    V2(BufferAttribute<[f32; 2]>),
    /// An array of 3D vectors (`item_size == 3`).
    V3(BufferAttribute<[f32; 3]>),
    /// An array of 4D vectors (`item_size == 4`).
    V4(BufferAttribute<[f32; 4]>),
    /// A `u8` array.
    U8(BufferAttribute<u8>),
    /// A `u16` array.
    U16(BufferAttribute<u16>),
    /// A `u32` array.
    U32(BufferAttribute<u32>),
    /// An `i8` array.
    I8(BufferAttribute<i8>),
    /// An `i16` array.
    I16(BufferAttribute<i16>),
    /// An `i32` array.
    I32(BufferAttribute<i32>),
    /// A normalized `u8` array (`normalized == true`).
    NormU8(BufferAttribute<u8>),
    /// A normalized `u16` array (`normalized == true`).
    NormU16(BufferAttribute<u16>),
    /// An interleaved attribute view.
    Interleaved(InterleavedBufferAttribute),
}

impl Attribute {
    /// Builds an [`Attribute::F32`] from a flat `f32` array.
    #[must_use]
    pub fn f32(array: Vec<f32>, item_size: u32) -> Self {
        Self::F32(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::V2`] from an array of 2D vectors.
    #[must_use]
    pub fn v2(array: Vec<[f32; 2]>) -> Self {
        Self::V2(BufferAttribute::new(array, 2))
    }

    /// Builds an [`Attribute::V3`] from an array of 3D vectors.
    #[must_use]
    pub fn v3(array: Vec<[f32; 3]>) -> Self {
        Self::V3(BufferAttribute::new(array, 3))
    }

    /// Builds an [`Attribute::V4`] from an array of 4D vectors.
    #[must_use]
    pub fn v4(array: Vec<[f32; 4]>) -> Self {
        Self::V4(BufferAttribute::new(array, 4))
    }

    /// Builds an [`Attribute::U8`] from a `u8` array.
    #[must_use]
    pub fn u8(array: Vec<u8>, item_size: u32) -> Self {
        Self::U8(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::U16`] from a `u16` array.
    #[must_use]
    pub fn u16(array: Vec<u16>, item_size: u32) -> Self {
        Self::U16(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::U32`] from a `u32` array.
    #[must_use]
    pub fn u32(array: Vec<u32>, item_size: u32) -> Self {
        Self::U32(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::I8`] from an `i8` array.
    #[must_use]
    pub fn i8(array: Vec<i8>, item_size: u32) -> Self {
        Self::I8(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::I16`] from an `i16` array.
    #[must_use]
    pub fn i16(array: Vec<i16>, item_size: u32) -> Self {
        Self::I16(BufferAttribute::new(array, item_size))
    }

    /// Builds an [`Attribute::I32`] from an `i32` array.
    #[must_use]
    pub fn i32(array: Vec<i32>, item_size: u32) -> Self {
        Self::I32(BufferAttribute::new(array, item_size))
    }

    /// Builds a normalized [`Attribute::NormU8`] from a `u8` array.
    #[must_use]
    pub fn norm_u8(array: Vec<u8>, item_size: u32) -> Self {
        Self::NormU8(BufferAttribute::with_normalized(array, item_size, true))
    }

    /// Builds a normalized [`Attribute::NormU16`] from a `u16` array.
    #[must_use]
    pub fn norm_u16(array: Vec<u16>, item_size: u32) -> Self {
        Self::NormU16(BufferAttribute::with_normalized(array, item_size, true))
    }

    /// Builds an [`Attribute::Interleaved`] view over `data`.
    #[must_use]
    pub fn interleaved(data: InterleavedBuffer, item_size: u32, offset: u32) -> Self {
        Self::Interleaved(InterleavedBufferAttribute::new(data, item_size, offset))
    }

    /// The number of values associated with a particular vertex.
    #[must_use]
    pub fn item_size(&self) -> u32 {
        match self {
            Self::F32(a) => a.item_size,
            Self::V2(a) => a.item_size,
            Self::V3(a) => a.item_size,
            Self::V4(a) => a.item_size,
            Self::U8(a) => a.item_size,
            Self::U16(a) => a.item_size,
            Self::U32(a) => a.item_size,
            Self::I8(a) => a.item_size,
            Self::I16(a) => a.item_size,
            Self::I32(a) => a.item_size,
            Self::NormU8(a) => a.item_size,
            Self::NormU16(a) => a.item_size,
            Self::Interleaved(a) => a.item_size,
        }
    }

    /// The number of items (vertices) stored in this attribute.
    #[must_use]
    pub fn count(&self) -> u32 {
        match self {
            Self::F32(a) => a.count(),
            Self::V2(a) => a.count(),
            Self::V3(a) => a.count(),
            Self::V4(a) => a.count(),
            Self::U8(a) => a.count(),
            Self::U16(a) => a.count(),
            Self::U32(a) => a.count(),
            Self::I8(a) => a.count(),
            Self::I16(a) => a.count(),
            Self::I32(a) => a.count(),
            Self::NormU8(a) => a.count(),
            Self::NormU16(a) => a.count(),
            Self::Interleaved(a) => a.count(),
        }
    }

    /// Returns `true` when integer data is normalized on upload.
    #[must_use]
    pub fn normalized(&self) -> bool {
        match self {
            Self::F32(a) => a.normalized,
            Self::V2(a) => a.normalized,
            Self::V3(a) => a.normalized,
            Self::V4(a) => a.normalized,
            Self::U8(a) => a.normalized,
            Self::U16(a) => a.normalized,
            Self::U32(a) => a.normalized,
            Self::I8(a) => a.normalized,
            Self::I16(a) => a.normalized,
            Self::I32(a) => a.normalized,
            Self::NormU8(a) => a.normalized,
            Self::NormU16(a) => a.normalized,
            Self::Interleaved(a) => a.normalized,
        }
    }

    /// Returns `true` for [`Attribute::Interleaved`].
    #[must_use]
    pub const fn is_interleaved(&self) -> bool {
        matches!(self, Self::Interleaved(_))
    }

    /// Returns the raw bytes of the underlying storage (zero-copy GPU upload).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::F32(a) => a.as_bytes(),
            Self::V2(a) => a.as_bytes(),
            Self::V3(a) => a.as_bytes(),
            Self::V4(a) => a.as_bytes(),
            Self::U8(a) => a.as_bytes(),
            Self::U16(a) => a.as_bytes(),
            Self::U32(a) => a.as_bytes(),
            Self::I8(a) => a.as_bytes(),
            Self::I16(a) => a.as_bytes(),
            Self::I32(a) => a.as_bytes(),
            Self::NormU8(a) => a.as_bytes(),
            Self::NormU16(a) => a.as_bytes(),
            Self::Interleaved(a) => a.as_bytes(),
        }
    }

    /// The number of scalar components in the underlying storage.
    #[must_use]
    pub fn array_len(&self) -> usize {
        match self {
            Self::F32(a) => a.array.len(),
            Self::V2(a) => a.array.len() * 2,
            Self::V3(a) => a.array.len() * 3,
            Self::V4(a) => a.array.len() * 4,
            Self::U8(a) => a.array.len(),
            Self::U16(a) => a.array.len(),
            Self::U32(a) => a.array.len(),
            Self::I8(a) => a.array.len(),
            Self::I16(a) => a.array.len(),
            Self::I32(a) => a.array.len(),
            Self::NormU8(a) => a.array.len(),
            Self::NormU16(a) => a.array.len(),
            Self::Interleaved(a) => a.data.array.len(),
        }
    }

    /// Returns the attribute version.
    #[must_use]
    pub fn version(&self) -> u32 {
        match self {
            Self::F32(a) => a.version,
            Self::V2(a) => a.version,
            Self::V3(a) => a.version,
            Self::V4(a) => a.version,
            Self::U8(a) => a.version,
            Self::U16(a) => a.version,
            Self::U32(a) => a.version,
            Self::I8(a) => a.version,
            Self::I16(a) => a.version,
            Self::I32(a) => a.version,
            Self::NormU8(a) => a.version,
            Self::NormU16(a) => a.version,
            Self::Interleaved(a) => a.data.version,
        }
    }

    /// Flags the attribute as changed; increments its version.
    pub fn needs_update(&mut self) {
        match self {
            Self::F32(a) => a.needs_update(),
            Self::V2(a) => a.needs_update(),
            Self::V3(a) => a.needs_update(),
            Self::V4(a) => a.needs_update(),
            Self::U8(a) => a.needs_update(),
            Self::U16(a) => a.needs_update(),
            Self::U32(a) => a.needs_update(),
            Self::I8(a) => a.needs_update(),
            Self::I16(a) => a.needs_update(),
            Self::I32(a) => a.needs_update(),
            Self::NormU8(a) => a.needs_update(),
            Self::NormU16(a) => a.needs_update(),
            Self::Interleaved(a) => a.needs_update(),
        }
    }

    /// Returns the intended usage pattern.
    #[must_use]
    pub fn usage(&self) -> Usage {
        match self {
            Self::F32(a) => a.usage,
            Self::V2(a) => a.usage,
            Self::V3(a) => a.usage,
            Self::V4(a) => a.usage,
            Self::U8(a) => a.usage,
            Self::U16(a) => a.usage,
            Self::U32(a) => a.usage,
            Self::I8(a) => a.usage,
            Self::I16(a) => a.usage,
            Self::I32(a) => a.usage,
            Self::NormU8(a) => a.usage,
            Self::NormU16(a) => a.usage,
            Self::Interleaved(a) => a.usage(),
        }
    }

    /// Sets the intended usage pattern.
    pub fn set_usage(&mut self, usage: Usage) {
        match self {
            Self::F32(a) => {
                let _ = a.set_usage(usage);
            }
            Self::V2(a) => {
                let _ = a.set_usage(usage);
            }
            Self::V3(a) => {
                let _ = a.set_usage(usage);
            }
            Self::V4(a) => {
                let _ = a.set_usage(usage);
            }
            Self::U8(a) => {
                let _ = a.set_usage(usage);
            }
            Self::U16(a) => {
                let _ = a.set_usage(usage);
            }
            Self::U32(a) => {
                let _ = a.set_usage(usage);
            }
            Self::I8(a) => {
                let _ = a.set_usage(usage);
            }
            Self::I16(a) => {
                let _ = a.set_usage(usage);
            }
            Self::I32(a) => {
                let _ = a.set_usage(usage);
            }
            Self::NormU8(a) => {
                let _ = a.set_usage(usage);
            }
            Self::NormU16(a) => {
                let _ = a.set_usage(usage);
            }
            Self::Interleaved(a) => {
                a.set_usage(usage);
            }
        }
    }

    /// Adds a GPU update range (in scalar components).
    pub fn add_update_range(&mut self, start: u32, count: u32) {
        match self {
            Self::F32(a) => a.add_update_range(start, count),
            Self::V2(a) => a.add_update_range(start, count),
            Self::V3(a) => a.add_update_range(start, count),
            Self::V4(a) => a.add_update_range(start, count),
            Self::U8(a) => a.add_update_range(start, count),
            Self::U16(a) => a.add_update_range(start, count),
            Self::U32(a) => a.add_update_range(start, count),
            Self::I8(a) => a.add_update_range(start, count),
            Self::I16(a) => a.add_update_range(start, count),
            Self::I32(a) => a.add_update_range(start, count),
            Self::NormU8(a) => a.add_update_range(start, count),
            Self::NormU16(a) => a.add_update_range(start, count),
            Self::Interleaved(a) => a.add_update_range(start, count),
        }
    }

    /// Clears all pending GPU update ranges.
    pub fn clear_update_ranges(&mut self) {
        match self {
            Self::F32(a) => a.clear_update_ranges(),
            Self::V2(a) => a.clear_update_ranges(),
            Self::V3(a) => a.clear_update_ranges(),
            Self::V4(a) => a.clear_update_ranges(),
            Self::U8(a) => a.clear_update_ranges(),
            Self::U16(a) => a.clear_update_ranges(),
            Self::U32(a) => a.clear_update_ranges(),
            Self::I8(a) => a.clear_update_ranges(),
            Self::I16(a) => a.clear_update_ranges(),
            Self::I32(a) => a.clear_update_ranges(),
            Self::NormU8(a) => a.clear_update_ranges(),
            Self::NormU16(a) => a.clear_update_ranges(),
            Self::Interleaved(a) => a.clear_update_ranges(),
        }
    }

    /// Returns the denormalized component `component` of vertex `index`.
    ///
    /// # Panics
    /// Panics if the component index is out of range.
    #[must_use]
    pub fn get_component(&self, index: u32, component: u32) -> f32 {
        match self {
            Self::F32(a) => a.get_component(index, component),
            Self::V2(a) => a.get_component(index, component),
            Self::V3(a) => a.get_component(index, component),
            Self::V4(a) => a.get_component(index, component),
            Self::U8(a) => a.get_component(index, component),
            Self::U16(a) => a.get_component(index, component),
            Self::U32(a) => a.get_component(index, component),
            Self::I8(a) => a.get_component(index, component),
            Self::I16(a) => a.get_component(index, component),
            Self::I32(a) => a.get_component(index, component),
            Self::NormU8(a) => a.get_component(index, component),
            Self::NormU16(a) => a.get_component(index, component),
            Self::Interleaved(a) => a.get_component(index, component),
        }
    }

    /// Sets component `component` of vertex `index` to `value`.
    ///
    /// # Panics
    /// Panics if the component index is out of range.
    pub fn set_component(&mut self, index: u32, component: u32, value: f32) {
        match self {
            Self::F32(a) => a.set_component(index, component, value),
            Self::V2(a) => a.set_component(index, component, value),
            Self::V3(a) => a.set_component(index, component, value),
            Self::V4(a) => a.set_component(index, component, value),
            Self::U8(a) => a.set_component(index, component, value),
            Self::U16(a) => a.set_component(index, component, value),
            Self::U32(a) => a.set_component(index, component, value),
            Self::I8(a) => a.set_component(index, component, value),
            Self::I16(a) => a.set_component(index, component, value),
            Self::I32(a) => a.set_component(index, component, value),
            Self::NormU8(a) => a.set_component(index, component, value),
            Self::NormU16(a) => a.set_component(index, component, value),
            Self::Interleaved(a) => a.set_component(index, component, value),
        }
    }

    /// Returns the x component of vertex `index`.
    #[must_use]
    pub fn get_x(&self, index: u32) -> f32 {
        self.get_component(index, 0)
    }

    /// Returns the y component of vertex `index`.
    #[must_use]
    pub fn get_y(&self, index: u32) -> f32 {
        self.get_component(index, 1)
    }

    /// Returns the z component of vertex `index`.
    #[must_use]
    pub fn get_z(&self, index: u32) -> f32 {
        self.get_component(index, 2)
    }

    /// Returns the w component of vertex `index`.
    #[must_use]
    pub fn get_w(&self, index: u32) -> f32 {
        self.get_component(index, 3)
    }

    /// Sets the x component of vertex `index`.
    pub fn set_x(&mut self, index: u32, x: f32) {
        self.set_component(index, 0, x);
    }

    /// Sets the y component of vertex `index`.
    pub fn set_y(&mut self, index: u32, y: f32) {
        self.set_component(index, 1, y);
    }

    /// Sets the z component of vertex `index`.
    pub fn set_z(&mut self, index: u32, z: f32) {
        self.set_component(index, 2, z);
    }

    /// Sets the w component of vertex `index`.
    pub fn set_w(&mut self, index: u32, w: f32) {
        self.set_component(index, 3, w);
    }

    /// Sets the x and y components of vertex `index`.
    pub fn set_xy(&mut self, index: u32, x: f32, y: f32) {
        self.set_component(index, 0, x);
        self.set_component(index, 1, y);
    }

    /// Sets the x, y and z components of vertex `index`.
    pub fn set_xyz(&mut self, index: u32, x: f32, y: f32, z: f32) {
        self.set_component(index, 0, x);
        self.set_component(index, 1, y);
        self.set_component(index, 2, z);
    }

    /// Sets the x, y, z and w components of vertex `index`.
    pub fn set_xyzw(&mut self, index: u32, x: f32, y: f32, z: f32, w: f32) {
        self.set_component(index, 0, x);
        self.set_component(index, 1, y);
        self.set_component(index, 2, z);
        self.set_component(index, 3, w);
    }

    /// Applies the 3x3 matrix `m` to every vertex (item size 2 or 3).
    pub fn apply_matrix3(&mut self, m: &Matrix3) {
        match self {
            Self::F32(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::V2(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::V3(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::V4(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::U8(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::U16(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::U32(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::I8(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::I16(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::I32(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::NormU8(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::NormU16(a) => {
                let _ = a.apply_matrix3(m);
            }
            Self::Interleaved(a) => {
                let _ = a.apply_matrix3(m);
            }
        }
    }

    /// Applies the 4x4 matrix `m` to every vertex (item size >= 3).
    pub fn apply_matrix4(&mut self, m: &Matrix4) {
        match self {
            Self::F32(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::V2(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::V3(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::V4(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::U8(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::U16(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::U32(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::I8(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::I16(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::I32(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::NormU8(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::NormU16(a) => {
                let _ = a.apply_matrix4(m);
            }
            Self::Interleaved(a) => {
                let _ = a.apply_matrix4(m);
            }
        }
    }

    /// Applies the 3x3 normal matrix `m` to every vertex (item size >= 3).
    pub fn apply_normal_matrix(&mut self, m: &Matrix3) {
        match self {
            Self::F32(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::V2(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::V3(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::V4(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::U8(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::U16(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::U32(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::I8(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::I16(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::I32(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::NormU8(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::NormU16(a) => {
                let _ = a.apply_normal_matrix(m);
            }
            Self::Interleaved(a) => {
                let _ = a.apply_normal_matrix(m);
            }
        }
    }

    /// Applies the 4x4 matrix `m` to every direction vector (item size >= 3).
    pub fn transform_direction(&mut self, m: &Matrix4) {
        match self {
            Self::F32(a) => {
                let _ = a.transform_direction(m);
            }
            Self::V2(a) => {
                let _ = a.transform_direction(m);
            }
            Self::V3(a) => {
                let _ = a.transform_direction(m);
            }
            Self::V4(a) => {
                let _ = a.transform_direction(m);
            }
            Self::U8(a) => {
                let _ = a.transform_direction(m);
            }
            Self::U16(a) => {
                let _ = a.transform_direction(m);
            }
            Self::U32(a) => {
                let _ = a.transform_direction(m);
            }
            Self::I8(a) => {
                let _ = a.transform_direction(m);
            }
            Self::I16(a) => {
                let _ = a.transform_direction(m);
            }
            Self::I32(a) => {
                let _ = a.transform_direction(m);
            }
            Self::NormU8(a) => {
                let _ = a.transform_direction(m);
            }
            Self::NormU16(a) => {
                let _ = a.transform_direction(m);
            }
            Self::Interleaved(a) => {
                let _ = a.transform_direction(m);
            }
        }
    }
}

impl From<BufferAttribute<f32>> for Attribute {
    fn from(value: BufferAttribute<f32>) -> Self {
        Self::F32(value)
    }
}

impl From<BufferAttribute<[f32; 2]>> for Attribute {
    fn from(value: BufferAttribute<[f32; 2]>) -> Self {
        Self::V2(value)
    }
}

impl From<BufferAttribute<[f32; 3]>> for Attribute {
    fn from(value: BufferAttribute<[f32; 3]>) -> Self {
        Self::V3(value)
    }
}

impl From<BufferAttribute<[f32; 4]>> for Attribute {
    fn from(value: BufferAttribute<[f32; 4]>) -> Self {
        Self::V4(value)
    }
}

impl From<BufferAttribute<u16>> for Attribute {
    fn from(value: BufferAttribute<u16>) -> Self {
        Self::U16(value)
    }
}

impl From<BufferAttribute<u32>> for Attribute {
    fn from(value: BufferAttribute<u32>) -> Self {
        Self::U32(value)
    }
}

impl From<BufferAttribute<i8>> for Attribute {
    fn from(value: BufferAttribute<i8>) -> Self {
        Self::I8(value)
    }
}

impl From<BufferAttribute<i16>> for Attribute {
    fn from(value: BufferAttribute<i16>) -> Self {
        Self::I16(value)
    }
}

impl From<BufferAttribute<i32>> for Attribute {
    fn from(value: BufferAttribute<i32>) -> Self {
        Self::I32(value)
    }
}

impl From<InterleavedBufferAttribute> for Attribute {
    fn from(value: InterleavedBufferAttribute) -> Self {
        Self::Interleaved(value)
    }
}

impl BufferAttributeView for Attribute {
    #[inline]
    fn get_x(&self, index: u32) -> f32 {
        self.get_x(index)
    }
    #[inline]
    fn get_y(&self, index: u32) -> f32 {
        self.get_y(index)
    }
    #[inline]
    fn get_z(&self, index: u32) -> f32 {
        self.get_z(index)
    }
    #[inline]
    fn get_w(&self, index: u32) -> f32 {
        self.get_w(index)
    }
}

/// A shared, interleaved vertex buffer.
///
/// Mirrors Three.js `src/core/InterleavedBuffer.js`. Several attributes can
/// refer to different offsets of the same stride; this port stores the data by
/// value (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct InterleavedBuffer {
    /// The contiguous `f32` array holding the interleaved data.
    pub array: Vec<f32>,
    /// The number of scalar elements per vertex.
    pub stride: u32,
    /// The intended usage pattern of the data store.
    pub usage: Usage,
    /// The pending GPU update range, in scalar components.
    pub update_range: Option<(u32, u32)>,
    /// Incremented every time [`InterleavedBuffer::needs_update`] is called.
    pub version: u32,
    /// The UUID of the interleaved buffer.
    pub uuid: String,
}

impl InterleavedBuffer {
    /// Constructs a new interleaved buffer.
    #[must_use]
    pub fn new(array: Vec<f32>, stride: u32) -> Self {
        Self {
            array,
            stride,
            usage: Usage::StaticDraw,
            update_range: None,
            version: 0,
            uuid: generate_uuid(),
        }
    }

    /// The number of items (vertices) stored in the buffer.
    ///
    /// Computed as `array.len() / stride`. Returns `0` when `stride == 0`.
    #[must_use]
    pub fn count(&self) -> u32 {
        if self.stride == 0 {
            return 0;
        }
        (self.array.len() / self.stride as usize) as u32
    }

    /// Returns the number of scalar elements per vertex.
    #[must_use]
    pub const fn stride(&self) -> u32 {
        self.stride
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

    /// Returns the buffer version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the pending GPU update range, if any.
    #[must_use]
    pub const fn update_range(&self) -> Option<(u32, u32)> {
        self.update_range
    }

    /// Flags the buffer as changed; increments [`InterleavedBuffer::version`].
    pub fn needs_update(&mut self) {
        self.version += 1;
    }

    /// Adds a GPU update range (in scalar components).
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
    /// # Panics
    /// Panics if `offset + value.len()` exceeds the array length.
    pub fn set(&mut self, value: &[f32], offset: u32) {
        let offset = offset as usize;
        self.array[offset..offset + value.len()].copy_from_slice(value);
    }

    /// Copies the item at `index2` of `interleaved_buffer` to the item at
    /// `index1` of this buffer.
    ///
    /// # Panics
    /// Panics if either index is out of range.
    pub fn copy_at(&mut self, index1: u32, interleaved_buffer: &Self, index2: u32) {
        let dst = index1 as usize * self.stride as usize;
        let src = index2 as usize * interleaved_buffer.stride as usize;
        let len = self.stride as usize;
        self.array[dst..dst + len].copy_from_slice(&interleaved_buffer.array[src..src + len]);
    }

    /// Copies the values of `source` into this instance.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.array.clone_from(&source.array);
        self.stride = source.stride;
        self.usage = source.usage;
        self.version = source.version;
        self.update_range = source.update_range;
        self
    }

    /// Returns the raw bytes of the underlying array.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.array)
    }

    /// Returns a shared slice of the underlying array.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.array
    }

    /// Returns an exclusive slice of the underlying array.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.array
    }

    /// Resizes the underlying array to `count * stride` elements.
    pub fn resize(&mut self, count: u32, value: f32) {
        self.array
            .resize(count as usize * self.stride as usize, value);
    }

    /// Fills the underlying array with `value`.
    pub fn fill(&mut self, value: f32) {
        self.array.fill(value);
    }
}

impl Default for InterleavedBuffer {
    fn default() -> Self {
        Self::new(Vec::new(), 0)
    }
}

/// An alternative version of a buffer attribute with interleaved data.
///
/// Mirrors Three.js `src/core/InterleavedBufferAttribute.js`: the attribute
/// refers to `offset` within [`InterleavedBuffer::stride`] of its
/// [`InterleavedBufferAttribute::data`].
#[derive(Clone, Debug, PartialEq)]
pub struct InterleavedBufferAttribute {
    /// The buffer holding the interleaved data.
    pub data: InterleavedBuffer,
    /// The number of values associated with a particular vertex.
    pub item_size: u32,
    /// The attribute offset into the buffer.
    pub offset: u32,
    /// Whether the data is normalized on upload.
    pub normalized: bool,
}

impl InterleavedBufferAttribute {
    /// Constructs a new interleaved buffer attribute.
    #[must_use]
    pub fn new(data: InterleavedBuffer, item_size: u32, offset: u32) -> Self {
        Self {
            data,
            item_size,
            offset,
            normalized: false,
        }
    }

    /// Constructs a new interleaved buffer attribute with explicit normalization.
    #[must_use]
    pub fn with_normalized(
        data: InterleavedBuffer,
        item_size: u32,
        offset: u32,
        normalized: bool,
    ) -> Self {
        Self {
            data,
            item_size,
            offset,
            normalized,
        }
    }

    /// The number of items (vertices) stored in the attribute.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.data.count()
    }

    /// Returns the number of values associated with a particular vertex.
    #[must_use]
    pub const fn item_size(&self) -> u32 {
        self.item_size
    }

    /// Returns the attribute offset into the buffer.
    #[must_use]
    pub const fn offset(&self) -> u32 {
        self.offset
    }

    /// Returns `true` when integer data is normalized on upload.
    #[must_use]
    pub const fn normalized(&self) -> bool {
        self.normalized
    }

    /// Returns the raw bytes of the underlying interleaved buffer.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.data.as_bytes()
    }

    /// Flags the underlying buffer as changed; increments its version.
    pub fn needs_update(&mut self) {
        self.data.needs_update();
    }

    /// Returns the underlying buffer version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.data.version
    }

    /// Returns the intended usage pattern of the underlying buffer.
    #[must_use]
    pub const fn usage(&self) -> Usage {
        self.data.usage
    }

    /// Sets the intended usage pattern of the underlying buffer.
    pub fn set_usage(&mut self, usage: Usage) {
        let _ = self.data.set_usage(usage);
    }

    /// Adds a GPU update range (in scalar components of the underlying buffer).
    pub fn add_update_range(&mut self, start: u32, count: u32) {
        self.data.add_update_range(start, count);
    }

    /// Clears all pending GPU update ranges of the underlying buffer.
    pub fn clear_update_ranges(&mut self) {
        self.data.clear_update_ranges();
    }

    /// Returns the denormalized component `component` of vertex `index`.
    ///
    /// # Panics
    /// Panics if the component index is out of range.
    #[must_use]
    pub fn get_component(&self, index: u32, component: u32) -> f32 {
        let idx = (index * self.data.stride + self.offset + component) as usize;
        let raw = self.data.array[idx];
        if self.normalized {
            denormalize(raw, ComponentType::F32)
        } else {
            raw
        }
    }

    /// Sets component `component` of vertex `index` to `value`.
    ///
    /// # Panics
    /// Panics if the component index is out of range.
    pub fn set_component(&mut self, index: u32, component: u32, value: f32) {
        let idx = (index * self.data.stride + self.offset + component) as usize;
        let value = if self.normalized {
            normalize(value, ComponentType::F32)
        } else {
            value
        };
        self.data.array[idx] = value;
    }

    /// Returns the x component of vertex `index`.
    #[must_use]
    pub fn get_x(&self, index: u32) -> f32 {
        self.get_component(index, 0)
    }

    /// Returns the y component of vertex `index`.
    #[must_use]
    pub fn get_y(&self, index: u32) -> f32 {
        self.get_component(index, 1)
    }

    /// Returns the z component of vertex `index`.
    #[must_use]
    pub fn get_z(&self, index: u32) -> f32 {
        self.get_component(index, 2)
    }

    /// Returns the w component of vertex `index`.
    #[must_use]
    pub fn get_w(&self, index: u32) -> f32 {
        self.get_component(index, 3)
    }

    /// Sets the x component of vertex `index`.
    pub fn set_x(&mut self, index: u32, x: f32) -> &mut Self {
        self.set_component(index, 0, x);
        self
    }

    /// Sets the y component of vertex `index`.
    pub fn set_y(&mut self, index: u32, y: f32) -> &mut Self {
        self.set_component(index, 1, y);
        self
    }

    /// Sets the z component of vertex `index`.
    pub fn set_z(&mut self, index: u32, z: f32) -> &mut Self {
        self.set_component(index, 2, z);
        self
    }

    /// Sets the w component of vertex `index`.
    pub fn set_w(&mut self, index: u32, w: f32) -> &mut Self {
        self.set_component(index, 3, w);
        self
    }

    /// Sets the x and y components of vertex `index`.
    pub fn set_xy(&mut self, index: u32, x: f32, y: f32) -> &mut Self {
        self.set_component(index, 0, x);
        self.set_component(index, 1, y);
        self
    }

    /// Sets the x, y and z components of vertex `index`.
    pub fn set_xyz(&mut self, index: u32, x: f32, y: f32, z: f32) -> &mut Self {
        self.set_component(index, 0, x);
        self.set_component(index, 1, y);
        self.set_component(index, 2, z);
        self
    }

    /// Sets the x, y, z and w components of vertex `index`.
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

    /// De-interleaves the attribute into a flat [`BufferAttribute`].
    ///
    /// This is the Rust equivalent of the JavaScript `clone()` without a shared
    /// data map: the returned attribute owns a compact copy of its components.
    #[must_use]
    pub fn deinterleave(&self) -> BufferAttribute<f32> {
        let count = self.count();
        let item_size = self.item_size as usize;
        let mut array = Vec::with_capacity(count as usize * item_size);
        for i in 0..count {
            let base = (i * self.data.stride + self.offset) as usize;
            array.extend_from_slice(&self.data.array[base..base + item_size]);
        }
        BufferAttribute::with_normalized(array, self.item_size, self.normalized)
    }
}

impl ComponentAccess for InterleavedBufferAttribute {
    #[inline]
    fn count(&self) -> u32 {
        InterleavedBufferAttribute::count(self)
    }
    #[inline]
    fn item_size(&self) -> u32 {
        self.item_size
    }
    #[inline]
    fn get_component(&self, index: u32, component: u32) -> f32 {
        InterleavedBufferAttribute::get_component(self, index, component)
    }
    #[inline]
    fn set_component(&mut self, index: u32, component: u32, value: f32) {
        InterleavedBufferAttribute::set_component(self, index, component, value);
    }
}

impl BufferAttributeView for InterleavedBufferAttribute {
    #[inline]
    fn get_x(&self, index: u32) -> f32 {
        InterleavedBufferAttribute::get_x(self, index)
    }
    #[inline]
    fn get_y(&self, index: u32) -> f32 {
        InterleavedBufferAttribute::get_y(self, index)
    }
    #[inline]
    fn get_z(&self, index: u32) -> f32 {
        InterleavedBufferAttribute::get_z(self, index)
    }
    #[inline]
    fn get_w(&self, index: u32) -> f32 {
        InterleavedBufferAttribute::get_w(self, index)
    }
}

#[cfg(test)]
mod tests {
    #![allow(unused_results)] // tests intentionally discard builder-style returns
    #![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` is clearer than `assert_eq!(x.len(), 0)`

    use super::*;

    fn interleaved_data() -> InterleavedBuffer {
        // stride 6: [px, py, pz, nx, ny, nz] per vertex.
        InterleavedBuffer::new(
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            ],
            6,
        )
    }

    #[test]
    fn attribute_variant_construction() {
        let a = Attribute::f32(vec![1.0, 2.0, 3.0], 3);
        assert!(matches!(a, Attribute::F32(_)));
        assert_eq!(a.count(), 1);
        assert_eq!(a.item_size(), 3);
        assert_eq!(a.array_len(), 3);

        let a = Attribute::v3(vec![[1.0, 2.0, 3.0]]);
        assert!(matches!(a, Attribute::V3(_)));
        assert_eq!(a.count(), 1);
        assert_eq!(a.array_len(), 3);

        let a = Attribute::u8(vec![1, 2, 3], 1);
        assert_eq!(a.count(), 3);
        let a = Attribute::norm_u8(vec![1, 2, 3], 1);
        assert!(a.normalized());
        let a = Attribute::norm_u16(vec![1, 2, 3], 1);
        assert!(a.normalized());
        assert!(!a.is_interleaved());
    }

    #[test]
    fn attribute_from_impls() {
        let a: Attribute = BufferAttribute::<f32>::new(vec![1.0], 1).into();
        assert!(matches!(a, Attribute::F32(_)));
        let a: Attribute = BufferAttribute::<[f32; 3]>::new(vec![[1.0, 2.0, 3.0]], 3).into();
        assert!(matches!(a, Attribute::V3(_)));
        let a: Attribute = BufferAttribute::<u16>::new(vec![1], 1).into();
        assert!(matches!(a, Attribute::U16(_)));
        let a: Attribute = BufferAttribute::<u32>::new(vec![1], 1).into();
        assert!(matches!(a, Attribute::U32(_)));
        let a: Attribute = BufferAttribute::<i8>::new(vec![1], 1).into();
        assert!(matches!(a, Attribute::I8(_)));
        let a: Attribute = BufferAttribute::<i16>::new(vec![1], 1).into();
        assert!(matches!(a, Attribute::I16(_)));
        let a: Attribute = BufferAttribute::<i32>::new(vec![1], 1).into();
        assert!(matches!(a, Attribute::I32(_)));
        let a: Attribute = InterleavedBufferAttribute::new(interleaved_data(), 3, 0).into();
        assert!(matches!(a, Attribute::Interleaved(_)));
    }

    #[test]
    fn attribute_vector_count() {
        let a = Attribute::v3(vec![[0.0f32; 3]; 4]);
        assert_eq!(a.count(), 4);
        let a = Attribute::v2(vec![[0.0f32; 2]; 5]);
        assert_eq!(a.count(), 5);
        let a = Attribute::v4(vec![[0.0f32; 4]; 3]);
        assert_eq!(a.count(), 3);
        let a = Attribute::f32(vec![0.0f32; 12], 3);
        assert_eq!(a.count(), 4);
    }

    #[test]
    fn attribute_component_access_all_variants() {
        let mut a = Attribute::f32(vec![0.0; 3], 3);
        a.set_xyz(0, 1.0, 2.0, 3.0);
        assert_eq!(a.get_x(0), 1.0);
        assert_eq!(a.get_y(0), 2.0);
        assert_eq!(a.get_z(0), 3.0);
        a.set_component(0, 1, 20.0);
        assert_eq!(a.get_component(0, 1), 20.0);

        let mut v = Attribute::v3(vec![[0.0f32; 3]; 1]);
        v.set_xyz(0, 4.0, 5.0, 6.0);
        assert_eq!(v.get_component(0, 2), 6.0);

        let mut n = Attribute::norm_u8(vec![0u8; 1], 1);
        n.set_component(0, 0, 1.0);
        assert_eq!(n.get_component(0, 0), 1.0);
        assert_eq!(n.as_bytes().len(), 1);
    }

    #[test]
    fn attribute_needs_update_usage_ranges() {
        let mut a = Attribute::f32(vec![0.0; 3], 1);
        assert_eq!(a.version(), 0);
        a.needs_update();
        assert_eq!(a.version(), 1);
        a.set_usage(Usage::DynamicDraw);
        assert_eq!(a.usage(), Usage::DynamicDraw);
        a.add_update_range(0, 2);
        a.needs_update();
        a.clear_update_ranges();
        let mut interleaved = Attribute::interleaved(interleaved_data(), 3, 0);
        interleaved.needs_update();
        assert_eq!(interleaved.version(), 1);
        interleaved.set_usage(Usage::StreamDraw);
        assert_eq!(interleaved.usage(), Usage::StreamDraw);
        interleaved.add_update_range(0, 6);
        interleaved.clear_update_ranges();
    }

    #[test]
    fn interleaved_buffer_basics() {
        let mut data = interleaved_data();
        assert_eq!(data.count(), 3);
        assert_eq!(data.stride(), 6);
        assert_eq!(data.version(), 0);
        data.needs_update();
        assert_eq!(data.version(), 1);
        data.add_update_range(0, 6);
        assert_eq!(data.update_range(), Some((0, 6)));
        data.clear_update_ranges();
        assert_eq!(data.update_range(), None);
        data.set(&[9.0], 0);
        assert_eq!(data.array[0], 9.0);
        data.resize(2, 0.0);
        assert_eq!(data.count(), 2);
        data.fill(1.0);
        assert!(data.array.iter().all(|&v| v == 1.0));
        assert_eq!(data.as_bytes().len(), 2 * 6 * 4);
        let cloned = data.clone();
        assert_eq!(cloned, data);
        let mut copy = InterleavedBuffer::new(Vec::new(), 0);
        copy.copy(&data);
        // `copy` mirrors the JavaScript `copy` (array/stride/usage/version),
        // which does not carry the UUID over.
        assert_eq!(copy.array, data.array);
        assert_eq!(copy.stride, data.stride);
        assert_eq!(copy.usage, data.usage);
        assert_eq!(copy.version, data.version);
        assert_ne!(data.uuid, String::new());
    }

    #[test]
    fn interleaved_buffer_copy_at() {
        let mut dst = InterleavedBuffer::new(vec![0.0; 12], 6);
        let src = interleaved_data();
        dst.copy_at(1, &src, 0);
        assert_eq!(&dst.array[6..12], &src.array[0..6]);
    }

    #[test]
    fn interleaved_buffer_attribute_access() {
        let data = interleaved_data();
        let mut pos = InterleavedBufferAttribute::new(data.clone(), 3, 0);
        let mut normal = InterleavedBufferAttribute::new(data, 3, 3);

        assert_eq!(pos.count(), 3);
        assert_eq!(pos.item_size(), 3);
        assert_eq!(pos.offset(), 0);
        assert!(!pos.normalized());

        assert_eq!(pos.get_x(1), 1.0);
        assert_eq!(pos.get_y(2), 1.0);
        assert_eq!(normal.get_z(2), 1.0);

        pos.set_xyz(0, 10.0, 20.0, 30.0);
        assert_eq!(pos.get_component(0, 0), 10.0);
        assert_eq!(pos.get_component(0, 1), 20.0);
        assert_eq!(pos.get_component(0, 2), 30.0);
        // The normal view is unaffected by writing through the position view.
        assert_eq!(normal.get_x(0), 1.0);

        normal.set_component(0, 0, 0.5);
        assert_eq!(normal.get_x(0), 0.5);

        pos.needs_update();
        assert_eq!(pos.version(), 1);
        pos.set_usage(Usage::DynamicDraw);
        assert_eq!(pos.usage(), Usage::DynamicDraw);
        pos.add_update_range(0, 3);
        pos.clear_update_ranges();
    }

    #[test]
    fn interleaved_buffer_attribute_deinterleave() {
        let data = interleaved_data();
        let pos = InterleavedBufferAttribute::new(data, 3, 0);
        let flat = pos.deinterleave();
        assert_eq!(flat.count(), 3);
        assert_eq!(flat.item_size(), 3);
        assert_eq!(
            flat.array,
            vec![
                0.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0,
            ]
        );
    }

    #[test]
    fn interleaved_buffer_attribute_apply_matrix4() {
        let data = interleaved_data();
        let mut pos = InterleavedBufferAttribute::new(data, 3, 0);
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        pos.apply_matrix4(&m);
        assert_eq!(pos.get_x(0), 1.0);
        assert_eq!(pos.get_y(0), 2.0);
        assert_eq!(pos.get_z(0), 3.0);
        assert_eq!(pos.get_x(1), 2.0);
        assert_eq!(pos.get_y(1), 2.0);
        assert_eq!(pos.get_z(1), 3.0);
    }

    #[test]
    fn interleaved_buffer_attribute_normalized() {
        let data = InterleavedBuffer::new(vec![0.0; 4], 2);
        let mut attr = InterleavedBufferAttribute::with_normalized(data, 1, 0, true);
        attr.set_component(0, 0, 1.0);
        attr.set_component(1, 0, 0.5);
        assert_eq!(attr.get_component(0, 0), 1.0);
        assert_eq!(attr.get_component(1, 0), 0.5);
    }

    #[test]
    fn attribute_buffer_attribute_view() {
        let attr = Attribute::f32(vec![1.0, 2.0, 3.0], 3);
        assert_eq!(BufferAttributeView::get_x(&attr, 0), 1.0);
        assert_eq!(BufferAttributeView::get_y(&attr, 0), 2.0);
        assert_eq!(BufferAttributeView::get_z(&attr, 0), 3.0);

        let data = interleaved_data();
        let pos = Attribute::interleaved(data, 3, 0);
        assert_eq!(BufferAttributeView::get_x(&pos, 1), 1.0);
        assert_eq!(BufferAttributeView::get_y(&pos, 1), 0.0);
        assert_eq!(BufferAttributeView::get_z(&pos, 1), 0.0);
    }

    #[test]
    fn attribute_apply_matrix3() {
        let m = Matrix3::from_array(&[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        let mut a = Attribute::v3(vec![[1.0f32, 2.0, 3.0]]);
        a.apply_matrix3(&m);
        assert_eq!(a.get_component(0, 0), 2.0);
        assert_eq!(a.get_component(0, 1), 6.0);
        assert_eq!(a.get_component(0, 2), 12.0);

        // applyNormalMatrix expects the (already computed) normal matrix.
        let m4 = Matrix4::make_scale(2.0, 3.0, 4.0);
        let nm = crate::buffer_attribute::normal_matrix_from_matrix4(&m4);
        let mut b = Attribute::f32(vec![1.0f32, 2.0, 3.0], 3);
        b.apply_normal_matrix(&nm);
        // diag(0.5, 1/3, 0.25) applied to (1,2,3) = (0.5, 2/3, 0.75), then
        // normalized by Vector3.applyNormalMatrix.
        let x = b.get_component(0, 0);
        let y = b.get_component(0, 1);
        let z = b.get_component(0, 2);
        let len = (x * x + y * y + z * z).sqrt();
        assert!((len - 1.0).abs() < 1e-6, "len={len}");
        assert!((x / y - 0.75).abs() < 1e-6, "x={x} y={y}");
        assert!((y / z - (2.0 / 3.0) / 0.75).abs() < 1e-6, "y={y} z={z}");
    }

    #[test]
    fn interleaved_buffer_default() {
        let data = InterleavedBuffer::default();
        assert_eq!(data.count(), 0);
        assert_eq!(data.stride(), 0);
        assert_eq!(data.usage(), Usage::StaticDraw);
    }

    #[test]
    fn pod_array_sizes() {
        assert_eq!(bytemuck::bytes_of(&[1.0f32; 2]).len(), 8);
        assert_eq!(bytemuck::bytes_of(&[1.0f32; 3]).len(), 12);
        assert_eq!(bytemuck::bytes_of(&[1.0f32; 4]).len(), 16);
    }
}
