//! Geometry wrappers: the custom [`BufferGeometry`] plus the procedural
//! primitives (`BoxGeometry`, `SphereGeometry`, `PlaneGeometry`,
//! `CylinderGeometry`, `TorusGeometry`).
//!
//! Every primitive **extends** [`BufferGeometry`] (Three.js parity), so it
//! inherits the full attribute / index / bounds surface and can be passed
//! anywhere a `BufferGeometry` is accepted. All wrappers share one
//! `Rc<RefCell<BufferGeometry>>` with the engine, so a `Mesh` built from a
//! primitive sees later attribute uploads.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::{Float32Array, Uint16Array, Uint32Array};
use wasm_bindgen::prelude::*;

use three_geometries::{
    Attribute, BufferGeometry as CoreBufferGeometry, BoxGeometry as CoreBoxGeometry,
    BoxGeometryParameters, CylinderGeometry as CoreCylinderGeometry, CylinderGeometryParameters,
    IndexArray, PlaneGeometry as CorePlaneGeometry, PlaneGeometryParameters,
    SphereGeometry as CoreSphereGeometry, SphereGeometryParameters,
    TorusGeometry as CoreTorusGeometry, TorusParameters,
};

use crate::copy_float32_array;

/// Copies a JS `Uint32Array` into a Rust `Vec<u32>` with fallible allocation.
pub(crate) fn copy_uint32_array(data: &Uint32Array, label: &str) -> Result<Vec<u32>, JsValue> {
    let len = data.length() as usize;
    let mut out: Vec<u32> = Vec::new();
    out.try_reserve_exact(len).map_err(|error| {
        JsValue::from_str(&format!("{label}: Uint32Array length {len} is too large: {error}"))
    })?;
    out.resize(len, 0);
    if len > 0 {
        data.copy_to(&mut out);
    }
    Ok(out)
}

/// Copies a JS `Uint16Array` into a Rust `Vec<u16>` with fallible allocation.
pub(crate) fn copy_uint16_array(data: &Uint16Array, label: &str) -> Result<Vec<u16>, JsValue> {
    let len = data.length() as usize;
    let mut out: Vec<u16> = Vec::new();
    out.try_reserve_exact(len).map_err(|error| {
        JsValue::from_str(&format!("{label}: Uint16Array length {len} is too large: {error}"))
    })?;
    out.resize(len, 0);
    if len > 0 {
        data.copy_to(&mut out);
    }
    Ok(out)
}

/// A custom buffer geometry: upload your own attributes and index buffers.
///
/// ```ts
/// const geo = new BufferGeometry();
/// geo.set_attribute_f32("position", new Float32Array([...]), 3);
/// geo.set_index_u32(new Uint32Array([0, 1, 2]));
/// geo.compute_vertex_normals();
/// ```
#[wasm_bindgen]
pub struct BufferGeometry {
    pub(crate) inner: Rc<RefCell<CoreBufferGeometry>>,
}

#[wasm_bindgen]
impl BufferGeometry {
    /// Creates an empty buffer geometry.
    #[wasm_bindgen(constructor)]
    pub fn new() -> BufferGeometry {
        BufferGeometry {
            inner: Rc::new(RefCell::new(CoreBufferGeometry::new())),
        }
    }

    /// Wraps an existing engine geometry (internal; used by the primitives).
    pub(crate) fn from_engine(inner: Rc<RefCell<CoreBufferGeometry>>) -> BufferGeometry {
        BufferGeometry { inner }
    }

    /// Sets a `float32` vertex attribute (`item_size` components per vertex).
    pub fn set_attribute_f32(
        &self,
        name: &str,
        data: &Float32Array,
        item_size: u32,
    ) -> Result<(), JsValue> {
        let values = copy_float32_array(data, "attribute")?;
        self.inner
            .borrow_mut()
            .set_attribute(name, Attribute::f32(values, item_size));
        Ok(())
    }

    /// Sets a `uint32` vertex attribute.
    pub fn set_attribute_u32(
        &self,
        name: &str,
        data: &Uint32Array,
        item_size: u32,
    ) -> Result<(), JsValue> {
        let values = copy_uint32_array(data, "attribute")?;
        self.inner
            .borrow_mut()
            .set_attribute(name, Attribute::u32(values, item_size));
        Ok(())
    }

    /// Sets a `uint16` vertex attribute.
    pub fn set_attribute_u16(
        &self,
        name: &str,
        data: &Uint16Array,
        item_size: u32,
    ) -> Result<(), JsValue> {
        let values = copy_uint16_array(data, "attribute")?;
        self.inner
            .borrow_mut()
            .set_attribute(name, Attribute::u16(values, item_size));
        Ok(())
    }

    /// Sets the index buffer from a `Uint32Array` (u16/u32 chosen automatically).
    pub fn set_index_u32(&self, data: &Uint32Array) -> Result<(), JsValue> {
        let values = copy_uint32_array(data, "index")?;
        self.inner.borrow_mut().set_index(IndexArray::from_vec(values));
        Ok(())
    }

    /// Sets the index buffer from a `Uint16Array`.
    pub fn set_index_u16(&self, data: &Uint16Array) -> Result<(), JsValue> {
        let values = copy_uint16_array(data, "index")?;
        let values: Vec<u32> = values.into_iter().map(u32::from).collect();
        self.inner.borrow_mut().set_index(IndexArray::from_vec(values));
        Ok(())
    }

    /// Recomputes vertex normals from the position + index attributes.
    pub fn compute_vertex_normals(&self) {
        self.inner.borrow_mut().compute_vertex_normals();
    }

    /// Recomputes the bounding sphere.
    pub fn compute_bounding_sphere(&self) {
        self.inner.borrow_mut().compute_bounding_sphere();
    }

    /// Recomputes the bounding box.
    pub fn compute_bounding_box(&self) {
        self.inner.borrow_mut().compute_bounding_box();
    }

    /// Sets the draw range (`count == u32::MAX` means "draw all").
    pub fn set_draw_range(&self, start: u32, count: u32) {
        self.inner.borrow_mut().set_draw_range(start, count);
    }

    /// Adds a draw group (multi-material rendering).
    pub fn add_group(&self, start: u32, count: u32, material_index: u32) {
        self.inner.borrow_mut().add_group(start, count, material_index);
    }

    /// Translates the geometry by `(x, y, z)`.
    pub fn translate(&self, x: f32, y: f32, z: f32) {
        self.inner.borrow_mut().translate(x, y, z);
    }

    /// Rotates the geometry around X by `angle` radians.
    pub fn rotate_x(&self, angle: f32) {
        self.inner.borrow_mut().rotate_x(angle);
    }

    /// Scales the geometry.
    pub fn scale(&self, x: f32, y: f32, z: f32) {
        self.inner.borrow_mut().scale(x, y, z);
    }

    /// Centres the geometry on the origin.
    pub fn center(&self) {
        self.inner.borrow_mut().center();
    }

    /// The number of vertices.
    pub fn vertex_count(&self) -> u32 {
        self.inner.borrow().vertex_count()
    }

    /// The number of indices (0 when non-indexed).
    pub fn index_count(&self) -> u32 {
        self.inner.borrow().index_count()
    }

    /// Frees the geometry.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = CoreBufferGeometry::new();
    }
}

/// A box geometry (extends [`BufferGeometry`]).
#[wasm_bindgen(extends = BufferGeometry)]
pub struct BoxGeometry {}

#[wasm_bindgen]
impl BoxGeometry {
    /// Creates a box geometry (width, height, depth).
    #[wasm_bindgen(constructor)]
    pub fn new(width: f32, height: f32, depth: f32) -> BoxGeometry {
        BoxGeometry {
            parent: BufferGeometry::from_engine(Rc::new(RefCell::new(
                CoreBoxGeometry::new(BoxGeometryParameters {
                    width,
                    height,
                    depth,
                    ..BoxGeometryParameters::new()
                })
                .into_buffer_geometry(),
            )))
            .into(),
        }
    }
}

/// A sphere geometry (extends [`BufferGeometry`]).
#[wasm_bindgen(extends = BufferGeometry)]
pub struct SphereGeometry {}

#[wasm_bindgen]
impl SphereGeometry {
    /// Creates a sphere geometry (radius, width/height segments).
    #[wasm_bindgen(constructor)]
    pub fn new(radius: f32, width_segments: u32, height_segments: u32) -> SphereGeometry {
        SphereGeometry {
            parent: BufferGeometry::from_engine(Rc::new(RefCell::new(
                CoreSphereGeometry::new(SphereGeometryParameters {
                    radius,
                    width_segments,
                    height_segments,
                    ..SphereGeometryParameters::new()
                })
                .into_buffer_geometry(),
            )))
            .into(),
        }
    }
}

/// A plane geometry facing +Z (extends [`BufferGeometry`]).
#[wasm_bindgen(extends = BufferGeometry)]
pub struct PlaneGeometry {}

#[wasm_bindgen]
impl PlaneGeometry {
    /// Creates a plane geometry (width, height, width/height segments).
    ///
    /// Segment counts default to `1` (Three.js parity).
    #[wasm_bindgen(constructor)]
    pub fn new(
        width: f32,
        height: f32,
        width_segments: Option<u32>,
        height_segments: Option<u32>,
    ) -> PlaneGeometry {
        PlaneGeometry {
            parent: BufferGeometry::from_engine(Rc::new(RefCell::new(
                CorePlaneGeometry::new(PlaneGeometryParameters {
                    width,
                    height,
                    width_segments: width_segments.unwrap_or(1),
                    height_segments: height_segments.unwrap_or(1),
                })
                .into_buffer_geometry(),
            )))
            .into(),
        }
    }
}

/// A cylinder geometry along the Y axis (extends [`BufferGeometry`]).
#[wasm_bindgen(extends = BufferGeometry)]
pub struct CylinderGeometry {}

#[wasm_bindgen]
impl CylinderGeometry {
    /// Creates a cylinder (radiusTop, radiusBottom, height, radialSegments,
    /// heightSegments, openEnded, thetaStart, thetaLength).
    ///
    /// Every argument is optional (Three.js defaults: 1, 1, 1, 32, 1, false,
    /// 0, 2π).
    #[wasm_bindgen(constructor)]
    pub fn new(
        radius_top: Option<f32>,
        radius_bottom: Option<f32>,
        height: Option<f32>,
        radial_segments: Option<u32>,
        height_segments: Option<u32>,
        open_ended: Option<bool>,
        theta_start: Option<f32>,
        theta_length: Option<f32>,
    ) -> CylinderGeometry {
        CylinderGeometry {
            parent: BufferGeometry::from_engine(Rc::new(RefCell::new(
                CoreCylinderGeometry::new(CylinderGeometryParameters {
                    radius_top: radius_top.unwrap_or(1.0),
                    radius_bottom: radius_bottom.unwrap_or(1.0),
                    height: height.unwrap_or(1.0),
                    radial_segments: radial_segments.unwrap_or(32),
                    height_segments: height_segments.unwrap_or(1),
                    open_ended: open_ended.unwrap_or(false),
                    theta_start: theta_start.unwrap_or(0.0),
                    theta_length: theta_length.unwrap_or(std::f32::consts::TAU),
                })
                .into_buffer_geometry(),
            )))
            .into(),
        }
    }
}

/// A torus geometry (extends [`BufferGeometry`]).
#[wasm_bindgen(extends = BufferGeometry)]
pub struct TorusGeometry {}

#[wasm_bindgen]
impl TorusGeometry {
    /// Creates a torus (radius, tube, radialSegments, tubularSegments, arc).
    ///
    /// Every argument is optional (Three.js defaults: 1, 0.4, 12, 48, 2π).
    #[wasm_bindgen(constructor)]
    pub fn new(
        radius: Option<f32>,
        tube: Option<f32>,
        radial_segments: Option<u32>,
        tubular_segments: Option<u32>,
        arc: Option<f32>,
    ) -> TorusGeometry {
        TorusGeometry {
            parent: BufferGeometry::from_engine(Rc::new(RefCell::new(
                CoreTorusGeometry::new(TorusParameters {
                    radius: radius.unwrap_or(1.0),
                    tube: tube.unwrap_or(0.4),
                    radial_segments: radial_segments.unwrap_or(12),
                    tubular_segments: tubular_segments.unwrap_or(48),
                    arc: arc.unwrap_or(std::f32::consts::TAU),
                    ..TorusParameters::default()
                })
                .into_buffer_geometry(),
            )))
            .into(),
        }
    }
}
