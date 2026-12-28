//! `ShaderMaterial`, `Uniform`, `UniformsGroup` and `GLSLVersion` — 1:1 Rust
//! ports of Three.js r188 [`ShaderMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/ShaderMaterial.js),
//! [`Uniform.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Uniform.js) and
//! [`UniformsGroup.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/UniformsGroup.js).
//!
//! A material rendered with custom shaders.
//!
//! ```js
//! const material = new THREE.ShaderMaterial( {
//!   uniforms: {
//!     time: { value: 1.0 },
//!     resolution: { value: new THREE.Vector2() }
//!   },
//!   vertexShader: document.getElementById( 'vertexShader' ).textContent,
//!   fragmentShader: document.getElementById( 'fragmentShader' ).textContent
//! } );
//! ```
//!
//! # Rust notes
//!
//! * Upstream `vertexShader` / `fragmentShader` are GLSL strings. In `three-rs`
//!   they are **WGSL source strings** (the crate has no dependency on
//!   `three-tsl`; `three-tsl` is the compiler that *produces* WGSL). The
//!   defaults [`DEFAULT_VERTEX_SHADER`] / [`DEFAULT_FRAGMENT_SHADER`] are the
//!   WGSL translations of upstream `default_vertex.glsl` /
//!   `default_fragment.glsl`.
//! * Upstream `uniforms` is a plain object `{ name: { value } }`. Rust stores
//!   an ordered `Vec<Uniform>` (insertion order is preserved, which matters for
//!   deterministic shader generation). [`Uniform`] carries the STD140
//!   `boundary` / `item_size` / `offset` / `index` metadata that upstream's
//!   `NumberUniform` / `Vector3Uniform` / ... subclasses encode.
//! * [`UniformsGroup`] is the CPU-side UBO layout manager: it computes the
//!   WebGPU 256-byte-chunked STD140 offsets exactly like upstream
//!   `UniformsGroup.byteLength` and can pack its uniforms into a `f32` buffer.
//! * [`GLSLVersion`] mirrors upstream `GLSL1 = '100'` / `GLSL3 = '300 es'`
//!   (see `three_core::GLSL1` / `three_core::GLSL3`).
//!
//! # Numerical parity
//!
//! Default values are copied verbatim from the upstream constructor:
//! `linewidth = 1`, `wireframe = false`, `wireframeLinewidth = 1`, `fog = false`,
//! `lights = false`, `clipping = false`, `forceSinglePass = true`,
//! `glslVersion = null`, `uniformsNeedUpdate = false`, and
//! `defaultAttributeValues = { color: [1,1,1], uv: [0,0], uv1: [0,0] }`.

#![allow(clippy::missing_const_for_fn)] // JS-style accessor API mirrors the reference.

use std::any::Any;
use std::fmt;
use std::str::FromStr;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{
    generate_uuid, Color, Matrix2, Matrix3, Matrix4, Vector2, Vector3, Vector4,
};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side,
};

/// The number of bytes in one WebGPU uniform-buffer chunk (upstream
/// `GPU_CHUNK_BYTES`).
const GPU_CHUNK_BYTES: usize = 256;
/// The size of one float element in bytes (upstream `bytesPerElement`).
const BYTES_PER_ELEMENT: usize = 4;

/// The default vertex shader: a WGSL translation of Three.js
/// `default_vertex.glsl`.
///
/// ```glsl
/// void main() {
///   gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
/// }
/// ```
///
/// `projectionMatrix` and `modelViewMatrix` are prepended by the renderer as
/// uniform declarations for [`ShaderMaterial`]; [`RawShaderMaterial`](crate::RawShaderMaterial)
/// users must declare them themselves.
pub const DEFAULT_VERTEX_SHADER: &str = r#"// WGSL translation of Three.js default_vertex.glsl.
// projectionMatrix / modelViewMatrix are prepended by the renderer for
// ShaderMaterial; RawShaderMaterial users must declare them themselves.
@vertex
fn main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return projectionMatrix * modelViewMatrix * vec4<f32>(position, 1.0);
}
"#;

/// The default fragment shader: a WGSL translation of Three.js
/// `default_fragment.glsl`.
///
/// ```glsl
/// void main() {
///   gl_FragColor = vec4( 1.0, 0.0, 0.0, 1.0 );
/// }
/// ```
pub const DEFAULT_FRAGMENT_SHADER: &str = r#"// WGSL translation of Three.js default_fragment.glsl.
@fragment
fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// The GLSL version of a custom shader (upstream `GLSL1` / `GLSL3`).
///
/// Upstream `ShaderMaterial.glslVersion` is `null` by default; Rust models
/// that as [`Option<GLSLVersion>`]. The string values match
/// [`three_core::GLSL1`] (`"100"`) and [`three_core::GLSL3`] (`"300 es"`).
///
/// ```
/// use three_materials::GLSLVersion;
/// assert_eq!(GLSLVersion::Glsl1.as_str(), "100");
/// assert_eq!(GLSLVersion::Glsl3.as_str(), "300 es");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GLSLVersion {
    /// GLSL ES 1.00 (upstream `GLSL1 = '100'`).
    #[default]
    Glsl1,
    /// GLSL ES 3.00 (upstream `GLSL3 = '300 es'`).
    Glsl3,
}

impl GLSLVersion {
    /// Returns the upstream version string (`"100"` or `"300 es"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Glsl1 => "100",
            Self::Glsl3 => "300 es",
        }
    }

    /// Returns the numeric GLSL ES version (`100` or `300`).
    #[must_use]
    pub const fn version_number(self) -> u32 {
        match self {
            Self::Glsl1 => 100,
            Self::Glsl3 => 300,
        }
    }

    /// Returns `true` for [`GLSLVersion::Glsl3`].
    #[must_use]
    pub const fn is_glsl3(self) -> bool {
        matches!(self, Self::Glsl3)
    }
}

impl FromStr for GLSLVersion {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "100" => Ok(Self::Glsl1),
            "300 es" | "300" => Ok(Self::Glsl3),
            other => Err(format!(
                "GLSLVersion: unknown version '{other}', expected '100' or '300 es'"
            )),
        }
    }
}

impl fmt::Display for GLSLVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The value of a [`Uniform`].
///
/// Mirrors the union of upstream uniform subclasses (`NumberUniform`,
/// `Vector2Uniform`, ..., `Matrix4Uniform`) plus textures. Every variant is
/// `Copy`, so reading a uniform never allocates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UniformValue {
    /// A `float` uniform (upstream `NumberUniform`, boundary 4, itemSize 1).
    Float(f32),
    /// An `int` uniform.
    Int(i32),
    /// A `uint` uniform.
    UInt(u32),
    /// A `bool` uniform.
    Bool(bool),
    /// A `vec2` uniform (upstream `Vector2Uniform`, boundary 8, itemSize 2).
    Vec2(Vector2),
    /// A `vec3` uniform (upstream `Vector3Uniform`, boundary 16, itemSize 3).
    Vec3(Vector3),
    /// A `vec4` uniform (upstream `Vector4Uniform`, boundary 16, itemSize 4).
    Vec4(Vector4),
    /// A `vec3`-sized color uniform (upstream `ColorUniform`, boundary 16,
    /// itemSize 3).
    Color(Color),
    /// A `mat2` uniform (upstream `Matrix2Uniform`, boundary 8, itemSize 4).
    Mat2(Matrix2),
    /// A `mat3` uniform (upstream `Matrix3Uniform`, boundary 48, itemSize 12).
    Mat3(Matrix3),
    /// A `mat4` uniform (upstream `Matrix4Uniform`, boundary 64, itemSize 16).
    Mat4(Matrix4),
    /// A texture uniform. Textures are bound in bind group 1, never packed
    /// into a UBO, so `boundary` / `item_size` are `0`.
    Texture(Option<TextureHandle>),
}

impl UniformValue {
    /// Returns the STD140 `(boundary, item_size)` pair for this value,
    /// matching the upstream uniform subclass constants.
    ///
    /// Textures return `(0, 0)` because they are never packed into a uniform
    /// buffer.
    #[must_use]
    pub const fn boundary_and_item_size(&self) -> (usize, usize) {
        match self {
            Self::Float(_) | Self::Int(_) | Self::UInt(_) | Self::Bool(_) => (4, 1),
            Self::Vec2(_) => (8, 2),
            Self::Mat2(_) => (8, 4),
            Self::Vec3(_) | Self::Color(_) => (16, 3),
            Self::Vec4(_) => (16, 4),
            Self::Mat3(_) => (48, 12),
            Self::Mat4(_) => (64, 16),
            Self::Texture(_) => (0, 0),
        }
    }

    /// Returns the GLSL/WGSL type name of this value (`"float"`, `"vec3"`,
    /// `"mat4"`, ...), matching the upstream `getType()` convention.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Float(_) => "float",
            Self::Int(_) => "int",
            Self::UInt(_) => "uint",
            Self::Bool(_) => "bool",
            Self::Vec2(_) => "vec2",
            Self::Vec3(_) => "vec3",
            Self::Vec4(_) => "vec4",
            Self::Color(_) => "vec3",
            Self::Mat2(_) => "mat2",
            Self::Mat3(_) => "mat3",
            Self::Mat4(_) => "mat4",
            Self::Texture(_) => "sampler2D",
        }
    }
}

impl From<f32> for UniformValue {
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

impl From<i32> for UniformValue {
    fn from(value: i32) -> Self {
        Self::Int(value)
    }
}

impl From<u32> for UniformValue {
    fn from(value: u32) -> Self {
        Self::UInt(value)
    }
}

impl From<bool> for UniformValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<Vector2> for UniformValue {
    fn from(value: Vector2) -> Self {
        Self::Vec2(value)
    }
}

impl From<Vector3> for UniformValue {
    fn from(value: Vector3) -> Self {
        Self::Vec3(value)
    }
}

impl From<Vector4> for UniformValue {
    fn from(value: Vector4) -> Self {
        Self::Vec4(value)
    }
}

impl From<Color> for UniformValue {
    fn from(value: Color) -> Self {
        Self::Color(value)
    }
}

impl From<Matrix2> for UniformValue {
    fn from(value: Matrix2) -> Self {
        Self::Mat2(value)
    }
}

impl From<Matrix3> for UniformValue {
    fn from(value: Matrix3) -> Self {
        Self::Mat3(value)
    }
}

impl From<Matrix4> for UniformValue {
    fn from(value: Matrix4) -> Self {
        Self::Mat4(value)
    }
}

impl From<Option<TextureHandle>> for UniformValue {
    fn from(value: Option<TextureHandle>) -> Self {
        Self::Texture(value)
    }
}

/// A single shader uniform, mirroring upstream `Uniform` and its subclasses.
///
/// ```
/// use three_materials::{Uniform, UniformValue};
/// use three_math::Vector3;
///
/// let mut uniform = Uniform::new("offset", UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0)));
/// assert_eq!(uniform.get_value(), &UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0)));
/// uniform.set_value(UniformValue::Float(4.0));
/// assert_eq!(uniform.get_value(), &UniformValue::Float(4.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Uniform {
    /// The uniform's name (upstream `name`).
    pub name: String,
    /// The uniform's value (upstream `value`).
    pub value: UniformValue,
    /// STD140 alignment boundary in bytes (upstream `boundary`).
    pub boundary: usize,
    /// Item size in floats (upstream `itemSize`).
    pub item_size: usize,
    /// Start position in the uniform buffer, in floats (upstream `offset`;
    /// set by [`UniformsGroup::update_layout`]).
    pub offset: usize,
    /// Index position in the uniform array (upstream `index`, default `-1`;
    /// set by [`UniformsGroup::update_layout`]).
    pub index: i32,
}

impl Uniform {
    /// Constructs a new [`Uniform`], deriving `boundary` / `item_size` from
    /// `value` exactly like the upstream `NumberUniform` / `Vector3Uniform` /
    /// ... subclasses do.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::Uniform;
    /// let uniform = Uniform::float("time", 1.0);
    /// assert_eq!(uniform.boundary, 4);
    /// assert_eq!(uniform.item_size, 1);
    /// assert_eq!(uniform.index, -1);
    /// ```
    #[must_use]
    pub fn new(name: &str, value: UniformValue) -> Self {
        let (boundary, item_size) = value.boundary_and_item_size();
        Self {
            name: name.to_owned(),
            value,
            boundary,
            item_size,
            offset: 0,
            index: -1,
        }
    }

    /// Constructs a `float` uniform (upstream `NumberUniform`).
    #[must_use]
    pub fn float(name: &str, value: f32) -> Self {
        Self::new(name, UniformValue::Float(value))
    }

    /// Constructs an `int` uniform.
    #[must_use]
    pub fn int(name: &str, value: i32) -> Self {
        Self::new(name, UniformValue::Int(value))
    }

    /// Constructs a `uint` uniform.
    #[must_use]
    pub fn uint(name: &str, value: u32) -> Self {
        Self::new(name, UniformValue::UInt(value))
    }

    /// Constructs a `bool` uniform.
    #[must_use]
    pub fn boolean(name: &str, value: bool) -> Self {
        Self::new(name, UniformValue::Bool(value))
    }

    /// Constructs a `vec2` uniform (upstream `Vector2Uniform`).
    #[must_use]
    pub fn vec2(name: &str, value: Vector2) -> Self {
        Self::new(name, UniformValue::Vec2(value))
    }

    /// Constructs a `vec3` uniform (upstream `Vector3Uniform`).
    #[must_use]
    pub fn vec3(name: &str, value: Vector3) -> Self {
        Self::new(name, UniformValue::Vec3(value))
    }

    /// Constructs a `vec4` uniform (upstream `Vector4Uniform`).
    #[must_use]
    pub fn vec4(name: &str, value: Vector4) -> Self {
        Self::new(name, UniformValue::Vec4(value))
    }

    /// Constructs a color uniform (upstream `ColorUniform`).
    #[must_use]
    pub fn color(name: &str, value: Color) -> Self {
        Self::new(name, UniformValue::Color(value))
    }

    /// Constructs a `mat2` uniform (upstream `Matrix2Uniform`).
    #[must_use]
    pub fn mat2(name: &str, value: Matrix2) -> Self {
        Self::new(name, UniformValue::Mat2(value))
    }

    /// Constructs a `mat3` uniform (upstream `Matrix3Uniform`).
    #[must_use]
    pub fn mat3(name: &str, value: Matrix3) -> Self {
        Self::new(name, UniformValue::Mat3(value))
    }

    /// Constructs a `mat4` uniform (upstream `Matrix4Uniform`).
    #[must_use]
    pub fn mat4(name: &str, value: Matrix4) -> Self {
        Self::new(name, UniformValue::Mat4(value))
    }

    /// Constructs a texture uniform.
    #[must_use]
    pub fn texture(name: &str, value: Option<TextureHandle>) -> Self {
        Self::new(name, UniformValue::Texture(value))
    }

    /// Sets the uniform's value (upstream `setValue`), re-deriving
    /// `boundary` / `item_size` when the value type changes.
    pub fn set_value(&mut self, value: UniformValue) {
        let (boundary, item_size) = value.boundary_and_item_size();
        self.value = value;
        self.boundary = boundary;
        self.item_size = item_size;
    }

    /// Returns the uniform's value (upstream `getValue`).
    #[must_use]
    pub fn get_value(&self) -> &UniformValue {
        &self.value
    }

    /// Returns the GLSL/WGSL type name of the uniform's value.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        self.value.type_name()
    }

    /// Packs this uniform's components into `buffer` at `offset` (in floats),
    /// using the upstream column-major STD140 layout.
    ///
    /// # Errors
    ///
    /// Returns [`UniformsGroupError::UnsupportedUniform`] for texture uniforms
    /// (textures are bound in bind group 1, never packed into a UBO).
    fn write_components(
        &self,
        buffer: &mut [f32],
        offset: usize,
    ) -> Result<(), UniformsGroupError> {
        match &self.value {
            UniformValue::Float(v) => {
                buffer[offset] = *v;
            }
            UniformValue::Int(v) => {
                buffer[offset] = f32::from_bits(*v as u32);
            }
            UniformValue::UInt(v) => {
                buffer[offset] = f32::from_bits(*v);
            }
            UniformValue::Bool(v) => {
                buffer[offset] = if *v { 1.0 } else { 0.0 };
            }
            UniformValue::Vec2(v) => {
                buffer[offset] = v.x;
                buffer[offset + 1] = v.y;
            }
            UniformValue::Vec3(v) => {
                buffer[offset] = v.x;
                buffer[offset + 1] = v.y;
                buffer[offset + 2] = v.z;
            }
            UniformValue::Vec4(v) => {
                buffer[offset] = v.x;
                buffer[offset + 1] = v.y;
                buffer[offset + 2] = v.z;
                buffer[offset + 3] = v.w;
            }
            UniformValue::Color(c) => {
                buffer[offset] = c.r;
                buffer[offset + 1] = c.g;
                buffer[offset + 2] = c.b;
            }
            UniformValue::Mat2(m) => {
                for (i, element) in m.elements.iter().enumerate() {
                    buffer[offset + i] = *element;
                }
            }
            UniformValue::Mat3(m) => {
                // Column-major with vec3 padding: columns at +0, +4, +8.
                for column in 0..3 {
                    for row in 0..3 {
                        buffer[offset + column * 4 + row] = m.elements[column * 3 + row];
                    }
                }
            }
            UniformValue::Mat4(m) => {
                for (i, element) in m.elements.iter().enumerate() {
                    buffer[offset + i] = *element;
                }
            }
            UniformValue::Texture(_) => {
                return Err(UniformsGroupError::UnsupportedUniform(
                    self.name.clone(),
                ));
            }
        }
        Ok(())
    }
}

/// An error raised while packing a [`UniformsGroup`] into a buffer.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UniformsGroupError {
    /// The destination buffer has fewer floats than the group's byte length.
    #[error(
        "UniformsGroup buffer too small: need {required} floats, have {available}"
    )]
    BufferTooSmall {
        /// Required number of `f32` elements.
        required: usize,
        /// Available number of `f32` elements.
        available: usize,
    },
    /// A texture uniform cannot be packed into a uniform buffer.
    #[error("uniform '{0}' has a value type that cannot be packed into a uniform buffer")]
    UnsupportedUniform(
        /// The name of the offending uniform.
        String,
    ),
}

/// A uniform buffer binding that maintains individual [`Uniform`] objects
/// (upstream `UniformsGroup`).
///
/// The group computes WebGPU's 256-byte-chunked STD140 layout exactly like
/// upstream `UniformsGroup.byteLength`:
///
/// ```text
/// offset = 0
/// for each uniform:
///     chunkOffset  = offset % 256
///     chunkPadding = chunkOffset % boundary
///     chunkStart   = chunkOffset + chunkPadding
///     offset      += chunkPadding
///     if chunkStart != 0 && (256 - chunkStart) < itemSize:
///         offset += 256 - chunkStart
///     uniform.offset = offset / 4
///     uniform.index  = i
///     offset        += itemSize
/// byteLength = ceil(offset / 256) * 256
/// ```
///
/// ```
/// use three_materials::{Uniform, UniformsGroup};
///
/// let mut group = UniformsGroup::new("camera");
/// group.add_uniform(Uniform::float("near", 0.1));
/// group.add_uniform(Uniform::float("far", 2000.0));
/// let byte_length = group.update_layout();
/// assert_eq!(byte_length, 256);
/// assert_eq!(group.uniforms[0].offset, 0);
/// assert_eq!(group.uniforms[1].offset, 1);
/// ```
#[derive(Clone, Debug, Default)]
pub struct UniformsGroup {
    /// The group's name (upstream `name`).
    pub name: String,
    /// The uniforms, in shader declaration order (upstream `uniforms`).
    pub uniforms: Vec<Uniform>,
}

impl UniformsGroup {
    /// Constructs a new, empty [`UniformsGroup`] with the given name.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::UniformsGroup;
    /// let group = UniformsGroup::new("material");
    /// assert!(group.is_empty());
    /// assert_eq!(group.name, "material");
    /// ```
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            uniforms: Vec::new(),
        }
    }

    /// Appends a uniform to the group (upstream `addUniform`).
    ///
    /// Returns `&mut Self` for builder-style chaining.
    pub fn add_uniform(&mut self, uniform: Uniform) -> &mut Self {
        self.uniforms.push(uniform);
        self
    }

    /// Removes and returns the uniform at `index` (upstream `removeUniform`).
    pub fn remove_uniform(&mut self, index: usize) -> Option<Uniform> {
        if index < self.uniforms.len() {
            Some(self.uniforms.remove(index))
        } else {
            None
        }
    }

    /// Returns the uniform at `index`, or `None` if out of bounds.
    #[must_use]
    pub fn get_uniform(&self, index: usize) -> Option<&Uniform> {
        self.uniforms.get(index)
    }

    /// Returns a mutable reference to the uniform at `index`, or `None` if out
    /// of bounds.
    pub fn get_uniform_mut(&mut self, index: usize) -> Option<&mut Uniform> {
        self.uniforms.get_mut(index)
    }

    /// Returns the first uniform whose name matches, or `None`.
    #[must_use]
    pub fn find_uniform(&self, name: &str) -> Option<&Uniform> {
        self.uniforms.iter().find(|uniform| uniform.name == name)
    }

    /// Returns a mutable reference to the first uniform whose name matches, or
    /// `None`.
    pub fn find_uniform_mut(&mut self, name: &str) -> Option<&mut Uniform> {
        self.uniforms.iter_mut().find(|uniform| uniform.name == name)
    }

    /// Returns the number of uniforms in the group.
    #[must_use]
    pub fn len(&self) -> usize {
        self.uniforms.len()
    }

    /// Returns `true` if the group contains no uniforms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.uniforms.is_empty()
    }

    /// Computes the WebGPU-chunked STD140 byte length of the group without
    /// mutating it (pure form of upstream `UniformsGroup.byteLength`).
    ///
    /// An empty group is `0` bytes, matching upstream
    /// `Math.ceil(0 / 256) * 256`.
    #[must_use]
    pub fn compute_byte_length(&self) -> usize {
        layout_offsets(&self.uniforms).1
    }

    /// Recomputes the STD140 `offset` (in floats) and `index` of every uniform
    /// and returns the group's byte length.
    ///
    /// This is the mutating form of upstream `UniformsGroup.byteLength`, which
    /// assigns `uniform.offset` / `uniform.index` as a side effect. Texture
    /// uniforms (`boundary == 0`) are skipped: they are bound in bind group 1,
    /// never packed into a UBO.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{Uniform, UniformsGroup};
    /// use three_math::Vector3;
    ///
    /// let mut group = UniformsGroup::new("object");
    /// group.add_uniform(Uniform::vec3("position", Vector3::new(1.0, 2.0, 3.0)));
    /// group.add_uniform(Uniform::float("scale", 1.0));
    /// let byte_length = group.update_layout();
    /// assert_eq!(byte_length, 256);
    /// assert_eq!(group.uniforms[0].offset, 0);
    /// assert_eq!(group.uniforms[0].index, 0);
    /// assert_eq!(group.uniforms[1].offset, 3);
    /// assert_eq!(group.uniforms[1].index, 1);
    /// ```
    pub fn update_layout(&mut self) -> usize {
        let (offsets, byte_length) = layout_offsets(&self.uniforms);
        for (i, (uniform, &offset)) in self
            .uniforms
            .iter_mut()
            .zip(offsets.iter())
            .enumerate()
        {
            uniform.offset = offset;
            uniform.index = i32::try_from(i).unwrap_or(i32::MAX);
        }
        byte_length
    }

    /// Packs every uniform into `buffer` (in floats) using the upstream
    /// column-major STD140 layout and returns the number of floats written.
    ///
    /// The layout is recomputed from the current uniforms on every call, so
    /// the result is always correct even if [`UniformsGroup::update_layout`]
    /// was not called first. Call [`UniformsGroup::update_layout`] beforehand
    /// when the renderer also needs the persisted `offset` / `index` values.
    ///
    /// # Errors
    ///
    /// * [`UniformsGroupError::BufferTooSmall`] if `buffer` has fewer floats
    ///   than [`UniformsGroup::compute_byte_length`] / 4.
    /// * [`UniformsGroupError::UnsupportedUniform`] if the group contains a
    ///   texture uniform.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{Uniform, UniformsGroup};
    /// use three_math::Vector3;
    ///
    /// let mut group = UniformsGroup::new("object");
    /// group.add_uniform(Uniform::vec3("position", Vector3::new(1.0, 2.0, 3.0)));
    /// group.add_uniform(Uniform::float("scale", 2.0));
    /// let mut buffer = [0.0f32; 64];
    /// let written = group.write_to(&mut buffer).unwrap();
    /// assert_eq!(written, 64);
    /// assert_eq!(&buffer[0..3], &[1.0, 2.0, 3.0]);
    /// assert_eq!(buffer[3], 2.0);
    /// ```
    pub fn write_to(&self, buffer: &mut [f32]) -> Result<usize, UniformsGroupError> {
        let (offsets, byte_length) = layout_offsets(&self.uniforms);
        let required = byte_length / BYTES_PER_ELEMENT;
        if buffer.len() < required {
            return Err(UniformsGroupError::BufferTooSmall {
                required,
                available: buffer.len(),
            });
        }
        for (uniform, &offset) in self.uniforms.iter().zip(offsets.iter()) {
            uniform.write_components(buffer, offset)?;
        }
        Ok(required)
    }
}

/// Computes the STD140 chunked `(offsets in floats, byte length)` layout for
/// `uniforms`, mirroring upstream `UniformsGroup.byteLength`.
fn layout_offsets(uniforms: &[Uniform]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(uniforms.len());
    let mut offset = 0usize; // global buffer offset in bytes

    for uniform in uniforms {
        let boundary = uniform.boundary;
        if boundary == 0 {
            // Texture uniforms are bound in bind group 1, never packed.
            offsets.push(0);
            continue;
        }
        let item_size = uniform.item_size * BYTES_PER_ELEMENT; // bytes

        let chunk_offset = offset % GPU_CHUNK_BYTES;
        let chunk_padding = chunk_offset % boundary;
        let chunk_start = chunk_offset + chunk_padding;

        offset += chunk_padding;

        // Check for chunk overflow.
        if chunk_start != 0 && (GPU_CHUNK_BYTES - chunk_start) < item_size {
            // Add padding to the end of the chunk.
            offset += GPU_CHUNK_BYTES - chunk_start;
        }

        offsets.push(offset / BYTES_PER_ELEMENT);
        offset += item_size;
    }

    let byte_length = (offset + GPU_CHUNK_BYTES - 1) / GPU_CHUNK_BYTES * GPU_CHUNK_BYTES;
    (offsets, byte_length)
}

/// The `extensions` object of [`ShaderMaterialParameters`] (upstream
/// `ShaderMaterial.extensions`).
///
/// ```js
/// this.extensions = {
///   clipCullDistance: false, // set to use vertex shader clipping
///   multiDraw: false // set to use vertex shader multi_draw / enable gl_DrawID
/// };
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShaderMaterialExtensions {
    /// Set to `true` to use vertex shader clipping (upstream `clipCullDistance`).
    pub clip_cull_distance: bool,
    /// Set to `true` to use vertex shader multi_draw / enable `gl_DrawID`
    /// (upstream `multiDraw`).
    pub multi_draw: bool,
}

/// Parameters for [`ShaderMaterial`].
///
/// Mirrors the upstream `ShaderMaterial` constructor plus every inherited
/// [`Material`](crate::material::Material) property.
///
/// ```
/// use three_materials::{ShaderMaterialParameters, Uniform};
///
/// let params = ShaderMaterialParameters {
///     vertex_shader: "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }".to_owned(),
///     uniforms: vec![Uniform::float("time", 1.0)],
///     ..Default::default()
/// };
/// assert_eq!(params.uniforms.len(), 1);
/// ```
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderMaterialParameters {
    /// Custom constants emitted as `#define` directives (upstream `defines`).
    ///
    /// Each `(name, value)` pair yields `#define name value`. Values are
    /// pre-stringified (upstream `{ FOO: 15, BAR: true }` yields
    /// `#define FOO 15` / `#define BAR true`). Insertion order is preserved.
    pub defines: Vec<(String, String)>,
    /// The uniforms passed to the shader (upstream `uniforms`).
    ///
    /// In upstream this is an object `{ name: { value } }`; Rust stores an
    /// ordered `Vec<Uniform>` so insertion order (and therefore bind-group
    /// layout) is deterministic.
    pub uniforms: Vec<Uniform>,
    /// Uniform groups for configuring UBOs (upstream `uniformsGroups`).
    pub uniforms_groups: Vec<UniformsGroup>,
    /// Vertex shader WGSL source (upstream `vertexShader`, GLSL upstream).
    pub vertex_shader: String,
    /// Fragment shader WGSL source (upstream `fragmentShader`, GLSL upstream).
    pub fragment_shader: String,
    /// Controls line thickness (upstream `linewidth`, default `1`).
    ///
    /// WebGL and WebGPU ignore this and always render one-pixel lines.
    pub linewidth: f32,
    /// Whether the geometry is rendered as a wireframe (upstream `wireframe`,
    /// default `false`).
    pub wireframe: bool,
    /// Controls the wireframe thickness (upstream `wireframeLinewidth`,
    /// default `1`). WebGL and WebGPU ignore this.
    pub wireframe_linewidth: f32,
    /// Whether fog uniforms are passed to the shader (upstream `fog`,
    /// default `false`).
    ///
    /// Setting this to `true` requires the definition of fog uniforms;
    /// combine custom uniforms with the predefined fog uniforms.
    pub fog: bool,
    /// Whether lighting uniform data is passed to the shader (upstream
    /// `lights`, default `false`).
    pub lights: bool,
    /// Whether the renderer passes the `clippingPlanes` uniform (upstream
    /// `clipping`, default `false`).
    pub clipping: bool,
    /// Overwritten to `true` by default (upstream `forceSinglePass`).
    pub force_single_pass: bool,
    /// WebGL 2 extension flags (upstream `extensions`).
    pub extensions: ShaderMaterialExtensions,
    /// Default attribute values used when the geometry lacks an attribute
    /// (upstream `defaultAttributeValues`):
    /// `color: [1,1,1]`, `uv: [0,0]`, `uv1: [0,0]`.
    pub default_attribute_values: Vec<(String, Vec<f32>)>,
    /// If set, binds a generic vertex index to an attribute variable
    /// (upstream `index0AttributeName`, default `undefined`).
    pub index0_attribute_name: Option<String>,
    /// Force a uniform update while changing uniforms in
    /// `Object3D::onBeforeRender` (upstream `uniformsNeedUpdate`, default
    /// `false`).
    pub uniforms_need_update: bool,
    /// The GLSL version of the custom shader code (upstream `glslVersion`,
    /// default `null`).
    pub glsl_version: Option<GLSLVersion>,
    /// Defines the blending type (upstream `blending`, default `NormalBlending`).
    pub blending: Blending,
    /// Defines which side of faces will be rendered (upstream `side`, default `FrontSide`).
    pub side: Side,
    /// Whether vertex colors should be used (upstream `vertexColors`, default `false`).
    pub vertex_colors: bool,
    /// Opacity: `0.0` is fully transparent, `1.0` fully opaque (upstream `opacity`,
    /// default `1`).
    pub opacity: f32,
    /// Whether the material is transparent (upstream `transparent`, default `false`).
    pub transparent: bool,
    /// Enables alpha-hashed transparency (upstream `alphaHash`, default `false`).
    pub alpha_hash: bool,
    /// Blending source factor (upstream `blendSrc`, default `SrcAlphaFactor`).
    pub blend_src: BlendingFactor,
    /// Blending destination factor (upstream `blendDst`, default `OneMinusSrcAlphaFactor`).
    pub blend_dst: BlendingFactor,
    /// Blending equation (upstream `blendEquation`, default `AddEquation`).
    pub blend_equation: BlendingEquation,
    /// Blending source alpha factor (upstream `blendSrcAlpha`, default `null`).
    pub blend_src_alpha: Option<BlendingFactor>,
    /// Blending destination alpha factor (upstream `blendDstAlpha`, default `null`).
    pub blend_dst_alpha: Option<BlendingFactor>,
    /// Blending equation of the alpha channel (upstream `blendEquationAlpha`,
    /// default `null`).
    pub blend_equation_alpha: Option<BlendingEquation>,
    /// Constant blend color, RGB (upstream `blendColor`, default `(0,0,0)`).
    pub blend_color: Color,
    /// Constant blend alpha (upstream `blendAlpha`, default `0`).
    pub blend_alpha: f32,
    /// Whether depth test is enabled (upstream `depthTest`, default `true`).
    pub depth_test: bool,
    /// Whether the material writes to the depth buffer (upstream `depthWrite`,
    /// default `true`).
    pub depth_write: bool,
    /// Whether to clip shadows according to clipping planes (upstream `clipShadows`,
    /// default `false`).
    pub clip_shadows: bool,
    /// Whether only the intersection of clipping planes is clipped (upstream
    /// `clipIntersection`, default `false`).
    pub clip_intersection: bool,
    /// Which side of faces casts shadows; `None` means "opposite of
    /// [`Self::side`]" (upstream `shadowSide`, default `null`).
    pub shadow_side: Option<Side>,
    /// Whether to render the material's color (upstream `colorWrite`, default `true`).
    pub color_write: bool,
    /// Override the renderer's default precision (upstream `precision`,
    /// default `null`).
    pub precision: Option<Precision>,
    /// Whether polygon offset is enabled (upstream `polygonOffset`, default `false`).
    pub polygon_offset: bool,
    /// Scale factor for the variable depth offset (upstream `polygonOffsetFactor`,
    /// default `0`).
    pub polygon_offset_factor: f32,
    /// Multiplier for the implementation-specific constant depth offset
    /// (upstream `polygonOffsetUnits`, default `0`).
    pub polygon_offset_units: f32,
    /// Whether to apply dithering to remove banding (upstream `dithering`,
    /// default `false`).
    pub dithering: bool,
    /// Whether alpha-to-coverage is enabled (MSAA only) (upstream
    /// `alphaToCoverage`, default `false`).
    pub alpha_to_coverage: bool,
    /// Whether to premultiply the alpha value (upstream `premultipliedAlpha`,
    /// default `false`).
    pub premultiplied_alpha: bool,
    /// Whether the material can be overridden by `Scene::override_material`
    /// (upstream `allowOverride`, default `true`).
    pub allow_override: bool,
    /// Whether objects using this material are visible (upstream `visible`,
    /// default `true`).
    pub visible: bool,
    /// Whether the material is tone mapped (upstream `toneMapped`, default `true`).
    pub tone_mapped: bool,
    /// Alpha-test threshold: fragments with opacity below this are discarded
    /// (upstream `alphaTest`, default `0`).
    pub alpha_test: f32,
    /// User-defined data (upstream `userData`, default `{}`).
    pub user_data: Value,
}

impl Default for ShaderMaterialParameters {
    /// Upstream defaults: `linewidth = 1`, `wireframe = false`,
    /// `wireframeLinewidth = 1`, `fog = false`, `lights = false`,
    /// `clipping = false`, `forceSinglePass = true`, `glslVersion = null`,
    /// `uniformsNeedUpdate = false`, and the WGSL default shaders.
    fn default() -> Self {
        Self {
            defines: Vec::new(),
            uniforms: Vec::new(),
            uniforms_groups: Vec::new(),
            vertex_shader: DEFAULT_VERTEX_SHADER.to_owned(),
            fragment_shader: DEFAULT_FRAGMENT_SHADER.to_owned(),
            linewidth: 1.0,
            wireframe: false,
            wireframe_linewidth: 1.0,
            fog: false,
            lights: false,
            clipping: false,
            force_single_pass: true,
            extensions: ShaderMaterialExtensions::default(),
            default_attribute_values: vec![
                ("color".to_owned(), vec![1.0, 1.0, 1.0]),
                ("uv".to_owned(), vec![0.0, 0.0]),
                ("uv1".to_owned(), vec![0.0, 0.0]),
            ],
            index0_attribute_name: None,
            uniforms_need_update: false,
            glsl_version: None,
            blending: Blending::Normal,
            side: Side::Front,
            vertex_colors: false,
            opacity: 1.0,
            transparent: false,
            alpha_hash: false,
            blend_src: BlendingFactor::SrcAlpha,
            blend_dst: BlendingFactor::OneMinusSrcAlpha,
            blend_equation: BlendingEquation::Add,
            blend_src_alpha: None,
            blend_dst_alpha: None,
            blend_equation_alpha: None,
            blend_color: Color::BLACK,
            blend_alpha: 0.0,
            depth_test: true,
            depth_write: true,
            clip_shadows: false,
            clip_intersection: false,
            shadow_side: None,
            color_write: true,
            precision: None,
            polygon_offset: false,
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            dithering: false,
            alpha_to_coverage: false,
            premultiplied_alpha: false,
            allow_override: true,
            visible: true,
            tone_mapped: true,
            alpha_test: 0.0,
            user_data: Value::Object(serde_json::Map::new()),
        }
    }
}

/// A material rendered with custom shaders.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{ShaderMaterial, ShaderMaterialParameters, Uniform};
///
/// let material = ShaderMaterial::new(ShaderMaterialParameters {
///     uniforms: vec![Uniform::float("time", 1.0)],
///     ..Default::default()
/// });
/// assert_eq!(material.uniforms().len(), 1);
/// ```
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderMaterial {
    /// The UUID of the material (upstream `uuid`, generated on construction).
    pub uuid: String,
    /// The name of the material (upstream `name`, default `""`).
    pub name: String,
    /// Counts how many times `needsUpdate` was set to `true` (upstream
    /// `version`, default `0`).
    pub version: u32,
    /// The material parameters (upstream instance properties).
    pub parameters: ShaderMaterialParameters,
}

impl ShaderMaterial {
    /// Constructs a new [`ShaderMaterial`] with a fresh UUID.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{ShaderMaterial, ShaderMaterialParameters};
    /// let material = ShaderMaterial::new(ShaderMaterialParameters::default());
    /// assert_eq!(material.version, 0);
    /// ```
    #[must_use]
    pub fn new(parameters: ShaderMaterialParameters) -> Self {
        Self {
            uuid: generate_uuid(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isShaderMaterial = true`.
    #[must_use]
    pub const fn is_shader_material(&self) -> bool {
        true
    }

    /// Returns the vertex shader WGSL source (upstream `vertexShader`).
    #[must_use]
    pub fn vertex_shader(&self) -> &str {
        &self.parameters.vertex_shader
    }

    /// Returns the fragment shader WGSL source (upstream `fragmentShader`).
    #[must_use]
    pub fn fragment_shader(&self) -> &str {
        &self.parameters.fragment_shader
    }

    /// Returns the uniforms (upstream `uniforms`).
    #[must_use]
    pub fn uniforms(&self) -> &[Uniform] {
        &self.parameters.uniforms
    }

    /// Returns a mutable slice of the uniforms (upstream `uniforms`).
    ///
    /// Updating a uniform's value through this slice is immediately visible to
    /// the renderer on the next frame (uniforms are refreshed every frame).
    pub fn uniforms_mut(&mut self) -> &mut [Uniform] {
        &mut self.parameters.uniforms
    }

    /// Returns the uniform groups (upstream `uniformsGroups`).
    #[must_use]
    pub fn uniforms_groups(&self) -> &[UniformsGroup] {
        &self.parameters.uniforms_groups
    }

    /// Returns `true`: [`ShaderMaterial`] prepends built-in uniform and
    /// attribute declarations to the shader source. [`RawShaderMaterial`](crate::RawShaderMaterial)
    /// returns `false`.
    #[must_use]
    pub const fn prepend_builtins(&self) -> bool {
        true
    }

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `ShaderMaterial.copy( source )`.
    ///
    /// Upstream deep-clones `uniforms` (`cloneUniforms`) and
    /// `uniformsGroups` (`cloneUniformsGroups`), and shallow-copies `defines`,
    /// `extensions` and `defaultAttributeValues`. Rust's `Clone` derive
    /// deep-clones all of them, which is a superset of that behavior (the
    /// shallow copies share no mutable state in Rust anyway).
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Sets [`ShaderMaterialParameters::alpha_test`], bumping [`Self::version`]
    /// when the value crosses zero, exactly like upstream's `alphaTest` setter.
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version += 1;
        }
        self.parameters.alpha_test = value;
    }

    /// Sets (or replaces) a `#define` directive (upstream `defines` object
    /// assignment). Insertion order is preserved for deterministic shader
    /// generation.
    pub fn set_define(&mut self, name: &str, value: &str) {
        if let Some(entry) = self
            .parameters
            .defines
            .iter_mut()
            .find(|(key, _)| key == name)
        {
            entry.1 = value.to_owned();
        } else {
            self.parameters
                .defines
                .push((name.to_owned(), value.to_owned()));
        }
    }

    /// Returns the value of a `#define` directive, or `None`.
    #[must_use]
    pub fn get_define(&self, name: &str) -> Option<&str> {
        self.parameters
            .defines
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// Removes a `#define` directive, returning its value if it existed.
    pub fn remove_define(&mut self, name: &str) -> Option<String> {
        let index = self
            .parameters
            .defines
            .iter()
            .position(|(key, _)| key == name)?;
        Some(self.parameters.defines.remove(index).1)
    }

    /// Removes all `#define` directives.
    pub fn clear_defines(&mut self) {
        self.parameters.defines.clear();
    }

    /// Returns the default attribute value for `name` (upstream
    /// `defaultAttributeValues`), or `None` if the attribute is not registered.
    #[must_use]
    pub fn default_attribute_value(&self, name: &str) -> Option<&[f32]> {
        self.parameters
            .default_attribute_values
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_slice())
    }
}

impl Default for ShaderMaterial {
    /// Constructs a default [`ShaderMaterial`] (upstream `new ShaderMaterial()`).
    fn default() -> Self {
        Self::new(ShaderMaterialParameters::default())
    }
}

impl Material for ShaderMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn uuid(&self) -> String {
        self.uuid.clone()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn set_name(&mut self, name: &str) {
        self.name = name.to_owned();
    }

    fn transparent(&self) -> bool {
        self.parameters.transparent
    }

    fn set_transparent(&mut self, transparent: bool) {
        self.parameters.transparent = transparent;
    }

    fn opacity(&self) -> f32 {
        self.parameters.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.parameters.opacity = opacity;
    }

    fn side(&self) -> Side {
        self.parameters.side
    }

    fn set_side(&mut self, side: Side) {
        self.parameters.side = side;
    }

    fn depth_test(&self) -> bool {
        self.parameters.depth_test
    }

    fn depth_write(&self) -> bool {
        self.parameters.depth_write
    }

    fn blending(&self) -> Blending {
        self.parameters.blending
    }

    fn blend_src(&self) -> BlendingFactor {
        self.parameters.blend_src
    }

    fn blend_dst(&self) -> BlendingFactor {
        self.parameters.blend_dst
    }

    fn blend_equation(&self) -> BlendingEquation {
        self.parameters.blend_equation
    }

    fn alpha_test(&self) -> f32 {
        self.parameters.alpha_test
    }

    fn wireframe(&self) -> bool {
        self.parameters.wireframe
    }

    fn wireframe_line_width(&self) -> f32 {
        self.parameters.wireframe_linewidth
    }

    fn vertex_colors(&self) -> bool {
        self.parameters.vertex_colors
    }

    fn flat_shading(&self) -> bool {
        false
    }

    fn fog(&self) -> bool {
        self.parameters.fog
    }

    fn tone_mapped(&self) -> bool {
        self.parameters.tone_mapped
    }

    fn visible(&self) -> bool {
        self.parameters.visible
    }

    fn color_write(&self) -> bool {
        self.parameters.color_write
    }

    fn precision(&self) -> Option<Precision> {
        self.parameters.precision
    }

    fn polygon_offset(&self) -> bool {
        self.parameters.polygon_offset
    }

    fn polygon_offset_factor(&self) -> f32 {
        self.parameters.polygon_offset_factor
    }

    fn polygon_offset_units(&self) -> f32 {
        self.parameters.polygon_offset_units
    }

    fn clip_shadows(&self) -> bool {
        self.parameters.clip_shadows
    }

    fn shadow_side(&self) -> Option<Side> {
        self.parameters.shadow_side
    }

    fn dithering(&self) -> bool {
        self.parameters.dithering
    }

    fn user_data(&self) -> &Value {
        &self.parameters.user_data
    }

    fn version(&self) -> u32 {
        self.version
    }

    fn needs_update(&mut self) {
        self.version += 1;
    }

    fn clone_box(&self) -> Box<dyn Material> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.
    #![allow(unused_results)] // Builder-style `add_uniform(&mut self) -> &mut Self` is often discarded.

    use super::*;
    use crate::material::Material;
    use three_core::{Handle, TextureHandle};

    fn texture_handle(index: u32) -> TextureHandle {
        TextureHandle::new(Handle::new(index, 0))
    }

    fn wgsl_vertex(source: &str) -> ShaderMaterialParameters {
        ShaderMaterialParameters {
            vertex_shader: source.to_owned(),
            ..Default::default()
        }
    }

    #[test]
    fn shader_default_values_match_upstream() {
        let material = ShaderMaterial::default();
        let p = &material.parameters;

        // Upstream `new ShaderMaterial()` constructor defaults.
        assert!(p.defines.is_empty());
        assert!(p.uniforms.is_empty());
        assert!(p.uniforms_groups.is_empty());
        assert_eq!(p.vertex_shader, DEFAULT_VERTEX_SHADER);
        assert_eq!(p.fragment_shader, DEFAULT_FRAGMENT_SHADER);
        assert_eq!(p.linewidth, 1.0);
        assert!(!p.wireframe);
        assert_eq!(p.wireframe_linewidth, 1.0);
        assert!(!p.fog);
        assert!(!p.lights);
        assert!(!p.clipping);
        assert!(p.force_single_pass);
        assert!(!p.extensions.clip_cull_distance);
        assert!(!p.extensions.multi_draw);
        assert!(p.index0_attribute_name.is_none());
        assert!(!p.uniforms_need_update);
        assert_eq!(p.glsl_version, None);

        // Upstream defaultAttributeValues.
        assert_eq!(p.default_attribute_values.len(), 3);
        assert_eq!(
            p.default_attribute_values[0],
            ("color".to_owned(), vec![1.0, 1.0, 1.0])
        );
        assert_eq!(
            p.default_attribute_values[1],
            ("uv".to_owned(), vec![0.0, 0.0])
        );
        assert_eq!(
            p.default_attribute_values[2],
            ("uv1".to_owned(), vec![0.0, 0.0])
        );

        // Base Material defaults.
        assert_eq!(material.uuid().len(), 36);
        assert_eq!(material.version(), 0);
        assert_eq!(material.opacity(), 1.0);
        assert!(!material.transparent());
        assert_eq!(material.side(), Side::Front);
    }

    #[test]
    fn shader_uniforms_defines() {
        let mut material = ShaderMaterial::new(ShaderMaterialParameters {
            defines: vec![
                ("FOO".to_owned(), "15".to_owned()),
                ("BAR".to_owned(), "true".to_owned()),
            ],
            uniforms: vec![
                Uniform::float("time", 1.0),
                Uniform::vec2("resolution", Vector2::new(800.0, 600.0)),
            ],
            ..Default::default()
        });

        // Upstream `defines: { FOO: 15, BAR: true }` yields two directives.
        assert_eq!(material.get_define("FOO"), Some("15"));
        assert_eq!(material.get_define("BAR"), Some("true"));
        assert_eq!(material.get_define("BAZ"), None);

        // set_define replaces in place, preserving order.
        material.set_define("FOO", "16");
        assert_eq!(material.get_define("FOO"), Some("16"));
        assert_eq!(material.parameters.defines.len(), 2);

        // set_define appends new keys at the end.
        material.set_define("BAZ", "false");
        assert_eq!(material.parameters.defines.len(), 3);
        assert_eq!(material.get_define("BAZ"), Some("false"));

        // remove_define / clear_defines.
        assert_eq!(material.remove_define("BAR"), Some("true".to_owned()));
        assert_eq!(material.remove_define("BAR"), None);
        material.clear_defines();
        assert!(material.parameters.defines.is_empty());

        // Uniforms are stored in insertion order.
        assert_eq!(material.uniforms().len(), 2);
        assert_eq!(material.uniforms()[0].name, "time");
        assert_eq!(material.uniforms()[1].name, "resolution");
        assert_eq!(
            material.uniforms()[1].get_value(),
            &UniformValue::Vec2(Vector2::new(800.0, 600.0))
        );
    }

    #[test]
    fn shader_glsl_version() {
        // Upstream default is null.
        let material = ShaderMaterial::default();
        assert_eq!(material.parameters.glsl_version, None);

        let mut material = ShaderMaterial::new(wgsl_vertex("@vertex fn main() {}"));
        material.parameters.glsl_version = Some(GLSLVersion::Glsl3);
        assert_eq!(material.parameters.glsl_version, Some(GLSLVersion::Glsl3));

        // String parity with three_core::GLSL1 / GLSL3.
        assert_eq!(GLSLVersion::Glsl1.as_str(), three_core::GLSL1);
        assert_eq!(GLSLVersion::Glsl3.as_str(), three_core::GLSL3);
        assert_eq!(GLSLVersion::Glsl1.version_number(), 100);
        assert_eq!(GLSLVersion::Glsl3.version_number(), 300);
        assert!(!GLSLVersion::Glsl1.is_glsl3());
        assert!(GLSLVersion::Glsl3.is_glsl3());
        assert_eq!(GLSLVersion::Glsl1.to_string(), "100");
        assert_eq!(GLSLVersion::Glsl3.to_string(), "300 es");
        assert_eq!("100".parse::<GLSLVersion>(), Ok(GLSLVersion::Glsl1));
        assert_eq!("300 es".parse::<GLSLVersion>(), Ok(GLSLVersion::Glsl3));
        assert!("nope".parse::<GLSLVersion>().is_err());
        assert_eq!(GLSLVersion::default(), GLSLVersion::Glsl1);
    }

    #[test]
    fn shader_raw_prepend_builtins() {
        // ShaderMaterial prepends built-in uniforms/attributes; RawShaderMaterial does not.
        let material = ShaderMaterial::default();
        assert!(material.prepend_builtins());

        let raw = crate::RawShaderMaterial::default();
        assert!(!raw.prepend_builtins());
    }

    #[test]
    fn shader_copy_from_and_clone() {
        let mut source = ShaderMaterial::new(ShaderMaterialParameters {
            vertex_shader: "@vertex fn main() {}".to_owned(),
            fragment_shader: "@fragment fn main() {}".to_owned(),
            uniforms: vec![Uniform::float("time", 1.0)],
            defines: vec![("FOO".to_owned(), "1".to_owned())],
            fog: true,
            lights: true,
            clipping: true,
            ..Default::default()
        });
        source.set_name("shader");
        source.needs_update();

        let mut target = ShaderMaterial::default();
        let target_uuid = target.uuid.clone();
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version(), 0);
        assert_eq!(target.name(), "shader");
        assert_eq!(target.vertex_shader(), "@vertex fn main() {}");
        assert_eq!(target.fragment_shader(), "@fragment fn main() {}");
        assert_eq!(target.uniforms().len(), 1);
        assert_eq!(target.get_define("FOO"), Some("1"));
        assert!(target.fog());
        assert!(target.lights());
        assert!(target.clipping());

        // Deep-clone: mutating the clone does not affect the source.
        let mut cloned = source.clone();
        cloned.uniforms_mut()[0].set_value(UniformValue::Float(2.0));
        assert_eq!(
            source.uniforms()[0].get_value(),
            &UniformValue::Float(1.0)
        );
        assert_eq!(
            cloned.uniforms()[0].get_value(),
            &UniformValue::Float(2.0)
        );

        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<ShaderMaterial>());
    }

    #[test]
    fn shader_trait_setters_and_wireframe() {
        let mut material = ShaderMaterial::default();
        material.set_transparent(true);
        material.set_opacity(0.5);
        material.set_side(Side::Double);
        material.set_name("custom");

        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.5);
        assert_eq!(material.side(), Side::Double);
        assert_eq!(material.name(), "custom");

        // ShaderMaterial exposes wireframe / wireframeLinewidth.
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        material.parameters.wireframe = true;
        material.parameters.wireframe_linewidth = 2.0;
        assert!(material.wireframe());
        assert_eq!(material.wireframe_line_width(), 2.0);
        assert!(!material.flat_shading());
    }

    #[test]
    fn shader_default_attribute_value() {
        let material = ShaderMaterial::default();
        assert_eq!(
            material.default_attribute_value("color"),
            Some(&[1.0, 1.0, 1.0][..])
        );
        assert_eq!(
            material.default_attribute_value("uv"),
            Some(&[0.0, 0.0][..])
        );
        assert_eq!(
            material.default_attribute_value("uv1"),
            Some(&[0.0, 0.0][..])
        );
        assert_eq!(material.default_attribute_value("normal"), None);
    }

    #[test]
    fn shader_alpha_test_version_bump() {
        let mut material = ShaderMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version(), 2);
    }

    #[test]
    fn uniform_set_get_clone() {
        let mut uniform = Uniform::new("offset", UniformValue::Float(1.0));
        assert_eq!(uniform.name, "offset");
        assert_eq!(uniform.get_value(), &UniformValue::Float(1.0));
        assert_eq!(uniform.boundary, 4);
        assert_eq!(uniform.item_size, 1);
        assert_eq!(uniform.offset, 0);
        assert_eq!(uniform.index, -1);

        // set_value re-derives boundary / item_size when the type changes.
        uniform.set_value(UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0)));
        assert_eq!(
            uniform.get_value(),
            &UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0))
        );
        assert_eq!(uniform.boundary, 16);
        assert_eq!(uniform.item_size, 3);

        // clone is a deep copy.
        let cloned = uniform.clone();
        assert_eq!(cloned, uniform);
        assert_eq!(cloned.name, "offset");

        // Convenience constructors.
        assert_eq!(Uniform::float("a", 1.0).value, UniformValue::Float(1.0));
        assert_eq!(Uniform::int("b", -1).value, UniformValue::Int(-1));
        assert_eq!(Uniform::uint("c", 2).value, UniformValue::UInt(2));
        assert_eq!(Uniform::boolean("d", true).value, UniformValue::Bool(true));
        assert_eq!(
            Uniform::vec2("e", Vector2::new(1.0, 2.0)).value,
            UniformValue::Vec2(Vector2::new(1.0, 2.0))
        );
        assert_eq!(
            Uniform::vec4("f", Vector4::new(1.0, 2.0, 3.0, 4.0)).value,
            UniformValue::Vec4(Vector4::new(1.0, 2.0, 3.0, 4.0))
        );
        assert_eq!(
            Uniform::color("g", Color::new_hex(0xff0000)).value,
            UniformValue::Color(Color::new_hex(0xff0000))
        );
        assert_eq!(
            Uniform::texture("h", Some(texture_handle(1))).value,
            UniformValue::Texture(Some(texture_handle(1)))
        );

        // From conversions.
        assert_eq!(UniformValue::from(1.0f32), UniformValue::Float(1.0));
        assert_eq!(UniformValue::from(1i32), UniformValue::Int(1));
        assert_eq!(UniformValue::from(1u32), UniformValue::UInt(1));
        assert_eq!(UniformValue::from(true), UniformValue::Bool(true));
        assert_eq!(
            UniformValue::from(Vector3::new(1.0, 2.0, 3.0)),
            UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0))
        );
    }

    #[test]
    fn uniform_boundary_item_size_parity() {
        // Hard-coded from upstream Uniform.js subclass constants.
        let cases: &[(UniformValue, usize, usize, &str)] = &[
            (UniformValue::Float(0.0), 4, 1, "float"),
            (UniformValue::Int(0), 4, 1, "int"),
            (UniformValue::UInt(0), 4, 1, "uint"),
            (UniformValue::Bool(false), 4, 1, "bool"),
            (UniformValue::Vec2(Vector2::new(0.0, 0.0)), 8, 2, "vec2"),
            (UniformValue::Vec3(Vector3::new(0.0, 0.0, 0.0)), 16, 3, "vec3"),
            (UniformValue::Vec4(Vector4::new(0.0, 0.0, 0.0, 0.0)), 16, 4, "vec4"),
            (UniformValue::Color(Color::BLACK), 16, 3, "vec3"),
            (UniformValue::Mat2(Matrix2::identity()), 8, 4, "mat2"),
            (UniformValue::Mat3(Matrix3::identity()), 48, 12, "mat3"),
            (UniformValue::Mat4(Matrix4::identity()), 64, 16, "mat4"),
            (UniformValue::Texture(None), 0, 0, "sampler2D"),
        ];
        for (value, boundary, item_size, type_name) in cases {
            let uniform = Uniform::new("u", *value);
            assert_eq!(uniform.boundary, *boundary, "boundary for {type_name}");
            assert_eq!(uniform.item_size, *item_size, "itemSize for {type_name}");
            assert_eq!(uniform.type_name(), *type_name);
            assert_eq!(value.boundary_and_item_size(), (*boundary, *item_size));
        }
    }

    #[test]
    fn uniforms_group_layout_parity() {
        // Upstream UniformsGroup.byteLength: two floats -> 256 bytes, offsets 0, 1.
        let mut group = UniformsGroup::new("camera");
        group.add_uniform(Uniform::float("near", 0.1));
        group.add_uniform(Uniform::float("far", 2000.0));
        assert_eq!(group.len(), 2);
        assert!(!group.is_empty());
        assert_eq!(group.compute_byte_length(), 256);
        let byte_length = group.update_layout();
        assert_eq!(byte_length, 256);
        assert_eq!(group.uniforms[0].offset, 0);
        assert_eq!(group.uniforms[0].index, 0);
        assert_eq!(group.uniforms[1].offset, 1);
        assert_eq!(group.uniforms[1].index, 1);

        // vec3 + float: vec3 at offset 0 (12 bytes), float at offset 3.
        let mut group = UniformsGroup::new("object");
        group.add_uniform(Uniform::vec3(
            "position",
            Vector3::new(1.0, 2.0, 3.0),
        ));
        group.add_uniform(Uniform::float("scale", 1.0));
        assert_eq!(group.update_layout(), 256);
        assert_eq!(group.uniforms[0].offset, 0);
        assert_eq!(group.uniforms[1].offset, 3);

        // Two vec3s: the second is padded to a 16-byte boundary (offset 6).
        let mut group = UniformsGroup::new("pair");
        group.add_uniform(Uniform::vec3("a", Vector3::new(1.0, 0.0, 0.0)));
        group.add_uniform(Uniform::vec3("b", Vector3::new(0.0, 1.0, 0.0)));
        assert_eq!(group.update_layout(), 256);
        assert_eq!(group.uniforms[0].offset, 0);
        assert_eq!(group.uniforms[1].offset, 6);

        // Six mat3s (48 bytes each) overflow the 256-byte chunk: the sixth is
        // pushed to the next chunk, so the total is 512 bytes.
        let mut group = UniformsGroup::new("mats");
        for i in 0..6 {
            group.add_uniform(Uniform::mat3(&format!("m{i}"), Matrix3::new()));
        }
        assert_eq!(group.update_layout(), 512);
        let offsets: Vec<usize> = group.uniforms.iter().map(|u| u.offset).collect();
        assert_eq!(offsets, vec![0, 12, 24, 36, 48, 64]);

        // Empty group -> 0 bytes (upstream Math.ceil(0 / 256) * 256).
        let empty = UniformsGroup::new("empty");
        assert_eq!(empty.compute_byte_length(), 0);
        assert!(empty.is_empty());
    }

    #[test]
    fn uniforms_group_write_to() {
        // vec3 + float packed into a float buffer.
        let mut group = UniformsGroup::new("object");
        group.add_uniform(Uniform::vec3(
            "position",
            Vector3::new(1.0, 2.0, 3.0),
        ));
        group.add_uniform(Uniform::float("scale", 2.0));

        let mut buffer = [0.0f32; 64];
        let written = group.write_to(&mut buffer).unwrap();
        assert_eq!(written, 64);
        assert_eq!(&buffer[0..3], &[1.0, 2.0, 3.0]);
        assert_eq!(buffer[3], 2.0);

        // Two vec3s: padding floats stay zero.
        let mut group = UniformsGroup::new("pair");
        group.add_uniform(Uniform::vec3("a", Vector3::new(1.0, 2.0, 3.0)));
        group.add_uniform(Uniform::vec3("b", Vector3::new(4.0, 5.0, 6.0)));
        let mut buffer = [0.0f32; 64];
        let _ = group.write_to(&mut buffer).unwrap();
        assert_eq!(&buffer[0..3], &[1.0, 2.0, 3.0]);
        assert_eq!(&buffer[3..6], &[0.0, 0.0, 0.0]); // padding
        assert_eq!(&buffer[6..9], &[4.0, 5.0, 6.0]);

        // mat3 column-major with vec3 padding: columns at 0, 4, 8.
        let mut mat = Matrix3::new();
        mat.elements = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut group = UniformsGroup::new("mat");
        group.add_uniform(Uniform::mat3("m", mat));
        let mut buffer = [0.0f32; 64];
        let _ = group.write_to(&mut buffer).unwrap();
        assert_eq!(&buffer[0..3], &[1.0, 2.0, 3.0]);
        assert_eq!(buffer[3], 0.0);
        assert_eq!(&buffer[4..7], &[4.0, 5.0, 6.0]);
        assert_eq!(buffer[7], 0.0);
        assert_eq!(&buffer[8..11], &[7.0, 8.0, 9.0]);
        assert_eq!(buffer[11], 0.0);

        // mat4: 16 contiguous floats.
        let mut mat = Matrix4::new();
        for (i, element) in mat.elements.iter_mut().enumerate() {
            *element = i as f32;
        }
        let mut group = UniformsGroup::new("mat4");
        group.add_uniform(Uniform::mat4("m", mat));
        let mut buffer = [0.0f32; 64];
        let _ = group.write_to(&mut buffer).unwrap();
        assert_eq!(&buffer[0..16], &mat.elements);

        // int / uint are bit-reinterpreted, bool becomes 1.0 / 0.0.
        let mut group = UniformsGroup::new("scalars");
        let _ = group.add_uniform(Uniform::int("i", -1));
        let _ = group.add_uniform(Uniform::uint("u", 0x3f80_0000));
        let _ = group.add_uniform(Uniform::boolean("b", true));
        let mut buffer = [0.0f32; 64];
        let _ = group.write_to(&mut buffer).unwrap();
        // -1i32 reinterpreted as f32 bits is NaN, so compare the raw bits.
        assert_eq!(buffer[0].to_bits(), 0xffff_ffff);
        assert_eq!(buffer[1], 1.0); // 0x3f800000 == 1.0f32
        assert_eq!(buffer[2], 1.0);

        // Empty group writes nothing.
        let empty = UniformsGroup::new("empty");
        let mut buffer = [0.0f32; 64];
        assert_eq!(empty.write_to(&mut buffer).unwrap(), 0);
    }

    #[test]
    fn uniforms_group_write_to_errors() {
        let mut group = UniformsGroup::new("object");
        group.add_uniform(Uniform::vec3(
            "position",
            Vector3::new(1.0, 2.0, 3.0),
        ));

        // Buffer too small.
        let mut small = [0.0f32; 8];
        let err = group.write_to(&mut small).unwrap_err();
        assert_eq!(
            err,
            UniformsGroupError::BufferTooSmall {
                required: 64,
                available: 8
            }
        );

        // Texture uniforms cannot be packed.
        let mut group = UniformsGroup::new("textured");
        group.add_uniform(Uniform::texture("map", Some(texture_handle(1))));
        let mut buffer = [0.0f32; 64];
        let err = group.write_to(&mut buffer).unwrap_err();
        assert_eq!(
            err,
            UniformsGroupError::UnsupportedUniform("map".to_owned())
        );
    }

    #[test]
    fn uniforms_group_add_remove_find() {
        let mut group = UniformsGroup::new("group");
        group
            .add_uniform(Uniform::float("a", 1.0))
            .add_uniform(Uniform::float("b", 2.0));

        assert_eq!(group.len(), 2);
        assert_eq!(group.find_uniform("a").unwrap().get_value(), &UniformValue::Float(1.0));
        assert!(group.find_uniform("missing").is_none());
        assert_eq!(group.get_uniform(1).unwrap().name, "b");
        assert!(group.get_uniform(2).is_none());

        *group.find_uniform_mut("b").unwrap() = Uniform::float("b", 3.0);
        assert_eq!(
            group.find_uniform("b").unwrap().get_value(),
            &UniformValue::Float(3.0)
        );

        assert_eq!(group.remove_uniform(0).unwrap().name, "a");
        assert_eq!(group.len(), 1);
        assert_eq!(group.remove_uniform(5), None);

        // Clone is independent.
        let cloned = group.clone();
        assert_eq!(cloned.name, "group");
        assert_eq!(cloned.len(), 1);
    }

    #[test]
    fn shader_default_shaders_are_wgsl() {
        // The defaults are WGSL translations of upstream default_vertex /
        // default_fragment, not GLSL.
        assert!(DEFAULT_VERTEX_SHADER.contains("@vertex"));
        assert!(DEFAULT_VERTEX_SHADER.contains("vec4<f32>"));
        assert!(!DEFAULT_VERTEX_SHADER.contains("gl_Position"));
        assert!(DEFAULT_FRAGMENT_SHADER.contains("@fragment"));
        assert!(DEFAULT_FRAGMENT_SHADER.contains("1.0, 0.0, 0.0, 1.0"));
        assert!(!DEFAULT_FRAGMENT_SHADER.contains("gl_FragColor"));

        let material = ShaderMaterial::default();
        assert_eq!(material.vertex_shader(), DEFAULT_VERTEX_SHADER);
        assert_eq!(material.fragment_shader(), DEFAULT_FRAGMENT_SHADER);
    }
}
