//! `PLYLoader` — 1:1 Rust port of Three.js r188's
//! `examples/jsm/loaders/PLYLoader.js`.
//!
//! # Behaviour
//!
//! * ASCII, binary little-endian and binary big-endian PLY files.
//! * Full element / property / list header parsing, including `comment`,
//!   `obj_info`, `format` and property-name aliases (`char` / `int8`, ...).
//! * Vertex position / normal / uv / color detection with the upstream
//!   alternative names (`px`, `posx`, `nx`, `texture_u`, `diffuse_red`, ...).
//! * Face lists of 3 (triangle) and 4 (quad, split as `0,1,2` + `0,2,3`).
//! * Per-face `texcoord` and color lists, which trigger a non-indexed
//!   conversion.
//! * Custom property mapping via [`PlyLoader::set_custom_property_mapping`].
//! * Property name mapping via [`PlyLoader::set_property_name_mapping`].
//!
//! # Differences from upstream
//!
//! * The upstream `parse` accepts an `ArrayBuffer` or a string. This port
//!   accepts `&[u8]`; ASCII input is decoded as UTF-8.
//! * `float64` / `double` attributes are stored as `f32` (the engine has no
//!   `F64` attribute variant).
//! * The regex-based ASCII body extraction is replaced by an equivalent
//!   string scan (no `regex` dependency).
//!
//! # Errors
//!
//! [`PlyError`] is returned for I/O, UTF-8, header and body parse failures.

#![allow(clippy::cast_lossless, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_possible_truncation, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_precision_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_sign_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::default_trait_access, reason = "JS parity")]
#![allow(clippy::excessive_precision, reason = "1:1 JS numeric port")]
#![allow(clippy::float_cmp, reason = "1:1 JS numeric port")]
#![allow(clippy::imprecise_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::items_after_statements, reason = "JS parity")]
#![allow(clippy::manual_midpoint, reason = "JS parity: (min + max) * 0.5")]
#![allow(clippy::missing_const_for_fn, reason = "JS parity")]
#![allow(clippy::module_name_repetitions, reason = "Three.js-shaped names")]
#![allow(clippy::multiple_inherent_impl, reason = "JS parity")]
#![allow(clippy::op_ref, reason = "JS parity")]
#![allow(clippy::similar_names, reason = "JS parity")]
#![allow(clippy::suboptimal_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::trivially_copy_pass_by_ref, reason = "JS parity")]
#![allow(clippy::too_many_lines, reason = "1:1 port of long JS functions")]
#![allow(clippy::type_complexity, reason = "1:1 JS data model")]
#![allow(clippy::unreadable_literal, reason = "1:1 JS numeric port")]

use std::collections::HashMap;
use std::future::Future;

use thiserror::Error;
use three_geometries::{Attribute, BufferAttribute, BufferGeometry, IndexArray};
use three_math::{Color, ColorSpace};

use crate::loader::Loader;

/// Errors produced by the PLY loader.
#[derive(Debug, Error)]
pub enum PlyError {
    /// An I/O error while reading a file.
    #[error("PLY I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A syntax or semantic error in the file.
    #[error("PLY parse error: {0}")]
    Parse(String),
    /// The input ended before the expected data was read.
    #[error("PLY unexpected end of input")]
    UnexpectedEof,
    /// A feature required by the file is not supported.
    #[error("PLY unsupported feature: {0}")]
    Unsupported(String),
}

/// A PLY scalar type (upstream property type names).
///
/// The enum keeps every upstream alias (`char` / `int8`, `short` / `int16`,
/// ...) so the original header spelling can be round-tripped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlyType {
    /// `char` (8-bit signed).
    Char,
    /// `uchar` (8-bit unsigned).
    UChar,
    /// `short` (16-bit signed).
    Short,
    /// `ushort` (16-bit unsigned).
    UShort,
    /// `int` (32-bit signed).
    Int,
    /// `uint` (32-bit unsigned).
    UInt,
    /// `float` (32-bit floating point).
    #[default]
    Float,
    /// `double` (64-bit floating point).
    Double,
    /// `int8` (alias of [`PlyType::Char`]).
    Int8,
    /// `uint8` (alias of [`PlyType::UChar`]).
    Uint8,
    /// `int16` (alias of [`PlyType::Short`]).
    Int16,
    /// `uint16` (alias of [`PlyType::UShort`]).
    Uint16,
    /// `int32` (alias of [`PlyType::Int`]).
    Int32,
    /// `uint32` (alias of [`PlyType::UInt`]).
    Uint32,
    /// `float32` (alias of [`PlyType::Float`]).
    Float32,
    /// `float64` (alias of [`PlyType::Double`]).
    Float64,
}

impl PlyType {
    /// Returns the byte size of one scalar of this type.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::Char | Self::UChar | Self::Int8 | Self::Uint8 => 1,
            Self::Short | Self::UShort | Self::Int16 | Self::Uint16 => 2,
            Self::Int | Self::UInt | Self::Float | Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Double | Self::Float64 => 8,
        }
    }

    /// Returns `true` for floating point types.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Float | Self::Double | Self::Float32 | Self::Float64
        )
    }

    /// Returns `true` for integer types.
    #[must_use]
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// Parses an upstream PLY type name.
    #[must_use]
    #[allow(
        clippy::should_implement_trait,
        reason = "upstream PLY type name parser"
    )]
    pub fn from_str(text: &str) -> Option<Self> {
        Some(match text {
            "char" => Self::Char,
            "uchar" => Self::UChar,
            "short" => Self::Short,
            "ushort" => Self::UShort,
            "int" => Self::Int,
            "uint" => Self::UInt,
            "float" => Self::Float,
            "double" => Self::Double,
            "int8" => Self::Int8,
            "uint8" => Self::Uint8,
            "int16" => Self::Int16,
            "uint16" => Self::Uint16,
            "int32" => Self::Int32,
            "uint32" => Self::Uint32,
            "float32" => Self::Float32,
            "float64" => Self::Float64,
            _ => return None,
        })
    }
}

/// A PLY property kind: a scalar or a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlyPropertyKind {
    /// A scalar property.
    Scalar(PlyType),
    /// A list property with a count type and an item type.
    List {
        /// The type of the list count.
        count_type: PlyType,
        /// The type of the list items.
        item_type: PlyType,
    },
}

/// A PLY element property.
#[derive(Clone, Debug, PartialEq)]
pub struct PlyProperty {
    /// The property name (after property-name mapping).
    pub name: String,
    /// The property kind.
    pub kind: PlyPropertyKind,
}

/// A PLY element header entry.
#[derive(Clone, Debug, PartialEq)]
pub struct PlyElement {
    /// The element name (`vertex`, `face`, ...).
    pub name: String,
    /// The number of instances of this element.
    pub count: u32,
    /// The element properties, in header order.
    pub properties: Vec<PlyProperty>,
}

/// A parsed PLY header.
#[derive(Clone, Debug, Default)]
pub struct PlyHeader {
    /// `comment` lines, in file order.
    pub comments: Vec<String>,
    /// The declared elements, in file order.
    pub elements: Vec<PlyElement>,
    /// The `format` line value (`ascii`, `binary_little_endian`, ...).
    pub format: Option<String>,
    /// The `format` version (`1.0`).
    pub version: Option<String>,
    /// The `obj_info` line value.
    pub obj_info: String,
    /// The byte offset of the body (after `end_header`).
    pub header_length: usize,
}

/// A parsed PLY document.
#[derive(Clone, Debug)]
pub struct PlyDocument {
    /// The parsed geometry.
    pub geometry: BufferGeometry,
    /// The parsed header.
    pub header: PlyHeader,
}

/// A scalar or list value of a PLY element instance.
#[derive(Clone, Debug, PartialEq)]
pub enum PlyValue {
    /// A scalar value.
    Scalar(f64),
    /// A list value.
    List(Vec<f64>),
}

/// The element instance map (`property name -> value`).
pub type PlyElementData = HashMap<String, PlyValue>;

/// A loader for the PLY format (ASCII and binary little/big endian).
///
/// 1:1 Rust port of `examples/jsm/loaders/PLYLoader.js`.
///
/// ```
/// use three_loaders::PlyLoader;
///
/// let loader = PlyLoader::new();
/// let text = concat!(
///     "ply\n",
///     "format ascii 1.0\n",
///     "element vertex 3\n",
///     "property float x\n",
///     "property float y\n",
///     "property float z\n",
///     "element face 1\n",
///     "property list uchar int vertex_indices\n",
///     "end_header\n",
///     "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
/// );
/// let document = loader.parse(text.as_bytes()).unwrap();
/// assert_eq!(document.geometry.vertex_count(), 3);
/// ```
#[derive(Clone, Debug, Default)]
pub struct PlyLoader {
    /// Property name mapping (upstream `propertyNameMapping`).
    pub property_name_mapping: HashMap<String, String>,
    /// Custom property mapping (upstream `customPropertyMapping`).
    pub custom_property_mapping: HashMap<String, Vec<String>>,
}

impl PlyLoader {
    /// Creates a new PLY loader.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a property name mapping (upstream `setPropertyNameMapping`).
    ///
    /// For example, map `diffuse_red` to `red`.
    #[must_use]
    pub fn set_property_name_mapping(&mut self, mapping: HashMap<String, String>) -> &mut Self {
        self.property_name_mapping = mapping;
        self
    }

    /// Sets a custom property mapping (upstream `setCustomPropertyNameMapping`).
    ///
    /// For example, map the attribute `customAttribute` to the element
    /// properties `["custom_property_a", "custom_property_b"]`.
    #[must_use]
    pub fn set_custom_property_mapping(
        &mut self,
        mapping: HashMap<String, Vec<String>>,
    ) -> &mut Self {
        self.custom_property_mapping = mapping;
        self
    }

    /// Parses PLY `data` into a [`PlyDocument`].
    ///
    /// # Errors
    ///
    /// Returns [`PlyError::Parse`] for malformed headers or bodies and
    /// [`PlyError::UnexpectedEof`] for truncated binary input.
    pub fn parse(&self, data: &[u8]) -> Result<PlyDocument, PlyError> {
        let (header_text, header_length) = extract_header_text(data);
        let header = parse_header(&header_text, header_length, &self.property_name_mapping)?;
        let geometry = if header.format.as_deref() == Some("ascii") {
            let text = String::from_utf8_lossy(data);
            parse_ascii(&text, &header, &self.custom_property_mapping)?
        } else {
            parse_binary(data, &header, &self.custom_property_mapping)?
        };
        Ok(PlyDocument { geometry, header })
    }

    /// Loads and parses a PLY file from `url`.
    ///
    /// # Errors
    ///
    /// Returns [`PlyError::Io`] when the file cannot be read, plus every error
    /// from [`PlyLoader::parse`].
    pub fn load(&self, url: &str) -> Result<PlyDocument, PlyError> {
        let data = crate::loader::read_url_bytes(url)?;
        self.parse(&data)
    }

    /// Asynchronously loads and parses a PLY file from `url`.
    ///
    /// # Errors
    ///
    /// Same as [`PlyLoader::load`].
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<PlyDocument, PlyError>> {
        std::future::ready(self.load(url))
    }
}

impl Loader<PlyDocument> for PlyLoader {
    /// The error type returned by every method.
    type Error = PlyError;

    /// Constructs a new PLY loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses a PLY file from `url`.
    fn load(&self, url: &str) -> Result<PlyDocument, Self::Error> {
        PlyLoader::load(self, url)
    }

    /// Asynchronously loads and parses a PLY file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<PlyDocument, Self::Error>> {
        PlyLoader::load_async(self, url)
    }

    /// Parses PLY `data` (ASCII or binary).
    fn parse(&self, data: &[u8]) -> Result<PlyDocument, Self::Error> {
        PlyLoader::parse(self, data)
    }
}

/// Extracts the PLY header text and its byte length (upstream `extractHeaderText`).
fn extract_header_text(bytes: &[u8]) -> (String, usize) {
    let mut i = 0_usize;
    let mut cont = true;
    let mut line = String::new();
    let mut lines: Vec<String> = Vec::new();
    let has_cr_nl = bytes.starts_with(b"ply\r\n");

    while cont && i < bytes.len() {
        let c = bytes[i];
        i += 1;
        if c != b'\n' && c != b'\r' {
            line.push(c as char);
        } else {
            if line == "end_header" {
                cont = false;
            }
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
            }
        }
    }

    // ASCII sections using \r\n as line endings: the loop consumed the \r of
    // the final "end_header\r\n", so skip the trailing \n.
    if has_cr_nl {
        i += 1;
    }

    let header_text = format!("{}\r", lines.join("\r"));
    (header_text, i)
}

/// Parses the PLY header text (upstream `parseHeader`).
fn parse_header(
    header_text: &str,
    header_length: usize,
    property_name_mapping: &HashMap<String, String>,
) -> Result<PlyHeader, PlyError> {
    let mut header = PlyHeader {
        header_length,
        ..Default::default()
    };
    let mut current_element: Option<PlyElement> = None;

    for raw_line in header_text.split(['\r', '\n']) {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut values = line.split_whitespace();
        let line_type = values.next().unwrap_or("");
        let rest: Vec<&str> = values.collect();
        let line_joined = rest.join(" ");

        match line_type {
            "format" => {
                header.format = rest.first().map(|value| (*value).to_string());
                header.version = rest.get(1).map(|value| (*value).to_string());
            }
            "comment" => header.comments.push(line_joined),
            "element" => {
                if let Some(element) = current_element.take() {
                    header.elements.push(element);
                }
                let name = rest
                    .first()
                    .ok_or_else(|| PlyError::Parse("element is missing a name".to_string()))?;
                let count = rest
                    .get(1)
                    .ok_or_else(|| PlyError::Parse("element is missing a count".to_string()))?;
                let count = parse_int_prefix(count);
                if count.is_nan() || count < 0.0 {
                    return Err(PlyError::Parse(format!("invalid element count '{count}'")));
                }
                current_element = Some(PlyElement {
                    name: (*name).to_string(),
                    count: count as u32,
                    properties: Vec::new(),
                });
            }
            "property" => {
                let element = current_element
                    .as_mut()
                    .ok_or_else(|| PlyError::Parse("property outside of an element".to_string()))?;
                let property = make_ply_element_property(&rest, property_name_mapping)?;
                element.properties.push(property);
            }
            "obj_info" => header.obj_info = line_joined,
            _ => {
                log::debug!("PLY: unhandled header line type '{line_type}'");
            }
        }
    }

    if let Some(element) = current_element {
        header.elements.push(element);
    }
    Ok(header)
}

/// Builds one [`PlyProperty`] from the tokens of a `property` line.
fn make_ply_element_property(
    values: &[&str],
    property_name_mapping: &HashMap<String, String>,
) -> Result<PlyProperty, PlyError> {
    let (name, kind) = if values.first() == Some(&"list") {
        let count_type = PlyType::from_str(values.get(1).copied().unwrap_or(""))
            .ok_or_else(|| PlyError::Parse("invalid list count type".to_string()))?;
        let item_type = PlyType::from_str(values.get(2).copied().unwrap_or(""))
            .ok_or_else(|| PlyError::Parse("invalid list item type".to_string()))?;
        let name = values.get(3).copied().unwrap_or("");
        (
            name,
            PlyPropertyKind::List {
                count_type,
                item_type,
            },
        )
    } else {
        let ty = PlyType::from_str(values.first().copied().unwrap_or(""))
            .ok_or_else(|| PlyError::Parse("invalid property type".to_string()))?;
        let name = values.get(1).copied().unwrap_or("");
        (name, PlyPropertyKind::Scalar(ty))
    };
    let name = property_name_mapping
        .get(name)
        .cloned()
        .unwrap_or_else(|| name.to_string());
    Ok(PlyProperty { name, kind })
}

/// Extracts the ASCII body after `end_header` (upstream `patternBody`).
fn extract_ascii_body(text: &str) -> &str {
    let Some(position) = text.find("end_header") else {
        return "";
    };
    let rest = &text[position + "end_header".len()..];
    if rest.is_empty() || !rest.starts_with(char::is_whitespace) {
        return "";
    }
    rest.trim()
}

/// A whitespace token stream (upstream `ArrayStream`).
struct ArrayStream<'a> {
    tokens: &'a [&'a str],
    i: usize,
}

impl<'a> ArrayStream<'a> {
    /// Returns `true` when the stream is exhausted.
    fn empty(&self) -> bool {
        self.i >= self.tokens.len()
    }

    /// Returns the next token, if any.
    fn next(&mut self) -> Option<&'a str> {
        let token = self.tokens.get(self.i).copied();
        self.i += 1;
        token
    }
}

/// Parses one ASCII element instance (upstream `parseASCIIElement`).
fn parse_ascii_element(
    properties: &[PlyProperty],
    stream: &mut ArrayStream<'_>,
) -> Option<PlyElementData> {
    let mut element = PlyElementData::new();
    for property in properties {
        if stream.empty() {
            return None;
        }
        match &property.kind {
            PlyPropertyKind::List {
                count_type,
                item_type,
            } => {
                let count = parse_ascii_number(stream.next()?, *count_type);
                let count = if count.is_nan() || count < 0.0 {
                    0
                } else {
                    count as usize
                };
                // Clamp preallocation to the tokens actually left; a malformed
                // count must not reserve hundreds of MB before hitting EOF.
                let remaining = stream.tokens.len().saturating_sub(stream.i);
                let mut list = Vec::with_capacity(count.min(remaining));
                for _ in 0..count {
                    if stream.empty() {
                        return None;
                    }
                    list.push(parse_ascii_number(stream.next()?, *item_type));
                }
                element.insert(property.name.clone(), PlyValue::List(list));
            }
            PlyPropertyKind::Scalar(ty) => {
                let value = parse_ascii_number(stream.next()?, *ty);
                element.insert(property.name.clone(), PlyValue::Scalar(value));
            }
        }
    }
    Some(element)
}

/// Parses one ASCII number according to `ty` (upstream `parseASCIINumber`).
fn parse_ascii_number(text: &str, ty: PlyType) -> f64 {
    if ty.is_float() {
        parse_float_prefix(text)
    } else {
        parse_int_prefix(text)
    }
}

/// The attribute descriptor of one element (upstream `getAttributeDescriptor`).
#[derive(Clone, Debug, Default, PartialEq)]
struct PropertyDescriptor {
    names: Vec<String>,
    ty: PlyType,
    usage: bool,
}

/// A custom attribute descriptor.
#[derive(Clone, Debug, Default, PartialEq)]
struct CustomDescriptor {
    ty: PlyType,
    usage: bool,
}

/// The full attribute descriptor of one element.
#[derive(Clone, Debug, Default, PartialEq)]
struct AttributeDescriptor {
    position: PropertyDescriptor,
    normal: PropertyDescriptor,
    uv: PropertyDescriptor,
    texcoord: PropertyDescriptor,
    color: PropertyDescriptor,
    custom: HashMap<String, CustomDescriptor>,
}

/// Returns the scalar (or list item) type of a property.
fn property_type(property: &PlyProperty) -> PlyType {
    match &property.kind {
        PlyPropertyKind::Scalar(ty) => *ty,
        PlyPropertyKind::List { item_type, .. } => *item_type,
    }
}

/// Finds the first property whose name is in `names`.
fn find_property<'a>(properties: &'a [PlyProperty], names: &[&str]) -> Option<&'a PlyProperty> {
    names
        .iter()
        .find_map(|name| properties.iter().find(|property| property.name == *name))
}

/// Builds the attribute descriptor of an element.
fn get_attribute_descriptor(
    properties: &[PlyProperty],
    custom_property_mapping: &HashMap<String, Vec<String>>,
) -> AttributeDescriptor {
    let x = find_property(properties, &["x", "px", "posx"]);
    let y = find_property(properties, &["y", "py", "posy"]);
    let z = find_property(properties, &["z", "pz", "posz"]);
    let nx = find_property(properties, &["nx", "normalx"]);
    let ny = find_property(properties, &["ny", "normaly"]);
    let nz = find_property(properties, &["nz", "normalz"]);
    let s = find_property(properties, &["s", "u", "texture_u", "tx"]);
    let t = find_property(properties, &["t", "v", "texture_v", "ty"]);
    let r = find_property(properties, &["red", "diffuse_red", "r", "diffuse_r"]);
    let g = find_property(properties, &["green", "diffuse_green", "g", "diffuse_g"]);
    let b = find_property(properties, &["blue", "diffuse_blue", "b", "diffuse_b"]);
    let texcoord = find_property(properties, &["texcoord"]);

    let mut custom = HashMap::new();
    for (custom_attr, prop_names) in custom_property_mapping {
        let matched: Vec<Option<&PlyProperty>> = prop_names
            .iter()
            .map(|name| properties.iter().find(|property| property.name == *name))
            .collect();
        let types: Vec<PlyType> = matched
            .iter()
            .flatten()
            .map(|property| property_type(property))
            .collect();
        let uniform = !types.is_empty() && types.windows(2).all(|window| window[0] == window[1]);
        let usage = matched.iter().all(Option::is_some);
        custom.insert(
            custom_attr.clone(),
            CustomDescriptor {
                ty: if uniform { types[0] } else { PlyType::Float },
                usage,
            },
        );
    }

    AttributeDescriptor {
        position: PropertyDescriptor {
            names: vec![
                x.map_or("x", |property| property.name.as_str()),
                y.map_or("y", |property| property.name.as_str()),
                z.map_or("z", |property| property.name.as_str()),
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            ty: x.map_or(PlyType::Float, property_type),
            usage: x.is_some() && y.is_some() && z.is_some(),
        },
        normal: PropertyDescriptor {
            names: vec![
                nx.map_or("nx", |property| property.name.as_str()),
                ny.map_or("ny", |property| property.name.as_str()),
                nz.map_or("nz", |property| property.name.as_str()),
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            ty: nx.map_or(PlyType::Float, property_type),
            usage: nx.is_some() && ny.is_some() && nz.is_some(),
        },
        uv: PropertyDescriptor {
            names: vec![
                s.map_or("s", |property| property.name.as_str()),
                t.map_or("t", |property| property.name.as_str()),
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            ty: s.map_or(PlyType::Float, property_type),
            usage: s.is_some() && t.is_some(),
        },
        texcoord: PropertyDescriptor {
            names: Vec::new(),
            ty: texcoord.map_or(PlyType::Float, property_type),
            usage: texcoord.is_some(),
        },
        color: PropertyDescriptor {
            names: vec![
                r.map_or("red", |property| property.name.as_str()),
                g.map_or("green", |property| property.name.as_str()),
                b.map_or("blue", |property| property.name.as_str()),
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            ty: r.map_or(PlyType::UChar, property_type),
            usage: r.is_some() && g.is_some() && b.is_some(),
        },
        custom,
    }
}

/// The accumulator for one PLY file (upstream `createBuffer`).
#[derive(Clone, Debug, Default)]
struct PlyBuffer {
    indices: Vec<u32>,
    vertices: Vec<f64>,
    normals: Vec<f64>,
    uvs: Vec<f64>,
    face_vertex_uvs: Vec<f64>,
    colors: Vec<f64>,
    face_vertex_colors: Vec<f64>,
    descriptors: HashMap<String, AttributeDescriptor>,
    custom: HashMap<String, Vec<f64>>,
    custom_property_mapping: HashMap<String, Vec<String>>,
}

impl PlyBuffer {
    /// Creates an empty buffer with one vector per custom attribute.
    fn new(custom_property_mapping: &HashMap<String, Vec<String>>) -> Self {
        let custom = custom_property_mapping
            .keys()
            .map(|key| (key.clone(), Vec::new()))
            .collect();
        Self {
            indices: Vec::new(),
            vertices: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            face_vertex_uvs: Vec::new(),
            colors: Vec::new(),
            face_vertex_colors: Vec::new(),
            descriptors: HashMap::new(),
            custom,
            custom_property_mapping: custom_property_mapping.clone(),
        }
    }
}

/// Returns the scalar property `name` of `element`.
fn scalar(element: &PlyElementData, name: &str) -> Result<f64, PlyError> {
    match element.get(name) {
        Some(PlyValue::Scalar(value)) => Ok(*value),
        Some(PlyValue::List(_)) => Err(PlyError::Parse(format!(
            "expected scalar property '{name}'"
        ))),
        None => Err(PlyError::Parse(format!("missing property '{name}'"))),
    }
}

/// Returns the color scale for `ty` (upstream `getColorScale`).
fn get_color_scale(ty: PlyType) -> f64 {
    match ty {
        PlyType::UChar | PlyType::Uint8 => 1.0 / 255.0,
        PlyType::UShort | PlyType::Uint16 => 1.0 / 65535.0,
        PlyType::Float | PlyType::Float32 | PlyType::Double | PlyType::Float64 => 1.0,
        _ => 1.0 / 255.0,
    }
}

/// JavaScript `Math.round` (rounds half toward +Infinity).
fn js_round(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// Handles one element instance (upstream `handleElement`).
fn handle_element(
    buffer: &mut PlyBuffer,
    element_name: &str,
    element: &PlyElementData,
    descriptor: &AttributeDescriptor,
) -> Result<(), PlyError> {
    if element_name == "vertex" {
        let position = &descriptor.position;
        if position.usage {
            buffer.vertices.push(scalar(element, &position.names[0])?);
            buffer.vertices.push(scalar(element, &position.names[1])?);
            buffer.vertices.push(scalar(element, &position.names[2])?);
        }

        let normal = &descriptor.normal;
        if normal.usage {
            buffer.normals.push(scalar(element, &normal.names[0])?);
            buffer.normals.push(scalar(element, &normal.names[1])?);
            buffer.normals.push(scalar(element, &normal.names[2])?);
        }

        let uv = &descriptor.uv;
        if uv.usage {
            buffer.uvs.push(scalar(element, &uv.names[0])?);
            buffer.uvs.push(scalar(element, &uv.names[1])?);
        }

        let color = &descriptor.color;
        if color.usage {
            let scale = get_color_scale(color.ty);
            let is_float = color.ty.is_float();
            let mut converted = Color::new();
            converted.set_rgb_in(
                (scalar(element, &color.names[0])? * scale) as f32,
                (scalar(element, &color.names[1])? * scale) as f32,
                (scalar(element, &color.names[2])? * scale) as f32,
                ColorSpace::Srgb,
            );
            let inv_scale = 1.0 / scale;
            buffer.colors.push(if is_float {
                converted.r as f64
            } else {
                js_round(converted.r as f64 * inv_scale)
            });
            buffer.colors.push(if is_float {
                converted.g as f64
            } else {
                js_round(converted.g as f64 * inv_scale)
            });
            buffer.colors.push(if is_float {
                converted.b as f64
            } else {
                js_round(converted.b as f64 * inv_scale)
            });
        }

        for (custom_attr, prop_names) in &buffer.custom_property_mapping {
            for element_property in prop_names {
                let value = scalar(element, element_property)?;
                if let Some(values) = buffer.custom.get_mut(custom_attr) {
                    values.push(value);
                }
            }
        }
    } else if element_name == "face" {
        let vertex_indices = match element
            .get("vertex_indices")
            .or_else(|| element.get("vertex_index"))
        {
            Some(PlyValue::List(values)) => values,
            Some(PlyValue::Scalar(_)) => {
                return Err(PlyError::Parse(
                    "face vertex_indices must be a list".to_string(),
                ));
            }
            None => {
                return Err(PlyError::Parse(
                    "face is missing vertex_indices".to_string(),
                ));
            }
        };
        let texcoord = match element.get("texcoord") {
            Some(PlyValue::List(values)) => Some(values.as_slice()),
            Some(PlyValue::Scalar(_)) => {
                return Err(PlyError::Parse("face texcoord must be a list".to_string()));
            }
            None => None,
        };

        if vertex_indices.len() == 3 {
            buffer.indices.push(vertex_indices[0] as u32);
            buffer.indices.push(vertex_indices[1] as u32);
            buffer.indices.push(vertex_indices[2] as u32);

            if let Some(texcoord) = texcoord {
                if texcoord.len() == 6 {
                    buffer.face_vertex_uvs.push(texcoord[0]);
                    buffer.face_vertex_uvs.push(texcoord[1]);
                    buffer.face_vertex_uvs.push(texcoord[2]);
                    buffer.face_vertex_uvs.push(texcoord[3]);
                    buffer.face_vertex_uvs.push(texcoord[4]);
                    buffer.face_vertex_uvs.push(texcoord[5]);
                }
            }
        } else if vertex_indices.len() == 4 {
            // According to the spec, quads are split along a specific rule:
            // 4 0 1 2 3 results in 0,1,2 and 0,2,3.
            buffer.indices.push(vertex_indices[0] as u32);
            buffer.indices.push(vertex_indices[1] as u32);
            buffer.indices.push(vertex_indices[2] as u32);
            buffer.indices.push(vertex_indices[0] as u32);
            buffer.indices.push(vertex_indices[2] as u32);
            buffer.indices.push(vertex_indices[3] as u32);

            if let Some(texcoord) = texcoord {
                if texcoord.len() == 8 {
                    buffer.face_vertex_uvs.push(texcoord[0]);
                    buffer.face_vertex_uvs.push(texcoord[1]);
                    buffer.face_vertex_uvs.push(texcoord[2]);
                    buffer.face_vertex_uvs.push(texcoord[3]);
                    buffer.face_vertex_uvs.push(texcoord[4]);
                    buffer.face_vertex_uvs.push(texcoord[5]);
                    buffer.face_vertex_uvs.push(texcoord[0]);
                    buffer.face_vertex_uvs.push(texcoord[1]);
                    buffer.face_vertex_uvs.push(texcoord[4]);
                    buffer.face_vertex_uvs.push(texcoord[5]);
                    buffer.face_vertex_uvs.push(texcoord[6]);
                    buffer.face_vertex_uvs.push(texcoord[7]);
                }
            }
        }

        let color = &descriptor.color;
        if color.usage {
            let scale = get_color_scale(color.ty);
            let is_float = color.ty.is_float();
            let mut converted = Color::new();
            converted.set_rgb_in(
                (scalar(element, &color.names[0])? * scale) as f32,
                (scalar(element, &color.names[1])? * scale) as f32,
                (scalar(element, &color.names[2])? * scale) as f32,
                ColorSpace::Srgb,
            );
            let inv_scale = 1.0 / scale;
            let r = if is_float {
                converted.r as f64
            } else {
                js_round(converted.r as f64 * inv_scale)
            };
            let g = if is_float {
                converted.g as f64
            } else {
                js_round(converted.g as f64 * inv_scale)
            };
            let b = if is_float {
                converted.b as f64
            } else {
                js_round(converted.b as f64 * inv_scale)
            };
            for _ in 0..3 {
                buffer.face_vertex_colors.push(r);
                buffer.face_vertex_colors.push(g);
                buffer.face_vertex_colors.push(b);
            }
            if vertex_indices.len() == 4 {
                for _ in 0..3 {
                    buffer.face_vertex_colors.push(r);
                    buffer.face_vertex_colors.push(g);
                    buffer.face_vertex_colors.push(b);
                }
            }
        }
    }
    Ok(())
}

/// Converts `values` into the attribute variant for `ty`.
fn build_attribute(ty: PlyType, values: &[f64], item_size: u32, normalized: bool) -> Attribute {
    match ty {
        PlyType::Char | PlyType::Int8 => Attribute::I8(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_i8(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::UChar | PlyType::Uint8 => Attribute::U8(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_u8(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::Short | PlyType::Int16 => Attribute::I16(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_i16(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::UShort | PlyType::Uint16 => Attribute::U16(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_u16(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::Int | PlyType::Int32 => Attribute::I32(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_i32(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::UInt | PlyType::Uint32 => Attribute::U32(BufferAttribute::with_normalized(
            values.iter().map(|value| js_to_u32(*value)).collect(),
            item_size,
            normalized,
        )),
        PlyType::Float | PlyType::Float32 | PlyType::Double | PlyType::Float64 => {
            Attribute::F32(BufferAttribute::with_normalized(
                values.iter().map(|value| *value as f32).collect(),
                item_size,
                normalized,
            ))
        }
    }
}

/// ECMAScript `ToUintN`.
fn js_to_uint(value: f64, bits: u32) -> f64 {
    if value.is_nan() || value == 0.0 || value.is_infinite() {
        return 0.0;
    }
    let value = value.trunc();
    let modulo = 2f64.powi(bits as i32);
    let value = value % modulo;
    if value < 0.0 { value + modulo } else { value }
}

/// ECMAScript `ToInt8`.
fn js_to_i8(value: f64) -> i8 {
    js_to_uint(value, 8) as u8 as i8
}

/// ECMAScript `ToUint8`.
fn js_to_u8(value: f64) -> u8 {
    js_to_uint(value, 8) as u8
}

/// ECMAScript `ToInt16`.
fn js_to_i16(value: f64) -> i16 {
    js_to_uint(value, 16) as u16 as i16
}

/// ECMAScript `ToUint16`.
fn js_to_u16(value: f64) -> u16 {
    js_to_uint(value, 16) as u16
}

/// ECMAScript `ToInt32`.
fn js_to_i32(value: f64) -> i32 {
    js_to_uint(value, 32) as u32 as i32
}

/// ECMAScript `ToUint32`.
fn js_to_u32(value: f64) -> u32 {
    js_to_uint(value, 32) as u32
}

/// Builds the final geometry (upstream `postProcess`).
fn post_process(buffer: PlyBuffer) -> BufferGeometry {
    let mut geometry = BufferGeometry::new();
    let vertex_descriptor = buffer.descriptors.get("vertex");

    if !buffer.indices.is_empty() {
        geometry.set_index(IndexArray::from_slice(&buffer.indices));
    }

    let position_type =
        vertex_descriptor.map_or(PlyType::Float, |descriptor| descriptor.position.ty);
    geometry.set_attribute(
        "position",
        build_attribute(position_type, &buffer.vertices, 3, false),
    );

    if !buffer.normals.is_empty() {
        let normal_type =
            vertex_descriptor.map_or(PlyType::Float, |descriptor| descriptor.normal.ty);
        geometry.set_attribute(
            "normal",
            build_attribute(normal_type, &buffer.normals, 3, false),
        );
    }

    if !buffer.uvs.is_empty() {
        let uv_type = vertex_descriptor.map_or(PlyType::Float, |descriptor| descriptor.uv.ty);
        geometry.set_attribute("uv", build_attribute(uv_type, &buffer.uvs, 2, false));
    }

    if !buffer.colors.is_empty() {
        let color_type = vertex_descriptor.map_or(PlyType::UChar, |descriptor| descriptor.color.ty);
        let normalized = !color_type.is_float();
        geometry.set_attribute(
            "color",
            build_attribute(color_type, &buffer.colors, 3, normalized),
        );
    }

    for (custom_attr, prop_names) in &buffer.custom_property_mapping {
        let values = buffer
            .custom
            .get(custom_attr)
            .map_or(&[][..], Vec::as_slice);
        if !values.is_empty() {
            let ty = vertex_descriptor
                .and_then(|descriptor| descriptor.custom.get(custom_attr))
                .map_or(PlyType::Float, |custom| custom.ty);
            geometry.set_attribute(
                custom_attr,
                build_attribute(ty, values, prop_names.len() as u32, false),
            );
        }
    }

    if !buffer.face_vertex_uvs.is_empty() || !buffer.face_vertex_colors.is_empty() {
        geometry = geometry.to_non_indexed();

        if !buffer.face_vertex_uvs.is_empty() {
            let texcoord_type = buffer
                .descriptors
                .get("face")
                .map_or(PlyType::Float, |descriptor| descriptor.texcoord.ty);
            geometry.set_attribute(
                "uv",
                build_attribute(texcoord_type, &buffer.face_vertex_uvs, 2, false),
            );
        }

        if !buffer.face_vertex_colors.is_empty() {
            let color_type = buffer
                .descriptors
                .get("face")
                .map_or(PlyType::UChar, |descriptor| descriptor.color.ty);
            let normalized = !color_type.is_float();
            geometry.set_attribute(
                "color",
                build_attribute(color_type, &buffer.face_vertex_colors, 3, normalized),
            );
        }
    }

    geometry.compute_bounding_sphere();
    geometry
}

/// Parses an ASCII PLY body (upstream `parseASCII`).
fn parse_ascii(
    text: &str,
    header: &PlyHeader,
    custom_property_mapping: &HashMap<String, Vec<String>>,
) -> Result<BufferGeometry, PlyError> {
    let mut buffer = PlyBuffer::new(custom_property_mapping);
    let body = extract_ascii_body(text);
    let tokens: Vec<&str> = body.split_whitespace().collect();
    let mut stream = ArrayStream {
        tokens: &tokens,
        i: 0,
    };

    'outer: for element_desc in &header.elements {
        let descriptor =
            get_attribute_descriptor(&element_desc.properties, custom_property_mapping);
        buffer
            .descriptors
            .insert(element_desc.name.clone(), descriptor.clone());
        for _ in 0..element_desc.count {
            let element = match parse_ascii_element(&element_desc.properties, &mut stream) {
                Some(element) => element,
                None => break 'outer,
            };
            handle_element(&mut buffer, &element_desc.name, &element, &descriptor)?;
        }
    }

    Ok(post_process(buffer))
}

/// Reads one scalar from a binary body.
fn read_scalar(
    body: &[u8],
    offset: usize,
    ty: PlyType,
    little_endian: bool,
) -> Result<f64, PlyError> {
    match ty {
        PlyType::Char | PlyType::Int8 => Ok(read_u8(body, offset)? as i8 as f64),
        PlyType::UChar | PlyType::Uint8 => Ok(read_u8(body, offset)? as f64),
        PlyType::Short | PlyType::Int16 => {
            let bytes: [u8; 2] = read_bytes(body, offset, 2)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let value = if little_endian {
                i16::from_le_bytes(bytes)
            } else {
                i16::from_be_bytes(bytes)
            };
            Ok(value as f64)
        }
        PlyType::UShort | PlyType::Uint16 => {
            let bytes: [u8; 2] = read_bytes(body, offset, 2)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let value = if little_endian {
                u16::from_le_bytes(bytes)
            } else {
                u16::from_be_bytes(bytes)
            };
            Ok(value as f64)
        }
        PlyType::Int | PlyType::Int32 => {
            let bytes: [u8; 4] = read_bytes(body, offset, 4)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let value = if little_endian {
                i32::from_le_bytes(bytes)
            } else {
                i32::from_be_bytes(bytes)
            };
            Ok(value as f64)
        }
        PlyType::UInt | PlyType::Uint32 => {
            let bytes: [u8; 4] = read_bytes(body, offset, 4)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let value = if little_endian {
                u32::from_le_bytes(bytes)
            } else {
                u32::from_be_bytes(bytes)
            };
            Ok(value as f64)
        }
        PlyType::Float | PlyType::Float32 => {
            let bytes: [u8; 4] = read_bytes(body, offset, 4)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let bits = if little_endian {
                u32::from_le_bytes(bytes)
            } else {
                u32::from_be_bytes(bytes)
            };
            Ok(f32::from_bits(bits) as f64)
        }
        PlyType::Double | PlyType::Float64 => {
            let bytes: [u8; 8] = read_bytes(body, offset, 8)?
                .try_into()
                .map_err(|_| PlyError::UnexpectedEof)?;
            let bits = if little_endian {
                u64::from_le_bytes(bytes)
            } else {
                u64::from_be_bytes(bytes)
            };
            Ok(f64::from_bits(bits))
        }
    }
}

/// Reads one byte.
fn read_u8(body: &[u8], offset: usize) -> Result<u8, PlyError> {
    body.get(offset).copied().ok_or(PlyError::UnexpectedEof)
}

/// Reads `size` bytes.
fn read_bytes(body: &[u8], offset: usize, size: usize) -> Result<&[u8], PlyError> {
    body.get(offset..offset + size)
        .ok_or(PlyError::UnexpectedEof)
}

/// Reads one binary element instance (upstream `binaryReadElement`).
fn binary_read_element(
    body: &[u8],
    at: usize,
    properties: &[PlyProperty],
    little_endian: bool,
) -> Result<(PlyElementData, usize), PlyError> {
    let mut element = PlyElementData::new();
    let mut read = 0_usize;

    for property in properties {
        match &property.kind {
            PlyPropertyKind::List {
                count_type,
                item_type,
            } => {
                let offset = at.checked_add(read).ok_or(PlyError::UnexpectedEof)?;
                let count = read_scalar(body, offset, *count_type, little_endian)?;
                read += count_type.size();
                let count = if count.is_nan() || count < 0.0 {
                    0
                } else {
                    count as usize
                };
                // Clamp the preallocation to the remaining body bytes so a
                // corrupt list count does not request an enormous allocation
                // before the first out-of-bounds read fails.
                let remaining_bytes = body.len().saturating_sub(at).saturating_sub(read);
                let max_items = remaining_bytes / item_type.size().max(1);
                let mut list = Vec::with_capacity(count.min(max_items));
                for _ in 0..count {
                    let offset = at.checked_add(read).ok_or(PlyError::UnexpectedEof)?;
                    list.push(read_scalar(body, offset, *item_type, little_endian)?);
                    read += item_type.size();
                }
                element.insert(property.name.clone(), PlyValue::List(list));
            }
            PlyPropertyKind::Scalar(ty) => {
                let offset = at.checked_add(read).ok_or(PlyError::UnexpectedEof)?;
                let value = read_scalar(body, offset, *ty, little_endian)?;
                read += ty.size();
                element.insert(property.name.clone(), PlyValue::Scalar(value));
            }
        }
    }

    Ok((element, read))
}

/// Parses a binary PLY body (upstream `parseBinary`).
fn parse_binary(
    data: &[u8],
    header: &PlyHeader,
    custom_property_mapping: &HashMap<String, Vec<String>>,
) -> Result<BufferGeometry, PlyError> {
    let little_endian = header.format.as_deref() == Some("binary_little_endian");
    let body = data
        .get(header.header_length..)
        .ok_or(PlyError::UnexpectedEof)?;
    let mut buffer = PlyBuffer::new(custom_property_mapping);
    let mut loc = 0_usize;

    for element_desc in &header.elements {
        let descriptor =
            get_attribute_descriptor(&element_desc.properties, custom_property_mapping);
        buffer
            .descriptors
            .insert(element_desc.name.clone(), descriptor.clone());
        for _ in 0..element_desc.count {
            let (element, read) =
                binary_read_element(body, loc, &element_desc.properties, little_endian)?;
            loc += read;
            handle_element(&mut buffer, &element_desc.name, &element, &descriptor)?;
        }
    }

    Ok(post_process(buffer))
}

/// Parses a JavaScript `parseFloat`-style floating point prefix.
fn parse_float_prefix(text: &str) -> f64 {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut has_digit = false;

    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        has_digit = true;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            has_digit = true;
        }
    }
    if !has_digit {
        return f64::NAN;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exponent_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exponent_start {
            i = j;
        }
    }
    text[..i].parse::<f64>().unwrap_or(f64::NAN)
}

/// Parses a JavaScript `parseInt`-style integer prefix (radix 10).
fn parse_int_prefix(text: &str) -> f64 {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut sign = 1.0;

    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        if bytes[i] == b'-' {
            sign = -1.0;
        }
        i += 1;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digit_start {
        return f64::NAN;
    }
    text[digit_start..i]
        .parse::<f64>()
        .map_or(f64::NAN, |value| sign * value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_geometries::Attribute as GeoAttribute;

    fn f32_attribute<'a>(geometry: &'a BufferGeometry, name: &str) -> &'a [f32] {
        match geometry.get_attribute(name) {
            Some(GeoAttribute::F32(attribute)) => &attribute.array,
            other => panic!("expected F32 attribute '{name}', got {other:?}"),
        }
    }

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        f32_attribute(geometry, "position")
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    }

    fn ascii_ply() -> String {
        concat!(
            "ply\n",
            "format ascii 1.0\n",
            "comment a comment\n",
            "obj_info generated by test\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property uchar red\n",
            "property uchar green\n",
            "property uchar blue\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
            "0 0 0 255 0 0\n",
            "1 0 0 0 255 0\n",
            "0 1 0 0 0 255\n",
            "3 0 1 2\n",
        )
        .to_string()
    }

    #[test]
    fn ply_ascii_parse() {
        let loader = PlyLoader::new();
        let text = ascii_ply();
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.header.format.as_deref(), Some("ascii"));
        assert_eq!(document.header.version.as_deref(), Some("1.0"));
        assert_eq!(document.header.comments, vec!["a comment".to_string()]);
        assert_eq!(document.header.obj_info, "generated by test");
        assert_eq!(document.header.elements.len(), 2);
        assert_eq!(document.header.elements[0].name, "vertex");
        assert_eq!(document.header.elements[0].count, 3);
        assert_eq!(document.header.elements[1].name, "face");
        assert_eq!(document.header.elements[1].count, 1);
        assert!(matches!(
            document.header.elements[1].properties[0].kind,
            PlyPropertyKind::List { .. }
        ));

        let geometry = &document.geometry;
        assert_eq!(geometry.vertex_count(), 3);
        assert_eq!(
            positions(geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
        assert_eq!(geometry.index_count(), 3);
        match geometry.index() {
            Some(IndexArray::U16(index)) => assert_eq!(index.array, vec![0, 1, 2]),
            other => panic!("expected U16 index, got {other:?}"),
        }
        // Colors are normalized u8.
        match geometry.get_attribute("color") {
            Some(GeoAttribute::U8(attribute)) => {
                assert!(attribute.normalized);
                assert_eq!(attribute.array, vec![255, 0, 0, 0, 255, 0, 0, 0, 255]);
            }
            other => panic!("expected U8 color, got {other:?}"),
        }
        assert!(geometry.bounding_sphere.is_some());
    }

    #[test]
    fn ply_binary_little_endian() {
        let loader = PlyLoader::new();
        let header = concat!(
            "ply\n",
            "format binary_little_endian 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property float nx\n",
            "property float ny\n",
            "property float nz\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
        );
        let mut data = header.as_bytes().to_vec();
        for vertex in [
            ([0.0_f32, 0.0, 0.0], [0.0_f32, 0.0, 1.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ] {
            for value in vertex.0 {
                data.extend_from_slice(&value.to_le_bytes());
            }
            for value in vertex.1 {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        data.push(3);
        for index in [0_i32, 1, 2] {
            data.extend_from_slice(&index.to_le_bytes());
        }

        let document = loader.parse(&data).unwrap();
        assert_eq!(
            document.header.format.as_deref(),
            Some("binary_little_endian")
        );
        assert_eq!(document.geometry.vertex_count(), 3);
        assert_eq!(
            positions(&document.geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
        match document.geometry.get_attribute("normal") {
            Some(GeoAttribute::F32(attribute)) => {
                assert_eq!(
                    attribute.array,
                    vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
                );
            }
            other => panic!("expected F32 normal, got {other:?}"),
        }
        assert_eq!(document.geometry.index_count(), 3);
    }

    #[test]
    fn ply_binary_big_endian() {
        let loader = PlyLoader::new();
        let header = concat!(
            "ply\n",
            "format binary_big_endian 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
        );
        let mut data = header.as_bytes().to_vec();
        for vertex in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for value in vertex {
                data.extend_from_slice(&value.to_be_bytes());
            }
        }
        data.push(3);
        for index in [0_i32, 1, 2] {
            data.extend_from_slice(&index.to_be_bytes());
        }

        let document = loader.parse(&data).unwrap();
        assert_eq!(document.header.format.as_deref(), Some("binary_big_endian"));
        assert_eq!(
            positions(&document.geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
        assert_eq!(document.geometry.index_count(), 3);
    }

    #[test]
    fn ply_element_property() {
        assert_eq!(PlyType::size(PlyType::Char), 1);
        assert_eq!(PlyType::size(PlyType::UChar), 1);
        assert_eq!(PlyType::size(PlyType::Short), 2);
        assert_eq!(PlyType::size(PlyType::UShort), 2);
        assert_eq!(PlyType::size(PlyType::Int), 4);
        assert_eq!(PlyType::size(PlyType::UInt), 4);
        assert_eq!(PlyType::size(PlyType::Float), 4);
        assert_eq!(PlyType::size(PlyType::Double), 8);
        assert!(PlyType::Float.is_float());
        assert!(PlyType::Double.is_float());
        assert!(!PlyType::Int.is_float());
        assert!(PlyType::Int.is_integer());
        assert_eq!(PlyType::from_str("int8"), Some(PlyType::Int8));
        assert_eq!(PlyType::from_str("uint32"), Some(PlyType::Uint32));
        assert_eq!(PlyType::from_str("float64"), Some(PlyType::Float64));
        assert_eq!(PlyType::from_str("nope"), None);

        let loader = PlyLoader::new();
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
            "0\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(
            document.header.elements[0].properties[0].name,
            "vertex_indices"
        );
        assert!(matches!(
            document.header.elements[0].properties[0].kind,
            PlyPropertyKind::List {
                count_type: PlyType::UChar,
                item_type: PlyType::Int,
            }
        ));
    }

    #[test]
    fn ply_ascii_quad_split() {
        let loader = PlyLoader::new();
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 4\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
            "0 0 0\n1 0 0\n1 1 0\n0 1 0\n",
            "4 0 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.geometry.index_count(), 6);
        match document.geometry.index() {
            Some(IndexArray::U16(index)) => {
                assert_eq!(index.array, vec![0, 1, 2, 0, 2, 3]);
            }
            other => panic!("expected U16 index, got {other:?}"),
        }
    }

    #[test]
    fn ply_ascii_texcoord() {
        let loader = PlyLoader::new();
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "property list uchar float texcoord\n",
            "end_header\n",
            "0 0 0\n1 0 0\n0 1 0\n",
            "3 0 1 2 6 0 0 1 0 0 1\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.geometry.vertex_count(), 3);
        // Per-face texcoords force `to_non_indexed()`, which drops the index.
        assert!(document.geometry.index().is_none());
        assert_eq!(
            f32_attribute(&document.geometry, "uv"),
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn ply_ascii_face_color() {
        let loader = PlyLoader::new();
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "property uchar red\n",
            "property uchar green\n",
            "property uchar blue\n",
            "end_header\n",
            "0 0 0\n1 0 0\n0 1 0\n",
            "3 0 1 2 255 0 0\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        // Face colors force a non-indexed geometry.
        assert!(document.geometry.index().is_none());
        assert_eq!(document.geometry.vertex_count(), 3);
        match document.geometry.get_attribute("color") {
            Some(GeoAttribute::U8(attribute)) => {
                assert_eq!(attribute.array, vec![255, 0, 0, 255, 0, 0, 255, 0, 0]);
            }
            other => panic!("expected U8 color, got {other:?}"),
        }
    }

    #[test]
    fn ply_ascii_custom_property() {
        let mut loader = PlyLoader::new();
        let mut mapping = HashMap::new();
        mapping.insert(
            "customAttribute".to_string(),
            vec![
                "custom_property_a".to_string(),
                "custom_property_b".to_string(),
            ],
        );
        let _ = loader.set_custom_property_mapping(mapping);
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 2\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property float custom_property_a\n",
            "property float custom_property_b\n",
            "end_header\n",
            "0 0 0 1 2\n",
            "1 1 1 3 4\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(
            f32_attribute(&document.geometry, "customAttribute"),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn ply_property_name_mapping() {
        let mut loader = PlyLoader::new();
        let mut mapping = HashMap::new();
        mapping.insert("diffuse_red".to_string(), "red".to_string());
        mapping.insert("diffuse_green".to_string(), "green".to_string());
        mapping.insert("diffuse_blue".to_string(), "blue".to_string());
        let _ = loader.set_property_name_mapping(mapping);
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 1\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property uchar diffuse_red\n",
            "property uchar diffuse_green\n",
            "property uchar diffuse_blue\n",
            "end_header\n",
            "0 0 0 255 0 0\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert!(document.geometry.has_attribute("color"));
        assert_eq!(document.header.elements[0].properties[3].name, "red");
    }

    #[test]
    fn ply_binary_truncated_errors() {
        let loader = PlyLoader::new();
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
        let mut data = header.as_bytes().to_vec();
        data.extend_from_slice(&0.0_f32.to_le_bytes());
        // Missing y and z.
        assert!(matches!(loader.parse(&data), Err(PlyError::UnexpectedEof)));
    }

    #[test]
    fn ply_ascii_missing_body() {
        let loader = PlyLoader::new();
        let text = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header";
        let document = loader.parse(text.as_bytes()).unwrap();
        // No body: the element loop breaks early and produces an empty
        // (but valid) geometry.
        assert_eq!(document.geometry.vertex_count(), 0);
    }

    #[test]
    fn ply_ascii_no_body_after_header() {
        let loader = PlyLoader::new();
        let text = "ply\nformat ascii 1.0\nend_header 0 0 0\n";
        // No whitespace after end_header: the body is empty.
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.geometry.vertex_count(), 0);
    }

    #[test]
    fn ply_load_missing_file() {
        let loader = PlyLoader::new();
        assert!(loader.load("definitely-does-not-exist.ply").is_err());
    }

    #[test]
    fn ply_js_conversions() {
        assert_eq!(js_to_u8(255.0), 255);
        assert_eq!(js_to_u8(256.0), 0);
        assert_eq!(js_to_u8(-1.0), 255);
        assert_eq!(js_to_i8(128.0), -128);
        assert_eq!(js_to_i8(-129.0), 127);
        assert_eq!(js_to_u16(65536.0), 0);
        assert_eq!(js_to_i32(2147483648.0), -2147483648);
        assert_eq!(js_to_u32(-1.0), u32::MAX);
        assert_eq!(js_round(0.5), 1.0);
        assert_eq!(js_round(-0.5), 0.0);
    }

    #[test]
    fn ply_parse_float_prefix() {
        assert_eq!(parse_float_prefix("1.5"), 1.5);
        assert_eq!(parse_float_prefix("-2e3"), -2000.0);
        assert_eq!(parse_float_prefix(".5"), 0.5);
        assert!(parse_float_prefix("abc").is_nan());
        assert_eq!(parse_int_prefix("12abc"), 12.0);
        assert_eq!(parse_int_prefix("-3"), -3.0);
        assert!(parse_int_prefix("abc").is_nan());
    }

    #[test]
    fn ply_loader_trait_impl() {
        use crate::loader::Loader;

        let loader = <PlyLoader as Loader<PlyDocument>>::new();
        let document = <PlyLoader as Loader<PlyDocument>>::parse(
            &loader,
            b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n",
        )
        .unwrap();
        assert_eq!(document.geometry.vertex_count(), 1);
    }

    #[test]
    fn ply_huge_list_counts_do_not_overallocate() {
        let loader = PlyLoader::new();
        let text = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uchar int vertex_indices\n",
            "end_header\n",
            "0 0 0\n1 0 0\n0 1 0\n",
            "4294967295 0 1 2\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.geometry.vertex_count(), 3);
        assert_eq!(document.geometry.index_count(), 0);

        let header = concat!(
            "ply\n",
            "format binary_little_endian 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "element face 1\n",
            "property list uint int vertex_indices\n",
            "end_header\n",
        );
        let mut data = header.as_bytes().to_vec();
        for vertex in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for value in vertex {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        for index in [0_i32, 1, 2, 4] {
            data.extend_from_slice(&index.to_le_bytes());
        }
        // The list count claims u32::MAX items but only 4 are present.
        assert!(loader.parse(&data).is_err());
    }
}
