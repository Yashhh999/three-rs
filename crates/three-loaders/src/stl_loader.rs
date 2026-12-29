//! `STLLoader` — 1:1 Rust port of Three.js r188's
//! `examples/jsm/loaders/STLLoader.js`.
//!
//! # Behaviour
//!
//! * ASCII and binary STL are auto-detected. Binary files have an 80-byte
//!   header followed by a little-endian `u32` triangle count and 50-byte
//!   triangles (12-byte normal + 3 × 12-byte vertices + 2-byte attribute count).
//! * Binary "Magics" colors (`COLOR=rgba` in the header, 5-bit per channel
//!   packed colors) are decoded into a `color` attribute.
//! * ASCII files with multiple `solid` blocks produce one draw group per solid;
//!   the group names are stored in `user_data["groupNames"]`.
//! * Binary colors set `user_data["hasColors"] = true` and
//!   `user_data["alpha"]` to the header alpha.
//!
//! # Differences from upstream
//!
//! * The upstream `parse` accepts an `ArrayBuffer` or a string. This port
//!   accepts `&[u8]`; ASCII input must be valid UTF-8.
//! * The regex-based ASCII scanner is replaced by an equivalent line scanner
//!   (no `regex` dependency).
//!
//! # Errors
//!
//! [`StlError`] is returned for I/O, UTF-8 and parse failures.

#![allow(clippy::cast_lossless, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_possible_truncation, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_precision_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_sign_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::excessive_precision, reason = "1:1 JS numeric port")]
#![allow(clippy::float_cmp, reason = "1:1 JS numeric port")]
#![allow(clippy::imprecise_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::missing_const_for_fn, reason = "JS parity")]
#![allow(clippy::module_name_repetitions, reason = "Three.js-shaped names")]
#![allow(clippy::similar_names, reason = "JS parity")]
#![allow(clippy::suboptimal_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::trivially_copy_pass_by_ref, reason = "JS parity")]
#![allow(clippy::too_many_lines, reason = "1:1 port of long JS functions")]
#![allow(clippy::unreadable_literal, reason = "1:1 JS numeric port")]

use std::collections::HashMap;
use std::future::Future;

use thiserror::Error;
use three_geometries::{Attribute, BufferGeometry, Value};
use three_math::{Color, ColorSpace};

use crate::loader::Loader;

/// Errors produced by the STL loader.
#[derive(Debug, Error)]
pub enum StlError {
    /// An I/O error while reading a file.
    #[error("STL I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A syntax or semantic error in the file.
    #[error("STL parse error: {0}")]
    Parse(String),
    /// The input ended before the expected data was read.
    #[error("STL unexpected end of input")]
    UnexpectedEof,
}

/// A loader for the STL format (ASCII and binary).
///
/// 1:1 Rust port of `examples/jsm/loaders/STLLoader.js`.
///
/// ```
/// use three_loaders::StlLoader;
///
/// let loader = StlLoader::new();
/// let geometry = loader
///     .parse(b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n")
///     .unwrap();
/// assert_eq!(geometry.vertex_count(), 3);
/// ```
#[derive(Clone, Debug, Default)]
pub struct StlLoader {}

impl StlLoader {
    /// Creates a new STL loader.
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }

    /// Parses STL `data` (ASCII or binary) into a non-indexed [`BufferGeometry`].
    ///
    /// # Errors
    ///
    /// Returns [`StlError::Parse`] when ASCII input is not valid UTF-8 and
    /// [`StlError::UnexpectedEof`] for truncated binary input.
    pub fn parse(&self, data: &[u8]) -> Result<BufferGeometry, StlError> {
        if Self::is_binary(data) {
            Self::parse_binary(data)
        } else {
            let text = std::str::from_utf8(data).map_err(|error| {
                StlError::Parse(format!("STL ASCII is not valid UTF-8: {error}"))
            })?;
            Ok(Self::parse_ascii(text))
        }
    }

    /// Loads and parses an STL file from `url`.
    ///
    /// # Errors
    ///
    /// Returns [`StlError::Io`] when the file cannot be read, plus every error
    /// from [`StlLoader::parse`].
    pub fn load(&self, url: &str) -> Result<BufferGeometry, StlError> {
        let data = crate::loader::read_url_bytes(url)?;
        self.parse(&data)
    }

    /// Asynchronously loads and parses an STL file from `url`.
    ///
    /// # Errors
    ///
    /// Same as [`StlLoader::load`].
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<BufferGeometry, StlError>> {
        std::future::ready(self.load(url))
    }

    /// Detects whether `data` is a binary STL (upstream `isBinary`).
    fn is_binary(data: &[u8]) -> bool {
        let face_size: u64 = (32 / 8 * 3) + ((32 / 8 * 3) * 3) + (16 / 8);
        if data.len() >= 84 {
            let n_faces = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as u64;
            let expect = 80 + (32 / 8) as u64 + n_faces * face_size;
            if expect == data.len() as u64 {
                return true;
            }
        }

        // An ASCII STL must begin with 'solid'. Several encodings precede the
        // text with up to 5 bytes, so search for "solid" at offsets 0..5.
        let solid = *b"solid";
        for offset in 0..5 {
            if Self::match_data_view_at(&solid, data, offset) {
                return false;
            }
        }
        true
    }

    /// Returns `true` when `query` matches `data` at `offset`.
    fn match_data_view_at(query: &[u8], data: &[u8], offset: usize) -> bool {
        if offset + query.len() > data.len() {
            return false;
        }
        data[offset..offset + query.len()] == *query
    }

    /// Parses a binary STL (upstream `parseBinary`).
    fn parse_binary(data: &[u8]) -> Result<BufferGeometry, StlError> {
        if data.len() < 84 {
            return Err(StlError::UnexpectedEof);
        }
        let faces = u32::from_le_bytes([data[80], data[81], data[82], data[83]]);

        let mut has_colors = false;
        let mut default_r = 0.0_f32;
        let mut default_g = 0.0_f32;
        let mut default_b = 0.0_f32;
        let mut alpha = 0.0_f32;

        // Process the STL header: look for the "COLOR=rgba" sequence.
        for index in 0..=80 - 10 {
            if index + 10 > data.len() {
                break;
            }
            let word = u32::from_be_bytes([
                data[index],
                data[index + 1],
                data[index + 2],
                data[index + 3],
            ]);
            if word == 0x434F4C4F /* COLO */
                && data[index + 4] == 0x52 /* R */
                && data[index + 5] == 0x3D
            /* = */
            {
                has_colors = true;
                default_r = data[index + 6] as f32 / 255.0;
                default_g = data[index + 7] as f32 / 255.0;
                default_b = data[index + 8] as f32 / 255.0;
                alpha = data[index + 9] as f32 / 255.0;
            }
        }

        let data_offset = 84_usize;
        let face_length = 12 * 4 + 2;
        let needed = data_offset + (faces as usize) * face_length;
        if needed > data.len() {
            return Err(StlError::UnexpectedEof);
        }

        let mut vertices = vec![0.0_f32; faces as usize * 3 * 3];
        let mut normals = vec![0.0_f32; faces as usize * 3 * 3];
        let mut colors = if has_colors {
            Some(vec![0.0_f32; faces as usize * 3 * 3])
        } else {
            None
        };

        for face in 0..faces as usize {
            let start = data_offset + face * face_length;
            let normal_x = read_f32_le(data, start)?;
            let normal_y = read_f32_le(data, start + 4)?;
            let normal_z = read_f32_le(data, start + 8)?;

            let (mut r, mut g, mut b) = (0.0_f32, 0.0_f32, 0.0_f32);
            if has_colors {
                let packed_color = read_u16_le(data, start + 48)?;
                if packed_color & 0x8000 == 0 {
                    // The facet has its own unique color.
                    r = (packed_color & 0x1F) as f32 / 31.0;
                    g = ((packed_color >> 5) & 0x1F) as f32 / 31.0;
                    b = ((packed_color >> 10) & 0x1F) as f32 / 31.0;
                } else {
                    r = default_r;
                    g = default_g;
                    b = default_b;
                }
            }

            for i in 1..=3 {
                let vertex_start = start + i * 12;
                let component_index = (face * 3 * 3) + ((i - 1) * 3);

                vertices[component_index] = read_f32_le(data, vertex_start)?;
                vertices[component_index + 1] = read_f32_le(data, vertex_start + 4)?;
                vertices[component_index + 2] = read_f32_le(data, vertex_start + 8)?;

                normals[component_index] = normal_x;
                normals[component_index + 1] = normal_y;
                normals[component_index + 2] = normal_z;

                if let Some(colors) = colors.as_mut() {
                    let mut color = Color::new();
                    color.set_rgb_in(r, g, b, ColorSpace::Srgb);
                    colors[component_index] = color.r;
                    colors[component_index + 1] = color.g;
                    colors[component_index + 2] = color.b;
                }
            }
        }

        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(vertices, 3));
        geometry.set_attribute("normal", Attribute::f32(normals, 3));
        if let Some(colors) = colors {
            geometry.set_attribute("color", Attribute::f32(colors, 3));
            let mut user_data = HashMap::new();
            user_data.insert("hasColors".to_string(), Value::Bool(true));
            user_data.insert("alpha".to_string(), Value::Number(alpha as f64));
            geometry.user_data = Value::Object(user_data);
        }
        Ok(geometry)
    }

    /// Parses an ASCII STL (upstream `parseASCII`).
    fn parse_ascii(text: &str) -> BufferGeometry {
        let mut vertices: Vec<f32> = Vec::new();
        let mut normals: Vec<f32> = Vec::new();
        let mut group_names: Vec<String> = Vec::new();
        let mut groups: Vec<(u32, u32)> = Vec::new();
        let mut start_vertex = 0_u32;
        let mut end_vertex = 0_u32;
        let mut in_solid = false;
        let mut in_facet = false;
        let mut normal = [0.0_f32; 3];
        let mut normal_count = 0_u32;
        let mut vertex_count = 0_u32;
        let mut face_counter = 0_u32;

        for raw_line in text.split('\n') {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let keyword = parts.next().unwrap_or("");

            match keyword {
                "solid" => {
                    // Upstream /solid\s(.+)/ strips exactly one whitespace
                    // character after the keyword.
                    let rest = &line[5..];
                    let name = rest.strip_prefix(char::is_whitespace).unwrap_or(rest);
                    in_solid = true;
                    group_names.push(name.to_string());
                    start_vertex = end_vertex;
                }
                "facet" => {
                    in_facet = true;
                    normal = [0.0, 0.0, 0.0];
                    normal_count = 0;
                    vertex_count = 0;
                    // Common form: "facet normal nx ny nz".
                    if parts.next() == Some("normal") {
                        normal[0] = parse_f32(parts.next().unwrap_or(""));
                        normal[1] = parse_f32(parts.next().unwrap_or(""));
                        normal[2] = parse_f32(parts.next().unwrap_or(""));
                        normal_count = 1;
                    }
                }
                "normal" if in_facet => {
                    normal[0] = parse_f32(parts.next().unwrap_or(""));
                    normal[1] = parse_f32(parts.next().unwrap_or(""));
                    normal[2] = parse_f32(parts.next().unwrap_or(""));
                    normal_count += 1;
                }
                "vertex" if in_facet => {
                    let x = parse_f32(parts.next().unwrap_or(""));
                    let y = parse_f32(parts.next().unwrap_or(""));
                    let z = parse_f32(parts.next().unwrap_or(""));
                    vertices.push(x);
                    vertices.push(y);
                    vertices.push(z);
                    normals.push(normal[0]);
                    normals.push(normal[1]);
                    normals.push(normal[2]);
                    vertex_count += 1;
                    end_vertex += 1;
                }
                "endfacet" => {
                    if normal_count != 1 {
                        log::error!(
                            "THREE.STLLoader: Something isn't right with the normal of face number {face_counter}"
                        );
                    }
                    if vertex_count != 3 {
                        log::error!(
                            "THREE.STLLoader: Something isn't right with the vertices of face number {face_counter}"
                        );
                    }
                    face_counter += 1;
                    in_facet = false;
                }
                "endsolid" if in_solid => {
                    groups.push((start_vertex, end_vertex - start_vertex));
                    in_solid = false;
                }
                _ => {}
            }
        }

        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(vertices, 3));
        geometry.set_attribute("normal", Attribute::f32(normals, 3));
        for (index, (start, count)) in groups.iter().enumerate() {
            geometry.add_group(*start, *count, index as u32);
        }
        let mut user_data = HashMap::new();
        user_data.insert(
            "groupNames".to_string(),
            Value::Array(group_names.into_iter().map(Value::String).collect()),
        );
        geometry.user_data = Value::Object(user_data);
        geometry
    }
}

impl Loader<BufferGeometry> for StlLoader {
    /// The error type returned by every method.
    type Error = StlError;

    /// Constructs a new STL loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an STL file from `url`.
    fn load(&self, url: &str) -> Result<BufferGeometry, Self::Error> {
        StlLoader::load(self, url)
    }

    /// Asynchronously loads and parses an STL file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<BufferGeometry, Self::Error>> {
        StlLoader::load_async(self, url)
    }

    /// Parses STL `data` (ASCII or binary).
    fn parse(&self, data: &[u8]) -> Result<BufferGeometry, Self::Error> {
        StlLoader::parse(self, data)
    }
}

/// Reads a little-endian `u16`.
fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, StlError> {
    let bytes: [u8; 2] = data
        .get(offset..offset + 2)
        .ok_or(StlError::UnexpectedEof)?
        .try_into()
        .map_err(|_| StlError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(bytes))
}

/// Reads a little-endian `f32`.
fn read_f32_le(data: &[u8], offset: usize) -> Result<f32, StlError> {
    let bytes: [u8; 4] = data
        .get(offset..offset + 4)
        .ok_or(StlError::UnexpectedEof)?
        .try_into()
        .map_err(|_| StlError::UnexpectedEof)?;
    Ok(f32::from_le_bytes(bytes))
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

/// Parses a JavaScript `parseFloat`-style value into an `f32`.
fn parse_f32(text: &str) -> f32 {
    parse_float_prefix(text) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            other => panic!("expected F32 position, got {other:?}"),
        }
    }

    fn normals(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("normal") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            other => panic!("expected F32 normal, got {other:?}"),
        }
    }

    fn binary_triangle(normal: [f32; 3], vertices: [[f32; 3]; 3], attribute_count: u16) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(50);
        for value in normal {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for vertex in vertices {
            for value in vertex {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&attribute_count.to_le_bytes());
        bytes
    }

    fn binary_stl(header: &[u8; 80], triangles: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(84 + triangles.len() * 50);
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&(triangles.len() as u32).to_le_bytes());
        for triangle in triangles {
            bytes.extend_from_slice(triangle);
        }
        bytes
    }

    #[test]
    fn stl_ascii_parse() {
        let loader = StlLoader::new();
        let text = concat!(
            "solid test\n",
            "facet normal 0 0 1\n",
            "outer loop\n",
            "vertex 0 0 0\n",
            "vertex 1 0 0\n",
            "vertex 0 1 0\n",
            "endloop\n",
            "endfacet\n",
            "endsolid test\n",
        );
        let geometry = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(geometry.vertex_count(), 3);
        assert_eq!(
            positions(&geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
        assert_eq!(normals(&geometry), vec![[0.0, 0.0, 1.0]; 3]);
        assert_eq!(geometry.groups.len(), 1);
        assert_eq!(geometry.groups[0].start, 0);
        assert_eq!(geometry.groups[0].count, 3);
        assert_eq!(geometry.groups[0].material_index, 0);
        let user_data = geometry.user_data.as_object().unwrap();
        match user_data.get("groupNames") {
            Some(Value::Array(names)) => {
                assert_eq!(names.len(), 1);
                assert_eq!(names[0], Value::String("test".to_string()));
            }
            other => panic!("expected groupNames array, got {other:?}"),
        }
    }

    #[test]
    fn stl_binary_parse() {
        let loader = StlLoader::new();
        let header = [0_u8; 80];
        let triangle = binary_triangle(
            [0.0, 0.0, 1.0],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            0,
        );
        let data = binary_stl(&header, &[triangle]);
        let geometry = loader.parse(&data).unwrap();
        assert_eq!(geometry.vertex_count(), 3);
        assert_eq!(
            positions(&geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
        assert_eq!(normals(&geometry), vec![[0.0, 0.0, 1.0]; 3]);
        assert!(geometry.user_data.as_object().unwrap().is_empty());
    }

    #[test]
    fn stl_binary_colors() {
        let loader = StlLoader::new();
        let mut header = [0_u8; 80];
        let marker = b"COLOR=rgba";
        header[..marker.len()].copy_from_slice(marker);
        // The four color bytes overwrite the "rgba" part of the marker.
        header[6] = 255;
        header[7] = 128;
        header[8] = 0;
        header[9] = 200;
        // Facet color: 5-bit red = 31, green = 0, blue = 0, high bit clear.
        let mut triangle = binary_triangle(
            [0.0, 0.0, 1.0],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            31,
        );
        triangle[48] = 31;
        triangle[49] = 0;
        let data = binary_stl(&header, &[triangle]);
        let geometry = loader.parse(&data).unwrap();
        assert!(geometry.has_attribute("color"));
        let user_data = geometry.user_data.as_object().unwrap();
        assert_eq!(user_data.get("hasColors"), Some(&Value::Bool(true)));
        // Alpha is stored as f32 (the engine's numeric type) then widened.
        assert_eq!(
            user_data.get("alpha"),
            Some(&Value::Number((200.0_f32 / 255.0) as f64))
        );
        match geometry.get_attribute("color") {
            Some(Attribute::F32(attribute)) => {
                // sRGB (1, 0, 0) converts to linear (1, 0, 0).
                assert!((attribute.array[0] - 1.0).abs() < 1e-6);
                assert!(attribute.array[1].abs() < 1e-6);
            }
            other => panic!("expected F32 color, got {other:?}"),
        }
    }

    #[test]
    fn stl_binary_default_color() {
        let loader = StlLoader::new();
        let mut header = [0_u8; 80];
        let marker = b"COLOR=rgba";
        header[..marker.len()].copy_from_slice(marker);
        // The four color bytes overwrite the "rgba" part of the marker.
        header[6] = 0;
        header[7] = 0;
        header[8] = 255;
        header[9] = 255;
        // High bit set -> use the header default color (blue).
        let mut triangle = binary_triangle(
            [0.0, 0.0, 1.0],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            0x8000,
        );
        triangle[48] = 0;
        triangle[49] = 0x80;
        let data = binary_stl(&header, &[triangle]);
        let geometry = loader.parse(&data).unwrap();
        match geometry.get_attribute("color") {
            Some(Attribute::F32(attribute)) => {
                assert!(attribute.array[0].abs() < 1e-6);
                assert!(attribute.array[1].abs() < 1e-6);
                assert!((attribute.array[2] - 1.0).abs() < 1e-6);
            }
            other => panic!("expected F32 color, got {other:?}"),
        }
    }

    #[test]
    fn stl_ascii_multiple_solids() {
        let loader = StlLoader::new();
        let text = concat!(
            "solid first\n",
            "facet normal 0 0 1\n",
            "vertex 0 0 0\n",
            "vertex 1 0 0\n",
            "vertex 0 1 0\n",
            "endfacet\n",
            "endsolid first\n",
            "solid second\n",
            "facet normal 0 0 -1\n",
            "vertex 0 0 0\n",
            "vertex 0 1 0\n",
            "vertex 1 0 0\n",
            "endfacet\n",
            "endsolid second\n",
        );
        let geometry = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(geometry.vertex_count(), 6);
        assert_eq!(geometry.groups.len(), 2);
        assert_eq!(geometry.groups[0], three_geometries::Group::new(0, 3, 0));
        assert_eq!(geometry.groups[1], three_geometries::Group::new(3, 3, 1));
        let user_data = geometry.user_data.as_object().unwrap();
        match user_data.get("groupNames") {
            Some(Value::Array(names)) => {
                assert_eq!(
                    names,
                    &[
                        Value::String("first".to_string()),
                        Value::String("second".to_string())
                    ]
                );
            }
            other => panic!("expected groupNames array, got {other:?}"),
        }
    }

    #[test]
    fn stl_ascii_no_solid() {
        let loader = StlLoader::new();
        // An ASCII STL without "solid" is indistinguishable from binary and is
        // treated as binary (upstream behaviour), so use an empty solid name.
        let text = concat!(
            "solid\n",
            "facet normal 0 0 1\n",
            "vertex 0 0 0\n",
            "vertex 1 0 0\n",
            "vertex 0 1 0\n",
            "endfacet\n",
            "endsolid\n",
        );
        let geometry = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(geometry.vertex_count(), 3);
        assert_eq!(geometry.groups.len(), 1);
        let user_data = geometry.user_data.as_object().unwrap();
        match user_data.get("groupNames") {
            Some(Value::Array(names)) => {
                assert_eq!(names, &[Value::String(String::new())]);
            }
            other => panic!("expected groupNames array, got {other:?}"),
        }
    }

    #[test]
    fn stl_is_binary_detection() {
        let ascii = b"solid test\nendsolid test\n";
        assert!(!StlLoader::is_binary(ascii));
        let header = [0_u8; 80];
        let triangle = binary_triangle([0.0, 0.0, 0.0], [[0.0, 0.0, 0.0]; 3], 0);
        let binary = binary_stl(&header, &[triangle]);
        assert!(StlLoader::is_binary(&binary));
        // A short buffer without "solid" is treated as binary.
        assert!(StlLoader::is_binary(b"nope"));
        // Empty input is treated as binary (and then fails with UnexpectedEof).
        assert!(StlLoader::is_binary(&[]));
    }

    #[test]
    fn stl_truncated_binary_errors() {
        let loader = StlLoader::new();
        let header = [0_u8; 80];
        let mut data = header.to_vec();
        data.extend_from_slice(&1_u32.to_le_bytes());
        // Missing the 50-byte triangle.
        assert!(matches!(loader.parse(&data), Err(StlError::UnexpectedEof)));
    }

    #[test]
    fn stl_load_missing_file() {
        let loader = StlLoader::new();
        assert!(loader.load("definitely-does-not-exist.stl").is_err());
    }

    #[test]
    fn stl_parse_float_prefix() {
        assert_eq!(parse_f32("1.5"), 1.5);
        assert_eq!(parse_f32("-2e3"), -2000.0);
        assert_eq!(parse_f32(".5"), 0.5);
        assert!(parse_f32("abc").is_nan());
    }

    #[test]
    fn stl_loader_trait_impl() {
        use crate::loader::Loader;

        let loader = <StlLoader as Loader<BufferGeometry>>::new();
        let geometry = <StlLoader as Loader<BufferGeometry>>::parse(
            &loader,
            b"solid t\nfacet normal 0 0 1\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet\nendsolid t\n",
        )
        .unwrap();
        assert_eq!(geometry.vertex_count(), 3);
    }
}
