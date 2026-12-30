//! Radiance RGBE (`.hdr`) loader — 1:1 port of `examples/jsm/loaders/HDRLoader.js`.
//!
//! The Radiance `.hdr` format stores each pixel as four bytes: red, green,
//! blue and a **shared exponent** (RGBE). This module implements the header
//! parser, the flat (non-RLE) path and the run-length-encoded scanline path
//! exactly as the upstream JavaScript does, including its quirks:
//!
//! * the flat path is selected when `width < 8 || width > 0x7fff`, or when the
//!   first four bytes are not the RLE marker `2, 2, hi, lo`;
//! * in the flat path the number of decoded pixels is `data.len() / 4`, which
//!   may differ from `width * height`;
//! * in the RLE path a truncated buffer leaves the remaining pixels zero;
//! * the header is decoded byte-by-byte (the JS `fgets` reads `Uint16Array`
//!   code units), so non-ASCII headers are lossy.
//!
//! `RGBELoader.js` is a deprecated alias of `HDRLoader` (r180+); it is
//! represented by [`HdrLoader`] itself.
//!
//! ```
//! use three_loaders::hdr_loader::{HdrDataType, HdrLoader};
//!
//! let loader = HdrLoader::new().set_data_type(HdrDataType::Float);
//! // let doc = loader.parse(&bytes)?;
//! assert_eq!(loader.data_type, HdrDataType::Float);
//! ```

use std::future::Future;
// (filesystem access is via `crate::loader::read_url_bytes`; `Path` is only
// needed by the test module, which imports it itself.)

use thiserror::Error;
use three_math::{from_half_float, to_half_float};

use crate::loader::Loader;

/// Flags indicating which fields in an RGBE header are valid.
const RGBE_VALID_PROGRAMTYPE: u8 = 1;
/// See [`RGBE_VALID_PROGRAMTYPE`].
const RGBE_VALID_FORMAT: u8 = 2;
/// See [`RGBE_VALID_PROGRAMTYPE`].
const RGBE_VALID_DIMENSIONS: u8 = 4;

/// The default error routine codes (upstream `rgbe_read_error` etc.).
#[cfg(test)]
const RGBE_READ_ERROR: u8 = 1;
/// See [`RGBE_READ_ERROR`].
#[cfg(test)]
const RGBE_FORMAT_ERROR: u8 = 3;

/// Error type for [`HdrLoader`].
///
/// Mirrors the upstream `rgbe_error` categories (`Read Error`,
/// `Bad File Format`, `Memory Error`, `Unsupported type`) plus IO errors.
#[derive(Debug, Error)]
pub enum HdrError {
    /// Upstream `THREE.HDRLoader: Read Error: …`.
    #[error("THREE.HDRLoader: Read Error: {0}")]
    Read(String),
    /// Upstream `THREE.HDRLoader: Bad File Format: …`.
    #[error("THREE.HDRLoader: Bad File Format: {0}")]
    Format(String),
    /// Upstream `THREE.HDRLoader: Memory Error: …`.
    #[error("THREE.HDRLoader: Memory Error: {0}")]
    Memory(String),
    /// Upstream `THREE.HDRLoader: Unsupported type: …`.
    #[error("THREE.HDRLoader: Unsupported type: {0}")]
    UnsupportedType(String),
    /// File system error while reading a URL.
    #[error("THREE.HDRLoader: io error: {0}")]
    Io(#[from] std::io::Error),
}

/// The texture type produced by [`HdrLoader`], mirroring the upstream
/// `HalfFloatType` / `FloatType` enum.
///
/// The default is [`HdrDataType::HalfFloat`] (upstream `this.type = HalfFloatType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HdrDataType {
    /// 16-bit half-float pixels, stored as raw `u16` bit patterns.
    #[default]
    HalfFloat,
    /// 32-bit float pixels.
    Float,
}

impl HdrDataType {
    /// Returns the upstream constant name (`"HalfFloatType"` / `"FloatType"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HalfFloat => "HalfFloatType",
            Self::Float => "FloatType",
        }
    }
}

/// A Radiance RGBE loader. 1:1 port of `HDRLoader` (and its deprecated alias
/// `RGBELoader`).
///
/// ```
/// use three_loaders::hdr_loader::HdrLoader;
/// let loader = HdrLoader::new();
/// assert_eq!(loader.data_type, three_loaders::hdr_loader::HdrDataType::HalfFloat);
/// ```
#[derive(Debug, Clone)]
pub struct HdrLoader {
    /// The texture type (upstream `this.type`, default `HalfFloatType`).
    pub data_type: HdrDataType,
}

impl HdrLoader {
    /// Creates a loader with the upstream default (`HalfFloatType`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            data_type: HdrDataType::HalfFloat,
        }
    }

    /// Sets the texture type (upstream `setDataType`).
    #[must_use]
    pub fn set_data_type(mut self, data_type: HdrDataType) -> Self {
        self.data_type = data_type;
        self
    }

    /// Parses an RGBE buffer (upstream `parse(buffer)`).
    ///
    /// # Errors
    /// Returns [`HdrError`] when the header is malformed, the scanline width
    /// does not match, or the buffer is truncated.
    pub fn parse(&self, buffer: &[u8]) -> Result<HdrDocument, HdrError> {
        let mut reader = LineReader::new(buffer);
        let header = read_header(&mut reader)?;

        let width = header.width;
        let height = header.height;
        let start = reader.pos.min(buffer.len());
        let image_rgba = read_pixels_rle(&buffer[start..], width as usize, height as usize)?;

        // Upstream: `numElements = image_rgba_data.length / 4` — in the flat
        // path this can differ from `width * height`.
        let num_elements = image_rgba.len() / 4;
        let data = match self.data_type {
            HdrDataType::Float => HdrData::Float(rgbe_to_float(&image_rgba, num_elements)),
            HdrDataType::HalfFloat => HdrData::Half(rgbe_to_half(&image_rgba, num_elements)),
        };

        Ok(HdrDocument {
            width,
            height,
            data,
            header: header.string,
            gamma: header.gamma,
            exposure: header.exposure,
            data_type: self.data_type,
        })
    }

    /// Loads and parses an RGBE file from `url` (upstream `load`).
    ///
    /// # Errors
    /// Returns [`HdrError::Io`] when the file cannot be read, or a parse error.
    pub fn load(&self, url: &str) -> Result<HdrDocument, HdrError> {
        let buffer = crate::loader::read_url_bytes(url)?;
        self.parse(&buffer)
    }

    /// Asynchronously loads and parses an RGBE file from `url`.
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<HdrDocument, HdrError>> {
        std::future::ready(self.load(url))
    }
}

impl Loader<HdrDocument> for HdrLoader {
    /// The error type returned by every method.
    type Error = HdrError;

    /// Constructs a new HDR loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an RGBE file from `url`.
    fn load(&self, url: &str) -> Result<HdrDocument, Self::Error> {
        HdrLoader::load(self, url)
    }

    /// Asynchronously loads and parses an RGBE file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<HdrDocument, Self::Error>> {
        HdrLoader::load_async(self, url)
    }

    /// Parses RGBE `data` into an [`HdrDocument`].
    fn parse(&self, data: &[u8]) -> Result<HdrDocument, Self::Error> {
        HdrLoader::parse(self, data)
    }
}

impl Default for HdrLoader {
    /// Returns [`HdrLoader::new`].
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`HdrLoader::parse`].
///
/// Mirrors the upstream `DataTextureLoader~TexData` return value:
/// `width`, `height`, `data`, `header`, `gamma`, `exposure`, `type`,
/// `colorSpace = LinearSRGBColorSpace`, `minFilter = magFilter = LinearFilter`,
/// `generateMipmaps = false`, `flipY = true`.
#[derive(Debug, Clone)]
pub struct HdrDocument {
    /// Image width in pixels (upstream `width`).
    pub width: u32,
    /// Image height in pixels (upstream `height`).
    pub height: u32,
    /// Decoded pixel data (upstream `data`).
    pub data: HdrData,
    /// The raw header string (upstream `header`).
    pub header: String,
    /// Header gamma (upstream `gamma`, default `1.0`).
    pub gamma: f32,
    /// Header exposure (upstream `exposure`, default `1.0`).
    pub exposure: f32,
    /// The pixel type (upstream `type`).
    pub data_type: HdrDataType,
}

impl HdrDocument {
    /// Returns the number of pixels (`data.len() / 4`).
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        self.data.len() / 4
    }

    /// Returns the pixel data as `f32` RGBA, converting half-float data when
    /// necessary (upstream `DataUtils.fromHalfFloat`).
    #[must_use]
    pub fn to_rgba_f32(&self) -> Vec<f32> {
        match &self.data {
            HdrData::Float(data) => data.clone(),
            HdrData::Half(data) => data.iter().map(|&h| from_half_float(h)).collect(),
        }
    }

    /// Returns the texture color space: always
    /// [`three_math::ColorSpace::LinearSrgb`] (upstream `LinearSRGBColorSpace`).
    #[must_use]
    pub fn color_space(&self) -> three_math::ColorSpace {
        three_math::ColorSpace::LinearSrgb
    }

    /// Returns the texture flip flag: always `true` (upstream `flipY: true`).
    #[must_use]
    pub fn flip_y(&self) -> bool {
        true
    }

    /// Returns whether mipmaps should be generated: always `false`
    /// (upstream `generateMipmaps: false`).
    #[must_use]
    pub fn generate_mipmaps(&self) -> bool {
        false
    }

    /// Returns the texture minification filter: always
    /// [`three_materials::TextureFilter::Linear`] (upstream `LinearFilter`).
    #[must_use]
    pub fn min_filter(&self) -> three_materials::TextureFilter {
        three_materials::TextureFilter::Linear
    }

    /// Returns the texture magnification filter: always
    /// [`three_materials::TextureFilter::Linear`] (upstream `LinearFilter`).
    #[must_use]
    pub fn mag_filter(&self) -> three_materials::TextureFilter {
        three_materials::TextureFilter::Linear
    }
}

/// Decoded RGBE pixel data.
///
/// The upstream stores either a `Float32Array` (`FloatType`) or a
/// `Uint16Array` of half-float bit patterns (`HalfFloatType`).
#[derive(Debug, Clone, PartialEq)]
pub enum HdrData {
    /// 32-bit float RGBA pixels.
    Float(Vec<f32>),
    /// 16-bit half-float RGBA pixels, raw bit patterns.
    Half(Vec<u16>),
}

impl HdrData {
    /// Returns the number of `f32` / `u16` elements (4 per pixel).
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Float(data) => data.len(),
            Self::Half(data) => data.len(),
        }
    }

    /// Returns `true` when there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the data as `f32` slice, or `None` for half-float data.
    #[must_use]
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::Float(data) => Some(data),
            Self::Half(_) => None,
        }
    }

    /// Returns the data as raw half-float bits, or `None` for float data.
    #[must_use]
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::Half(data) => Some(data),
            Self::Float(_) => None,
        }
    }
}

/// A minimal line reader mirroring the upstream `fgets(buffer, lineLimit, consume)`.
///
/// The JS implementation reads 128-byte chunks, decodes each byte as a UTF-16
/// code unit and searches for `'\n'`. We operate on bytes directly, which is
/// equivalent for the ASCII header grammar.
struct LineReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> LineReader<'a> {
    /// Creates a reader at offset 0.
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Reads one line (without the trailing `'\n'`), advancing the cursor.
    ///
    /// Returns `None` when no newline is found before EOF or the 1024-byte
    /// line limit is exceeded (upstream returns `false`).
    fn read_line(&mut self) -> Option<String> {
        const CHUNK_SIZE: usize = 128;
        const LINE_LIMIT: usize = 1024;

        let mut p = self.pos;
        let mut len = 0usize;
        let mut out: Vec<u8> = Vec::new();

        loop {
            let end = p.saturating_add(CHUNK_SIZE).min(self.data.len());
            let chunk = &self.data[p.min(self.data.len())..end];

            if let Some(i) = chunk.iter().position(|&b| b == b'\n') {
                out.extend_from_slice(&chunk[..i]);
                self.pos = p + i + 1;
                return Some(String::from_utf8_lossy(&out).into_owned());
            }

            if len >= LINE_LIMIT || p >= self.data.len() {
                return None;
            }

            out.extend_from_slice(chunk);
            len += chunk.len();
            p += CHUNK_SIZE;
        }
    }
}

/// The parsed RGBE header (upstream `rgbe_header_info`).
#[derive(Debug, Clone, Default)]
struct HdrHeader {
    valid: u8,
    string: String,
    comments: String,
    programtype: String,
    format: String,
    gamma: f32,
    exposure: f32,
    width: u32,
    height: u32,
}

/// Parses the RGBE header (upstream `RGBE_ReadHeader`).
fn read_header(reader: &mut LineReader<'_>) -> Result<HdrHeader, HdrError> {
    let mut header = HdrHeader {
        programtype: "RGBE".to_string(),
        gamma: 1.0,
        exposure: 1.0,
        ..Default::default()
    };

    let first = reader
        .read_line()
        .ok_or_else(|| HdrError::Read("no header found".to_string()))?;

    let programtype = parse_magic_token(&first)
        .ok_or_else(|| HdrError::Format("bad initial token".to_string()))?;
    header.valid |= RGBE_VALID_PROGRAMTYPE;
    header.programtype = programtype.to_string();
    header.string.push_str(&first);
    header.string.push('\n');

    while let Some(line) = reader.read_line() {
        header.string.push_str(&line);
        header.string.push('\n');

        if line.starts_with('#') {
            header.comments.push_str(&line);
            header.comments.push('\n');
            continue;
        }

        if let Some(gamma) = parse_gamma(&line) {
            header.gamma = gamma;
        }
        if let Some(exposure) = parse_exposure(&line) {
            header.exposure = exposure;
        }
        if let Some(format) = parse_format(&line) {
            header.valid |= RGBE_VALID_FORMAT;
            header.format = format.to_string();
        }
        if let Some((width, height)) = parse_dimensions(&line) {
            header.valid |= RGBE_VALID_DIMENSIONS;
            header.height = height;
            header.width = width;
        }

        if header.valid & RGBE_VALID_FORMAT != 0 && header.valid & RGBE_VALID_DIMENSIONS != 0 {
            break;
        }
    }

    if header.valid & RGBE_VALID_FORMAT == 0 {
        return Err(HdrError::Format("missing format specifier".to_string()));
    }
    if header.valid & RGBE_VALID_DIMENSIONS == 0 {
        return Err(HdrError::Format("missing image size specifier".to_string()));
    }

    Ok(header)
}

/// Matches `/^#\?(\S+)/` and returns the program type.
fn parse_magic_token(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("#?")?;
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    Some(&rest[..end])
}

/// Matches `/^\s*GAMMA\s*=\s*(\d+(\.\d+)?)\s*$/`.
fn parse_gamma(line: &str) -> Option<f32> {
    let rest = line.trim_start().strip_prefix("GAMMA")?;
    let rest = rest.trim_start().strip_prefix('=')?;
    let rest = rest.trim_start();
    let (value, rest) = scan_number(rest)?;
    if rest.trim_end().is_empty() {
        Some(value)
    } else {
        None
    }
}

/// Matches `/^\s*EXPOSURE\s*=\s*(\d+(\.\d+)?)\s*$/`.
fn parse_exposure(line: &str) -> Option<f32> {
    let rest = line.trim_start().strip_prefix("EXPOSURE")?;
    let rest = rest.trim_start().strip_prefix('=')?;
    let rest = rest.trim_start();
    let (value, rest) = scan_number(rest)?;
    if rest.trim_end().is_empty() {
        Some(value)
    } else {
        None
    }
}

/// Matches `/^\s*FORMAT=(\S+)\s*$/`.
///
/// Note that upstream allows **no** whitespace between `FORMAT=` and the
/// value (`(\S+)` must start immediately after `=`).
fn parse_format(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("FORMAT=")?;
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    if rest[end..].trim().is_empty() {
        Some(&rest[..end])
    } else {
        None
    }
}

/// Matches `/^\s*\-Y\s+(\d+)\s+\+X\s+(\d+)\s*$/` and returns `(width, height)`.
fn parse_dimensions(line: &str) -> Option<(u32, u32)> {
    let rest = line.trim_start().strip_prefix("-Y")?;
    let rest = strip_ws1(rest)?;
    let (height, rest) = scan_uint(rest)?;
    let rest = strip_ws1(rest)?;
    let rest = rest.strip_prefix("+X")?;
    let rest = strip_ws1(rest)?;
    let (width, rest) = scan_uint(rest)?;
    if rest.trim_end().is_empty() {
        Some((width, height))
    } else {
        None
    }
}

/// Strips at least one leading whitespace character (upstream `\s+`).
fn strip_ws1(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    if trimmed.len() == s.len() {
        None
    } else {
        Some(trimmed)
    }
}

/// Matches `\d+(\.\d+)?` at the start of `s`.
fn scan_number(s: &str) -> Option<(f32, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        let mut j = i + 1;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j == i + 1 {
            return None;
        }
        i = j;
    }
    let (num, rest) = s.split_at(i);
    Some((num.parse::<f32>().ok()?, rest))
}

/// Matches `\d+` at the start of `s`.
fn scan_uint(s: &str) -> Option<(u32, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let (num, rest) = s.split_at(i);
    Some((num.parse::<u32>().ok()?, rest))
}

/// Decodes the pixel data (upstream `RGBE_ReadPixels_RLE`).
///
/// Returns the raw RGBA bytes: `4 * width * height` in the RLE path, or the
/// whole remaining buffer in the flat path.
fn read_pixels_rle(buffer: &[u8], width: usize, height: usize) -> Result<Vec<u8>, HdrError> {
    let scanline_width = width;

    // Run length encoding is not allowed for narrow/wide scanlines, and the
    // file is not RLE encoded when the marker bytes are absent.
    if !(8..=0x7fff).contains(&scanline_width)
        || buffer.len() < 4
        || buffer[0] != 2
        || buffer[1] != 2
        || buffer[2] & 0x80 != 0
    {
        return Ok(buffer.to_vec());
    }

    let marker_width = (usize::from(buffer[2]) << 8) | usize::from(buffer[3]);
    if scanline_width != marker_width {
        return Err(HdrError::Format("wrong scanline width".to_string()));
    }

    let len = 4usize
        .checked_mul(scanline_width)
        .and_then(|bytes| bytes.checked_mul(height))
        .ok_or_else(|| HdrError::Memory("unable to allocate buffer space".to_string()))?;
    let mut data_rgba: Vec<u8> = Vec::new();
    data_rgba
        .try_reserve_exact(len)
        .map_err(|_| HdrError::Memory("unable to allocate buffer space".to_string()))?;
    data_rgba.resize(len, 0);
    if data_rgba.is_empty() {
        return Err(HdrError::Memory(
            "unable to allocate buffer space".to_string(),
        ));
    }

    let mut offset = 0usize;
    let mut pos = 0usize;
    let ptr_end = 4 * scanline_width;
    let mut scanline_buffer = vec![0u8; ptr_end];
    let mut num_scanlines = height;

    while num_scanlines > 0 && pos < buffer.len() {
        if pos + 4 > buffer.len() {
            return Err(HdrError::Read(String::new()));
        }

        let rgbe_start = [
            buffer[pos],
            buffer[pos + 1],
            buffer[pos + 2],
            buffer[pos + 3],
        ];
        pos += 4;

        if rgbe_start[0] != 2
            || rgbe_start[1] != 2
            || ((usize::from(rgbe_start[2]) << 8) | usize::from(rgbe_start[3])) != scanline_width
        {
            return Err(HdrError::Format("bad rgbe scanline format".to_string()));
        }

        let mut ptr = 0usize;
        while ptr < ptr_end && pos < buffer.len() {
            let mut count = usize::from(buffer[pos]);
            pos += 1;
            let is_encoded_run = count > 128;
            if is_encoded_run {
                count -= 128;
            }

            if count == 0 || ptr + count > ptr_end {
                return Err(HdrError::Format("bad scanline data".to_string()));
            }

            if is_encoded_run {
                // Upstream reads `buffer[pos++]`; an out-of-bounds read yields
                // `undefined`, which `Uint8Array` stores as `0`.
                let byte_value = buffer.get(pos).copied().unwrap_or(0);
                pos += 1;
                for slot in scanline_buffer.iter_mut().take(ptr + count).skip(ptr) {
                    *slot = byte_value;
                }
                ptr += count;
            } else {
                // `subarray` clamps silently in JS.
                let end = (pos + count).min(buffer.len());
                let available = end.saturating_sub(pos);
                scanline_buffer[ptr..ptr + available].copy_from_slice(&buffer[pos..end]);
                ptr += count;
                pos += count;
            }
        }

        // Now convert data from buffer into RGBA: first red, then green,
        // then blue, then exponent (alpha).
        for i in 0..scanline_width {
            data_rgba[offset] = scanline_buffer[i];
            data_rgba[offset + 1] = scanline_buffer[i + scanline_width];
            data_rgba[offset + 2] = scanline_buffer[i + 2 * scanline_width];
            data_rgba[offset + 3] = scanline_buffer[i + 3 * scanline_width];
            offset += 4;
        }

        num_scanlines -= 1;
    }

    Ok(data_rgba)
}

/// Converts RGBA bytes to `f32` (upstream `RGBEByteToRGBFloat`).
fn rgbe_to_float(source: &[u8], num_elements: usize) -> Vec<f32> {
    let mut dest = vec![0.0f32; num_elements * 4];
    for j in 0..num_elements {
        let e = source[j * 4 + 3];
        // JS computes in f64 and stores into a Float32Array.
        let scale = (2.0f64).powf(f64::from(e) - 128.0) / 255.0;
        dest[j * 4] = (f64::from(source[j * 4]) * scale) as f32;
        dest[j * 4 + 1] = (f64::from(source[j * 4 + 1]) * scale) as f32;
        dest[j * 4 + 2] = (f64::from(source[j * 4 + 2]) * scale) as f32;
        dest[j * 4 + 3] = 1.0;
    }
    dest
}

/// Converts RGBA bytes to half-float bit patterns (upstream `RGBEByteToRGBHalf`).
fn rgbe_to_half(source: &[u8], num_elements: usize) -> Vec<u16> {
    let mut dest = vec![0u16; num_elements * 4];
    for j in 0..num_elements {
        let e = source[j * 4 + 3];
        let scale = (2.0f64).powf(f64::from(e) - 128.0) / 255.0;
        // Clamping to 65504, the maximum representable value in float16.
        dest[j * 4] = to_half_float((f64::from(source[j * 4]) * scale).min(65504.0) as f32);
        dest[j * 4 + 1] = to_half_float((f64::from(source[j * 4 + 1]) * scale).min(65504.0) as f32);
        dest[j * 4 + 2] = to_half_float((f64::from(source[j * 4 + 2]) * scale).min(65504.0) as f32);
        dest[j * 4 + 3] = to_half_float(1.0);
    }
    dest
}

/// Returns the read-error code (used by tests to assert error categories).
#[cfg(test)]
const fn read_error_code() -> u8 {
    RGBE_READ_ERROR
}

/// Returns the format-error code (used by tests to assert error categories).
#[cfg(test)]
const fn format_error_code() -> u8 {
    RGBE_FORMAT_ERROR
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal ASCII header for a `width x height` image.
    fn header(width: u32, height: u32) -> String {
        format!(
            "#?RGBE\n# a comment\nGAMMA=1.0\nEXPOSURE=1.0\nFORMAT=32-bit_rle_rgbe\n-Y {height} +X {width}\n"
        )
    }

    /// Appends raw bytes to a header.
    fn with_data(header: &str, data: &[u8]) -> Vec<u8> {
        let mut buf = header.as_bytes().to_vec();
        buf.extend_from_slice(data);
        buf
    }

    fn assert_approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "expected {a}, got {b}");
    }

    #[test]
    fn test_hdr_loader_defaults() {
        let loader = HdrLoader::new();
        assert_eq!(loader.data_type, HdrDataType::HalfFloat);
        assert_eq!(HdrDataType::HalfFloat.as_str(), "HalfFloatType");
        assert_eq!(HdrDataType::Float.as_str(), "FloatType");
        assert_eq!(HdrLoader::default().data_type, HdrDataType::HalfFloat);
        let loader = loader.set_data_type(HdrDataType::Float);
        assert_eq!(loader.data_type, HdrDataType::Float);
    }

    #[test]
    fn test_hdr_header_parse() {
        let buffer = with_data(&header(2, 2), &[]);
        let doc = HdrLoader::new().parse(&buffer).unwrap();
        assert_eq!(doc.width, 2);
        assert_eq!(doc.height, 2);
        assert_eq!(doc.gamma, 1.0);
        assert_eq!(doc.exposure, 1.0);
        assert!(doc.header.starts_with("#?RGBE\n"));
        assert!(doc.header.contains("FORMAT=32-bit_rle_rgbe\n"));
        assert_eq!(doc.data_type, HdrDataType::HalfFloat);
        assert_eq!(doc.pixel_count(), 0);
        assert_eq!(doc.color_space(), three_math::ColorSpace::LinearSrgb);
        assert!(doc.flip_y());
        assert!(!doc.generate_mipmaps());
    }

    #[test]
    fn test_hdr_header_comments_and_exposure() {
        let text = "#?RGBE\n# comment one\n# comment two\nGAMMA=2.2\nEXPOSURE=0.5\nFORMAT=32-bit_rle_rgbe\n-Y 1 +X 1\n";
        let doc = HdrLoader::new().parse(text.as_bytes()).unwrap();
        assert_approx(doc.gamma, 2.2);
        assert_approx(doc.exposure, 0.5);
        assert!(doc.header.contains("# comment one\n"));
    }

    #[test]
    fn test_hdr_magic_token_variants() {
        assert_eq!(parse_magic_token("#?RGBE"), Some("RGBE"));
        assert_eq!(parse_magic_token("#?RADIANCE rest"), Some("RADIANCE"));
        assert_eq!(parse_magic_token("#?"), None);
        assert_eq!(parse_magic_token("#? RGBE"), None);
        assert_eq!(parse_magic_token("RGBE"), None);
    }

    #[test]
    fn test_hdr_dimensions_regex() {
        assert_eq!(parse_dimensions("-Y 2 +X 3"), Some((3, 2)));
        assert_eq!(parse_dimensions("  -Y 10   +X 20  "), Some((20, 10)));
        assert_eq!(parse_dimensions("-Y 2 +X 3 "), Some((3, 2)));
        assert_eq!(parse_dimensions("-Y 2 +X "), None);
        assert_eq!(parse_dimensions("-Y2 +X 3"), None);
        assert_eq!(parse_dimensions("-Y 2 +X3"), None);
        assert_eq!(parse_dimensions("+Y 2 +X 3"), None);
    }

    #[test]
    fn test_hdr_gamma_exposure_format_regex() {
        assert_approx(parse_gamma("GAMMA=1.0").unwrap(), 1.0);
        assert_approx(parse_gamma("  GAMMA = 2.2  ").unwrap(), 2.2);
        assert_approx(parse_gamma("GAMMA=2").unwrap(), 2.0);
        assert_eq!(parse_gamma("GAMMA="), None);
        assert_eq!(parse_gamma("GAMMA=1."), None);
        assert_eq!(parse_gamma("GAMMA=1.0 extra"), None);
        assert_approx(parse_exposure("EXPOSURE=0.25").unwrap(), 0.25);
        assert_eq!(parse_exposure("EXPOSURE"), None);
        assert_eq!(
            parse_format("FORMAT=32-bit_rle_rgbe"),
            Some("32-bit_rle_rgbe")
        );
        assert_eq!(
            parse_format("  FORMAT=32-bit_rle_rgbe  "),
            Some("32-bit_rle_rgbe")
        );
        assert_eq!(parse_format("FORMAT="), None);
        assert_eq!(parse_format("FORMAT=a b"), None);
    }

    #[test]
    fn test_hdr_no_header() {
        let err = HdrLoader::new().parse(&[]).unwrap_err();
        assert!(matches!(err, HdrError::Read(_)));
        assert!(err.to_string().contains("no header found"));
    }

    #[test]
    fn test_hdr_bad_initial_token() {
        let err = HdrLoader::new().parse(b"RGBE\n").unwrap_err();
        assert!(matches!(err, HdrError::Format(_)));
        assert!(err.to_string().contains("bad initial token"));
    }

    #[test]
    fn test_hdr_missing_format() {
        let text = "#?RGBE\n-Y 1 +X 1\n";
        let err = HdrLoader::new().parse(text.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("missing format specifier"));
    }

    #[test]
    fn test_hdr_missing_dimensions() {
        let text = "#?RGBE\nFORMAT=32-bit_rle_rgbe\n";
        let err = HdrLoader::new().parse(text.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("missing image size specifier"));
    }

    #[test]
    fn test_hdr_flat_decode_float() {
        // width < 8 -> flat path. 2x2 pixels, exponent 128 -> scale 1/255.
        let data: [u8; 16] = [
            255, 0, 0, 128, // r = 1
            0, 255, 0, 128, // g = 1
            0, 0, 255, 128, // b = 1
            128, 128, 128, 128, // 0.5
        ];
        let buffer = with_data(&header(2, 2), &data);
        let loader = HdrLoader::new().set_data_type(HdrDataType::Float);
        let doc = loader.parse(&buffer).unwrap();
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 16);
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.0);
        assert_approx(rgba[2], 0.0);
        assert_approx(rgba[3], 1.0);
        assert_approx(rgba[4], 0.0);
        assert_approx(rgba[5], 1.0);
        assert_approx(rgba[10], 1.0);
        assert_approx(rgba[12], 128.0 / 255.0);
        assert_approx(rgba[15], 1.0);
    }

    #[test]
    fn test_hdr_flat_decode_half() {
        let data: [u8; 8] = [255, 0, 0, 128, 0, 0, 0, 128];
        let buffer = with_data(&header(2, 1), &data);
        let doc = HdrLoader::new().parse(&buffer).unwrap();
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half.len(), 8);
        assert_eq!(half[0], to_half_float(1.0));
        assert_eq!(half[3], to_half_float(1.0));
        assert_eq!(half[4], to_half_float(0.0));
        assert_eq!(doc.to_rgba_f32()[0], 1.0);
    }

    #[test]
    fn test_hdr_exponent_scaling() {
        // exponent 129 -> scale 2/255
        let data: [u8; 4] = [255, 0, 0, 129];
        let buffer = with_data(&header(1, 1), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        assert_approx(doc.to_rgba_f32()[0], 2.0);
    }

    #[test]
    fn test_hdr_flat_num_elements_quirk() {
        // Flat path: numElements = data.len() / 4, not width * height.
        let data = [255u8, 0, 0, 128, 255, 0, 0, 128];
        let buffer = with_data(&header(1, 1), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        assert_eq!(doc.width, 1);
        assert_eq!(doc.height, 1);
        assert_eq!(doc.pixel_count(), 2);
        assert_eq!(doc.to_rgba_f32().len(), 8);
    }

    #[test]
    fn test_hdr_rle_decode() {
        // 8x1 RLE scanline: marker [2,2,0,8], then 4 runs of 8.
        let data: [u8; 12] = [
            2, 2, 0, 8, // scanline marker
            136, 255, // 8 x 255 (red)
            136, 0, // 8 x 0   (green)
            136, 0, // 8 x 0   (blue)
            136, 128, // 8 x 128 (exponent)
        ];
        let buffer = with_data(&header(8, 1), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 32);
        for pixel in 0..8 {
            assert_approx(rgba[pixel * 4], 1.0);
            assert_approx(rgba[pixel * 4 + 1], 0.0);
            assert_approx(rgba[pixel * 4 + 2], 0.0);
            assert_approx(rgba[pixel * 4 + 3], 1.0);
        }
    }

    #[test]
    fn test_hdr_rle_literal_run() {
        // 8x1: literal run of 8 red values, then runs for g/b/e.
        let data: [u8; 19] = [
            2, 2, 0, 8, // marker
            8, 1, 2, 3, 4, 5, 6, 7, 8, // literal run of 8
            136, 0, // green
            136, 0, // blue
            136, 128, // exponent
        ];
        let buffer = with_data(&header(8, 1), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        let scale = 1.0 / 255.0;
        for i in 0..8 {
            assert_approx(rgba[i * 4], (i as f32 + 1.0) * scale);
        }
    }

    #[test]
    fn test_hdr_rle_wrong_scanline_width() {
        let data: [u8; 4] = [2, 2, 0, 4];
        let buffer = with_data(&header(8, 1), &data);
        let err = HdrLoader::new().parse(&buffer).unwrap_err();
        assert!(err.to_string().contains("wrong scanline width"));
    }

    #[test]
    fn test_hdr_rle_bad_scanline_format() {
        // 8x2: first scanline OK, second has a bad marker.
        let mut data = vec![2u8, 2, 0, 8, 136, 1, 136, 2, 136, 3, 136, 128];
        data.extend_from_slice(&[3, 3, 0, 8]);
        let buffer = with_data(&header(8, 2), &data);
        let err = HdrLoader::new().parse(&buffer).unwrap_err();
        assert!(err.to_string().contains("bad rgbe scanline format"));
    }

    #[test]
    fn test_hdr_rle_bad_scanline_data() {
        // count == 0 is invalid.
        let data: [u8; 6] = [2, 2, 0, 8, 0, 1];
        let buffer = with_data(&header(8, 1), &data);
        let err = HdrLoader::new().parse(&buffer).unwrap_err();
        assert!(err.to_string().contains("bad scanline data"));
    }

    #[test]
    fn test_hdr_rle_truncated_leaves_zeros() {
        // Only one scanline of a 8x2 image: second scanline stays zero.
        let data: [u8; 12] = [2, 2, 0, 8, 136, 255, 136, 0, 136, 0, 136, 128];
        let buffer = with_data(&header(8, 2), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 64);
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[32], 0.0);
    }

    #[test]
    fn test_hdr_rle_multi_scanline() {
        // 8x2, two full scanlines with different values.
        let mut data = vec![2u8, 2, 0, 8, 136, 255, 136, 0, 136, 0, 136, 128];
        data.extend_from_slice(&[2, 2, 0, 8, 136, 0, 136, 255, 136, 0, 136, 128]);
        let buffer = with_data(&header(8, 2), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[32], 0.0);
        assert_approx(rgba[33], 1.0);
    }

    #[test]
    fn test_hdr_half_float_clamping() {
        // exponent 255 -> huge scale; values must clamp to 65504.
        let data: [u8; 4] = [255, 255, 255, 255];
        let buffer = with_data(&header(1, 1), &data);
        let doc = HdrLoader::new().parse(&buffer).unwrap();
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half[0], to_half_float(65504.0));
        assert_eq!(half[3], to_half_float(1.0));
    }

    #[test]
    fn test_hdr_error_codes() {
        assert_eq!(read_error_code(), 1);
        assert_eq!(format_error_code(), 3);
    }

    #[test]
    fn test_hdr_load_from_file() {
        let dir = std::env::temp_dir().join(format!("three_rs_hdr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.hdr");
        let data: [u8; 4] = [255, 0, 0, 128];
        std::fs::write(&path, with_data(&header(1, 1), &data)).unwrap();
        let doc = HdrLoader::new().load(path.to_str().unwrap()).unwrap();
        assert_eq!(doc.width, 1);
        assert_eq!(doc.height, 1);
        assert_approx(doc.to_rgba_f32()[0], 1.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_hdr_load_missing_file() {
        let err = HdrLoader::new()
            .load("C:\\definitely\\not\\here.hdr")
            .unwrap_err();
        assert!(matches!(err, HdrError::Io(_)));
    }

    #[test]
    fn test_hdr_data_accessors() {
        let data = HdrData::Float(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(data.len(), 4);
        assert!(!data.is_empty());
        assert_eq!(data.as_f32(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(data.as_u16(), None);

        let data = HdrData::Half(vec![0x3c00]);
        assert_eq!(data.len(), 1);
        assert_eq!(data.as_f32(), None);
        assert_eq!(data.as_u16(), Some(&[0x3c00][..]));

        let empty = HdrData::Float(Vec::new());
        assert!(empty.is_empty());
    }

    #[test]
    fn test_hdr_format_rejects_leading_space() {
        // Upstream `/^\s*FORMAT=(\S+)\s*$/` has no `\s*` after `=`.
        assert_eq!(parse_format("FORMAT= 32-bit_rle_rgbe"), None);
        assert_eq!(parse_format("FORMAT=\t32-bit_rle_rgbe"), None);
        assert_eq!(
            parse_format("FORMAT=32-bit_rle_rgbe"),
            Some("32-bit_rle_rgbe")
        );
        assert_eq!(
            parse_format("  FORMAT=32-bit_rle_rgbe  "),
            Some("32-bit_rle_rgbe")
        );
    }

    #[test]
    fn test_hdr_rle_truncated_encoded_run_fills_zero() {
        // Marker + an encoded-run count with no value byte. Upstream reads
        // `buffer[pos++]` out of bounds -> `undefined` -> 0.
        let data: [u8; 5] = [2, 2, 0, 8, 136];
        let buffer = with_data(&header(8, 1), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 32);
        for pixel in 0..8 {
            assert_approx(rgba[pixel * 4], 0.0);
            assert_approx(rgba[pixel * 4 + 1], 0.0);
            assert_approx(rgba[pixel * 4 + 2], 0.0);
            assert_approx(rgba[pixel * 4 + 3], 1.0);
        }
    }

    #[test]
    fn test_hdr_flat_path_for_wide_scanline() {
        // `width > 0x7fff` always takes the flat path, even when the first
        // bytes look like an RLE marker.
        let data: [u8; 4] = [255, 0, 0, 128];
        let buffer = with_data(&header(0x8000, 0), &data);
        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        assert_eq!(doc.width, 0x8000);
        assert_eq!(doc.height, 0);
        // Flat path: numElements = data.len() / 4 = 1.
        assert_eq!(doc.pixel_count(), 1);
        assert_approx(doc.to_rgba_f32()[0], 1.0);
        assert_approx(doc.to_rgba_f32()[3], 1.0);
    }

    #[test]
    fn test_hdr_texture_metadata() {
        let buffer = with_data(&header(1, 1), &[255, 0, 0, 128]);
        let doc = HdrLoader::new().parse(&buffer).unwrap();
        assert_eq!(doc.min_filter(), three_materials::TextureFilter::Linear);
        assert_eq!(doc.mag_filter(), three_materials::TextureFilter::Linear);
        assert_eq!(doc.color_space(), three_math::ColorSpace::LinearSrgb);
        assert!(doc.flip_y());
        assert!(!doc.generate_mipmaps());
    }

    /// Acceptance test: end-to-end RGBE decode of an 8x2 RLE image.
    ///
    /// Scanline 0 is `(255, 0, 0, 128)` repeated (red, exponent 128), scanline
    /// 1 is `(128, 64, 32, 129)` repeated (exponent 129 -> scale `2/255`).
    #[test]
    fn rgbe_decode() {
        let mut data: Vec<u8> = vec![2, 2, 0, 8, 136, 255, 136, 0, 136, 0, 136, 128];
        data.extend_from_slice(&[2, 2, 0, 8, 136, 128, 136, 64, 136, 32, 136, 129]);
        let buffer = with_data(&header(8, 2), &data);

        let doc = HdrLoader::new()
            .set_data_type(HdrDataType::Float)
            .parse(&buffer)
            .unwrap();
        assert_eq!(doc.width, 8);
        assert_eq!(doc.height, 2);
        assert_eq!(doc.pixel_count(), 16);
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 64);
        // First pixel of scanline 0.
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.0);
        assert_approx(rgba[2], 0.0);
        assert_approx(rgba[3], 1.0);
        // Last pixel of scanline 0.
        assert_approx(rgba[28], 1.0);
        // First pixel of scanline 1 (exponent 129 -> scale 2/255).
        assert_approx(rgba[32], 256.0 / 255.0);
        assert_approx(rgba[33], 128.0 / 255.0);
        assert_approx(rgba[34], 64.0 / 255.0);
        assert_approx(rgba[35], 1.0);

        // The half-float path produces the same values (exact bit patterns).
        let doc = HdrLoader::new().parse(&buffer).unwrap();
        assert_eq!(doc.data_type, HdrDataType::HalfFloat);
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half.len(), 64);
        assert_eq!(half[0], to_half_float(1.0));
        assert_eq!(half[3], to_half_float(1.0));
        assert_eq!(half[32], to_half_float(256.0 / 255.0));
        assert_eq!(half[33], to_half_float(128.0 / 255.0));
        assert_eq!(half[34], to_half_float(64.0 / 255.0));
        assert_eq!(half[35], to_half_float(1.0));
        assert_approx(doc.to_rgba_f32()[0], 1.0);
    }

    #[test]
    fn test_hdr_huge_dimensions_return_memory_error() {
        // RLE marker for width 0x7fff with an enormous height: the old
        // `vec![0u8; 4 * width * height]` requested ~562 TB and could abort.
        let mut buffer = header(0x7fff, u32::MAX).into_bytes();
        buffer.extend_from_slice(&[2, 2, 0x7f, 0xff]);
        match HdrLoader::new().parse(&buffer) {
            Ok(doc) => assert_eq!(doc.width, 0x7fff),
            Err(HdrError::Memory(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
}
