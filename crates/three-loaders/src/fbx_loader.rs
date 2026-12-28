//! FBX loader — 1:1 port of `examples/jsm/loaders/FBXLoader.js`.
//!
//! Supports both the **binary** format (FBX 7.1+, magic `Kaydara FBX Binary
//! \x00\x1a\x00`, version ≥ 6400, Zlib-compressed property arrays) and the
//! **ASCII** format (version ≥ 7000). The parsed tree is then turned into a
//! `three-core::Scene` plus `AnimationClip`s.
//!
//! # Pipeline
//!
//! 1. [`parse_binary`] / [`parse_ascii`] build a generic [`FbxNode`] tree.
//! 2. [`FbxLoader::parse`] runs the tree parser: connections → images →
//!    textures → materials → deformers → geometry → models → animations.
//! 3. The result is an [`FbxDocument`] holding the [`Scene`], the
//!    [`SkeletonStore`] and the [`AnimationClip`]s.
//!
//! # Zlib
//!
//! The workspace has no zlib dependency, so the binary parser carries a
//! self-contained RFC 1950/1951 decompressor ([`zlib`]) sufficient for the
//! Zlib-compressed property arrays used by FBX 7.1+.
//!
//! # Known limitations (documented upstream too)
//!
//! * NURBS curves are evaluated with a self-contained Cox–de Boor
//!   implementation (upstream uses `NURBSCurve.js`).
//! * Embedded `Video.Content` images are decoded with the `image` crate when
//!   possible; external texture files are left to the caller.
//! * Orthographic cameras fall back to `Object3D` (upstream warns and does the
//!   same).
//! * Deep / animation-stack features not exercised by the upstream tests are
//!   parsed but may be incomplete.
//!
//! ```
//! use three_loaders::fbx_loader::FbxLoader;
//! let loader = FbxLoader::new();
//! assert!(!loader.trim_animation_clips);
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use thiserror::Error;
use three_animation::{
    AnimationClip, Bone, KeyframeTrack, NumberKeyframeTrack, QuaternionKeyframeTrack, Skeleton,
    SkeletonStore, VectorKeyframeTrack,
};
use three_core::{
    Camera, CameraHandle, CameraKind, Light, LightKind, MaterialHandle, Mesh, Object3D,
    ObjectHandle, ObjectKind, Scene, TextureHandle, World,
};
use three_geometries::{Attribute, BufferGeometry};
use three_lights::{AmbientLight, DirectionalLight, PointLight, SpotLight};
use three_materials::{
    DataTexture, LineBasicMaterial, LineBasicMaterialParameters, MeshLambertMaterial,
    MeshLambertMaterialParameters, MeshPhongMaterial, MeshPhongMaterialParameters, PixelFormat,
    PixelType, Texture, TextureData, TextureFilter, TextureMapping, Wrapping,
};
use three_math::{
    from_half_float, deg_to_rad, Color, ColorManagement, ColorSpace, Euler, EulerOrder, Matrix3,
    Matrix4, Quaternion, Vector2, Vector3, Vector4,
};

/// Error type for [`FbxLoader`].
///
/// Mirrors the upstream `THREE.FBXLoader: …` messages plus IO errors.
#[derive(Debug, Error)]
pub enum FbxError {
    /// Upstream `THREE.FBXLoader: …` parse / unsupported-feature error.
    #[error("THREE.FBXLoader: {0}")]
    Parse(String),
    /// File system error while reading a URL.
    #[error("THREE.FBXLoader: io error: {0}")]
    Io(#[from] std::io::Error),
    /// Image decode error for embedded `Video.Content` blobs.
    #[error("THREE.FBXLoader: image decode error: {0}")]
    Image(String),
}

/// Result type alias for FBX operations.
pub type FbxResult<T> = Result<T, FbxError>;

/// Self-contained zlib (RFC 1950) / DEFLATE (RFC 1951) decompressor.
///
/// Only decompression is implemented, which is all the FBX binary format
/// needs. Fixed and dynamic Huffman blocks, stored blocks, and the Adler-32
/// trailer are all supported.
mod zlib {
    const LENGTH_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LENGTH_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CODE_LENGTH_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    /// Decompresses a zlib stream (header + DEFLATE + Adler-32).
    pub fn decompress(input: &[u8]) -> Result<Vec<u8>, String> {
        if input.len() < 2 {
            return Err("zlib: stream too short".to_string());
        }
        let cmf = input[0];
        let flg = input[1];
        if cmf & 0x0f != 8 {
            return Err("zlib: unsupported compression method".to_string());
        }
        if cmf & 0xf0 > 0x70 {
            return Err("zlib: invalid window size".to_string());
        }
        if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
            return Err("zlib: invalid header check bits".to_string());
        }
        if flg & 0x20 != 0 {
            return Err("zlib: preset dictionary unsupported".to_string());
        }

        let mut reader = BitReader::new(&input[2..]);
        let mut out: Vec<u8> = Vec::new();
        loop {
            let bfinal = reader.bits(1)?;
            let btype = reader.bits(2)?;
            match btype {
                0 => inflate_stored(&mut reader, &mut out)?,
                1 => {
                    let (lit, dist) = fixed_tables();
                    inflate_codes(&mut reader, &mut out, &lit, &dist)?;
                }
                2 => {
                    let (lit, dist) = inflate_dynamic_tables(&mut reader)?;
                    inflate_codes(&mut reader, &mut out, &lit, &dist)?;
                }
                _ => return Err("zlib: invalid block type".to_string()),
            }
            if bfinal == 1 {
                break;
            }
        }

        // Adler-32 (big-endian) follows the DEFLATE stream.
        reader.align_byte();
        let buffered = (reader.bit_count / 8) as usize;
        let adler_start = reader.pos.saturating_sub(buffered);
        let trailer = &input[2 + adler_start..];
        if trailer.len() >= 4 {
            let expected =
                u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
            let actual = adler32(&out);
            if expected != actual {
                return Err("zlib: Adler-32 mismatch".to_string());
            }
        }

        Ok(out)
    }

    /// Adler-32 checksum (RFC 1950).
    fn adler32(data: &[u8]) -> u32 {
        const MOD_ADLER: u32 = 65521;
        let mut a = 1u32;
        let mut b = 0u32;
        for chunk in data.chunks(5552) {
            for &byte in chunk {
                a += u32::from(byte);
                b += a;
            }
            a %= MOD_ADLER;
            b %= MOD_ADLER;
        }
        (b << 16) | a
    }

    /// LSB-first bit reader.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        bit_buf: u32,
        bit_count: u32,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0, bit_buf: 0, bit_count: 0 }
        }

        fn ensure(&mut self, n: u32) -> Result<(), String> {
            while self.bit_count < n {
                let byte = *self
                    .data
                    .get(self.pos)
                    .ok_or_else(|| "zlib: unexpected end of stream".to_string())?;
                self.pos += 1;
                self.bit_buf |= u32::from(byte) << self.bit_count;
                self.bit_count += 8;
            }
            Ok(())
        }

        fn bits(&mut self, n: u32) -> Result<u32, String> {
            if n == 0 {
                return Ok(0);
            }
            self.ensure(n)?;
            let value = self.bit_buf & ((1u32 << n) - 1);
            self.bit_buf >>= n;
            self.bit_count -= n;
            Ok(value)
        }

        fn align_byte(&mut self) {
            let drop = self.bit_count % 8;
            self.bit_buf >>= drop;
            self.bit_count -= drop;
        }
    }

    /// Canonical Huffman table. `table[len][code] == symbol`, `u16::MAX` empty.
    struct Huffman {
        table: Vec<Vec<u16>>,
        max_len: usize,
    }

    impl Huffman {
        fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
            let mut bl_count = [0u32; 16];
            let mut max_len = 0usize;
            for &len in lengths {
                let len = len as usize;
                if len > 15 {
                    return Err("zlib: invalid code length".to_string());
                }
                bl_count[len] += 1;
                max_len = max_len.max(len);
            }
            if max_len == 0 {
                return Ok(Self { table: Vec::new(), max_len: 0 });
            }
            bl_count[0] = 0;
            let mut next_code = [0u32; 16];
            let mut code = 0u32;
            for bits in 1..16 {
                code = (code + bl_count[bits - 1]) << 1;
                next_code[bits] = code;
            }
            let mut table = vec![vec![u16::MAX; 1usize << max_len]; max_len + 1];
            for (sym, &len) in lengths.iter().enumerate() {
                let len = len as usize;
                if len == 0 {
                    continue;
                }
                let c = next_code[len];
                next_code[len] += 1;
                if c as usize >= table[len].len() {
                    return Err("zlib: invalid Huffman code".to_string());
                }
                table[len][c as usize] = sym as u16;
            }
            Ok(Self { table, max_len })
        }

        fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
            if self.max_len == 0 {
                return Err("zlib: empty Huffman table".to_string());
            }
            let mut code = 0usize;
            for len in 1..=self.max_len {
                code = (code << 1) | reader.bits(1)? as usize;
                let sym = self.table[len][code];
                if sym != u16::MAX {
                    return Ok(sym);
                }
            }
            Err("zlib: invalid Huffman code".to_string())
        }
    }

    /// Builds the fixed Huffman tables (RFC 1951 §3.2.6).
    fn fixed_tables() -> (Huffman, Huffman) {
        let mut lit_lengths = [0u8; 288];
        for (i, len) in lit_lengths.iter_mut().enumerate() {
            *len = if i < 144 {
                8
            } else if i < 256 {
                9
            } else if i < 280 {
                7
            } else {
                8
            };
        }
        let lit = Huffman::from_lengths(&lit_lengths)
            .expect("fixed literal/length Huffman table is valid");
        let dist = Huffman::from_lengths(&[5u8; 30])
            .expect("fixed distance Huffman table is valid");
        (lit, dist)
    }

    /// Reads a stored (uncompressed) block.
    fn inflate_stored(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        reader.align_byte();
        let len = reader.bits(16)?;
        let nlen = reader.bits(16)?;
        if len != (!nlen & 0xffff) {
            return Err("zlib: stored block length mismatch".to_string());
        }
        for _ in 0..len {
            out.push(reader.bits(8)? as u8);
        }
        Ok(())
    }

    /// Reads the dynamic Huffman tables of a block.
    fn inflate_dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), String> {
        let hlit = reader.bits(5)? as usize + 257;
        let hdist = reader.bits(5)? as usize + 1;
        let hclen = reader.bits(4)? as usize + 4;

        let mut cl_lengths = [0u8; 19];
        for &index in CODE_LENGTH_ORDER.iter().take(hclen) {
            cl_lengths[index] = reader.bits(3)? as u8;
        }
        let cl_table = Huffman::from_lengths(&cl_lengths)?;

        let total = hlit + hdist;
        let mut lengths = vec![0u8; total];
        let mut i = 0usize;
        while i < total {
            let sym = cl_table.decode(reader)?;
            match sym {
                0..=15 => {
                    lengths[i] = sym as u8;
                    i += 1;
                }
                16 => {
                    if i == 0 {
                        return Err("zlib: repeat with no previous length".to_string());
                    }
                    let prev = lengths[i - 1];
                    let repeat = 3 + reader.bits(2)? as usize;
                    if i + repeat > total {
                        return Err("zlib: code length repeat overflow".to_string());
                    }
                    for slot in lengths.iter_mut().take(i + repeat).skip(i) {
                        *slot = prev;
                    }
                    i += repeat;
                }
                17 => {
                    let repeat = 3 + reader.bits(3)? as usize;
                    if i + repeat > total {
                        return Err("zlib: code length repeat overflow".to_string());
                    }
                    i += repeat;
                }
                18 => {
                    let repeat = 11 + reader.bits(7)? as usize;
                    if i + repeat > total {
                        return Err("zlib: code length repeat overflow".to_string());
                    }
                    i += repeat;
                }
                _ => return Err("zlib: invalid code length symbol".to_string()),
            }
        }

        let lit = Huffman::from_lengths(&lengths[..hlit])?;
        let dist = Huffman::from_lengths(&lengths[hlit..])?;
        Ok((lit, dist))
    }

    /// Decodes the literal/length/distance codes of a block.
    fn inflate_codes(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        lit: &Huffman,
        dist: &Huffman,
    ) -> Result<(), String> {
        loop {
            let sym = lit.decode(reader)?;
            if sym < 256 {
                out.push(sym as u8);
            } else if sym == 256 {
                return Ok(());
            } else {
                let index = usize::from(sym) - 257;
                if index >= LENGTH_BASE.len() {
                    return Err("zlib: invalid length symbol".to_string());
                }
                let len = usize::from(LENGTH_BASE[index])
                    + reader.bits(u32::from(LENGTH_EXTRA[index]))? as usize;
                let dsym = usize::from(dist.decode(reader)?);
                if dsym >= DIST_BASE.len() {
                    return Err("zlib: invalid distance symbol".to_string());
                }
                let distance = usize::from(DIST_BASE[dsym])
                    + reader.bits(u32::from(DIST_EXTRA[dsym]))? as usize;
                if distance > out.len() {
                    return Err("zlib: distance too far back".to_string());
                }
                let start = out.len() - distance;
                for i in 0..len {
                    let byte = out[start + i];
                    out.push(byte);
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::decompress;

        /// Encodes a zlib stream with a stored (uncompressed) block.
        fn stored_zlib(data: &[u8]) -> Vec<u8> {
            let mut out = vec![0x78u8, 0x01];
            out.push(0x01); // BFINAL=1, BTYPE=00
            let len = data.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(data);
            let mut a = 1u32;
            let mut b = 0u32;
            for &byte in data {
                a += u32::from(byte);
                b += a;
            }
            a %= 65521;
            b %= 65521;
            out.extend_from_slice(&((b << 16) | a).to_be_bytes());
            out
        }

        #[test]
        fn test_zlib_stored_roundtrip() {
            for data in [&[][..], &[0u8][..], &[1, 2, 3][..], &b"hello world"[..]] {
                let compressed = stored_zlib(data);
                assert_eq!(decompress(&compressed).unwrap(), data);
            }
        }

        #[test]
        fn test_zlib_rejects_bad_header() {
            assert!(decompress(&[]).is_err());
            assert!(decompress(&[0x78]).is_err());
            assert!(decompress(&[0x00, 0x00]).is_err());
            assert!(decompress(&[0x78, 0x00]).is_err());
        }

        #[test]
        fn test_zlib_rejects_bad_adler() {
            let mut compressed = stored_zlib(b"abc");
            let last = compressed.len() - 1;
            compressed[last] ^= 0xff;
            assert!(decompress(&compressed).is_err());
        }

        #[test]
        fn test_zlib_fixed_huffman() {
            // A fixed-Huffman stream for "hello" produced by Python's zlib.
            let compressed: [u8; 15] = [
                0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
            ];
            assert_eq!(decompress(&compressed).unwrap(), b"hello");
        }
    }
}

/// A single FBX property value (upstream `propertyList` entry).
///
/// The binary format encodes these with the type codes `C`/`D`/`F`/`I`/`L`/
/// `R`/`S`/`Y` and the array codes `b`/`c`/`d`/`f`/`i`/`l`; the ASCII format
/// parses everything into numbers, strings or arrays.
#[derive(Debug, Clone, PartialEq)]
pub enum FbxValue {
    /// Boolean (`C`).
    Bool(bool),
    /// 16-bit integer (`Y`).
    I16(i16),
    /// 32-bit integer (`I`, `i`).
    I32(i32),
    /// 64-bit integer (`L`, `l`).
    I64(i64),
    /// 32-bit float (`F`, `f`).
    F32(f32),
    /// 64-bit float (`D`, `d`).
    F64(f64),
    /// String (`S`).
    String(String),
    /// Raw bytes (`R`).
    Bytes(Vec<u8>),
    /// Boolean array (`b`, `c`).
    BoolArray(Vec<bool>),
    /// 32-bit integer array (`i`).
    I32Array(Vec<i32>),
    /// 64-bit integer array (`l`).
    I64Array(Vec<i64>),
    /// 32-bit float array (`f`).
    F32Array(Vec<f32>),
    /// 64-bit float array (`d`).
    F64Array(Vec<f64>),
}

impl FbxValue {
    /// Returns the value as a `bool`, if it is one.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value as an `i64`, if it is an integer.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I16(v) => Some(i64::from(*v)),
            Self::I32(v) => Some(i64::from(*v)),
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value as an `f64`, if it is numeric.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(f64::from(*v)),
            Self::F64(v) => Some(*v),
            Self::I16(v) => Some(f64::from(*v)),
            Self::I32(v) => Some(f64::from(*v)),
            Self::I64(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// Returns the value as a `&str`, if it is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    /// Returns `true` for any array variant.
    #[must_use]
    pub fn is_array(&self) -> bool {
        matches!(
            self,
            Self::BoolArray(_)
                | Self::I32Array(_)
                | Self::I64Array(_)
                | Self::F32Array(_)
                | Self::F64Array(_)
        )
    }

    /// Returns the value as a `f64` slice, converting integer arrays.
    ///
    /// Returns `None` for non-array values.
    #[must_use]
    pub fn as_f64_array(&self) -> Option<Vec<f64>> {
        match self {
            Self::F64Array(v) => Some(v.iter().copied().collect()),
            Self::F32Array(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::I64Array(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::I32Array(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::BoolArray(v) => Some(v.iter().map(|&x| f64::from(u8::from(x))).collect()),
            _ => None,
        }
    }

    /// Returns the value as an `i64` slice, converting float arrays.
    ///
    /// Returns `None` for non-array values.
    #[must_use]
    pub fn as_i64_array(&self) -> Option<Vec<i64>> {
        match self {
            Self::I64Array(v) => Some(v.clone()),
            Self::I32Array(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::F64Array(v) => Some(v.iter().map(|&x| x as i64).collect()),
            Self::F32Array(v) => Some(v.iter().map(|&x| i64::from(x as i32)).collect()),
            Self::BoolArray(v) => Some(v.iter().map(|&x| i64::from(u8::from(x))).collect()),
            _ => None,
        }
    }
}

/// A flattened `Properties70` entry (upstream `{ type, type2, flag, value }`).
#[derive(Debug, Clone, PartialEq)]
pub struct FbxProp {
    /// The property type name (`"Color"`, `"Lcl_Translation"`, …).
    pub type_: String,
    /// The secondary type name.
    pub type2: String,
    /// The flag string (`"A"`, `"A+"`, …).
    pub flag: String,
    /// The property value.
    pub value: FbxValue,
}

/// A node in the generic FBX tree.
///
/// Both the binary and ASCII parsers normalise into this shape:
///
/// * `property_list` — the raw property list (binary) or the `a:` value
///   (ASCII);
/// * `children` — sub-nodes, in file order;
/// * `properties` — flattened `Properties70` entries;
/// * `connections` — `Connections.C` rows (`[from, to, relationship, …]`);
/// * `named` — ASCII named string properties (`Version`, `ObjectName`, …).
#[derive(Debug, Clone, Default)]
pub struct FbxNode {
    /// The node name (`"Model"`, `"Vertices"`, …).
    pub name: String,
    /// The numeric object id, if any.
    pub id: Option<i64>,
    /// The `attrName` (second constructor argument).
    pub attr_name: Option<String>,
    /// The `attrType` (third constructor argument).
    pub attr_type: Option<String>,
    /// The raw property list.
    pub property_list: Vec<FbxValue>,
    /// Sub-nodes, in file order.
    pub children: Vec<FbxNode>,
    /// Flattened `Properties70` entries.
    pub properties: Vec<(String, FbxProp)>,
    /// `Connections.C` rows.
    pub connections: Vec<Vec<FbxValue>>,
    /// ASCII named string properties.
    pub named: Vec<(String, FbxValue)>,
    /// Whether this node is a single-property node (binary).
    pub single_property: bool,
}

impl FbxNode {
    /// Returns the first direct child named `name`.
    #[must_use]
    pub fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|child| child.name == name)
    }

    /// Returns all direct children named `name`.
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a FbxNode> {
        self.children.iter().filter(move |child| child.name == name)
    }

    /// Returns the number of direct children.
    #[must_use]
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Returns a flattened `Properties70` entry.
    #[must_use]
    pub fn prop(&self, name: &str) -> Option<&FbxProp> {
        self.properties
            .iter()
            .find(|(prop_name, _)| prop_name == name)
            .map(|(_, prop)| prop)
    }

    /// Returns the value of a flattened property.
    #[must_use]
    pub fn prop_value(&self, name: &str) -> Option<&FbxValue> {
        self.prop(name).map(|prop| &prop.value)
    }

    /// Returns a named ASCII property or a single-property child.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&FbxValue> {
        if let Some((_, value)) = self.named.iter().find(|(n, _)| n == name) {
            return Some(value);
        }
        if let Some(child) = self.child(name) {
            if child.single_property {
                return child.property_list.first();
            }
        }
        None
    }

    /// Returns a string property (named, single-property child, or `attrName`).
    #[must_use]
    pub fn string(&self, name: &str) -> Option<&str> {
        self.value(name).and_then(FbxValue::as_str)
    }

    /// Returns a numeric property as `f64`.
    #[must_use]
    pub fn number(&self, name: &str) -> Option<f64> {
        self.value(name).and_then(FbxValue::as_f64)
    }

    /// Returns a numeric property as `i64`.
    #[must_use]
    pub fn integer(&self, name: &str) -> Option<i64> {
        self.value(name).and_then(FbxValue::as_i64)
    }

    /// Returns a boolean property.
    #[must_use]
    pub fn boolean(&self, name: &str) -> Option<bool> {
        self.value(name).and_then(FbxValue::as_bool)
    }

    /// Returns an array property as `f64` values.
    ///
    /// Handles the binary `Vertices`/`Normals`/… nodes (single-property
    /// children whose value is an array) and the ASCII `a:` form.
    #[must_use]
    pub fn array(&self, name: &str) -> Option<Vec<f64>> {
        if let Some(child) = self.child(name) {
            if let Some(value) = child.property_list.first() {
                if let Some(array) = value.as_f64_array() {
                    return Some(array);
                }
            }
        }
        self.value(name).and_then(FbxValue::as_f64_array)
    }

    /// Returns an array property as `i64` values.
    #[must_use]
    pub fn int_array(&self, name: &str) -> Option<Vec<i64>> {
        if let Some(child) = self.child(name) {
            if let Some(value) = child.property_list.first() {
                if let Some(array) = value.as_i64_array() {
                    return Some(array);
                }
            }
        }
        self.value(name).and_then(FbxValue::as_i64_array)
    }

    /// Returns the raw bytes of a `Video.Content`-style property.
    #[must_use]
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        if let Some(child) = self.child(name) {
            if let Some(FbxValue::Bytes(bytes)) = child.property_list.first() {
                return Some(bytes);
            }
        }
        match self.value(name) {
            Some(FbxValue::Bytes(bytes)) => Some(bytes),
            _ => None,
        }
    }

    /// Returns the node id, defaulting to `0`.
    #[must_use]
    pub fn id_or_zero(&self) -> i64 {
        self.id.unwrap_or(0)
    }
}
