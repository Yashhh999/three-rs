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
//! # Differences from upstream (environment adaptations)
//!
//! * Upstream unwraps the scene when `sceneGraph.children.length === 1` and
//!   the only child is a group (`parseScene`). [`FbxDocument::scene`] is
//!   always the scene root; models are attached below it.
//! * Upstream stores `model.ID` / `model.userData.originalName` on every
//!   object. The core `Object3D` has no id field, so the id → handle mapping
//!   lives in the parser's `model_map` instead.
//! * Upstream reads `window.innerWidth` / `window.innerHeight` for the default
//!   camera aspect. This port uses 1920×1080.
//! * `Properties70` values (`.value` in JS) are read through the unified
//!   [`FbxNode::value`] accessor, which falls back to the flattened
//!   [`FbxNode::properties`] after named properties and single-property
//!   children.
//!
//! ```
//! use three_loaders::fbx_loader::FbxLoader;
//! let loader = FbxLoader::new();
//! assert!(!loader.trim_animation_clips);
//! ```

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::loader::Loader;
use three_animation::{
    AnimationClip, Bone, KeyframeTrack, NumberKeyframeTrack, QuaternionKeyframeTrack, Skeleton,
    SkeletonStore, VectorKeyframeTrack,
};
use three_core::{
    CameraKind, GeometryHandle, LightKind, MaterialHandle, MeshHandle, ObjectHandle, ObjectKind,
    Scene, TextureHandle,
};
use three_geometries::{Attribute, BufferAttribute, BufferGeometry};
use three_materials::{
    DataTexture, LineBasicMaterial, LineBasicMaterialParameters, MeshLambertMaterial,
    MeshLambertMaterialParameters, MeshPhongMaterial, MeshPhongMaterialParameters, Texture,
    TextureMapping, Wrapping,
};
use three_math::{
    Color, ColorManagement, ColorSpace, Euler, EulerOrder, Matrix3, Matrix4, Quaternion, Vector2,
    Vector3, Vector4, deg_to_rad,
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

        // Adler-32 (big-endian) follows the DEFLATE stream. A complete zlib
        // stream always carries the 4-byte trailer; reject truncated input
        // rather than silently accepting it.
        reader.align_byte();
        let buffered = (reader.bit_count / 8) as usize;
        let adler_start = reader.pos.saturating_sub(buffered);
        let trailer = &input[2 + adler_start..];
        if trailer.len() < 4 {
            return Err("zlib: missing Adler-32 trailer".to_string());
        }
        let expected = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let actual = adler32(&out);
        if expected != actual {
            return Err("zlib: Adler-32 mismatch".to_string());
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
            Self {
                data,
                pos: 0,
                bit_buf: 0,
                bit_count: 0,
            }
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
                return Ok(Self {
                    table: Vec::new(),
                    max_len: 0,
                });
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
            for table in self.table.iter().skip(1) {
                code = (code << 1) | reader.bits(1)? as usize;
                let sym = table[code];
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
        let dist =
            Huffman::from_lengths(&[5u8; 30]).expect("fixed distance Huffman table is valid");
        (lit, dist)
    }

    /// Reads a stored (uncompressed) block.
    fn inflate_stored(reader: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<(), String> {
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
            match sym.cmp(&256) {
                std::cmp::Ordering::Less => out.push(sym as u8),
                std::cmp::Ordering::Equal => return Ok(()),
                std::cmp::Ordering::Greater => {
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
            let compressed: [u8; 13] = [
                0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
            ];
            assert_eq!(decompress(&compressed).unwrap(), b"hello");
        }

        // The following streams were produced by Python's `zlib.compress` and
        // exercise the dynamic-Huffman (BTYPE = 10) and multi-block (BFINAL = 0)
        // paths that real FBX binary property arrays use.

        /// Dynamic-Huffman stream: `"The quick brown fox jumps over the lazy dog. " * 50`.
        const DYNAMIC_ENGLISH: &[u8] = &[
            0x78, 0x9c, 0xed, 0xca, 0xc7, 0x01, 0x80, 0x20, 0x10, 0x04, 0xc0, 0x56, 0xb6, 0x02, 0xab, 0xa1,
            0x01, 0x94, 0x43, 0x0c, 0x70, 0x48, 0x30, 0x55, 0x6f, 0x1b, 0x3e, 0x76, 0xde, 0x63, 0x82, 0xe0,
            0xe8, 0xcb, 0xb4, 0x61, 0x2c, 0x7a, 0x25, 0x78, 0xbd, 0xb1, 0xf6, 0x98, 0x2b, 0xf4, 0x94, 0x82,
            0x16, 0x04, 0xbb, 0x7d, 0x1f, 0x38, 0x9d, 0x07, 0x18, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0xf7, 0xa3, 0xfc, 0x01, 0x25, 0x8c, 0x27, 0xcc,
        ];

        /// Dynamic-Huffman stream: `"1.2345678901234567," * 200`.
        const DYNAMIC_NUMBERS: &[u8] = &[
            0x78, 0xda, 0xed, 0xc8, 0xb9, 0x09, 0x00, 0x20, 0x10, 0x00, 0xb0, 0x85, 0x44, 0x3c, 0x7f, 0xf7,
            0x5f, 0xcc, 0xc2, 0x29, 0x84, 0x74, 0x21, 0x91, 0x6b, 0xeb, 0x63, 0xae, 0x7d, 0x4a, 0x3c, 0xa5,
            0x50, 0x4a, 0x29, 0xa5, 0x94, 0x52, 0x4a, 0x29, 0xa5, 0x7e, 0xa9, 0x0b, 0x58, 0x0d, 0xfc, 0xf7,
        ];

        /// Dynamic-Huffman stream: `"0.0,0.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0," * 100`.
        const DYNAMIC_FBXLIKE: &[u8] = &[
            0x78, 0xda, 0xed, 0xca, 0xb1, 0x09, 0x00, 0x30, 0x0c, 0x03, 0xc1, 0x85, 0x82, 0x91, 0xf7, 0x5f,
            0x2e, 0x8d, 0xab, 0x80, 0xdb, 0x54, 0x57, 0x08, 0x1e, 0x74, 0xa9, 0x9c, 0xcc, 0xfa, 0xe9, 0x5e,
            0x3e, 0x9e, 0xe7, 0x79, 0x9e, 0xe7, 0x79, 0x9e, 0xe7, 0x79, 0x9e, 0xe7, 0x79, 0x9e, 0xff, 0xe5,
            0x2f, 0x35, 0x00, 0x69, 0x9e,
        ];

        /// Multi-block stream (70000 bytes of `(i % 251)`), spanning many
        /// DEFLATE blocks with `BFINAL = 0` before the last block.
        const MULTIBLOCK: &[u8] = &[
            0x78, 0x9c, 0xed, 0xcf, 0x43, 0x62, 0x18, 0x00, 0x00, 0x00, 0xb0, 0xce, 0xb6, 0x6d, 0xdb, 0xb6,
            0x6d, 0xdb, 0xb6, 0xd9, 0xb1, 0xb3, 0x6d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6, 0xbd, 0xd3, 0x5e, 0xb1,
            0x5b, 0xf2, 0x83, 0x04, 0x04, 0x0b, 0x1e, 0x22, 0x64, 0xa8, 0xd0, 0x61, 0xc2, 0x86, 0x0b, 0x1f,
            0x21, 0x62, 0xa4, 0xc8, 0x51, 0xa2, 0x46, 0x8b, 0x1e, 0x23, 0x66, 0xac, 0xd8, 0x71, 0xe2, 0xc6,
            0x8b, 0x9f, 0x20, 0x61, 0xa2, 0xc4, 0x49, 0x92, 0x26, 0x4b, 0x9e, 0x22, 0x65, 0xaa, 0xd4, 0x69,
            0xd2, 0xa6, 0x4b, 0x9f, 0x21, 0x63, 0xa6, 0xcc, 0x59, 0xb2, 0x66, 0xcb, 0x9e, 0x23, 0x67, 0xae,
            0xdc, 0x79, 0xf2, 0xe6, 0xcb, 0x5f, 0xa0, 0x60, 0xa1, 0xc2, 0x45, 0x8a, 0x16, 0x2b, 0x5e, 0xa2,
            0x64, 0xa9, 0xd2, 0x65, 0xca, 0x96, 0x2b, 0x5f, 0xa1, 0x62, 0xa5, 0xca, 0x55, 0xaa, 0x56, 0xab,
            0x5e, 0xa3, 0x66, 0xad, 0xda, 0x75, 0xea, 0xd6, 0xab, 0xdf, 0xa0, 0x61, 0xa3, 0xc6, 0x4d, 0x9a,
            0x36, 0x6b, 0xde, 0xa2, 0x65, 0xab, 0xd6, 0x6d, 0xda, 0xb6, 0x6b, 0xdf, 0xa1, 0x63, 0xa7, 0xce,
            0x5d, 0xba, 0x76, 0xeb, 0xde, 0xa3, 0x67, 0xaf, 0xde, 0x7d, 0xfa, 0xf6, 0xeb, 0x3f, 0x60, 0xe0,
            0xa0, 0xc1, 0x81, 0x43, 0x86, 0x0e, 0x1b, 0x3e, 0x62, 0x64, 0xd0, 0xa8, 0xd1, 0x63, 0xc6, 0x8e,
            0x1b, 0x3f, 0x61, 0xe2, 0xa4, 0xc9, 0x53, 0xa6, 0x4e, 0x9b, 0x3e, 0x63, 0xe6, 0xac, 0xd9, 0x73,
            0xe6, 0xce, 0x9b, 0xbf, 0x60, 0xe1, 0xa2, 0xc5, 0x4b, 0x96, 0x2e, 0x5b, 0xbe, 0x62, 0xe5, 0xaa,
            0xd5, 0x6b, 0xd6, 0xae, 0x5b, 0xbf, 0x61, 0xe3, 0xa6, 0xcd, 0x5b, 0xb6, 0x6e, 0xdb, 0xbe, 0x63,
            0xe7, 0xae, 0xdd, 0x7b, 0xf6, 0xee, 0xdb, 0x7f, 0xe0, 0xe0, 0xa1, 0xc3, 0x47, 0x8e, 0x1e, 0x3b,
            0x7e, 0xe2, 0xe4, 0xa9, 0xd3, 0x67, 0xce, 0x9e, 0x3b, 0x7f, 0xe1, 0xe2, 0xa5, 0xcb, 0x57, 0xae,
            0x5e, 0xbb, 0x7e, 0xe3, 0xe6, 0xad, 0xdb, 0x77, 0xee, 0xde, 0xbb, 0xff, 0xe0, 0xe1, 0xa3, 0xc7,
            0x4f, 0x9e, 0x3e, 0x7b, 0xfe, 0xe2, 0xe5, 0xab, 0xd7, 0x6f, 0xde, 0xbe, 0x7b, 0xff, 0xe1, 0xe3,
            0xa7, 0xcf, 0x5f, 0xbe, 0x7e, 0xfb, 0xfe, 0xe3, 0xe7, 0xaf, 0xdf, 0x7f, 0xfe, 0x06, 0xa8, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
            0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0x07, 0xfd, 0xa7, 0xfa,
            0x3f, 0x4e, 0xe3, 0x7e, 0xe9,
        ];

        #[test]
        fn test_zlib_dynamic_huffman() {
            let english = b"The quick brown fox jumps over the lazy dog. ".repeat(50);
            assert_eq!(decompress(DYNAMIC_ENGLISH).unwrap(), english);

            let numbers = b"1.2345678901234567,".repeat(200);
            assert_eq!(decompress(DYNAMIC_NUMBERS).unwrap(), numbers);

            let fbxlike = b"0.0,0.0,0.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0,".repeat(100);
            assert_eq!(decompress(DYNAMIC_FBXLIKE).unwrap(), fbxlike);
        }

        #[test]
        fn test_zlib_multiblock() {
            let expected: Vec<u8> = (0..70000).map(|i| (i % 251) as u8).collect();
            assert_eq!(decompress(MULTIBLOCK).unwrap(), expected);
        }

        #[test]
        fn test_zlib_truncated_dynamic() {
            // Truncating a dynamic-Huffman stream must fail cleanly, not panic.
            for len in 0..DYNAMIC_FBXLIKE.len() {
                assert!(decompress(&DYNAMIC_FBXLIKE[..len]).is_err());
            }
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
    ///
    /// Float variants are truncated (upstream `parseInt`).
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I16(v) => Some(i64::from(*v)),
            Self::I32(v) => Some(i64::from(*v)),
            Self::I64(v) => Some(*v),
            Self::F32(v) => Some(*v as i64),
            Self::F64(v) => Some(*v as i64),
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
            Self::F64Array(v) => Some(v.clone()),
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

    /// Returns all direct children named `name` as a vector.
    ///
    /// The FBX `Objects` node stores every object of a kind as a sibling
    /// (upstream `fbxTree.Objects.Model[id]`), so callers must iterate all
    /// same-named children rather than the children of the first one.
    #[must_use]
    pub fn children_vec(&self, name: &str) -> Vec<&FbxNode> {
        self.children
            .iter()
            .filter(|child| child.name == name)
            .collect()
    }

    /// Returns the first direct child named `name` with the given id.
    #[must_use]
    pub fn child_with_id(&self, name: &str, id: i64) -> Option<&FbxNode> {
        self.children
            .iter()
            .find(|child| child.name == name && child.id == Some(id))
    }

    /// Returns the number of direct children.
    #[must_use]
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Returns a flattened `Properties70` entry.
    ///
    /// Upstream overwrites duplicate property names (`node[name] = …`), so
    /// the last entry wins.
    #[must_use]
    pub fn prop(&self, name: &str) -> Option<&FbxProp> {
        self.properties
            .iter()
            .rev()
            .find(|(prop_name, _)| prop_name == name)
            .map(|(_, prop)| prop)
    }

    /// Returns the value of a flattened property.
    #[must_use]
    pub fn prop_value(&self, name: &str) -> Option<&FbxValue> {
        self.prop(name).map(|prop| &prop.value)
    }

    /// Returns a named ASCII property, a single-property child, or a
    /// flattened `Properties70` entry value.
    ///
    /// The lookup order mirrors the upstream object shape: direct properties
    /// (ASCII `name: value` lines / binary single-property children) first,
    /// then `Properties70` entries (upstream `node.name.value`). Duplicate
    /// names are overwritten upstream, so the last entry wins.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&FbxValue> {
        if let Some((_, value)) = self.named.iter().rev().find(|(n, _)| n == name) {
            return Some(value);
        }
        if let Some(child) = self.child(name) {
            if child.single_property {
                return child.property_list.first();
            }
        }
        self.prop(name).map(|prop| &prop.value)
    }

    /// Returns a string property (named, single-property child, or `attrName`).
    #[must_use]
    pub fn string(&self, name: &str) -> Option<&str> {
        self.value(name).and_then(FbxValue::as_str)
    }

    /// Returns a numeric property as `f64`.
    ///
    /// ASCII properties are stored as strings, so string values are parsed
    /// with JavaScript `parseFloat` semantics (upstream `parseFloat`).
    #[must_use]
    pub fn number(&self, name: &str) -> Option<f64> {
        self.value(name).and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().map(js_parse_float))
        })
    }

    /// Returns a numeric property as `i64`.
    ///
    /// ASCII properties are stored as strings, so string values are parsed
    /// with JavaScript `parseInt` semantics (upstream `parseInt`).
    #[must_use]
    pub fn integer(&self, name: &str) -> Option<i64> {
        self.value(name).and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(js_parse_int))
        })
    }

    /// Returns a boolean property.
    #[must_use]
    pub fn boolean(&self, name: &str) -> Option<bool> {
        self.value(name).and_then(|value| {
            value.as_bool().or_else(|| {
                value.as_str().map(|s| {
                    matches!(
                        s.trim().to_lowercase().as_str(),
                        "1" | "true" | "t" | "y" | "yes"
                    )
                })
            })
        })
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

// ===========================================================================
// Binary parser
// ===========================================================================

/// The FBX binary magic (21 bytes checked by the upstream loader).
const FBX_BINARY_MAGIC: &[u8; 21] = b"Kaydara FBX Binary  \0";

/// Returns `true` when the buffer starts with the FBX binary magic.
///
/// Upstream `isFbxFormatBinary`.
#[must_use]
pub fn is_fbx_format_binary(buffer: &[u8]) -> bool {
    buffer.len() >= FBX_BINARY_MAGIC.len() && &buffer[..FBX_BINARY_MAGIC.len()] == FBX_BINARY_MAGIC
}

/// A little/big-endian binary reader over a byte slice.
struct BinaryReader<'a> {
    data: &'a [u8],
    offset: usize,
    little_endian: bool,
}

impl<'a> BinaryReader<'a> {
    /// Creates a little-endian reader at offset 0.
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            offset: 0,
            little_endian: true,
        }
    }

    /// Returns the current byte offset.
    fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the buffer size.
    fn size(&self) -> usize {
        self.data.len()
    }

    /// Advances the offset by `n` (clamped to the buffer end).
    fn skip(&mut self, n: usize) {
        self.offset = self.offset.saturating_add(n).min(self.data.len());
    }

    fn read_exact<const N: usize>(&mut self) -> FbxResult<[u8; N]> {
        let start = self.offset;
        let end = start.saturating_add(N);
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| FbxError::Parse("unexpected end of binary FBX".to_string()))?;
        self.offset = end;
        let mut array = [0u8; N];
        array.copy_from_slice(slice);
        Ok(array)
    }

    /// Reads a `u8`.
    fn read_u8(&mut self) -> FbxResult<u8> {
        Ok(self.read_exact::<1>()?[0])
    }

    /// Reads an `i16`.
    fn read_i16(&mut self) -> FbxResult<i16> {
        let bytes = self.read_exact::<2>()?;
        Ok(if self.little_endian {
            i16::from_le_bytes(bytes)
        } else {
            i16::from_be_bytes(bytes)
        })
    }

    /// Reads an `i32`.
    fn read_i32(&mut self) -> FbxResult<i32> {
        let bytes = self.read_exact::<4>()?;
        Ok(if self.little_endian {
            i32::from_le_bytes(bytes)
        } else {
            i32::from_be_bytes(bytes)
        })
    }

    /// Reads a `u32`.
    fn read_u32(&mut self) -> FbxResult<u32> {
        let bytes = self.read_exact::<4>()?;
        Ok(if self.little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }

    /// Reads an `i64`.
    fn read_i64(&mut self) -> FbxResult<i64> {
        let bytes = self.read_exact::<8>()?;
        Ok(if self.little_endian {
            i64::from_le_bytes(bytes)
        } else {
            i64::from_be_bytes(bytes)
        })
    }

    /// Reads a `u64`.
    fn read_u64(&mut self) -> FbxResult<u64> {
        let bytes = self.read_exact::<8>()?;
        Ok(if self.little_endian {
            u64::from_le_bytes(bytes)
        } else {
            u64::from_be_bytes(bytes)
        })
    }

    /// Reads an `f32`.
    fn read_f32(&mut self) -> FbxResult<f32> {
        let bytes = self.read_exact::<4>()?;
        Ok(if self.little_endian {
            f32::from_le_bytes(bytes)
        } else {
            f32::from_be_bytes(bytes)
        })
    }

    /// Reads an `f64`.
    fn read_f64(&mut self) -> FbxResult<f64> {
        let bytes = self.read_exact::<8>()?;
        Ok(if self.little_endian {
            f64::from_le_bytes(bytes)
        } else {
            f64::from_be_bytes(bytes)
        })
    }

    /// Reads a length-prefixed string (upstream `getString` truncates at NUL).
    fn read_string(&mut self, len: usize) -> FbxResult<String> {
        let start = self.offset;
        let end = start.saturating_add(len);
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| FbxError::Parse("unexpected end of binary FBX".to_string()))?;
        self.offset = end;
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(len);
        Ok(String::from_utf8_lossy(&slice[..nul]).into_owned())
    }

    /// Reads `len` raw bytes.
    fn read_bytes(&mut self, len: usize) -> FbxResult<&'a [u8]> {
        let start = self.offset;
        let end = start.saturating_add(len);
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| FbxError::Parse("unexpected end of binary FBX".to_string()))?;
        self.offset = end;
        Ok(slice)
    }
}

/// Parses a binary FBX buffer into a root node whose children are the
/// top-level nodes (`FBXHeader`, `Objects`, `Connections`, …).
///
/// Upstream `BinaryParser.parse`.
pub fn parse_binary(buffer: &[u8]) -> FbxResult<FbxNode> {
    let mut reader = BinaryReader::new(buffer);
    reader.skip(23); // skip magic (23 bytes)
    let version = reader.read_u32()?;
    if version < 6400 {
        return Err(FbxError::Parse(format!(
            "FBX version not supported, FileVersion: {version}"
        )));
    }

    let mut root = FbxNode {
        name: String::new(),
        ..Default::default()
    };
    while !binary_end_of_content(&reader) {
        if let Some(node) = parse_binary_node(&mut reader, version)? {
            root.children.push(node);
        }
    }
    Ok(root)
}

/// Upstream `BinaryParser.endOfContent`.
fn binary_end_of_content(reader: &BinaryReader<'_>) -> bool {
    let size = reader.size();
    if size % 16 == 0 {
        ((reader.offset() + 160 + 16) & !0xf) >= size
    } else {
        reader.offset() + 160 + 16 >= size
    }
}

/// Parses one binary node (upstream `BinaryParser.parseNode`).
fn parse_binary_node(reader: &mut BinaryReader<'_>, version: u32) -> FbxResult<Option<FbxNode>> {
    let (end_offset, num_properties) = if version >= 7500 {
        (reader.read_u64()?, reader.read_u64()?)
    } else {
        (u64::from(reader.read_u32()?), u64::from(reader.read_u32()?))
    };
    // propertyListLen is unused upstream.
    if version >= 7500 {
        let _ = reader.read_u64()?;
    } else {
        let _ = reader.read_u32()?;
    }
    let name_len = reader.read_u8()? as usize;
    let name = reader.read_string(name_len)?;

    // A zero end offset marks a NULL record.
    if end_offset == 0 {
        return Ok(None);
    }

    let mut property_list = Vec::with_capacity(usize::try_from(num_properties).unwrap_or(0));
    for _ in 0..num_properties {
        property_list.push(parse_property(reader)?);
    }

    let id = property_list.first().and_then(FbxValue::as_i64);
    let attr_name = property_list
        .get(1)
        .and_then(FbxValue::as_str)
        .map(str::to_string);
    let attr_type = property_list
        .get(2)
        .and_then(FbxValue::as_str)
        .map(str::to_string);

    let single_property =
        num_properties == 1 && usize::try_from(end_offset).ok() == Some(reader.offset());

    let mut node = FbxNode {
        name: name.clone(),
        id,
        attr_name,
        attr_type,
        property_list,
        single_property,
        ..Default::default()
    };

    while usize::try_from(end_offset).unwrap_or(usize::MAX) > reader.offset() {
        if let Some(sub_node) = parse_binary_node(reader, version)? {
            parse_binary_sub_node(&mut node, sub_node);
        }
    }

    Ok(Some(node))
}

/// Attaches a parsed sub-node to its parent (upstream `BinaryParser.parseSubNode`).
fn parse_binary_sub_node(parent: &mut FbxNode, sub_node: FbxNode) {
    if sub_node.single_property {
        if let Some(value) = sub_node.property_list.first() {
            if value.is_array() {
                // `node[name] = subNode; subNode.a = value;`
                parent.children.push(sub_node);
            } else {
                // `node[name] = value;`
                parent.named.push((sub_node.name.clone(), value.clone()));
            }
        }
        return;
    }

    if parent.name == "Connections" && sub_node.name == "C" {
        // The first property is the FBX connection type ("OO", "OP", …).
        let array: Vec<FbxValue> = sub_node.property_list.into_iter().skip(1).collect();
        parent.connections.push(array);
        return;
    }

    if sub_node.name == "Properties70" {
        // Copy the flattened P properties into the parent.
        parent.properties.extend(sub_node.properties);
        parent.named.extend(sub_node.named);
        return;
    }

    if parent.name == "Properties70" && sub_node.name == "P" {
        let list = &sub_node.property_list;
        let mut inner_prop_name = list
            .first()
            .and_then(FbxValue::as_str)
            .unwrap_or_default()
            .to_string();
        let mut inner_prop_type1 = list
            .get(1)
            .and_then(FbxValue::as_str)
            .unwrap_or_default()
            .to_string();
        let inner_prop_type2 = list
            .get(2)
            .and_then(FbxValue::as_str)
            .unwrap_or_default()
            .to_string();
        let inner_prop_flag = list
            .get(3)
            .and_then(FbxValue::as_str)
            .unwrap_or_default()
            .to_string();

        if let Some(rest) = inner_prop_name.strip_prefix("Lcl ") {
            inner_prop_name = format!("Lcl_{rest}");
        }
        if let Some(rest) = inner_prop_type1.strip_prefix("Lcl ") {
            inner_prop_type1 = format!("Lcl_{rest}");
        }

        let is_vector = matches!(
            inner_prop_type1.as_str(),
            "Color" | "ColorRGB" | "Vector" | "Vector3D"
        ) || inner_prop_type1.starts_with("Lcl_");
        let inner_prop_value = if is_vector {
            let mut values = Vec::with_capacity(3);
            for index in 4..7 {
                if let Some(value) = list.get(index) {
                    if let Some(number) = value.as_f64() {
                        values.push(number);
                    }
                }
            }
            FbxValue::F64Array(values)
        } else {
            list.get(4)
                .cloned()
                .unwrap_or(FbxValue::String(String::new()))
        };

        parent.properties.push((
            inner_prop_name,
            FbxProp {
                type_: inner_prop_type1,
                type2: inner_prop_type2,
                flag: inner_prop_flag,
                value: inner_prop_value,
            },
        ));
        return;
    }

    parent.children.push(sub_node);
}

/// Parses one binary property (upstream `BinaryParser.parseProperty`).
fn parse_property(reader: &mut BinaryReader<'_>) -> FbxResult<FbxValue> {
    let type_char = char::from(reader.read_u8()?);
    match type_char {
        'C' => Ok(FbxValue::Bool((reader.read_u8()? & 1) == 1)),
        'D' => Ok(FbxValue::F64(reader.read_f64()?)),
        'F' => Ok(FbxValue::F32(reader.read_f32()?)),
        'I' => Ok(FbxValue::I32(reader.read_i32()?)),
        'L' => Ok(FbxValue::I64(reader.read_i64()?)),
        'R' => {
            let length = reader.read_u32()? as usize;
            Ok(FbxValue::Bytes(reader.read_bytes(length)?.to_vec()))
        }
        'S' => {
            let length = reader.read_u32()? as usize;
            Ok(FbxValue::String(reader.read_string(length)?))
        }
        'Y' => Ok(FbxValue::I16(reader.read_i16()?)),
        'b' | 'c' | 'd' | 'f' | 'i' | 'l' => {
            let array_length = reader.read_u32()? as usize;
            let encoding = reader.read_u32()?; // 0: uncompressed, 1: zlib
            let compressed_length = reader.read_u32()? as usize;

            if encoding == 0 {
                return read_typed_array(reader, type_char, array_length);
            }

            let element_size = match type_char {
                'b' | 'c' => 1,
                'f' | 'i' => 4,
                _ => 8,
            };
            let compressed = reader.read_bytes(compressed_length)?.to_vec();
            let out = zlib::decompress(&compressed).map_err(FbxError::Parse)?;
            let expected = array_length.saturating_mul(element_size);
            if out.len() < expected {
                return Err(FbxError::Parse(format!(
                    "zlib: decompressed array too short ({}/{})",
                    out.len(),
                    expected
                )));
            }
            let mut sub_reader = BinaryReader::new(&out);
            read_typed_array(&mut sub_reader, type_char, array_length)
        }
        other => Err(FbxError::Parse(format!("Unknown property type {other}"))),
    }
}

/// Reads a typed array from `reader`.
fn read_typed_array(
    reader: &mut BinaryReader<'_>,
    type_char: char,
    length: usize,
) -> FbxResult<FbxValue> {
    match type_char {
        'b' | 'c' => {
            let mut values = Vec::with_capacity(length);
            for _ in 0..length {
                values.push((reader.read_u8()? & 1) == 1);
            }
            Ok(FbxValue::BoolArray(values))
        }
        'd' => {
            let mut values = Vec::with_capacity(length);
            for _ in 0..length {
                values.push(reader.read_f64()?);
            }
            Ok(FbxValue::F64Array(values))
        }
        'f' => {
            let mut values = Vec::with_capacity(length);
            for _ in 0..length {
                values.push(reader.read_f32()?);
            }
            Ok(FbxValue::F32Array(values))
        }
        'i' => {
            let mut values = Vec::with_capacity(length);
            for _ in 0..length {
                values.push(reader.read_i32()?);
            }
            Ok(FbxValue::I32Array(values))
        }
        'l' => {
            let mut values = Vec::with_capacity(length);
            for _ in 0..length {
                values.push(reader.read_i64()?);
            }
            Ok(FbxValue::I64Array(values))
        }
        other => Err(FbxError::Parse(format!("Unknown array type {other}"))),
    }
}

// ===========================================================================
// ASCII parser
// ===========================================================================

/// Returns `true` when the text is FBX ASCII (upstream `isFbxFormatASCII`).
///
/// Upstream compares the first 20 characters against the binary magic pattern
/// and returns `true` only when *none* of them match.
#[must_use]
pub fn is_fbx_format_ascii(text: &str) -> bool {
    const CORRECT: [char; 20] = [
        'K', 'a', 'y', 'd', 'a', 'r', 'a', '\\', 'F', 'B', 'X', '\\', 'B', 'i', 'n', 'a', 'r', 'y',
        '\\', '\\',
    ];
    let mut chars = text.chars();
    for expected in CORRECT {
        if chars.next() == Some(expected) {
            return false;
        }
    }
    true
}

/// Extracts the `FBXVersion: <n>` header value (upstream `getFbxVersion`).
///
/// Upstream matches the regex `/FBXVersion: (\d+)/`: the literal
/// `"FBXVersion: "` (exactly one space) followed by at least one ASCII digit.
/// The first such occurrence wins; occurrences without trailing digits are
/// skipped, mirroring regex backtracking.
///
/// # Errors
/// Returns [`FbxError::Parse`] when the version line is missing.
pub fn get_fbx_version(text: &str) -> FbxResult<u32> {
    const PREFIX: &str = "FBXVersion: ";
    let mut search = text;
    while let Some(pos) = search.find(PREFIX) {
        let after = &search[pos + PREFIX.len()..];
        let digits: String = after
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if !digits.is_empty() {
            // JS `parseInt` returns a double; parse through `f64` so that
            // oversized versions saturate instead of failing.
            if let Ok(version) = digits.parse::<f64>() {
                return Ok(version as u32);
            }
        }
        // Advance past this occurrence so the next iteration finds a later
        // one (the prefix is ASCII, so `pos + 1` is a char boundary).
        search = &search[pos + 1..];
    }
    Err(FbxError::Parse(
        "Cannot find the version number for the file given.".to_string(),
    ))
}

/// Splits text on runs of `\r` / `\n` (upstream `text.split(/[\r\n]+/)`).
fn split_lines(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            lines.push(&text[start..i]);
            while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    lines.push(&text[start..]);
    lines
}

/// Counts leading tab characters.
fn count_leading_tabs(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b'\t').count()
}

/// Returns `true` for blank lines and `;` comments.
fn is_comment_or_empty(line: &str) -> bool {
    let trimmed = line.trim_start_matches([' ', '\t']);
    trimmed.is_empty() || trimmed.starts_with(';')
}

/// Strips one leading and one trailing double quote (upstream
/// `.replace(/^"/, '').replace(/"$/, '')`).
fn strip_quotes(s: &str) -> &str {
    let s = s.strip_prefix('"').unwrap_or(s);
    s.strip_suffix('"').unwrap_or(s)
}

/// Strips a leading `\w+::` prefix (upstream `attrs[1].replace(/^(\w+)::/, '')`).
///
/// `\w` is ASCII-only (`[A-Za-z0-9_]`), matching the JavaScript regex.
fn strip_word_colon(s: &str) -> String {
    if let Some(pos) = s.find("::") {
        let prefix = &s[..pos];
        if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return s[pos + 2..].to_string();
        }
    }
    s.to_string()
}

/// Returns `true` when `s` is a non-empty JavaScript `\w+` word
/// (`[A-Za-z0-9_]+`).
fn is_word_chars(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parses a node-begin line (`Name: attrs {`) into name + attributes.
///
/// Upstream `^\\t{N}(\\w+):(.*){`.
fn parse_node_begin_line(rest: &str) -> Option<(String, Vec<String>)> {
    let colon = rest.find(':')?;
    let name = &rest[..colon];
    if !is_word_chars(name) {
        return None;
    }
    let after = &rest[colon + 1..];
    let brace = after.rfind('{')?;
    let attrs_str = &after[..brace];
    let attrs = attrs_str
        .split(',')
        .map(|attr| strip_quotes(attr.trim()).to_string())
        .collect();
    Some((name.to_string(), attrs))
}

/// Parses a property line (`propName: propValue`).
///
/// Upstream `^\\t{N}(\\w+):[\s\t\r\n](.*)`.
fn parse_property_line(rest: &str) -> Option<(String, String)> {
    let colon = rest.find(':')?;
    let name = &rest[..colon];
    if !is_word_chars(name) {
        return None;
    }
    let after = &rest[colon + 1..];
    // Upstream requires at least one whitespace character after the colon.
    let mut chars = after.char_indices();
    let (idx, first) = chars.next()?;
    if !first.is_whitespace() {
        return None;
    }
    let value = after[idx + first.len_utf8()..].trim();
    Some((name.to_string(), strip_quotes(value).to_string()))
}

/// Parses a `f64` with JavaScript `parseFloat` semantics.
///
/// The longest valid numeric prefix is consumed and trailing garbage is
/// ignored (`parseFloat("1.5abc") === 1.5`, `parseFloat("0x10") === 0`).
/// Returns `NaN` when no numeric prefix exists.
fn js_parse_float(input: &str) -> f64 {
    let s = input.trim_start();
    if s.is_empty() {
        return f64::NAN;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let negative = bytes[0] == b'-';
    if bytes[0] == b'+' || bytes[0] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return f64::NAN;
        }
    }
    if s[i..].starts_with("Infinity") {
        return if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let mut int_digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        int_digits += 1;
    }
    let mut frac_digits = 0usize;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            frac_digits += 1;
        }
    }
    if int_digits == 0 && frac_digits == 0 {
        return f64::NAN;
    }
    // An exponent is only consumed when at least one exponent digit follows.
    let mut end = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            end = j;
        }
    }
    s[..end].parse::<f64>().unwrap_or(f64::NAN)
}

/// Parses an `i64` with JavaScript `parseInt` semantics (radix 10).
///
/// The longest valid decimal prefix is consumed after an optional sign;
/// returns `None` when no digits follow (upstream `NaN`).
fn js_parse_int(input: &str) -> Option<i64> {
    let s = input.trim_start();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if bytes[0] == b'+' || bytes[0] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return None;
        }
    }
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    // JS `parseInt` returns a double, so parse through `f64` to keep the
    // precision behaviour for very large ids.
    s[..i].parse::<f64>().ok().map(|value| value as i64)
}

/// Parses comma-separated numbers with JavaScript `parseFloat` semantics
/// (upstream `parseNumberArray`).
fn parse_number_array(value: &str) -> Vec<f64> {
    value.split(',').map(js_parse_float).collect()
}

/// The ASCII FBX parser (upstream `TextParser`).
struct TextParser {
    root: FbxNode,
    node_stack: Vec<FbxNode>,
    current_indent: usize,
    pending_a: Option<String>,
}

impl TextParser {
    /// Parses an ASCII FBX document into a root node.
    fn parse(text: &str) -> FbxNode {
        let mut parser = Self {
            root: FbxNode {
                name: String::new(),
                ..Default::default()
            },
            node_stack: Vec::new(),
            current_indent: 0,
            pending_a: None,
        };

        let lines = split_lines(text);
        let mut i = 0usize;
        while i < lines.len() {
            let line = lines[i];
            if is_comment_or_empty(line) {
                i += 1;
                continue;
            }

            let indent = count_leading_tabs(line);
            let rest = &line[indent.min(line.len())..];

            // matchEnd: ^\t{currentIndent-1}}
            if parser.current_indent > 0
                && indent + 1 == parser.current_indent
                && rest.starts_with('}')
            {
                parser.pop_node();
                i += 1;
                continue;
            }

            // matchBeginning: ^\t{currentIndent}(\w+):(.*){
            if indent == parser.current_indent {
                if let Some((name, attrs)) = parse_node_begin_line(rest) {
                    let node = parser.make_node(name, attrs);
                    parser.push_node(node);
                    i += 1;
                    continue;
                }
            }

            // matchProperty: ^\t{currentIndent}(\w+):[\s\t\r\n](.*)
            if indent == parser.current_indent {
                if let Some((prop_name, prop_value)) = parse_property_line(rest) {
                    if prop_name == "Content" && prop_value == "," {
                        // The base64 payload follows on the next line.
                        i += 1;
                        let content = lines
                            .get(i)
                            .map(|line| {
                                line.replace('"', "")
                                    .trim_end_matches(',')
                                    .trim()
                                    .to_string()
                            })
                            .unwrap_or_default();
                        parser.handle_property("Content".to_string(), content);
                    } else {
                        parser.handle_property(prop_name, prop_value);
                    }
                    i += 1;
                    continue;
                }
            }

            // Continued array line: /^[^\s\t}]/
            if !line.starts_with(|c: char| c.is_whitespace() || c == '}') {
                parser.handle_continued(line);
            }
            i += 1;
        }

        parser.root
    }

    /// Creates a node from its name and constructor attributes.
    ///
    /// Upstream `parseNodeAttr`: the id is `parseInt(attrs[0])` (a string id
    /// is ignored, matching `typeof attrs.id === 'number'`), the name has its
    /// `\w+::` prefix stripped and the type is the third attribute.
    fn make_node(&self, name: String, attrs: Vec<String>) -> FbxNode {
        let id_str = attrs.first().map_or("", String::as_str);
        let id = if id_str.is_empty() {
            None
        } else {
            js_parse_int(id_str)
        };
        let (attr_name, attr_type) = if attrs.len() > 1 {
            (
                Some(strip_word_colon(&attrs[1])).filter(|name| !name.is_empty()),
                attrs.get(2).cloned().filter(|type_| !type_.is_empty()),
            )
        } else {
            (None, None)
        };
        FbxNode {
            name,
            id,
            attr_name,
            attr_type,
            ..Default::default()
        }
    }

    /// Pushes a new node onto the stack. Attachment happens at pop time so the
    /// parent sees its fully-built children.
    fn push_node(&mut self, node: FbxNode) {
        self.node_stack.push(node);
        self.current_indent += 1;
    }

    /// Pops the current node and attaches it to its parent (or the root).
    ///
    /// `Properties70` containers are discarded: their `P` entries were
    /// flattened into the parent while parsing.
    fn pop_node(&mut self) {
        if let Some(node) = self.node_stack.pop() {
            if self.node_stack.is_empty() {
                self.root.children.push(node);
            } else if node.name != "Properties70" {
                if let Some(parent) = self.node_stack.last_mut() {
                    parent.children.push(node);
                }
            }
        }
        self.current_indent = self.current_indent.saturating_sub(1);
    }

    /// Handles a property line inside the current node.
    fn handle_property(&mut self, prop_name: String, prop_value: String) {
        if self.node_stack.is_empty() {
            return;
        }

        // Properties70 P entries attach to the grandparent node. Upstream
        // checks only the parent name, so any property line inside a
        // Properties70 container is parsed as a special property.
        if self
            .node_stack
            .last()
            .is_some_and(FbxNode::name_is_properties70)
        {
            let parent_index = self.node_stack.len().saturating_sub(2);
            if let Some(parent) = self.node_stack.get_mut(parent_index) {
                parse_special_property(parent, &prop_value);
            }
            return;
        }

        let Some(current) = self.node_stack.last_mut() else {
            return;
        };

        if prop_name == "C" {
            let parts: Vec<&str> = prop_value.split(',').collect();
            let from = parts.get(1).and_then(|s| s.trim().parse::<i64>().ok());
            let to = parts.get(2).and_then(|s| s.trim().parse::<i64>().ok());
            let mut array = Vec::new();
            if let Some(from) = from {
                array.push(FbxValue::I64(from));
            }
            if let Some(to) = to {
                array.push(FbxValue::I64(to));
            }
            for part in parts.iter().skip(3) {
                array.push(FbxValue::String(strip_quotes(part.trim()).to_string()));
            }
            current.connections.push(array);
            return;
        }

        if prop_name == "Node" {
            // Upstream sets both `currentNode.id` and `currentNode.Node`
            // (the raw string); the latter is what `parsePoseNodes` reads.
            if let Some(id) = js_parse_int(&prop_value) {
                current.id = Some(id);
            }
            current
                .named
                .push(("Node".to_string(), FbxValue::String(prop_value)));
            return;
        }

        if prop_name == "a" {
            if prop_value.ends_with(',') {
                self.pending_a = Some(prop_value);
            } else {
                let array = parse_number_array(&prop_value);
                current.property_list = vec![FbxValue::F64Array(array)];
                current.single_property = true;
                self.pending_a = None;
            }
            return;
        }

        current
            .named
            .push((prop_name, FbxValue::String(prop_value)));
    }

    /// Handles a continued array line.
    fn handle_continued(&mut self, line: &str) {
        let Some(pending) = self.pending_a.as_mut() else {
            return;
        };
        pending.push_str(line);
        if !line.ends_with(',') {
            let array = parse_number_array(pending);
            if let Some(current) = self.node_stack.last_mut() {
                current.property_list = vec![FbxValue::F64Array(array)];
                current.single_property = true;
            }
            self.pending_a = None;
        }
    }
}

/// Returns `true` when the node is a `Properties70` container.
trait NameIsProperties70 {
    fn name_is_properties70(&self) -> bool;
}

impl NameIsProperties70 for FbxNode {
    fn name_is_properties70(&self) -> bool {
        self.name == "Properties70"
    }
}

/// Parses a `Properties70` `P:` line into a flattened property (upstream
/// `TextParser.parseNodeSpecialProperty`).
fn parse_special_property(node: &mut FbxNode, prop_value: &str) {
    // Split on `",` and normalise each fragment.
    let props: Vec<String> = prop_value
        .split("\",")
        .map(|prop| {
            let trimmed = prop.trim();
            let stripped = trimmed.strip_prefix('"').unwrap_or(trimmed);
            // Upstream replaces only the FIRST whitespace character with '_'.
            let mut result = String::new();
            let mut replaced = false;
            for c in stripped.chars() {
                if !replaced && c.is_whitespace() {
                    result.push('_');
                    replaced = true;
                } else {
                    result.push(c);
                }
            }
            result
        })
        .collect();

    let inner_prop_name = props.first().cloned().unwrap_or_default();
    let inner_prop_type1 = props.get(1).cloned().unwrap_or_default();
    let inner_prop_type2 = props.get(2).cloned().unwrap_or_default();
    let inner_prop_flag = props.get(3).cloned().unwrap_or_default();
    let inner_prop_value = props.get(4).cloned().unwrap_or_default();

    match inner_prop_type1.as_str() {
        "int" | "enum" | "bool" | "ULongLong" | "double" | "Number" | "FieldOfView" => {
            // Upstream `parseFloat(innerPropValue)`.
            let value = js_parse_float(&inner_prop_value);
            node.properties.push((
                inner_prop_name,
                FbxProp {
                    type_: inner_prop_type1,
                    type2: inner_prop_type2,
                    flag: inner_prop_flag,
                    value: FbxValue::F64(value),
                },
            ));
            return;
        }
        "Color" | "ColorRGB" | "Vector3D" | "Lcl_Translation" | "Lcl_Rotation" | "Lcl_Scaling" => {
            let array = parse_number_array(&inner_prop_value);
            node.properties.push((
                inner_prop_name,
                FbxProp {
                    type_: inner_prop_type1,
                    type2: inner_prop_type2,
                    flag: inner_prop_flag,
                    value: FbxValue::F64Array(array),
                },
            ));
            return;
        }
        _ => {}
    }

    node.properties.push((
        inner_prop_name,
        FbxProp {
            type_: inner_prop_type1,
            type2: inner_prop_type2,
            flag: inner_prop_flag,
            value: FbxValue::String(inner_prop_value),
        },
    ));
}

// ===========================================================================
// Scene builder
// ===========================================================================

/// A connection edge (upstream `{ ID, relationship }`).
#[derive(Debug, Clone, Default)]
struct Connection {
    /// The connected object id.
    id: i64,
    /// The relationship string (`"OO"`, `"DiffuseColor"`, …), if any.
    relationship: Option<String>,
}

/// The parent/child connection lists of one object (upstream `connectionMap`).
#[derive(Debug, Clone, Default)]
struct Connections {
    /// Connections where this object is the `from` (i.e. its parents).
    parents: Vec<Connection>,
    /// Connections where this object is the `to` (i.e. its children).
    children: Vec<Connection>,
}

/// Parses `FBXTree.Connections` (upstream `FBXTreeParser.parseConnections`).
fn parse_connections(tree: &FbxNode) -> HashMap<i64, Connections> {
    let mut map: HashMap<i64, Connections> = HashMap::new();
    if let Some(connections_node) = tree.child("Connections") {
        for raw in &connections_node.connections {
            let from = raw.first().and_then(FbxValue::as_i64).unwrap_or(0);
            let to = raw.get(1).and_then(FbxValue::as_i64).unwrap_or(0);
            let relationship = raw.get(2).and_then(FbxValue::as_str).map(str::to_string);

            map.entry(from).or_default().parents.push(Connection {
                id: to,
                relationship: relationship.clone(),
            });
            map.entry(to).or_default().children.push(Connection {
                id: from,
                relationship,
            });
        }
    }
    map
}

/// A skin-cluster bone (upstream `rawBone`).
#[derive(Debug, Clone, Default)]
struct RawBone {
    /// The bone object id.
    id: i64,
    /// Vertex indices influenced by this bone.
    indices: Vec<i64>,
    /// Weights parallel to `indices`.
    weights: Vec<f64>,
    /// The `TransformLink` bind matrix.
    transform_link: Matrix4,
}

/// A parsed skin deformer (upstream `skeletons[nodeID]`).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // `id` / `geometry_id` are parsed for upstream parity
struct SkeletonData {
    /// The deformer object id.
    id: i64,
    /// The geometry this skeleton is attached to.
    geometry_id: i64,
    /// The raw bones, in cluster order.
    raw_bones: Vec<RawBone>,
    /// The created bone handles, filled during scene building.
    bones: Vec<Option<ObjectHandle>>,
}

/// A blend-shape channel (upstream `rawMorphTarget`).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // parsed for upstream parity; not consumed by the scene builder
struct RawMorphTarget {
    /// The channel name.
    name: String,
    /// The initial weight (`DeformPercent`).
    initial_weight: f64,
    /// The channel object id.
    id: i64,
    /// The full weight array.
    full_weights: Vec<f64>,
    /// The morph geometry object id.
    geo_id: i64,
}

/// A parsed blend-shape deformer (upstream `morphTargets[nodeID]`).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // `id` is parsed for upstream parity
struct MorphTargetData {
    /// The deformer object id.
    id: i64,
    /// The raw channels.
    raw_targets: Vec<RawMorphTarget>,
}

/// All deformers (upstream `{ skeletons, morphTargets }`).
#[derive(Debug, Clone, Default)]
struct Deformers {
    /// Skin deformers keyed by object id.
    skeletons: HashMap<i64, SkeletonData>,
    /// Blend-shape deformers keyed by object id.
    morph_targets: HashMap<i64, MorphTargetData>,
}

/// Parsed image entries (upstream `parseImages`).
#[derive(Debug, Clone, Default)]
struct Images {
    /// Video id → filename.
    by_id: HashMap<i64, String>,
    /// Filename → decoded embedded texture.
    embedded: HashMap<String, Texture>,
}

/// Transform data of a model (upstream `userData.transformData`).
#[derive(Debug, Clone)]
struct TransformData {
    inherit_type: Option<i64>,
    euler_order: EulerOrder,
    translation: Option<Vec<f64>>,
    pre_rotation: Option<Vec<f64>>,
    rotation: Option<Vec<f64>>,
    post_rotation: Option<Vec<f64>>,
    scale: Option<Vec<f64>>,
    scaling_offset: Option<Vec<f64>>,
    scaling_pivot: Option<Vec<f64>>,
    rotation_offset: Option<Vec<f64>>,
    rotation_pivot: Option<Vec<f64>>,
    parent_matrix: Option<Matrix4>,
    parent_matrix_world: Option<Matrix4>,
}

impl Default for TransformData {
    /// Returns the upstream defaults.
    ///
    /// The Euler order defaults to [`EulerOrder::ZYX`] (`getEulerOrder(0)`):
    /// upstream `getTransformData` sets `transformData.eulerOrder =
    /// getEulerOrder(0)` when the model has no `RotationOrder` property, and
    /// upstream `generateTransform` falls back to `getEulerOrder(0)` when the
    /// geometry parser leaves it undefined.
    fn default() -> Self {
        Self {
            inherit_type: None,
            euler_order: EulerOrder::ZYX,
            translation: None,
            pre_rotation: None,
            rotation: None,
            post_rotation: None,
            scale: None,
            scaling_offset: None,
            scaling_pivot: None,
            rotation_offset: None,
            rotation_pivot: None,
            parent_matrix: None,
            parent_matrix_world: None,
        }
    }
}

/// A layer element (normals / UVs / colors / material indices).
#[derive(Debug, Clone, Default)]
struct LayerInfo {
    data_size: usize,
    buffer: Vec<f64>,
    indices: Vec<usize>,
    mapping_type: String,
    reference_type: String,
}

/// A skin weight entry.
#[derive(Debug, Clone, Copy, Default)]
struct WeightEntry {
    id: usize,
    weight: f64,
}

/// Parsed geometry node information (upstream `geoInfo`).
#[derive(Debug, Clone, Default)]
struct GeoInfo {
    vertex_positions: Vec<f64>,
    vertex_indices: Vec<f64>,
    color: Option<LayerInfo>,
    material: Option<LayerInfo>,
    normal: Option<LayerInfo>,
    uv: Vec<LayerInfo>,
    weight_table: HashMap<i64, Vec<WeightEntry>>,
    skeleton: Option<usize>,
    base_vertex_positions: Option<Vec<f64>>,
}

/// Per-face buffers (upstream `buffers`).
#[derive(Debug, Clone, Default)]
struct Buffers {
    vertex: Vec<f64>,
    normal: Vec<f64>,
    colors: Vec<f64>,
    uvs: Vec<Vec<f64>>,
    material_index: Vec<i64>,
    vertex_weights: Vec<f64>,
    weights_indices: Vec<u16>,
}

/// An animation curve (upstream `{ id, times, values }`).
#[derive(Debug, Clone, Default)]
struct AnimationCurve {
    id: i64,
    times: Vec<f32>,
    values: Vec<f32>,
}

/// An animation curve node (upstream `curveNode`).
#[derive(Debug, Clone, Default)]
struct CurveNode {
    id: i64,
    attr: String,
    curves: HashMap<String, AnimationCurve>,
}

/// A layer curve node (upstream `layerCurveNodes[i]`).
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // `id` / `initial_position` / `initial_scale` are upstream parity fields
struct LayerCurveNode {
    model_name: String,
    id: i64,
    initial_position: [f32; 3],
    initial_rotation: [f32; 3],
    initial_scale: [f32; 3],
    transform: Option<Matrix4>,
    euler_order: Option<EulerOrder>,
    pre_rotation: Option<Vec<f64>>,
    post_rotation: Option<Vec<f64>>,
    morph_name: Option<String>,
    curves: HashMap<String, CurveNode>,
}

/// A raw animation clip (upstream `rawClips[nodeID]`).
#[derive(Debug, Clone, Default)]
struct RawClip {
    name: String,
    layer: Vec<LayerCurveNode>,
    local_start: f32,
    local_stop: f32,
}

/// The FBX loader. 1:1 port of `FBXLoader`.
///
/// ```
/// use three_loaders::fbx_loader::FbxLoader;
/// let loader = FbxLoader::new();
/// assert!(!loader.trim_animation_clips);
/// ```
#[derive(Debug, Clone)]
pub struct FbxLoader {
    /// Whether to trim animation clips to their stack time range (upstream
    /// `this.trimAnimationClips`, default `false`).
    pub trim_animation_clips: bool,
    /// The resource path used to resolve external textures (upstream `path`).
    pub path: PathBuf,
}

impl FbxLoader {
    /// Creates a loader with the upstream defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            trim_animation_clips: false,
            path: PathBuf::new(),
        }
    }

    /// Parses an FBX buffer (binary or ASCII) into an [`FbxDocument`].
    ///
    /// # Errors
    /// Returns [`FbxError`] for unknown formats, unsupported versions,
    /// malformed data, or image decode failures.
    pub fn parse(&self, data: &[u8]) -> FbxResult<FbxDocument> {
        let tree = if is_fbx_format_binary(data) {
            parse_binary(data)?
        } else {
            let text = String::from_utf8_lossy(data);
            if !is_fbx_format_ascii(&text) {
                return Err(FbxError::Parse("Unknown format.".to_string()));
            }
            let version = get_fbx_version(&text)?;
            if version < 7000 {
                return Err(FbxError::Parse(format!(
                    "FBX version not supported, FileVersion: {version}"
                )));
            }
            TextParser::parse(&text)
        };

        let mut scene = Scene::new();
        let mut skeletons = SkeletonStore::new();
        let parser = FbxTreeParser::new(&tree, self.trim_animation_clips);
        let animations = parser.parse(&mut scene, &mut skeletons)?;

        let global_settings = tree.child("GlobalSettings");
        let unit_scale_factor = global_settings
            .and_then(|g| g.number("UnitScaleFactor"))
            .unwrap_or(1.0) as f32;
        let up_axis = global_settings
            .and_then(|g| g.integer("UpAxis"))
            .unwrap_or(1) as i32;

        Ok(FbxDocument {
            scene,
            skeletons,
            animations,
            unit_scale_factor,
            up_axis,
        })
    }

    /// Loads and parses an FBX file from `url`.
    ///
    /// # Errors
    /// Returns [`FbxError::Io`] when the file cannot be read, or a parse error.
    pub fn load(&self, url: &str) -> FbxResult<FbxDocument> {
        let data = std::fs::read(Path::new(url))?;
        self.parse(&data)
    }

    /// Asynchronously loads and parses an FBX file from `url`.
    pub fn load_async(&self, url: &str) -> impl Future<Output = FbxResult<FbxDocument>> {
        std::future::ready(self.load(url))
    }
}

impl Loader<FbxDocument> for FbxLoader {
    /// The error type returned by every method.
    type Error = FbxError;

    /// Constructs a new FBX loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an FBX file from `url`.
    fn load(&self, url: &str) -> FbxResult<FbxDocument> {
        FbxLoader::load(self, url)
    }

    /// Asynchronously loads and parses an FBX file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = FbxResult<FbxDocument>> {
        FbxLoader::load_async(self, url)
    }

    /// Parses FBX `data` into an [`FbxDocument`].
    fn parse(&self, data: &[u8]) -> FbxResult<FbxDocument> {
        FbxLoader::parse(self, data)
    }
}

impl Default for FbxLoader {
    /// Returns [`FbxLoader::new`].
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`FbxLoader::parse`].
#[derive(Debug)]
pub struct FbxDocument {
    /// The parsed scene graph.
    pub scene: Scene,
    /// The skeletons referenced by skinned meshes.
    pub skeletons: SkeletonStore,
    /// The animation clips (upstream `sceneGraph.animations`).
    pub animations: Vec<AnimationClip>,
    /// The global unit scale factor (upstream `userData.unitScaleFactor`).
    pub unit_scale_factor: f32,
    /// The global up axis (`1` = Y-up, `2` = Z-up).
    pub up_axis: i32,
}

impl FbxDocument {
    /// Returns the scene root handle.
    #[must_use]
    pub fn root(&self) -> ObjectHandle {
        self.scene.root()
    }

    /// Returns the number of objects in the scene graph.
    #[must_use]
    pub fn object_count(&self) -> usize {
        self.scene.world.objects.len()
    }
}

/// The tree parser (upstream `FBXTreeParser`).
struct FbxTreeParser<'a> {
    tree: &'a FbxNode,
    connections: HashMap<i64, Connections>,
    trim_animation_clips: bool,
}

impl<'a> FbxTreeParser<'a> {
    /// Creates a parser for `tree`.
    fn new(tree: &'a FbxNode, trim_animation_clips: bool) -> Self {
        let connections = parse_connections(tree);
        Self {
            tree,
            connections,
            trim_animation_clips,
        }
    }

    /// Runs the full tree parse (upstream `FBXTreeParser.parse`).
    fn parse(
        &self,
        scene: &mut Scene,
        skeletons: &mut SkeletonStore,
    ) -> FbxResult<Vec<AnimationClip>> {
        let images = self.parse_images();
        let textures = self.parse_textures(scene, &images);
        let materials = self.parse_materials(scene, &textures);
        let mut deformers = self.parse_deformers();
        let geometry_map = self.parse_geometries(scene, &deformers)?;
        Ok(self.parse_scene(scene, skeletons, &mut deformers, &geometry_map, &materials))
    }

    /// Returns the `Objects` node, if present.
    fn objects(&self) -> Option<&'a FbxNode> {
        self.tree.child("Objects")
    }

    /// Parses `FBXTree.Objects.Video` (upstream `parseImages`).
    ///
    /// Upstream keys embedded blobs by the full `RelativeFilename`/`Filename`
    /// and then replaces each `images[id]` with the blob; videos without
    /// embedded content keep only the last `\`-separated path component
    /// (`images[id].split('\\').pop()`).
    fn parse_images(&self) -> Images {
        let mut images = Images::default();
        let Some(objects) = self.objects() else {
            return images;
        };
        let video_nodes = objects.children_vec("Video");
        if video_nodes.is_empty() {
            return images;
        }

        for video_node in video_nodes {
            let id = video_node.id.unwrap_or(0);
            let full_filename = video_node
                .string("RelativeFilename")
                .or_else(|| video_node.string("Filename"))
                .unwrap_or_default()
                .to_string();

            let mut filename = basename_windows(&full_filename);
            if let Some(bytes) = video_node.bytes("Content") {
                if !bytes.is_empty() {
                    if let Some(texture) = decode_embedded_image(bytes, &full_filename) {
                        images.embedded.insert(full_filename.clone(), texture);
                        filename = full_filename;
                    }
                }
            }
            images.by_id.insert(id, filename);
        }

        images
    }

    /// Parses `FBXTree.Objects.Texture` (upstream `parseTextures`).
    fn parse_textures(&self, scene: &mut Scene, images: &Images) -> HashMap<i64, TextureHandle> {
        let mut texture_map = HashMap::new();
        let Some(objects) = self.objects() else {
            return texture_map;
        };
        let texture_nodes = objects.children_vec("Texture");
        if texture_nodes.is_empty() {
            return texture_map;
        }

        for texture_node in texture_nodes {
            let id = texture_node.id.unwrap_or(0);
            let texture = self.parse_texture(scene, texture_node, images);
            texture_map.insert(id, texture);
        }
        texture_map
    }

    /// Parses one texture node (upstream `parseTexture`).
    fn parse_texture(
        &self,
        scene: &mut Scene,
        texture_node: &FbxNode,
        images: &Images,
    ) -> TextureHandle {
        let id = texture_node.id.unwrap_or(0);
        let mut texture = if let Some(connections) = self.connections.get(&id) {
            let image_filename = connections
                .children
                .first()
                .and_then(|child| images.by_id.get(&child.id))
                .cloned();
            match image_filename {
                Some(filename) => images.embedded.get(&filename).cloned().unwrap_or_else(|| {
                    let mut placeholder = Texture::new();
                    placeholder.name = filename;
                    placeholder
                }),
                None => Texture::new(),
            }
        } else {
            Texture::new()
        };

        texture.name = texture_node.attr_name.clone().unwrap_or_default();

        let value_u = texture_node.number("WrapModeU").unwrap_or(0.0);
        let value_v = texture_node.number("WrapModeV").unwrap_or(0.0);
        texture.wrap_s = if value_u == 0.0 {
            Wrapping::Repeat
        } else {
            Wrapping::ClampToEdge
        };
        texture.wrap_t = if value_v == 0.0 {
            Wrapping::Repeat
        } else {
            Wrapping::ClampToEdge
        };

        if let Some(scaling) = texture_node.array("Scaling") {
            if scaling.len() >= 2 {
                texture.repeat = Vector2::new(scaling[0] as f32, scaling[1] as f32);
            }
        }
        if let Some(translation) = texture_node.array("Translation") {
            if translation.len() >= 2 {
                texture.offset = Vector2::new(translation[0] as f32, translation[1] as f32);
            }
        }

        scene.world.insert_texture(texture)
    }

    /// Parses `FBXTree.Objects.Material` (upstream `parseMaterials`).
    fn parse_materials(
        &self,
        scene: &mut Scene,
        texture_map: &HashMap<i64, TextureHandle>,
    ) -> HashMap<i64, MaterialHandle> {
        let mut material_map = HashMap::new();
        let Some(objects) = self.objects() else {
            return material_map;
        };
        let material_nodes = objects.children_vec("Material");
        if material_nodes.is_empty() {
            return material_map;
        }

        for material_node in material_nodes {
            let id = material_node.id.unwrap_or(0);
            if let Some(material) = self.parse_material(scene, material_node, texture_map) {
                material_map.insert(id, material);
            }
        }
        material_map
    }

    /// Parses one material node (upstream `parseMaterial`).
    fn parse_material(
        &self,
        scene: &mut Scene,
        material_node: &FbxNode,
        texture_map: &HashMap<i64, TextureHandle>,
    ) -> Option<MaterialHandle> {
        let id = material_node.id.unwrap_or(0);
        let name = material_node.attr_name.clone().unwrap_or_default();
        let mut type_ = material_node
            .string("ShadingModel")
            .unwrap_or("phong")
            .to_string();
        if let Some(value) = material_node.prop_value("ShadingModel") {
            if let Some(s) = value.as_str() {
                type_ = s.to_string();
            }
        }

        // Ignore unused materials which don't have any connections.
        if !self.connections.contains_key(&id) {
            return None;
        }

        let params = self.parse_parameters(scene, material_node, texture_map, id);

        let handle = if type_.to_lowercase() == "lambert" {
            let mut material = MeshLambertMaterial::new(MeshLambertMaterialParameters {
                color: params.color.unwrap_or(Color::new_hex(0xff_ffff)),
                map: params.map,
                light_map: params.light_map,
                ao_map: params.ao_map,
                emissive: params.emissive.unwrap_or(Color::new_hex(0x00_0000)),
                emissive_intensity: params.emissive_intensity.unwrap_or(1.0),
                emissive_map: params.emissive_map,
                bump_map: params.bump_map,
                bump_scale: params.bump_scale.unwrap_or(1.0),
                normal_map: params.normal_map,
                displacement_map: params.displacement_map,
                displacement_scale: params.displacement_scale.unwrap_or(1.0),
                specular_map: params.specular_map,
                alpha_map: params.alpha_map,
                env_map: params.env_map,
                reflectivity: params.reflectivity.unwrap_or(1.0),
                transparent: params.transparent,
                opacity: params.opacity,
                ..Default::default()
            });
            material.name = name;
            scene.world.insert_material(material)
        } else {
            let mut material = MeshPhongMaterial::new(MeshPhongMaterialParameters {
                color: params.color.unwrap_or(Color::new_hex(0xff_ffff)),
                specular: params.specular.unwrap_or(Color::new_hex(0x11_1111)),
                shininess: params.shininess.unwrap_or(30.0),
                map: params.map,
                light_map: params.light_map,
                ao_map: params.ao_map,
                emissive: params.emissive.unwrap_or(Color::new_hex(0x00_0000)),
                emissive_intensity: params.emissive_intensity.unwrap_or(1.0),
                emissive_map: params.emissive_map,
                bump_map: params.bump_map,
                bump_scale: params.bump_scale.unwrap_or(1.0),
                normal_map: params.normal_map,
                displacement_map: params.displacement_map,
                displacement_scale: params.displacement_scale.unwrap_or(1.0),
                specular_map: params.specular_map,
                alpha_map: params.alpha_map,
                env_map: params.env_map,
                reflectivity: params.reflectivity.unwrap_or(1.0),
                transparent: params.transparent,
                opacity: params.opacity,
                ..Default::default()
            });
            material.name = name;
            scene.world.insert_material(material)
        };

        // Apply the sRGB / equirectangular annotations to the shared textures.
        for (handle, srgb, equirect) in [
            (params.map, params.map_srgb, false),
            (params.emissive_map, params.emissive_map_srgb, false),
            (params.specular_map, params.specular_map_srgb, false),
            (params.env_map, params.env_map_srgb, params.env_map_equirect),
        ] {
            if let Some(handle) = handle {
                if let Some(texture) = scene.world.texture_mut::<Texture>(handle) {
                    if srgb {
                        texture.color_space = ColorSpace::Srgb;
                    }
                    if equirect {
                        texture.mapping = TextureMapping::EquirectangularReflection;
                    }
                }
            }
        }

        Some(handle)
    }

    /// Parses material parameters (upstream `parseParameters`).
    #[allow(clippy::float_cmp)] // JS parity: `opacity === 1 || opacity === 0`
    fn parse_parameters(
        &self,
        _scene: &mut Scene,
        material_node: &FbxNode,
        texture_map: &HashMap<i64, TextureHandle>,
        id: i64,
    ) -> MaterialParams {
        let mut params = MaterialParams::default();

        if let Some(value) = material_node.prop_value("BumpFactor") {
            if let Some(v) = value.as_f64() {
                params.bump_scale = Some(v as f32);
            }
        }

        if let Some(value) = material_node.prop_value("Diffuse") {
            params.color = Some(color_from_prop(value));
        } else if let Some(value) = material_node.prop_value("DiffuseColor") {
            if matches!(
                material_node.prop("DiffuseColor").map(|p| p.type_.as_str()),
                Some("Color") | Some("ColorRGB")
            ) {
                params.color = Some(color_from_prop(value));
            }
        }

        if let Some(value) = material_node.prop_value("DisplacementFactor") {
            if let Some(v) = value.as_f64() {
                params.displacement_scale = Some(v as f32);
            }
        }

        if let Some(value) = material_node.prop_value("Emissive") {
            params.emissive = Some(color_from_prop(value));
        } else if let Some(value) = material_node.prop_value("EmissiveColor") {
            if matches!(
                material_node
                    .prop("EmissiveColor")
                    .map(|p| p.type_.as_str()),
                Some("Color") | Some("ColorRGB")
            ) {
                params.emissive = Some(color_from_prop(value));
            }
        }

        if let Some(value) = material_node.prop_value("EmissiveFactor") {
            if let Some(v) = value.as_f64() {
                params.emissive_intensity = Some(v as f32);
            }
        }

        // Transparency handling (Blender-compatible).
        let transparency = material_node
            .prop_value("TransparencyFactor")
            .and_then(FbxValue::as_f64)
            .unwrap_or(0.0);
        params.opacity = 1.0 - transparency as f32;
        if params.opacity == 1.0 || params.opacity == 0.0 {
            params.opacity = material_node
                .prop_value("Opacity")
                .and_then(FbxValue::as_f64)
                .map_or(1.0, |v| v as f32);
        }
        params.transparent = params.opacity < 1.0;

        if let Some(value) = material_node.prop_value("ReflectionFactor") {
            if let Some(v) = value.as_f64() {
                params.reflectivity = Some(v as f32);
            }
        }
        if let Some(value) = material_node.prop_value("Shininess") {
            if let Some(v) = value.as_f64() {
                params.shininess = Some(v as f32);
            }
        }
        if let Some(value) = material_node.prop_value("Specular") {
            params.specular = Some(color_from_prop(value));
        } else if let Some(value) = material_node.prop_value("SpecularColor") {
            if material_node
                .prop("SpecularColor")
                .map(|p| p.type_.as_str())
                == Some("Color")
            {
                params.specular = Some(color_from_prop(value));
            }
        }

        if let Some(connections) = self.connections.get(&id) {
            for child in &connections.children {
                let relationship = child.relationship.as_deref();
                let texture = self.get_texture(texture_map, child.id);
                match relationship {
                    Some("Bump") => params.bump_map = texture,
                    Some("Maya|TEX_ao_map") => params.ao_map = texture,
                    Some("DiffuseColor") | Some("Maya|TEX_color_map") => {
                        params.map = texture;
                        params.map_srgb = true;
                    }
                    Some("DisplacementColor") => params.displacement_map = texture,
                    Some("EmissiveColor") => {
                        params.emissive_map = texture;
                        params.emissive_map_srgb = true;
                    }
                    Some("NormalMap") | Some("Maya|TEX_normal_map") => params.normal_map = texture,
                    Some("ReflectionColor") => {
                        params.env_map = texture;
                        params.env_map_srgb = true;
                        params.env_map_equirect = true;
                    }
                    Some("SpecularColor") => {
                        params.specular_map = texture;
                        params.specular_map_srgb = true;
                    }
                    Some("TransparentColor") | Some("TransparencyFactor") => {
                        params.alpha_map = texture;
                        params.transparent = true;
                    }
                    // Upstream warns for every unsupported relationship
                    // (AmbientColor, ShininessExponent, SpecularFactor,
                    // VectorDisplacementColor and anything else).
                    _ => log::warn!(
                        "THREE.FBXLoader: {} map is not supported in three.js, skipping texture.",
                        relationship.unwrap_or("undefined")
                    ),
                }
            }
        }

        params
    }

    /// Returns the texture for a connection id, following layered textures.
    fn get_texture(
        &self,
        texture_map: &HashMap<i64, TextureHandle>,
        mut id: i64,
    ) -> Option<TextureHandle> {
        if let Some(objects) = self.objects() {
            if objects
                .children_named("LayeredTexture")
                .any(|node| node.id == Some(id))
            {
                if let Some(connections) = self.connections.get(&id) {
                    if let Some(child) = connections.children.first() {
                        id = child.id;
                    }
                }
            }
        }
        texture_map.get(&id).copied()
    }

    /// Parses `FBXTree.Objects.Deformer` (upstream `parseDeformers`).
    fn parse_deformers(&self) -> Deformers {
        let mut deformers = Deformers::default();
        let Some(objects) = self.objects() else {
            return deformers;
        };
        let deformer_nodes = objects.children_vec("Deformer");
        if deformer_nodes.is_empty() {
            return deformers;
        }

        for deformer_node in deformer_nodes {
            let id = deformer_node.id.unwrap_or(0);
            let relationships = self.connections.get(&id).cloned().unwrap_or_default();

            if deformer_node.attr_type.as_deref() == Some("Skin") {
                let mut skeleton = SkeletonData {
                    id,
                    geometry_id: relationships.parents.first().map_or(0, |p| p.id),
                    raw_bones: Vec::new(),
                    bones: Vec::new(),
                };
                for child in &relationships.children {
                    let Some(bone_node) = objects.child_with_id("Deformer", child.id) else {
                        continue;
                    };
                    if bone_node.attr_type.as_deref() != Some("Cluster") {
                        continue;
                    }
                    let mut raw_bone = RawBone {
                        id: child.id,
                        indices: Vec::new(),
                        weights: Vec::new(),
                        transform_link: matrix4_from_f64(
                            &bone_node.array("TransformLink").unwrap_or_default(),
                        ),
                    };
                    if let Some(indices) = bone_node.int_array("Indexes") {
                        raw_bone.indices = indices;
                        raw_bone.weights = bone_node.array("Weights").unwrap_or_default();
                    }
                    skeleton.raw_bones.push(raw_bone);
                }
                skeleton.bones = vec![None; skeleton.raw_bones.len()];
                deformers.skeletons.insert(id, skeleton);
            } else if deformer_node.attr_type.as_deref() == Some("BlendShape") {
                let mut morph_target = MorphTargetData {
                    id,
                    raw_targets: Vec::new(),
                };
                for child in &relationships.children {
                    let Some(channel_node) = objects.child_with_id("Deformer", child.id) else {
                        continue;
                    };
                    if channel_node.attr_type.as_deref() != Some("BlendShapeChannel") {
                        continue;
                    }
                    let geo_id = self.connections.get(&child.id).map_or(0, |c| {
                        c.children
                            .iter()
                            .find(|gc| gc.relationship.is_none())
                            .map_or(0, |gc| gc.id)
                    });
                    morph_target.raw_targets.push(RawMorphTarget {
                        name: channel_node.attr_name.clone().unwrap_or_default(),
                        initial_weight: channel_node
                            .prop_value("DeformPercent")
                            .and_then(FbxValue::as_f64)
                            .unwrap_or(0.0),
                        id: channel_node.id.unwrap_or(0),
                        full_weights: channel_node.array("FullWeights").unwrap_or_default(),
                        geo_id,
                    });
                }
                deformers.morph_targets.insert(id, morph_target);
            }
        }

        deformers
    }

    /// Parses `FBXTree.Objects.Geometry` (upstream `GeometryParser.parse`).
    fn parse_geometries(
        &self,
        scene: &mut Scene,
        deformers: &Deformers,
    ) -> FbxResult<HashMap<i64, GeometryHandle>> {
        let mut geometry_map = HashMap::new();
        let Some(objects) = self.objects() else {
            return Ok(geometry_map);
        };
        let geometry_nodes = objects.children_vec("Geometry");
        if geometry_nodes.is_empty() {
            return Ok(geometry_map);
        }

        let mut parser = GeometryParser {
            tree: self.tree,
            negative_material_indices: false,
        };

        for geometry_node in geometry_nodes {
            let id = geometry_node.id.unwrap_or(0);
            let relationships = self.connections.get(&id).cloned().unwrap_or_default();
            if let Some(geometry) =
                parser.parse_geometry(&relationships, geometry_node, deformers)?
            {
                geometry_map.insert(id, scene.world.insert_geometry(geometry));
            }
        }
        if parser.negative_material_indices {
            log::warn!(
                "THREE.FBXLoader: The FBX file contains invalid (negative) material indices. \
                 The asset might not render as expected."
            );
        }
        Ok(geometry_map)
    }

    /// Parses the scene graph and animations (upstream `parseScene`).
    fn parse_scene(
        &self,
        scene: &mut Scene,
        skeletons: &mut SkeletonStore,
        deformers: &mut Deformers,
        geometry_map: &HashMap<i64, GeometryHandle>,
        material_map: &HashMap<i64, MaterialHandle>,
    ) -> Vec<AnimationClip> {
        let mut transform_data: HashMap<ObjectHandle, TransformData> = HashMap::new();
        let model_map = self.parse_models(
            scene,
            skeletons,
            deformers,
            geometry_map,
            material_map,
            &mut transform_data,
        );

        // Attach models to their parents (upstream also applies
        // `setLookAtProperties` first, before the transform pass).
        for (id, handle) in &model_map {
            if let Some(model_node) = self
                .objects()
                .and_then(|objects| objects.child_with_id("Model", *id))
            {
                self.set_look_at_properties(scene, *handle, *id, model_node);
            }
            if let Some(connections) = self.connections.get(id) {
                for parent_connection in &connections.parents {
                    if let Some(parent) = model_map.get(&parent_connection.id) {
                        scene.add_child(*parent, *handle);
                    }
                }
            }
            if scene.world.object(*handle).and_then(|o| o.parent).is_none() {
                scene.add(*handle);
            }
        }

        self.add_global_scene_settings(scene);

        // Apply transforms in hierarchy order.
        let handles = collect_handles(scene, scene.root());
        for handle in handles {
            let Some(data) = transform_data.get(&handle).cloned() else {
                continue;
            };
            let mut data = data;
            if let Some(object) = scene.world.object(handle) {
                if let Some(parent) = object.parent {
                    if let Some(parent_object) = scene.world.object(parent) {
                        data.parent_matrix = Some(parent_object.matrix);
                        data.parent_matrix_world = Some(parent_object.matrix_world);
                    }
                }
            }
            let transform = generate_transform(&data);
            if let Some(object) = scene.world.object_mut(handle) {
                object.apply_matrix4(&transform);
            }
            three_core::object3d::update_world_matrix(
                &mut scene.world.objects,
                handle,
                false,
                true,
                true,
            );
        }

        // BindPose rest pose for bones that are not part of a skin cluster.
        let bind_pose_matrices = self.parse_pose_nodes();
        let mut cluster_bone_ids: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for skeleton in deformers.skeletons.values() {
            for bone in skeleton.bones.iter().flatten() {
                if let Some((id, _)) = model_map.iter().find(|(_, h)| **h == *bone) {
                    cluster_bone_ids.insert(*id);
                }
            }
        }

        let mut temp_matrix = Matrix4::new();
        for (id, handle) in &model_map {
            if !cluster_bone_ids.contains(id) {
                if let Some(bind_pose) = bind_pose_matrices.get(id) {
                    if let Some(object) = scene.world.object(*handle) {
                        if matches!(object.kind, ObjectKind::Bone) {
                            if let Some(parent) = object.parent {
                                if let Some(parent_object) = scene.world.object(parent) {
                                    temp_matrix.copy(&parent_object.matrix_world);
                                    temp_matrix.invert();
                                    temp_matrix.multiply(bind_pose);
                                }
                            } else {
                                temp_matrix.copy(bind_pose);
                            }
                            if let Some(object) = scene.world.object_mut(*handle) {
                                temp_matrix.decompose(
                                    &mut object.position,
                                    &mut object.quaternion,
                                    &mut object.scale,
                                );
                                object.update_matrix();
                                object.matrix_world.copy(bind_pose);
                            }
                        }
                    }
                }
            }
        }

        // Bind skeletons after transforms are applied.
        self.bind_skeleton(scene, skeletons, deformers, geometry_map, &model_map);

        // Animations.
        let animations = self.parse_animations(scene, &model_map, &transform_data);

        // Z-up correction.
        if let Some(global_settings) = self.tree.child("GlobalSettings") {
            let up_axis = global_settings.integer("UpAxis").unwrap_or(1);
            if up_axis == 2 {
                log::warn!(
                    "THREE.FBXLoader: You are loading an asset with a Z-UP coordinate system. \
                     The loader just rotates the asset to transform it into Y-UP. \
                     The vertex data are not converted."
                );
                if let Some(root) = scene.world.object_mut(scene.root()) {
                    root.quaternion =
                        Quaternion::from_axis_angle(&Vector3::UNIT_X, -std::f32::consts::FRAC_PI_2);
                    root.update_matrix();
                }
            }
        }

        animations
    }

    /// Parses `FBXTree.Objects.Model` (upstream `parseModels`).
    #[allow(clippy::too_many_arguments)]
    fn parse_models(
        &self,
        scene: &mut Scene,
        _skeletons: &mut SkeletonStore,
        deformers: &mut Deformers,
        geometry_map: &HashMap<i64, GeometryHandle>,
        material_map: &HashMap<i64, MaterialHandle>,
        transform_data: &mut HashMap<ObjectHandle, TransformData>,
    ) -> HashMap<i64, ObjectHandle> {
        let mut model_map = HashMap::new();
        let Some(objects) = self.objects() else {
            return model_map;
        };
        let model_nodes = objects.children_vec("Model");
        if model_nodes.is_empty() {
            return model_map;
        }

        for model_node in model_nodes {
            let id = model_node.id.unwrap_or(0);
            let relationships = self.connections.get(&id).cloned().unwrap_or_default();

            let mut model = self.build_skeleton(
                scene,
                &relationships,
                deformers,
                id,
                model_node.attr_name.as_deref(),
            );

            if model.is_none() {
                let handle: ObjectHandle = match model_node.attr_type.as_deref() {
                    Some("Camera") => self.create_camera(scene, &relationships),
                    Some("Light") => self.create_light(scene, &relationships),
                    Some("Mesh") => self
                        .create_mesh(scene, &relationships, geometry_map, material_map)
                        .into(),
                    Some("NurbsCurve") => self.create_curve(scene, &relationships, geometry_map),
                    Some("LimbNode") | Some("Root") => Bone::new().insert(&mut scene.world),
                    _ => scene.create_group(),
                };

                let name = model_node
                    .attr_name
                    .as_deref()
                    .map(sanitize_node_name)
                    .unwrap_or_default();
                if let Some(object) = scene.world.object_mut(handle) {
                    object.name = name;
                }
                model = Some(handle);
            }

            let handle = model.unwrap_or_else(|| scene.create_group());
            self.get_transform_data(handle, model_node, transform_data);
            model_map.insert(id, handle);
        }

        model_map
    }

    /// Applies `LookAtProperty` connections (upstream `setLookAtProperties`).
    ///
    /// When the model node has a `LookAtProperty` and a connection with the
    /// `LookAtProperty` relationship points at another model, that model is
    /// rotated to face the target's `Lcl_Translation`. Upstream moves the
    /// target object of directional/spot lights instead; the core `Light`
    /// payload has no target field, so only the `lookAt` path is applied
    /// (point lights and non-light objects).
    fn set_look_at_properties(
        &self,
        scene: &mut Scene,
        handle: ObjectHandle,
        id: i64,
        model_node: &FbxNode,
    ) {
        // `'LookAtProperty' in modelNode` — direct property or P entry.
        let has_look_at = model_node.child("LookAtProperty").is_some()
            || model_node
                .named
                .iter()
                .any(|(name, _)| name == "LookAtProperty")
            || model_node
                .properties
                .iter()
                .any(|(name, _)| name == "LookAtProperty");
        if !has_look_at {
            return;
        }

        let Some(connections) = self.connections.get(&id) else {
            return;
        };
        for child in &connections.children {
            if child.relationship.as_deref() != Some("LookAtProperty") {
                continue;
            }
            let Some(target_node) = self
                .objects()
                .and_then(|objects| objects.child_with_id("Model", child.id))
            else {
                continue;
            };
            // `'Lcl_Translation' in lookAtTarget`
            let Some(pos) = target_node.array("Lcl_Translation") else {
                continue;
            };
            if pos.len() < 3 {
                continue;
            }
            let target = Vector3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32);

            // Upstream: `model.target !== undefined` (directional/spot lights)
            // moves the target object; everything else calls `lookAt`.
            let is_targeted_light = scene
                .world
                .object(handle)
                .and_then(|object| match object.kind {
                    ObjectKind::Light(light_handle) => {
                        scene.world.light(light_handle).map(|light| {
                            !matches!(light.kind, LightKind::Point | LightKind::Ambient)
                        })
                    }
                    _ => None,
                })
                .unwrap_or(false);
            if !is_targeted_light {
                scene.look_at(handle, target);
            }
        }
    }

    /// Builds a bone for a model that is a skin cluster (upstream `buildSkeleton`).
    fn build_skeleton(
        &self,
        scene: &mut Scene,
        relationships: &Connections,
        deformers: &mut Deformers,
        id: i64,
        name: Option<&str>,
    ) -> Option<ObjectHandle> {
        let mut bone: Option<ObjectHandle> = None;

        for parent in &relationships.parents {
            for skeleton_id in deformers.skeletons.keys().copied().collect::<Vec<_>>() {
                let raw_bone_index = deformers.skeletons.get(&skeleton_id).and_then(|skeleton| {
                    skeleton
                        .raw_bones
                        .iter()
                        .position(|raw_bone| raw_bone.id == parent.id)
                });
                let Some(raw_bone_index) = raw_bone_index else {
                    continue;
                };
                let transform_link = deformers
                    .skeletons
                    .get(&skeleton_id)
                    .and_then(|skeleton| skeleton.raw_bones.get(raw_bone_index))
                    .map(|raw_bone| raw_bone.transform_link)
                    .unwrap_or_default();

                let sub_bone = bone;
                let mut bone_object = Bone::new();
                if let Some(name) = name {
                    bone_object = Bone::with_name(&sanitize_node_name(name));
                }
                let handle = bone_object.insert(&mut scene.world);
                if let Some(object) = scene.world.object_mut(handle) {
                    object.matrix_world = transform_link;
                }
                if let Some(skeleton) = deformers.skeletons.get_mut(&skeleton_id) {
                    if raw_bone_index < skeleton.bones.len() {
                        skeleton.bones[raw_bone_index] = Some(handle);
                    }
                }
                if let Some(sub) = sub_bone {
                    scene.add_child(handle, sub);
                }
                bone = Some(handle);
                let _ = id;
            }
        }

        bone
    }

    /// Creates a camera model (upstream `createCamera`).
    ///
    /// Upstream falls back to a plain `Object3D` when the `NodeAttribute` is
    /// missing, when the projection type is orthographic (with a warning) or
    /// unknown (with a warning). A perspective camera honours `FocalLength`
    /// (`PerspectiveCamera.setFocalLength`, film gauge 35).
    fn create_camera(&self, scene: &mut Scene, relationships: &Connections) -> ObjectHandle {
        let mut camera_attribute: Option<&FbxNode> = None;
        for child in &relationships.children {
            if let Some(attr) = self
                .objects()
                .and_then(|o| o.child_with_id("NodeAttribute", child.id))
            {
                camera_attribute = Some(attr);
            }
        }

        let Some(camera_attribute) = camera_attribute else {
            return scene.create_group();
        };

        let type_ = i32::from(camera_attribute.number("CameraProjectionType") == Some(1.0));

        let near_clipping_plane = camera_attribute
            .number("NearPlane")
            .map_or(1.0, |v| v as f32 / 1000.0);
        let far_clipping_plane = camera_attribute
            .number("FarPlane")
            .map_or(1000.0, |v| v as f32 / 1000.0);

        let mut width = 1920.0f32;
        let mut height = 1080.0f32;
        if let (Some(w), Some(h)) = (
            camera_attribute.number("AspectWidth"),
            camera_attribute.number("AspectHeight"),
        ) {
            width = w as f32;
            height = h as f32;
        }
        let aspect = width / height;

        let mut fov = camera_attribute
            .number("FieldOfView")
            .map_or(45.0, |v| v as f32);

        // `PerspectiveCamera.setFocalLength` with the default film gauge 35:
        // `fov = 2 * atan(0.5 * (35 / max(aspect, 1)) / focalLength)`.
        if let Some(focal_length) = camera_attribute.number("FocalLength") {
            let film_height = 35.0 / aspect.max(1.0);
            let v_extent_slope = 0.5 * film_height / focal_length as f32;
            fov = 2.0 * v_extent_slope.atan().to_degrees();
        }

        match type_ {
            0 => {
                let camera_handle = scene.create_camera();
                if let Some(camera) = scene.world.camera_mut(camera_handle) {
                    camera.near = near_clipping_plane;
                    camera.far = far_clipping_plane;
                    camera.kind = CameraKind::Perspective { fov, aspect };
                }
                camera_handle.into()
            }
            1 => {
                log::warn!("THREE.FBXLoader: Orthographic cameras not supported yet.");
                scene.create_group()
            }
            _ => {
                log::warn!("THREE.FBXLoader: Unknown camera type {type_}.");
                scene.create_group()
            }
        }
    }

    /// Creates a light model (upstream `createLight`).
    ///
    /// The core `Light` payload only stores `kind`, `color`, `intensity` and
    /// `cast_shadow`; the typed light parameters (distance, decay, angle,
    /// penumbra) are parsed but not represented in the arena payload.
    /// Upstream falls back to a plain `Object3D` when the `NodeAttribute` is
    /// missing and warns for unknown light types (defaulting to a point
    /// light).
    fn create_light(&self, scene: &mut Scene, relationships: &Connections) -> ObjectHandle {
        let mut light_attribute: Option<&FbxNode> = None;
        for child in &relationships.children {
            if let Some(attr) = self
                .objects()
                .and_then(|o| o.child_with_id("NodeAttribute", child.id))
            {
                light_attribute = Some(attr);
            }
        }

        let Some(light_attribute) = light_attribute else {
            return scene.create_group();
        };

        // LightType can be undefined for Point lights.
        let type_ = light_attribute.number("LightType").map_or(0, |v| v as i32);

        let mut color = Color::new_hex(0xff_ffff);
        if let Some(value) = light_attribute.prop_value("Color") {
            color = color_from_prop(value);
        }

        let mut intensity = light_attribute
            .number("Intensity")
            .map_or(1.0, |v| v as f32 / 100.0);
        if light_attribute.number("CastLightOnObject") == Some(0.0) {
            intensity = 0.0;
        }

        let kind = match type_ {
            0 => LightKind::Point,
            1 => LightKind::Directional,
            2 => LightKind::Spot,
            _ => {
                log::warn!(
                    "THREE.FBXLoader: Unknown light type {}, defaulting to a PointLight.",
                    type_
                );
                LightKind::Point
            }
        };

        let light_handle = scene.create_light();
        if let Some(light) = scene.world.light_mut(light_handle) {
            light.kind = kind;
            light.color = color;
            light.intensity = intensity;
            if light_attribute.number("CastShadows") == Some(1.0) {
                light.cast_shadow = true;
            }
        }

        light_handle.into()
    }

    /// Creates a mesh model (upstream `createMesh`).
    fn create_mesh(
        &self,
        scene: &mut Scene,
        relationships: &Connections,
        geometry_map: &HashMap<i64, GeometryHandle>,
        material_map: &HashMap<i64, MaterialHandle>,
    ) -> MeshHandle {
        let mut geometry: Option<GeometryHandle> = None;
        let mut materials: Vec<MaterialHandle> = Vec::new();

        for child in &relationships.children {
            if let Some(geo) = geometry_map.get(&child.id) {
                geometry = Some(*geo);
            }
            if let Some(material) = material_map.get(&child.id) {
                materials.push(*material);
            }
        }

        let material = materials.first().copied().unwrap_or_else(|| {
            let default = MeshPhongMaterial::new(MeshPhongMaterialParameters {
                color: Color::new_hex(0xcc_cccc),
                ..Default::default()
            });
            scene.world.insert_material(default)
        });

        let geometry = geometry.unwrap_or_else(|| {
            let geo = BufferGeometry::new();
            scene.world.insert_geometry(geo)
        });

        let mesh_handle = scene.create_mesh(geometry, material);

        // Vertex colors.
        let has_colors = scene
            .world
            .geometry::<BufferGeometry>(geometry)
            .is_some_and(|geo| geo.attributes.contains_key("color"));
        if has_colors {
            if let Some(material) = scene.world.material_mut::<MeshPhongMaterial>(material) {
                material.parameters.vertex_colors = true;
            }
            if let Some(material) = scene.world.material_mut::<MeshLambertMaterial>(material) {
                material.parameters.vertex_colors = true;
            }
        }

        // Morph target dictionary (names are stored in geometry.user_data).
        let morph_names =
            scene
                .world
                .geometry::<BufferGeometry>(geometry)
                .and_then(|geo| match &geo.user_data {
                    three_geometries::Value::Object(map) => match map.get("morphTargets") {
                        Some(three_geometries::Value::Array(names)) => Some(
                            names
                                .iter()
                                .filter_map(|name| match name {
                                    three_geometries::Value::String(s) => Some(s.clone()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    },
                    _ => None,
                });
        if let Some(names) = morph_names {
            if let Some(mesh) = scene.world.mesh_mut(mesh_handle) {
                mesh.morph_target_influences = vec![0.0; names.len()];
                for (index, name) in names.iter().enumerate() {
                    mesh.morph_target_dictionary
                        .insert(name.clone(), index as u32);
                }
            }
        }

        mesh_handle
    }

    /// Creates a NURBS curve model (upstream `createCurve`).
    fn create_curve(
        &self,
        scene: &mut Scene,
        relationships: &Connections,
        geometry_map: &HashMap<i64, GeometryHandle>,
    ) -> ObjectHandle {
        let geometry = relationships
            .children
            .iter()
            .find_map(|child| geometry_map.get(&child.id).copied());

        let material = LineBasicMaterial::new(LineBasicMaterialParameters {
            color: Color::new_hex(0x33_00ff),
            linewidth: 1.0,
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);

        let geometry = geometry.unwrap_or_else(|| {
            let geo = BufferGeometry::new();
            scene.world.insert_geometry(geo)
        });

        // three-core has no Line payload; a NURBS curve is represented as a
        // mesh with the line material (documented limitation).
        let mesh_handle = scene.create_mesh(geometry, material_handle);
        mesh_handle.into()
    }

    /// Parses the model transform data (upstream `getTransformData`).
    fn get_transform_data(
        &self,
        handle: ObjectHandle,
        model_node: &FbxNode,
        transform_data: &mut HashMap<ObjectHandle, TransformData>,
    ) {
        let mut data = TransformData::default();
        if let Some(value) = model_node.prop_value("InheritType") {
            data.inherit_type = value.as_f64().map(|v| v as i64);
        }
        if let Some(value) = model_node.prop_value("RotationOrder") {
            if let Some(order) = value.as_f64() {
                data.euler_order = get_euler_order(order as i32);
            }
        } else {
            // Upstream `getTransformData`: `else transformData.eulerOrder =
            // getEulerOrder(0)`.
            data.euler_order = get_euler_order(0);
        }
        data.translation = model_node.array("Lcl_Translation");
        data.pre_rotation = model_node.array("PreRotation");
        data.rotation = model_node.array("Lcl_Rotation");
        data.post_rotation = model_node.array("PostRotation");
        data.scale = model_node.array("Lcl_Scaling");
        data.scaling_offset = model_node.array("ScalingOffset");
        data.scaling_pivot = model_node.array("ScalingPivot");
        data.rotation_offset = model_node.array("RotationOffset");
        data.rotation_pivot = model_node.array("RotationPivot");
        transform_data.insert(handle, data);
    }

    /// Adds global scene settings (upstream `addGlobalSceneSettings`).
    fn add_global_scene_settings(&self, scene: &mut Scene) {
        let Some(global_settings) = self.tree.child("GlobalSettings") else {
            return;
        };
        if let Some(value) = global_settings.prop_value("AmbientColor") {
            if let Some(array) = value.as_f64_array() {
                if array.len() >= 3 && (array[0] != 0.0 || array[1] != 0.0 || array[2] != 0.0) {
                    let mut color = Color::new();
                    color.set_rgb(array[0] as f32, array[1] as f32, array[2] as f32);
                    ColorManagement::to_working_color_space(&mut color, ColorSpace::Srgb);
                    let handle = scene.create_light();
                    if let Some(light_payload) = scene.world.light_mut(handle) {
                        light_payload.kind = LightKind::Ambient;
                        light_payload.color = color;
                        light_payload.intensity = 1.0;
                    }
                    if let Some(object) = scene.world.object_mut(handle.into()) {
                        object.name = "AmbientLight".to_string();
                    }
                }
            }
        }
    }

    /// Parses `FBXTree.Objects.Pose` (upstream `parsePoseNodes`).
    fn parse_pose_nodes(&self) -> HashMap<i64, Matrix4> {
        let mut bind_matrices = HashMap::new();
        let Some(objects) = self.objects() else {
            return bind_matrices;
        };
        let pose_nodes = objects.children_vec("Pose");
        if pose_nodes.is_empty() {
            return bind_matrices;
        }

        for pose_node in pose_nodes {
            if pose_node.attr_type.as_deref() != Some("BindPose") {
                continue;
            }
            let count = pose_node.integer("NbPoseNodes").unwrap_or(0);
            if count <= 0 {
                continue;
            }
            let pose_children: Vec<&FbxNode> = pose_node
                .children
                .iter()
                .filter(|node| node.name == "PoseNode")
                .collect();
            for pose_child in pose_children {
                let node_id = pose_child.integer("Node").unwrap_or(0);
                let matrix = matrix4_from_f64(&pose_child.array("Matrix").unwrap_or_default());
                bind_matrices.insert(node_id, matrix);
            }
        }
        bind_matrices
    }

    /// Binds skeletons to skinned meshes (upstream `bindSkeleton`).
    fn bind_skeleton(
        &self,
        scene: &mut Scene,
        skeletons: &mut SkeletonStore,
        deformers: &Deformers,
        geometry_map: &HashMap<i64, GeometryHandle>,
        model_map: &HashMap<i64, ObjectHandle>,
    ) {
        for (skeleton_id, skeleton) in &deformers.skeletons {
            let bone_inverses: Vec<Matrix4> = skeleton
                .raw_bones
                .iter()
                .map(|raw_bone| {
                    let mut inverse = raw_bone.transform_link;
                    inverse.invert();
                    inverse
                })
                .collect();

            let Some(parents) = self.connections.get(skeleton_id) else {
                continue;
            };
            for parent in &parents.parents {
                if !geometry_map.contains_key(&parent.id) {
                    continue;
                }
                let geo_relationships = self
                    .connections
                    .get(&parent.id)
                    .cloned()
                    .unwrap_or_default();
                for geo_parent in &geo_relationships.parents {
                    let Some(model) = model_map.get(&geo_parent.id).copied() else {
                        continue;
                    };
                    let mesh_handle =
                        scene
                            .world
                            .object(model)
                            .and_then(|object| match object.kind {
                                ObjectKind::Mesh(handle) => Some(handle),
                                _ => None,
                            });
                    let Some(mesh_handle) = mesh_handle else {
                        continue;
                    };

                    let bones: Vec<ObjectHandle> =
                        skeleton.bones.iter().filter_map(|bone| *bone).collect();
                    let skeleton_data = Skeleton::with_bone_inverses(bones, bone_inverses.clone());
                    let skeleton_handle = skeletons.insert(skeleton_data);

                    scene.update_matrix_world(true);
                    let bind_matrix = scene
                        .world
                        .object(model)
                        .map(|object| object.matrix_world)
                        .unwrap_or_default();

                    if let Some(mesh) = scene.world.mesh_mut(mesh_handle) {
                        mesh.skeleton = Some(skeleton_handle);
                        mesh.bind_matrix = bind_matrix;
                        let mut inverse = bind_matrix;
                        inverse.invert();
                        mesh.bind_matrix_inverse = inverse;
                    }
                }
            }
        }
    }

    /// Parses animations (upstream `AnimationParser.parse`).
    fn parse_animations(
        &self,
        scene: &Scene,
        model_map: &HashMap<i64, ObjectHandle>,
        transform_data: &HashMap<ObjectHandle, TransformData>,
    ) -> Vec<AnimationClip> {
        let parser = AnimationParser {
            tree: self.tree,
            connections: &self.connections,
            trim_animation_clips: self.trim_animation_clips,
        };
        parser.parse(scene, model_map, transform_data)
    }
}

/// Material parameters (upstream `parameters`).
#[derive(Debug, Clone, Default)]
struct MaterialParams {
    bump_scale: Option<f32>,
    color: Option<Color>,
    displacement_scale: Option<f32>,
    emissive: Option<Color>,
    emissive_intensity: Option<f32>,
    opacity: f32,
    transparent: bool,
    reflectivity: Option<f32>,
    shininess: Option<f32>,
    specular: Option<Color>,
    bump_map: Option<TextureHandle>,
    light_map: Option<TextureHandle>,
    ao_map: Option<TextureHandle>,
    map: Option<TextureHandle>,
    displacement_map: Option<TextureHandle>,
    emissive_map: Option<TextureHandle>,
    normal_map: Option<TextureHandle>,
    env_map: Option<TextureHandle>,
    specular_map: Option<TextureHandle>,
    alpha_map: Option<TextureHandle>,
    map_srgb: bool,
    emissive_map_srgb: bool,
    env_map_srgb: bool,
    env_map_equirect: bool,
    specular_map_srgb: bool,
}

/// Converts an FBX color property to a working-space [`Color`].
fn color_from_prop(value: &FbxValue) -> Color {
    let array = value.as_f64_array().unwrap_or_default();
    let mut color = Color::new();
    if array.len() >= 3 {
        color.set_rgb(array[0] as f32, array[1] as f32, array[2] as f32);
    }
    ColorManagement::to_working_color_space(&mut color, ColorSpace::Srgb);
    color
}

/// Decodes an embedded image blob into a [`Texture`].
///
/// Upstream `parseImage` only supports `bmp`, `jpg`, `jpeg`, `png`, `tif`,
/// `tga` and `webp`; any other extension logs a warning and yields no
/// texture.
fn decode_embedded_image(bytes: &[u8], filename: &str) -> Option<Texture> {
    let extension = filename.rsplit('.').next().unwrap_or("").to_lowercase();
    let supported = matches!(
        extension.as_str(),
        "bmp" | "jpg" | "jpeg" | "png" | "tif" | "tga" | "webp"
    );
    if !supported {
        log::warn!("FBXLoader: Image type \"{}\" is not supported.", extension);
        return None;
    }
    let image = image::load_from_memory(bytes).ok()?;
    let rgba = image.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let mut texture = DataTexture::new(rgba.into_raw(), width, height);
    texture.texture.color_space = ColorSpace::Srgb;
    texture.texture.flip_y = true;
    Some(texture.into_texture())
}

/// Returns the last `\`-separated path component (upstream
/// `images[id].split('\\').pop()`).
fn basename_windows(path: &str) -> String {
    path.rsplit('\\').next().unwrap_or(path).to_string()
}

/// Collects object handles in pre-order depth-first order.
fn collect_handles(scene: &Scene, root: ObjectHandle) -> Vec<ObjectHandle> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        out.push(handle);
        if let Some(object) = scene.world.object(handle) {
            for &child in object.children.iter().rev() {
                stack.push(child);
            }
        }
    }
    out
}

// ===========================================================================
// Geometry parser
// ===========================================================================

/// The geometry parser (upstream `GeometryParser`).
struct GeometryParser<'a> {
    tree: &'a FbxNode,
    negative_material_indices: bool,
}

impl GeometryParser<'_> {
    /// Parses one geometry node (upstream `GeometryParser.parseGeometry`).
    fn parse_geometry(
        &mut self,
        relationships: &Connections,
        geo_node: &FbxNode,
        deformers: &Deformers,
    ) -> FbxResult<Option<BufferGeometry>> {
        match geo_node.attr_type.as_deref() {
            Some("Mesh") => Ok(Some(self.parse_mesh_geometry(
                relationships,
                geo_node,
                deformers,
            )?)),
            Some("NurbsCurve") => Ok(Some(self.parse_nurbs_geometry(geo_node))),
            _ => Ok(None),
        }
    }

    /// Parses a mesh geometry node (upstream `parseMeshGeometry`).
    fn parse_mesh_geometry(
        &mut self,
        relationships: &Connections,
        geo_node: &FbxNode,
        deformers: &Deformers,
    ) -> FbxResult<BufferGeometry> {
        let model_nodes: Vec<&FbxNode> = relationships
            .parents
            .iter()
            .filter_map(|parent| {
                self.tree.child("Objects").and_then(|objects| {
                    objects
                        .children
                        .iter()
                        .find(|node| node.name == "Model" && node.id == Some(parent.id))
                })
            })
            .collect();

        // Don't create geometry if it is not associated with any models.
        if model_nodes.is_empty() {
            return Err(FbxError::Parse(
                "geometry is not associated with any model".to_string(),
            ));
        }

        let skeleton = relationships
            .children
            .iter()
            .find_map(|child| deformers.skeletons.get(&child.id));
        let morph_targets: Vec<&MorphTargetData> = relationships
            .children
            .iter()
            .filter_map(|child| deformers.morph_targets.get(&child.id))
            .collect();

        // Assume one model and get the preRotation from that.
        let model_node = model_nodes[0];
        let mut transform_data = TransformData::default();
        if let Some(value) = model_node.prop_value("RotationOrder") {
            if let Some(order) = value.as_f64() {
                transform_data.euler_order = get_euler_order(order as i32);
            }
        }
        if let Some(value) = model_node.prop_value("InheritType") {
            transform_data.inherit_type = value.as_f64().map(|v| v as i64);
        }
        transform_data.translation = model_node.array("GeometricTranslation");
        transform_data.rotation = model_node.array("GeometricRotation");
        transform_data.scale = model_node.array("GeometricScaling");
        let transform = generate_transform(&transform_data);

        Ok(self.gen_geometry(geo_node, skeleton, &morph_targets, &transform))
    }

    /// Generates a `BufferGeometry` from a geometry node (upstream `genGeometry`).
    fn gen_geometry(
        &mut self,
        geo_node: &FbxNode,
        skeleton: Option<&SkeletonData>,
        morph_targets: &[&MorphTargetData],
        pre_transform: &Matrix4,
    ) -> BufferGeometry {
        let mut geo = BufferGeometry::new();
        geo.name = geo_node.attr_name.clone().unwrap_or_default();

        let geo_info = self.parse_geo_node(geo_node, skeleton);
        let buffers = self.gen_buffers(&geo_info);

        let mut position_attr =
            BufferAttribute::new(buffers.vertex.iter().map(|&v| v as f32).collect(), 3);
        position_attr.apply_matrix4(pre_transform);
        geo.set_attribute("position", Attribute::F32(position_attr));

        if !buffers.colors.is_empty() {
            let color_attr =
                BufferAttribute::new(buffers.colors.iter().map(|&v| v as f32).collect(), 3);
            geo.set_attribute("color", Attribute::F32(color_attr));
        }

        if skeleton.is_some() {
            let skin_index = BufferAttribute::new(buffers.weights_indices, 4);
            geo.set_attribute("skinIndex", Attribute::U16(skin_index));
            let skin_weight = BufferAttribute::new(
                buffers.vertex_weights.iter().map(|&v| v as f32).collect(),
                4,
            );
            geo.set_attribute("skinWeight", Attribute::F32(skin_weight));
        }

        if !buffers.normal.is_empty() {
            let mut normal_matrix = Matrix3::new();
            normal_matrix.get_normal_matrix(pre_transform);
            let mut normal_attr =
                BufferAttribute::new(buffers.normal.iter().map(|&v| v as f32).collect(), 3);
            normal_attr.apply_normal_matrix(&normal_matrix);
            geo.set_attribute("normal", Attribute::F32(normal_attr));
        }

        for (i, uv) in buffers.uvs.iter().enumerate() {
            let name = if i == 0 {
                "uv".to_string()
            } else {
                format!("uv{i}")
            };
            let attr = BufferAttribute::new(uv.iter().map(|&v| v as f32).collect(), 2);
            geo.set_attribute(&name, Attribute::F32(attr));
        }

        if let Some(material) = &geo_info.material {
            if material.mapping_type != "AllSame" {
                let mut prev_material_index = buffers.material_index.first().copied().unwrap_or(0);
                let mut start_index = 0u32;
                for (i, &current_index) in buffers.material_index.iter().enumerate() {
                    if current_index != prev_material_index {
                        geo.add_group(
                            start_index,
                            i as u32 - start_index,
                            prev_material_index.max(0) as u32,
                        );
                        prev_material_index = current_index;
                        start_index = i as u32;
                    }
                }
                if let Some(last_group) = geo.groups.last().copied() {
                    let last_index = last_group.start + last_group.count;
                    if last_index != buffers.material_index.len() as u32 {
                        geo.add_group(
                            last_index,
                            buffers.material_index.len() as u32 - last_index,
                            prev_material_index.max(0) as u32,
                        );
                    }
                }
                if geo.groups.is_empty() {
                    geo.add_group(
                        0,
                        buffers.material_index.len() as u32,
                        prev_material_index.max(0) as u32,
                    );
                }
            }
        }

        self.add_morph_targets(&mut geo, geo_node, morph_targets, pre_transform);

        geo
    }

    /// Parses a geometry node into `GeoInfo` (upstream `parseGeoNode`).
    fn parse_geo_node(&self, geo_node: &FbxNode, skeleton: Option<&SkeletonData>) -> GeoInfo {
        let mut geo_info = GeoInfo {
            vertex_positions: geo_node.array("Vertices").unwrap_or_default(),
            vertex_indices: geo_node.array("PolygonVertexIndex").unwrap_or_default(),
            ..Default::default()
        };

        if let Some(color_layer) = geo_node
            .children
            .iter()
            .find(|n| n.name == "LayerElementColor")
        {
            if color_layer.child("Colors").is_some() {
                geo_info.color = Some(self.parse_vertex_colors(color_layer));
            }
        }

        if let Some(material_layer) = geo_node
            .children
            .iter()
            .find(|n| n.name == "LayerElementMaterial")
        {
            geo_info.material = Some(self.parse_material_indices(material_layer));
        }

        if let Some(normal_layer) = geo_node
            .children
            .iter()
            .find(|n| n.name == "LayerElementNormal")
        {
            geo_info.normal = Some(self.parse_normals(normal_layer));
        }

        let uv_layers: Vec<&FbxNode> = geo_node
            .children
            .iter()
            .filter(|n| n.name == "LayerElementUV")
            .collect();
        if !uv_layers.is_empty() {
            for uv_layer in uv_layers {
                if uv_layer.child("UV").is_some() {
                    geo_info.uv.push(self.parse_uvs(uv_layer));
                }
            }
        }

        if let Some(skeleton) = skeleton {
            for (i, raw_bone) in skeleton.raw_bones.iter().enumerate() {
                for (j, &index) in raw_bone.indices.iter().enumerate() {
                    let weight = raw_bone.weights.get(j).copied().unwrap_or(0.0);
                    geo_info
                        .weight_table
                        .entry(index)
                        .or_default()
                        .push(WeightEntry { id: i, weight });
                }
            }
        }

        geo_info
    }

    /// Generates the per-face buffers (upstream `genBuffers`).
    fn gen_buffers(&mut self, geo_info: &GeoInfo) -> Buffers {
        let mut buffers = Buffers::default();

        let mut polygon_index = 0usize;
        let mut face_length = 0usize;
        let mut displayed_weights_warning = false;

        let mut face_position_indexes: Vec<usize> = Vec::new();
        let mut face_normals: Vec<f64> = Vec::new();
        let mut face_colors: Vec<f64> = Vec::new();
        let mut face_uvs: Vec<Vec<f64>> = Vec::new();
        let mut face_weights: Vec<f64> = Vec::new();
        let mut face_weight_indices: Vec<u16> = Vec::new();

        for (polygon_vertex_index, &raw_vertex_index) in geo_info.vertex_indices.iter().enumerate()
        {
            let mut vertex_index = raw_vertex_index as i64;
            let mut end_of_face = false;

            // Negative numbers mark the end of a face; the last vertex index
            // is recovered with `^ -1`.
            if vertex_index < 0 {
                vertex_index ^= -1;
                end_of_face = true;
            }
            let vertex_index = vertex_index as usize;

            let mut weight_indices: Vec<u16> = Vec::new();
            let mut weights: Vec<f64> = Vec::new();

            face_position_indexes.push(vertex_index * 3);
            face_position_indexes.push(vertex_index * 3 + 1);
            face_position_indexes.push(vertex_index * 3 + 2);

            if let Some(color) = &geo_info.color {
                let data = get_data(polygon_vertex_index, polygon_index, vertex_index, color);
                face_colors.push(data[0]);
                face_colors.push(data[1]);
                face_colors.push(data[2]);
            }

            if geo_info.skeleton.is_some() {
                if let Some(entries) = geo_info.weight_table.get(&(vertex_index as i64)) {
                    for entry in entries {
                        weights.push(entry.weight);
                        weight_indices.push(entry.id as u16);
                    }
                }

                if weights.len() > 4 {
                    if !displayed_weights_warning {
                        log::warn!(
                            "THREE.FBXLoader: Vertex has more than 4 skinning weights assigned to vertex. \
                             Deleting additional weights."
                        );
                        displayed_weights_warning = true;
                    }
                    // Keep the four largest weights (upstream insertion sort).
                    let mut order: Vec<usize> = (0..weights.len()).collect();
                    order.sort_by(|&a, &b| {
                        weights[b]
                            .partial_cmp(&weights[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    order.truncate(4);
                    let mut w_index = [0u16; 4];
                    let mut weight_top4 = [0.0f64; 4];
                    for (slot, &idx) in order.iter().enumerate() {
                        w_index[slot] = weight_indices[idx];
                        weight_top4[slot] = weights[idx];
                    }
                    weight_indices = w_index.to_vec();
                    weights = weight_top4.to_vec();
                }

                while weights.len() < 4 {
                    weights.push(0.0);
                    weight_indices.push(0);
                }

                for i in 0..4 {
                    face_weights.push(weights[i]);
                    face_weight_indices.push(weight_indices[i]);
                }
            }

            if let Some(normal) = &geo_info.normal {
                let data = get_data(polygon_vertex_index, polygon_index, vertex_index, normal);
                face_normals.push(data[0]);
                face_normals.push(data[1]);
                face_normals.push(data[2]);
            }

            let mut material_index = 0i64;
            if let Some(material) = &geo_info.material {
                if material.mapping_type != "AllSame" {
                    material_index =
                        get_data(polygon_vertex_index, polygon_index, vertex_index, material)[0]
                            as i64;
                    if material_index < 0 {
                        self.negative_material_indices = true;
                        material_index = 0;
                    }
                }
            }

            if !geo_info.uv.is_empty() {
                for (i, uv) in geo_info.uv.iter().enumerate() {
                    let data = get_data(polygon_vertex_index, polygon_index, vertex_index, uv);
                    if face_uvs.len() <= i {
                        face_uvs.resize(i + 1, Vec::new());
                    }
                    face_uvs[i].push(data[0]);
                    face_uvs[i].push(data[1]);
                }
            }

            face_length += 1;

            if end_of_face {
                self.gen_face(
                    &mut buffers,
                    geo_info,
                    &face_position_indexes,
                    material_index,
                    &face_normals,
                    &face_colors,
                    &face_uvs,
                    &face_weights,
                    &face_weight_indices,
                    face_length,
                );

                polygon_index += 1;
                face_length = 0;

                face_position_indexes = Vec::new();
                face_normals = Vec::new();
                face_colors = Vec::new();
                face_uvs = Vec::new();
                face_weights = Vec::new();
                face_weight_indices = Vec::new();
            }
        }

        buffers
    }

    /// Generates the data for a single face (upstream `genFace`).
    #[allow(clippy::too_many_arguments)]
    fn gen_face(
        &self,
        buffers: &mut Buffers,
        geo_info: &GeoInfo,
        face_position_indexes: &[usize],
        material_index: i64,
        face_normals: &[f64],
        face_colors: &[f64],
        face_uvs: &[Vec<f64>],
        face_weights: &[f64],
        face_weight_indices: &[u16],
        face_length: usize,
    ) {
        let triangles: Vec<[u32; 3]> = if face_length > 3 {
            // Triangulate the n-gon with earcut.
            let positions = geo_info
                .base_vertex_positions
                .as_deref()
                .unwrap_or(&geo_info.vertex_positions);
            let mut vertices = Vec::new();
            for i in (0..face_position_indexes.len()).step_by(3) {
                vertices.push(Vector3::new(
                    positions[face_position_indexes[i]] as f32,
                    positions[face_position_indexes[i + 1]] as f32,
                    positions[face_position_indexes[i + 2]] as f32,
                ));
            }
            let (tangent, bitangent) = get_normal_tangent_and_bitangent(&vertices);
            let triangulation_input: Vec<Vector2> = vertices
                .iter()
                .map(|vertex| flatten_vertex(vertex, &tangent, &bitangent))
                .collect();
            three_geometries::ShapeUtils::triangulate_shape(&triangulation_input, &[])
        } else {
            vec![[0, 1, 2]]
        };

        for [i0, i1, i2] in triangles {
            for &i in &[i0, i1, i2] {
                let i = i as usize;
                buffers
                    .vertex
                    .push(geo_info.vertex_positions[face_position_indexes[i * 3]]);
                buffers
                    .vertex
                    .push(geo_info.vertex_positions[face_position_indexes[i * 3 + 1]]);
                buffers
                    .vertex
                    .push(geo_info.vertex_positions[face_position_indexes[i * 3 + 2]]);
            }

            if geo_info.skeleton.is_some() {
                for &i in &[i0, i1, i2] {
                    let i = i as usize;
                    for k in 0..4 {
                        buffers.vertex_weights.push(face_weights[i * 4 + k]);
                    }
                }
                for &i in &[i0, i1, i2] {
                    let i = i as usize;
                    for k in 0..4 {
                        buffers.weights_indices.push(face_weight_indices[i * 4 + k]);
                    }
                }
            }

            if geo_info.color.is_some() {
                for &i in &[i0, i1, i2] {
                    let i = i as usize;
                    for k in 0..3 {
                        buffers.colors.push(face_colors[i * 3 + k]);
                    }
                }
            }

            if let Some(material) = &geo_info.material {
                if material.mapping_type != "AllSame" {
                    for _ in 0..3 {
                        buffers.material_index.push(material_index);
                    }
                }
            }

            if geo_info.normal.is_some() {
                for &i in &[i0, i1, i2] {
                    let i = i as usize;
                    for k in 0..3 {
                        buffers.normal.push(face_normals[i * 3 + k]);
                    }
                }
            }

            if !geo_info.uv.is_empty() {
                for (j, _) in geo_info.uv.iter().enumerate() {
                    if buffers.uvs.len() <= j {
                        buffers.uvs.resize(j + 1, Vec::new());
                    }
                    for &i in &[i0, i1, i2] {
                        let i = i as usize;
                        buffers.uvs[j].push(face_uvs[j][i * 2]);
                        buffers.uvs[j].push(face_uvs[j][i * 2 + 1]);
                    }
                }
            }
        }
    }

    /// Adds morph targets (upstream `addMorphTargets`).
    fn add_morph_targets(
        &mut self,
        parent_geo: &mut BufferGeometry,
        parent_geo_node: &FbxNode,
        morph_targets: &[&MorphTargetData],
        pre_transform: &Matrix4,
    ) {
        if morph_targets.is_empty() {
            return;
        }

        parent_geo.morph_targets_relative = true;

        // Morph positions are deltas: only rotation/scale of the geometric
        // transform applies, not its translation.
        let mut morph_pre_transform = *pre_transform;
        morph_pre_transform.set_position(0.0, 0.0, 0.0);

        // Store the morph target names so the caller can populate the mesh's
        // morphTargetDictionary (BufferAttribute has no name field).
        let mut names: Vec<three_geometries::Value> = Vec::new();
        for morph_target in morph_targets {
            for raw_target in &morph_target.raw_targets {
                names.push(three_geometries::Value::String(raw_target.name.clone()));
            }
        }
        if !names.is_empty() {
            let mut user_data = parent_geo.user_data.clone();
            if let three_geometries::Value::Object(map) = &mut user_data {
                map.insert(
                    "morphTargets".to_string(),
                    three_geometries::Value::Array(names),
                );
            }
            parent_geo.user_data = user_data;
        }

        for morph_target in morph_targets {
            for raw_target in &morph_target.raw_targets {
                let morph_geo_node = self
                    .tree
                    .child("Objects")
                    .and_then(|o| o.child_with_id("Geometry", raw_target.geo_id));
                if let Some(morph_geo_node) = morph_geo_node {
                    self.gen_morph_geometry(
                        parent_geo,
                        parent_geo_node,
                        morph_geo_node,
                        &morph_pre_transform,
                    );
                }
            }
        }
    }

    /// Generates one morph target geometry (upstream `genMorphGeometry`).
    fn gen_morph_geometry(
        &mut self,
        parent_geo: &mut BufferGeometry,
        parent_geo_node: &FbxNode,
        morph_geo_node: &FbxNode,
        pre_transform: &Matrix4,
    ) {
        let base_positions = parent_geo_node.array("Vertices").unwrap_or_default();
        let base_indices = parent_geo_node
            .array("PolygonVertexIndex")
            .unwrap_or_default();
        let morph_positions_sparse = morph_geo_node.array("Vertices").unwrap_or_default();
        let morph_indices = morph_geo_node.int_array("Indexes").unwrap_or_default();

        let length = parent_geo
            .attributes
            .get("position")
            .map_or(0, |attr| attr.count() as usize * 3);
        let mut morph_positions = vec![0.0f64; length];

        for (i, &morph_index) in morph_indices.iter().enumerate() {
            let morph_index = morph_index as usize * 3;
            if morph_index + 2 < morph_positions.len() && i * 3 + 2 < morph_positions_sparse.len() {
                morph_positions[morph_index] = morph_positions_sparse[i * 3];
                morph_positions[morph_index + 1] = morph_positions_sparse[i * 3 + 1];
                morph_positions[morph_index + 2] = morph_positions_sparse[i * 3 + 2];
            }
        }

        let morph_geo_info = GeoInfo {
            vertex_indices: base_indices,
            vertex_positions: morph_positions,
            base_vertex_positions: Some(base_positions),
            ..Default::default()
        };
        let morph_buffers = self.gen_buffers(&morph_geo_info);

        let mut position_attr =
            BufferAttribute::new(morph_buffers.vertex.iter().map(|&v| v as f32).collect(), 3);
        position_attr.apply_matrix4(pre_transform);

        parent_geo
            .morph_attributes
            .entry("position".to_string())
            .or_default()
            .push(Attribute::F32(position_attr));
    }

    /// Parses normals (upstream `parseNormals`).
    fn parse_normals(&self, normal_node: &FbxNode) -> LayerInfo {
        let mapping_type = normal_node
            .string("MappingInformationType")
            .unwrap_or_default()
            .to_string();
        let reference_type = normal_node
            .string("ReferenceInformationType")
            .unwrap_or_default()
            .to_string();
        let buffer = normal_node.array("Normals").unwrap_or_default();
        let mut index_buffer = Vec::new();
        if reference_type == "IndexToDirect" {
            if let Some(index) = normal_node.int_array("NormalIndex") {
                index_buffer = index;
            } else if let Some(index) = normal_node.int_array("NormalsIndex") {
                index_buffer = index;
            }
        }
        LayerInfo {
            data_size: 3,
            buffer,
            indices: index_buffer.into_iter().map(|i| i as usize).collect(),
            mapping_type,
            reference_type,
        }
    }

    /// Parses UVs (upstream `parseUVs`).
    fn parse_uvs(&self, uv_node: &FbxNode) -> LayerInfo {
        let mapping_type = uv_node
            .string("MappingInformationType")
            .unwrap_or_default()
            .to_string();
        let reference_type = uv_node
            .string("ReferenceInformationType")
            .unwrap_or_default()
            .to_string();
        let buffer = uv_node.array("UV").unwrap_or_default();
        let mut index_buffer = Vec::new();
        if reference_type == "IndexToDirect" {
            if let Some(index) = uv_node.int_array("UVIndex") {
                index_buffer = index;
            }
        }
        LayerInfo {
            data_size: 2,
            buffer,
            indices: index_buffer.into_iter().map(|i| i as usize).collect(),
            mapping_type,
            reference_type,
        }
    }

    /// Parses vertex colors (upstream `parseVertexColors`).
    fn parse_vertex_colors(&self, color_node: &FbxNode) -> LayerInfo {
        let mapping_type = color_node
            .string("MappingInformationType")
            .unwrap_or_default()
            .to_string();
        let reference_type = color_node
            .string("ReferenceInformationType")
            .unwrap_or_default()
            .to_string();
        let mut buffer = color_node.array("Colors").unwrap_or_default();
        let mut index_buffer = Vec::new();
        if reference_type == "IndexToDirect" {
            if let Some(index) = color_node.int_array("ColorIndex") {
                index_buffer = index;
            }
        }

        // sRGB -> working color space.
        let mut i = 0usize;
        while i + 3 < buffer.len() {
            let mut color = Color::new();
            color.set_rgb(buffer[i] as f32, buffer[i + 1] as f32, buffer[i + 2] as f32);
            ColorManagement::to_working_color_space(&mut color, ColorSpace::Srgb);
            buffer[i] = f64::from(color.r);
            buffer[i + 1] = f64::from(color.g);
            buffer[i + 2] = f64::from(color.b);
            i += 4;
        }

        LayerInfo {
            data_size: 4,
            buffer,
            indices: index_buffer.into_iter().map(|i| i as usize).collect(),
            mapping_type,
            reference_type,
        }
    }

    /// Parses material indices (upstream `parseMaterialIndices`).
    fn parse_material_indices(&self, material_node: &FbxNode) -> LayerInfo {
        let mapping_type = material_node
            .string("MappingInformationType")
            .unwrap_or_default()
            .to_string();
        let reference_type = material_node
            .string("ReferenceInformationType")
            .unwrap_or_default()
            .to_string();

        if mapping_type == "NoMappingInformation" {
            return LayerInfo {
                data_size: 1,
                buffer: vec![0.0],
                indices: vec![0],
                mapping_type: "AllSame".to_string(),
                reference_type,
            };
        }

        let material_index_buffer = material_node.array("Materials").unwrap_or_default();
        let material_indices: Vec<usize> = (0..material_index_buffer.len()).collect();

        LayerInfo {
            data_size: 1,
            buffer: material_index_buffer,
            indices: material_indices,
            mapping_type,
            reference_type,
        }
    }

    /// Generates a NURBS geometry (upstream `parseNurbsGeometry`).
    fn parse_nurbs_geometry(&self, geo_node: &FbxNode) -> BufferGeometry {
        let order = geo_node.integer("Order");
        let Some(order) = order else {
            log::error!("THREE.FBXLoader: Invalid Order given for geometry ID");
            return BufferGeometry::new();
        };
        let degree = (order - 1).max(0) as usize;

        let knots = geo_node.array("KnotVector").unwrap_or_default();
        let points_values = geo_node.array("Points").unwrap_or_default();
        let mut control_points: Vec<Vector4> = Vec::new();
        for chunk in points_values.chunks(4) {
            if chunk.len() == 4 {
                control_points.push(Vector4::new(
                    chunk[0] as f32,
                    chunk[1] as f32,
                    chunk[2] as f32,
                    chunk[3] as f32,
                ));
            }
        }

        let mut start_knot: Option<usize> = None;
        let mut end_knot: Option<usize> = None;
        if geo_node.string("Form") == Some("Closed") {
            if let Some(first) = control_points.first().copied() {
                control_points.push(first);
            }
        } else if geo_node.string("Form") == Some("Periodic") {
            start_knot = Some(degree);
            end_knot = Some(knots.len().saturating_sub(1 + degree));
            for i in 0..degree {
                if let Some(point) = control_points.get(i).copied() {
                    control_points.push(point);
                }
            }
        }

        let points = nurbs_points(
            degree,
            &knots,
            &control_points,
            start_knot,
            end_knot,
            control_points.len() * 12,
        );

        let mut geometry = BufferGeometry::new();
        geometry.set_from_points(&points);
        geometry
    }
}

/// Extracts the data for one polygon vertex (upstream `getData`).
fn get_data(
    polygon_vertex_index: usize,
    polygon_index: usize,
    vertex_index: usize,
    info: &LayerInfo,
) -> [f64; 4] {
    let mut index = match info.mapping_type.as_str() {
        "ByPolygonVertex" => polygon_vertex_index,
        "ByPolygon" => polygon_index,
        "ByVertice" => vertex_index,
        "AllSame" => info.indices.first().copied().unwrap_or(0),
        _ => {
            log::warn!(
                "THREE.FBXLoader: unknown attribute mapping type {}",
                info.mapping_type
            );
            0
        }
    };

    if info.reference_type == "IndexToDirect" {
        index = info.indices.get(index).copied().unwrap_or(0);
    }

    let from = index * info.data_size;
    let to = from + info.data_size;
    let mut out = [0.0f64; 4];
    for (slot, value) in out.iter_mut().zip(info.buffer.iter().take(to).skip(from)) {
        *slot = *value;
    }
    out
}

/// Newell's method for the face normal (upstream `getNormalNewell`).
fn get_normal_newell(vertices: &[Vector3]) -> Vector3 {
    let mut normal = Vector3::new(0.0, 0.0, 0.0);
    for (i, current) in vertices.iter().enumerate() {
        let next = vertices[(i + 1) % vertices.len()];
        normal.x += (current.y - next.y) * (current.z + next.z);
        normal.y += (current.z - next.z) * (current.x + next.x);
        normal.z += (current.x - next.x) * (current.y + next.y);
    }
    normal.normalize()
}

/// Computes the face normal, tangent and bitangent (upstream
/// `getNormalTangentAndBitangent`).
fn get_normal_tangent_and_bitangent(vertices: &[Vector3]) -> (Vector3, Vector3) {
    let normal_vector = get_normal_newell(vertices);
    // Avoid up being equal or almost equal to normalVector.
    let up = if normal_vector.z.abs() > 0.5 {
        Vector3::new(0.0, 1.0, 0.0)
    } else {
        Vector3::new(0.0, 0.0, 1.0)
    };
    let tangent = up.cross(&normal_vector).normalize();
    let bitangent = normal_vector.cross(&tangent).normalize();
    (tangent, bitangent)
}

/// Flattens a vertex into the tangent/bitangent plane (upstream `flattenVertex`).
fn flatten_vertex(
    vertex: &Vector3,
    normal_tangent: &Vector3,
    normal_bitangent: &Vector3,
) -> Vector2 {
    Vector2::new(vertex.dot(normal_tangent), vertex.dot(normal_bitangent))
}

/// Evaluates a NURBS curve with Cox–de Boor recursion.
///
/// This is a self-contained replacement for the upstream `NURBSCurve.js`
/// dependency.
fn nurbs_points(
    degree: usize,
    knots: &[f64],
    control_points: &[Vector4],
    start_knot: Option<usize>,
    end_knot: Option<usize>,
    divisions: usize,
) -> Vec<Vector3> {
    if control_points.is_empty() || knots.len() < control_points.len() + degree + 1 {
        return Vec::new();
    }
    let start = start_knot.unwrap_or(degree) as f64;
    let end = end_knot.unwrap_or(knots.len() - control_points.len() - 1) as f64;
    let mut points = Vec::with_capacity(divisions + 1);
    for i in 0..=divisions {
        let t = if divisions == 0 {
            start
        } else {
            start + (end - start) * (i as f64 / divisions as f64)
        };
        points.push(nurbs_point(degree, knots, control_points, t));
    }
    points
}

/// Evaluates one NURBS point.
fn nurbs_point(degree: usize, knots: &[f64], control_points: &[Vector4], t: f64) -> Vector3 {
    let n = control_points.len();
    let weights: Vec<f64> = (0..n).map(|i| nurbs_basis(i, degree, t, knots)).collect();
    let mut x = 0.0;
    let mut y = 0.0;
    let mut z = 0.0;
    let mut w = 0.0;
    for (i, point) in control_points.iter().enumerate() {
        let weight = weights[i] * f64::from(point.w);
        x += f64::from(point.x) * weight;
        y += f64::from(point.y) * weight;
        z += f64::from(point.z) * weight;
        w += weight;
    }
    if w == 0.0 {
        Vector3::new(x as f32, y as f32, z as f32)
    } else {
        Vector3::new((x / w) as f32, (y / w) as f32, (z / w) as f32)
    }
}

/// Cox–de Boor basis function.
fn nurbs_basis(i: usize, degree: usize, t: f64, knots: &[f64]) -> f64 {
    if degree == 0 {
        let left = knots.get(i).copied().unwrap_or(0.0);
        let right = knots.get(i + 1).copied().unwrap_or(0.0);
        if left <= t && t < right { 1.0 } else { 0.0 }
    } else {
        let mut result = 0.0;
        let denom1 =
            knots.get(i + degree).copied().unwrap_or(0.0) - knots.get(i).copied().unwrap_or(0.0);
        if denom1 != 0.0 {
            result += (t - knots.get(i).copied().unwrap_or(0.0)) / denom1
                * nurbs_basis(i, degree - 1, t, knots);
        }
        let denom2 = knots.get(i + degree + 1).copied().unwrap_or(0.0)
            - knots.get(i + 1).copied().unwrap_or(0.0);
        if denom2 != 0.0 {
            result += (knots.get(i + degree + 1).copied().unwrap_or(0.0) - t) / denom2
                * nurbs_basis(i + 1, degree - 1, t, knots);
        }
        result
    }
}

// ===========================================================================
// Animation parser
// ===========================================================================

/// The animation parser (upstream `AnimationParser`).
struct AnimationParser<'a> {
    tree: &'a FbxNode,
    connections: &'a HashMap<i64, Connections>,
    trim_animation_clips: bool,
}

impl<'a> AnimationParser<'a> {
    /// Returns the model node with the given id.
    fn model_node(&self, id: i64) -> Option<&'a FbxNode> {
        self.tree.child("Objects")?.child_with_id("Model", id)
    }

    /// Parses all animation clips (upstream `AnimationParser.parse`).
    fn parse(
        &self,
        scene: &Scene,
        model_map: &HashMap<i64, ObjectHandle>,
        transform_data: &HashMap<ObjectHandle, TransformData>,
    ) -> Vec<AnimationClip> {
        let mut clips = Vec::new();
        if let Some(raw_clips) = self.parse_clips(scene, model_map, transform_data) {
            for raw_clip in raw_clips.into_values() {
                clips.push(self.add_clip(raw_clip, scene));
            }
        }
        clips
    }

    /// Returns the raw clips, or `None` when there are no animation curves.
    fn parse_clips(
        &self,
        scene: &Scene,
        model_map: &HashMap<i64, ObjectHandle>,
        transform_data: &HashMap<ObjectHandle, TransformData>,
    ) -> Option<HashMap<i64, RawClip>> {
        let objects = self.tree.child("Objects")?;
        // Since the actual transformation data is stored in
        // FBXTree.Objects.AnimationCurve, if this is undefined we can safely
        // assume there are no animations.
        objects.children_named("AnimationCurve").next()?;

        let mut curve_nodes_map = self.parse_animation_curve_nodes();
        self.parse_animation_curves(&mut curve_nodes_map);
        let layers_map =
            self.parse_animation_layers(&curve_nodes_map, scene, model_map, transform_data);
        Some(self.parse_anim_stacks(&layers_map))
    }

    /// Parses `FBXTree.Objects.AnimationCurveNode` (upstream
    /// `parseAnimationCurveNodes`).
    fn parse_animation_curve_nodes(&self) -> HashMap<i64, CurveNode> {
        let mut map = HashMap::new();
        let Some(objects) = self.tree.child("Objects") else {
            return map;
        };
        let raw_curve_nodes = objects.children_vec("AnimationCurveNode");
        if raw_curve_nodes.is_empty() {
            return map;
        }

        for raw_curve_node in raw_curve_nodes {
            let attr_name = raw_curve_node.attr_name.clone().unwrap_or_default();
            if attr_name.contains('S')
                || attr_name.contains('R')
                || attr_name.contains('T')
                || attr_name.contains("DeformPercent")
            {
                let curve_node = CurveNode {
                    id: raw_curve_node.id.unwrap_or(0),
                    attr: attr_name,
                    curves: HashMap::new(),
                };
                map.insert(curve_node.id, curve_node);
            }
        }
        map
    }

    /// Parses `FBXTree.Objects.AnimationCurve` (upstream `parseAnimationCurves`).
    fn parse_animation_curves(&self, curve_nodes_map: &mut HashMap<i64, CurveNode>) {
        let Some(objects) = self.tree.child("Objects") else {
            return;
        };
        let raw_curves = objects.children_vec("AnimationCurve");
        if raw_curves.is_empty() {
            return;
        }

        for raw_curve in raw_curves {
            let animation_curve = AnimationCurve {
                id: raw_curve.id.unwrap_or(0),
                times: raw_curve
                    .array("KeyTime")
                    .unwrap_or_default()
                    .iter()
                    .map(|&time| convert_fbx_time_to_seconds(time) as f32)
                    .collect(),
                values: raw_curve
                    .array("KeyValueFloat")
                    .unwrap_or_default()
                    .iter()
                    .map(|&value| value as f32)
                    .collect(),
            };

            if let Some(relationships) = self.connections.get(&animation_curve.id) {
                let Some(parent) = relationships.parents.first() else {
                    continue;
                };
                let animation_curve_id = parent.id;
                let animation_curve_relationship = parent.relationship.clone().unwrap_or_default();
                let Some(curve_node) = curve_nodes_map.get_mut(&animation_curve_id) else {
                    continue;
                };
                if animation_curve_relationship.contains('X') {
                    curve_node.curves.insert("x".to_string(), animation_curve);
                } else if animation_curve_relationship.contains('Y') {
                    curve_node.curves.insert("y".to_string(), animation_curve);
                } else if animation_curve_relationship.contains('Z') {
                    curve_node.curves.insert("z".to_string(), animation_curve);
                } else if animation_curve_relationship.contains("DeformPercent") {
                    curve_node
                        .curves
                        .insert("morph".to_string(), animation_curve);
                }
            }
        }
    }

    /// Parses `FBXTree.Objects.AnimationLayer` (upstream `parseAnimationLayers`).
    #[allow(clippy::too_many_arguments)]
    fn parse_animation_layers(
        &self,
        curve_nodes_map: &HashMap<i64, CurveNode>,
        scene: &Scene,
        model_map: &HashMap<i64, ObjectHandle>,
        transform_data: &HashMap<ObjectHandle, TransformData>,
    ) -> HashMap<i64, Vec<LayerCurveNode>> {
        let mut layers_map = HashMap::new();
        let Some(objects) = self.tree.child("Objects") else {
            return layers_map;
        };
        let raw_layers = objects.children_vec("AnimationLayer");
        if raw_layers.is_empty() {
            return layers_map;
        }

        for raw_layer in raw_layers {
            let layer_id = raw_layer.id.unwrap_or(0);
            let mut layer_curve_nodes: Vec<Option<LayerCurveNode>> = Vec::new();

            if let Some(connection) = self.connections.get(&layer_id) {
                for (i, child) in connection.children.iter().enumerate() {
                    let Some(curve_node) = curve_nodes_map.get(&child.id) else {
                        continue;
                    };

                    let has_xyz = curve_node.curves.contains_key("x")
                        || curve_node.curves.contains_key("y")
                        || curve_node.curves.contains_key("z");

                    if has_xyz {
                        if layer_curve_nodes.len() <= i {
                            layer_curve_nodes.resize(i + 1, None);
                        }
                        if layer_curve_nodes[i].is_none() {
                            let filtered_parents: Vec<Connection> = self
                                .connections
                                .get(&child.id)
                                .map(|c| {
                                    c.parents
                                        .iter()
                                        .filter(|parent| parent.relationship.is_some())
                                        .cloned()
                                        .collect()
                                })
                                .unwrap_or_default();
                            if filtered_parents.is_empty() {
                                continue;
                            }
                            let model_id = filtered_parents[0].id;
                            let Some(raw_model) = self.model_node(model_id) else {
                                log::warn!("THREE.FBXLoader: Encountered a unused curve.");
                                continue;
                            };
                            let model_name = raw_model
                                .attr_name
                                .as_deref()
                                .map(sanitize_node_name)
                                .unwrap_or_default();
                            let mut node = LayerCurveNode {
                                model_name,
                                id: raw_model.id.unwrap_or(0),
                                initial_position: [0.0, 0.0, 0.0],
                                initial_rotation: [0.0, 0.0, 0.0],
                                initial_scale: [1.0, 1.0, 1.0],
                                ..Default::default()
                            };
                            if let Some(handle) = model_map.get(&raw_model.id.unwrap_or(0)) {
                                if let Some(object) = scene.world.object(*handle) {
                                    node.transform = Some(object.matrix);
                                    if let Some(data) = transform_data.get(handle) {
                                        node.euler_order = Some(data.euler_order);
                                        if let Some(rotation) = &data.rotation {
                                            node.initial_rotation = [
                                                rotation.first().copied().unwrap_or(0.0) as f32,
                                                rotation.get(1).copied().unwrap_or(0.0) as f32,
                                                rotation.get(2).copied().unwrap_or(0.0) as f32,
                                            ];
                                        }
                                    }
                                }
                            }
                            if node.transform.is_none() {
                                node.transform = Some(Matrix4::new());
                            }
                            if let Some(pre) = raw_model.array("PreRotation") {
                                node.pre_rotation = Some(pre);
                            }
                            if let Some(post) = raw_model.array("PostRotation") {
                                node.post_rotation = Some(post);
                            }
                            layer_curve_nodes[i] = Some(node);
                        }
                        if let Some(node) = layer_curve_nodes[i].as_mut() {
                            node.curves
                                .insert(curve_node.attr.clone(), curve_node.clone());
                        }
                    } else if curve_node.curves.contains_key("morph") {
                        if layer_curve_nodes.len() <= i {
                            layer_curve_nodes.resize(i + 1, None);
                        }
                        if layer_curve_nodes[i].is_none() {
                            let filtered_parents: Vec<Connection> = self
                                .connections
                                .get(&child.id)
                                .map(|c| {
                                    c.parents
                                        .iter()
                                        .filter(|parent| parent.relationship.is_some())
                                        .cloned()
                                        .collect()
                                })
                                .unwrap_or_default();
                            if filtered_parents.is_empty() {
                                continue;
                            }
                            let deformer_id = filtered_parents[0].id;
                            let morpher_id = self
                                .connections
                                .get(&deformer_id)
                                .and_then(|c| c.parents.first())
                                .map_or(0, |p| p.id);
                            let geo_id = self
                                .connections
                                .get(&morpher_id)
                                .and_then(|c| c.parents.first())
                                .map_or(0, |p| p.id);
                            let model_id = self
                                .connections
                                .get(&geo_id)
                                .and_then(|c| c.parents.first())
                                .map_or(0, |p| p.id);
                            if let Some(raw_model) = self.model_node(model_id) {
                                let model_name = raw_model
                                    .attr_name
                                    .as_deref()
                                    .map(sanitize_node_name)
                                    .unwrap_or_default();
                                let morph_name = objects
                                    .child_with_id("Deformer", deformer_id)
                                    .and_then(|n| n.attr_name.clone())
                                    .unwrap_or_default();
                                layer_curve_nodes[i] = Some(LayerCurveNode {
                                    model_name,
                                    morph_name: Some(morph_name),
                                    ..Default::default()
                                });
                            }
                        }
                        if let Some(node) = layer_curve_nodes[i].as_mut() {
                            node.curves
                                .insert(curve_node.attr.clone(), curve_node.clone());
                        }
                    }
                }
            }

            layers_map.insert(layer_id, layer_curve_nodes.into_iter().flatten().collect());
        }

        layers_map
    }

    /// Parses `FBXTree.Objects.AnimationStack` (upstream `parseAnimStacks`).
    fn parse_anim_stacks(
        &self,
        layers_map: &HashMap<i64, Vec<LayerCurveNode>>,
    ) -> HashMap<i64, RawClip> {
        let mut raw_clips = HashMap::new();
        let Some(objects) = self.tree.child("Objects") else {
            return raw_clips;
        };
        let raw_stacks = objects.children_vec("AnimationStack");
        if raw_stacks.is_empty() {
            return raw_clips;
        }

        for raw_stack in raw_stacks {
            let node_id = raw_stack.id.unwrap_or(0);
            let children = self
                .connections
                .get(&node_id)
                .map(|c| c.children.clone())
                .unwrap_or_default();
            if children.len() > 1 {
                log::warn!(
                    "THREE.FBXLoader: Encountered an animation stack with multiple layers, \
                     this is currently not supported. Ignoring subsequent layers."
                );
            }
            let layer = children
                .first()
                .and_then(|child| layers_map.get(&child.id))
                .cloned()
                .unwrap_or_default();
            raw_clips.insert(
                node_id,
                RawClip {
                    name: raw_stack.attr_name.clone().unwrap_or_default(),
                    layer,
                    local_start: raw_stack
                        .prop_value("LocalStart")
                        .and_then(FbxValue::as_f64)
                        .map_or(0.0, |v| convert_fbx_time_to_seconds(v) as f32),
                    local_stop: raw_stack
                        .prop_value("LocalStop")
                        .and_then(FbxValue::as_f64)
                        .map_or(0.0, |v| convert_fbx_time_to_seconds(v) as f32),
                },
            );
        }
        raw_clips
    }

    /// Builds one [`AnimationClip`] from a raw clip (upstream `addClip`).
    fn add_clip(&self, raw_clip: RawClip, scene: &Scene) -> AnimationClip {
        let mut tracks: Vec<KeyframeTrack> = Vec::new();
        for raw_tracks in &raw_clip.layer {
            tracks.extend(self.generate_tracks(raw_tracks, scene));
        }

        if self.trim_animation_clips && raw_clip.local_stop > raw_clip.local_start {
            tracks = self.trim_tracks(tracks, raw_clip.local_start, raw_clip.local_stop);
        }

        AnimationClip::new(&raw_clip.name).with_tracks(tracks)
    }

    /// Trims tracks to `[start_time, end_time]` and shifts them to zero
    /// (upstream `trimTracks`).
    fn trim_tracks(
        &self,
        tracks: Vec<KeyframeTrack>,
        start_time: f32,
        end_time: f32,
    ) -> Vec<KeyframeTrack> {
        // Track times are stored as f32, so compare against f32 boundaries to
        // keep keyframes lying exactly on the range limits.
        let start = start_time;
        let end = end_time;
        let mut trimmed = Vec::new();

        for track in tracks {
            let stride = track.value_size();
            let mut times = Vec::new();
            let mut values = Vec::new();
            for j in 0..track.times().len() {
                let time = track.times()[j];
                if time < start || time > end {
                    continue;
                }
                times.push(time - start);
                for k in 0..stride {
                    values.push(track.values()[j * stride + k]);
                }
            }
            if times.is_empty() {
                continue;
            }
            // Rebuild the track with the trimmed arrays.
            let trimmed_track = match track {
                KeyframeTrack::Quaternion(_) => KeyframeTrack::Quaternion(
                    QuaternionKeyframeTrack::new(track.name(), times, values),
                ),
                KeyframeTrack::Number(_) => {
                    KeyframeTrack::Number(NumberKeyframeTrack::new(track.name(), times, values))
                }
                KeyframeTrack::Vector(_) | KeyframeTrack::Color(_) => {
                    KeyframeTrack::Vector(VectorKeyframeTrack::new(track.name(), times, values))
                }
                KeyframeTrack::Boolean(_) | KeyframeTrack::String(_) => continue,
            };
            trimmed.push(trimmed_track);
        }
        trimmed
    }

    /// Generates the tracks of one layer curve node (upstream `generateTracks`).
    fn generate_tracks(&self, raw_tracks: &LayerCurveNode, scene: &Scene) -> Vec<KeyframeTrack> {
        let mut tracks = Vec::new();

        let mut initial_position = Vector3::new(0.0, 0.0, 0.0);
        let mut initial_scale = Vector3::new(0.0, 0.0, 0.0);
        if let Some(transform) = raw_tracks.transform {
            let mut quaternion = Quaternion::new(0.0, 0.0, 0.0, 1.0);
            transform.decompose(&mut initial_position, &mut quaternion, &mut initial_scale);
        }
        let initial_position = initial_position.to_array();
        let initial_scale = initial_scale.to_array();

        if let Some(t) = raw_tracks.curves.get("T") {
            if !t.curves.is_empty() {
                if let Some(position_track) = self.generate_vector_track(
                    &raw_tracks.model_name,
                    t,
                    &initial_position,
                    "position",
                ) {
                    tracks.push(position_track);
                }
            }
        }

        if let Some(r) = raw_tracks.curves.get("R") {
            if !r.curves.is_empty() {
                if let Some(rotation_track) = self.generate_rotation_track(raw_tracks, r) {
                    tracks.push(rotation_track);
                }
            }
        }

        if let Some(s) = raw_tracks.curves.get("S") {
            if !s.curves.is_empty() {
                if let Some(scale_track) =
                    self.generate_vector_track(&raw_tracks.model_name, s, &initial_scale, "scale")
                {
                    tracks.push(scale_track);
                }
            }
        }

        if let Some(deform_percent) = raw_tracks.curves.get("DeformPercent") {
            if let Some(morph_track) = self.generate_morph_track(raw_tracks, deform_percent, scene)
            {
                tracks.push(morph_track);
            }
        }

        tracks
    }

    /// Generates a vector track (upstream `generateVectorTrack`).
    fn generate_vector_track(
        &self,
        model_name: &str,
        curves: &CurveNode,
        initial_value: &[f32],
        type_: &str,
    ) -> Option<KeyframeTrack> {
        let times = get_times_for_all_axes(&curves.curves);
        let values = get_keyframe_track_values(&times, &curves.curves, initial_value);
        let name = format!("{model_name}.{type_}");
        match VectorKeyframeTrack::try_new(&name, times, values) {
            Ok(track) => Some(KeyframeTrack::Vector(track)),
            Err(error) => {
                log::warn!("THREE.FBXLoader: {error}");
                None
            }
        }
    }

    /// Generates a rotation track (upstream `generateRotationTrack`).
    fn generate_rotation_track(
        &self,
        raw_tracks: &LayerCurveNode,
        curves: &CurveNode,
    ) -> Option<KeyframeTrack> {
        let mut times: Option<Vec<f32>> = None;
        let mut values: Option<Vec<f32>> = None;

        if curves.curves.contains_key("x")
            || curves.curves.contains_key("y")
            || curves.curves.contains_key("z")
        {
            let merged_times = get_times_for_all_axes(&curves.curves);
            if !merged_times.is_empty() {
                let initial_rot = raw_tracks.initial_rotation;
                let sync_x =
                    synchronize_curve(curves.curves.get("x"), &merged_times, initial_rot[0]);
                let sync_y =
                    synchronize_curve(curves.curves.get("y"), &merged_times, initial_rot[1]);
                let sync_z =
                    synchronize_curve(curves.curves.get("z"), &merged_times, initial_rot[2]);
                let euler_order = raw_tracks.euler_order.unwrap_or_else(|| get_euler_order(0));
                let result = interpolate_rotations(&sync_x, &sync_y, &sync_z, euler_order);
                times = Some(result.0);
                values = Some(result.1);
            }
        }

        // For Maya models using "Joint Orient", Euler order only applies to
        // rotation, not pre/post-rotations.
        let default_euler_order = get_euler_order(0);

        let pre_rotation = raw_tracks.pre_rotation.as_ref().map(|pre_rotation| {
            let euler = euler_from_degrees(pre_rotation, default_euler_order);
            euler.to_quaternion()
        });
        let post_rotation = raw_tracks.post_rotation.as_ref().map(|post_rotation| {
            let mut quaternion =
                euler_from_degrees(post_rotation, default_euler_order).to_quaternion();
            quaternion.invert();
            quaternion
        });

        let mut quaternion = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        let mut euler = Euler::new(0.0, 0.0, 0.0, default_euler_order);
        let mut quaternion_values: Vec<f32> = Vec::new();

        let times = times?;
        let values = values?;

        let euler_order = raw_tracks.euler_order.unwrap_or_else(|| get_euler_order(0));
        for (i, chunk) in values.chunks_exact(3).enumerate() {
            euler.set(chunk[0], chunk[1], chunk[2], Some(euler_order));
            quaternion.set_from_euler(&euler);
            if let Some(pre) = &pre_rotation {
                quaternion.premultiply(pre);
            }
            if let Some(post) = &post_rotation {
                quaternion.multiply(post);
            }

            // Check unroll.
            if i > 0 {
                let prev_quat = Quaternion::from_array(&quaternion_values[(i - 1) * 4..i * 4]);
                if prev_quat.dot(&quaternion) < 0.0 {
                    quaternion.set(-quaternion.x, -quaternion.y, -quaternion.z, -quaternion.w);
                }
            }
            quaternion_values.extend_from_slice(&quaternion.to_array());
        }

        let name = format!("{}.quaternion", raw_tracks.model_name);
        match QuaternionKeyframeTrack::try_new(&name, times, quaternion_values) {
            Ok(track) => Some(KeyframeTrack::Quaternion(track)),
            Err(error) => {
                log::warn!("THREE.FBXLoader: {error}");
                None
            }
        }
    }

    /// Generates a morph track (upstream `generateMorphTrack`).
    fn generate_morph_track(
        &self,
        raw_tracks: &LayerCurveNode,
        deform_percent: &CurveNode,
        scene: &Scene,
    ) -> Option<KeyframeTrack> {
        let curves = deform_percent.curves.get("morph")?;
        let values: Vec<f32> = curves.values.iter().map(|&value| value / 100.0).collect();
        let morph_name = raw_tracks.morph_name.as_deref()?;
        let morph_num = morph_target_index(scene, &raw_tracks.model_name, morph_name)?;
        let name = format!(
            "{}.morphTargetInfluences[{}]",
            raw_tracks.model_name, morph_num
        );
        match NumberKeyframeTrack::try_new(&name, curves.times.clone(), values) {
            Ok(track) => Some(KeyframeTrack::Number(track)),
            Err(error) => {
                log::warn!("THREE.FBXLoader: {error}");
                None
            }
        }
    }
}

/// Returns the morph target dictionary index for a named morph target.
fn morph_target_index(scene: &Scene, model_name: &str, morph_name: &str) -> Option<u32> {
    let handle = scene.get_object_by_name(model_name)?;
    let object = scene.world.object(handle)?;
    if let ObjectKind::Mesh(mesh_handle) = object.kind {
        let mesh = scene.world.mesh(mesh_handle)?;
        mesh.morph_target_dictionary.get(morph_name).copied()
    } else {
        None
    }
}

// ===========================================================================
// Utilities
// ===========================================================================

/// Builds a `Matrix4` from an `f64` array (FBX stores f64 matrices).
fn matrix4_from_f64(values: &[f64]) -> Matrix4 {
    let mut array = [0.0f32; 16];
    for (slot, value) in array.iter_mut().zip(values.iter().take(16)) {
        *slot = *value as f32;
    }
    Matrix4::from_array(&array)
}

/// Converts FBX ticks into seconds (upstream `convertFBXTimeToSeconds`).
#[must_use]
pub fn convert_fbx_time_to_seconds(time: f64) -> f64 {
    time / 46186158000.0
}

/// Returns the three.js intrinsic Euler order for an FBX extrinsic order
/// (upstream `getEulerOrder`).
#[must_use]
pub fn get_euler_order(order: i32) -> EulerOrder {
    let order = if order == 0 { 0 } else { order };
    let enums = [
        EulerOrder::ZYX, // -> XYZ extrinsic
        EulerOrder::YZX, // -> XZY extrinsic
        EulerOrder::XZY, // -> YZX extrinsic
        EulerOrder::ZXY, // -> YXZ extrinsic
        EulerOrder::YXZ, // -> ZXY extrinsic
        EulerOrder::XYZ, // -> ZYX extrinsic
    ];
    if order == 6 {
        log::warn!(
            "THREE.FBXLoader: unsupported Euler Order: Spherical XYZ. \
             Animations and rotations may be incorrect."
        );
        return enums[0];
    }
    if order < 0 || order as usize >= enums.len() {
        return enums[0];
    }
    enums[order as usize]
}

/// Sanitizes a node name (upstream `PropertyBinding.sanitizeNodeName`).
#[must_use]
pub fn sanitize_node_name(name: &str) -> String {
    let mut result = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_whitespace() {
            result.push('_');
        } else if !matches!(c, '[' | ']' | '.' | ':' | '/') {
            result.push(c);
        }
    }
    result
}

/// Builds an Euler from degree values (upstream `Euler.fromArray` with a
/// pushed order).
fn euler_from_degrees(values: &[f64], order: EulerOrder) -> Euler {
    Euler::new(
        deg_to_rad(values.first().copied().unwrap_or(0.0) as f32),
        deg_to_rad(values.get(1).copied().unwrap_or(0.0) as f32),
        deg_to_rad(values.get(2).copied().unwrap_or(0.0) as f32),
        order,
    )
}

/// Generates the FBX transform matrix (upstream `generateTransform`).
fn generate_transform(transform_data: &TransformData) -> Matrix4 {
    let mut l_translation_m = Matrix4::new();
    let mut l_pre_rotation_m = Matrix4::new();
    let mut l_rotation_m = Matrix4::new();
    let mut l_post_rotation_m = Matrix4::new();
    let mut l_scaling_m = Matrix4::new();
    let mut l_scaling_pivot_m = Matrix4::new();
    let mut l_scaling_offset_m = Matrix4::new();
    let mut l_rotation_offset_m = Matrix4::new();
    let mut l_rotation_pivot_m = Matrix4::new();
    let mut l_parent_gx = Matrix4::new();
    let mut l_parent_lx = Matrix4::new();
    let mut l_global_t = Matrix4::new();

    let inherit_type = transform_data.inherit_type.unwrap_or(0);

    if let Some(translation) = &transform_data.translation {
        l_translation_m.set_position(
            translation.first().copied().unwrap_or(0.0) as f32,
            translation.get(1).copied().unwrap_or(0.0) as f32,
            translation.get(2).copied().unwrap_or(0.0) as f32,
        );
    }

    let default_euler_order = get_euler_order(0);

    if let Some(pre_rotation) = &transform_data.pre_rotation {
        l_pre_rotation_m = Matrix4::make_rotation_from_euler(&euler_from_degrees(
            pre_rotation,
            default_euler_order,
        ));
    }
    if let Some(rotation) = &transform_data.rotation {
        let order = transform_data.euler_order;
        l_rotation_m = Matrix4::make_rotation_from_euler(&euler_from_degrees(rotation, order));
    }
    if let Some(post_rotation) = &transform_data.post_rotation {
        l_post_rotation_m = Matrix4::make_rotation_from_euler(&euler_from_degrees(
            post_rotation,
            default_euler_order,
        ));
        l_post_rotation_m.invert();
    }
    if let Some(scale) = &transform_data.scale {
        l_scaling_m.scale(&Vector3::new(
            scale.first().copied().unwrap_or(1.0) as f32,
            scale.get(1).copied().unwrap_or(1.0) as f32,
            scale.get(2).copied().unwrap_or(1.0) as f32,
        ));
    }

    if let Some(scaling_offset) = &transform_data.scaling_offset {
        l_scaling_offset_m.set_position(
            scaling_offset.first().copied().unwrap_or(0.0) as f32,
            scaling_offset.get(1).copied().unwrap_or(0.0) as f32,
            scaling_offset.get(2).copied().unwrap_or(0.0) as f32,
        );
    }
    if let Some(scaling_pivot) = &transform_data.scaling_pivot {
        l_scaling_pivot_m.set_position(
            scaling_pivot.first().copied().unwrap_or(0.0) as f32,
            scaling_pivot.get(1).copied().unwrap_or(0.0) as f32,
            scaling_pivot.get(2).copied().unwrap_or(0.0) as f32,
        );
    }
    if let Some(rotation_offset) = &transform_data.rotation_offset {
        l_rotation_offset_m.set_position(
            rotation_offset.first().copied().unwrap_or(0.0) as f32,
            rotation_offset.get(1).copied().unwrap_or(0.0) as f32,
            rotation_offset.get(2).copied().unwrap_or(0.0) as f32,
        );
    }
    if let Some(rotation_pivot) = &transform_data.rotation_pivot {
        l_rotation_pivot_m.set_position(
            rotation_pivot.first().copied().unwrap_or(0.0) as f32,
            rotation_pivot.get(1).copied().unwrap_or(0.0) as f32,
            rotation_pivot.get(2).copied().unwrap_or(0.0) as f32,
        );
    }

    if let (Some(parent_matrix), Some(parent_matrix_world)) = (
        transform_data.parent_matrix,
        transform_data.parent_matrix_world,
    ) {
        l_parent_lx = parent_matrix;
        l_parent_gx = parent_matrix_world;
    }

    let mut l_lrm = l_pre_rotation_m;
    l_lrm.multiply(&l_rotation_m);
    l_lrm.multiply(&l_post_rotation_m);

    let mut l_parent_grm = Matrix4::new();
    l_parent_grm.extract_rotation(&l_parent_gx);

    let mut l_parent_tm = Matrix4::new();
    l_parent_tm.copy_position(&l_parent_gx);

    let mut l_parent_grsm = l_parent_tm;
    l_parent_grsm.invert();
    l_parent_grsm.multiply(&l_parent_gx);

    let mut l_parent_gsm = l_parent_grm;
    l_parent_gsm.invert();
    l_parent_gsm.multiply(&l_parent_grsm);
    let l_lsm = l_scaling_m;

    let mut l_global_rs;
    if inherit_type == 0 {
        l_global_rs = l_parent_grm;
        l_global_rs.multiply(&l_lrm);
        l_global_rs.multiply(&l_parent_gsm);
        l_global_rs.multiply(&l_lsm);
    } else if inherit_type == 1 {
        l_global_rs = l_parent_grm;
        l_global_rs.multiply(&l_parent_gsm);
        l_global_rs.multiply(&l_lrm);
        l_global_rs.multiply(&l_lsm);
    } else {
        let parent_scale = Vector3::new(
            l_parent_lx.elements[0].abs(),
            l_parent_lx.elements[5].abs(),
            l_parent_lx.elements[10].abs(),
        );
        let mut l_parent_lsm = Matrix4::new();
        l_parent_lsm.scale(&parent_scale);
        let mut l_parent_lsm_inv = l_parent_lsm;
        l_parent_lsm_inv.invert();
        let mut l_parent_gsm_no_local = l_parent_gsm;
        l_parent_gsm_no_local.multiply(&l_parent_lsm_inv);
        l_global_rs = l_parent_grm;
        l_global_rs.multiply(&l_lrm);
        l_global_rs.multiply(&l_parent_gsm_no_local);
        l_global_rs.multiply(&l_lsm);
    }

    let mut l_rotation_pivot_m_inv = l_rotation_pivot_m;
    l_rotation_pivot_m_inv.invert();
    let mut l_scaling_pivot_m_inv = l_scaling_pivot_m;
    l_scaling_pivot_m_inv.invert();

    let mut l_transform = l_translation_m;
    l_transform.multiply(&l_rotation_offset_m);
    l_transform.multiply(&l_rotation_pivot_m);
    l_transform.multiply(&l_pre_rotation_m);
    l_transform.multiply(&l_rotation_m);
    l_transform.multiply(&l_post_rotation_m);
    l_transform.multiply(&l_rotation_pivot_m_inv);
    l_transform.multiply(&l_scaling_offset_m);
    l_transform.multiply(&l_scaling_pivot_m);
    l_transform.multiply(&l_scaling_m);
    l_transform.multiply(&l_scaling_pivot_m_inv);

    let mut l_local_t_with_all_pivot_and_offset_info = Matrix4::new();
    l_local_t_with_all_pivot_and_offset_info.copy_position(&l_transform);

    let mut l_global_translation = l_parent_gx;
    l_global_translation.multiply(&l_local_t_with_all_pivot_and_offset_info);
    l_global_t.copy_position(&l_global_translation);

    l_transform = l_global_t;
    l_transform.multiply(&l_global_rs);

    // From global to local.
    l_parent_gx.invert();
    l_transform.premultiply(&l_parent_gx);

    l_transform
}

/// Merges the times of all axes, sorted and deduplicated (upstream
/// `getTimesForAllAxes`).
fn get_times_for_all_axes(curves: &HashMap<String, AnimationCurve>) -> Vec<f32> {
    let mut times: Vec<f32> = Vec::new();
    if let Some(curve) = curves.get("x") {
        times.extend_from_slice(&curve.times);
    }
    if let Some(curve) = curves.get("y") {
        times.extend_from_slice(&curve.times);
    }
    if let Some(curve) = curves.get("z") {
        times.extend_from_slice(&curve.times);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup();
    times
}

/// Builds the keyframe values for the merged times (upstream
/// `getKeyframeTrackValues`).
#[allow(clippy::float_cmp)] // JS parity: exact f32 time matching
fn get_keyframe_track_values(
    times: &[f32],
    curves: &HashMap<String, AnimationCurve>,
    initial_value: &[f32],
) -> Vec<f32> {
    let mut prev_value = [
        initial_value.first().copied().unwrap_or(0.0),
        initial_value.get(1).copied().unwrap_or(0.0),
        initial_value.get(2).copied().unwrap_or(0.0),
    ];
    let mut values = Vec::with_capacity(times.len() * 3);

    for &time in times {
        let x_index = curves
            .get("x")
            .and_then(|c| c.times.iter().position(|&t| t == time));
        let y_index = curves
            .get("y")
            .and_then(|c| c.times.iter().position(|&t| t == time));
        let z_index = curves
            .get("z")
            .and_then(|c| c.times.iter().position(|&t| t == time));

        if let Some(x_index) = x_index {
            let x_value = curves.get("x").map_or(0.0, |c| c.values[x_index]);
            values.push(x_value);
            prev_value[0] = x_value;
        } else {
            values.push(prev_value[0]);
        }

        if let Some(y_index) = y_index {
            let y_value = curves.get("y").map_or(0.0, |c| c.values[y_index]);
            values.push(y_value);
            prev_value[1] = y_value;
        } else {
            values.push(prev_value[1]);
        }

        if let Some(z_index) = z_index {
            let z_value = curves.get("z").map_or(0.0, |c| c.values[z_index]);
            values.push(z_value);
            prev_value[2] = z_value;
        } else {
            values.push(prev_value[2]);
        }
    }
    values
}

/// A synchronized curve (upstream `synchronizeCurve` return value).
struct SyncCurve {
    times: Vec<f32>,
    values: Vec<f32>,
}

/// Synchronizes a curve to a target time array (upstream `synchronizeCurve`).
fn synchronize_curve(
    curve: Option<&AnimationCurve>,
    target_times: &[f32],
    initial_value: f32,
) -> SyncCurve {
    let Some(curve) = curve else {
        return SyncCurve {
            times: target_times.to_vec(),
            values: target_times.iter().map(|_| initial_value).collect(),
        };
    };

    // If the curve already has the same number of keyframes as the target,
    // assume the times match.
    if curve.times.len() == target_times.len() {
        return SyncCurve {
            times: curve.times.clone(),
            values: curve.values.clone(),
        };
    }

    let values: Vec<f32> = target_times
        .iter()
        .map(|&time| sample_curve_value(curve, time, initial_value))
        .collect();
    SyncCurve {
        times: target_times.to_vec(),
        values,
    }
}

/// Samples a curve at a given time using linear interpolation (upstream
/// `sampleCurveValue`).
#[allow(clippy::float_cmp)] // JS parity: exact f32 time matching
fn sample_curve_value(curve: &AnimationCurve, time: f32, initial_value: f32) -> f32 {
    let times = &curve.times;
    let values = &curve.values;
    if times.is_empty() || values.is_empty() {
        return initial_value;
    }

    // Before first keyframe.
    if time <= times[0] {
        return values[0];
    }
    // After last keyframe.
    if time >= times[times.len() - 1] {
        return values[values.len() - 1];
    }

    for i in 0..times.len() - 1 {
        if time >= times[i] && time <= times[i + 1] {
            if times[i] == time {
                return values[i];
            }
            let alpha = (time - times[i]) / (times[i + 1] - times[i]);
            return values[i] * (1.0 - alpha) + values[i + 1] * alpha;
        }
    }
    initial_value
}

/// Interpolates rotations, unrolling large Euler spans (upstream
/// `interpolateRotations`).
fn interpolate_rotations(
    curvex: &SyncCurve,
    curvey: &SyncCurve,
    curvez: &SyncCurve,
    euler_order: EulerOrder,
) -> (Vec<f32>, Vec<f32>) {
    let mut times: Vec<f32> = Vec::new();
    let mut values: Vec<f32> = Vec::new();

    if curvex.values.is_empty() || curvey.values.is_empty() || curvez.values.is_empty() {
        return (times, values);
    }

    // Add first frame.
    times.push(curvex.times[0]);
    values.push(deg_to_rad(curvex.values[0]));
    values.push(deg_to_rad(curvey.values[0]));
    values.push(deg_to_rad(curvez.values[0]));

    for i in 1..curvex.values.len() {
        let initial_value = [
            curvex.values[i - 1],
            curvey.values[i - 1],
            curvez.values[i - 1],
        ];
        if initial_value.iter().any(|v| v.is_nan()) {
            continue;
        }
        let initial_value_rad = [
            deg_to_rad(initial_value[0]),
            deg_to_rad(initial_value[1]),
            deg_to_rad(initial_value[2]),
        ];

        let current_value = [curvex.values[i], curvey.values[i], curvez.values[i]];
        if current_value.iter().any(|v| v.is_nan()) {
            continue;
        }
        let current_value_rad = [
            deg_to_rad(current_value[0]),
            deg_to_rad(current_value[1]),
            deg_to_rad(current_value[2]),
        ];

        let values_span = [
            current_value[0] - initial_value[0],
            current_value[1] - initial_value[1],
            current_value[2] - initial_value[2],
        ];
        let absolute_span = [
            values_span[0].abs(),
            values_span[1].abs(),
            values_span[2].abs(),
        ];

        if absolute_span[0] >= 180.0 || absolute_span[1] >= 180.0 || absolute_span[2] >= 180.0 {
            let max_abs_span = absolute_span[0].max(absolute_span[1]).max(absolute_span[2]);
            let num_sub_intervals = max_abs_span / 180.0;

            let e1 = Euler::new(
                initial_value_rad[0],
                initial_value_rad[1],
                initial_value_rad[2],
                euler_order,
            );
            let e2 = Euler::new(
                current_value_rad[0],
                current_value_rad[1],
                current_value_rad[2],
                euler_order,
            );
            let q1 = e1.to_quaternion();
            let mut q2 = e2.to_quaternion();
            if q1.dot(&q2) < 0.0 {
                q2.set(-q2.x, -q2.y, -q2.z, -q2.w);
            }

            let initial_time = curvex.times[i - 1];
            let time_span = curvex.times[i] - initial_time;

            let mut t = 0.0f32;
            while t < 1.0 {
                let mut q = q1;
                q.slerp(&q2, t);
                times.push(initial_time + t * time_span);
                let mut e = Euler::new(0.0, 0.0, 0.0, euler_order);
                e.set_from_quaternion(&q, true);
                values.push(e.x);
                values.push(e.y);
                values.push(e.z);
                t += 1.0 / num_sub_intervals;
            }
        } else {
            times.push(curvex.times[i]);
            values.push(deg_to_rad(curvex.values[i]));
            values.push(deg_to_rad(curvey.values[i]));
            values.push(deg_to_rad(curvez.values[i]));
        }
    }

    (times, values)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "expected {b}, got {a}");
    }

    // -----------------------------------------------------------------
    // Binary FBX builder (for parser tests)
    // -----------------------------------------------------------------

    /// A test-only binary FBX node.
    struct TestNode {
        name: &'static str,
        properties: Vec<FbxValue>,
        children: Vec<TestNode>,
    }

    impl TestNode {
        fn new(name: &'static str) -> Self {
            Self {
                name,
                properties: Vec::new(),
                children: Vec::new(),
            }
        }

        fn with_properties(mut self, properties: Vec<FbxValue>) -> Self {
            self.properties = properties;
            self
        }

        fn with_child(mut self, child: TestNode) -> Self {
            self.children.push(child);
            self
        }
    }

    /// Encodes one FBX property.
    fn encode_property(value: &FbxValue) -> Vec<u8> {
        let mut out = Vec::new();
        match value {
            FbxValue::Bool(b) => {
                out.push(b'C');
                out.push(u8::from(*b));
            }
            FbxValue::I16(i) => {
                out.push(b'Y');
                out.extend_from_slice(&i.to_le_bytes());
            }
            FbxValue::I32(i) => {
                out.push(b'I');
                out.extend_from_slice(&i.to_le_bytes());
            }
            FbxValue::I64(i) => {
                out.push(b'L');
                out.extend_from_slice(&i.to_le_bytes());
            }
            FbxValue::F32(f) => {
                out.push(b'F');
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            FbxValue::F64(f) => {
                out.push(b'D');
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            FbxValue::String(s) => {
                out.push(b'S');
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            FbxValue::Bytes(b) => {
                out.push(b'R');
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            FbxValue::F64Array(a) => {
                out.push(b'd');
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
            }
            FbxValue::F32Array(a) => {
                out.push(b'f');
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
            }
            FbxValue::I32Array(a) => {
                out.push(b'i');
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            FbxValue::I64Array(a) => {
                out.push(b'l');
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            FbxValue::BoolArray(a) => {
                out.push(b'b');
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for x in a {
                    out.push(u8::from(*x));
                }
            }
        }
        out
    }

    /// Encodes a node with absolute end offsets.
    fn encode_node_abs(data: &mut Vec<u8>, node: &TestNode) {
        let start = data.len();
        data.extend_from_slice(&0u32.to_le_bytes()); // endOffset placeholder
        data.extend_from_slice(&(node.properties.len() as u32).to_le_bytes());
        let pll_pos = data.len();
        data.extend_from_slice(&0u32.to_le_bytes()); // propertyListLen
        data.push(node.name.len() as u8);
        data.extend_from_slice(node.name.as_bytes());
        let props_start = data.len();
        for prop in &node.properties {
            data.extend_from_slice(&encode_property(prop));
        }
        let props_len = data.len() - props_start;
        data[pll_pos..pll_pos + 4].copy_from_slice(&(props_len as u32).to_le_bytes());
        for child in &node.children {
            encode_node_abs(data, child);
        }
        let end = data.len();
        data[start..start + 4].copy_from_slice(&(end as u32).to_le_bytes());
    }

    /// Builds a complete binary FBX buffer (version 7400).
    fn build_binary_fbx(nodes: &[TestNode]) -> Vec<u8> {
        let mut data = Vec::new();
        let magic = b"Kaydara FBX Binary  \x00\x1a\x00";
        data.extend_from_slice(magic);
        data.extend_from_slice(&7400u32.to_le_bytes());
        for node in nodes {
            encode_node_abs(&mut data, node);
        }
        // Footer: the parser stops when offset + 176 >= size.
        data.extend_from_slice(&[0u8; 200]);
        data
    }

    // -----------------------------------------------------------------
    // ASCII helpers
    // -----------------------------------------------------------------

    /// A minimal ASCII FBX document.
    fn minimal_ascii() -> String {
        "; FBX 7.4 project file\n\
         FBXHeaderExtension:  {\n\
         \tFBXHeaderVersion: 1003\n\
         \tFBXVersion: 7400\n\
         }\n\
         GlobalSettings:  {\n\
         \tVersion: 1000\n\
         \tProperties70:  {\n\
         \t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",1\n\
         \t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n\
         \t}\n\
         }\n\
         Objects:  {\n\
         }\n"
        .to_string()
    }

    // -----------------------------------------------------------------
    // Tree helpers
    // -----------------------------------------------------------------

    fn array_node(name: &str, values: &[f64]) -> FbxNode {
        FbxNode {
            name: name.to_string(),
            property_list: vec![FbxValue::F64Array(values.to_vec())],
            single_property: true,
            ..Default::default()
        }
    }

    fn string_node(name: &str, value: &str) -> FbxNode {
        FbxNode {
            name: name.to_string(),
            property_list: vec![FbxValue::String(value.to_string())],
            single_property: true,
            ..Default::default()
        }
    }

    fn cube_geometry_node() -> FbxNode {
        let mut node = FbxNode {
            name: "Geometry".to_string(),
            id: Some(100),
            attr_name: Some("Cube".to_string()),
            attr_type: Some("Mesh".to_string()),
            ..Default::default()
        };
        node.children.push(array_node(
            "Vertices",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        ));
        node.children
            .push(array_node("PolygonVertexIndex", &[0.0, 1.0, 2.0, -4.0]));
        node
    }

    fn cube_model_node() -> FbxNode {
        FbxNode {
            name: "Model".to_string(),
            id: Some(200),
            attr_name: Some("Model::Cube".to_string()),
            attr_type: Some("Mesh".to_string()),
            ..Default::default()
        }
    }

    fn tree_with(objects_children: Vec<FbxNode>) -> FbxNode {
        let mut tree = FbxNode::default();
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children = objects_children;
        tree.children.push(objects);
        tree
    }

    // -----------------------------------------------------------------
    // Loader defaults
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_loader_defaults() {
        let loader = FbxLoader::new();
        assert!(!loader.trim_animation_clips);
        assert!(loader.path.as_os_str().is_empty());
        assert!(!FbxLoader::default().trim_animation_clips);
        let loader = FbxLoader {
            trim_animation_clips: true,
            path: PathBuf::from("assets"),
        };
        assert!(loader.trim_animation_clips);
        assert_eq!(loader.path, PathBuf::from("assets"));
    }

    #[test]
    fn test_fbx_document_accessors() {
        let doc = FbxDocument {
            scene: Scene::new(),
            skeletons: SkeletonStore::new(),
            animations: Vec::new(),
            unit_scale_factor: 1.0,
            up_axis: 1,
        };
        assert_eq!(doc.root(), doc.scene.root());
        assert_eq!(doc.object_count(), 1); // the scene root
        assert_eq!(doc.unit_scale_factor, 1.0);
        assert_eq!(doc.up_axis, 1);
    }

    // -----------------------------------------------------------------
    // Format detection
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_format_detection() {
        let binary = build_binary_fbx(&[]);
        assert!(is_fbx_format_binary(&binary));
        assert!(!is_fbx_format_ascii(&String::from_utf8_lossy(&binary)));

        let ascii = minimal_ascii();
        assert!(is_fbx_format_ascii(&ascii));
        assert!(!is_fbx_format_binary(ascii.as_bytes()));

        assert!(!is_fbx_format_binary(b""));
        assert!(!is_fbx_format_binary(b"short"));
        assert!(is_fbx_format_ascii(""));
    }

    #[test]
    fn test_fbx_get_version() {
        assert_eq!(get_fbx_version("FBXVersion: 7400").unwrap(), 7400);
        assert_eq!(
            get_fbx_version("; FBX 7.4\nFBXVersion: 7500\n").unwrap(),
            7500
        );
        assert!(get_fbx_version("no version here").is_err());
    }

    #[test]
    fn test_fbx_get_version_regex_parity() {
        // Upstream `/FBXVersion: (\d+)/` requires exactly one space.
        assert!(get_fbx_version("FBXVersion:7400").is_err());
        assert!(get_fbx_version("FBXVersion:  7400").is_err());
        assert!(get_fbx_version("FBXVersion:\t7400").is_err());
        // The first occurrence with trailing digits wins; occurrences without
        // digits are skipped (regex backtracking).
        assert_eq!(
            get_fbx_version("FBXVersion: abc\nFBXVersion: 7400").unwrap(),
            7400
        );
        assert_eq!(
            get_fbx_version("FBXVersion: 7400 FBXVersion: 7500").unwrap(),
            7400
        );
        // `parseInt` returns a double; oversized versions saturate.
        assert_eq!(
            get_fbx_version("FBXVersion: 99999999999999999999").unwrap(),
            u32::MAX
        );
    }

    // -----------------------------------------------------------------
    // Binary parser
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_binary_parse() {
        let nodes = vec![
            TestNode::new("FBXHeaderExtension").with_child(
                TestNode::new("FBXHeaderVersion").with_properties(vec![FbxValue::I32(1003)]),
            ),
            TestNode::new("GlobalSettings").with_child(TestNode::new("Properties70").with_child(
                TestNode::new("P").with_properties(vec![
                    FbxValue::String("UpAxis".to_string()),
                    FbxValue::String("int".to_string()),
                    FbxValue::String("Integer".to_string()),
                    FbxValue::String(String::new()),
                    FbxValue::I32(1),
                ]),
            )),
        ];
        let buffer = build_binary_fbx(&nodes);
        let tree = parse_binary(&buffer).unwrap();

        assert_eq!(tree.children.len(), 2);
        assert_eq!(tree.children[0].name, "FBXHeaderExtension");
        // A single non-array property is flattened into a named property.
        let header_version = tree.children[0].integer("FBXHeaderVersion");
        assert_eq!(header_version, Some(1003));

        let global = &tree.children[1];
        assert_eq!(global.name, "GlobalSettings");
        let up_axis = global.prop_value("UpAxis").and_then(FbxValue::as_i64);
        assert_eq!(up_axis, Some(1));
    }

    #[test]
    fn test_fbx_binary_parse_version_too_low() {
        let mut data = Vec::new();
        data.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
        data.extend_from_slice(&6300u32.to_le_bytes());
        data.extend_from_slice(&[0u8; 200]);
        let err = parse_binary(&data).unwrap_err();
        assert!(err.to_string().contains("FBX version not supported"));
    }

    #[test]
    fn test_fbx_binary_parse_empty() {
        let buffer = build_binary_fbx(&[]);
        let tree = parse_binary(&buffer).unwrap();
        assert!(tree.children.is_empty());
    }

    #[test]
    fn test_fbx_binary_parse_truncated() {
        let buffer = build_binary_fbx(&[TestNode::new("A")]);
        let truncated = &buffer[..30];
        let _ = parse_binary(truncated); // must not panic
    }

    #[test]
    fn test_fbx_binary_array_properties() {
        let nodes = vec![
            TestNode::new("Geometry").with_child(
                TestNode::new("Vertices")
                    .with_properties(vec![FbxValue::F64Array(vec![1.0, 2.0, 3.0])]),
            ),
        ];
        let buffer = build_binary_fbx(&nodes);
        let tree = parse_binary(&buffer).unwrap();
        let geo = &tree.children[0];
        let vertices = geo.array("Vertices").unwrap();
        assert_eq!(vertices, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_fbx_binary_connections() {
        // Connections.C nodes: propertyList = ["OO", from, to, relationship]
        let connection = TestNode::new("C").with_properties(vec![
            FbxValue::String("OO".to_string()),
            FbxValue::I64(100),
            FbxValue::I64(200),
            FbxValue::String("DiffuseColor".to_string()),
        ]);
        let nodes = vec![TestNode::new("Connections").with_child(connection)];
        let buffer = build_binary_fbx(&nodes);
        let tree = parse_binary(&buffer).unwrap();
        let connections = parse_connections(&tree);
        let from = connections.get(&100).unwrap();
        assert_eq!(from.parents.len(), 1);
        assert_eq!(from.parents[0].id, 200);
        assert_eq!(
            from.parents[0].relationship.as_deref(),
            Some("DiffuseColor")
        );
        let to = connections.get(&200).unwrap();
        assert_eq!(to.children.len(), 1);
        assert_eq!(to.children[0].id, 100);
    }

    #[test]
    fn test_fbx_binary_single_property_child() {
        // A single-property child with a non-array value becomes a named prop.
        let nodes = vec![
            TestNode::new("Material").with_child(
                TestNode::new("ShadingModel")
                    .with_properties(vec![FbxValue::String("phong".to_string())]),
            ),
        ];
        let buffer = build_binary_fbx(&nodes);
        let tree = parse_binary(&buffer).unwrap();
        let material = &tree.children[0];
        assert_eq!(material.string("ShadingModel"), Some("phong"));
        assert!(material.child("ShadingModel").is_none());
    }

    // -----------------------------------------------------------------
    // ASCII parser
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_ascii_parse() {
        let ascii = minimal_ascii();
        let tree = TextParser::parse(&ascii);
        assert_eq!(tree.children.len(), 3);
        assert_eq!(tree.children[0].name, "FBXHeaderExtension");
        assert_eq!(tree.children[1].name, "GlobalSettings");
        assert_eq!(tree.children[2].name, "Objects");

        let global = &tree.children[1];
        assert_eq!(global.integer("Version"), Some(1000));
        assert_eq!(
            global.prop_value("UpAxis").and_then(FbxValue::as_i64),
            Some(1)
        );
        assert_eq!(
            global
                .prop_value("UnitScaleFactor")
                .and_then(FbxValue::as_f64),
            Some(1.0)
        );
    }

    #[test]
    fn test_fbx_ascii_parse_objects() {
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tGeometry: 100, \"Geometry::Cube\", \"Mesh\" {\n\
                     \t\tVertices: *12 {\n\
                     \t\t\ta: 0,0,0,1,0,0,1,1,0,0,1,0\n\
                     \t\t}\n\
                     \t\tPolygonVertexIndex: *4 {\n\
                     \t\t\ta: 0,1,2,-4\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let objects = tree.child("Objects").unwrap();
        let geo = objects.child("Geometry").unwrap();
        assert_eq!(geo.id, Some(100));
        assert_eq!(geo.attr_name.as_deref(), Some("Cube"));
        assert_eq!(geo.attr_type.as_deref(), Some("Mesh"));
        assert_eq!(
            geo.array("Vertices").unwrap(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            geo.array("PolygonVertexIndex").unwrap(),
            vec![0.0, 1.0, 2.0, -4.0]
        );
    }

    #[test]
    fn test_fbx_ascii_multi_line_array() {
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tGeometry: 1, \"G\", \"Mesh\" {\n\
                     \t\tVertices: *6 {\n\
                     \t\t\ta: 0,0,0,\n\
                     1,0,0\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let geo = tree.child("Objects").unwrap().child("Geometry").unwrap();
        assert_eq!(
            geo.array("Vertices").unwrap(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        );
    }

    #[test]
    fn test_fbx_ascii_properties70() {
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3\n\
                     \t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,0,0\n\
                     \t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,1,1\n\
                     \t\t\tP: \"Shininess\", \"double\", \"Number\", \"\",30\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let model = tree.child("Objects").unwrap().child("Model").unwrap();
        let translation = model
            .prop_value("Lcl_Translation")
            .and_then(FbxValue::as_f64_array);
        assert_eq!(translation, Some(vec![1.0, 2.0, 3.0]));
        let rotation = model
            .prop_value("Lcl_Rotation")
            .and_then(FbxValue::as_f64_array);
        assert_eq!(rotation, Some(vec![0.0, 0.0, 0.0]));
        let scaling = model
            .prop_value("Lcl_Scaling")
            .and_then(FbxValue::as_f64_array);
        assert_eq!(scaling, Some(vec![1.0, 1.0, 1.0]));
        let shininess = model.prop_value("Shininess").and_then(FbxValue::as_f64);
        assert_eq!(shininess, Some(30.0));
    }

    #[test]
    fn test_fbx_ascii_connections() {
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nConnections:  {\n\
                     \tC: \"OO\",100,200\n\
                     \tC: \"OO\",101,200\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let connections = parse_connections(&tree);
        let to = connections.get(&200).unwrap();
        assert_eq!(to.children.len(), 2);
        assert_eq!(to.children[0].id, 100);
        assert_eq!(to.children[1].id, 101);
    }

    #[test]
    fn test_fbx_ascii_comments_and_blanks() {
        let ascii = "; comment\n\n\t\n; another\nFBXVersion: 7400\n";
        let tree = TextParser::parse(ascii);
        assert!(tree.children.is_empty());
    }

    #[test]
    fn test_fbx_ascii_node_property_stored() {
        // Upstream `parseNodeProperty` sets both `currentNode.id` and
        // `currentNode.Node` for a `Node: <id>` line.
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tPose: 1, \"BindPose\", \"BindPose\" {\n\
                     \t\tNbPoseNodes: 1\n\
                     \t\tPoseNode:  {\n\
                     \t\t\tNode: 100\n\
                     \t\t\tMatrix: *16 {\n\
                     \t\t\t\ta: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1\n\
                     \t\t\t}\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let pose = tree.child("Objects").unwrap().child("Pose").unwrap();
        let pose_node = pose.child("PoseNode").unwrap();
        assert_eq!(pose_node.id, Some(100));
        assert_eq!(
            pose_node.integer("Node"),
            Some(100),
            "`Node` must be readable as a named property (parsePoseNodes)"
        );
        assert_eq!(
            pose_node.array("Matrix").unwrap(),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn test_fbx_ascii_properties70_any_property() {
        // Upstream checks only the parent name, so any property line inside a
        // Properties70 container is parsed as a special property.
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3\n\
                     \t\t\tVersion: 1000\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let model = tree.child("Objects").unwrap().child("Model").unwrap();
        // The P entry is flattened onto the model.
        assert_eq!(
            model
                .prop_value("Lcl_Translation")
                .and_then(FbxValue::as_f64_array),
            Some(vec![1.0, 2.0, 3.0])
        );
        // `Version: 1000` inside Properties70 is parsed as a special property
        // too (upstream parity): the value "1000" becomes a property name.
        assert!(model.prop("1000").is_some());
        // The Properties70 container itself is discarded.
        assert!(model.child("Properties70").is_none());
    }

    #[test]
    fn test_fbx_ascii_p_entry_accessors() {
        // `value()` falls back to flattened Properties70 entries (upstream
        // `.value`), so number/integer/string/array all read P entries.
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3\n\
                     \t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,0,0\n\
                     \t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,1,1\n\
                     \t\t\tP: \"Shininess\", \"double\", \"Number\", \"\",30\n\
                     \t\t\tP: \"Name\", \"string\", \"\", \"\",hello\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let model = tree.child("Objects").unwrap().child("Model").unwrap();
        assert_eq!(model.array("Lcl_Translation"), Some(vec![1.0, 2.0, 3.0]));
        assert_eq!(model.array("Lcl_Rotation"), Some(vec![0.0, 0.0, 0.0]));
        assert_eq!(model.array("Lcl_Scaling"), Some(vec![1.0, 1.0, 1.0]));
        assert_eq!(model.number("Shininess"), Some(30.0));
        assert_eq!(model.integer("Shininess"), Some(30));
        assert_eq!(model.string("Name"), Some("hello"));
    }

    #[test]
    fn test_fbx_ascii_duplicate_properties_last_wins() {
        // Upstream overwrites duplicate property names (`node[name] = …`).
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Shininess\", \"double\", \"Number\", \"\",30\n\
                     \t\t\tP: \"Shininess\", \"double\", \"Number\", \"\",50\n\
                     \t\t}\n\
                     \t\tShininess: 10\n\
                     \t\tShininess: 20\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let model = tree.child("Objects").unwrap().child("Model").unwrap();
        // Named properties overwrite: the last `Shininess: 20` wins.
        assert_eq!(model.string("Shininess"), Some("20"));
        // P entries overwrite too, but named properties take precedence in
        // `value()` (direct properties are read before `.value`).
        assert_eq!(model.number("Shininess"), Some(20.0));
    }

    #[test]
    fn test_fbx_ascii_unicode_node_name_rejected() {
        // Upstream `\w` is ASCII-only, so a non-ASCII node name does not match
        // the node-begin regex.
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tMôdel: 1, \"Môdel::Cube\", \"Mesh\" {\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let objects = tree.child("Objects").unwrap();
        assert!(objects.child("Môdel").is_none());
    }

    #[test]
    fn test_fbx_ascii_array_parse_float_prefix() {
        // Upstream `parseNumberArray` uses `parseFloat`, which consumes the
        // longest numeric prefix of each element.
        let ascii = "; FBX 7.4\nFBXVersion: 7400\nObjects:  {\n\
                     \tGeometry: 1, \"G\", \"Mesh\" {\n\
                     \t\tVertices: *5 {\n\
                     \t\t\ta: 1abc,2.5e1,-3,0x10,.5\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let tree = TextParser::parse(ascii);
        let geo = tree.child("Objects").unwrap().child("Geometry").unwrap();
        let vertices = geo.array("Vertices").unwrap();
        assert_approx(vertices[0] as f32, 1.0);
        assert_approx(vertices[1] as f32, 25.0);
        assert_approx(vertices[2] as f32, -3.0);
        assert_approx(vertices[3] as f32, 0.0); // parseFloat("0x10") === 0
        assert_approx(vertices[4] as f32, 0.5);
    }

    #[test]
    fn test_fbx_ascii_crlf_and_spaces() {
        // `text.split(/[\r\n]+/)` handles CRLF; indentation is tab-based.
        let ascii = "; FBX 7.4\r\nFBXVersion: 7400\r\nObjects:  {\r\n\
                     \tGeometry: 1, \"G\", \"Mesh\" {\r\n\
                     \t\tVertices: *2 {\r\n\
                     \t\t\ta: 1,2\r\n\
                     \t\t}\r\n\
                     \t}\r\n\
                     }\r\n";
        let tree = TextParser::parse(ascii);
        let geo = tree.child("Objects").unwrap().child("Geometry").unwrap();
        assert_eq!(geo.array("Vertices"), Some(vec![1.0, 2.0]));
    }

    // -----------------------------------------------------------------
    // Node accessors
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_node_accessors() {
        let mut node = FbxNode {
            name: "Test".to_string(),
            ..Default::default()
        };
        node.id = Some(42);
        node.attr_name = Some("Name".to_string());
        node.attr_type = Some("Mesh".to_string());
        node.named.push(("Version".to_string(), FbxValue::I64(232)));
        node.properties.push((
            "Lcl_Translation".to_string(),
            FbxProp {
                type_: "Lcl_Translation".to_string(),
                type2: "Lcl_Translation".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64Array(vec![1.0, 2.0, 3.0]),
            },
        ));
        node.children.push(array_node("Vertices", &[1.0, 2.0, 3.0]));

        assert_eq!(node.id_or_zero(), 42);
        assert_eq!(node.integer("Version"), Some(232));
        assert_eq!(node.number("Version"), Some(232.0));
        assert_eq!(
            node.prop("Lcl_Translation").unwrap().type_,
            "Lcl_Translation"
        );
        assert_eq!(
            node.prop_value("Lcl_Translation")
                .and_then(FbxValue::as_f64_array),
            Some(vec![1.0, 2.0, 3.0])
        );
        assert_eq!(node.array("Vertices"), Some(vec![1.0, 2.0, 3.0]));
        assert_eq!(node.child_count(), 1);
        assert!(node.child("Vertices").is_some());
        assert_eq!(node.children_named("Vertices").count(), 1);
    }

    #[test]
    fn test_fbx_value_accessors() {
        assert_eq!(FbxValue::Bool(true).as_bool(), Some(true));
        assert_eq!(FbxValue::I16(-5).as_i64(), Some(-5));
        assert_eq!(FbxValue::I32(7).as_i64(), Some(7));
        assert_eq!(FbxValue::I64(9).as_i64(), Some(9));
        assert_eq!(FbxValue::F32(1.5).as_f64(), Some(1.5));
        assert_eq!(FbxValue::F64(2.5).as_f64(), Some(2.5));
        assert_eq!(FbxValue::String("x".to_string()).as_str(), Some("x"));
        assert_eq!(FbxValue::Bytes(vec![1, 2]).as_i64(), None);

        let array = FbxValue::F64Array(vec![1.0, 2.0]);
        assert!(array.is_array());
        assert_eq!(array.as_f64_array(), Some(vec![1.0, 2.0]));
        assert_eq!(array.as_i64_array(), Some(vec![1, 2]));

        let iarray = FbxValue::I64Array(vec![3, 4]);
        assert_eq!(iarray.as_f64_array(), Some(vec![3.0, 4.0]));
        assert_eq!(iarray.as_i64_array(), Some(vec![3, 4]));

        let barray = FbxValue::BoolArray(vec![true, false]);
        assert_eq!(barray.as_f64_array(), Some(vec![1.0, 0.0]));
    }

    // -----------------------------------------------------------------
    // Geometry
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_meshes_quad() {
        let geo_node = cube_geometry_node();
        let tree = tree_with(vec![cube_model_node(), geo_node.clone()]);
        let relationships = Connections {
            parents: vec![Connection {
                id: 200,
                relationship: Some("OO".to_string()),
            }],
            children: vec![],
        };
        let mut parser = GeometryParser {
            tree: &tree,
            negative_material_indices: false,
        };
        let geo = parser
            .parse_geometry(&relationships, &geo_node, &Deformers::default())
            .unwrap()
            .unwrap();

        let position = geo.get_attribute("position").unwrap();
        assert_eq!(position.count(), 6); // quad -> 2 triangles
        // earcut may pick either diagonal, so check that all four corners are
        // present among the six emitted vertices.
        let mut corners: Vec<(f32, f32, f32)> = Vec::new();
        for i in 0..position.count() {
            corners.push((position.get_x(i), position.get_y(i), position.get_z(i)));
        }
        for corner in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ] {
            assert!(
                corners.contains(&corner),
                "missing corner {corner:?} in {corners:?}"
            );
        }
    }

    #[test]
    fn test_fbx_meshes_triangle() {
        let mut geo_node = FbxNode {
            name: "Geometry".to_string(),
            id: Some(100),
            attr_name: Some("Tri".to_string()),
            attr_type: Some("Mesh".to_string()),
            ..Default::default()
        };
        geo_node.children.push(array_node(
            "Vertices",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ));
        geo_node
            .children
            .push(array_node("PolygonVertexIndex", &[0.0, 1.0, -2.0]));
        // Normals
        geo_node.children.push({
            let mut layer = FbxNode {
                name: "LayerElementNormal".to_string(),
                ..Default::default()
            };
            layer
                .children
                .push(string_node("MappingInformationType", "ByPolygonVertex"));
            layer
                .children
                .push(string_node("ReferenceInformationType", "Direct"));
            layer.children.push(array_node(
                "Normals",
                &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            ));
            layer
        });
        // UVs
        geo_node.children.push({
            let mut layer = FbxNode {
                name: "LayerElementUV".to_string(),
                ..Default::default()
            };
            layer
                .children
                .push(string_node("MappingInformationType", "ByPolygonVertex"));
            layer
                .children
                .push(string_node("ReferenceInformationType", "Direct"));
            layer
                .children
                .push(array_node("UV", &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
            layer
        });

        let tree = tree_with(vec![cube_model_node(), geo_node.clone()]);
        let relationships = Connections {
            parents: vec![Connection {
                id: 200,
                relationship: Some("OO".to_string()),
            }],
            children: vec![],
        };
        let mut parser = GeometryParser {
            tree: &tree,
            negative_material_indices: false,
        };
        let geo = parser
            .parse_geometry(&relationships, &geo_node, &Deformers::default())
            .unwrap()
            .unwrap();

        assert_eq!(geo.get_attribute("position").unwrap().count(), 3);
        assert_eq!(geo.get_attribute("normal").unwrap().count(), 3);
        assert_eq!(geo.get_attribute("uv").unwrap().count(), 3);
        let uv = geo.get_attribute("uv").unwrap();
        assert_approx(uv.get_x(0), 0.0);
        assert_approx(uv.get_y(0), 0.0);
        assert_approx(uv.get_x(1), 1.0);
        assert_approx(uv.get_y(2), 1.0);
    }

    #[test]
    fn test_fbx_meshes_material_groups() {
        let mut geo_node = FbxNode {
            name: "Geometry".to_string(),
            id: Some(100),
            attr_name: Some("Groups".to_string()),
            attr_type: Some("Mesh".to_string()),
            ..Default::default()
        };
        // Two triangles, different material indices.
        geo_node.children.push(array_node(
            "Vertices",
            &[
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0,
                1.0, 0.0,
            ],
        ));
        geo_node.children.push(array_node(
            "PolygonVertexIndex",
            &[0.0, 1.0, -2.0, 3.0, 4.0, -5.0],
        ));
        geo_node.children.push({
            let mut layer = FbxNode {
                name: "LayerElementMaterial".to_string(),
                ..Default::default()
            };
            layer
                .children
                .push(string_node("MappingInformationType", "ByPolygon"));
            layer
                .children
                .push(string_node("ReferenceInformationType", "IndexToDirect"));
            layer.children.push(array_node("Materials", &[0.0, 1.0]));
            layer
        });

        let tree = tree_with(vec![cube_model_node(), geo_node.clone()]);
        let relationships = Connections {
            parents: vec![Connection {
                id: 200,
                relationship: Some("OO".to_string()),
            }],
            children: vec![],
        };
        let mut parser = GeometryParser {
            tree: &tree,
            negative_material_indices: false,
        };
        let geo = parser
            .parse_geometry(&relationships, &geo_node, &Deformers::default())
            .unwrap()
            .unwrap();

        assert_eq!(geo.groups.len(), 2);
        assert_eq!(geo.groups[0].start, 0);
        assert_eq!(geo.groups[0].count, 3);
        assert_eq!(geo.groups[0].material_index, 0);
        assert_eq!(geo.groups[1].start, 3);
        assert_eq!(geo.groups[1].count, 3);
        assert_eq!(geo.groups[1].material_index, 1);
    }

    #[test]
    fn test_fbx_meshes_no_model() {
        let geo_node = cube_geometry_node();
        let tree = tree_with(vec![geo_node.clone()]);
        let relationships = Connections::default();
        let mut parser = GeometryParser {
            tree: &tree,
            negative_material_indices: false,
        };
        let result = parser.parse_geometry(&relationships, &geo_node, &Deformers::default());
        assert!(result.is_err());
    }

    #[test]
    fn test_fbx_meshes_nurbs() {
        let mut geo_node = FbxNode {
            name: "Geometry".to_string(),
            id: Some(100),
            attr_name: Some("Curve".to_string()),
            attr_type: Some("NurbsCurve".to_string()),
            ..Default::default()
        };
        geo_node.named.push(("Order".to_string(), FbxValue::I64(3)));
        geo_node
            .named
            .push(("Form".to_string(), FbxValue::String("Open".to_string())));
        geo_node
            .children
            .push(array_node("KnotVector", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]));
        geo_node.children.push(array_node(
            "Points",
            &[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0],
        ));

        let parser = GeometryParser {
            tree: &FbxNode::default(),
            negative_material_indices: false,
        };
        let geo = parser.parse_nurbs_geometry(&geo_node);
        let position = geo.get_attribute("position").unwrap();
        assert!(position.count() > 0);
    }

    #[test]
    fn test_fbx_get_data_mapping() {
        let info = LayerInfo {
            data_size: 3,
            buffer: vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            indices: vec![],
            mapping_type: "ByPolygonVertex".to_string(),
            reference_type: "Direct".to_string(),
        };
        let data = get_data(1, 0, 0, &info);
        assert_eq!(data[0], 20.0);
        assert_eq!(data[1], 21.0);

        let info = LayerInfo {
            data_size: 3,
            buffer: vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            indices: vec![1],
            mapping_type: "AllSame".to_string(),
            reference_type: "Direct".to_string(),
        };
        let data = get_data(0, 0, 0, &info);
        assert_eq!(data[0], 20.0);

        let info = LayerInfo {
            data_size: 3,
            buffer: vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            indices: vec![1, 0],
            mapping_type: "ByPolygon".to_string(),
            reference_type: "IndexToDirect".to_string(),
        };
        let data = get_data(0, 1, 0, &info);
        assert_eq!(data[0], 10.0);
    }

    #[test]
    fn test_fbx_normal_newell() {
        // A quad in the XY plane has a +Z normal.
        let vertices = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ];
        let normal = get_normal_newell(&vertices);
        assert_approx(normal.x, 0.0);
        assert_approx(normal.y, 0.0);
        assert_approx(normal.z, 1.0);

        let (tangent, bitangent) = get_normal_tangent_and_bitangent(&vertices);
        assert!((tangent.length() - 1.0).abs() < 1e-5);
        assert!((bitangent.length() - 1.0).abs() < 1e-5);
    }

    // -----------------------------------------------------------------
    // Full loader (end-to-end)
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_loader_parse_ascii_end_to_end() {
        let ascii = "; FBX 7.4 project file\n\
                     FBXHeaderExtension:  {\n\
                     \tFBXVersion: 7400\n\
                     }\n\
                     GlobalSettings:  {\n\
                     \tProperties70:  {\n\
                     \t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",1\n\
                     \t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n\
                     \t}\n\
                     }\n\
                     Objects:  {\n\
                     \tGeometry: 100, \"Geometry::Cube\", \"Mesh\" {\n\
                     \t\tVertices: *12 {\n\
                     \t\t\ta: 0,0,0,1,0,0,1,1,0,0,1,0\n\
                     \t\t}\n\
                     \t\tPolygonVertexIndex: *4 {\n\
                     \t\t\ta: 0,1,2,-4\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",100,200\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        assert_eq!(doc.unit_scale_factor, 1.0);
        assert_eq!(doc.up_axis, 1);
        assert_eq!(doc.animations.len(), 0);
        // root + model = 2 objects
        assert_eq!(doc.object_count(), 2);
        let model = doc.scene.get_object_by_name("Cube").unwrap();
        assert!(matches!(
            doc.scene.world.object(model).unwrap().kind,
            ObjectKind::Mesh(_)
        ));
    }

    #[test]
    fn test_fbx_loader_parse_binary_end_to_end() {
        let geometry = TestNode::new("Geometry").with_properties(vec![
            FbxValue::I64(100),
            FbxValue::String("Geometry::Cube".to_string()),
            FbxValue::String("Mesh".to_string()),
        ]);
        let model = TestNode::new("Model").with_properties(vec![
            FbxValue::I64(200),
            FbxValue::String("Model::Cube".to_string()),
            FbxValue::String("Mesh".to_string()),
        ]);
        let objects = TestNode::new("Objects")
            .with_child(geometry)
            .with_child(model);
        let connection = TestNode::new("C").with_properties(vec![
            FbxValue::String("OO".to_string()),
            FbxValue::I64(100),
            FbxValue::I64(200),
        ]);
        let connections = TestNode::new("Connections").with_child(connection);
        let buffer = build_binary_fbx(&[objects, connections]);

        let loader = FbxLoader::new();
        let doc = loader.parse(&buffer).unwrap();
        assert_eq!(doc.object_count(), 2);
        assert_eq!(doc.animations.len(), 0);
    }

    #[test]
    fn test_fbx_loader_unknown_format() {
        let loader = FbxLoader::new();
        let err = loader.parse(b"not an fbx file").unwrap_err();
        assert!(err.to_string().contains("Unknown format"));
    }

    #[test]
    fn test_fbx_loader_unsupported_version() {
        let ascii = "; FBX 6.0\nFBXVersion: 6000\n";
        let loader = FbxLoader::new();
        let err = loader.parse(ascii.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("FBX version not supported"));
    }

    #[test]
    fn test_fbx_loader_missing_version() {
        let ascii = "; FBX 7.4\nno version line\n";
        let loader = FbxLoader::new();
        let err = loader.parse(ascii.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("Cannot find the version number"));
    }

    #[test]
    fn test_fbx_loader_load_from_file() {
        let dir = std::env::temp_dir().join(format!("three_rs_fbx_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.fbx");
        std::fs::write(&path, minimal_ascii().as_bytes()).unwrap();
        let loader = FbxLoader::new();
        let doc = loader.load(path.to_str().unwrap()).unwrap();
        assert_eq!(doc.object_count(), 1);
        let err = loader.load("C:\\definitely\\not\\here.fbx").unwrap_err();
        assert!(matches!(err, FbxError::Io(_)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fbx_loader_ascii_transforms() {
        // Lcl_* P entries drive the model transform (upstream
        // `getTransformData` reads `.value`).
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3\n\
                     \t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,0,0\n\
                     \t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",2,2,2\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let model = doc.scene.get_object_by_name("Cube").unwrap();
        let object = doc.scene.world.object(model).unwrap();
        assert_approx(object.position.x, 1.0);
        assert_approx(object.position.y, 2.0);
        assert_approx(object.position.z, 3.0);
        assert_approx(object.scale.x, 2.0);
        assert_approx(object.scale.y, 2.0);
        assert_approx(object.scale.z, 2.0);
    }

    #[test]
    fn test_fbx_loader_ascii_camera() {
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tNodeAttribute: 100, \"NodeAttribute::Camera\", \"Camera\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"CameraProjectionType\", \"enum\", \"\", \"\",0\n\
                     \t\t\tP: \"FieldOfView\", \"FieldOfView\", \"\", \"A\",45\n\
                     \t\t\tP: \"FocalLength\", \"double\", \"Number\", \"\",35\n\
                     \t\t\tP: \"NearPlane\", \"double\", \"Number\", \"\",100\n\
                     \t\t\tP: \"FarPlane\", \"double\", \"Number\", \"\",100000\n\
                     \t\t\tP: \"AspectWidth\", \"double\", \"Number\", \"\",1080\n\
                     \t\t\tP: \"AspectHeight\", \"double\", \"Number\", \"\",1080\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 200, \"Model::Camera\", \"Camera\" {\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",100,200\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let model = doc.scene.get_object_by_name("Camera").unwrap();
        let (fov, aspect) = match doc.scene.world.object(model).unwrap().kind {
            ObjectKind::Camera(handle) => match doc.scene.world.camera(handle).unwrap().kind {
                CameraKind::Perspective { fov, aspect } => (fov, aspect),
                other => panic!("expected perspective camera, got {other:?}"),
            },
            other => panic!("expected camera, got {other:?}"),
        };
        // `setFocalLength(35)` with aspect 1: fov = 2*atan(0.5*35/35).
        assert_approx(fov, 53.130102);
        assert_approx(aspect, 1.0);
        let camera = match doc.scene.world.object(model).unwrap().kind {
            ObjectKind::Camera(handle) => doc.scene.world.camera(handle).unwrap(),
            other => panic!("expected camera, got {other:?}"),
        };
        assert_approx(camera.near, 0.1);
        assert_approx(camera.far, 100.0);
    }

    #[test]
    fn test_fbx_loader_ascii_camera_orthographic() {
        // Upstream falls back to Object3D for orthographic cameras.
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tNodeAttribute: 100, \"NodeAttribute::Camera\", \"Camera\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"CameraProjectionType\", \"enum\", \"\", \"\",1\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 200, \"Model::Camera\", \"Camera\" {\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",100,200\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let model = doc.scene.get_object_by_name("Camera").unwrap();
        assert!(matches!(
            doc.scene.world.object(model).unwrap().kind,
            ObjectKind::Group
        ));
    }

    #[test]
    fn test_fbx_loader_ascii_light() {
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tNodeAttribute: 100, \"NodeAttribute::Light\", \"Light\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"LightType\", \"enum\", \"\", \"\",2\n\
                     \t\t\tP: \"Color\", \"Color\", \"\", \"A\",1,0,0\n\
                     \t\t\tP: \"Intensity\", \"double\", \"Number\", \"\",100\n\
                     \t\t\tP: \"CastShadows\", \"bool\", \"\", \"\",1\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 200, \"Model::Light\", \"Light\" {\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",100,200\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let model = doc.scene.get_object_by_name("Light").unwrap();
        let handle = match doc.scene.world.object(model).unwrap().kind {
            ObjectKind::Light(handle) => handle,
            other => panic!("expected light, got {other:?}"),
        };
        let light = doc.scene.world.light(handle).unwrap();
        assert_eq!(light.kind, LightKind::Spot);
        assert_approx(light.color.r, 1.0);
        assert_approx(light.color.g, 0.0);
        assert_approx(light.intensity, 1.0);
        assert!(light.cast_shadow);
    }

    #[test]
    fn test_fbx_loader_ascii_look_at() {
        // A camera with a LookAtProperty connection is rotated to face the
        // target model's Lcl_Translation (upstream `setLookAtProperties`).
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tNodeAttribute: 100, \"NodeAttribute::Camera\", \"Camera\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"CameraProjectionType\", \"enum\", \"\", \"\",0\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 200, \"Model::Camera\", \"Camera\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"LookAtProperty\", \"LookAtProperty\", \"\", \"\",0\n\
                     \t\t}\n\
                     \t}\n\
                     \tModel: 300, \"Model::Target\", \"Null\" {\n\
                     \t\tProperties70:  {\n\
                     \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",10,0,0\n\
                     \t\t}\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",100,200\n\
                     \tC: \"OO\",300,200,\"LookAtProperty\"\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let model = doc.scene.get_object_by_name("Camera").unwrap();
        let object = doc.scene.world.object(model).unwrap();
        // Camera at the origin looking at (10,0,0): -Z points at +X, a -90
        // degree rotation around Y.
        assert_approx(object.quaternion.x, 0.0);
        assert_approx(object.quaternion.y, -std::f32::consts::FRAC_1_SQRT_2);
        assert_approx(object.quaternion.z, 0.0);
        assert_approx(object.quaternion.w, std::f32::consts::FRAC_1_SQRT_2);
    }

    #[test]
    fn test_fbx_loader_ascii_bind_pose() {
        // Bones outside a skin cluster take their rest pose from the BindPose
        // section (upstream `parsePoseNodes`).
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tModel: 200, \"Model::Bone\", \"LimbNode\" {\n\
                     \t}\n\
                     \tPose: 1, \"BindPose\", \"BindPose\" {\n\
                     \t\tNbPoseNodes: 1\n\
                     \t\tPoseNode:  {\n\
                     \t\t\tNode: 200\n\
                     \t\t\tMatrix: *16 {\n\
                     \t\t\t\ta: 1,0,0,0,0,1,0,0,0,0,1,0,5,6,7,1\n\
                     \t\t\t}\n\
                     \t\t}\n\
                     \t}\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        let bone = doc.scene.get_object_by_name("Bone").unwrap();
        let object = doc.scene.world.object(bone).unwrap();
        assert!(matches!(object.kind, ObjectKind::Bone));
        assert_approx(object.position.x, 5.0);
        assert_approx(object.position.y, 6.0);
        assert_approx(object.position.z, 7.0);
    }

    #[test]
    fn test_fbx_parse_images_basename() {
        // Upstream `images[id].split('\\').pop()` for videos without content.
        let mut video = FbxNode {
            name: "Video".to_string(),
            id: Some(1),
            ..Default::default()
        };
        video.named.push((
            "RelativeFilename".to_string(),
            FbxValue::String("textures\\foo.png".to_string()),
        ));
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(video);
        let mut tree = FbxNode::default();
        tree.children.push(objects);
        let parser = FbxTreeParser {
            tree: &tree,
            connections: HashMap::new(),
            trim_animation_clips: false,
        };
        let images = parser.parse_images();
        assert_eq!(images.by_id.get(&1).map(String::as_str), Some("foo.png"));
        assert!(images.embedded.is_empty());
    }

    #[test]
    fn test_fbx_parse_images_embedded() {
        // Embedded content is keyed by the full filename (upstream
        // `blobs.set(RelativeFilename, image)`).
        let png = png_bytes();
        let mut video = FbxNode {
            name: "Video".to_string(),
            id: Some(1),
            ..Default::default()
        };
        video.named.push((
            "RelativeFilename".to_string(),
            FbxValue::String("textures\\foo.png".to_string()),
        ));
        video
            .named
            .push(("Content".to_string(), FbxValue::Bytes(png)));
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(video);
        let mut tree = FbxNode::default();
        tree.children.push(objects);
        let parser = FbxTreeParser {
            tree: &tree,
            connections: HashMap::new(),
            trim_animation_clips: false,
        };
        let images = parser.parse_images();
        assert_eq!(
            images.by_id.get(&1).map(String::as_str),
            Some("textures\\foo.png")
        );
        let texture = images
            .embedded
            .get("textures\\foo.png")
            .expect("embedded texture");
        // `DataTexture::into_texture` keeps the pixel buffer in the source.
        match &texture.source.data {
            three_materials::TextureData::Data(bytes) => assert_eq!(bytes.len(), 2 * 2 * 4),
            other => panic!("expected texture data, got {other:?}"),
        }
    }

    #[test]
    fn test_fbx_decode_embedded_image_unsupported() {
        // Upstream `parseImage` rejects everything except bmp/jpg/jpeg/png/
        // tif/tga/webp (no tiff, no gif).
        let header = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        assert!(decode_embedded_image(&header, "foo.tiff").is_none());
        assert!(decode_embedded_image(&header, "foo.gif").is_none());
        assert!(decode_embedded_image(&header, "foo.bmp").is_none()); // bad data
        assert!(decode_embedded_image(&header, "foo.png").is_none()); // bad data
    }

    /// Encodes a 2x2 RGBA PNG (mirrors the image_loader test helper).
    fn png_bytes() -> Vec<u8> {
        let image = image::RgbaImage::from_fn(2, 2, |x, y| {
            image::Rgba([(x * 128) as u8, (y * 128) as u8, 128, 255])
        });
        let mut buffer = Vec::new();
        image
            .write_to(
                &mut std::io::Cursor::new(&mut buffer),
                image::ImageFormat::Png,
            )
            .unwrap_or_else(|error| panic!("failed to encode PNG: {error}"));
        buffer
    }

    // -----------------------------------------------------------------
    // Materials
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_materials_phong() {
        let mut material_node = FbxNode {
            name: "Material".to_string(),
            id: Some(300),
            attr_name: Some("MyMaterial".to_string()),
            attr_type: Some("Material".to_string()),
            ..Default::default()
        };
        material_node.named.push((
            "ShadingModel".to_string(),
            FbxValue::String("phong".to_string()),
        ));
        material_node.properties.push((
            "Diffuse".to_string(),
            FbxProp {
                type_: "Color".to_string(),
                type2: "Color".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64Array(vec![1.0, 0.0, 0.0]),
            },
        ));
        material_node.properties.push((
            "Shininess".to_string(),
            FbxProp {
                type_: "double".to_string(),
                type2: "Number".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64(50.0),
            },
        ));
        material_node.properties.push((
            "Specular".to_string(),
            FbxProp {
                type_: "Color".to_string(),
                type2: "Color".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64Array(vec![0.5, 0.5, 0.5]),
            },
        ));

        let mut tree = FbxNode::default();
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(material_node);
        tree.children.push(objects);

        let connections = HashMap::from([(
            300i64,
            Connections {
                parents: vec![],
                children: vec![],
            },
        )]);
        let parser = FbxTreeParser {
            tree: &tree,
            connections,
            trim_animation_clips: false,
        };
        let mut scene = Scene::new();
        let material = parser
            .parse_material(
                &mut scene,
                tree.child("Objects").unwrap().child("Material").unwrap(),
                &HashMap::new(),
            )
            .unwrap();
        let phong = scene.world.material::<MeshPhongMaterial>(material).unwrap();
        assert_eq!(phong.name, "MyMaterial");
        assert_approx(phong.parameters.color.r, 1.0);
        assert_approx(phong.parameters.color.g, 0.0);
        assert_approx(phong.parameters.shininess, 50.0);
        // Specular (0.5, 0.5, 0.5) is converted from sRGB to the linear
        // working space: 0.5 sRGB -> ~0.2140 linear.
        assert_approx(phong.parameters.specular.r, 0.21404114);
    }

    #[test]
    fn test_fbx_materials_lambert() {
        let mut material_node = FbxNode {
            name: "Material".to_string(),
            id: Some(300),
            attr_name: Some("Lambert".to_string()),
            attr_type: Some("Material".to_string()),
            ..Default::default()
        };
        material_node.named.push((
            "ShadingModel".to_string(),
            FbxValue::String("lambert".to_string()),
        ));
        material_node.properties.push((
            "DiffuseColor".to_string(),
            FbxProp {
                type_: "ColorRGB".to_string(),
                type2: "ColorRGB".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64Array(vec![0.0, 1.0, 0.0]),
            },
        ));

        let mut tree = FbxNode::default();
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(material_node);
        tree.children.push(objects);

        let connections = HashMap::from([(
            300i64,
            Connections {
                parents: vec![],
                children: vec![],
            },
        )]);
        let parser = FbxTreeParser {
            tree: &tree,
            connections,
            trim_animation_clips: false,
        };
        let mut scene = Scene::new();
        let material = parser
            .parse_material(
                &mut scene,
                tree.child("Objects").unwrap().child("Material").unwrap(),
                &HashMap::new(),
            )
            .unwrap();
        let lambert = scene
            .world
            .material::<MeshLambertMaterial>(material)
            .unwrap();
        assert_eq!(lambert.name, "Lambert");
        assert_approx(lambert.parameters.color.g, 1.0);
    }

    #[test]
    fn test_fbx_materials_unused_skipped() {
        let material_node = FbxNode {
            name: "Material".to_string(),
            id: Some(300),
            attr_name: Some("Unused".to_string()),
            attr_type: Some("Material".to_string()),
            ..Default::default()
        };
        let mut tree = FbxNode::default();
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(material_node);
        tree.children.push(objects);

        let parser = FbxTreeParser {
            tree: &tree,
            connections: HashMap::new(),
            trim_animation_clips: false,
        };
        let mut scene = Scene::new();
        let material = parser.parse_material(
            &mut scene,
            tree.child("Objects").unwrap().child("Material").unwrap(),
            &HashMap::new(),
        );
        assert!(material.is_none());
    }

    #[test]
    fn test_fbx_materials_transparency() {
        let mut material_node = FbxNode {
            name: "Material".to_string(),
            id: Some(300),
            attr_name: Some("Transparent".to_string()),
            attr_type: Some("Material".to_string()),
            ..Default::default()
        };
        material_node.named.push((
            "ShadingModel".to_string(),
            FbxValue::String("phong".to_string()),
        ));
        material_node.properties.push((
            "TransparencyFactor".to_string(),
            FbxProp {
                type_: "double".to_string(),
                type2: "Number".to_string(),
                flag: "A".to_string(),
                value: FbxValue::F64(0.5),
            },
        ));

        let mut tree = FbxNode::default();
        let mut objects = FbxNode {
            name: "Objects".to_string(),
            ..Default::default()
        };
        objects.children.push(material_node);
        tree.children.push(objects);

        let connections = HashMap::from([(
            300i64,
            Connections {
                parents: vec![],
                children: vec![],
            },
        )]);
        let parser = FbxTreeParser {
            tree: &tree,
            connections,
            trim_animation_clips: false,
        };
        let mut scene = Scene::new();
        let material = parser
            .parse_material(
                &mut scene,
                tree.child("Objects").unwrap().child("Material").unwrap(),
                &HashMap::new(),
            )
            .unwrap();
        let phong = scene.world.material::<MeshPhongMaterial>(material).unwrap();
        assert_approx(phong.parameters.opacity, 0.5);
        assert!(phong.parameters.transparent);
    }

    // -----------------------------------------------------------------
    // Animations
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_animations_vector_track() {
        let mut curves = HashMap::new();
        curves.insert(
            "x".to_string(),
            AnimationCurve {
                id: 1,
                times: vec![0.0, 1.0],
                values: vec![0.0, 10.0],
            },
        );
        curves.insert(
            "y".to_string(),
            AnimationCurve {
                id: 2,
                times: vec![0.0, 1.0],
                values: vec![0.0, 20.0],
            },
        );
        curves.insert(
            "z".to_string(),
            AnimationCurve {
                id: 3,
                times: vec![0.0, 1.0],
                values: vec![0.0, 30.0],
            },
        );
        let curve_node = CurveNode {
            id: 10,
            attr: "T".to_string(),
            curves,
        };
        let raw_tracks = LayerCurveNode {
            model_name: "Cube".to_string(),
            ..Default::default()
        };
        let parser = AnimationParser {
            tree: &FbxNode::default(),
            connections: &HashMap::new(),
            trim_animation_clips: false,
        };
        let tracks = parser.generate_tracks(&raw_tracks, &Scene::new());
        assert_eq!(tracks.len(), 0);

        let mut raw_tracks = raw_tracks;
        raw_tracks.curves.insert("T".to_string(), curve_node);
        let tracks = parser.generate_tracks(&raw_tracks, &Scene::new());
        assert_eq!(tracks.len(), 1);
        let track = tracks[0].as_vector().unwrap();
        assert_eq!(track.name, "Cube.position");
        assert_eq!(track.times, vec![0.0, 1.0]);
        assert_eq!(track.values, vec![0.0, 0.0, 0.0, 10.0, 20.0, 30.0]);
    }

    #[test]
    fn test_fbx_animations_rotation_track() {
        let mut curves = HashMap::new();
        curves.insert(
            "x".to_string(),
            AnimationCurve {
                id: 1,
                times: vec![0.0, 1.0],
                values: vec![0.0, 90.0],
            },
        );
        let curve_node = CurveNode {
            id: 10,
            attr: "R".to_string(),
            curves,
        };
        let mut raw_tracks = LayerCurveNode {
            model_name: "Cube".to_string(),
            ..Default::default()
        };
        raw_tracks.curves.insert("R".to_string(), curve_node);
        let parser = AnimationParser {
            tree: &FbxNode::default(),
            connections: &HashMap::new(),
            trim_animation_clips: false,
        };
        let tracks = parser.generate_tracks(&raw_tracks, &Scene::new());
        assert_eq!(tracks.len(), 1);
        let track = tracks[0].as_quaternion().unwrap();
        assert_eq!(track.name, "Cube.quaternion");
        assert_eq!(track.times, vec![0.0, 1.0]);
        // First keyframe: identity quaternion.
        assert_approx(track.values[3], 1.0);
        // Second keyframe: 90 degrees around X.
        assert_approx(track.values[4], (std::f32::consts::FRAC_PI_4).sin());
        assert_approx(track.values[7], (std::f32::consts::FRAC_PI_4).cos());
    }

    #[test]
    fn test_fbx_animations_rotation_unroll() {
        // A 360-degree rotation should be unrolled into sub-intervals.
        let mut curves = HashMap::new();
        curves.insert(
            "x".to_string(),
            AnimationCurve {
                id: 1,
                times: vec![0.0, 1.0],
                values: vec![0.0, 360.0],
            },
        );
        let curve_node = CurveNode {
            id: 10,
            attr: "R".to_string(),
            curves,
        };
        let mut raw_tracks = LayerCurveNode {
            model_name: "Cube".to_string(),
            ..Default::default()
        };
        raw_tracks.curves.insert("R".to_string(), curve_node);
        let parser = AnimationParser {
            tree: &FbxNode::default(),
            connections: &HashMap::new(),
            trim_animation_clips: false,
        };
        let tracks = parser.generate_tracks(&raw_tracks, &Scene::new());
        assert_eq!(tracks.len(), 1);
        let track = tracks[0].as_quaternion().unwrap();
        // 360/180 = 2 sub-intervals -> 2 extra keyframes.
        assert!(track.times.len() > 2);
    }

    #[test]
    fn test_fbx_animations_trim() {
        let parser = AnimationParser {
            tree: &FbxNode::default(),
            connections: &HashMap::new(),
            trim_animation_clips: true,
        };
        let tracks = vec![KeyframeTrack::Vector(VectorKeyframeTrack::new(
            "Cube.position",
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
        ))];
        let trimmed = parser.trim_tracks(tracks, 1.0, 2.0);
        assert_eq!(trimmed.len(), 1);
        let track = trimmed[0].as_vector().unwrap();
        assert_eq!(track.times, vec![0.0, 1.0]);
        assert_eq!(track.values, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    }

    #[test]
    fn test_fbx_animations_trim_discards() {
        let parser = AnimationParser {
            tree: &FbxNode::default(),
            connections: &HashMap::new(),
            trim_animation_clips: true,
        };
        let tracks = vec![KeyframeTrack::Vector(VectorKeyframeTrack::new(
            "Cube.position",
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ))];
        let trimmed = parser.trim_tracks(tracks, 5.0, 10.0);
        assert_eq!(trimmed.len(), 0);
    }

    #[test]
    fn test_fbx_animations_full_pipeline() {
        // Build an ASCII FBX with an animation stack.
        let ascii = "; FBX 7.4 project file\n\
                     FBXVersion: 7400\n\
                     Objects:  {\n\
                     \tModel: 200, \"Model::Cube\", \"Mesh\" {\n\
                     \t}\n\
                     \tAnimationCurveNode: 10, \"T\", \"\" {\n\
                     \t}\n\
                     \tAnimationCurve: 1, \"\", \"\" {\n\
                     \t\tKeyTime: *2 {\n\
                     \t\t\ta: 0,46186158000\n\
                     \t\t}\n\
                     \t\tKeyValueFloat: *2 {\n\
                     \t\t\ta: 0,10\n\
                     \t\t}\n\
                     \t}\n\
                     \tAnimationLayer: 20, \"\", \"\" {\n\
                     \t}\n\
                     \tAnimationStack: 30, \"Take 001\", \"\" {\n\
                     \t}\n\
                     }\n\
                     Connections:  {\n\
                     \tC: \"OO\",1,10,\"X\"\n\
                     \tC: \"OP\",10,200,\"Lcl Translation\"\n\
                     \tC: \"OO\",10,20\n\
                     \tC: \"OO\",20,30\n\
                     }\n";
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        assert_eq!(doc.animations.len(), 1);
        assert_eq!(doc.animations[0].name, "Take 001");
        assert_eq!(doc.animations[0].tracks.len(), 1);
        let track = doc.animations[0].tracks[0].as_vector().unwrap();
        assert_eq!(track.name, "Cube.position");
        assert_eq!(track.times.len(), 2);
        assert_approx(track.times[1], 1.0);
        assert_approx(track.values[3], 10.0);
    }

    #[test]
    fn test_fbx_animations_no_curves() {
        let ascii = minimal_ascii();
        let loader = FbxLoader::new();
        let doc = loader.parse(ascii.as_bytes()).unwrap();
        assert_eq!(doc.animations.len(), 0);
    }

    // -----------------------------------------------------------------
    // Utilities
    // -----------------------------------------------------------------

    #[test]
    fn test_fbx_convert_time() {
        assert_approx(convert_fbx_time_to_seconds(0.0) as f32, 0.0);
        assert_approx(convert_fbx_time_to_seconds(46186158000.0) as f32, 1.0);
        assert_approx(convert_fbx_time_to_seconds(23093079000.0) as f32, 0.5);
    }

    #[test]
    fn test_fbx_euler_order() {
        assert_eq!(get_euler_order(0), EulerOrder::ZYX);
        assert_eq!(get_euler_order(1), EulerOrder::YZX);
        assert_eq!(get_euler_order(2), EulerOrder::XZY);
        assert_eq!(get_euler_order(3), EulerOrder::ZXY);
        assert_eq!(get_euler_order(4), EulerOrder::YXZ);
        assert_eq!(get_euler_order(5), EulerOrder::XYZ);
        assert_eq!(get_euler_order(6), EulerOrder::ZYX); // spherical fallback
        assert_eq!(get_euler_order(99), EulerOrder::ZYX);
    }

    #[test]
    fn test_fbx_sanitize_node_name() {
        assert_eq!(sanitize_node_name("Model::Cube"), "ModelCube");
        assert_eq!(sanitize_node_name("My Node"), "My_Node");
        assert_eq!(sanitize_node_name("a.b[c]:d/e"), "abcde");
        assert_eq!(sanitize_node_name(""), "");
    }

    #[test]
    fn test_fbx_generate_transform_identity() {
        let data = TransformData::default();
        let transform = generate_transform(&data);
        for (i, value) in transform.elements.iter().enumerate() {
            let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert_approx(*value, expected);
        }
    }

    #[test]
    fn test_fbx_generate_transform_translation() {
        let data = TransformData {
            translation: Some(vec![1.0, 2.0, 3.0]),
            ..Default::default()
        };
        let transform = generate_transform(&data);
        assert_approx(transform.elements[12], 1.0);
        assert_approx(transform.elements[13], 2.0);
        assert_approx(transform.elements[14], 3.0);
    }

    #[test]
    fn test_fbx_generate_transform_scale() {
        let data = TransformData {
            scale: Some(vec![2.0, 3.0, 4.0]),
            ..Default::default()
        };
        let transform = generate_transform(&data);
        assert_approx(transform.elements[0], 2.0);
        assert_approx(transform.elements[5], 3.0);
        assert_approx(transform.elements[10], 4.0);
    }

    #[test]
    fn test_fbx_generate_transform_rotation() {
        let data = TransformData {
            rotation: Some(vec![0.0, 0.0, 90.0]),
            ..Default::default()
        };
        let transform = generate_transform(&data);
        // 90 degrees around Z: x axis -> y axis.
        assert_approx(transform.elements[0], 0.0);
        assert_approx(transform.elements[1], 1.0);
        assert_approx(transform.elements[4], -1.0);
        assert_approx(transform.elements[5], 0.0);
    }

    #[test]
    fn test_fbx_generate_transform_default_euler_order() {
        // Upstream `getTransformData` defaults to `getEulerOrder(0)` (ZYX)
        // when the model has no `RotationOrder` property.
        assert_eq!(TransformData::default().euler_order, EulerOrder::ZYX);
        assert_eq!(get_euler_order(0), EulerOrder::ZYX);

        // A rotation where XYZ and ZYX differ must match the explicit ZYX
        // order (upstream parity), not XYZ.
        let rotation = Some(vec![90.0, 0.0, 90.0]);
        let default_data = TransformData {
            rotation: rotation.clone(),
            ..Default::default()
        };
        let default_transform = generate_transform(&default_data);
        let zyx_data = TransformData {
            rotation,
            euler_order: EulerOrder::ZYX,
            ..Default::default()
        };
        let zyx_transform = generate_transform(&zyx_data);
        let xyz_data = TransformData {
            rotation: Some(vec![90.0, 0.0, 90.0]),
            euler_order: EulerOrder::XYZ,
            ..Default::default()
        };
        let xyz_transform = generate_transform(&xyz_data);

        for (slot, value) in default_transform.elements.iter().enumerate() {
            assert_approx(*value, zyx_transform.elements[slot]);
        }
        // Sanity check: the orders really do differ for this rotation.
        let differs = default_transform
            .elements
            .iter()
            .zip(xyz_transform.elements.iter())
            .any(|(a, b)| (a - b).abs() > 1e-5);
        assert!(differs, "XYZ and ZYX should differ for [90, 0, 90]");
    }

    #[test]
    fn test_fbx_generate_transform_inherit_types() {
        for inherit_type in [0i64, 1, 2] {
            let data = TransformData {
                inherit_type: Some(inherit_type),
                translation: Some(vec![1.0, 0.0, 0.0]),
                ..Default::default()
            };
            let transform = generate_transform(&data);
            assert_approx(transform.elements[12], 1.0);
        }
    }

    #[test]
    fn test_fbx_matrix4_from_f64() {
        let values = vec![
            1.0f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let matrix = matrix4_from_f64(&values);
        assert_eq!(matrix, Matrix4::identity());
        let short = matrix4_from_f64(&[1.0, 2.0]);
        assert_approx(short.elements[0], 1.0);
        assert_approx(short.elements[1], 2.0);
    }

    #[test]
    fn test_fbx_nurbs_basis() {
        // Linear B-spline basis at t=0.5 with knots [0,0,1,1].
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let b0 = nurbs_basis(0, 1, 0.5, &knots);
        let b1 = nurbs_basis(1, 1, 0.5, &knots);
        assert_approx(b0 as f32, 0.5);
        assert_approx(b1 as f32, 0.5);
    }

    #[test]
    fn test_fbx_nurbs_points_empty() {
        let points = nurbs_points(3, &[0.0], &[], None, None, 10);
        assert_eq!(points.len(), 0);
    }

    #[test]
    fn test_fbx_interpolate_rotations_small() {
        let x = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, 90.0],
        };
        let y = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0],
        };
        let z = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0],
        };
        let (times, values) = interpolate_rotations(&x, &y, &z, EulerOrder::XYZ);
        assert_eq!(times, vec![0.0, 1.0]);
        assert_eq!(values.len(), 6);
        assert_approx(values[0], 0.0);
        assert_approx(values[3], std::f32::consts::FRAC_PI_2);
    }

    #[test]
    fn test_fbx_interpolate_rotations_nan() {
        let x = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, f32::NAN],
        };
        let y = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0],
        };
        let z = SyncCurve {
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0],
        };
        let (times, _) = interpolate_rotations(&x, &y, &z, EulerOrder::XYZ);
        assert_eq!(times, vec![0.0]);
    }

    #[test]
    fn test_fbx_sample_curve_value() {
        let curve = AnimationCurve {
            id: 1,
            times: vec![0.0, 1.0, 2.0],
            values: vec![0.0, 10.0, 20.0],
        };
        assert_approx(sample_curve_value(&curve, -1.0, 99.0), 0.0);
        assert_approx(sample_curve_value(&curve, 3.0, 99.0), 20.0);
        assert_approx(sample_curve_value(&curve, 0.5, 99.0), 5.0);
        assert_approx(sample_curve_value(&curve, 1.5, 99.0), 15.0);
        let empty = AnimationCurve::default();
        assert_approx(sample_curve_value(&empty, 0.5, 99.0), 99.0);
    }

    #[test]
    fn test_fbx_synchronize_curve() {
        let curve = AnimationCurve {
            id: 1,
            times: vec![0.0, 2.0],
            values: vec![0.0, 20.0],
        };
        let sync = synchronize_curve(Some(&curve), &[0.0, 1.0, 2.0], 5.0);
        assert_eq!(sync.times, vec![0.0, 1.0, 2.0]);
        assert_approx(sync.values[0], 0.0);
        assert_approx(sync.values[1], 10.0);
        assert_approx(sync.values[2], 20.0);

        let sync = synchronize_curve(None, &[0.0, 1.0], 5.0);
        assert_eq!(sync.values, vec![5.0, 5.0]);
    }

    #[test]
    fn test_fbx_get_times_for_all_axes() {
        let mut curves = HashMap::new();
        curves.insert(
            "x".to_string(),
            AnimationCurve {
                id: 1,
                times: vec![1.0, 0.0],
                values: vec![],
            },
        );
        curves.insert(
            "y".to_string(),
            AnimationCurve {
                id: 2,
                times: vec![0.0, 2.0],
                values: vec![],
            },
        );
        curves.insert(
            "z".to_string(),
            AnimationCurve {
                id: 3,
                times: vec![1.0],
                values: vec![],
            },
        );
        let times = get_times_for_all_axes(&curves);
        assert_eq!(times, vec![0.0, 1.0, 2.0]);

        let empty = get_times_for_all_axes(&HashMap::new());
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn test_fbx_get_keyframe_track_values() {
        let mut curves = HashMap::new();
        curves.insert(
            "x".to_string(),
            AnimationCurve {
                id: 1,
                times: vec![0.0, 1.0],
                values: vec![1.0, 2.0],
            },
        );
        curves.insert(
            "y".to_string(),
            AnimationCurve {
                id: 2,
                times: vec![1.0],
                values: vec![10.0],
            },
        );
        let times = vec![0.0, 1.0];
        let values = get_keyframe_track_values(&times, &curves, &[0.0, 0.0, 0.0]);
        assert_eq!(values, vec![1.0, 0.0, 0.0, 2.0, 10.0, 0.0]);
    }

    #[test]
    fn test_fbx_parse_number_array() {
        assert_eq!(parse_number_array("1,2,3"), vec![1.0, 2.0, 3.0]);
        assert_eq!(parse_number_array("1.5,2.5"), vec![1.5, 2.5]);
        let empty = parse_number_array("");
        assert_eq!(empty.len(), 1);
        assert!(empty[0].is_nan());
    }

    #[test]
    fn test_fbx_js_parse_float() {
        // JavaScript parseFloat semantics: longest numeric prefix.
        assert_eq!(js_parse_float("1.5"), 1.5);
        assert_eq!(js_parse_float(" 1.5"), 1.5);
        assert_eq!(js_parse_float("1.5abc"), 1.5);
        assert!(js_parse_float("abc").is_nan());
        assert!(js_parse_float("").is_nan());
        assert_eq!(js_parse_float("0x10"), 0.0);
        assert_eq!(js_parse_float(".5"), 0.5);
        assert!(js_parse_float(".").is_nan());
        assert_eq!(js_parse_float("1e"), 1.0);
        assert_eq!(js_parse_float("1e+"), 1.0);
        assert_eq!(js_parse_float("1e3"), 1000.0);
        assert_eq!(js_parse_float("-1.5"), -1.5);
        assert_eq!(js_parse_float("+1.5"), 1.5);
        assert_eq!(js_parse_float("Infinity"), f64::INFINITY);
        assert_eq!(js_parse_float("-Infinity"), f64::NEG_INFINITY);
        assert_eq!(js_parse_float("1.2.3"), 1.2);
        assert_eq!(js_parse_float("1 2"), 1.0);
        assert!(js_parse_float("NaN").is_nan());
    }

    #[test]
    fn test_fbx_js_parse_int() {
        assert_eq!(js_parse_int("123"), Some(123));
        assert_eq!(js_parse_int(" 123"), Some(123));
        assert_eq!(js_parse_int("123abc"), Some(123));
        assert_eq!(js_parse_int("-123"), Some(-123));
        assert_eq!(js_parse_int("+123"), Some(123));
        assert_eq!(js_parse_int("abc"), None);
        assert_eq!(js_parse_int(""), None);
        assert_eq!(js_parse_int("0x10"), Some(0));
        assert_eq!(js_parse_int("1.5"), Some(1));
        assert_eq!(js_parse_int("-0"), Some(0));
    }

    #[test]
    fn test_fbx_basename_windows() {
        // Upstream `images[id].split('\\').pop()`.
        assert_eq!(basename_windows("textures\\foo.png"), "foo.png");
        assert_eq!(basename_windows("foo.png"), "foo.png");
        assert_eq!(basename_windows("a\\b\\c.png"), "c.png");
        assert_eq!(basename_windows("a\\"), "");
        assert_eq!(basename_windows(""), "");
        // Forward slashes are NOT split (upstream parity).
        assert_eq!(basename_windows("textures/foo.png"), "textures/foo.png");
    }

    #[test]
    fn test_fbx_split_lines() {
        assert_eq!(split_lines("a\r\nb\nc"), vec!["a", "b", "c"]);
        assert_eq!(split_lines("a\n\nb"), vec!["a", "b"]);
        assert_eq!(split_lines(""), vec![""]);
    }

    #[test]
    fn test_fbx_is_comment_or_empty() {
        assert!(is_comment_or_empty(""));
        assert!(is_comment_or_empty("   "));
        assert!(is_comment_or_empty("\t; comment"));
        assert!(!is_comment_or_empty("Model:  {"));
    }

    #[test]
    fn test_fbx_strip_quotes() {
        assert_eq!(strip_quotes("\"hello\""), "hello");
        assert_eq!(strip_quotes("hello"), "hello");
        assert_eq!(strip_quotes("\"hello"), "hello");
    }

    #[test]
    fn test_fbx_strip_word_colon() {
        assert_eq!(strip_word_colon("Model::Cube"), "Cube");
        assert_eq!(strip_word_colon("Geometry::Body"), "Body");
        assert_eq!(strip_word_colon("Cube"), "Cube");
    }

    #[test]
    fn test_fbx_parse_node_begin_line() {
        let (name, attrs) = parse_node_begin_line("Model: 1, \"Model::Cube\", \"Mesh\" {").unwrap();
        assert_eq!(name, "Model");
        assert_eq!(attrs, vec!["1", "Model::Cube", "Mesh"]);
        assert!(parse_node_begin_line("Version: 1000").is_none());
    }

    #[test]
    fn test_fbx_parse_property_line() {
        let (name, value) = parse_property_line("Version: 1000").unwrap();
        assert_eq!(name, "Version");
        assert_eq!(value, "1000");
        let (name, value) = parse_property_line("a: 0,1,2").unwrap();
        assert_eq!(name, "a");
        assert_eq!(value, "0,1,2");
        assert!(parse_property_line("NoColon").is_none());
    }

    #[test]
    fn test_fbx_special_property() {
        let mut node = FbxNode::default();
        parse_special_property(
            &mut node,
            "\"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3",
        );
        let translation = node
            .prop_value("Lcl_Translation")
            .and_then(FbxValue::as_f64_array);
        assert_eq!(translation, Some(vec![1.0, 2.0, 3.0]));

        let mut node = FbxNode::default();
        parse_special_property(&mut node, "\"Shininess\", \"double\", \"Number\", \"\",30");
        assert_eq!(
            node.prop_value("Shininess").and_then(FbxValue::as_f64),
            Some(30.0)
        );

        let mut node = FbxNode::default();
        parse_special_property(&mut node, "\"Name\", \"string\", \"\", \"\",hello");
        assert_eq!(
            node.prop_value("Name").and_then(FbxValue::as_str),
            Some("hello")
        );
    }

    #[test]
    fn test_fbx_color_from_prop() {
        let value = FbxValue::F64Array(vec![1.0, 0.5, 0.25]);
        let color = color_from_prop(&value);
        // sRGB -> linear working space.
        assert_approx(color.r, 1.0);
        assert!(color.g < 0.5);
        assert!(color.b < 0.25);
    }

    #[test]
    fn test_fbx_error_io() {
        let loader = FbxLoader::new();
        let err = loader.load("C:\\definitely\\not\\here.fbx").unwrap_err();
        assert!(matches!(err, FbxError::Io(_)));
    }
}
