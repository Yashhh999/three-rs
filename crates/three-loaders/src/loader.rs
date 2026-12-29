//! Loader trait, error type, and the URL / encoding utilities shared by every
//! asset loader.
//!
//! This module is a 1:1 Rust port of the shared surface of Three.js r188's
//! [`Loader.js`](https://github.com/mrdoob/three.js/blob/dev/src/loaders/Loader.js)
//! and
//! [`LoaderUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/loaders/LoaderUtils.js),
//! plus the `LoaderError` enum frozen in `.three-rs/CONTRACTS.md` §11.
//!
//! # Design
//!
//! * [`Loader`] is the abstract base trait: every concrete loader implements
//!   [`new`](Loader::new), [`load`](Loader::load), [`load_async`](Loader::load_async)
//!   and [`parse`](Loader::parse).
//! * [`LoaderError`] is the single error type for the whole crate. It covers I/O,
//!   JSON / glTF / image decoding, unsupported features (Draco / Meshopt /
//!   KTX2 hooks that were not registered) and malformed data.
//! * [`LoaderUtils`] mirrors the JavaScript static helpers `extractUrlBase` and
//!   `resolveURL`, including their quirks (empty URL → `''`, `./` when there is
//!   no `/`, data / blob / protocol-relative URLs returned verbatim).
//!
//! ```
//! use three_loaders::loader::LoaderUtils;
//!
//! assert_eq!(LoaderUtils::extract_url_base("models/duck.gltf"), "models/");
//! assert_eq!(LoaderUtils::extract_url_base("duck.gltf"), "./");
//! assert_eq!(LoaderUtils::resolve_url("a.bin", "models/"), "models/a.bin");
//! assert_eq!(LoaderUtils::resolve_url("data:image/png;base64,AA==", "x/"), "data:image/png;base64,AA==");
//! ```

use std::future::Future;
use std::path::{Path, PathBuf};

use thiserror::Error;

/// Errors produced by the loaders.
///
/// Mirrors the frozen contract (`.three-rs/CONTRACTS.md` §11): I/O, parse,
/// unsupported feature and image-decode errors, plus the glTF-specific
/// validation / buffer-length / scheme errors surfaced by the `gltf` crate.
#[derive(Debug, Error)]
pub enum LoaderError {
    /// A standard I/O error (file open, read, …).
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// A JSON (de)serialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// A glTF parsing / validation error returned by the `gltf` crate.
    #[error("glTF error: {0}")]
    Gltf(#[from] gltf::Error),

    /// An image decoding error returned by the `image` crate.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    /// The asset uses a feature whose decoder was not registered.
    ///
    /// Draco (`KHR_draco_mesh_compression`), Meshopt (`EXT_meshopt_compression`
    /// / `KHR_meshopt_compression`) and KTX2 (`KHR_texture_basisu`) are hooks:
    /// when no decoder is installed the loader returns this variant instead of
    /// failing hard, so callers can decide whether to install a decoder or
    /// skip the asset.
    #[error("unsupported feature: {0}")]
    UnsupportedFeature(String),

    /// The data is syntactically valid but semantically malformed.
    #[error("invalid data: {0}")]
    InvalidData(String),

    /// A generic parse error with an upstream-style message.
    #[error("parse error: {0}")]
    Parse(String),

    /// A URI uses a scheme the loader does not understand.
    #[error("unsupported URI scheme: {0}")]
    UnsupportedScheme(String),

    /// A binary glTF (`GLB`) references its `BIN` chunk but none is present.
    #[error("missing binary blob")]
    MissingBlob,

    /// A buffer is shorter than its declared `byteLength`.
    #[error("buffer {buffer}: expected {expected} bytes but received {actual}")]
    BufferLength {
        /// The index of the offending buffer.
        buffer: usize,
        /// The expected buffer length in bytes.
        expected: usize,
        /// The number of bytes actually available.
        actual: usize,
    },

    /// An external file reference was found while importing from a slice.
    #[error("external reference in slice import")]
    ExternalReferenceInSliceImport,

    /// A base64 data URI could not be decoded.
    #[error("base64 decode error: {0}")]
    Base64(String),
}

/// Convenience alias for loader results.
pub type Result<T> = std::result::Result<T, LoaderError>;

/// Abstract base class for loaders (1:1 with upstream `Loader`).
///
/// Concrete loaders implement the four methods below. [`Loader::load_async`]
/// has no default implementation because the upstream `loadAsync` simply wraps
/// `load` in a `Promise`; Rust loaders implement it as `async move { self.load(url) }`.
///
/// ```
/// use three_loaders::loader::{Loader, LoaderError, Result};
///
/// struct IdentityLoader;
///
/// impl Loader<Vec<u8>> for IdentityLoader {
///     type Error = LoaderError;
///
///     fn new() -> Self { Self }
///
///     fn load(&self, url: &str) -> Result<Vec<u8>> {
///         Ok(url.as_bytes().to_vec())
///     }
///
///     fn load_async(&self, url: &str) -> impl Future<Output = Result<Vec<u8>>> {
///         async move { self.load(url) }
///     }
///
///     fn parse(&self, data: &[u8]) -> Result<Vec<u8>> {
///         Ok(data.to_vec())
///     }
/// }
///
/// let loader = IdentityLoader::new();
/// assert_eq!(loader.parse(b"abc").unwrap(), b"abc");
/// ```
pub trait Loader<T> {
    /// The error type returned by every method.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Constructs a new loader with the upstream default configuration.
    fn new() -> Self;

    /// Loads and parses the asset at `url`.
    fn load(&self, url: &str) -> std::result::Result<T, Self::Error>;

    /// Asynchronous version of [`Loader::load`].
    fn load_async(&self, url: &str) -> impl Future<Output = std::result::Result<T, Self::Error>>;

    /// Parses an already-loaded byte buffer.
    fn parse(&self, data: &[u8]) -> std::result::Result<T, Self::Error>;
}

/// Loader utility functions (1:1 with upstream `LoaderUtils`).
///
/// The JavaScript source is:
///
/// ```js
/// static extractUrlBase( url ) {
///     const index = url.lastIndexOf( '/' );
///     if ( index === - 1 ) return './';
///     return url.slice( 0, index + 1 );
/// }
/// static resolveURL( url, path ) {
///     if ( typeof url !== 'string' || url === '' ) return '';
///     if ( /^https?:\/\//i.test( path ) && /^\//.test( url ) ) {
///         path = path.replace( /(^https?:\/\/[^\/]+).*/i, '$1' );
///     }
///     if ( /^(https?:)?\/\//i.test( url ) ) return url;
///     if ( /^data:.*,.*$/i.test( url ) ) return url;
///     if ( /^blob:.*$/i.test( url ) ) return url;
///     return path + url;
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoaderUtils;

impl LoaderUtils {
    /// Extracts the base URL from `url` (everything up to and including the
    /// last `/`), returning `"./"` when there is no slash.
    ///
    /// ```
    /// use three_loaders::loader::LoaderUtils;
    /// assert_eq!(LoaderUtils::extract_url_base("https://a/b/c.gltf"), "https://a/b/");
    /// assert_eq!(LoaderUtils::extract_url_base("c.gltf"), "./");
    /// assert_eq!(LoaderUtils::extract_url_base(""), "./");
    /// ```
    #[must_use]
    pub fn extract_url_base(url: &str) -> String {
        match url.rfind('/') {
            Some(index) => url[..=index].to_string(),
            None => "./".to_string(),
        }
    }

    /// Resolves `url` against `path`, mirroring the upstream regex logic
    /// exactly (host-relative URLs, absolute `http(s)://` / `//` URLs, data
    /// URIs and blob URLs are returned verbatim; everything else is
    /// `path + url`).
    ///
    /// ```
    /// use three_loaders::loader::LoaderUtils;
    /// assert_eq!(LoaderUtils::resolve_url("", "models/"), "");
    /// assert_eq!(LoaderUtils::resolve_url("/tex.png", "https://cdn.example.com/assets/"), "https://cdn.example.com/tex.png");
    /// assert_eq!(LoaderUtils::resolve_url("//cdn/tex.png", "models/"), "//cdn/tex.png");
    /// assert_eq!(LoaderUtils::resolve_url("https://x/tex.png", "models/"), "https://x/tex.png");
    /// assert_eq!(LoaderUtils::resolve_url("blob:https://x/y", "models/"), "blob:https://x/y");
    /// assert_eq!(LoaderUtils::resolve_url("tex.png", "models/"), "models/tex.png");
    /// ```
    #[must_use]
    pub fn resolve_url(url: &str, path: &str) -> String {
        // Invalid URL
        if url.is_empty() {
            return String::new();
        }

        // Host Relative URL
        let path = if is_http_url(path) && url.starts_with('/') {
            // path.replace( /(^https?:\/\/[^\/]+).*/i, '$1' )
            let lower = path.to_ascii_lowercase();
            let scheme_len = if lower.starts_with("https://") { 8 } else { 7 };
            match path[scheme_len..].find('/') {
                Some(index) => path[..scheme_len + index].to_string(),
                None => path.to_string(),
            }
        } else {
            path.to_string()
        };

        // Absolute URL http://, https://, //
        if is_protocol_relative_or_absolute(url) {
            return url.to_string();
        }

        // Data URI
        if is_data_uri(url) {
            return url.to_string();
        }

        // Blob URL
        if url.starts_with("blob:") {
            return url.to_string();
        }

        // Relative URL
        format!("{path}{url}")
    }
}

/// Returns `true` for `http://` / `https://` prefixes (case-insensitive).
fn is_http_url(s: &str) -> bool {
    s.len() >= 7
        && s.is_ascii()
        && (s[..7].eq_ignore_ascii_case("http://")
            || (s.len() >= 8 && s[..8].eq_ignore_ascii_case("https://")))
}

/// Returns `true` for `http://`, `https://` and protocol-relative `//` URLs.
fn is_protocol_relative_or_absolute(url: &str) -> bool {
    if url.starts_with("//") {
        return true;
    }
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Returns `true` for `data:...,` URIs (case-insensitive prefix check).
fn is_data_uri(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    if !lower.starts_with("data:") {
        return false;
    }
    // `/^data:.*,.*$/i` — a comma must appear somewhere after the scheme.
    url.find(',').is_some()
}

/// Decodes standard base64 (with or without `=` padding) into bytes.
///
/// Whitespace is ignored, matching the browser `atob` behaviour closely enough
/// for glTF data URIs. Returns [`LoaderError::Base64`] on invalid input.
///
/// ```
/// use three_loaders::loader::base64_decode;
/// assert_eq!(base64_decode("AAEC").unwrap(), vec![0, 1, 2]);
/// assert_eq!(base64_decode("AAE=").unwrap(), vec![0, 1]);
/// assert_eq!(base64_decode("AA").unwrap(), vec![0]);
/// assert!(base64_decode("!!!").is_err());
/// ```
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let mut clean = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        clean.push(ch);
    }

    // A base64 string whose length is congruent to 1 modulo 4 can never be
    // valid (a single trailing character encodes only 6 bits).
    if clean.len() % 4 == 1 {
        return Err(LoaderError::Base64(
            "invalid base64 length (length % 4 == 1)".to_string(),
        ));
    }

    let bytes = clean.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3 + 3);

    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for &byte in bytes {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => {
                return Err(LoaderError::Base64(format!(
                    "invalid base64 character '{}'",
                    byte as char
                )));
            }
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
        }
    }
    Ok(out)
}

/// Decodes `%XX` percent-encoding into a UTF-8 string (lossy).
///
/// Used for `file://` URIs and external resource paths.
///
/// ```
/// use three_loaders::loader::percent_decode;
/// assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
/// assert_eq!(percent_decode("plain"), "plain");
/// ```
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out.push((hi * 16 + lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Reads a whole file into memory.
///
/// On `wasm32` there is no filesystem: this returns a clean [`LoaderError::Io`]
/// (`ErrorKind::Unsupported`) instead of panicking. Use the byte-slice
/// `parse_*` APIs there — they work identically on both targets.
///
/// ```
/// use std::path::Path;
/// use three_loaders::loader::read_file;
/// // The file does not exist: the error is a LoaderError::Io.
/// assert!(read_file(Path::new("C:\\definitely\\not\\here.bin")).is_err());
/// ```
pub fn read_file(path: &Path) -> Result<Vec<u8>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(std::fs::read(path)?)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        Err(LoaderError::Io(unsupported_fs()))
    }
}

/// Reads a URL (a filesystem path) into bytes, returning a raw `io::Error`.
///
/// The concrete loaders use this so their own `Io` error variant is produced via
/// `?`. On `wasm32` it returns `ErrorKind::Unsupported` (no panic); the
/// byte-slice `parse_*` APIs are the wasm32 path.
pub fn read_url_bytes(url: &str) -> std::io::Result<Vec<u8>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::fs::read(url)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = url;
        Err(unsupported_fs())
    }
}

/// The canonical "no filesystem on wasm32" error.
#[cfg(target_arch = "wasm32")]
fn unsupported_fs() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "filesystem is unavailable on wasm32; use the byte-slice parse_* API",
    )
}

/// Resolves a resource URI against a base directory.
///
/// * `data:` URIs are returned as [`LoaderError::UnsupportedScheme`] (callers
///   must decode them with [`base64_decode`]).
/// * `file://` URIs are stripped of the scheme and percent-decoded.
/// * Absolute paths are used verbatim (percent-decoded).
/// * Relative paths are joined onto `base` (percent-decoded).
///
/// ```
/// use std::path::{Path, PathBuf};
/// use three_loaders::loader::resolve_path;
/// let base = Path::new("models");
/// assert_eq!(resolve_path(base, "duck.gltf").unwrap(), PathBuf::from("models/duck.gltf"));
/// assert!(resolve_path(base, "data:application/octet-stream;base64,AA==").is_err());
/// ```
pub fn resolve_path(base: &Path, uri: &str) -> Result<PathBuf> {
    let lower = uri.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return Err(LoaderError::UnsupportedScheme(uri.to_string()));
    }
    if let Some(rest) = uri.strip_prefix("file://") {
        return Ok(PathBuf::from(percent_decode(rest)));
    }
    if let Some(rest) = uri.strip_prefix("file:") {
        return Ok(PathBuf::from(percent_decode(rest)));
    }
    let decoded = percent_decode(uri);
    let path = PathBuf::from(decoded);
    if path.is_absolute() {
        Ok(path)
    } else {
        Ok(base.join(path))
    }
}

#[cfg(test)]
mod tests {
    // The frozen `Loader` trait uses the RPITIT signature; the test loader
    // mirrors it with an `async move` block.
    #![allow(clippy::manual_async_fn)]

    use super::*;

    // ------------------------------------------------------------------
    // LoaderUtils
    // ------------------------------------------------------------------

    #[test]
    fn test_extract_url_base() {
        assert_eq!(
            LoaderUtils::extract_url_base("models/duck/duck.gltf"),
            "models/duck/"
        );
        assert_eq!(LoaderUtils::extract_url_base("duck.gltf"), "./");
        assert_eq!(LoaderUtils::extract_url_base(""), "./");
        assert_eq!(LoaderUtils::extract_url_base("/"), "/");
        assert_eq!(
            LoaderUtils::extract_url_base("https://a/b/c.gltf"),
            "https://a/b/"
        );
        assert_eq!(LoaderUtils::extract_url_base("a/b/"), "a/b/");
    }

    #[test]
    fn test_resolve_url_empty() {
        assert_eq!(LoaderUtils::resolve_url("", "models/"), "");
    }

    #[test]
    fn test_resolve_url_absolute() {
        assert_eq!(
            LoaderUtils::resolve_url("https://example.com/tex.png", "models/"),
            "https://example.com/tex.png"
        );
        assert_eq!(
            LoaderUtils::resolve_url("http://example.com/tex.png", "models/"),
            "http://example.com/tex.png"
        );
        assert_eq!(
            LoaderUtils::resolve_url("//example.com/tex.png", "models/"),
            "//example.com/tex.png"
        );
    }

    #[test]
    fn test_resolve_url_host_relative() {
        // /^https?:\/\//i.test(path) && /^\//.test(url)
        assert_eq!(
            LoaderUtils::resolve_url("/tex.png", "https://cdn.example.com/assets/"),
            "https://cdn.example.com/tex.png"
        );
        // path without a trailing slash after the host
        assert_eq!(
            LoaderUtils::resolve_url("/tex.png", "https://cdn.example.com"),
            "https://cdn.example.com/tex.png"
        );
    }

    #[test]
    fn test_resolve_url_data_and_blob() {
        assert_eq!(
            LoaderUtils::resolve_url("data:image/png;base64,AA==", "models/"),
            "data:image/png;base64,AA=="
        );
        assert_eq!(
            LoaderUtils::resolve_url("blob:https://example.com/uuid", "models/"),
            "blob:https://example.com/uuid"
        );
    }

    #[test]
    fn test_resolve_url_relative() {
        assert_eq!(LoaderUtils::resolve_url("a.bin", "models/"), "models/a.bin");
        assert_eq!(
            LoaderUtils::resolve_url("../a.bin", "models/"),
            "models/../a.bin"
        );
        assert_eq!(LoaderUtils::resolve_url("a.bin", ""), "a.bin");
    }

    // ------------------------------------------------------------------
    // base64 / percent decoding
    // ------------------------------------------------------------------

    #[test]
    fn test_base64_decode_rfc4648() {
        // RFC 4648 §10 test vectors.
        assert_eq!(base64_decode("").unwrap(), Vec::<u8>::new());
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zg").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm8").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYg==").unwrap(), b"foob");
        assert_eq!(base64_decode("Zm9vYmE=").unwrap(), b"fooba");
        assert_eq!(base64_decode("Zm9vYmFy").unwrap(), b"foobar");
    }

    #[test]
    fn test_base64_decode_whitespace() {
        assert_eq!(base64_decode("Zm9v\nYmFy").unwrap(), b"foobar");
        assert_eq!(base64_decode(" Zm9v YmFy ").unwrap(), b"foobar");
    }

    #[test]
    fn test_base64_decode_invalid() {
        assert!(base64_decode("!!!").is_err());
        assert!(base64_decode("A").is_err());
        assert!(matches!(base64_decode("!!!"), Err(LoaderError::Base64(_))));
    }

    #[test]
    fn test_percent_decode() {
        assert_eq!(percent_decode("plain"), "plain");
        assert_eq!(percent_decode("a%20b"), "a b");
        assert_eq!(percent_decode("a%2Fb"), "a/b");
        assert_eq!(percent_decode("%41%42%43"), "ABC");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("%"), "%");
        assert_eq!(
            percent_decode("C:%5Cmodels%5Cduck.gltf"),
            "C:\\models\\duck.gltf"
        );
    }

    // ------------------------------------------------------------------
    // resolve_path
    // ------------------------------------------------------------------

    #[test]
    fn test_resolve_path_relative() {
        #[cfg(windows)]
        {
            let base = Path::new("C:\\models");
            assert_eq!(
                resolve_path(base, "duck.gltf").unwrap(),
                PathBuf::from("C:\\models\\duck.gltf")
            );
            assert_eq!(
                resolve_path(base, "sub/../duck.gltf").unwrap(),
                PathBuf::from("C:\\models\\sub/../duck.gltf")
            );
        }
        #[cfg(not(windows))]
        {
            let base = Path::new("/models");
            assert_eq!(
                resolve_path(base, "duck.gltf").unwrap(),
                PathBuf::from("/models/duck.gltf")
            );
            assert_eq!(
                resolve_path(base, "sub/../duck.gltf").unwrap(),
                PathBuf::from("/models/sub/../duck.gltf")
            );
        }
    }

    #[test]
    fn test_resolve_path_absolute() {
        let base = Path::new("C:\\models");
        #[cfg(windows)]
        {
            assert_eq!(
                resolve_path(base, "D:\\tex.png").unwrap(),
                PathBuf::from("D:\\tex.png")
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(
                resolve_path(base, "/tex.png").unwrap(),
                PathBuf::from("/tex.png")
            );
        }
    }

    #[test]
    fn test_resolve_path_file_scheme() {
        let base = Path::new("C:\\models");
        assert_eq!(
            resolve_path(base, "file:///C:/tex.png").unwrap(),
            PathBuf::from("/C:/tex.png")
        );
        assert_eq!(
            resolve_path(base, "file:C:/tex.png").unwrap(),
            PathBuf::from("C:/tex.png")
        );
    }

    #[test]
    fn test_resolve_path_data_uri() {
        let base = Path::new("C:\\models");
        assert!(matches!(
            resolve_path(base, "data:application/octet-stream;base64,AA=="),
            Err(LoaderError::UnsupportedScheme(_))
        ));
    }

    // ------------------------------------------------------------------
    // read_file
    // ------------------------------------------------------------------

    #[test]
    fn test_read_file_missing() {
        let result = read_file(Path::new("C:\\__three_rs_missing_file__.bin"));
        assert!(matches!(result, Err(LoaderError::Io(_))));
    }

    // ------------------------------------------------------------------
    // Loader trait
    // ------------------------------------------------------------------

    struct TestLoader {
        calls: std::cell::Cell<u32>,
    }

    impl Loader<Vec<u8>> for TestLoader {
        type Error = LoaderError;

        fn new() -> Self {
            Self {
                calls: std::cell::Cell::new(0),
            }
        }

        fn load(&self, url: &str) -> std::result::Result<Vec<u8>, Self::Error> {
            self.calls.set(self.calls.get() + 1);
            Ok(url.as_bytes().to_vec())
        }

        fn load_async(
            &self,
            url: &str,
        ) -> impl Future<Output = std::result::Result<Vec<u8>, Self::Error>> {
            async move { self.load(url) }
        }

        fn parse(&self, data: &[u8]) -> std::result::Result<Vec<u8>, Self::Error> {
            Ok(data.to_vec())
        }
    }

    #[test]
    fn test_loader_trait_parse() {
        let loader = TestLoader::new();
        assert_eq!(loader.parse(b"abc").unwrap(), b"abc");
        assert_eq!(loader.parse(&[]).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn test_loader_trait_load() {
        let loader = TestLoader::new();
        assert_eq!(loader.load("url").unwrap(), b"url");
        assert_eq!(loader.calls.get(), 1);
    }

    #[test]
    fn test_loader_error_display() {
        assert_eq!(
            LoaderError::UnsupportedFeature("KHR_draco_mesh_compression".to_string()).to_string(),
            "unsupported feature: KHR_draco_mesh_compression"
        );
        assert_eq!(
            LoaderError::BufferLength {
                buffer: 0,
                expected: 10,
                actual: 4
            }
            .to_string(),
            "buffer 0: expected 10 bytes but received 4"
        );
        assert_eq!(LoaderError::MissingBlob.to_string(), "missing binary blob");
        assert_eq!(
            LoaderError::ExternalReferenceInSliceImport.to_string(),
            "external reference in slice import"
        );
    }

    #[test]
    fn test_loader_error_io_from() {
        let error: LoaderError = std::io::Error::new(std::io::ErrorKind::NotFound, "nope").into();
        assert!(matches!(error, LoaderError::Io(_)));
    }
}
