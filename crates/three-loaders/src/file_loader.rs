//! Low-level file loader and shared loader infrastructure.
//!
//! This module is the Rust home of:
//!
//! * [`FileLoader`] — a 1:1 port of
//!   [`src/loaders/FileLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/FileLoader.js).
//! * [`LoaderConfig`] — the field set of the abstract `Loader` base class
//!   ([`src/loaders/Loader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/Loader.js)),
//!   composed into every concrete loader.
//! * [`RequestPriority`], [`HttpCacheMode`] and [`ResponseType`] — the enums
//!   attached to those fields.
//!
//! The crate-wide [`LoaderError`], [`LoaderUtils`] and [`Loader`] trait live in
//! [`loader`](crate::loader); this module imports them so every loader shares
//! one error type and one URL-resolution implementation.
//!
//! # Native adaptation
//!
//! Upstream `FileLoader` uses the browser `fetch()` API. A native Rust build
//! has no `fetch`, so this port:
//!
//! * reads **local files** with [`std::fs::read`];
//! * decodes **`data:` URIs** (base64 and percent-encoded payloads);
//! * returns [`LoaderError::UnsupportedFeature`] for `http://`, `https://`,
//!   protocol-relative (`//`) and `blob:` URLs — the caller is expected to
//!   download those and hand the bytes to [`FileLoader::parse`].
//!
//! The response-type machinery (`arraybuffer`, `blob`, `document`, `json`,
//! `""`) is preserved: [`FileLoader::load`] returns the raw bytes
//! (`arraybuffer` / `blob`), [`FileLoader::load_text`] decodes UTF-8 text
//! (`""`), and [`FileLoader::load_json`] parses JSON (`json`). The `document`
//! response type requires a DOM parser and is reported as unsupported.
//!
//! # Caching
//!
//! Like upstream, every successful load is stored in the process-wide
//! [`cache`] under the key `file:<resolved-url>` (only when
//! [`cache::global_enabled`] is `true`).
//!
//! [`cache`]: crate::cache
//! [`LoaderError`]: crate::LoaderError
//! [`LoaderUtils`]: crate::LoaderUtils
//! [`Loader`]: crate::Loader
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde::de::DeserializeOwned;

use crate::cache;
use crate::loader::Loader;
use crate::loader::LoaderError;
use crate::loader::LoaderUtils;
use crate::loader::base64_decode;

/// The request priority hint (upstream `Loader.priority`).
///
/// Browsers may ignore the hint; it is preserved for 1:1 parity and forwarded
/// to every internally-created loader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RequestPriority {
    /// The browser decides (upstream `'auto'`, the default).
    #[default]
    Auto,
    /// High priority.
    High,
    /// Low priority.
    Low,
}

impl RequestPriority {
    /// Returns the upstream string (`"auto"`, `"high"`, `"low"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::High => "high",
            Self::Low => "low",
        }
    }
}

impl fmt::Display for RequestPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RequestPriority {
    type Err = LoaderError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            _ => Err(LoaderError::Parse(format!(
                "unknown request priority '{value}' (expected 'auto', 'high' or 'low')"
            ))),
        }
    }
}

/// The HTTP cache mode passed to `fetch()` (upstream `Loader.cache`).
///
/// This does **not** affect [`cache::Cache`] or loaders that read local files;
/// it is preserved for 1:1 parity with the upstream field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HttpCacheMode {
    /// The browser's default HTTP cache behaviour (the default).
    #[default]
    Default,
    /// Bypass the HTTP cache (`no-store`).
    NoStore,
    /// Download fresh (`reload`).
    Reload,
    /// Revalidate (`no-cache`).
    NoCache,
    /// Use the HTTP cache unconditionally (`force-cache`).
    ForceCache,
}

impl HttpCacheMode {
    /// Returns the upstream string (`"default"`, `"no-store"`, ...).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoStore => "no-store",
            Self::Reload => "reload",
            Self::NoCache => "no-cache",
            Self::ForceCache => "force-cache",
        }
    }
}

impl fmt::Display for HttpCacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HttpCacheMode {
    type Err = LoaderError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "default" => Ok(Self::Default),
            "no-store" => Ok(Self::NoStore),
            "reload" => Ok(Self::Reload),
            "no-cache" => Ok(Self::NoCache),
            "force-cache" => Ok(Self::ForceCache),
            _ => Err(LoaderError::Parse(format!(
                "unknown HTTP cache mode '{value}'"
            ))),
        }
    }
}

/// The expected response type (upstream `FileLoader.responseType`).
///
/// The upstream `''` default is represented by [`ResponseType::Text`]: an
/// empty response type means "decode as text" (or charset-sniffed text when a
/// mime type is set).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResponseType {
    /// `''` — decode as text (the default).
    #[default]
    Text,
    /// `arraybuffer` — raw bytes.
    ArrayBuffer,
    /// `blob` — raw bytes (native builds have no `Blob`).
    Blob,
    /// `document` — requires a DOM parser (unsupported natively).
    Document,
    /// `json` — parse the bytes as JSON.
    Json,
}

impl ResponseType {
    /// Returns the upstream string (`""`, `"arraybuffer"`, ...).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "",
            Self::ArrayBuffer => "arraybuffer",
            Self::Blob => "blob",
            Self::Document => "document",
            Self::Json => "json",
        }
    }
}

impl fmt::Display for ResponseType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResponseType {
    type Err = LoaderError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "" | "text" => Ok(Self::Text),
            "arraybuffer" => Ok(Self::ArrayBuffer),
            "blob" => Ok(Self::Blob),
            "document" => Ok(Self::Document),
            "json" => Ok(Self::Json),
            _ => Err(LoaderError::Parse(format!(
                "unknown response type '{value}' (expected '', 'arraybuffer', 'blob', 'document' or 'json')"
            ))),
        }
    }
}

/// The field set of the abstract `Loader` base class
/// ([`Loader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/Loader.js)),
/// composed into every concrete loader.
///
/// Upstream models this as inheritance (`class TextureLoader extends Loader`);
/// Rust uses composition, so each loader exposes a `pub config: LoaderConfig`
/// and delegates the `set_*` builders to it.
#[derive(Debug, Clone, PartialEq)]
pub struct LoaderConfig {
    /// The `crossOrigin` string used for CORS requests (default `"anonymous"`).
    pub cross_origin: String,
    /// Whether cross-origin requests include credentials (default `false`).
    pub with_credentials: bool,
    /// The base path from which the asset is loaded (default `""`).
    pub path: String,
    /// The base path from which dependent resources are loaded (default `""`).
    pub resource_path: String,
    /// The request headers used for HTTP requests (default empty).
    pub request_header: HashMap<String, String>,
    /// The request priority hint (default [`RequestPriority::Auto`]).
    pub priority: RequestPriority,
    /// The HTTP cache mode (default [`HttpCacheMode::Default`]).
    pub cache: HttpCacheMode,
}

impl Default for LoaderConfig {
    /// Returns the upstream `Loader` constructor defaults.
    fn default() -> Self {
        Self {
            cross_origin: "anonymous".to_string(),
            with_credentials: false,
            path: String::new(),
            resource_path: String::new(),
            request_header: HashMap::new(),
            priority: RequestPriority::default(),
            cache: HttpCacheMode::default(),
        }
    }
}

impl LoaderConfig {
    /// Creates a config with the upstream `Loader` constructor defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the `crossOrigin` string (upstream `Loader.setCrossOrigin`).
    pub fn set_cross_origin(&mut self, cross_origin: impl Into<String>) -> &mut Self {
        self.cross_origin = cross_origin.into();

        self
    }

    /// Sets whether cross-origin requests include credentials
    /// (upstream `Loader.setWithCredentials`).
    pub fn set_with_credentials(&mut self, value: bool) -> &mut Self {
        self.with_credentials = value;

        self
    }

    /// Sets the base path for the asset (upstream `Loader.setPath`).
    pub fn set_path(&mut self, path: impl Into<String>) -> &mut Self {
        self.path = path.into();

        self
    }

    /// Sets the base path for dependent resources (upstream `Loader.setResourcePath`).
    pub fn set_resource_path(&mut self, resource_path: impl Into<String>) -> &mut Self {
        self.resource_path = resource_path.into();

        self
    }

    /// Replaces the request headers (upstream `Loader.setRequestHeader`).
    pub fn set_request_header(&mut self, request_header: HashMap<String, String>) -> &mut Self {
        self.request_header = request_header;

        self
    }

    /// Adds or replaces a single request header.
    pub fn add_request_header(
        &mut self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> &mut Self {
        self.request_header.insert(name.into(), value.into());

        self
    }

    /// Sets the request priority hint (upstream `Loader.setPriority`).
    pub fn set_priority(&mut self, priority: RequestPriority) -> &mut Self {
        self.priority = priority;

        self
    }

    /// Sets the HTTP cache mode (upstream `Loader.setCache`).
    pub fn set_cache(&mut self, cache: HttpCacheMode) -> &mut Self {
        self.cache = cache;

        self
    }
}

/// Generates the delegating `Loader` base-class setters for a loader struct
/// that contains a `pub config: LoaderConfig` field.
///
/// Invoked inside each `impl <Loader> { ... }` block so every concrete loader
/// exposes the same builder surface as upstream `Loader`.
macro_rules! impl_loader_config_setters {
    () => {
        /// Sets the `crossOrigin` string used for CORS requests.
        ///
        /// Upstream `Loader.setCrossOrigin(crossOrigin)`.
        pub fn set_cross_origin(&mut self, cross_origin: impl Into<String>) -> &mut Self {
            self.config.set_cross_origin(cross_origin);

            self
        }

        /// Sets whether cross-origin requests include credentials.
        ///
        /// Upstream `Loader.setWithCredentials(value)`.
        pub fn set_with_credentials(&mut self, value: bool) -> &mut Self {
            self.config.set_with_credentials(value);

            self
        }

        /// Sets the base path for the asset.
        ///
        /// Upstream `Loader.setPath(path)`.
        pub fn set_path(&mut self, path: impl Into<String>) -> &mut Self {
            self.config.set_path(path);

            self
        }

        /// Sets the base path for dependent resources like textures.
        ///
        /// Upstream `Loader.setResourcePath(resourcePath)`.
        pub fn set_resource_path(&mut self, resource_path: impl Into<String>) -> &mut Self {
            self.config.set_resource_path(resource_path);

            self
        }

        /// Replaces the request headers.
        ///
        /// Upstream `Loader.setRequestHeader(requestHeader)`.
        pub fn set_request_header(
            &mut self,
            request_header: std::collections::HashMap<String, String>,
        ) -> &mut Self {
            self.config.set_request_header(request_header);

            self
        }

        /// Sets the request priority hint.
        ///
        /// Upstream `Loader.setPriority(value)`.
        pub fn set_priority(&mut self, priority: crate::RequestPriority) -> &mut Self {
            self.config.set_priority(priority);

            self
        }

        /// Sets the HTTP cache mode.
        ///
        /// Upstream `Loader.setCache(value)`.
        pub fn set_cache(&mut self, cache: crate::HttpCacheMode) -> &mut Self {
            self.config.set_cache(cache);

            self
        }
    };
}

pub(crate) use impl_loader_config_setters;

/// A low-level loader for raw files, ported 1:1 from
/// [`FileLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/FileLoader.js).
///
/// ```rust
/// use three_loaders::FileLoader;
///
/// let loader = FileLoader::new();
/// assert_eq!(loader.response_type, three_loaders::ResponseType::Text);
/// assert_eq!(loader.mime_type, "");
/// ```
///
/// See the [module documentation](self) for the native adaptation of
/// `fetch()`.
#[derive(Debug, Clone, PartialEq)]
pub struct FileLoader {
    /// Base loader configuration (path, cross-origin, headers, ...).
    pub config: LoaderConfig,
    /// The expected mime type (upstream `FileLoader.mimeType`, default `""`).
    pub mime_type: String,
    /// The expected response type (upstream `FileLoader.responseType`, default `""`).
    pub response_type: ResponseType,
    /// Abort flag (upstream `_abortController`). A synchronous loader has no
    /// in-flight request, so `abort()` marks the loader so the *next* load
    /// fails with [`LoaderError::UnsupportedFeature`].
    aborted: Cell<bool>,
}

impl Default for FileLoader {
    /// Returns [`FileLoader::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl FileLoader {
    /// Creates a file loader with the upstream defaults: empty `path`,
    /// empty `mime_type`, [`ResponseType::Text`], enabled caching flag.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: LoaderConfig::new(),
            mime_type: String::new(),
            response_type: ResponseType::default(),
            aborted: Cell::new(false),
        }
    }

    /// Returns `true` when the loader has been aborted and the next load will
    /// fail with [`LoaderError::UnsupportedFeature`].
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.aborted.get()
    }

    /// Loads `url` and returns the raw response bytes.
    ///
    /// This is the native equivalent of `responseType: 'arraybuffer'` (and
    /// `'blob'`, which is also a byte buffer). The URL is resolved with
    /// [`LoaderConfig::path`] + [`LoaderUtils::resolve_url`], then served from
    /// the process-wide [`cache`] when caching is enabled, then read from
    /// the local filesystem or decoded from a `data:` URI.
    ///
    /// # Errors
    ///
    /// * [`LoaderError::UnsupportedFeature`] — [`FileLoader::abort`] was
    ///   called, or the URL is a network URL.
    /// * [`LoaderError::InvalidData`] — a malformed `data:` URI.
    /// * [`LoaderError::Base64`] — invalid base64 in a `data:` URI.
    /// * [`LoaderError::Io`] — the file does not exist or cannot be read.
    pub fn load(&self, url: &str) -> Result<Vec<u8>, LoaderError> {
        if self.aborted.get() {
            self.aborted.set(false);

            return Err(LoaderError::UnsupportedFeature(format!(
                "load aborted: {url}"
            )));
        }

        let resolved = self.resolve_url(url);

        let cache_key = format!("file:{resolved}");

        if let Some(cached) = cache::global_get(&cache_key) {
            return Ok(cached);
        }

        let data = read_url_bytes(&resolved)?;

        cache::global_add(&cache_key, data.clone());

        Ok(data)
    }

    /// Async wrapper around [`FileLoader::load`].
    ///
    /// The read is performed eagerly and the result is wrapped in
    /// [`std::future::ready`]: this crate has no async runtime dependency, so
    /// the future is immediately ready. The signature still matches the
    /// contract's `Loader::load_async` shape.
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<Vec<u8>, LoaderError>> {
        std::future::ready(self.load(url))
    }

    /// Loads `url` and decodes the bytes as UTF-8 text.
    ///
    /// This is the native equivalent of the upstream `''` response type.
    /// When [`FileLoader::mime_type`] carries a `charset=...` label the label
    /// is honoured for `utf-8` / `utf8` / `ascii`; every other charset falls
    /// back to UTF-8 (no `encoding_rs` dependency).
    pub fn load_text(&self, url: &str) -> Result<String, LoaderError> {
        let data = self.load(url)?;

        self.parse_text(&data)
    }

    /// Loads `url` and parses the bytes as JSON.
    ///
    /// This is the native equivalent of the upstream `json` response type.
    pub fn load_json<T>(&self, url: &str) -> Result<T, LoaderError>
    where
        T: DeserializeOwned,
    {
        let data = self.load(url)?;

        self.parse_json(&data)
    }

    /// Parses already-loaded bytes as raw bytes (identity).
    ///
    /// This is the native equivalent of the `arraybuffer` / `blob` response
    /// types and is what a caller should use after downloading a network URL
    /// themselves.
    pub fn parse(&self, data: &[u8]) -> Result<Vec<u8>, LoaderError> {
        Ok(data.to_vec())
    }

    /// Parses already-loaded bytes as UTF-8 text.
    ///
    /// See [`FileLoader::load_text`] for the charset rules.
    pub fn parse_text(&self, data: &[u8]) -> Result<String, LoaderError> {
        let charset = mime_charset(&self.mime_type);

        if let Some(label) = charset {
            if !matches!(label.as_str(), "utf-8" | "utf8" | "ascii") {
                log::debug!(
                    "FileLoader: charset '{label}' is not supported natively; decoding as UTF-8"
                );
            }
        }

        String::from_utf8(data.to_vec())
            .map_err(|error| LoaderError::Parse(format!("invalid UTF-8: {error}")))
    }

    /// Parses already-loaded bytes as JSON.
    pub fn parse_json<T>(&self, data: &[u8]) -> Result<T, LoaderError>
    where
        T: DeserializeOwned,
    {
        serde_json::from_slice(data).map_err(LoaderError::Json)
    }

    /// Parses already-loaded bytes as a DOM `Document`.
    ///
    /// # Errors
    ///
    /// Always returns [`LoaderError::UnsupportedFeature`]: a native build has
    /// no `DOMParser`.
    pub fn parse_document(&self, _data: &[u8]) -> Result<String, LoaderError> {
        Err(LoaderError::UnsupportedFeature(
            "the 'document' response type requires a DOM parser".to_string(),
        ))
    }

    /// Sets the expected response type (upstream `FileLoader.setResponseType`).
    pub fn set_response_type(&mut self, value: ResponseType) -> &mut Self {
        self.response_type = value;

        self
    }

    /// Sets the expected mime type (upstream `FileLoader.setMimeType`).
    pub fn set_mime_type(&mut self, value: impl Into<String>) -> &mut Self {
        self.mime_type = value.into();

        self
    }

    /// Aborts the loader (upstream `FileLoader.abort`).
    ///
    /// A synchronous loader has no in-flight request, so this marks the loader
    /// so that the next [`FileLoader::load`] fails with
    /// [`LoaderError::UnsupportedFeature`] (and clears the flag, like
    /// upstream's fresh `AbortController`).
    pub fn abort(&mut self) -> &mut Self {
        self.aborted.set(true);

        self
    }

    /// Resolves `url` against [`LoaderConfig::path`] and
    /// [`LoaderUtils::resolve_url`].
    fn resolve_url(&self, url: &str) -> String {
        let mut resolved = url.to_string();

        if !self.config.path.is_empty() {
            resolved = format!("{}{}", self.config.path, resolved);
        }

        // Upstream `this.manager.resolveURL(url)`: the default loading manager
        // has an empty path and no URL modifier, so this is a no-op for
        // relative URLs and a pass-through for absolute / data / blob URLs.
        LoaderUtils::resolve_url(&resolved, "")
    }

    impl_loader_config_setters!();
}

impl Loader<Vec<u8>> for FileLoader {
    /// The crate-wide error type.
    type Error = LoaderError;

    /// Constructs a new loader (upstream `Loader` constructor).
    fn new() -> Self {
        Self::new()
    }

    /// Loads and parses the asset at `url` (delegates to [`FileLoader::load`]).
    fn load(&self, url: &str) -> Result<Vec<u8>, LoaderError> {
        FileLoader::load(self, url)
    }

    /// Asynchronous version of [`FileLoader::load`].
    fn load_async(&self, url: &str) -> impl Future<Output = Result<Vec<u8>, LoaderError>> {
        FileLoader::load_async(self, url)
    }

    /// Parses an already-loaded byte buffer (delegates to [`FileLoader::parse`]).
    fn parse(&self, data: &[u8]) -> Result<Vec<u8>, LoaderError> {
        FileLoader::parse(self, data)
    }
}

/// Reads `url` into bytes: local file, `data:` URI, or an unsupported network
/// URL.
pub(crate) fn read_url_bytes(url: &str) -> Result<Vec<u8>, LoaderError> {
    if is_data_uri(url) {
        return decode_data_uri(url);
    }

    if is_network_url(url) {
        return Err(LoaderError::UnsupportedFeature(format!(
            "network fetching is not available in native builds: {url}"
        )));
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(std::fs::read(url)?)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = url;
        Err(LoaderError::UnsupportedFeature(
            "filesystem is unavailable on wasm32; use the byte-slice parse API".to_string(),
        ))
    }
}

/// Returns `true` when `url` must be fetched over the network (or is a blob
/// URL), and therefore cannot be read natively.
fn is_network_url(url: &str) -> bool {
    let bytes = url.as_bytes();

    let http = bytes.len() >= 7
        && (bytes[..7].eq_ignore_ascii_case(b"http://")
            || (bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://")));

    let blob = bytes.len() >= 5 && bytes[..5].eq_ignore_ascii_case(b"blob:");

    http || url.starts_with("//") || blob
}

/// Returns `true` when `url` is a data URI, matching `/^data:.*,.*$/i`.
fn is_data_uri(url: &str) -> bool {
    let bytes = url.as_bytes();

    bytes.len() >= 5 && bytes[..5].eq_ignore_ascii_case(b"data:") && bytes[5..].contains(&b',')
}

/// Decodes a `data:` URI into its raw payload bytes.
///
/// Supports both `;base64` payloads and percent-encoded payloads. The mediatype
/// is ignored (the caller decides how to interpret the bytes).
fn decode_data_uri(url: &str) -> Result<Vec<u8>, LoaderError> {
    let Some(comma) = url.find(',') else {
        return Err(LoaderError::InvalidData(format!(
            "data URI without a comma separator: {url}"
        )));
    };

    if comma < 5 {
        return Err(LoaderError::InvalidData(format!(
            "malformed data URI: {url}"
        )));
    }

    let metadata = &url[5..comma];

    let payload = &url[comma + 1..];

    if metadata.to_ascii_lowercase().ends_with(";base64") {
        base64_decode(payload)
    } else {
        Ok(percent_decode_bytes(payload))
    }
}

/// Decodes a percent-encoded string (`%XX` sequences) into raw bytes.
///
/// Invalid escapes are preserved verbatim, matching browser behaviour. Unlike
/// [`crate::loader::percent_decode`] (which returns a lossy `String`), this
/// keeps binary payloads intact.
fn percent_decode_bytes(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();

    let mut output = Vec::with_capacity(bytes.len());

    let mut index = 0;

    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let (Some(high), Some(low)) =
                (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
            {
                output.push((high << 4) | low);

                index += 3;

                continue;
            }
        }

        output.push(bytes[index]);

        index += 1;
    }

    output
}

/// Returns the value of a single hexadecimal digit.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Extracts the `charset=...` label from a mime type, matching the upstream
/// `/charset="?([^;"\s]*)"?/i` regex.
fn mime_charset(mime_type: &str) -> Option<String> {
    let lower = mime_type.to_ascii_lowercase();

    let start = lower.find("charset=")? + "charset=".len();

    let rest = &lower[start..];

    // The upstream regex `/charset="?([^;"\s]*)"?/i` optionally consumes one
    // opening quote before the captured label.
    let rest = rest.strip_prefix('"').unwrap_or(rest);

    let end = rest
        .find(|character: char| character == ';' || character == '"' || character.is_whitespace())
        .unwrap_or(rest.len());

    let label = &rest[..end];

    if label.is_empty() {
        None
    } else {
        Some(label.to_string())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use cache::test_utils::GLOBAL_TEST_LOCK;

    use super::*;

    /// Monotonic counter for unique temporary file names.
    static NEXT_TEMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn lock_global_test() -> std::sync::MutexGuard<'static, ()> {
        GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates a uniquely-named temporary file with `contents`.
    fn temp_file(extension: &str, contents: &[u8]) -> std::path::PathBuf {
        let unique = NEXT_TEMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let mut path = std::env::temp_dir();

        path.push(format!(
            "three-loaders-file-loader-{}-{unique}.{extension}",
            std::process::id()
        ));

        let mut file = std::fs::File::create(&path).unwrap_or_else(|error| {
            panic!(
                "failed to create temporary file {}: {error}",
                path.display()
            )
        });

        file.write_all(contents)
            .unwrap_or_else(|error| panic!("failed to write temporary file: {error}"));

        path
    }

    // ------------------------------------------------------------------
    // Enums
    // ------------------------------------------------------------------

    #[test]
    fn request_priority_round_trip() {
        assert_eq!(RequestPriority::default(), RequestPriority::Auto);

        assert_eq!(RequestPriority::Auto.as_str(), "auto");

        assert_eq!(RequestPriority::High.as_str(), "high");

        assert_eq!(RequestPriority::Low.as_str(), "low");

        assert_eq!(
            "auto".parse::<RequestPriority>().unwrap(),
            RequestPriority::Auto
        );

        assert_eq!(
            "high".parse::<RequestPriority>().unwrap(),
            RequestPriority::High
        );

        assert_eq!(
            "low".parse::<RequestPriority>().unwrap(),
            RequestPriority::Low
        );

        assert!("bogus".parse::<RequestPriority>().is_err());

        assert_eq!(RequestPriority::High.to_string(), "high");
    }

    #[test]
    fn http_cache_mode_round_trip() {
        assert_eq!(HttpCacheMode::default(), HttpCacheMode::Default);

        for (mode, text) in [
            (HttpCacheMode::Default, "default"),
            (HttpCacheMode::NoStore, "no-store"),
            (HttpCacheMode::Reload, "reload"),
            (HttpCacheMode::NoCache, "no-cache"),
            (HttpCacheMode::ForceCache, "force-cache"),
        ] {
            assert_eq!(mode.as_str(), text);

            assert_eq!(text.parse::<HttpCacheMode>().unwrap(), mode);

            assert_eq!(mode.to_string(), text);
        }

        assert!("bogus".parse::<HttpCacheMode>().is_err());
    }

    #[test]
    fn response_type_round_trip() {
        assert_eq!(ResponseType::default(), ResponseType::Text);

        assert_eq!(ResponseType::Text.as_str(), "");

        assert_eq!(ResponseType::ArrayBuffer.as_str(), "arraybuffer");

        assert_eq!(ResponseType::Blob.as_str(), "blob");

        assert_eq!(ResponseType::Document.as_str(), "document");

        assert_eq!(ResponseType::Json.as_str(), "json");

        assert_eq!("".parse::<ResponseType>().unwrap(), ResponseType::Text);

        assert_eq!(
            "arraybuffer".parse::<ResponseType>().unwrap(),
            ResponseType::ArrayBuffer
        );

        assert_eq!("blob".parse::<ResponseType>().unwrap(), ResponseType::Blob);

        assert_eq!(
            "document".parse::<ResponseType>().unwrap(),
            ResponseType::Document
        );

        assert_eq!("json".parse::<ResponseType>().unwrap(), ResponseType::Json);

        assert!("bogus".parse::<ResponseType>().is_err());

        assert_eq!(ResponseType::Json.to_string(), "json");
    }

    // ------------------------------------------------------------------
    // LoaderConfig
    // ------------------------------------------------------------------

    #[test]
    fn loader_config_defaults() {
        let config = LoaderConfig::new();

        assert_eq!(config.cross_origin, "anonymous");

        assert!(!config.with_credentials);

        assert_eq!(config.path, "");

        assert_eq!(config.resource_path, "");

        assert!(config.request_header.is_empty());

        assert_eq!(config.priority, RequestPriority::Auto);

        assert_eq!(config.cache, HttpCacheMode::Default);

        assert_eq!(config, LoaderConfig::default());
    }

    #[test]
    fn loader_config_setters_chain() {
        let mut config = LoaderConfig::new();

        let mut headers = HashMap::new();

        headers.insert("Authorization".to_string(), "Bearer x".to_string());

        let returned = config
            .set_cross_origin("use-credentials")
            .set_with_credentials(true)
            .set_path("assets/")
            .set_resource_path("textures/")
            .set_request_header(headers)
            .add_request_header("X-Test", "1")
            .set_priority(RequestPriority::High)
            .set_cache(HttpCacheMode::NoStore);

        assert!(std::ptr::eq(returned, &raw const config));

        assert_eq!(config.cross_origin, "use-credentials");

        assert!(config.with_credentials);

        assert_eq!(config.path, "assets/");

        assert_eq!(config.resource_path, "textures/");

        assert_eq!(
            config
                .request_header
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer x")
        );

        assert_eq!(
            config.request_header.get("X-Test").map(String::as_str),
            Some("1")
        );

        assert_eq!(config.request_header.len(), 2);

        assert_eq!(config.priority, RequestPriority::High);

        assert_eq!(config.cache, HttpCacheMode::NoStore);
    }

    // ------------------------------------------------------------------
    // FileLoader construction / setters
    // ------------------------------------------------------------------

    #[test]
    fn file_loader_new_defaults() {
        let loader = FileLoader::new();

        assert_eq!(loader.config, LoaderConfig::default());

        assert_eq!(loader.mime_type, "");

        assert_eq!(loader.response_type, ResponseType::Text);

        assert!(!loader.is_aborted());

        assert_eq!(loader, FileLoader::default());
    }

    #[test]
    fn file_loader_setters_chain() {
        let mut loader = FileLoader::new();

        let returned = loader
            .set_response_type(ResponseType::Json)
            .set_mime_type("application/json")
            .set_path("assets/")
            .set_cross_origin("use-credentials");

        assert!(std::ptr::eq(returned, &raw const loader));

        assert_eq!(loader.response_type, ResponseType::Json);

        assert_eq!(loader.mime_type, "application/json");

        assert_eq!(loader.config.path, "assets/");

        assert_eq!(loader.config.cross_origin, "use-credentials");
    }

    #[test]
    fn file_loader_abort_marks_next_load() {
        let mut loader = FileLoader::new();

        loader.abort();

        assert!(loader.is_aborted());

        assert!(matches!(
            loader.load("http://example.com/x"),
            Err(LoaderError::UnsupportedFeature(_))
        ));

        // The flag is consumed, like upstream's fresh AbortController.
        assert!(!loader.is_aborted());
    }

    #[test]
    fn file_loader_implements_loader_trait() {
        fn assert_loader<T: Loader<Vec<u8>>>() {}

        assert_loader::<FileLoader>();

        let loader = FileLoader::new();

        assert_eq!(loader.parse(b"abc").unwrap(), b"abc");

        assert_eq!(<FileLoader as Loader<Vec<u8>>>::new(), FileLoader::new());
    }

    // ------------------------------------------------------------------
    // FileLoader loading
    // ------------------------------------------------------------------

    #[test]
    fn file_loader_load_array_buffer() {
        let path = temp_file("bin", &[0u8, 1, 2, 255]);

        let loader = FileLoader::new();

        let data = loader.load(path.to_str().unwrap_or_default());

        std::fs::remove_file(&path).ok();

        assert_eq!(data.unwrap(), vec![0u8, 1, 2, 255]);
    }

    #[test]
    fn file_loader_load_text_and_json() {
        let path = temp_file("json", br#"{"name":"triangle","vertices":3}"#);

        let loader = FileLoader::new();

        let url = path.to_str().unwrap_or_default();

        let text = loader.load_text(url).unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("load_text failed: {error}")
        });

        assert_eq!(text, r#"{"name":"triangle","vertices":3}"#);

        #[derive(serde::Deserialize, PartialEq, Debug)]
        struct Payload {
            name: String,
            vertices: u32,
        }

        let payload: Payload = loader.load_json(url).unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("load_json failed: {error}")
        });

        std::fs::remove_file(&path).ok();

        assert_eq!(
            payload,
            Payload {
                name: "triangle".to_string(),
                vertices: 3
            }
        );
    }

    #[test]
    fn file_loader_parse_helpers() {
        let loader = FileLoader::new();

        assert_eq!(loader.parse(&[1, 2, 3]).unwrap(), vec![1, 2, 3]);

        assert_eq!(loader.parse_text(b"hello").unwrap(), "hello");

        assert!(loader.parse_text(&[0xFF, 0xFE]).is_err());

        #[derive(serde::Deserialize, PartialEq, Debug)]
        struct Payload {
            value: u32,
        }

        let payload: Payload = loader.parse_json(br#"{"value":7}"#).unwrap();

        assert_eq!(payload, Payload { value: 7 });

        assert!(loader.parse_json::<Payload>(b"not json").is_err());

        assert!(matches!(
            loader.parse_document(b"<html></html>"),
            Err(LoaderError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn file_loader_missing_file_is_io_error() {
        let loader = FileLoader::new();

        let error = loader
            .load(r"C:\definitely\does\not\exist\three-rs-test.bin")
            .unwrap_err();

        assert!(
            matches!(error, LoaderError::Io(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn file_loader_network_url_is_unsupported() {
        let loader = FileLoader::new();

        for url in [
            "http://example.com/a.bin",
            "https://example.com/a.bin",
            "//example.com/a.bin",
            "blob:http://example.com/uuid",
        ] {
            let error = loader.load(url).unwrap_err();

            assert!(
                matches!(error, LoaderError::UnsupportedFeature(_)),
                "unexpected error for {url}: {error:?}"
            );
        }
    }

    #[test]
    fn file_loader_path_prefix() {
        let path = temp_file("txt", b"contents");

        let directory = path
            .parent()
            .unwrap_or(std::path::Path::new(""))
            .to_str()
            .unwrap_or_default()
            .to_string();

        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_str()
            .unwrap_or_default()
            .to_string();

        let mut loader = FileLoader::new();

        // `resolve_url` appends the path verbatim, so add the separator.
        loader.set_path(format!("{directory}/"));

        let data = loader.load(&file_name);

        std::fs::remove_file(&path).ok();

        assert_eq!(data.unwrap(), b"contents");
    }

    #[test]
    fn file_loader_data_uri_percent_encoded() {
        let loader = FileLoader::new();

        let data = loader.load("data:text/plain,hello%20world%21").unwrap();

        assert_eq!(data, b"hello world!");
    }

    #[test]
    fn file_loader_data_uri_base64() {
        let loader = FileLoader::new();

        // base64("hello") == "aGVsbG8="
        let data = loader
            .load("data:application/octet-stream;base64,aGVsbG8=")
            .unwrap();

        assert_eq!(data, b"hello");

        // Unpadded base64 is accepted.
        let data = loader
            .load("data:application/octet-stream;base64,aGVsbG8")
            .unwrap();

        assert_eq!(data, b"hello");

        // Whitespace is ignored.
        let data = loader
            .load("data:application/octet-stream;base64,aGVs bG8=")
            .unwrap();

        assert_eq!(data, b"hello");
    }

    #[test]
    fn file_loader_data_uri_invalid() {
        let loader = FileLoader::new();

        // A `data:` URI without a comma is not a data URI (upstream
        // `/^data:.*,.*$/`), so it is treated as a relative file path.
        assert!(matches!(
            loader.load("data:no-comma"),
            Err(LoaderError::Io(_))
        ));

        // The decoder itself rejects a missing comma and invalid base64.
        assert!(matches!(
            decode_data_uri("data:no-comma"),
            Err(LoaderError::InvalidData(_))
        ));

        assert!(matches!(
            loader.load("data:application/octet-stream;base64,!!!"),
            Err(LoaderError::Base64(_))
        ));
    }

    #[test]
    fn file_loader_cache_round_trip() {
        let _guard = lock_global_test();

        let path = temp_file("cache", b"cached-bytes");

        let url = path.to_str().unwrap_or_default().to_string();

        cache::set_global_enabled(true);

        cache::global_clear();

        let loader = FileLoader::new();

        let first = loader.load(&url).unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("first load failed: {error}")
        });

        assert_eq!(first, b"cached-bytes");

        // Other tests load files concurrently; assert on *our* key, not the
        // global entry count.
        assert!(cache::global_get(&format!("file:{url}")).is_some());

        // Remove the file: the second load must come from the cache.
        std::fs::remove_file(&path).ok();

        let second = loader.load(&url).unwrap_or_else(|error| {
            cache::set_global_enabled(false);

            panic!("cached load failed: {error}")
        });

        assert_eq!(second, b"cached-bytes");

        cache::set_global_enabled(false);

        cache::global_clear();
    }

    #[test]
    fn file_loader_cache_disabled_by_default() {
        let _guard = lock_global_test();

        cache::set_global_enabled(false);

        cache::global_clear();

        let path = temp_file("nocache", b"x");

        let url = path.to_str().unwrap_or_default().to_string();

        let loader = FileLoader::new();

        assert_eq!(loader.load(&url).unwrap(), b"x");

        assert_eq!(cache::global_get(&format!("file:{url}")), None);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn file_loader_load_async_is_ready() {
        let path = temp_file("async", b"async-bytes");

        let loader = FileLoader::new();

        let url = path.to_str().unwrap_or_default().to_string();

        let future = loader.load_async(&url);

        let data = block_on(future);

        std::fs::remove_file(&path).ok();

        assert_eq!(data.unwrap(), b"async-bytes");
    }

    /// Minimal `block_on` for immediately-ready futures (no runtime dependency).
    fn block_on<F: Future>(future: F) -> F::Output {
        use std::task::Context;
        use std::task::Poll;

        let waker = std::task::Waker::noop();

        let mut context = Context::from_waker(waker);

        let mut future = std::pin::pin!(future);

        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    #[test]
    fn percent_decode_cases() {
        assert_eq!(percent_decode_bytes("hello"), b"hello");

        assert_eq!(percent_decode_bytes("hello%20world"), b"hello world");

        assert_eq!(percent_decode_bytes("%41%42%43"), b"ABC");

        assert_eq!(percent_decode_bytes("%ff%00"), vec![0xFF, 0]);

        // Invalid escapes are preserved verbatim.
        assert_eq!(percent_decode_bytes("100%"), b"100%");

        assert_eq!(percent_decode_bytes("%zz"), b"%zz");

        assert_eq!(percent_decode_bytes("a%2"), b"a%2");

        assert_eq!(percent_decode_bytes(""), b"");
    }

    #[test]
    fn mime_charset_cases() {
        assert_eq!(
            mime_charset("text/plain; charset=utf-8"),
            Some("utf-8".to_string())
        );

        assert_eq!(
            mime_charset("text/plain;charset=\"utf-8\""),
            Some("utf-8".to_string())
        );

        assert_eq!(
            mime_charset("text/plain; charset=UTF-8;"),
            Some("utf-8".to_string())
        );

        assert_eq!(mime_charset("text/plain"), None);

        assert_eq!(mime_charset("text/plain; charset="), None);

        assert_eq!(
            mime_charset("text/plain; charset=utf-8; foo=bar"),
            Some("utf-8".to_string())
        );
    }

    #[test]
    fn loader_error_is_send_sync_static() {
        fn assert_send_sync_static<T: Send + Sync + 'static>() {}

        assert_send_sync_static::<LoaderError>();
    }
}
