//! Image loader — a 1:1 Rust port of Three.js r188's
//! [`ImageLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/ImageLoader.js).
//!
//! # Purpose
//!
//! Upstream `ImageLoader` loads an image through the browser's `HTMLImageElement`
//! API and hands back the element (asynchronously). A native Rust build has no
//! DOM, so this port:
//!
//! * resolves the URL with [`LoaderConfig::path`] + [`LoaderUtils::resolve_url`];
//! * serves the bytes from the process-wide [`cache`] under `image:<url>`
//!   (when caching is enabled);
//! * reads local files / decodes `data:` URIs (see [`FileLoader`]);
//! * decodes the bytes eagerly with [`image::load_from_memory`] into a
//!   [`three_materials::Image`] (a [`image::DynamicImage`]).
//!
//! The decoded image is exactly what [`TextureLoader`] stores in
//! [`TextureData::Image`], so the two loaders compose:
//!
//! ```rust
//! use three_loaders::{ImageLoader, TextureLoader};
//!
//! let image = ImageLoader::new();
//! let texture = TextureLoader::new();
//! assert_eq!(image.config.path, "");
//! assert_eq!(texture.config.path, "");
//! ```
//!
//! # Caching
//!
//! Upstream caches the `HTMLImageElement` itself and deduplicates in-flight
//! requests with a `WeakMap`. This port caches the raw response bytes (the
//! frozen contract's `HashMap<Url, Vec<u8>>`) and decodes on every load; the
//! `image:<url>` cache key is preserved.
//!
//! [`cache`]: crate::cache
//! [`FileLoader`]: crate::FileLoader
//! [`TextureLoader`]: crate::TextureLoader
//! [`TextureData::Image`]: three_materials::TextureData::Image

use std::future::Future;

use three_materials::Image;

use crate::cache;
use crate::file_loader::LoaderConfig;
use crate::file_loader::read_url_bytes;
use crate::impl_loader_config_setters;
use crate::loader::Loader;
use crate::loader::LoaderError;
use crate::loader::LoaderUtils;

/// A loader for images, ported 1:1 from
/// [`ImageLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/ImageLoader.js).
///
/// ```rust
/// use three_loaders::ImageLoader;
///
/// let loader = ImageLoader::new();
/// assert_eq!(loader.config.cross_origin, "anonymous");
/// ```
///
/// See the [module documentation](self) for the native adaptation.
#[derive(Debug, Clone, PartialEq)]

pub struct ImageLoader {
    /// Base loader configuration (path, cross-origin, headers, ...).
    pub config: LoaderConfig,
}

impl Default for ImageLoader {
    /// Returns [`ImageLoader::new`].

    fn default() -> Self {

        Self::new()
    }
}

impl ImageLoader {
    /// Creates an image loader with the upstream `Loader` defaults.
    #[must_use]

    pub fn new() -> Self {

        Self {
            config: LoaderConfig::new(),
        }
    }

    /// Loads `url` and decodes it into an [`Image`].
    ///
    /// The URL is resolved with [`LoaderConfig::path`] +
    /// [`LoaderUtils::resolve_url`], then served from the process-wide
    /// [`cache`] under `image:<url>` when caching is enabled, then read from
    /// the local filesystem or decoded from a `data:` URI.
    ///
    /// # Errors
    ///
    /// * [`LoaderError::UnsupportedFeature`] — the URL is a network URL.
    /// * [`LoaderError::InvalidData`] — a malformed `data:` URI.
    /// * [`LoaderError::Base64`] — invalid base64 in a `data:` URI.
    /// * [`LoaderError::Io`] — the file does not exist or cannot be read.
    /// * [`LoaderError::Image`] — the bytes are not a decodable image.

    pub fn load(&self, url: &str) -> Result<Image, LoaderError> {

        let resolved = self.resolve_url(url);

        let cache_key = format!("image:{resolved}");

        if let Some(cached) = cache::global_get(&cache_key) {

            return decode_image(&cached);
        }

        let data = read_url_bytes(&resolved)?;

        cache::global_add(&cache_key, data.clone());

        decode_image(&data)
    }

    /// Async wrapper around [`ImageLoader::load`].
    ///
    /// The read + decode is performed eagerly and the result is wrapped in
    /// [`std::future::ready`]; the signature matches the contract's
    /// `Loader::load_async` shape.

    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<Image, LoaderError>> {

        std::future::ready(self.load(url))
    }

    /// Decodes already-loaded bytes into an [`Image`].
    ///
    /// This is the native equivalent of upstream's `parse` (the browser
    /// decodes the `img.src` bytes).

    pub fn parse(&self, data: &[u8]) -> Result<Image, LoaderError> {

        decode_image(data)
    }

    /// Resolves `url` against [`LoaderConfig::path`] and
    /// [`LoaderUtils::resolve_url`].

    fn resolve_url(&self, url: &str) -> String {

        let mut resolved = url.to_string();

        if !self.config.path.is_empty() {

            resolved = format!("{}{}", self.config.path, resolved);
        }

        LoaderUtils::resolve_url(&resolved, "")
    }

    impl_loader_config_setters!();
}

impl Loader<Image> for ImageLoader {
    /// The crate-wide error type.

    type Error = LoaderError;

    /// Constructs a new loader (upstream `Loader` constructor).

    fn new() -> Self {

        Self::new()
    }

    /// Loads and decodes the image at `url` (delegates to [`ImageLoader::load`]).

    fn load(&self, url: &str) -> Result<Image, LoaderError> {

        ImageLoader::load(self, url)
    }

    /// Asynchronous version of [`ImageLoader::load`].

    fn load_async(&self, url: &str) -> impl Future<Output = Result<Image, LoaderError>> {

        ImageLoader::load_async(self, url)
    }

    /// Decodes an already-loaded byte buffer (delegates to [`ImageLoader::parse`]).

    fn parse(&self, data: &[u8]) -> Result<Image, LoaderError> {

        ImageLoader::parse(self, data)
    }
}

/// Decodes image bytes with the `image` crate.

fn decode_image(data: &[u8]) -> Result<Image, LoaderError> {

    image::load_from_memory(data).map_err(LoaderError::Image)
}

#[cfg(test)]

mod tests {

    use std::io::Write;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use image::GenericImageView;

    use super::*;
    use crate::cache::test_utils::GLOBAL_TEST_LOCK;

    /// Monotonic counter for unique temporary file names.

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn lock_global_test() -> std::sync::MutexGuard<'static, ()> {

        GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates a uniquely-named temporary file with `contents`.

    fn temp_file(extension: &str, contents: &[u8]) -> std::path::PathBuf {

        let unique = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);

        let mut path = std::env::temp_dir();

        path.push(format!(
            "three-loaders-image-loader-{}-{unique}.{extension}",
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

    /// Encodes a 4x4 RGBA PNG into bytes.

    fn png_bytes() -> Vec<u8> {

        let mut buffer = Vec::new();

        let image = image::RgbaImage::from_fn(4, 4, |x, y| {

            image::Rgba([(x * 32) as u8, (y * 32) as u8, 128, 255])
        });

        image
            .write_to(
                &mut std::io::Cursor::new(&mut buffer),
                image::ImageFormat::Png,
            )
            .unwrap_or_else(|error| panic!("failed to encode PNG: {error}"));

        buffer
    }

    #[test]

    fn image_loader_new_defaults() {

        let loader = ImageLoader::new();

        assert_eq!(loader.config, LoaderConfig::default());

        assert_eq!(loader, ImageLoader::default());
    }

    #[test]

    fn image_loader_set_path() {

        let mut loader = ImageLoader::new();

        let returned = loader
            .set_path("textures/")
            .set_resource_path("maps/")
            .set_cross_origin("use-credentials")
            .set_priority(crate::RequestPriority::High);

        assert!(std::ptr::eq(returned, &raw const loader));

        assert_eq!(loader.config.path, "textures/");

        assert_eq!(loader.config.resource_path, "maps/");

        assert_eq!(loader.config.cross_origin, "use-credentials");

        assert_eq!(loader.config.priority, crate::RequestPriority::High);
    }

    #[test]

    fn image_loader_parse_png() {

        let loader = ImageLoader::new();

        let bytes = png_bytes();

        let image = loader
            .parse(&bytes)
            .unwrap_or_else(|error| panic!("PNG decode failed: {error}"));

        assert_eq!(image.dimensions(), (4, 4));

        assert_eq!(image.color(), image::ColorType::Rgba8);
    }

    #[test]

    fn image_loader_parse_invalid_bytes() {

        let loader = ImageLoader::new();

        let error = loader.parse(b"not an image").unwrap_err();

        assert!(
            matches!(error, LoaderError::Image(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]

    fn image_loader_load_from_file() {

        let path = temp_file("png", &png_bytes());

        let loader = ImageLoader::new();

        let url = path.to_str().unwrap_or_default().to_string();

        let image = loader.load(&url).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("load failed: {error}")
        });

        std::fs::remove_file(&path).ok();

        assert_eq!(image.dimensions(), (4, 4));
    }

    #[test]

    fn image_loader_load_data_uri() {

        let loader = ImageLoader::new();

        let bytes = png_bytes();

        let mut data_uri = String::from("data:image/png;base64,");

        data_uri.push_str(&base64_encode(&bytes));

        let image = loader
            .load(&data_uri)
            .unwrap_or_else(|error| panic!("data URI load failed: {error}"));

        assert_eq!(image.dimensions(), (4, 4));
    }

    #[test]

    fn image_loader_load_network_url_is_unsupported() {

        let loader = ImageLoader::new();

        let error = loader.load("https://example.com/a.png").unwrap_err();

        assert!(matches!(error, LoaderError::UnsupportedFeature(_)));
    }

    #[test]

    fn image_loader_missing_file_is_io_error() {

        let loader = ImageLoader::new();

        let error = loader
            .load(r"C:\definitely\does\not\exist\three-rs-test.png")
            .unwrap_err();

        assert!(
            matches!(error, LoaderError::Io(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]

    fn image_loader_path_prefix() {

        let path = temp_file("png", &png_bytes());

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

        let mut loader = ImageLoader::new();

        loader.set_path(format!("{directory}/"));

        let image = loader.load(&file_name).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("load failed: {error}")
        });

        std::fs::remove_file(&path).ok();

        assert_eq!(image.dimensions(), (4, 4));
    }

    #[test]

    fn image_loader_cache_round_trip() {

        let _guard = lock_global_test();

        let path = temp_file("cache.png", &png_bytes());

        let url = path.to_str().unwrap_or_default().to_string();

        cache::set_global_enabled(true);

        cache::global_clear();

        let loader = ImageLoader::new();

        let first = loader.load(&url).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("first load failed: {error}")
        });

        assert_eq!(first.dimensions(), (4, 4));

        // Other tests load files concurrently; assert on *our* key, not the
        // global entry count.
        assert!(cache::global_get(&format!("image:{url}")).is_some());

        // Remove the file: the second load must come from the cache.
        std::fs::remove_file(&path).ok();

        let second = loader.load(&url).unwrap_or_else(|error| {

            cache::set_global_enabled(false);

            panic!("cached load failed: {error}")
        });

        assert_eq!(second.dimensions(), (4, 4));

        cache::set_global_enabled(false);

        cache::global_clear();
    }

    #[test]

    fn image_loader_load_async_is_ready() {

        let path = temp_file("async.png", &png_bytes());

        let loader = ImageLoader::new();

        let url = path.to_str().unwrap_or_default().to_string();

        let future = loader.load_async(&url);

        let image = block_on(future);

        std::fs::remove_file(&path).ok();

        assert_eq!(image.unwrap().dimensions(), (4, 4));
    }

    /// Minimal `block_on` for immediately-ready futures (no runtime dependency).

    fn block_on<F: Future>(future: F) -> F::Output {

        use std::task::Context;
        use std::task::Poll;

        let waker = std::task::Waker::noop();

        let mut context = Context::from_waker(waker);

        let mut future = Box::pin(future);

        loop {

            match future.as_mut().poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    /// Standard base64 encoder (with padding), for building data URIs.

    fn base64_encode(input: &[u8]) -> String {

        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

        let mut output = String::with_capacity(input.len().div_ceil(3) * 4);

        for chunk in input.chunks(3) {

            let b0 = u32::from(chunk[0]);

            let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));

            let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));

            let triple = (b0 << 16) | (b1 << 8) | b2;

            output.push(ALPHABET[((triple >> 18) & 0x3F) as usize] as char);

            output.push(ALPHABET[((triple >> 12) & 0x3F) as usize] as char);

            if chunk.len() > 1 {

                output.push(ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
            } else {

                output.push('=');
            }

            if chunk.len() > 2 {

                output.push(ALPHABET[(triple & 0x3F) as usize] as char);
            } else {

                output.push('=');
            }
        }

        output
    }
}
