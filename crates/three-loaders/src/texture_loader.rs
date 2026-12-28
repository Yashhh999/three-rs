//! Texture loader — a 1:1 Rust port of Three.js r188's
//! [`TextureLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/TextureLoader.js).
//!
//! # Purpose
//!
//! Upstream `TextureLoader` creates a [`Texture`], delegates the byte loading
//! to an [`ImageLoader`], and then sets `texture.image = image` and
//! `texture.needsUpdate = true`. This port does exactly that, synchronously:
//!
//! 1. a fresh [`Texture`] is created with the upstream defaults
//!    (`flip_y = true`, `min_filter = LinearMipmapLinear`, ...);
//! 2. an [`ImageLoader`] is built from a clone of this loader's
//!    [`LoaderConfig`] (upstream copies `priority`, `cache`, `crossOrigin`
//!    and `path` onto the internal loader);
//! 3. the image is decoded and stored in
//!    [`TextureData::Image`](three_materials::TextureData::Image);
//! 4. [`Texture::mark_needs_update`] bumps both `version` and the source
//!    version, exactly like upstream's `needsUpdate = true` setter.
//!
//! The loaded texture keeps the default [`ColorSpace::NoColorSpace`]; for
//! colour maps (`map`, `emissiveMap`, ...) the caller must set
//! `texture.color_space = ColorSpace::Srgb`, as the upstream doc comment
//! requires.
//!
//! The URL is resolved with [`LoaderConfig::path`] +
//! [`LoaderUtils::resolve_url`](crate::LoaderUtils::resolve_url) before the
//! image is read.
//!
//! ```rust
//! use three_loaders::TextureLoader;
//! use three_materials::Texture;
//!
//! let loader = TextureLoader::new();
//! assert_eq!(loader.config.path, "");
//! // `load` needs a real file / data URI; `parse` works on raw bytes.
//! let _texture: Option<Texture> = None;
//! ```
//!
//! [`Texture`]: three_materials::Texture
//! [`ColorSpace::NoColorSpace`]: three_math::ColorSpace::NoColorSpace

use std::future::Future;

use three_materials::Texture;

use crate::file_loader::LoaderConfig;
use crate::image_loader::ImageLoader;
use crate::impl_loader_config_setters;
use crate::loader::Loader;
use crate::loader::LoaderError;

/// A loader for textures, ported 1:1 from
/// [`TextureLoader.js`](https://github.com/mrdoob/three.js/blob/r188/src/loaders/TextureLoader.js).
///
/// ```rust
/// use three_loaders::TextureLoader;
///
/// let loader = TextureLoader::new();
/// assert_eq!(loader.config.cross_origin, "anonymous");
/// ```
///
/// See the [module documentation](self) for the native adaptation.
#[derive(Debug, Clone, PartialEq)]

pub struct TextureLoader {
    /// Base loader configuration (path, cross-origin, headers, ...).
    pub config: LoaderConfig,
}

impl Default for TextureLoader {
    /// Returns [`TextureLoader::new`].

    fn default() -> Self {

        Self::new()
    }
}

impl TextureLoader {
    /// Creates a texture loader with the upstream `Loader` defaults.
    #[must_use]

    pub fn new() -> Self {

        Self {
            config: LoaderConfig::new(),
        }
    }

    /// Loads `url` and returns a [`Texture`] whose image is the decoded file.
    ///
    /// The URL is resolved with [`LoaderConfig::path`] +
    /// [`LoaderUtils::resolve_url`]. The returned texture has
    /// `version == 1` and `source.needs_update == true` (upstream
    /// `texture.needsUpdate = true`).
    ///
    /// # Errors
    ///
    /// * [`LoaderError::UnsupportedFeature`] — the URL is a network URL.
    /// * [`LoaderError::InvalidData`] — a malformed `data:` URI.
    /// * [`LoaderError::Base64`] — invalid base64 in a `data:` URI.
    /// * [`LoaderError::Io`] — the file does not exist or cannot be read.
    /// * [`LoaderError::Image`] — the bytes are not a decodable image.

    pub fn load(&self, url: &str) -> Result<Texture, LoaderError> {

        let image = self.image_loader().load(url)?;

        Ok(Self::texture_from_image(image))
    }

    /// Async wrapper around [`TextureLoader::load`].
    ///
    /// The read + decode is performed eagerly and the result is wrapped in
    /// [`std::future::ready`]; the signature matches the contract's
    /// `Loader::load_async` shape.

    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<Texture, LoaderError>> {

        std::future::ready(self.load(url))
    }

    /// Decodes already-loaded bytes into a [`Texture`].
    ///
    /// This is the native equivalent of upstream's `parse` (the browser
    /// decodes the `img.src` bytes).

    pub fn parse(&self, data: &[u8]) -> Result<Texture, LoaderError> {

        let image = self.image_loader().parse(data)?;

        Ok(Self::texture_from_image(image))
    }

    /// Builds the internal [`ImageLoader`] with a clone of this loader's
    /// configuration.
    ///
    /// Upstream `TextureLoader.load` copies `priority`, `cache`,
    /// `crossOrigin` and `path` onto the internal `ImageLoader`; cloning the
    /// whole config is the Rust equivalent.
    #[must_use]

    fn image_loader(&self) -> ImageLoader {

        ImageLoader {
            config: self.config.clone(),
        }
    }

    /// Wraps a decoded image in a fresh [`Texture`] and flags it for upload.
    ///
    /// Upstream:
    ///
    /// ```js
    /// texture.image = image;
    /// texture.needsUpdate = true;
    /// ```

    fn texture_from_image(image: three_materials::Image) -> Texture {

        let mut texture = Texture::with_image(image);

        texture.mark_needs_update();

        texture
    }

    impl_loader_config_setters!();
}

impl Loader<Texture> for TextureLoader {
    /// The crate-wide error type.

    type Error = LoaderError;

    /// Constructs a new loader (upstream `Loader` constructor).

    fn new() -> Self {

        Self::new()
    }

    /// Loads and decodes the texture at `url` (delegates to [`TextureLoader::load`]).

    fn load(&self, url: &str) -> Result<Texture, LoaderError> {

        TextureLoader::load(self, url)
    }

    /// Asynchronous version of [`TextureLoader::load`].

    fn load_async(&self, url: &str) -> impl Future<Output = Result<Texture, LoaderError>> {

        TextureLoader::load_async(self, url)
    }

    /// Decodes an already-loaded byte buffer (delegates to [`TextureLoader::parse`]).

    fn parse(&self, data: &[u8]) -> Result<Texture, LoaderError> {

        TextureLoader::parse(self, data)
    }
}

#[cfg(test)]

mod tests {

    use std::io::Write;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use image::GenericImageView;
    use three_materials::TextureData;
    use three_math::ColorSpace;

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
            "three-loaders-texture-loader-{}-{unique}.{extension}",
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

    fn texture_loader_new_defaults() {

        let loader = TextureLoader::new();

        assert_eq!(loader.config, LoaderConfig::default());

        assert_eq!(loader, TextureLoader::default());
    }

    #[test]

    fn texture_loader_set_cross_origin() {

        let mut loader = TextureLoader::new();

        assert_eq!(loader.config.cross_origin, "anonymous");

        let returned = loader
            .set_cross_origin("use-credentials")
            .set_path("textures/")
            .set_priority(crate::RequestPriority::Low);

        assert!(std::ptr::eq(returned, &raw const loader));

        assert_eq!(loader.config.cross_origin, "use-credentials");

        assert_eq!(loader.config.path, "textures/");

        assert_eq!(loader.config.priority, crate::RequestPriority::Low);
    }

    #[test]

    fn texture_loader_load_image() {

        let path = temp_file("png", &png_bytes());

        let loader = TextureLoader::new();

        let url = path.to_str().unwrap_or_default().to_string();

        let texture = loader.load(&url).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("load failed: {error}")
        });

        std::fs::remove_file(&path).ok();

        // Upstream `texture.image = image`.
        let TextureData::Image(image) = &texture.source.data else {

            panic!("expected TextureData::Image, got {:?}", texture.source.data);
        };

        assert_eq!(image.dimensions(), (4, 4));

        assert_eq!(texture.width(), 4.0);

        assert_eq!(texture.height(), 4.0);

        // Upstream `texture.needsUpdate = true` bumps version + source version.
        assert_eq!(texture.version, 1);

        assert!(texture.source.needs_update);

        assert_eq!(texture.source.version, 1);

        // The texture keeps the upstream `Texture` defaults.
        assert!(texture.flip_y);

        assert_eq!(texture.color_space, ColorSpace::NoColorSpace);

        assert_eq!(
            texture.min_filter,
            three_materials::TextureFilter::LinearMipmapLinear
        );

        assert_eq!(texture.mag_filter, three_materials::TextureFilter::Linear);

        assert!(texture.generate_mipmaps);

        assert_eq!(texture.mipmaps.len(), 0);
    }

    #[test]

    fn texture_loader_load_data_uri() {

        let loader = TextureLoader::new();

        let bytes = png_bytes();

        let mut data_uri = String::from("data:image/png;base64,");

        data_uri.push_str(&base64_encode(&bytes));

        let texture = loader
            .load(&data_uri)
            .unwrap_or_else(|error| panic!("data URI load failed: {error}"));

        assert_eq!(texture.width(), 4.0);

        assert_eq!(texture.version, 1);
    }

    #[test]

    fn texture_loader_parse() {

        let loader = TextureLoader::new();

        let texture = loader.parse(&png_bytes()).unwrap();

        assert_eq!(texture.width(), 4.0);

        assert_eq!(texture.height(), 4.0);

        assert_eq!(texture.version, 1);

        assert!(matches!(texture.source.data, TextureData::Image(_)));
    }

    #[test]

    fn texture_loader_invalid_bytes() {

        let loader = TextureLoader::new();

        let error = loader.parse(b"not an image").unwrap_err();

        assert!(
            matches!(error, LoaderError::Image(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]

    fn texture_loader_network_url_is_unsupported() {

        let loader = TextureLoader::new();

        let error = loader.load("https://example.com/a.png").unwrap_err();

        assert!(matches!(error, LoaderError::UnsupportedFeature(_)));
    }

    #[test]

    fn texture_loader_missing_file_is_io_error() {

        let loader = TextureLoader::new();

        let error = loader
            .load(r"C:\definitely\does\not\exist\three-rs-test.png")
            .unwrap_err();

        assert!(
            matches!(error, LoaderError::Io(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]

    fn texture_loader_path_prefix() {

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

        let mut loader = TextureLoader::new();

        loader.set_path(format!("{directory}/"));

        let texture = loader.load(&file_name).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("load failed: {error}")
        });

        std::fs::remove_file(&path).ok();

        assert_eq!(texture.width(), 4.0);
    }

    #[test]

    fn texture_loader_cache_round_trip() {

        let _guard = lock_global_test();

        let path = temp_file("cache.png", &png_bytes());

        let url = path.to_str().unwrap_or_default().to_string();

        crate::cache::set_global_enabled(true);

        crate::cache::global_clear();

        let loader = TextureLoader::new();

        let first = loader.load(&url).unwrap_or_else(|error| {

            std::fs::remove_file(&path).ok();

            panic!("first load failed: {error}")
        });

        assert_eq!(first.width(), 4.0);

        // Other tests load files concurrently; assert on *our* key, not the
        // global entry count.
        assert!(crate::cache::global_get(&format!("image:{url}")).is_some());

        // Remove the file: the second load must come from the image cache.
        std::fs::remove_file(&path).ok();

        let second = loader.load(&url).unwrap_or_else(|error| {

            crate::cache::set_global_enabled(false);

            panic!("cached load failed: {error}")
        });

        assert_eq!(second.width(), 4.0);

        crate::cache::set_global_enabled(false);

        crate::cache::global_clear();
    }

    #[test]

    fn texture_loader_load_async_is_ready() {

        let path = temp_file("async.png", &png_bytes());

        let loader = TextureLoader::new();

        let url = path.to_str().unwrap_or_default().to_string();

        let future = loader.load_async(&url);

        let texture = block_on(future);

        std::fs::remove_file(&path).ok();

        assert_eq!(texture.unwrap().width(), 4.0);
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
