//! `TextureSource` / `TextureData` / `Image` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/TextureSource.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/TextureSource.js).
//!
//! # Purpose
//!
//! `TextureSource` decouples the *data definition* of a texture from the
//! *texture definition* so the same data can be shared by multiple texture
//! instances (the spritesheet use case from upstream). A
//! [`Texture`](crate::Texture) owns exactly one [`TextureSource`]; the source
//! owns the [`TextureData`].
//!
//! # Rust-specific design decisions
//!
//! * **`Image`** is a type alias for [`image::DynamicImage`]. Three.js models
//!   the same concept with `HTMLImageElement` / `ImageBitmap` /
//!   `{ data, width, height }` objects; `three-rs` standardises on the
//!   `image` crate's enum over all decoded pixel formats so any loader can
//!   hand its result to a texture.
//! * **`Uuid`** is a type alias for `String`, matching the output of
//!   [`three_math::generate_uuid`]. The frozen contract names the type `Uuid`;
//!   aliasing `String` keeps `generate_uuid()` directly assignable to every
//!   `uuid` field without a conversion layer.
//! * **`TextureSource` fields** are exactly the three fields frozen in
//!   `.three-rs/CONTRACTS.md` §6.3 (`data`, `version`, `needs_update`).
//!   Upstream also carries `uuid` / `id` / `dataReady`; they are intentionally
//!   not part of the frozen public surface (see the crate report).
//! * **`needs_update`** is a public field (per the contract) *and* upstream's
//!   setter semantics are preserved through [`TextureSource::set_needs_update`]
//!   / [`TextureSource::mark_needs_update`], which bump [`TextureSource::version`].
//!   The authoritative renderer cache key is `version`, exactly like upstream.
//!
//! ```
//! use three_materials::{TextureData, TextureSource};
//!
//! let mut source = TextureSource::new();
//! assert_eq!(source.version, 0);
//! assert!(source.data.is_empty());
//!
//! source.set_needs_update(true);
//! assert_eq!(source.version, 1);
//! assert!(source.needs_update);
//!
//! source.data = TextureData::Data(vec![0u8; 16]);
//! assert_eq!(source.data.as_data(), Some(&[0u8; 16][..]));
//! ```

use three_math::Vector3;

/// A decoded texture image.
///
/// Type alias for [`image::DynamicImage`], the `image` crate's enum over every
/// supported pixel format (`ImageLuma8`, `ImageRgba8`, `ImageRgba16`,
/// `ImageRgba32F`, ...). Three.js represents the same concept with
/// `HTMLImageElement` / `ImageBitmap` / `{ data, width, height }`; `three-rs`
/// standardises on `DynamicImage` so loaders can hand any decoded image to a
/// [`Texture`](crate::Texture).
///
/// Use [`TextureData::size`] or [`TextureSource::get_size`] to read the
/// intrinsic `width` / `height` of an image.
pub type Image = image::DynamicImage;

/// Universally unique identifier string.
///
/// Type alias for `String`, matching Three.js's `generateUUID()` output
/// (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`). The frozen contract names the
/// type `Uuid`; aliasing `String` keeps [`three_math::generate_uuid`] (which
/// returns `String`) directly assignable to every `uuid` field without a
/// conversion layer. Use [`generate_uuid`] to mint new identifiers.
pub type Uuid = String;

/// The data definition of a texture.
///
/// Mirrors the union of shapes Three.js accepts as `Texture.image`:
///
/// | Variant | Upstream shape |
/// | --- | --- |
/// | [`Image`](Self::Image) | `HTMLImageElement` / `ImageBitmap` / `VideoFrame` |
/// | [`Data`](Self::Data) | `{ data: TypedArray, width, height }` (data textures) |
/// | [`Canvas`](Self::Canvas) | `HTMLCanvasElement` |
/// | [`Video`](Self::Video) | `HTMLVideoElement` |
/// | [`Empty`](Self::Empty) | `null` (no image) |
///
/// ```
/// use three_materials::TextureData;
///
/// let image = TextureData::from(image::DynamicImage::new_rgba8(2, 2));
/// assert_eq!(image.size(), (2, 2, 0));
///
/// let bytes = TextureData::Data(vec![0u8, 1, 2, 3]);
/// assert!(bytes.as_data().is_some());
/// assert!(TextureData::Empty.is_empty());
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub enum TextureData {
    /// A decoded image (upstream `HTMLImageElement` / `ImageBitmap` / `VideoFrame`).
    Image(Image),
    /// Raw byte data (upstream `{ data: TypedArray, width, height }`).
    ///
    /// The dimensions are **not** encoded in the byte vector; the owning
    /// [`DataTexture`](crate::DataTexture) carries them. Upstream reads
    /// `image.width` / `image.height` from the wrapper object.
    Data(Vec<u8>),
    /// A canvas identifier or data URL (upstream `HTMLCanvasElement`).
    Canvas(String),
    /// A video identifier or URL (upstream `HTMLVideoElement`).
    Video(String),
    /// No data (upstream `null`).
    #[default]
    Empty,
}

impl TextureData {
    /// Returns the decoded image when this data is [`TextureData::Image`].
    #[must_use]
    pub fn as_image(&self) -> Option<&Image> {
        match self {
            Self::Image(image) => Some(image),
            _ => None,
        }
    }

    /// Returns the raw byte slice when this data is [`TextureData::Data`].
    #[must_use]
    pub fn as_data(&self) -> Option<&[u8]> {
        match self {
            Self::Data(data) => Some(data),
            _ => None,
        }
    }

    /// Returns the canvas identifier when this data is [`TextureData::Canvas`].
    #[must_use]
    pub fn as_canvas(&self) -> Option<&str> {
        match self {
            Self::Canvas(canvas) => Some(canvas),
            _ => None,
        }
    }

    /// Returns the video identifier when this data is [`TextureData::Video`].
    #[must_use]
    pub fn as_video(&self) -> Option<&str> {
        match self {
            Self::Video(video) => Some(video),
            _ => None,
        }
    }

    /// Returns `true` when this data is [`TextureData::Empty`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Returns the `(width, height, depth)` dimensions of the data.
    ///
    /// Only [`TextureData::Image`] carries intrinsic dimensions; every other
    /// variant returns `(0, 0, 0)`. This mirrors upstream `getSize`, which
    /// reads `data.width` / `data.height` / `data.depth` — properties the
    /// other shapes do not have.
    #[must_use]
    pub fn size(&self) -> (u32, u32, u32) {
        match self {
            Self::Image(image) => (image.width(), image.height(), 0),
            _ => (0, 0, 0),
        }
    }
}

impl From<Image> for TextureData {
    /// Wraps a decoded image as [`TextureData::Image`].
    fn from(image: Image) -> Self {
        Self::Image(image)
    }
}

impl From<Vec<u8>> for TextureData {
    /// Wraps a byte vector as [`TextureData::Data`].
    fn from(data: Vec<u8>) -> Self {
        Self::Data(data)
    }
}

/// The data source of a [`Texture`](crate::Texture).
///
/// The main purpose of this class is to decouple the data definition from the
/// texture definition so the same data can be used with multiple texture
/// instances (upstream doc comment, verbatim intent).
///
/// ```
/// use three_materials::{TextureData, TextureSource};
/// use three_math::Vector3;
///
/// let source = TextureSource::with_data(TextureData::Image(
///     image::DynamicImage::new_rgba8(4, 6),
/// ));
/// assert_eq!(source.get_size(), Vector3::new(4.0, 6.0, 0.0));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureSource {
    /// The data definition of the texture.
    pub data: TextureData,
    /// Counts how many times [`TextureSource::set_needs_update`] has been
    /// called with `true`. This is the authoritative renderer cache key
    /// (upstream `TextureSource#version`).
    pub version: u32,
    /// When `true`, the engine allocates GPU memory (if necessary) and
    /// uploads the data the next time the source is used.
    ///
    /// Upstream this is a setter-only accessor that never stores the value;
    /// the contract freezes it as a public field. Prefer
    /// [`TextureSource::set_needs_update`] / [`TextureSource::mark_needs_update`]
    /// so the companion [`TextureSource::version`] counter stays in sync.
    pub needs_update: bool,
}

impl TextureSource {
    /// Creates an empty source: `data = [`TextureData::Empty`]`, `version = 0`,
    /// `needs_update = false`.
    ///
    /// Upstream `new TextureSource()` (with the default `data = null`).
    pub const fn new() -> Self {
        Self {
            data: TextureData::Empty,
            version: 0,
            needs_update: false,
        }
    }

    /// Creates a source holding `data`: `version = 0`, `needs_update = false`.
    ///
    /// Upstream `new TextureSource(data)`.
    pub const fn with_data(data: TextureData) -> Self {
        Self {
            data,
            version: 0,
            needs_update: false,
        }
    }

    /// Returns the dimensions of the source as a new [`Vector3`].
    ///
    /// The result is `(width, height, depth)`. Only
    /// [`TextureData::Image`] carries dimensions; every other variant yields
    /// `(0, 0, 0)` (upstream `getSize`).
    #[must_use]
    pub fn get_size(&self) -> Vector3 {
        let (width, height, depth) = self.data.size();
        Vector3::new(width as f32, height as f32, depth as f32)
    }

    /// Writes the dimensions of the source into `target` and returns it.
    ///
    /// Upstream `getSize(target)` (the `Vector3` overload).
    pub fn get_size_into<'a>(&self, target: &'a mut Vector3) -> &'a mut Vector3 {
        let (width, height, depth) = self.data.size();
        *target = Vector3::new(width as f32, height as f32, depth as f32);
        target
    }

    /// Sets the `needs_update` flag, bumping [`TextureSource::version`] when
    /// `value` is `true`.
    ///
    /// Upstream `set needsUpdate(value)`:
    ///
    /// ```js
    /// set needsUpdate( value ) {
    ///     if ( value === true ) this.version ++;
    /// }
    /// ```
    ///
    /// The Rust port additionally stores the flag in the public
    /// [`TextureSource::needs_update`] field so it can be inspected.
    pub fn set_needs_update(&mut self, value: bool) {
        self.needs_update = value;
        if value {
            self.version += 1;
        }
    }

    /// Shorthand for [`TextureSource::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.set_needs_update(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::{Vector3, generate_uuid};

    fn rgba(width: u32, height: u32) -> Image {
        Image::new_rgba8(width, height)
    }

    #[test]
    fn texture_source_new_defaults() {
        let source = TextureSource::new();
        assert!(source.data.is_empty());
        assert_eq!(source.version, 0);
        assert!(!source.needs_update);
        assert_eq!(source, TextureSource::default());
    }

    #[test]
    fn texture_source_with_data() {
        let source = TextureSource::with_data(TextureData::Data(vec![1, 2, 3]));
        assert_eq!(source.data, TextureData::Data(vec![1, 2, 3]));
        assert_eq!(source.version, 0);
        assert!(!source.needs_update);
    }

    #[test]
    fn texture_source_version() {
        // `TextureSource::needs_update` bumps version (task note).
        let mut source = TextureSource::new();
        source.set_needs_update(true);
        assert_eq!(source.version, 1);
        assert!(source.needs_update);

        source.set_needs_update(true);
        assert_eq!(source.version, 2);

        // Setting false never bumps the version (upstream `value === true`).
        source.set_needs_update(false);
        assert_eq!(source.version, 2);
        assert!(!source.needs_update);

        source.mark_needs_update();
        assert_eq!(source.version, 3);
        assert!(source.needs_update);
    }

    #[test]
    fn texture_source_get_size_image() {
        let source = TextureSource::with_data(TextureData::Image(rgba(4, 6)));
        assert_eq!(source.get_size(), Vector3::new(4.0, 6.0, 0.0));

        let mut target = Vector3::new(-1.0, -1.0, -1.0);
        {
            let returned = source.get_size_into(&mut target);
            assert_eq!(*returned, Vector3::new(4.0, 6.0, 0.0));
        }
        assert_eq!(target, Vector3::new(4.0, 6.0, 0.0));
    }

    #[test]
    fn texture_source_get_size_non_image() {
        // Data textures carry their dimensions on the owning DataTexture.
        let data = TextureSource::with_data(TextureData::Data(vec![0u8; 16]));
        assert_eq!(data.get_size(), Vector3::new(0.0, 0.0, 0.0));

        let canvas = TextureSource::with_data(TextureData::Canvas("canvas-1".to_string()));
        assert_eq!(canvas.get_size(), Vector3::new(0.0, 0.0, 0.0));

        let video = TextureSource::with_data(TextureData::Video("video-1".to_string()));
        assert_eq!(video.get_size(), Vector3::new(0.0, 0.0, 0.0));

        let empty = TextureSource::new();
        assert_eq!(empty.get_size(), Vector3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn texture_data_variants_and_accessors() {
        let image = TextureData::Image(rgba(2, 3));
        assert!(image.as_image().is_some());
        assert_eq!(image.size(), (2, 3, 0));
        assert!(!image.is_empty());
        assert!(image.as_data().is_none());
        assert!(image.as_canvas().is_none());
        assert!(image.as_video().is_none());

        let data = TextureData::Data(vec![9u8; 4]);
        assert_eq!(data.as_data(), Some(&[9u8; 4][..]));
        assert_eq!(data.size(), (0, 0, 0));

        let canvas = TextureData::Canvas("c".to_string());
        assert_eq!(canvas.as_canvas(), Some("c"));

        let video = TextureData::Video("v".to_string());
        assert_eq!(video.as_video(), Some("v"));

        assert!(TextureData::Empty.is_empty());
        assert_eq!(TextureData::Empty, TextureData::default());
    }

    #[test]
    fn texture_data_from_conversions() {
        let image: TextureData = rgba(1, 1).into();
        assert!(image.as_image().is_some());

        let data: TextureData = vec![0u8, 1].into();
        assert_eq!(data, TextureData::Data(vec![0u8, 1]));
    }

    #[test]
    fn texture_source_clone_and_uuid() {
        let mut source = TextureSource::with_data(TextureData::Image(rgba(2, 2)));
        source.mark_needs_update();
        let cloned = source.clone();
        assert_eq!(cloned, source);
        assert_eq!(cloned.version, 1);

        // `generate_uuid` mints a fresh, well-formed identifier every call.
        let a = generate_uuid();
        let b = generate_uuid();
        assert_eq!(a.len(), 36);
        assert_eq!(b.len(), 36);
        assert_ne!(a, b);
    }
}
