//! `DataTexture` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/DataTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/DataTexture.js).
//!
//! # Design
//!
//! Upstream `DataTexture extends Texture` and stores its pixel buffer in
//! `image = { data, width, height }`. Rust has no inheritance, so the frozen
//! contract (`.three-rs/CONTRACTS.md` §6.3) models the class as a composition:
//!
//! ```rust,ignore
//! pub struct DataTexture {
//!     pub data: Vec<u8>,          // the pixel buffer (upstream image.data)
//!     pub width: u32,             // upstream image.width
//!     pub height: u32,            // upstream image.height
//!     pub format: PixelFormat,    // upstream Texture.format
//!     pub type_: PixelType,       // upstream Texture.type
//!     pub texture: Texture,       // the base texture (sampling parameters)
//! }
//! ```
//!
//! The inner [`Texture`] is pre-configured with the upstream `DataTexture`
//! defaults: `generate_mipmaps = false`, `flip_y = false`,
//! `unpack_alignment = 1`, `mag_filter = min_filter = Nearest`.
//!
//! # Ownership note
//!
//! The pixel buffer lives in [`DataTexture::data`] (authoritative for
//! rendering). The inner texture's `source.data` holds a **snapshot copy** of
//! the bytes so that generic `Texture` consumers (which only see
//! [`TextureData::Data`]) can still read the buffer; upstream shares the
//! `TypedArray` by reference. Use [`DataTexture::set_data`] to replace the
//! buffer — it re-syncs both copies — and then flag the texture for upload
//! with [`DataTexture::set_needs_update`].
//!
//! ```
//! use three_materials::{DataTexture, PixelFormat, PixelType, TextureFilter};
//!
//! let data = vec![255u8, 0, 0, 255]; // one opaque red RGBA texel
//! let texture = DataTexture::new(data, 1, 1);
//! assert_eq!(texture.width, 1);
//! assert_eq!(texture.height, 1);
//! assert_eq!(texture.format, PixelFormat::Rgba);
//! assert_eq!(texture.type_, PixelType::UnsignedByte);
//! assert_eq!(texture.texture.mag_filter, TextureFilter::Nearest);
//! assert!(!texture.texture.flip_y);
//! ```

use crate::texture::{PixelFormat, PixelType, Texture, TextureFilter};
use crate::texture_source::TextureData;

/// Creates a texture directly from raw buffer data.
///
/// The interpretation of the data depends on [`DataTexture::format`] and
/// [`DataTexture::type_`]: if the type is [`PixelType::UnsignedByte`], a
/// `Vec<u8>` is useful for addressing the texel data. If the format is
/// [`PixelFormat::Rgba`], data needs four values for one texel; Red, Green,
/// Blue and Alpha (typically the opacity).
///
/// See the [module documentation](self) for the ownership model.
pub struct DataTexture {
    /// The pixel buffer (upstream `image.data`). Authoritative for rendering.
    pub data: Vec<u8>,
    /// The width of the texture in pixels (upstream `image.width`).
    pub width: u32,
    /// The height of the texture in pixels (upstream `image.height`).
    pub height: u32,
    /// The texture format (upstream `Texture.format`).
    pub format: PixelFormat,
    /// The texture data type (upstream `Texture.type`).
    pub type_: PixelType,
    /// The base texture holding every sampling / upload parameter.
    pub texture: Texture,
}

impl DataTexture {
    /// Creates a new data texture with the given pixel buffer and dimensions.
    ///
    /// Defaults: `format = Rgba`, `type_ = UnsignedByte` (upstream
    /// `new DataTexture(data, width, height)`).
    ///
    /// The inner texture is configured with the upstream `DataTexture`
    /// defaults: `generate_mipmaps = false`, `flip_y = false`,
    /// `unpack_alignment = 1`, `mag_filter = min_filter = Nearest`.
    #[must_use]
    pub fn new(data: Vec<u8>, width: u32, height: u32) -> Self {
        Self::with_format(
            data,
            width,
            height,
            PixelFormat::Rgba,
            PixelType::UnsignedByte,
        )
    }

    /// Creates a new data texture with an explicit pixel format and type.
    ///
    /// Upstream `new DataTexture(data, width, height, format, type)`.
    #[must_use]
    pub fn with_format(
        data: Vec<u8>,
        width: u32,
        height: u32,
        format: PixelFormat,
        type_: PixelType,
    ) -> Self {
        let mut texture = Texture::new();
        texture.source.data = TextureData::Data(data.clone());
        texture.generate_mipmaps = false;
        texture.flip_y = false;
        texture.unpack_alignment = 1;
        texture.mag_filter = TextureFilter::Nearest;
        texture.min_filter = TextureFilter::Nearest;
        texture.format = format;
        texture.type_ = type_;

        Self {
            data,
            width,
            height,
            format,
            type_,
            texture,
        }
    }

    /// Returns a reference to the inner base [`Texture`].
    #[must_use]
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Returns an exclusive reference to the inner base [`Texture`].
    #[must_use]
    pub fn texture_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }

    /// Replaces the pixel buffer, re-syncing the inner texture's snapshot copy.
    ///
    /// The texture is **not** flagged for upload automatically (upstream
    /// parity: the caller sets `needsUpdate = true`). Use
    /// [`DataTexture::set_needs_update`] afterwards.
    pub fn set_data(&mut self, data: Vec<u8>) {
        self.texture.source.data = TextureData::Data(data.clone());
        self.data = data;
    }

    /// Replaces the pixel format, keeping the inner texture in sync.
    pub fn set_format(&mut self, format: PixelFormat) {
        self.format = format;
        self.texture.format = format;
    }

    /// Replaces the pixel type, keeping the inner texture in sync.
    pub fn set_type(&mut self, type_: PixelType) {
        self.type_ = type_;
        self.texture.type_ = type_;
    }

    /// Sets the `needs_update` flag on the inner texture.
    ///
    /// Upstream `set needsUpdate(value)` (inherited from `Texture`).
    pub fn set_needs_update(&mut self, value: bool) {
        self.texture.set_needs_update(value);
    }

    /// Shorthand for [`DataTexture::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.texture.mark_needs_update();
    }

    /// Returns the pixel buffer together with its dimensions
    /// `(data, width, height)` — the Rust equivalent of upstream
    /// `image = { data, width, height }`.
    #[must_use]
    pub fn image_data(&self) -> (&[u8], u32, u32) {
        (&self.data, self.width, self.height)
    }

    /// Consumes the data texture and returns only the inner base [`Texture`].
    ///
    /// The pixel buffer is dropped; use [`DataTexture::texture`] when the
    /// buffer must be kept alive.
    #[must_use]
    pub fn into_texture(self) -> Texture {
        self.texture
    }

    /// Copies the values of `source` into this data texture.
    ///
    /// Copies the pixel buffer, dimensions, format, type and every base
    /// texture parameter (upstream `Texture.copy`). The inner texture's
    /// `version` is incremented by one.
    pub fn copy(&mut self, source: &DataTexture) -> &mut Self {
        self.data.clone_from(&source.data);
        self.width = source.width;
        self.height = source.height;
        self.format = source.format;
        self.type_ = source.type_;
        self.texture.copy(&source.texture);
        self
    }
}

impl Default for DataTexture {
    /// Returns an empty 1×1 data texture (upstream `new DataTexture()` with
    /// `data = null`, `width = 1`, `height = 1`).
    fn default() -> Self {
        Self::new(Vec::new(), 1, 1)
    }
}

impl Clone for DataTexture {
    /// Deep-clones the pixel buffer and the inner texture.
    ///
    /// Like [`Texture::clone`], the cloned inner texture has `version == 1`
    /// (upstream `clone()` quirk).
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            width: self.width,
            height: self.height,
            format: self.format,
            type_: self.type_,
            texture: self.texture.clone(),
        }
    }
}

impl PartialEq for DataTexture {
    /// Compares the pixel buffer, dimensions, format, type and inner texture.
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
            && self.width == other.width
            && self.height == other.height
            && self.format == other.format
            && self.type_ == other.type_
            && self.texture == other.texture
    }
}

impl std::fmt::Debug for DataTexture {
    /// Formats the data texture without dumping the full pixel buffer.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DataTexture")
            .field("data_len", &self.data.len())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("type_", &self.type_)
            .field("texture", &self.texture)
            .finish()
    }
}

impl AsRef<Texture> for DataTexture {
    /// Returns a reference to the inner base texture.
    fn as_ref(&self) -> &Texture {
        &self.texture
    }
}

impl AsMut<Texture> for DataTexture {
    /// Returns an exclusive reference to the inner base texture.
    fn as_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::Wrapping;

    #[test]
    fn data_texture_data_width_height() {
        // Acceptance test: data / width / height round-trip.
        let data: Vec<u8> = (0..64u8).collect();
        let texture = DataTexture::new(data.clone(), 4, 4);
        assert_eq!(texture.data, data);
        assert_eq!(texture.width, 4);
        assert_eq!(texture.height, 4);
        assert_eq!(texture.image_data(), (&data[..], 4, 4));
    }

    #[test]
    fn data_texture_defaults() {
        // Upstream DataTexture overwrites: generateMipmaps = false,
        // flipY = false, unpackAlignment = 1, mag/minFilter = Nearest.
        let texture = DataTexture::new(vec![0u8; 4], 1, 1);
        assert_eq!(texture.format, PixelFormat::Rgba);
        assert_eq!(texture.type_, PixelType::UnsignedByte);
        assert!(!texture.texture.generate_mipmaps);
        assert!(!texture.texture.flip_y);
        assert_eq!(texture.texture.unpack_alignment, 1);
        assert_eq!(texture.texture.mag_filter, TextureFilter::Nearest);
        assert_eq!(texture.texture.min_filter, TextureFilter::Nearest);
        // Untouched Texture defaults.
        assert_eq!(texture.texture.wrap_s, Wrapping::ClampToEdge);
        assert_eq!(texture.texture.wrap_t, Wrapping::ClampToEdge);
        assert_eq!(texture.texture.anisotropy, 1.0);
        assert_eq!(texture.texture.mapping, crate::texture::TextureMapping::Uv);
        // The inner source carries a snapshot of the bytes.
        assert_eq!(texture.texture.source.data, TextureData::Data(vec![0u8; 4]));
    }

    #[test]
    fn data_texture_default_is_1x1_empty() {
        // Upstream `new DataTexture()` -> data = null, width = 1, height = 1.
        let texture = DataTexture::default();
        assert_eq!(texture.data.len(), 0);
        assert_eq!(texture.width, 1);
        assert_eq!(texture.height, 1);
        assert_eq!(texture, DataTexture::new(Vec::new(), 1, 1));
    }

    #[test]
    fn data_texture_with_format() {
        let texture =
            DataTexture::with_format(vec![0u8; 8], 2, 2, PixelFormat::Rg, PixelType::HalfFloat);
        assert_eq!(texture.format, PixelFormat::Rg);
        assert_eq!(texture.type_, PixelType::HalfFloat);
        assert_eq!(texture.texture.format, PixelFormat::Rg);
        assert_eq!(texture.texture.type_, PixelType::HalfFloat);
    }

    #[test]
    fn data_texture_set_data_and_needs_update() {
        let mut texture = DataTexture::new(vec![0u8; 4], 2, 2);
        assert_eq!(texture.texture.version, 0);
        assert_eq!(texture.texture.source.version, 0);

        texture.set_data(vec![1u8; 16]);
        assert_eq!(texture.data, vec![1u8; 16]);
        assert_eq!(
            texture.texture.source.data,
            TextureData::Data(vec![1u8; 16])
        );
        // set_data alone does not flag the upload (upstream parity).
        assert_eq!(texture.texture.version, 0);

        texture.set_needs_update(true);
        assert_eq!(texture.texture.version, 1);
        assert_eq!(texture.texture.source.version, 1);

        texture.mark_needs_update();
        assert_eq!(texture.texture.version, 2);
    }

    #[test]
    fn data_texture_set_format_and_type() {
        let mut texture = DataTexture::new(vec![0u8; 4], 1, 1);
        texture.set_format(PixelFormat::Red);
        assert_eq!(texture.format, PixelFormat::Red);
        assert_eq!(texture.texture.format, PixelFormat::Red);

        texture.set_type(PixelType::Float);
        assert_eq!(texture.type_, PixelType::Float);
        assert_eq!(texture.texture.type_, PixelType::Float);
    }

    #[test]
    fn data_texture_clone() {
        let mut original = DataTexture::new(vec![1u8; 16], 2, 2);
        original.texture.name = "data".to_string();
        original.texture.mark_needs_update();

        let cloned = original.clone();
        assert_eq!(cloned, original);
        assert_eq!(cloned.data, vec![1u8; 16]);
        assert_eq!(cloned.width, 2);
        assert_eq!(cloned.height, 2);
        // Upstream clone() quirk: the fresh instance starts at version 0 and
        // copy() increments it, so the clone always has version 1.
        assert_eq!(cloned.texture.version, 1);
        assert_ne!(cloned.texture.uuid, original.texture.uuid);

        // Independent copy.
        let mut cloned = cloned;
        cloned.data[0] = 99;
        assert_eq!(original.data[0], 1);
    }

    #[test]
    fn data_texture_copy() {
        let mut target = DataTexture::new(vec![0u8; 4], 1, 1);
        let source = DataTexture::with_format(
            vec![7u8; 32],
            4,
            2,
            PixelFormat::Rgba,
            PixelType::UnsignedByte,
        );

        target.copy(&source);
        assert_eq!(target.data, vec![7u8; 32]);
        assert_eq!(target.width, 4);
        assert_eq!(target.height, 2);
        assert_eq!(target.texture.version, 1);
        assert_eq!(target.texture.source.data, source.texture.source.data);
    }

    #[test]
    fn data_texture_texture_accessors() {
        let mut texture = DataTexture::new(vec![0u8; 4], 1, 1);
        assert_eq!(texture.texture().width(), 0.0); // Data variant carries no dims
        texture.texture_mut().name = "inner".to_string();
        assert_eq!(texture.texture.name, "inner");

        let as_ref: &Texture = texture.as_ref();
        assert_eq!(as_ref.name, "inner");
        let as_mut: &mut Texture = texture.as_mut();
        as_mut.mark_needs_update();
        assert_eq!(texture.texture.version, 1);
    }

    #[test]
    fn data_texture_into_texture() {
        let texture = DataTexture::new(vec![0u8; 4], 1, 1);
        let inner = texture.into_texture();
        assert_eq!(inner.name, "");
        assert_eq!(inner.min_filter, TextureFilter::Nearest);
    }

    #[test]
    fn data_texture_debug_hides_buffer() {
        let texture = DataTexture::new(vec![0u8; 1024], 16, 16);
        let debug = format!("{texture:?}");
        assert!(debug.contains("DataTexture"));
        assert!(debug.contains("data_len"));
        // The authoritative `data` field is summarized by length, not dumped
        // as a byte array (the inner source snapshot is still visible).
        assert!(!debug.contains("data: ["));
    }

    #[test]
    fn data_texture_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DataTexture>();
    }
}
