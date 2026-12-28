//! `CubeTexture` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/CubeTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/CubeTexture.js).
//!
//! # Design
//!
//! Upstream `CubeTexture extends Texture` and passes the six face images as
//! the `image` array (`source.data` is an `Array<Image>`). Rust has no
//! inheritance, so the frozen contract (`.three-rs/CONTRACTS.md` §6.3) models
//! the class as a composition:
//!
//! ```rust,ignore
//! pub struct CubeTexture {
//!     pub images: Vec<Image>,  // six faces: +X, -X, +Y, -Y, +Z, -Z
//!     pub texture: Texture,    // mapping = CubeReflection, flipY = false
//! }
//! ```
//!
//! The inner [`Texture`] is pre-configured with the upstream `CubeTexture`
//! defaults: `mapping = CubeReflectionMapping` and `flip_y = false`.
//!
//! # `source.data` note
//!
//! The frozen [`TextureData`](crate::TextureData) enum has no array variant,
//! so the inner texture's `source.data` is [`TextureData::Empty`] and the
//! faces live in [`CubeTexture::images`]. This matches upstream behaviour for
//! every observable property: `Texture::width()` / `Texture::height()` return
//! `0` for cube textures (upstream `getSize` reads `data.width` from the
//! array, which is `undefined`), and the renderer reads the faces from
//! `CubeTexture::images`.
//!
//! ```
//! use three_materials::{CubeTexture, TextureMapping};
//! use three_math::ColorSpace;
//!
//! let faces: Vec<image::DynamicImage> = (0..6)
//!     .map(|_| image::DynamicImage::new_rgba8(2, 2))
//!     .collect();
//! let texture = CubeTexture::with_images(faces);
//! assert_eq!(texture.images.len(), 6);
//! assert_eq!(texture.texture.mapping, TextureMapping::CubeReflection);
//! assert!(!texture.texture.flip_y);
//! assert_eq!(texture.texture.width(), 0.0); // cube textures have no 2D size
//! ```

use crate::texture::{Texture, TextureMapping};
use crate::texture_source::{Image, TextureData};

/// Creates a cube texture made up of six images.
///
/// The images are ordered `+X, -X, +Y, -Y, +Z, -Z` (upstream
/// `CubeTextureLoader` convention):
///
/// ```js
/// const loader = new THREE.CubeTextureLoader();
/// loader.setPath( 'textures/cube/pisa/' );
/// const textureCube = loader.load( [
///     'px.png', 'nx.png', 'py.png', 'ny.png', 'pz.png', 'nz.png'
/// ] );
/// ```
pub struct CubeTexture {
    /// An array holding one image for each side of the cube
    /// (upstream `images`, alias of `image`).
    pub images: Vec<Image>,
    /// The base texture holding every sampling / upload parameter.
    pub texture: Texture,
}

impl CubeTexture {
    /// Creates an empty cube texture (no faces).
    ///
    /// Defaults: `mapping = CubeReflection`, `flip_y = false` (upstream
    /// `new CubeTexture()`).
    #[must_use]
    pub fn new() -> Self {
        let mut texture = Texture::new();
        texture.mapping = TextureMapping::CubeReflection;
        texture.flip_y = false;
        // Upstream `source.data` is the face array; `TextureData` has no array
        // variant, so the faces live in `CubeTexture::images`.
        texture.source.data = TextureData::Empty;

        Self {
            images: Vec::new(),
            texture,
        }
    }

    /// Creates a cube texture from six (or any number of) face images.
    ///
    /// Upstream `new CubeTexture(images)`.
    #[must_use]
    pub fn with_images(images: Vec<Image>) -> Self {
        let mut texture = Self::new();
        texture.images = images;
        texture
    }

    /// Creates a cube texture from face images with an explicit mapping.
    ///
    /// Upstream `new CubeTexture(images, mapping)`.
    #[must_use]
    pub fn with_images_and_mapping(images: Vec<Image>, mapping: TextureMapping) -> Self {
        let mut texture = Self::with_images(images);
        texture.texture.mapping = mapping;
        texture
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

    /// Replaces the face images (upstream `set images(value)`).
    ///
    /// The caller is responsible for flagging the texture for upload with
    /// [`CubeTexture::set_needs_update`] when the GPU copy must be refreshed.
    pub fn set_images(&mut self, images: Vec<Image>) {
        self.images = images;
    }

    /// Sets the `needs_update` flag on the inner texture.
    ///
    /// Upstream `set needsUpdate(value)` (inherited from `Texture`).
    pub fn set_needs_update(&mut self, value: bool) {
        self.texture.set_needs_update(value);
    }

    /// Shorthand for [`CubeTexture::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.texture.mark_needs_update();
    }

    /// Consumes the cube texture and returns only the inner base [`Texture`].
    ///
    /// The face images are dropped; use [`CubeTexture::texture`] when they
    /// must be kept alive.
    #[must_use]
    pub fn into_texture(self) -> Texture {
        self.texture
    }

    /// Copies the values of `source` into this cube texture.
    ///
    /// Copies the face images and every base texture parameter (upstream
    /// `Texture.copy`). The inner texture's `version` is incremented by one.
    pub fn copy(&mut self, source: &CubeTexture) -> &mut Self {
        self.images.clone_from(&source.images);
        self.texture.copy(&source.texture);
        self
    }
}

impl Default for CubeTexture {
    /// Returns an empty cube texture (upstream `new CubeTexture()`).
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for CubeTexture {
    /// Deep-clones the face images and the inner texture.
    ///
    /// Like [`Texture::clone`], the cloned inner texture has `version == 1`
    /// (upstream `clone()` quirk).
    fn clone(&self) -> Self {
        Self {
            images: self.images.clone(),
            texture: self.texture.clone(),
        }
    }
}

impl PartialEq for CubeTexture {
    /// Compares the face images and the inner texture.
    fn eq(&self, other: &Self) -> bool {
        self.images == other.images && self.texture == other.texture
    }
}

impl std::fmt::Debug for CubeTexture {
    /// Formats the cube texture without dumping the face pixel data.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CubeTexture")
            .field("images", &self.images)
            .field("texture", &self.texture)
            .finish()
    }
}

impl AsRef<Texture> for CubeTexture {
    /// Returns a reference to the inner base texture.
    fn as_ref(&self) -> &Texture {
        &self.texture
    }
}

impl AsMut<Texture> for CubeTexture {
    /// Returns an exclusive reference to the inner base texture.
    fn as_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn faces(width: u32, height: u32) -> Vec<Image> {
        (0..6).map(|_| Image::new_rgba8(width, height)).collect()
    }

    #[test]
    fn cube_texture_six_faces() {
        // Acceptance test: a cube texture holds six faces.
        let images = faces(4, 4);
        let texture = CubeTexture::with_images(images);
        assert_eq!(texture.images.len(), 6);
        for image in &texture.images {
            assert_eq!(image.width(), 4);
            assert_eq!(image.height(), 4);
        }
    }

    #[test]
    fn cube_texture_defaults() {
        let texture = CubeTexture::new();
        assert_eq!(texture.images.len(), 0);
        assert_eq!(texture.texture.mapping, TextureMapping::CubeReflection);
        assert!(!texture.texture.flip_y);
        // Cube textures report zero 2D size (upstream `getSize` on an array).
        assert_eq!(texture.texture.width(), 0.0);
        assert_eq!(texture.texture.height(), 0.0);
        assert_eq!(texture.texture.depth(), 0.0);
        // Untouched Texture defaults.
        assert_eq!(
            texture.texture.min_filter,
            crate::texture::TextureFilter::LinearMipmapLinear
        );
        assert_eq!(
            texture.texture.mag_filter,
            crate::texture::TextureFilter::Linear
        );
        assert_eq!(
            texture.texture.wrap_s,
            crate::texture::Wrapping::ClampToEdge
        );
        assert_eq!(texture.texture.anisotropy, 1.0);
        assert_eq!(texture.texture, CubeTexture::default().texture);
        assert_eq!(texture, CubeTexture::default());
    }

    #[test]
    fn cube_texture_with_images_and_mapping() {
        let images = faces(2, 2);
        let texture = CubeTexture::with_images_and_mapping(images, TextureMapping::CubeRefraction);
        assert_eq!(texture.images.len(), 6);
        assert_eq!(texture.texture.mapping, TextureMapping::CubeRefraction);
    }

    #[test]
    fn cube_texture_set_images() {
        let mut texture = CubeTexture::new();
        assert_eq!(texture.images.len(), 0);

        texture.set_images(faces(8, 8));
        assert_eq!(texture.images.len(), 6);
        assert_eq!(texture.images[0].width(), 8);

        // `source.data` stays Empty (no array variant in TextureData).
        assert_eq!(texture.texture.source.data, TextureData::Empty);
    }

    #[test]
    fn cube_texture_needs_update() {
        let mut texture = CubeTexture::new();
        assert_eq!(texture.texture.version, 0);
        texture.set_needs_update(true);
        assert_eq!(texture.texture.version, 1);
        assert_eq!(texture.texture.source.version, 1);
        texture.mark_needs_update();
        assert_eq!(texture.texture.version, 2);
    }

    #[test]
    fn cube_texture_clone() {
        let mut original = CubeTexture::with_images(faces(2, 2));
        original.texture.name = "cube".to_string();
        original.texture.mark_needs_update();

        let cloned = original.clone();
        assert_eq!(cloned, original);
        assert_eq!(cloned.images.len(), 6);
        // Upstream clone() quirk: version == 1 always.
        assert_eq!(cloned.texture.version, 1);
        assert_ne!(cloned.texture.uuid, original.texture.uuid);

        let mut cloned = cloned;
        cloned.images.clear();
        assert_eq!(original.images.len(), 6);
    }

    #[test]
    fn cube_texture_copy() {
        let mut target = CubeTexture::new();
        let source = CubeTexture::with_images(faces(4, 4));

        target.copy(&source);
        assert_eq!(target.images.len(), 6);
        assert_eq!(target.texture.mapping, TextureMapping::CubeReflection);
        assert_eq!(target.texture.version, 1);
    }

    #[test]
    fn cube_texture_texture_accessors() {
        let mut texture = CubeTexture::new();
        assert_eq!(texture.texture().mapping, TextureMapping::CubeReflection);
        texture.texture_mut().name = "inner".to_string();
        assert_eq!(texture.texture.name, "inner");

        let as_ref: &Texture = texture.as_ref();
        assert_eq!(as_ref.name, "inner");
        let as_mut: &mut Texture = texture.as_mut();
        as_mut.mark_needs_update();
        assert_eq!(texture.texture.version, 1);

        let inner = texture.into_texture();
        assert_eq!(inner.name, "inner");
    }

    #[test]
    fn cube_texture_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CubeTexture>();
    }
}
