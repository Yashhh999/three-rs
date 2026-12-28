//! `CanvasTexture` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/CanvasTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/CanvasTexture.js).
//!
//! # Design
//!
//! Upstream `CanvasTexture extends Texture` and is "almost the same as the base
//! texture class, except that it sets `needsUpdate` to `true` immediately since
//! a canvas can directly be used for rendering". Rust has no inheritance, so
//! the class is a composition:
//!
//! ```rust,ignore
//! pub struct CanvasTexture {
//!     pub canvas: String,   // upstream HTMLCanvasElement (id or data URL)
//!     pub texture: Texture, // source.data = TextureData::Canvas(canvas)
//! }
//! ```
//!
//! The constructor flags the texture for upload exactly like upstream
//! (`version == 1` and `source.version == 1` immediately after construction).
//!
//! ```
//! use three_materials::CanvasTexture;
//!
//! let texture = CanvasTexture::new("canvas-1".to_string());
//! assert_eq!(texture.canvas, "canvas-1");
//! assert_eq!(texture.texture.version, 1);
//! assert_eq!(texture.texture.source.version, 1);
//! assert!(texture.texture.source.needs_update);
//! ```

use crate::texture::{Texture, TextureMapping};
use crate::texture_source::TextureData;

/// Creates a texture from a canvas element.
///
/// This is almost the same as the base texture class, except that it sets
/// `needsUpdate` to `true` immediately since a canvas can directly be used for
/// rendering (upstream doc comment, verbatim intent).
pub struct CanvasTexture {
    /// The canvas identifier or data URL (upstream `HTMLCanvasElement`).
    pub canvas: String,
    /// The base texture holding every sampling / upload parameter.
    ///
    /// `source.data` is [`TextureData::Canvas`] with the same identifier as
    /// [`CanvasTexture::canvas`].
    pub texture: Texture,
}

impl CanvasTexture {
    /// Creates a new canvas texture and flags it for upload.
    ///
    /// Upstream `new CanvasTexture(canvas)`: the base texture is constructed
    /// with the canvas as its image and `needsUpdate = true` is set
    /// immediately, so `version == 1` and `source.version == 1`.
    #[must_use]
    pub fn new(canvas: String) -> Self {
        let mut texture = Texture::new();
        texture.source.data = TextureData::Canvas(canvas.clone());
        texture.set_needs_update(true);

        Self { canvas, texture }
    }

    /// Creates a new canvas texture with an explicit mapping and flags it for
    /// upload.
    ///
    /// Upstream `new CanvasTexture(canvas, mapping)`.
    #[must_use]
    pub fn with_mapping(canvas: String, mapping: TextureMapping) -> Self {
        let mut texture = Self::new(canvas);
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

    /// Replaces the canvas identifier, re-syncing `source.data` and flagging
    /// the texture for upload.
    ///
    /// Upstream `set image(value)` followed by `needsUpdate = true`.
    pub fn set_canvas(&mut self, canvas: String) {
        self.canvas.clone_from(&canvas);
        self.texture.source.data = TextureData::Canvas(canvas);
        self.texture.set_needs_update(true);
    }

    /// Sets the `needs_update` flag on the inner texture.
    ///
    /// Upstream `set needsUpdate(value)` (inherited from `Texture`).
    pub fn set_needs_update(&mut self, value: bool) {
        self.texture.set_needs_update(value);
    }

    /// Shorthand for [`CanvasTexture::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.texture.mark_needs_update();
    }

    /// Consumes the canvas texture and returns only the inner base [`Texture`].
    #[must_use]
    pub fn into_texture(self) -> Texture {
        self.texture
    }

    /// Copies the values of `source` into this canvas texture.
    ///
    /// Copies the canvas identifier and every base texture parameter (upstream
    /// `Texture.copy`). The inner texture's `version` is incremented by one.
    pub fn copy(&mut self, source: &CanvasTexture) -> &mut Self {
        self.canvas.clone_from(&source.canvas);
        self.texture.copy(&source.texture);
        self
    }
}

impl Default for CanvasTexture {
    /// Returns a canvas texture with an empty canvas identifier, flagged for
    /// upload (upstream `new CanvasTexture(undefined)`).
    fn default() -> Self {
        Self::new(String::new())
    }
}

impl Clone for CanvasTexture {
    /// Deep-clones the canvas identifier and the inner texture.
    ///
    /// Like [`Texture::clone`], the cloned inner texture has `version == 1`
    /// (upstream `clone()` quirk).
    fn clone(&self) -> Self {
        Self {
            canvas: self.canvas.clone(),
            texture: self.texture.clone(),
        }
    }
}

impl PartialEq for CanvasTexture {
    /// Compares the canvas identifier and the inner texture.
    fn eq(&self, other: &Self) -> bool {
        self.canvas == other.canvas && self.texture == other.texture
    }
}

impl std::fmt::Debug for CanvasTexture {
    /// Formats the canvas texture.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CanvasTexture")
            .field("canvas", &self.canvas)
            .field("texture", &self.texture)
            .finish()
    }
}

impl AsRef<Texture> for CanvasTexture {
    /// Returns a reference to the inner base texture.
    fn as_ref(&self) -> &Texture {
        &self.texture
    }
}

impl AsMut<Texture> for CanvasTexture {
    /// Returns an exclusive reference to the inner base texture.
    fn as_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_texture_needs_update() {
        // Acceptance test: the constructor sets needsUpdate = true immediately.
        let texture = CanvasTexture::new("canvas-1".to_string());
        assert_eq!(texture.texture.version, 1);
        assert_eq!(texture.texture.source.version, 1);
        assert!(texture.texture.source.needs_update);
    }

    #[test]
    fn canvas_texture_defaults() {
        let texture = CanvasTexture::new("canvas-1".to_string());
        assert_eq!(texture.canvas, "canvas-1");
        assert_eq!(texture.texture.mapping, TextureMapping::Uv);
        assert!(texture.texture.flip_y);
        assert_eq!(texture.texture.unpack_alignment, 4);
        assert_eq!(
            texture.texture.min_filter,
            crate::texture::TextureFilter::LinearMipmapLinear
        );
        assert_eq!(
            texture.texture.mag_filter,
            crate::texture::TextureFilter::Linear
        );
        assert_eq!(
            texture.texture.source.data,
            TextureData::Canvas("canvas-1".to_string())
        );
        assert_eq!(texture.texture.image().as_canvas(), Some("canvas-1"));
        assert_eq!(texture, CanvasTexture::new("canvas-1".to_string()));
    }

    #[test]
    fn canvas_texture_with_mapping() {
        let texture = CanvasTexture::with_mapping(
            "canvas-2".to_string(),
            TextureMapping::EquirectangularReflection,
        );
        assert_eq!(
            texture.texture.mapping,
            TextureMapping::EquirectangularReflection
        );
        assert_eq!(texture.texture.version, 1);
    }

    #[test]
    fn canvas_texture_set_canvas() {
        let mut texture = CanvasTexture::new("canvas-1".to_string());
        assert_eq!(texture.texture.version, 1);

        texture.set_canvas("canvas-2".to_string());
        assert_eq!(texture.canvas, "canvas-2");
        assert_eq!(
            texture.texture.source.data,
            TextureData::Canvas("canvas-2".to_string())
        );
        assert_eq!(texture.texture.version, 2);
    }

    #[test]
    fn canvas_texture_needs_update_toggles() {
        let mut texture = CanvasTexture::new("c".to_string());
        texture.set_needs_update(false);
        assert_eq!(texture.texture.version, 1);
        texture.mark_needs_update();
        assert_eq!(texture.texture.version, 2);
    }

    #[test]
    fn canvas_texture_clone() {
        let mut original = CanvasTexture::new("canvas-1".to_string());
        original.texture.name = "canvas".to_string();
        original.texture.mark_needs_update();

        let cloned = original.clone();
        assert_eq!(cloned.canvas, original.canvas);
        assert_eq!(cloned.texture.name, original.texture.name);
        assert_eq!(cloned.texture.source, original.texture.source);
        assert_eq!(cloned.canvas, "canvas-1");
        // Upstream clone() quirk: version == 1 always (original is at 2).
        assert_eq!(cloned.texture.version, 1);
        assert_eq!(original.texture.version, 2);
        assert_ne!(cloned.texture.uuid, original.texture.uuid);

        let mut cloned = cloned;
        cloned.canvas = "other".to_string();
        assert_eq!(original.canvas, "canvas-1");
    }

    #[test]
    fn canvas_texture_copy() {
        let mut target = CanvasTexture::new("target".to_string());
        let source = CanvasTexture::new("source".to_string());

        target.copy(&source);
        assert_eq!(target.canvas, "source");
        assert_eq!(target.texture.version, 2); // 1 (ctor) + 1 (copy)
    }

    #[test]
    fn canvas_texture_texture_accessors() {
        let mut texture = CanvasTexture::new("c".to_string());
        assert_eq!(texture.texture().version, 1);
        texture.texture_mut().name = "inner".to_string();
        assert_eq!(texture.texture.name, "inner");

        let as_ref: &Texture = texture.as_ref();
        assert_eq!(as_ref.name, "inner");
        let as_mut: &mut Texture = texture.as_mut();
        as_mut.mark_needs_update();
        assert_eq!(texture.texture.version, 2);

        let inner = texture.into_texture();
        assert_eq!(inner.name, "inner");
    }

    #[test]
    fn canvas_texture_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CanvasTexture>();
    }
}
