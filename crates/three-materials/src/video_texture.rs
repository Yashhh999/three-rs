//! `VideoTexture` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/VideoTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/VideoTexture.js).
//!
//! # Design
//!
//! Upstream `VideoTexture extends Texture` and wraps an `HTMLVideoElement`.
//! Rust has no browser, so the video element is represented by its identifier
//! / URL ([`VideoTexture::video`], also stored as
//! [`TextureData::Video`]) plus the observable element state
//! (`readyState`, `videoWidth`, `videoHeight`). The class is a composition:
//!
//! ```rust,ignore
//! pub struct VideoTexture {
//!     pub video: String,   // upstream HTMLVideoElement (id or URL)
//!     pub texture: Texture,// mag/minFilter = Linear, generateMipmaps = false
//!     pub ready_state: u32,// upstream video.readyState
//!     pub video_width: u32,// upstream video.videoWidth
//!     pub video_height: u32,// upstream video.videoHeight
//!     pub request_video_frame_callback_id: u32, // upstream _requestVideoFrameCallbackId
//! }
//! ```
//!
//! # Frame updates
//!
//! Upstream registers `video.requestVideoFrameCallback(updateVideo)` in the
//! constructor when the browser supports it; `updateVideo` sets
//! `needsUpdate = true` and re-registers. Rust has no `requestVideoFrameCallback`,
//! so the renderer polls [`VideoTexture::update`] every frame instead.
//! [`VideoTexture::update`] mirrors upstream `update()`: it flags the texture
//! for upload only when no frame callback is scheduled *and*
//! `readyState >= HAVE_CURRENT_DATA`. [`VideoTexture::play`] is a Rust-only
//! convenience that simulates playback start.
//!
//! ```
//! use three_materials::{VideoTexture, HAVE_CURRENT_DATA};
//!
//! let mut texture = VideoTexture::new("video-1".to_string());
//! assert_eq!(texture.texture.version, 0);
//!
//! texture.ready_state = HAVE_CURRENT_DATA;
//! texture.update();
//! assert_eq!(texture.texture.version, 1);
//! ```

use crate::texture::{Texture, TextureFilter, TextureMapping};
use crate::texture_source::TextureData;

/// `HTMLVideoElement.HAVE_NOTHING` — no information about the video is
/// available.
pub const HAVE_NOTHING: u32 = 0;
/// `HTMLVideoElement.HAVE_METADATA` — enough data is available to start
/// playback.
pub const HAVE_METADATA: u32 = 1;
/// `HTMLVideoElement.HAVE_CURRENT_DATA` — data for the current frame is
/// available.
pub const HAVE_CURRENT_DATA: u32 = 2;
/// `HTMLVideoElement.HAVE_FUTURE_DATA` — data for the current frame and at
/// least one future frame is available.
pub const HAVE_FUTURE_DATA: u32 = 3;
/// `HTMLVideoElement.HAVE_ENOUGH_DATA` — enough data is available to play
/// through the video without stopping.
pub const HAVE_ENOUGH_DATA: u32 = 4;

/// A texture for use with a video.
///
/// Note: when using video textures with `WebGPURenderer`,
/// [`Texture::color_space`] must be set to [`ColorSpace::Srgb`]
/// (upstream doc comment, verbatim intent).
///
/// Note: after the initial use of a texture, its dimensions, format and type
/// cannot be changed; call [`VideoTexture::dispose`] and instantiate a new
/// one (upstream doc comment, verbatim intent).
pub struct VideoTexture {
    /// The video identifier or URL (upstream `HTMLVideoElement`).
    pub video: String,
    /// The base texture holding every sampling / upload parameter.
    ///
    /// `source.data` is [`TextureData::Video`] with the same identifier as
    /// [`VideoTexture::video`].
    pub texture: Texture,
    /// The video element's `readyState` (upstream `video.readyState`).
    /// Defaults to [`HAVE_NOTHING`].
    pub ready_state: u32,
    /// The intrinsic video width (upstream `video.videoWidth`). Defaults to 0.
    pub video_width: u32,
    /// The intrinsic video height (upstream `video.videoHeight`). Defaults to 0.
    pub video_height: u32,
    /// The video frame request callback identifier, a positive integer.
    /// `0` represents no scheduled `requestVideoFrameCallback`
    /// (upstream `_requestVideoFrameCallbackId`).
    pub request_video_frame_callback_id: u32,
}

impl VideoTexture {
    /// Creates a new video texture.
    ///
    /// Upstream `new VideoTexture(video)`: `magFilter = LinearFilter`,
    /// `minFilter = LinearFilter` (the only texture kind that defaults both
    /// filters to `Linear`), `generateMipmaps = false`, `readyState = 0`,
    /// callback id `0`.
    #[must_use]
    pub fn new(video: String) -> Self {
        let mut texture = Texture::new();
        texture.source.data = TextureData::Video(video.clone());
        texture.mag_filter = TextureFilter::Linear;
        texture.min_filter = TextureFilter::Linear;
        texture.generate_mipmaps = false;

        Self {
            video,
            texture,
            ready_state: HAVE_NOTHING,
            video_width: 0,
            video_height: 0,
            request_video_frame_callback_id: 0,
        }
    }

    /// Creates a new video texture with an explicit mapping.
    ///
    /// Upstream `new VideoTexture(video, mapping)`.
    #[must_use]
    pub fn with_mapping(video: String, mapping: TextureMapping) -> Self {
        let mut texture = Self::new(video);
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

    /// The intrinsic video width (upstream `video.videoWidth`).
    #[must_use]
    pub fn width(&self) -> f32 {
        self.video_width as f32
    }

    /// The intrinsic video height (upstream `video.videoHeight`).
    #[must_use]
    pub fn height(&self) -> f32 {
        self.video_height as f32
    }

    /// Replaces the video identifier, re-syncing `source.data` and flagging
    /// the texture for upload.
    pub fn set_video(&mut self, video: String) {
        self.video.clone_from(&video);
        self.texture.source.data = TextureData::Video(video);
        self.texture.set_needs_update(true);
    }

    /// Sets the video element's `readyState`.
    pub fn set_ready_state(&mut self, ready_state: u32) {
        self.ready_state = ready_state;
    }

    /// Sets the intrinsic video size (`videoWidth` / `videoHeight`).
    pub fn set_video_size(&mut self, width: u32, height: u32) {
        self.video_width = width;
        self.video_height = height;
    }

    /// Simulates `requestVideoFrameCallback`: flags the texture for upload and
    /// schedules the next frame callback.
    ///
    /// Upstream constructor closure:
    ///
    /// ```js
    /// function updateVideo() {
    ///     scope.needsUpdate = true;
    ///     scope._requestVideoFrameCallbackId = video.requestVideoFrameCallback( updateVideo );
    /// }
    /// ```
    ///
    /// The Rust port cannot register a real browser callback; it records the
    /// callback id (a positive integer) so [`VideoTexture::dispose`] can
    /// cancel it, mirroring the upstream state machine.
    pub fn request_video_frame_callback(&mut self) {
        self.texture.set_needs_update(true);
        self.request_video_frame_callback_id = self.request_video_frame_callback_id.wrapping_add(1);
    }

    /// This method is called automatically by the renderer and sets
    /// `needsUpdate` to `true` every time a new frame is available.
    ///
    /// Only relevant if `requestVideoFrameCallback` is not supported in the
    /// browser (upstream `update()` doc comment, verbatim intent):
    ///
    /// ```js
    /// update() {
    ///     const video = this.image;
    ///     const hasVideoFrameCallback = 'requestVideoFrameCallback' in video;
    ///     if ( hasVideoFrameCallback === false && video.readyState >= video.HAVE_CURRENT_DATA ) {
    ///         this.needsUpdate = true;
    ///     }
    /// }
    /// ```
    pub fn update(&mut self) {
        let has_video_frame_callback = self.request_video_frame_callback_id != 0;
        if !has_video_frame_callback && self.ready_state >= HAVE_CURRENT_DATA {
            self.texture.set_needs_update(true);
        }
    }

    /// Simulates playback start: marks the video as having current data and
    /// flags the texture for upload.
    ///
    /// Rust-only convenience (there is no browser video element to call
    /// `play()` on). Equivalent to setting `readyState = HAVE_CURRENT_DATA`
    /// and calling [`VideoTexture::update`].
    pub fn play(&mut self) {
        if self.ready_state < HAVE_CURRENT_DATA {
            self.ready_state = HAVE_CURRENT_DATA;
        }
        self.texture.set_needs_update(true);
    }

    /// Sets the `needs_update` flag on the inner texture.
    ///
    /// Upstream `set needsUpdate(value)` (inherited from `Texture`).
    pub fn set_needs_update(&mut self, value: bool) {
        self.texture.set_needs_update(value);
    }

    /// Shorthand for [`VideoTexture::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.texture.mark_needs_update();
    }

    /// Frees the GPU-related resources allocated by this texture.
    ///
    /// Cancels the scheduled video frame callback (upstream
    /// `source.data.cancelVideoFrameCallback(id)`) and then dispatches the
    /// `"dispose"` event on the inner texture (upstream `super.dispose()`).
    pub fn dispose(&mut self) {
        if self.request_video_frame_callback_id != 0 {
            self.request_video_frame_callback_id = 0;
        }
        self.texture.dispose();
    }

    /// Consumes the video texture and returns only the inner base [`Texture`].
    #[must_use]
    pub fn into_texture(self) -> Texture {
        self.texture
    }

    /// Copies the values of `source` into this video texture.
    ///
    /// Copies the video identifier, element state and every base texture
    /// parameter (upstream `Texture.copy`). The inner texture's `version` is
    /// incremented by one.
    pub fn copy(&mut self, source: &VideoTexture) -> &mut Self {
        self.video.clone_from(&source.video);
        self.ready_state = source.ready_state;
        self.video_width = source.video_width;
        self.video_height = source.video_height;
        self.request_video_frame_callback_id = source.request_video_frame_callback_id;
        self.texture.copy(&source.texture);
        self
    }
}

impl Default for VideoTexture {
    /// Returns a video texture with an empty video identifier
    /// (upstream `new VideoTexture(undefined)`).
    fn default() -> Self {
        Self::new(String::new())
    }
}

impl Clone for VideoTexture {
    /// Deep-clones the video state and the inner texture.
    ///
    /// Like [`Texture::clone`], the cloned inner texture has `version == 1`
    /// (upstream `clone()` quirk).
    fn clone(&self) -> Self {
        Self {
            video: self.video.clone(),
            texture: self.texture.clone(),
            ready_state: self.ready_state,
            video_width: self.video_width,
            video_height: self.video_height,
            request_video_frame_callback_id: self.request_video_frame_callback_id,
        }
    }
}

impl PartialEq for VideoTexture {
    /// Compares the video state and the inner texture.
    fn eq(&self, other: &Self) -> bool {
        self.video == other.video
            && self.texture == other.texture
            && self.ready_state == other.ready_state
            && self.video_width == other.video_width
            && self.video_height == other.video_height
            && self.request_video_frame_callback_id == other.request_video_frame_callback_id
    }
}

impl std::fmt::Debug for VideoTexture {
    /// Formats the video texture.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoTexture")
            .field("video", &self.video)
            .field("texture", &self.texture)
            .field("ready_state", &self.ready_state)
            .field("video_width", &self.video_width)
            .field("video_height", &self.video_height)
            .field(
                "request_video_frame_callback_id",
                &self.request_video_frame_callback_id,
            )
            .finish()
    }
}

impl AsRef<Texture> for VideoTexture {
    /// Returns a reference to the inner base texture.
    fn as_ref(&self) -> &Texture {
        &self.texture
    }
}

impl AsMut<Texture> for VideoTexture {
    /// Returns an exclusive reference to the inner base texture.
    fn as_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_texture_play() {
        // Acceptance test: playback flags the texture for upload.
        let mut texture = VideoTexture::new("video-1".to_string());
        assert_eq!(texture.texture.version, 0);

        texture.play();
        assert_eq!(texture.texture.version, 1);
        assert_eq!(texture.texture.source.version, 1);
        assert!(texture.texture.source.needs_update);
        assert_eq!(texture.ready_state, HAVE_CURRENT_DATA);
    }

    #[test]
    fn video_texture_defaults() {
        let texture = VideoTexture::new("video-1".to_string());
        assert_eq!(texture.video, "video-1");
        assert_eq!(texture.ready_state, HAVE_NOTHING);
        assert_eq!(texture.video_width, 0);
        assert_eq!(texture.video_height, 0);
        assert_eq!(texture.request_video_frame_callback_id, 0);
        // The only texture kind defaulting both filters to Linear.
        assert_eq!(texture.texture.mag_filter, TextureFilter::Linear);
        assert_eq!(texture.texture.min_filter, TextureFilter::Linear);
        assert!(!texture.texture.generate_mipmaps);
        // Untouched Texture defaults.
        assert!(texture.texture.flip_y);
        assert_eq!(texture.texture.mapping, TextureMapping::Uv);
        assert_eq!(texture.texture.unpack_alignment, 4);
        assert_eq!(
            texture.texture.source.data,
            TextureData::Video("video-1".to_string())
        );
        assert_eq!(texture.texture.image().as_video(), Some("video-1"));
        assert_eq!(texture.width(), 0.0);
        assert_eq!(texture.height(), 0.0);
        assert_eq!(texture, VideoTexture::new("video-1".to_string()));
    }

    #[test]
    fn video_texture_update() {
        // Upstream update(): no callback scheduled + readyState >= HAVE_CURRENT_DATA.
        let mut texture = VideoTexture::new("v".to_string());

        // readyState 0 -> no upload.
        texture.update();
        assert_eq!(texture.texture.version, 0);

        // readyState >= HAVE_CURRENT_DATA -> upload.
        texture.ready_state = HAVE_CURRENT_DATA;
        texture.update();
        assert_eq!(texture.texture.version, 1);

        // A scheduled callback suppresses the polling path.
        let mut texture = VideoTexture::new("v".to_string());
        texture.ready_state = HAVE_ENOUGH_DATA;
        texture.request_video_frame_callback_id = 7;
        texture.update();
        assert_eq!(texture.texture.version, 0);
    }

    #[test]
    fn video_texture_request_video_frame_callback() {
        let mut texture = VideoTexture::new("v".to_string());
        texture.request_video_frame_callback();
        assert_eq!(texture.texture.version, 1);
        assert_eq!(texture.request_video_frame_callback_id, 1);
        texture.request_video_frame_callback();
        assert_eq!(texture.texture.version, 2);
        assert_eq!(texture.request_video_frame_callback_id, 2);
    }

    #[test]
    fn video_texture_dispose() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut texture = VideoTexture::new("v".to_string());
        texture.request_video_frame_callback();
        assert_eq!(texture.request_video_frame_callback_id, 1);

        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);
        let id = texture
            .texture
            .add_event_listener("dispose", move |_event| {
                c.fetch_add(1, Ordering::SeqCst);
            });

        texture.dispose();
        assert_eq!(texture.request_video_frame_callback_id, 0);
        assert_eq!(count.load(Ordering::SeqCst), 1);
        // dispose() dispatches the event but does not remove listeners
        // (upstream parity).
        assert!(texture.texture.has_event_listener("dispose", id));
        texture.dispose();
        assert_eq!(count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn video_texture_with_mapping() {
        let texture =
            VideoTexture::with_mapping("v".to_string(), TextureMapping::EquirectangularReflection);
        assert_eq!(
            texture.texture.mapping,
            TextureMapping::EquirectangularReflection
        );
        assert_eq!(texture.texture.mag_filter, TextureFilter::Linear);
    }

    #[test]
    fn video_texture_set_video_and_size() {
        let mut texture = VideoTexture::new("v1".to_string());
        texture.set_video("v2".to_string());
        assert_eq!(texture.video, "v2");
        assert_eq!(
            texture.texture.source.data,
            TextureData::Video("v2".to_string())
        );
        assert_eq!(texture.texture.version, 1);

        texture.set_video_size(1920, 1080);
        assert_eq!(texture.video_width, 1920);
        assert_eq!(texture.video_height, 1080);
        assert_eq!(texture.width(), 1920.0);
        assert_eq!(texture.height(), 1080.0);

        texture.set_ready_state(HAVE_FUTURE_DATA);
        assert_eq!(texture.ready_state, HAVE_FUTURE_DATA);
    }

    #[test]
    fn video_texture_clone() {
        let mut original = VideoTexture::new("v".to_string());
        original.ready_state = HAVE_ENOUGH_DATA;
        original.set_video_size(640, 480);
        original.texture.name = "video".to_string();
        original.texture.mark_needs_update();

        let cloned = original.clone();
        assert_eq!(cloned, original);
        assert_eq!(cloned.ready_state, HAVE_ENOUGH_DATA);
        assert_eq!(cloned.video_width, 640);
        // Upstream clone() quirk: version == 1 always.
        assert_eq!(cloned.texture.version, 1);
        assert_ne!(cloned.texture.uuid, original.texture.uuid);

        let mut cloned = cloned;
        cloned.video = "other".to_string();
        assert_eq!(original.video, "v");
    }

    #[test]
    fn video_texture_copy() {
        let mut target = VideoTexture::new("target".to_string());
        let source = VideoTexture::new("source".to_string());

        target.copy(&source);
        assert_eq!(target.video, "source");
        assert_eq!(target.texture.version, 1);
    }

    #[test]
    fn video_texture_texture_accessors() {
        let mut texture = VideoTexture::new("v".to_string());
        assert_eq!(texture.texture().min_filter, TextureFilter::Linear);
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
    fn video_texture_ready_state_constants() {
        assert_eq!(HAVE_NOTHING, 0);
        assert_eq!(HAVE_METADATA, 1);
        assert_eq!(HAVE_CURRENT_DATA, 2);
        assert_eq!(HAVE_FUTURE_DATA, 3);
        assert_eq!(HAVE_ENOUGH_DATA, 4);
        const {
            assert!(HAVE_NOTHING < HAVE_METADATA);
            assert!(HAVE_METADATA < HAVE_CURRENT_DATA);
            assert!(HAVE_CURRENT_DATA < HAVE_FUTURE_DATA);
            assert!(HAVE_FUTURE_DATA < HAVE_ENOUGH_DATA);
        }
    }

    #[test]
    fn video_texture_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VideoTexture>();
    }
}
