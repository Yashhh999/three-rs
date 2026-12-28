//! `Texture` — a 1:1 Rust port of Three.js r188's
//! [`src/textures/Texture.js`](https://github.com/mrdoob/three.js/blob/dev/src/textures/Texture.js).
//!
//! # Design
//!
//! [`Texture`] is the base class for every texture kind (`DataTexture`,
//! `CubeTexture`, `CanvasTexture`, `VideoTexture`, ...). It stores the
//! sampling / upload parameters (wrap modes, filters, anisotropy, color space,
//! UV transform, ...) plus a [`TextureSource`] holding the actual pixel data.
//!
//! The public fields are exactly the frozen contract in `.three-rs/CONTRACTS.md`
//! §6.3, plus the remaining upstream fields (`format`, `type_`, `offset`,
//! `repeat`, `center`, `rotation`, `matrix`, ...) that the upstream API
//! requires. The only private field is `events: EventDispatcher`, which models
//! Three.js's `class Texture extends EventDispatcher` mixin (upstream
//! `dispose()` dispatches a `"dispose"` event).
//!
//! # Rust-specific notes
//!
//! * **`uuid`** is [`Uuid`](crate::texture_source::Uuid) = `String`, minted by
//!   [`three_math::generate_uuid`]. **`id`** is a process-global monotonic
//!   `u64` (upstream `_textureId ++`), implemented with an `AtomicU64` so no
//!   `unsafe` is needed.
//! * **`clone` / `copy`** deep-clone the [`TextureSource`]. Upstream shares the
//!   source by reference (`this.source = source.source`); Rust has no shared
//!   ownership here (no `Rc` in the scene graph), so a clone is independent.
//! * **`clone()` version quirk (upstream parity):** `clone()` is
//!   `new Texture().copy(self)` and `copy()` ends with `version ++`, so a
//!   cloned texture always has `version == 1` regardless of the source
//!   version. This matches the JavaScript behaviour exactly.
//! * **`needs_update`** is upstream's setter-only accessor. The Rust port
//!   exposes [`Texture::set_needs_update`] / [`Texture::mark_needs_update`],
//!   which bump both [`Texture::version`] and the source version.
//! * **`setValues`** is not ported: Rust has no dynamic property assignment.
//!   Mutate the public fields directly.
//!
//! ```
//! use three_materials::Texture;
//! use three_math::Vector2;
//!
//! let texture = Texture::new();
//! assert_eq!(texture.flip_y, true);
//! assert_eq!(texture.unpack_alignment, 4);
//! assert_eq!(texture.version, 0);
//!
//! let mut uv = Vector2::new(2.0, -1.0);
//! texture.transform_uv(&mut uv);
//! assert_eq!(uv, Vector2::new(1.0, 1.0)); // ClampToEdge + flipY
//! ```

// `Texture` is a 1:1 port of a JavaScript data class with nine boolean
// flags; the workspace allow-list intends `struct_excessive_bools` (the
// cargo 1.100 same-priority bug means the workspace-level allow does not
// reach this module, so it is repeated here).
#![allow(clippy::struct_excessive_bools)]
// 1:1 JS parity: upstream `Math.abs(Math.floor(uv.x) % 2) === 1` compares
// exact integer-valued floats; a margin would change the behaviour.
#![allow(clippy::float_cmp, reason = "1:1 JS parity: Math.abs(Math.floor(uv.x) % 2) === 1")]

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};
use three_core::{Event, EventDispatcher, ListenerId};
use three_math::{ColorSpace, Matrix3, Vector2, generate_uuid};

use crate::texture_source::{Image, TextureData, TextureSource, Uuid};

/// Process-global texture id counter (upstream `let _textureId = 0`).
static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(0);

/// Returns the next texture id (upstream `_textureId ++`).
fn next_texture_id() -> u64 {
    NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed)
}

/// How the texture is applied to the object (upstream `TextureMapping`).
///
/// The numeric discriminants are the upstream constant values
/// (`UVMapping = 300`, `CubeReflectionMapping = 301`, ...), so shader code and
/// serialized JSON translate mechanically from the JavaScript source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum TextureMapping {
    /// Maps textures using the geometry's UV coordinates (default).
    #[default]
    Uv = 300,
    /// Reflection mapping for cube textures.
    CubeReflection = 301,
    /// Refraction mapping for cube textures.
    CubeRefraction = 302,
    /// Reflection mapping for equirectangular textures.
    EquirectangularReflection = 303,
    /// Refraction mapping for equirectangular textures.
    EquirectangularRefraction = 304,
}

impl TextureMapping {
    /// Returns the upstream numeric constant (`UVMapping`, ...).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an upstream numeric constant back into a mapping.
    ///
    /// Returns `None` for values that are not valid mappings.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            300 => Some(Self::Uv),
            301 => Some(Self::CubeReflection),
            302 => Some(Self::CubeRefraction),
            303 => Some(Self::EquirectangularReflection),
            304 => Some(Self::EquirectangularRefraction),
            _ => None,
        }
    }
}

impl From<TextureMapping> for u32 {
    /// Converts the mapping into its upstream numeric constant.
    fn from(mapping: TextureMapping) -> Self {
        mapping.as_u32()
    }
}

/// Texture wrapping mode (upstream `RepeatWrapping` / `ClampToEdgeWrapping` /
/// `MirroredRepeatWrapping`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum Wrapping {
    /// The texture repeats to infinity.
    Repeat = 1000,
    /// The last pixel of the texture stretches to the edge of the mesh
    /// (default).
    #[default]
    ClampToEdge = 1001,
    /// The texture repeats to infinity, mirroring on each repeat.
    MirroredRepeat = 1002,
}

impl Wrapping {
    /// Returns the upstream numeric constant (`RepeatWrapping`, ...).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an upstream numeric constant back into a wrapping mode.
    ///
    /// Returns `None` for values that are not valid wrapping modes.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1000 => Some(Self::Repeat),
            1001 => Some(Self::ClampToEdge),
            1002 => Some(Self::MirroredRepeat),
            _ => None,
        }
    }
}

impl From<Wrapping> for u32 {
    /// Converts the wrapping mode into its upstream numeric constant.
    fn from(wrapping: Wrapping) -> Self {
        wrapping.as_u32()
    }
}

/// Texture minification / magnification filter (upstream `*Filter` constants).
///
/// [`TextureFilter::default`] is [`TextureFilter::Linear`] (the upstream
/// `magFilter` default); [`Texture`](crate::Texture) sets
/// `min_filter = LinearMipmapLinear` explicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum TextureFilter {
    /// Returns the nearest texel (Manhattan distance) to the coordinates.
    Nearest = 1003,
    /// Nearest-filter mipmap selection.
    NearestMipmapNearest = 1004,
    /// Linear-filter mipmap selection with nearest mipmaps.
    NearestMipmapLinear = 1005,
    /// Weighted average of the four closest texels (default).
    #[default]
    Linear = 1006,
    /// Linear filtering with nearest mipmap selection.
    LinearMipmapNearest = 1007,
    /// Linear filtering with linear mipmap selection.
    LinearMipmapLinear = 1008,
}

impl TextureFilter {
    /// Returns the upstream numeric constant (`NearestFilter`, ...).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an upstream numeric constant back into a filter.
    ///
    /// Returns `None` for values that are not valid filters.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1003 => Some(Self::Nearest),
            1004 => Some(Self::NearestMipmapNearest),
            1005 => Some(Self::NearestMipmapLinear),
            1006 => Some(Self::Linear),
            1007 => Some(Self::LinearMipmapNearest),
            1008 => Some(Self::LinearMipmapLinear),
            _ => None,
        }
    }
}

impl From<TextureFilter> for u32 {
    /// Converts the filter into its upstream numeric constant.
    fn from(filter: TextureFilter) -> Self {
        filter.as_u32()
    }
}

/// Pixel format of a texture (upstream `*Format` constants).
///
/// [`PixelFormat::default`] is [`PixelFormat::Rgba`] (the upstream `format`
/// default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum PixelFormat {
    /// Discards RGB and reads just the alpha component.
    Alpha = 1021,
    /// Discards alpha and reads the RGB components.
    Rgb = 1022,
    /// Reads the RGBA components (default).
    #[default]
    Rgba = 1023,
    /// Reads a single depth value, clamped to `[0, 1]`.
    Depth = 1026,
    /// Reads a depth/stencil pair.
    DepthStencil = 1027,
    /// Discards GBA and reads just the red component.
    Red = 1028,
    /// Reads the red component as an integer.
    RedInteger = 1029,
    /// Discards AB and reads the RG components.
    Rg = 1030,
    /// Reads the RG components as integers.
    RgInteger = 1031,
    /// Discards alpha and reads the RGB components as integers.
    RgbInteger = 1032,
    /// Reads the RGBA components as integers.
    RgbaInteger = 1033,
}

impl PixelFormat {
    /// Returns the upstream numeric constant (`RGBAFormat`, ...).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an upstream numeric constant back into a pixel format.
    ///
    /// Returns `None` for values that are not valid pixel formats.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1021 => Some(Self::Alpha),
            1022 => Some(Self::Rgb),
            1023 => Some(Self::Rgba),
            1026 => Some(Self::Depth),
            1027 => Some(Self::DepthStencil),
            1028 => Some(Self::Red),
            1029 => Some(Self::RedInteger),
            1030 => Some(Self::Rg),
            1031 => Some(Self::RgInteger),
            1032 => Some(Self::RgbInteger),
            1033 => Some(Self::RgbaInteger),
            _ => None,
        }
    }
}

impl From<PixelFormat> for u32 {
    /// Converts the pixel format into its upstream numeric constant.
    fn from(format: PixelFormat) -> Self {
        format.as_u32()
    }
}

/// Data type of a texture (upstream `*Type` constants).
///
/// [`PixelType::default`] is [`PixelType::UnsignedByte`] (the upstream `type`
/// default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum PixelType {
    /// Unsigned byte data type (default).
    #[default]
    UnsignedByte = 1009,
    /// Byte data type.
    Byte = 1010,
    /// Short data type.
    Short = 1011,
    /// Unsigned short data type.
    UnsignedShort = 1012,
    /// Int data type.
    Int = 1013,
    /// Unsigned int data type.
    UnsignedInt = 1014,
    /// Float data type.
    Float = 1015,
    /// Half-float data type.
    HalfFloat = 1016,
    /// Unsigned short 4_4_4_4 packed data type.
    UnsignedShort4444 = 1017,
    /// Unsigned short 5_5_5_1 packed data type.
    UnsignedShort5551 = 1018,
    /// Unsigned int 24_8 packed data type.
    UnsignedInt248 = 1020,
    /// Unsigned int 5_9_9_9 packed data type.
    UnsignedInt5999 = 35_902,
    /// Unsigned int 10_11_11 packed data type.
    UnsignedInt101111 = 35_899,
}

impl PixelType {
    /// Returns the upstream numeric constant (`UnsignedByteType`, ...).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an upstream numeric constant back into a pixel type.
    ///
    /// Returns `None` for values that are not valid pixel types.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1009 => Some(Self::UnsignedByte),
            1010 => Some(Self::Byte),
            1011 => Some(Self::Short),
            1012 => Some(Self::UnsignedShort),
            1013 => Some(Self::Int),
            1014 => Some(Self::UnsignedInt),
            1015 => Some(Self::Float),
            1016 => Some(Self::HalfFloat),
            1017 => Some(Self::UnsignedShort4444),
            1018 => Some(Self::UnsignedShort5551),
            1020 => Some(Self::UnsignedInt248),
            35_902 => Some(Self::UnsignedInt5999),
            35_899 => Some(Self::UnsignedInt101111),
            _ => None,
        }
    }
}

impl From<PixelType> for u32 {
    /// Converts the pixel type into its upstream numeric constant.
    fn from(pixel_type: PixelType) -> Self {
        pixel_type.as_u32()
    }
}

/// A user-supplied mipmap level (upstream `mipmaps: Array<{ width, height, data }>`).
///
/// ```
/// use three_materials::Mipmap;
///
/// let mipmap = Mipmap { width: 2, height: 2, data: vec![0u8; 16] };
/// assert_eq!(mipmap.width, 2);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mipmap {
    /// Width of this mipmap level in pixels.
    pub width: u32,
    /// Height of this mipmap level in pixels.
    pub height: u32,
    /// Raw pixel data of this mipmap level.
    pub data: Vec<u8>,
}

/// A sub-range of a data texture to upload (upstream `updateRanges`).
///
/// Update ranges assume four components per texel (RGBA) and must stay within
/// a single row of the texture (upstream `addUpdateRange` doc comment).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateRange {
    /// Index of the first array element to update.
    pub start: u32,
    /// Number of array elements to update.
    pub count: u32,
}

/// Base class for all textures.
///
/// After the initial use of a texture, its dimensions, format and type cannot
/// be changed; call [`Texture::dispose`] and instantiate a new one. Changing
/// sampling / upload parameters (wrap modes, filters, anisotropy, `flip_y`)
/// after the initial use requires setting [`Texture::set_needs_update`] to
/// `true` (upstream doc comment, verbatim intent).
///
/// ```
/// use three_materials::{Texture, TextureFilter, Wrapping};
/// use three_math::ColorSpace;
///
/// let mut texture = Texture::new();
/// texture.name = "albedo".to_string();
/// texture.min_filter = TextureFilter::Nearest;
/// texture.wrap_s = Wrapping::Repeat;
/// texture.color_space = ColorSpace::Srgb;
/// texture.mark_needs_update();
/// assert_eq!(texture.version, 1);
/// ```
pub struct Texture {
    /// The UUID of the texture (upstream `generateUUID()`).
    pub uuid: Uuid,
    /// Process-global monotonic texture id (upstream `_textureId ++`).
    pub id: u64,
    /// The name of the texture (default `""`).
    pub name: String,
    /// The data definition of the texture.
    pub source: TextureSource,
    /// An array holding user-defined mipmaps.
    pub mipmaps: Vec<Mipmap>,
    /// How the texture is applied to the object (default [`TextureMapping::Uv`]).
    pub mapping: TextureMapping,
    /// Lets you select the UV attribute to map the texture to: `0` for `uv`,
    /// `1` for `uv1`, `2` for `uv2`, `3` for `uv3` (default `0`).
    pub channel: u32,
    /// Counts how many times [`Texture::set_needs_update`] has been called
    /// with `true` (upstream `Texture#version`).
    pub version: u32,
    /// Whether the texture is flipped along the vertical axis when uploaded
    /// (default `true`).
    pub flip_y: bool,
    /// Whether the alpha channel is multiplied into the color channels on
    /// upload (default `false`).
    pub premultiply_alpha: bool,
    /// Alignment requirements for the start of each pixel row in memory:
    /// `1`, `2`, `4` or `8` (default `4`).
    pub unpack_alignment: u32,
    /// Textures containing color data should be annotated with
    /// [`ColorSpace::Srgb`] or [`ColorSpace::LinearSrgb`]
    /// (default [`ColorSpace::NoColorSpace`]).
    pub color_space: ColorSpace,
    /// How the texture is sampled when a texel covers less than one pixel
    /// (default [`TextureFilter::LinearMipmapLinear`]).
    pub min_filter: TextureFilter,
    /// How the texture is sampled when a texel covers more than one pixel
    /// (default [`TextureFilter::Linear`]).
    pub mag_filter: TextureFilter,
    /// Horizontal wrapping mode (default [`Wrapping::ClampToEdge`]).
    pub wrap_s: Wrapping,
    /// Vertical wrapping mode (default [`Wrapping::ClampToEdge`]).
    pub wrap_t: Wrapping,
    /// Number of samples taken along the axis through the pixel with the
    /// highest texel density (default `1.0`).
    pub anisotropy: f32,
    /// Whether to generate mipmaps (if possible) for the texture
    /// (default `true`).
    pub generate_mipmaps: bool,
    /// Overrides the default internal format derived from `format` + `type_`
    /// (default `None`).
    pub internal_format: Option<String>,
    /// User-defined data that should not hold references to functions
    /// (default `{}`).
    pub user_data: Value,
    /// The format of the texture (default [`PixelFormat::Rgba`]).
    pub format: PixelFormat,
    /// The data type of the texture (default [`PixelType::UnsignedByte`]).
    pub type_: PixelType,
    /// How much a single repetition of the texture is offset (default `(0, 0)`).
    pub offset: Vector2,
    /// How many times the texture is repeated across the surface
    /// (default `(1, 1)`).
    pub repeat: Vector2,
    /// The point around which rotation occurs (default `(0, 0)`).
    pub center: Vector2,
    /// How much the texture is rotated around the center point, in radians
    /// (default `0.0`).
    pub rotation: f32,
    /// Whether to update [`Texture::matrix`] from `offset` / `repeat` /
    /// `rotation` / `center` (default `true`).
    pub matrix_auto_update: bool,
    /// The UV-transformation matrix of the texture.
    pub matrix: Matrix3,
    /// Whether the renderer regenerates mipmaps automatically whenever the
    /// texture is uploaded, rendered to or copied into (default `true`).
    pub mipmaps_auto_update: bool,
    /// Partial-update ranges for data textures (upstream `updateRanges`).
    pub update_ranges: Vec<UpdateRange>,
    /// Whether the texture uses a normalized 16-bit integer format
    /// (default `false`).
    pub normalized: bool,
    /// Indicates whether the texture belongs to a render target
    /// (default `false`).
    pub is_render_target_texture: bool,
    /// Indicates if the texture should be handled like a texture array
    /// (default `false`).
    pub is_array_texture: bool,
    /// Counts how many times [`Texture::set_needs_pmrem_update`] has been
    /// called with `true` (default `0`).
    pub pmrem_version: u32,
    /// Whether this is a prefiltered cube environment map generated by
    /// `PMREMGenerator` (default `false`).
    pub is_pmrem_texture: bool,
    /// The `EventDispatcher` mixin (Three.js `Texture extends EventDispatcher`).
    /// Private: use the event methods on this struct.
    events: EventDispatcher,
}

impl Texture {
    /// The default image for all textures (upstream `Texture.DEFAULT_IMAGE`).
    ///
    /// Rust has no `null` image; an empty [`TextureData`] is the equivalent.
    pub const DEFAULT_IMAGE: TextureData = TextureData::Empty;

    /// The default mapping for all textures (upstream `Texture.DEFAULT_MAPPING`).
    pub const DEFAULT_MAPPING: TextureMapping = TextureMapping::Uv;

    /// The default anisotropy value for all textures
    /// (upstream `Texture.DEFAULT_ANISOTROPY`).
    pub const DEFAULT_ANISOTROPY: f32 = 1.0;

    /// Creates a new texture with the upstream default values.
    ///
    /// * `uuid` / `id` minted, `name = ""`, `source` empty
    /// * `mapping = Uv`, `channel = 0`, `version = 0`
    /// * `flip_y = true`, `premultiply_alpha = false`, `unpack_alignment = 4`
    /// * `color_space = NoColorSpace`
    /// * `min_filter = LinearMipmapLinear`, `mag_filter = Linear`
    /// * `wrap_s = wrap_t = ClampToEdge`, `anisotropy = 1.0`
    /// * `generate_mipmaps = true`, `mipmaps_auto_update = true`
    /// * `format = Rgba`, `type_ = UnsignedByte`, `internal_format = None`
    /// * `offset = (0, 0)`, `repeat = (1, 1)`, `center = (0, 0)`, `rotation = 0`
    /// * `matrix_auto_update = true`, `matrix = identity`
    /// * `normalized = false`, `is_render_target_texture = false`,
    ///   `is_array_texture = false`, `pmrem_version = 0`,
    ///   `is_pmrem_texture = false`, `user_data = {}`
    #[must_use]
    pub fn new() -> Self {
        Self {
            uuid: generate_uuid(),
            id: next_texture_id(),
            name: String::new(),
            source: TextureSource::new(),
            mipmaps: Vec::new(),
            mapping: Self::DEFAULT_MAPPING,
            channel: 0,
            version: 0,
            flip_y: true,
            premultiply_alpha: false,
            unpack_alignment: 4,
            color_space: ColorSpace::NoColorSpace,
            min_filter: TextureFilter::LinearMipmapLinear,
            mag_filter: TextureFilter::Linear,
            wrap_s: Wrapping::ClampToEdge,
            wrap_t: Wrapping::ClampToEdge,
            anisotropy: Self::DEFAULT_ANISOTROPY,
            generate_mipmaps: true,
            internal_format: None,
            user_data: Value::Object(Map::new()),
            format: PixelFormat::Rgba,
            type_: PixelType::UnsignedByte,
            offset: Vector2::new(0.0, 0.0),
            repeat: Vector2::new(1.0, 1.0),
            center: Vector2::new(0.0, 0.0),
            rotation: 0.0,
            matrix_auto_update: true,
            matrix: Matrix3::identity(),
            mipmaps_auto_update: true,
            update_ranges: Vec::new(),
            normalized: false,
            is_render_target_texture: false,
            is_array_texture: false,
            pmrem_version: 0,
            is_pmrem_texture: false,
            events: EventDispatcher::new(),
        }
    }

    /// Creates a new texture whose source data is `data`.
    ///
    /// Upstream `new Texture(image)` with `image` being the data definition.
    #[must_use]
    pub fn with_data(data: TextureData) -> Self {
        let mut texture = Self::new();
        texture.source.data = data;
        texture
    }

    /// Creates a new texture whose source data is the decoded `image`.
    #[must_use]
    pub fn with_image(image: Image) -> Self {
        Self::with_data(TextureData::Image(image))
    }

    /// Creates a new texture with the given `mapping`.
    #[must_use]
    pub fn with_mapping(mapping: TextureMapping) -> Self {
        let mut texture = Self::new();
        texture.mapping = mapping;
        texture
    }

    /// The width of the texture in pixels. Returns `0` for cube textures
    /// (whose image is an array) and when no image is set.
    ///
    /// Upstream `get width()`.
    #[must_use]
    pub fn width(&self) -> f32 {
        self.source.get_size().x
    }

    /// The height of the texture in pixels. Returns `0` for cube textures
    /// (whose image is an array) and when no image is set.
    ///
    /// Upstream `get height()`.
    #[must_use]
    pub fn height(&self) -> f32 {
        self.source.get_size().y
    }

    /// The depth of the texture in pixels, read from `image.depth`. Returns
    /// `0` if the image has no depth (cube / image / canvas / video sources).
    ///
    /// Upstream `get depth()`.
    #[must_use]
    pub fn depth(&self) -> f32 {
        self.source.get_size().z
    }

    /// The image object holding the texture data (upstream `get image()`).
    #[must_use]
    pub fn image(&self) -> &TextureData {
        &self.source.data
    }

    /// Replaces the image object holding the texture data
    /// (upstream `set image(value)`).
    pub fn set_image(&mut self, data: TextureData) {
        self.source.data = data;
    }

    /// Updates the texture transformation matrix from `offset`, `repeat`,
    /// `rotation` and `center`.
    ///
    /// Upstream `updateMatrix()`.
    pub fn update_matrix(&mut self) {
        let offset = self.offset;
        let repeat = self.repeat;
        let center = self.center;
        let rotation = self.rotation;
        self.matrix
            .set_uv_transform(offset.x, offset.y, repeat.x, repeat.y, rotation, center.x, center.y);
    }

    /// Adds a range of data in the data texture to be updated on the GPU.
    ///
    /// Update ranges assume four components per texel (RGBA) and each range
    /// must stay within a single row of the texture (upstream
    /// `addUpdateRange(start, count)`).
    pub fn add_update_range(&mut self, start: u32, count: u32) {
        self.update_ranges.push(UpdateRange { start, count });
    }

    /// Clears the update ranges (upstream `clearUpdateRanges()`).
    pub fn clear_update_ranges(&mut self) {
        self.update_ranges.clear();
    }

    /// Copies the values of `source` into this texture.
    ///
    /// Upstream `copy(source)`: every sampling / upload parameter is copied,
    /// the source is deep-cloned (upstream shares it by reference) and
    /// `version` is incremented. The UUID, id, event listeners,
    /// `update_ranges` and `pmrem_version` are intentionally **not** copied,
    /// matching upstream.
    ///
    /// Returns `self` for chaining.
    pub fn copy(&mut self, source: &Texture) -> &mut Self {
        self.name.clone_from(&source.name);
        self.source = source.source.clone();
        self.mipmaps.clone_from(&source.mipmaps);

        self.mapping = source.mapping;
        self.channel = source.channel;

        self.wrap_s = source.wrap_s;
        self.wrap_t = source.wrap_t;

        self.mag_filter = source.mag_filter;
        self.min_filter = source.min_filter;

        self.anisotropy = source.anisotropy;

        self.format = source.format;
        self.internal_format.clone_from(&source.internal_format);
        self.type_ = source.type_;
        self.normalized = source.normalized;

        self.offset = source.offset;
        self.repeat = source.repeat;
        self.center = source.center;
        self.rotation = source.rotation;

        self.matrix_auto_update = source.matrix_auto_update;
        self.matrix = source.matrix;

        self.generate_mipmaps = source.generate_mipmaps;
        self.mipmaps_auto_update = source.mipmaps_auto_update;
        self.premultiply_alpha = source.premultiply_alpha;
        self.flip_y = source.flip_y;
        self.unpack_alignment = source.unpack_alignment;
        self.color_space = source.color_space;

        self.is_render_target_texture = source.is_render_target_texture;
        self.is_pmrem_texture = source.is_pmrem_texture;
        self.is_array_texture = source.is_array_texture;

        self.user_data.clone_from(&source.user_data);

        self.version += 1;

        self
    }

    /// Sets the `needs_update` flag. When `value` is `true`, bumps
    /// [`Texture::version`] and flags the [`TextureSource`] for upload.
    ///
    /// Upstream `set needsUpdate(value)`:
    ///
    /// ```js
    /// set needsUpdate( value ) {
    ///     if ( value === true ) {
    ///         this.version ++;
    ///         this.source.needsUpdate = true;
    ///     }
    /// }
    /// ```
    pub fn set_needs_update(&mut self, value: bool) {
        if value {
            self.version += 1;
            self.source.set_needs_update(true);
        }
    }

    /// Shorthand for [`Texture::set_needs_update`] with `true`.
    pub fn mark_needs_update(&mut self) {
        self.set_needs_update(true);
    }

    /// Sets the `needsPMREMUpdate` flag. When `value` is `true`, bumps
    /// [`Texture::pmrem_version`] so the renderer regenerates the PMREM.
    ///
    /// Upstream `set needsPMREMUpdate(value)`.
    pub fn set_needs_pmrem_update(&mut self, value: bool) {
        if value {
            self.pmrem_version += 1;
        }
    }

    /// Shorthand for [`Texture::set_needs_pmrem_update`] with `true`.
    pub fn mark_needs_pmrem_update(&mut self) {
        self.set_needs_pmrem_update(true);
    }

    /// Transforms the given UV vector with the texture's UV transformation
    /// matrix, applying wrap modes and the `flip_y` inversion.
    ///
    /// Upstream `transformUv(uv)`:
    ///
    /// * non-UV mappings return the UV untouched;
    /// * the UV is transformed by [`Texture::matrix`];
    /// * out-of-range components are wrapped / clamped / mirrored according to
    ///   `wrap_s` / `wrap_t`;
    /// * finally `uv.y = 1 - uv.y` when `flip_y` is set.
    ///
    /// Returns `uv` for chaining.
    pub fn transform_uv<'a>(&self, uv: &'a mut Vector2) -> &'a mut Vector2 {
        if self.mapping != TextureMapping::Uv {
            return uv;
        }

        // `Vector2::apply_matrix3` takes `self` by value (three-math style).
        let transformed = (*uv).apply_matrix3(&self.matrix);
        *uv = transformed;

        if uv.x < 0.0 || uv.x > 1.0 {
            match self.wrap_s {
                Wrapping::Repeat => {
                    uv.x -= uv.x.floor();
                }
                Wrapping::ClampToEdge => {
                    uv.x = if uv.x < 0.0 { 0.0 } else { 1.0 };
                }
                Wrapping::MirroredRepeat => {
                    if (uv.x.floor() % 2.0).abs() == 1.0 {
                        uv.x = uv.x.ceil() - uv.x;
                    } else {
                        uv.x -= uv.x.floor();
                    }
                }
            }
        }

        if uv.y < 0.0 || uv.y > 1.0 {
            match self.wrap_t {
                Wrapping::Repeat => {
                    uv.y -= uv.y.floor();
                }
                Wrapping::ClampToEdge => {
                    uv.y = if uv.y < 0.0 { 0.0 } else { 1.0 };
                }
                Wrapping::MirroredRepeat => {
                    if (uv.y.floor() % 2.0).abs() == 1.0 {
                        uv.y = uv.y.ceil() - uv.y;
                    } else {
                        uv.y -= uv.y.floor();
                    }
                }
            }
        }

        if self.flip_y {
            uv.y = 1.0 - uv.y;
        }

        uv
    }

    /// Frees the GPU-related resources allocated by this texture.
    ///
    /// Dispatches a `"dispose"` event to every registered listener (upstream
    /// `dispose()`). Textures that belong to a render target are managed by
    /// the render target; calling this on such a texture only dispatches the
    /// event.
    pub fn dispose(&mut self) {
        let mut event = Event::new("dispose");
        self.events.dispatch_event(&mut event);
    }

    /// Serializes the texture into a JSON value (upstream `toJSON(meta)`).
    ///
    /// The output mirrors the upstream object shape: `metadata`, `uuid`,
    /// `name`, `image`, `mapping`, `channel`, `repeat`, `offset`, `center`,
    /// `rotation`, `wrap`, `format`, `internalFormat`, `type`, `normalized`,
    /// `colorSpace`, `minFilter`, `magFilter`, `anisotropy`, `flipY`,
    /// `generateMipmaps`, `mipmapsAutoUpdate`, `premultiplyAlpha`,
    /// `unpackAlignment` and (when non-empty) `userData`.
    ///
    /// The frozen contract's `TextureSource` has no `uuid` field, so `image`
    /// is `null` (upstream would emit the source UUID).
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut output = json!({
            "metadata": {
                "version": 4.7,
                "type": "Texture",
                "generator": "Texture.toJSON",
            },
            "uuid": self.uuid,
            "name": self.name,
            "image": Value::Null,
            "mapping": self.mapping.as_u32(),
            "channel": self.channel,
            "repeat": [self.repeat.x, self.repeat.y],
            "offset": [self.offset.x, self.offset.y],
            "center": [self.center.x, self.center.y],
            "rotation": self.rotation,
            "wrap": [self.wrap_s.as_u32(), self.wrap_t.as_u32()],
            "format": self.format.as_u32(),
            "internalFormat": self.internal_format,
            "type": self.type_.as_u32(),
            "normalized": self.normalized,
            "colorSpace": self.color_space.as_str(),
            "minFilter": self.min_filter.as_u32(),
            "magFilter": self.mag_filter.as_u32(),
            "anisotropy": self.anisotropy,
            "flipY": self.flip_y,
            "generateMipmaps": self.generate_mipmaps,
            "mipmapsAutoUpdate": self.mipmaps_auto_update,
            "premultiplyAlpha": self.premultiply_alpha,
            "unpackAlignment": self.unpack_alignment,
        });

        // Upstream only emits `userData` when it is a non-empty object
        // (`Object.keys(this.userData).length > 0`).
        if self
            .user_data
            .as_object()
            .is_some_and(|object| !object.is_empty())
        {
            output["userData"] = self.user_data.clone();
        }

        output
    }

    // ------------------------------------------------------------------
    // EventDispatcher mixin (Three.js `Texture extends EventDispatcher`)
    // ------------------------------------------------------------------

    /// Registers a listener for `event_type`; returns its [`ListenerId`].
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.events.add_event_listener(event_type, listener)
    }

    /// Returns `true` if listener `id` is registered for `event_type`.
    #[must_use]
    pub fn has_event_listener(&self, event_type: &str, id: ListenerId) -> bool {
        self.events.has_event_listener(event_type, id)
    }

    /// Returns `true` if at least one listener is registered for `event_type`.
    #[must_use]
    pub fn has_listeners(&self, event_type: &str) -> bool {
        self.events.has_listeners(event_type)
    }

    /// Removes listener `id` from `event_type`.
    pub fn remove_event_listener(&mut self, event_type: &str, id: ListenerId) -> bool {
        self.events.remove_event_listener(event_type, id)
    }

    /// Dispatches `event` to this texture's listeners.
    pub fn dispatch_event(&mut self, event: &mut Event) {
        self.events.dispatch_event(event);
    }
}

impl Default for Texture {
    /// Returns [`Texture::new`], i.e. the upstream default texture.
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Texture {
    /// Deep-clones the texture.
    ///
    /// Upstream `clone()` is `new this.constructor().copy(this)`, so the clone
    /// has `version == 1` (the fresh instance starts at `0` and `copy()`
    /// increments it) and a fresh event dispatcher with no listeners.
    fn clone(&self) -> Self {
        let mut texture = Self::new();
        let _ = texture.copy(self);
        texture
    }
}

impl PartialEq for Texture {
    /// Compares every public field except the identity fields (`uuid`, `id`)
    /// and the private event dispatcher.
    ///
    /// `uuid` and `id` are process-global identity values (every texture gets
    /// a fresh one), so they are excluded: two textures with identical
    /// parameters compare equal regardless of identity. This is what makes
    /// `assert_eq!(texture, Texture::default())` useful in tests.
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.source == other.source
            && self.mipmaps == other.mipmaps
            && self.mapping == other.mapping
            && self.channel == other.channel
            && self.version == other.version
            && self.flip_y == other.flip_y
            && self.premultiply_alpha == other.premultiply_alpha
            && self.unpack_alignment == other.unpack_alignment
            && self.color_space == other.color_space
            && self.min_filter == other.min_filter
            && self.mag_filter == other.mag_filter
            && self.wrap_s == other.wrap_s
            && self.wrap_t == other.wrap_t
            && self.anisotropy == other.anisotropy
            && self.generate_mipmaps == other.generate_mipmaps
            && self.internal_format == other.internal_format
            && self.user_data == other.user_data
            && self.format == other.format
            && self.type_ == other.type_
            && self.offset == other.offset
            && self.repeat == other.repeat
            && self.center == other.center
            && self.rotation == other.rotation
            && self.matrix_auto_update == other.matrix_auto_update
            && self.matrix == other.matrix
            && self.mipmaps_auto_update == other.mipmaps_auto_update
            && self.update_ranges == other.update_ranges
            && self.normalized == other.normalized
            && self.is_render_target_texture == other.is_render_target_texture
            && self.is_array_texture == other.is_array_texture
            && self.pmrem_version == other.pmrem_version
            && self.is_pmrem_texture == other.is_pmrem_texture
    }
}

#[allow(clippy::missing_fields_in_debug, reason = "the private `events` dispatcher is intentionally omitted")]
impl std::fmt::Debug for Texture {
    /// Formats the texture without the private event dispatcher.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("uuid", &self.uuid)
            .field("id", &self.id)
            .field("name", &self.name)
            .field("source", &self.source)
            .field("mipmaps", &self.mipmaps)
            .field("mapping", &self.mapping)
            .field("channel", &self.channel)
            .field("version", &self.version)
            .field("flip_y", &self.flip_y)
            .field("premultiply_alpha", &self.premultiply_alpha)
            .field("unpack_alignment", &self.unpack_alignment)
            .field("color_space", &self.color_space)
            .field("min_filter", &self.min_filter)
            .field("mag_filter", &self.mag_filter)
            .field("wrap_s", &self.wrap_s)
            .field("wrap_t", &self.wrap_t)
            .field("anisotropy", &self.anisotropy)
            .field("generate_mipmaps", &self.generate_mipmaps)
            .field("internal_format", &self.internal_format)
            .field("user_data", &self.user_data)
            .field("format", &self.format)
            .field("type_", &self.type_)
            .field("offset", &self.offset)
            .field("repeat", &self.repeat)
            .field("center", &self.center)
            .field("rotation", &self.rotation)
            .field("matrix_auto_update", &self.matrix_auto_update)
            .field("matrix", &self.matrix)
            .field("mipmaps_auto_update", &self.mipmaps_auto_update)
            .field("update_ranges", &self.update_ranges)
            .field("normalized", &self.normalized)
            .field("is_render_target_texture", &self.is_render_target_texture)
            .field("is_array_texture", &self.is_array_texture)
            .field("pmrem_version", &self.pmrem_version)
            .field("is_pmrem_texture", &self.is_pmrem_texture)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::Vector3;

    fn rgba(width: u32, height: u32) -> Image {
        Image::new_rgba8(width, height)
    }

    #[test]
    fn texture_default_values() {
        let texture = Texture::new();
        assert_eq!(texture.name, "");
        assert_eq!(texture.channel, 0);
        assert_eq!(texture.version, 0);
        assert_eq!(texture.mapping, TextureMapping::Uv);
        assert_eq!(texture.mapping, Texture::DEFAULT_MAPPING);
        assert!(texture.flip_y);
        assert!(!texture.premultiply_alpha);
        assert_eq!(texture.unpack_alignment, 4);
        assert_eq!(texture.color_space, ColorSpace::NoColorSpace);
        assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
        assert_eq!(texture.mag_filter, TextureFilter::Linear);
        assert_eq!(texture.wrap_s, Wrapping::ClampToEdge);
        assert_eq!(texture.wrap_t, Wrapping::ClampToEdge);
        assert_eq!(texture.anisotropy, Texture::DEFAULT_ANISOTROPY);
        assert_eq!(texture.anisotropy, 1.0);
        assert!(texture.generate_mipmaps);
        assert!(texture.mipmaps_auto_update);
        assert_eq!(texture.internal_format, None);
        assert_eq!(texture.mipmaps.len(), 0);
        assert_eq!(texture.update_ranges.len(), 0);
        assert_eq!(texture.format, PixelFormat::Rgba);
        assert_eq!(texture.type_, PixelType::UnsignedByte);
        assert_eq!(texture.offset, Vector2::new(0.0, 0.0));
        assert_eq!(texture.repeat, Vector2::new(1.0, 1.0));
        assert_eq!(texture.center, Vector2::new(0.0, 0.0));
        assert_eq!(texture.rotation, 0.0);
        assert!(texture.matrix_auto_update);
        assert!(!texture.normalized);
        assert!(!texture.is_render_target_texture);
        assert!(!texture.is_array_texture);
        assert_eq!(texture.pmrem_version, 0);
        assert!(!texture.is_pmrem_texture);
        assert!(texture.user_data.as_object().is_some_and(Map::is_empty));
        assert!(texture.source.data.is_empty());
        assert_eq!(texture.source.version, 0);
        assert_eq!(texture.width(), 0.0);
        assert_eq!(texture.height(), 0.0);
        assert_eq!(texture.depth(), 0.0);
        assert_eq!(texture, Texture::default());
    }

    #[test]
    fn texture_flip_y_premultiply_alpha() {
        let mut texture = Texture::new();
        assert!(texture.flip_y);
        assert!(!texture.premultiply_alpha);

        texture.flip_y = false;
        texture.premultiply_alpha = true;
        assert!(!texture.flip_y);
        assert!(texture.premultiply_alpha);
    }

    #[test]
    fn texture_color_space() {
        let mut texture = Texture::new();
        assert_eq!(texture.color_space, ColorSpace::NoColorSpace);
        assert_eq!(texture.color_space.as_str(), "");

        texture.color_space = ColorSpace::Srgb;
        assert_eq!(texture.color_space, ColorSpace::Srgb);
        assert_eq!(texture.color_space.as_str(), "srgb");

        texture.color_space = ColorSpace::LinearSrgb;
        assert_eq!(texture.color_space.as_str(), "srgb-linear");
    }

    #[test]
    fn texture_min_mag_filter() {
        let mut texture = Texture::new();
        assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
        assert_eq!(texture.mag_filter, TextureFilter::Linear);

        texture.min_filter = TextureFilter::Nearest;
        texture.mag_filter = TextureFilter::NearestMipmapLinear;
        assert_eq!(texture.min_filter, TextureFilter::Nearest);
        assert_eq!(texture.mag_filter, TextureFilter::NearestMipmapLinear);
    }

    #[test]
    fn texture_wrap_s_t() {
        let mut texture = Texture::new();
        assert_eq!(texture.wrap_s, Wrapping::ClampToEdge);
        assert_eq!(texture.wrap_t, Wrapping::ClampToEdge);

        texture.wrap_s = Wrapping::Repeat;
        texture.wrap_t = Wrapping::MirroredRepeat;
        assert_eq!(texture.wrap_s, Wrapping::Repeat);
        assert_eq!(texture.wrap_t, Wrapping::MirroredRepeat);
    }

    #[test]
    fn texture_anisotropy_mipmaps() {
        let mut texture = Texture::new();
        assert_eq!(texture.anisotropy, 1.0);
        assert!(texture.generate_mipmaps);

        texture.anisotropy = 16.0;
        texture.generate_mipmaps = false;
        assert_eq!(texture.anisotropy, 16.0);
        assert!(!texture.generate_mipmaps);

        texture.mipmaps.push(Mipmap {
            width: 2,
            height: 2,
            data: vec![0u8; 16],
        });
        assert_eq!(texture.mipmaps.len(), 1);
        assert_eq!(texture.mipmaps[0].width, 2);
    }

    #[test]
    fn texture_clone() {
        // Upstream clone() = new Texture().copy(this): version == 1 always.
        let mut original = Texture::with_image(rgba(4, 4));
        original.name = "albedo".to_string();
        original.flip_y = false;
        original.anisotropy = 8.0;
        original.color_space = ColorSpace::Srgb;
        original.mipmaps.push(Mipmap {
            width: 2,
            height: 2,
            data: vec![1u8; 16],
        });
        original.user_data = json!({ "slot": 0 });
        original.mark_needs_update();
        assert_eq!(original.version, 1);

        let cloned = original.clone();
        assert_eq!(cloned.version, 1);
        assert_eq!(cloned.name, "albedo");
        assert!(!cloned.flip_y);
        assert_eq!(cloned.anisotropy, 8.0);
        assert_eq!(cloned.color_space, ColorSpace::Srgb);
        assert_eq!(cloned.mipmaps.len(), 1);
        assert_eq!(cloned.user_data, json!({ "slot": 0 }));
        assert_eq!(cloned.source, original.source);
        assert_eq!(cloned.width(), 4.0);
        assert_eq!(cloned.height(), 4.0);

        // The clone is independent: mutating it does not touch the original.
        let mut cloned = cloned;
        cloned.name = "clone".to_string();
        assert_eq!(original.name, "albedo");

        // UUIDs are unique per instance.
        assert_ne!(cloned.uuid, original.uuid);
    }

    #[test]
    fn texture_copy_increments_version_and_skips_uuid() {
        let mut target = Texture::new();
        let source = Texture::new();
        let source_uuid = source.uuid.clone();
        let target_uuid = target.uuid.clone();

        let _ = target.copy(&source);
        assert_eq!(target.version, 1);
        assert_eq!(target.uuid, target_uuid);
        assert_ne!(target.uuid, source_uuid);
        assert_eq!(target.source, source.source);
    }

    #[test]
    fn texture_transform_uv_clamp_and_flip() {
        let texture = Texture::new(); // ClampToEdge + flipY
        let mut uv = Vector2::new(2.0, -1.0);
        let _ = texture.transform_uv(&mut uv);
        // x > 1 clamps to 1; y < 0 clamps to 0; flipY: y = 1 - 0 = 1.
        assert_eq!(uv, Vector2::new(1.0, 1.0));

        let mut uv = Vector2::new(0.5, 0.5);
        let _ = texture.transform_uv(&mut uv);
        // In range: no wrap; flipY still applies.
        assert_eq!(uv, Vector2::new(0.5, 0.5));
    }

    #[test]
    fn texture_transform_uv_repeat() {
        let mut texture = Texture::new();
        texture.wrap_s = Wrapping::Repeat;
        texture.wrap_t = Wrapping::Repeat;
        texture.flip_y = false;

        let mut uv = Vector2::new(2.25, -0.5);
        let _ = texture.transform_uv(&mut uv);
        assert!((uv.x - 0.25).abs() < 1e-6);
        assert!((uv.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn texture_transform_uv_mirrored_repeat() {
        let mut texture = Texture::new();
        texture.wrap_s = Wrapping::MirroredRepeat;
        texture.wrap_t = Wrapping::MirroredRepeat;
        texture.flip_y = false;

        // floor(1.25) % 2 == 1 -> ceil(1.25) - 1.25 == 0.75
        let mut uv = Vector2::new(1.25, 1.25);
        let _ = texture.transform_uv(&mut uv);
        assert!((uv.x - 0.75).abs() < 1e-6);
        assert!((uv.y - 0.75).abs() < 1e-6);

        // floor(2.25) % 2 == 0 -> 2.25 - 2 == 0.25
        let mut uv = Vector2::new(2.25, 2.25);
        let _ = texture.transform_uv(&mut uv);
        assert!((uv.x - 0.25).abs() < 1e-6);
        assert!((uv.y - 0.25).abs() < 1e-6);

        // Negative: floor(-0.5) % 2 == -1, abs == 1 -> ceil(-0.5) - (-0.5) == 0.5
        let mut uv = Vector2::new(-0.5, -0.5);
        let _ = texture.transform_uv(&mut uv);
        assert!((uv.x - 0.5).abs() < 1e-6);
        assert!((uv.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn texture_transform_uv_non_uv_mapping_is_noop() {
        let texture = Texture::with_mapping(TextureMapping::CubeReflection);
        let mut uv = Vector2::new(2.0, -1.0);
        let _ = texture.transform_uv(&mut uv);
        assert_eq!(uv, Vector2::new(2.0, -1.0));
    }

    #[test]
    fn texture_transform_uv_applies_matrix() {
        let mut texture = Texture::new();
        texture.repeat = Vector2::new(2.0, 3.0);
        texture.wrap_t = Wrapping::Repeat;
        texture.update_matrix();
        texture.flip_y = false;

        // matrix = setUvTransform(0, 0, 2, 3, 0, 0, 0) scales UV by (2, 3).
        let mut uv = Vector2::new(0.5, 0.5);
        let _ = texture.transform_uv(&mut uv);
        // x = 1.0 (not > 1, no wrap); y = 1.5 -> Repeat wraps to 0.5.
        assert!((uv.x - 1.0).abs() < 1e-6);
        assert!((uv.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn texture_update_matrix() {
        let mut texture = Texture::new();
        texture.offset = Vector2::new(0.1, 0.2);
        texture.repeat = Vector2::new(2.0, 3.0);
        texture.rotation = 0.0;
        texture.center = Vector2::new(0.5, 0.5);
        texture.update_matrix();

        // setUvTransform( tx, ty, sx, sy, rotation, cx, cy ) with rotation 0:
        //   [ sx, 0, -sx*cx + cx + tx ]   [ 2, 0, -1 + 0.5 + 0.1 = -0.4 ]
        //   [ 0, sy, -sy*(-0*cx + cy) + cy + ty ] = [ 0, 3, -1.5 + 0.5 + 0.2 = -0.8 ]
        //   [ 0, 0, 1 ]
        let e = texture.matrix.elements;
        assert!((e[0] - 2.0).abs() < 1e-6);
        assert!((e[4] - 3.0).abs() < 1e-6);
        assert!((e[6] - -0.4).abs() < 1e-4);
        assert!((e[7] - -0.8).abs() < 1e-4);
        assert!((e[8] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn texture_add_clear_update_ranges() {
        let mut texture = Texture::new();
        texture.add_update_range(0, 16);
        texture.add_update_range(16, 32);
        assert_eq!(texture.update_ranges.len(), 2);
        assert_eq!(texture.update_ranges[0], UpdateRange { start: 0, count: 16 });
        assert_eq!(texture.update_ranges[1], UpdateRange { start: 16, count: 32 });

        texture.clear_update_ranges();
        assert_eq!(texture.update_ranges.len(), 0);
    }

    #[test]
    fn texture_set_needs_update_bumps_texture_and_source() {
        let mut texture = Texture::new();
        texture.set_needs_update(true);
        assert_eq!(texture.version, 1);
        assert_eq!(texture.source.version, 1);
        assert!(texture.source.needs_update);

        texture.set_needs_update(true);
        assert_eq!(texture.version, 2);
        assert_eq!(texture.source.version, 2);

        // false never bumps either counter.
        texture.set_needs_update(false);
        assert_eq!(texture.version, 2);
        assert_eq!(texture.source.version, 2);

        texture.mark_needs_update();
        assert_eq!(texture.version, 3);
        assert_eq!(texture.source.version, 3);
    }

    #[test]
    fn texture_set_needs_pmrem_update() {
        let mut texture = Texture::new();
        assert_eq!(texture.pmrem_version, 0);
        texture.set_needs_pmrem_update(true);
        assert_eq!(texture.pmrem_version, 1);
        texture.set_needs_pmrem_update(false);
        assert_eq!(texture.pmrem_version, 1);
        texture.mark_needs_pmrem_update();
        assert_eq!(texture.pmrem_version, 2);
    }

    #[test]
    fn texture_image_getter_setter() {
        let mut texture = Texture::new();
        assert!(texture.image().is_empty());

        texture.set_image(TextureData::Image(rgba(8, 6)));
        assert_eq!(texture.image().size(), (8, 6, 0));
        assert_eq!(texture.width(), 8.0);
        assert_eq!(texture.height(), 6.0);
        assert_eq!(texture.depth(), 0.0);

        texture.set_image(TextureData::Data(vec![0u8; 32]));
        assert_eq!(texture.image().as_data(), Some(&[0u8; 32][..]));
        assert_eq!(texture.width(), 0.0);
    }

    #[test]
    fn texture_with_constructors() {
        let image = rgba(2, 2);
        let texture = Texture::with_image(image.clone());
        assert_eq!(texture.image().as_image(), Some(&image));

        let data = Texture::with_data(TextureData::Data(vec![0u8; 4]));
        assert!(data.image().as_data().is_some());

        let mapped = Texture::with_mapping(TextureMapping::CubeReflection);
        assert_eq!(mapped.mapping, TextureMapping::CubeReflection);
    }

    #[test]
    fn texture_dispose_event() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut texture = Texture::new();
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);
        let id = texture.add_event_listener("dispose", move |event| {
            assert_eq!(event.event_type(), "dispose");
            let _ = c.fetch_add(1, Ordering::SeqCst);
        });

        assert!(texture.has_event_listener("dispose", id));
        assert!(texture.has_listeners("dispose"));
        texture.dispose();
        assert_eq!(count.load(Ordering::SeqCst), 1);

        assert!(texture.remove_event_listener("dispose", id));
        texture.dispose();
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn texture_dispatch_event() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut texture = Texture::new();
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);
        let _ = texture.add_event_listener("change", move |_event| {
            let _ = c.fetch_add(1, Ordering::SeqCst);
        });
        let mut event = Event::new("change");
        texture.dispatch_event(&mut event);
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn texture_to_json() {
        let mut texture = Texture::new();
        texture.name = "albedo".to_string();
        texture.repeat = Vector2::new(2.0, 3.0);
        texture.offset = Vector2::new(0.1, 0.2);
        texture.center = Vector2::new(0.5, 0.5);
        texture.rotation = 0.25;
        texture.wrap_s = Wrapping::Repeat;
        texture.wrap_t = Wrapping::MirroredRepeat;
        texture.min_filter = TextureFilter::Nearest;
        texture.mag_filter = TextureFilter::Linear;
        texture.anisotropy = 4.0;
        texture.flip_y = false;
        texture.generate_mipmaps = false;
        texture.premultiply_alpha = true;
        texture.unpack_alignment = 1;
        texture.color_space = ColorSpace::Srgb;
        texture.user_data = json!({ "slot": 1 });

        let value = texture.to_json();
        let object = value.as_object().expect("texture JSON is an object");

        assert_eq!(object["metadata"]["version"], 4.7);
        assert_eq!(object["metadata"]["type"], "Texture");
        assert_eq!(object["metadata"]["generator"], "Texture.toJSON");
        assert_eq!(object["uuid"], texture.uuid);
        assert_eq!(object["name"], "albedo");
        assert!(object["image"].is_null());
        assert_eq!(object["mapping"], 300);
        assert_eq!(object["channel"], 0);
        assert_eq!(object["repeat"], json!([2.0, 3.0]));
        // f32 components serialize as their exact f64 widening.
        assert_eq!(object["offset"], json!([0.1f32, 0.2f32]));
        assert_eq!(object["center"], json!([0.5, 0.5]));
        assert_eq!(object["rotation"], 0.25);
        assert_eq!(object["wrap"], json!([1000, 1002]));
        assert_eq!(object["format"], 1023);
        assert!(object["internalFormat"].is_null());
        assert_eq!(object["type"], 1009);
        assert_eq!(object["normalized"], false);
        assert_eq!(object["colorSpace"], "srgb");
        assert_eq!(object["minFilter"], 1003);
        assert_eq!(object["magFilter"], 1006);
        assert_eq!(object["anisotropy"], 4.0);
        assert_eq!(object["flipY"], false);
        assert_eq!(object["generateMipmaps"], false);
        assert_eq!(object["mipmapsAutoUpdate"], true);
        assert_eq!(object["premultiplyAlpha"], true);
        assert_eq!(object["unpackAlignment"], 1);
        assert_eq!(object["userData"], json!({ "slot": 1 }));

        // Empty userData is omitted (upstream `Object.keys(userData).length > 0`).
        let empty = Texture::new();
        let empty_json = empty.to_json();
        let empty_object = empty_json.as_object().expect("object");
        assert!(empty_object.get("userData").is_none());
    }

    #[test]
    fn texture_id_is_unique_and_monotonic() {
        let a = Texture::new();
        let b = Texture::new();
        let c = Texture::new();
        assert_ne!(a.id, b.id);
        assert_ne!(b.id, c.id);
        assert_ne!(a.id, c.id);
        // Monotonic within this process (upstream `_textureId ++`).
        assert!(b.id > a.id);
        assert!(c.id > b.id);
    }

    #[test]
    fn texture_uuid_is_well_formed() {
        let texture = Texture::new();
        assert_eq!(texture.uuid.len(), 36);
        assert_eq!(texture.uuid.matches('-').count(), 4);
    }

    #[test]
    fn texture_enum_roundtrip() {
        // Every enum variant maps to its upstream numeric constant and back.
        let filters = [
            TextureFilter::Nearest,
            TextureFilter::NearestMipmapNearest,
            TextureFilter::NearestMipmapLinear,
            TextureFilter::Linear,
            TextureFilter::LinearMipmapNearest,
            TextureFilter::LinearMipmapLinear,
        ];
        for filter in filters {
            assert_eq!(TextureFilter::from_u32(filter.as_u32()), Some(filter));
            assert_eq!(u32::from(filter), filter.as_u32());
        }
        assert_eq!(TextureFilter::from_u32(0), None);

        let wrappings = [
            Wrapping::Repeat,
            Wrapping::ClampToEdge,
            Wrapping::MirroredRepeat,
        ];
        for wrapping in wrappings {
            assert_eq!(Wrapping::from_u32(wrapping.as_u32()), Some(wrapping));
            assert_eq!(u32::from(wrapping), wrapping.as_u32());
        }
        assert_eq!(Wrapping::from_u32(0), None);

        let mappings = [
            TextureMapping::Uv,
            TextureMapping::CubeReflection,
            TextureMapping::CubeRefraction,
            TextureMapping::EquirectangularReflection,
            TextureMapping::EquirectangularRefraction,
        ];
        for mapping in mappings {
            assert_eq!(TextureMapping::from_u32(mapping.as_u32()), Some(mapping));
            assert_eq!(u32::from(mapping), mapping.as_u32());
        }
        assert_eq!(TextureMapping::from_u32(0), None);

        let formats = [
            PixelFormat::Alpha,
            PixelFormat::Rgb,
            PixelFormat::Rgba,
            PixelFormat::Depth,
            PixelFormat::DepthStencil,
            PixelFormat::Red,
            PixelFormat::RedInteger,
            PixelFormat::Rg,
            PixelFormat::RgInteger,
            PixelFormat::RgbInteger,
            PixelFormat::RgbaInteger,
        ];
        for format in formats {
            assert_eq!(PixelFormat::from_u32(format.as_u32()), Some(format));
            assert_eq!(u32::from(format), format.as_u32());
        }
        assert_eq!(PixelFormat::from_u32(0), None);

        let types = [
            PixelType::UnsignedByte,
            PixelType::Byte,
            PixelType::Short,
            PixelType::UnsignedShort,
            PixelType::Int,
            PixelType::UnsignedInt,
            PixelType::Float,
            PixelType::HalfFloat,
            PixelType::UnsignedShort4444,
            PixelType::UnsignedShort5551,
            PixelType::UnsignedInt248,
            PixelType::UnsignedInt5999,
            PixelType::UnsignedInt101111,
        ];
        for pixel_type in types {
            assert_eq!(PixelType::from_u32(pixel_type.as_u32()), Some(pixel_type));
            assert_eq!(u32::from(pixel_type), pixel_type.as_u32());
        }
        assert_eq!(PixelType::from_u32(0), None);
    }

    #[test]
    fn texture_enum_values_match_three_core_constants() {
        // The enums must stay in lock-step with three-core's numeric constants.
        use three_core::{
            AlphaFormat, ClampToEdgeWrapping, CubeReflectionMapping, DepthFormat,
            DepthStencilFormat, EquirectangularReflectionMapping,
            EquirectangularRefractionMapping, HalfFloatType, LinearFilter,
            LinearMipmapLinearFilter, MirroredRepeatWrapping, NearestFilter,
            RedFormat, RepeatWrapping, RGBAFormat, RGFormat, UnsignedByteType,
            UVMapping,
        };

        assert_eq!(TextureMapping::Uv.as_u32(), UVMapping);
        assert_eq!(TextureMapping::CubeReflection.as_u32(), CubeReflectionMapping);
        assert_eq!(
            TextureMapping::EquirectangularReflection.as_u32(),
            EquirectangularReflectionMapping
        );
        assert_eq!(
            TextureMapping::EquirectangularRefraction.as_u32(),
            EquirectangularRefractionMapping
        );

        assert_eq!(Wrapping::Repeat.as_u32(), RepeatWrapping);
        assert_eq!(Wrapping::ClampToEdge.as_u32(), ClampToEdgeWrapping);
        assert_eq!(Wrapping::MirroredRepeat.as_u32(), MirroredRepeatWrapping);

        assert_eq!(TextureFilter::Nearest.as_u32(), NearestFilter);
        assert_eq!(TextureFilter::Linear.as_u32(), LinearFilter);
        assert_eq!(
            TextureFilter::LinearMipmapLinear.as_u32(),
            LinearMipmapLinearFilter
        );

        assert_eq!(PixelFormat::Alpha.as_u32(), AlphaFormat);
        assert_eq!(PixelFormat::Rgba.as_u32(), RGBAFormat);
        assert_eq!(PixelFormat::Depth.as_u32(), DepthFormat);
        assert_eq!(PixelFormat::DepthStencil.as_u32(), DepthStencilFormat);
        assert_eq!(PixelFormat::Red.as_u32(), RedFormat);
        assert_eq!(PixelFormat::Rg.as_u32(), RGFormat);

        assert_eq!(PixelType::UnsignedByte.as_u32(), UnsignedByteType);
        assert_eq!(PixelType::HalfFloat.as_u32(), HalfFloatType);
    }

    #[test]
    fn texture_debug_and_send_sync() {
        // Debug must not expose the private event dispatcher internals.
        let texture = Texture::new();
        let debug = format!("{texture:?}");
        assert!(debug.contains("Texture"));
        assert!(debug.contains("uuid"));

        // Textures are inserted into `World` as `Send + Sync` resources.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Texture>();
        assert_send_sync::<Mipmap>();
        assert_send_sync::<UpdateRange>();
        assert_send_sync::<TextureData>();
        assert_send_sync::<TextureSource>();
    }

    #[test]
    fn texture_source_version_through_texture() {
        // The task note: `TextureSource::needs_update` bumps version.
        let mut texture = Texture::new();
        assert_eq!(texture.source.version, 0);
        texture.source.mark_needs_update();
        assert_eq!(texture.source.version, 1);
        // Texture.version is unaffected by direct source mutation.
        assert_eq!(texture.version, 0);
    }

    #[test]
    fn texture_get_size_into_vector3() {
        let texture = Texture::with_image(rgba(5, 7));
        let mut target = Vector3::new(-1.0, -1.0, -1.0);
        let _ = texture.source.get_size_into(&mut target);
        assert_eq!(target, Vector3::new(5.0, 7.0, 0.0));
    }
}
