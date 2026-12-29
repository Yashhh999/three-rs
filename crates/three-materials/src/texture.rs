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
//! * **`uuid`** is the crate-canonical [`Uuid`](three_core::Uuid)
//!   (a `Copy` 128-bit newtype), minted by
//!   [`Uuid::generate`](three_core::Uuid::generate). **`id`** is a
//!   process-global monotonic `u64` (upstream `_textureId ++`), implemented
//!   with an `AtomicU64` so no `unsafe` is needed.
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
//! # PMREM & HDR mipmap generation
//!
//! This module also hosts the CPU-side environment-map pipeline required for
//! split-sum image-based lighting:
//!
//! * [`generate_hdr_mipmaps`] / [`HdrMipmap`] build a full mip chain for raw
//!   `f32` texel data, preserving HDR radiance values greater than `1.0`.
//! * [`PmremGenerator`] generates a Prefiltered Mipmap Radiance Environment
//!   Map (upstream `src/extras/PMREMGenerator.js`) from an equirectangular or
//!   cubemap source. The result, [`PmremTexture`], is a six-faced cube whose
//!   mip levels store GGX-filtered radiance at increasing roughness — level 0
//!   is a mirror, the last level is roughness 1.
//! * [`PmremTexture::roughness_to_lod`] / [`PmremGenerator::lod_to_roughness`]
//!   expose the roughness ↔ mip mapping used by the PBR shader.
//! * [`ggx_convolution`], [`ggx_integration`] and [`spherical_gaussian_blur`]
//!   are the public CPU reference kernels (Heitz 2018 VNDF importance
//!   sampling, the rough-level texel integration, and the `fromScene` Gaussian
//!   blur). They mirror the WGSL functions used to build the PMREM atlas.
//!
//! The generator is renderer-free: where upstream renders shaders into a cube
//! render target, this port evaluates the same math per texel on the CPU.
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
// 1:1 JS parity: upstream `Math.abs(Math.floor(uv.x) % 2) === 1` compares
// exact integer-valued floats; a margin would change the behaviour.
#![allow(
    clippy::float_cmp,
    reason = "1:1 JS parity: Math.abs(Math.floor(uv.x) % 2) === 1"
)]

use std::f32::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};
use three_core::{Event, EventDispatcher, ListenerId, Uuid};
use three_math::{ColorSpace, Matrix3, Vector2, Vector3, floor_power_of_two};

use crate::cube_texture::CubeTexture;
use crate::texture_source::{Image, TextureData, TextureSource};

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
            uuid: Uuid::generate(),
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
        self.matrix.set_uv_transform(
            offset.x, offset.y, repeat.x, repeat.y, rotation, center.x, center.y,
        );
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

    /// Generates an HDR (floating-point) mipmap chain from this texture's image.
    ///
    /// The image is converted to RGB `f32` and passed to
    /// [`generate_hdr_mipmaps`]. Returns [`TextureError::EmptyTexture`] when
    /// the source carries no image data (e.g. a [`CubeTexture`] or a data
    /// texture).
    ///
    /// ```
    /// use three_materials::Texture;
    ///
    /// let texture = Texture::with_image(image::DynamicImage::new_rgba8(4, 4));
    /// let mipmaps = texture.generate_hdr_mipmaps().expect("image texture");
    /// assert_eq!(mipmaps.len(), 3); // 4x4 -> 2x2 -> 1x1
    /// ```
    pub fn generate_hdr_mipmaps(&self) -> Result<Vec<HdrMipmap>, TextureError> {
        match &self.source.data {
            TextureData::Image(image) => {
                let rgb = image.to_rgb32f();
                generate_hdr_mipmaps(rgb.as_raw(), rgb.width(), rgb.height(), 3)
            }
            _ => Err(TextureError::EmptyTexture),
        }
    }

    /// Generates a PMREM from this texture (equirectangular mapping).
    ///
    /// Convenience for `PmremGenerator::new().from_equirectangular(self)`.
    /// Cube-mapped textures carry no 2D image data and return
    /// [`TextureError::EmptyTexture`]; use [`PmremGenerator::from_cubemap`]
    /// with a [`CubeTexture`] instead.
    ///
    /// ```
    /// use three_materials::Texture;
    ///
    /// let empty = Texture::new();
    /// assert_eq!(
    ///     empty.generate_pmrem().unwrap_err(),
    ///     three_materials::TextureError::EmptyTexture
    /// );
    /// ```
    pub fn generate_pmrem(&self) -> Result<PmremTexture, TextureError> {
        PmremGenerator::new().from_equirectangular(self)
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
            "uuid": self.uuid.to_string(),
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
        texture.copy(self);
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

#[allow(
    clippy::missing_fields_in_debug,
    reason = "the private `events` dispatcher is intentionally omitted"
)]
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

// ============================================================================
// HDR mipmap generation
// ============================================================================

/// A single mipmap level of an HDR (floating-point) texture.
///
/// Unlike [`Mipmap`] (which stores `u8` texels for LDR textures), an
/// [`HdrMipmap`] stores `f32` texels so HDR radiance values greater than `1.0`
/// survive the downsample. The texel layout is `channels` consecutive `f32`
/// values per texel, row-major, with no padding.
///
/// ```
/// use three_materials::HdrMipmap;
///
/// let mipmap = HdrMipmap { width: 2, height: 2, data: vec![1.0f32; 12] };
/// assert_eq!(mipmap.data.len(), 12); // 2x2 texels, 3 channels
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HdrMipmap {
    /// Width of this mipmap level in texels.
    pub width: u32,
    /// Height of this mipmap level in texels.
    pub height: u32,
    /// Raw `f32` texel data: `width * height * channels` values, row-major.
    pub data: Vec<f32>,
}

/// Errors raised by HDR mipmap generation and PMREM generation.
///
/// ```
/// use three_materials::{generate_hdr_mipmaps, TextureError};
///
/// let err = generate_hdr_mipmaps(&[0.0f32; 4], 2, 2, 3).unwrap_err();
/// assert_eq!(
///     err,
///     TextureError::DataLengthMismatch {
///         expected: 12,
///         actual: 4,
///         width: 2,
///         height: 2,
///         channels: 3,
///     }
/// );
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TextureError {
    /// The flat data buffer does not match `width * height * channels`.
    #[error(
        "texture data length mismatch: expected {expected} floats ({width}x{height}x{channels}), got {actual}"
    )]
    DataLengthMismatch {
        /// Expected number of `f32` values.
        expected: usize,
        /// Actual number of `f32` values.
        actual: usize,
        /// Texture width in texels.
        width: u32,
        /// Texture height in texels.
        height: u32,
        /// Channels per texel.
        channels: u32,
    },
    /// The channel count is not one of `1`, `2`, `3`, `4`.
    #[error("unsupported channel count {0}: expected 1, 2, 3 or 4")]
    UnsupportedChannels(u32),
    /// The texture has no image data to generate from.
    #[error("texture has no image data (required for mipmap / PMREM generation)")]
    EmptyTexture,
    /// A dimension is zero, or a cube face size is not a positive power of two.
    #[error("invalid size {0}: dimensions must be non-zero and cube face sizes a power of two")]
    InvalidSize(u32),
    /// The equirectangular width is too small to derive a cube face size.
    #[error("equirectangular width must be at least 4, got {0}")]
    InvalidEquirectWidth(u32),
    /// A cubemap must have exactly six faces.
    #[error("cubemap must have exactly 6 faces, got {0}")]
    InvalidCubeFaces(usize),
    /// A cubemap face must be square.
    #[error("cubemap faces must be square, got {0}x{1}")]
    NonSquareFace(u32, u32),
    /// Cubemap faces must all share the same size.
    #[error("cubemap face size mismatch: expected {expected}x{expected}, got {actual}x{actual}")]
    FaceSizeMismatch {
        /// The size of the first face.
        expected: u32,
        /// The size of a later face.
        actual: u32,
    },
}

/// Generates a complete HDR (floating-point) mipmap chain.
///
/// Level 0 is a copy of `data`; every subsequent level is produced by a 2×2
/// area-weighted box filter that halves each dimension (clamped to a minimum
/// of 1×1). The chain therefore contains `floor(log2(max(width, height))) + 1`
/// levels and always terminates at 1×1.
///
/// Unlike [`generate_mipmaps`](crate::prelude::generate_mipmaps) — which
/// operates on `image::DynamicImage` and stores `u8` texels — this function
/// works on raw `f32` texels, so HDR radiance values greater than `1.0` are
/// preserved (no clamping, no sRGB conversion). The filter is the CPU
/// equivalent of the GPU's `generateMipmap` box downsample.
///
/// `channels` is the number of `f32` components per texel (`1` = R, `2` = RG,
/// `3` = RGB, `4` = RGBA) and must be constant across the chain.
///
/// ```
/// use three_materials::generate_hdr_mipmaps;
///
/// let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
/// let mipmaps = generate_hdr_mipmaps(&data, 2, 2, 3).unwrap();
/// assert_eq!(mipmaps.len(), 2);
/// assert_eq!((mipmaps[0].width, mipmaps[0].height), (2, 2));
/// assert_eq!((mipmaps[1].width, mipmaps[1].height), (1, 1));
/// // 2x2 box average of the four RGB texels.
/// assert_eq!(mipmaps[1].data, vec![5.5, 6.5, 7.5]);
/// ```
pub fn generate_hdr_mipmaps(
    data: &[f32],
    width: u32,
    height: u32,
    channels: u32,
) -> Result<Vec<HdrMipmap>, TextureError> {
    if channels == 0 || channels > 4 {
        return Err(TextureError::UnsupportedChannels(channels));
    }

    if width == 0 || height == 0 {
        return Err(TextureError::InvalidSize(if width == 0 {
            width
        } else {
            height
        }));
    }

    let expected = width as usize * height as usize * channels as usize;
    if data.len() != expected {
        return Err(TextureError::DataLengthMismatch {
            expected,
            actual: data.len(),
            width,
            height,
            channels,
        });
    }

    let mut mipmaps = Vec::new();
    let mut current = HdrMipmap {
        width,
        height,
        data: data.to_vec(),
    };
    loop {
        let next = if current.width <= 1 && current.height <= 1 {
            None
        } else {
            Some(downsample_hdr(&current, channels))
        };
        mipmaps.push(current);
        match next {
            Some(level) => current = level,
            None => break,
        }
    }

    Ok(mipmaps)
}

/// Halves one HDR mip level with a 2×2 area-weighted box filter.
///
/// For even dimensions this is an exact 2×2 average; odd edge texels are
/// weighted by their fractional coverage so a 3×3 level reduces to a correct
/// 1×1 average.
fn downsample_hdr(level: &HdrMipmap, channels: u32) -> HdrMipmap {
    let (width, height, data) = downsample_rgb(&level.data, level.width, level.height, channels);
    HdrMipmap {
        width,
        height,
        data,
    }
}

/// Halves one PMREM mip level (RGB `f32`) with the same box filter as
/// [`downsample_hdr`].
fn downsample_premrem(level: &PmremMipmap) -> PmremMipmap {
    let (width, height, data) = downsample_rgb(&level.data, level.width, level.height, 3);
    PmremMipmap {
        width,
        height,
        data,
    }
}

/// Shared 2×2 area-weighted box downsample for raw `f32` texel data.
///
/// Returns the next `(width, height, data)`. See [`downsample_hdr`] for the
/// filter description.
fn downsample_rgb(data: &[f32], width: u32, height: u32, channels: u32) -> (u32, u32, Vec<f32>) {
    let next_width = (width / 2).max(1);
    let next_height = (height / 2).max(1);
    let channels = channels as usize;
    let width = width as usize;
    let height = height as usize;
    let next_w = next_width as usize;
    let next_h = next_height as usize;
    let mut out = vec![0.0f32; next_w * next_h * channels];
    if next_w * 2 == width && next_h * 2 == height {
        // Fast path: exact 2x2 box (both dimensions even).
        for oy in 0..next_h {
            for ox in 0..next_w {
                let src = ((2 * oy) * width + 2 * ox) * channels;
                let dst = (oy * next_w + ox) * channels;
                for c in 0..channels {
                    let a = data[src + c];
                    let b = data[src + channels + c];
                    let d = data[src + width * channels + c];
                    let e = data[src + width * channels + channels + c];
                    out[dst + c] = (a + b + d + e) * 0.25;
                }
            }
        }

        return (next_width, next_height, out);
    }

    // General path: area-weighted box filter for odd dimensions.
    for oy in 0..next_h {
        let y0 = oy as f32 * height as f32 / next_h as f32;
        let y1 = (oy + 1) as f32 * height as f32 / next_h as f32;
        let iy_start = y0.floor() as usize;
        let iy_end = y1.ceil() as usize;
        for ox in 0..next_w {
            let x0 = ox as f32 * width as f32 / next_w as f32;
            let x1 = (ox + 1) as f32 * width as f32 / next_w as f32;
            let ix_start = x0.floor() as usize;
            let ix_end = x1.ceil() as usize;
            let mut acc = [0.0f32; 4];
            let mut weight_sum = 0.0f32;
            for iy in iy_start..iy_end {
                let wy = y1.min(iy as f32 + 1.0) - y0.max(iy as f32);
                for ix in ix_start..ix_end {
                    let wx = x1.min(ix as f32 + 1.0) - x0.max(ix as f32);
                    let weight = wx * wy;
                    let src = (iy * width + ix) * channels;
                    for c in 0..channels {
                        acc[c] += data[src + c] * weight;
                    }

                    weight_sum += weight;
                }
            }

            let dst = (oy * next_w + ox) * channels;
            for c in 0..channels {
                out[dst + c] = acc[c] / weight_sum;
            }
        }
    }

    (next_width, next_height, out)
}

// ============================================================================
// PMREM — Prefiltered Mipmap Radiance Environment Map
// ============================================================================

/// The minimum cube face size for PMREM generation (upstream `MIN_SIZE`).
///
/// Smaller inputs are upsampled so that every PMREM has enough mip levels.
pub const PMREM_MIN_SIZE: u32 = 256;

/// Log2 of the face size of the roughest mip level (upstream `LOD_MIN`).
///
/// Smaller faces can't represent the diffuse irradiance that is stored in this
/// level.
pub const PMREM_LOD_MIN: u32 = 3;

/// Spiral samples per pass of the initial `fromScene()` blur
/// (upstream `BLUR_SAMPLES`).
pub const PMREM_BLUR_SAMPLES: u32 = 20;

/// GGX VNDF samples for the sharp mip levels (upstream `GGX_SAMPLES`).
pub const PMREM_GGX_SAMPLES: u32 = 256;

/// Integrate a small source mip for the rough levels to avoid sampling noise
/// (upstream `INTEGRATION_SIZE`).
pub const PMREM_INTEGRATION_SIZE: u32 = 16;

/// Number of rough mip levels that use the integration kernel
/// (upstream `INTEGRATION_LEVELS`).
pub const PMREM_INTEGRATION_LEVELS: u32 = 3;

/// Number of cube faces (`+X, -X, +Y, -Y, +Z, -Z`).
const CUBE_FACE_COUNT: usize = 6;

/// A single prefiltered mip level of one PMREM cube face.
///
/// The texel layout is RGB `f32` (3 consecutive values per texel, row-major),
/// matching the half-float cube render target upstream allocates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PmremMipmap {
    /// Width of this mip level in texels (`size >> lod`).
    pub width: u32,
    /// Height of this mip level in texels (`size >> lod`).
    pub height: u32,
    /// RGB `f32` texel data: `width * height * 3` values, row-major.
    pub data: Vec<f32>,
}

/// One cube face of a [`PmremTexture`], holding its full prefiltered mip chain.
///
/// Mip level 0 is the sharpest (mirror) level; the last level is roughness 1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PmremFace {
    /// The prefiltered mip chain, sharpest first.
    pub mipmaps: Vec<PmremMipmap>,
}

impl PmremFace {
    /// Returns the mipmap level at `lod`, or `None` when out of range.
    #[must_use]
    pub fn mipmap(&self, lod: usize) -> Option<&PmremMipmap> {
        self.mipmaps.get(lod)
    }
}

/// A Prefiltered Mipmap Radiance Environment Map (upstream `PMREMGenerator`).
///
/// The result of [`PmremGenerator::from_equirectangular`] /
/// [`PmremGenerator::from_cubemap`]: six cube faces (`+X, -X, +Y, -Y, +Z,
/// -Z`), each a mip chain of GGX-filtered radiance. Level 0 is a mirror;
/// roughness increases with the mip level according to
/// [`PmremTexture::lod_to_roughness`].
///
/// The CPU data is RGB `f32`. Upload it as `RGBA16F` (half float, the upstream
/// render-target format) or `RGBA32F`; the alpha channel is `1.0`.
///
/// ```
/// use three_materials::PmremTexture;
///
/// let pmrem = PmremTexture::default();
/// assert!(pmrem.is_empty());
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PmremTexture {
    /// Cube face size at mip level 0 (a power of two).
    pub size: u32,
    /// The last mip level (`log2(size) - PMREM_LOD_MIN`).
    pub max_lod: u32,
    /// Six faces in the order `+X, -X, +Y, -Y, +Z, -Z`.
    pub faces: Vec<PmremFace>,
    /// The texture name (upstream `"PMREM"`).
    pub name: String,
    /// Whether this is a prefiltered cube environment map (always `true` for
    /// generated PMREMs; upstream `isPMREMTexture`).
    pub is_pmrem_texture: bool,
    /// The mapping (always [`TextureMapping::CubeReflection`]).
    pub mapping: TextureMapping,
    /// The minification filter (upstream `LinearMipmapLinearFilter`).
    pub min_filter: TextureFilter,
    /// The magnification filter (upstream `LinearFilter`).
    pub mag_filter: TextureFilter,
    /// The GPU upload type (upstream `HalfFloatType`).
    pub type_: PixelType,
    /// The color space (upstream `LinearSRGBColorSpace`).
    pub color_space: ColorSpace,
}

impl PmremTexture {
    /// Returns the face at `index` (`0` = `+X`, ..., `5` = `-Z`).
    #[must_use]
    pub fn face(&self, index: usize) -> Option<&PmremFace> {
        self.faces.get(index)
    }

    /// Returns an exclusive reference to the face at `index`.
    #[must_use]
    pub fn face_mut(&mut self, index: usize) -> Option<&mut PmremFace> {
        self.faces.get_mut(index)
    }

    /// Returns the number of mip levels (`max_lod + 1`).
    #[must_use]
    pub fn mipmap_count(&self) -> usize {
        (self.max_lod as usize).saturating_add(1)
    }

    /// Returns `true` when no faces are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    /// Returns the roughness prefiltered at mip level `lod`
    /// (upstream `PMREMGenerator.lodToRoughness`).
    ///
    /// ```
    /// use three_materials::PmremTexture;
    ///
    /// let pmrem = PmremTexture { max_lod: 10, ..PmremTexture::default() };
    /// assert_eq!(pmrem.lod_to_roughness(0), 0.0);
    /// assert_eq!(pmrem.lod_to_roughness(10), 1.0);
    /// ```
    #[must_use]
    pub fn lod_to_roughness(&self, lod: u32) -> f32 {
        PmremGenerator::lod_to_roughness(lod as f32, self.max_lod as f32)
    }

    /// Returns the mip level prefiltered for `roughness`
    /// (upstream `PMREMUtils.roughnessToMip`, the inverse of
    /// [`PmremTexture::lod_to_roughness`]).
    ///
    /// ```
    /// use three_materials::PmremTexture;
    ///
    /// let pmrem = PmremTexture { max_lod: 10, ..PmremTexture::default() };
    /// assert_eq!(pmrem.roughness_to_lod(0.0), 0.0);
    /// assert_eq!(pmrem.roughness_to_lod(1.0), 10.0);
    /// assert!((pmrem.roughness_to_lod(0.5) - 7.5).abs() < 1e-6);
    /// ```
    #[must_use]
    pub fn roughness_to_lod(&self, roughness: f32) -> f32 {
        // NaN roughness maps to the sharpest mip instead of propagating NaN
        // through the PBR sampling math.
        let r = if roughness.is_nan() {
            0.0
        } else {
            roughness.clamp(0.0, 1.0)
        };
        self.max_lod as f32 * r * (2.0 - r)
    }

    /// Bilinearly samples face `index` at mip level `lod` and UV `u, v` in
    /// `[0, 1]` (ClampToEdge). Returns `None` for an out-of-range face or mip.
    #[must_use]
    pub fn sample(&self, index: usize, lod: u32, u: f32, v: f32) -> Option<[f32; 3]> {
        let face = self.faces.get(index)?;
        let mip = face.mipmaps.get(lod as usize)?;
        Some(bilinear_rgb(&mip.data, mip.width, mip.height, u, v))
    }

    /// Samples the PMREM cube at world-space `direction` and fractional mip
    /// `lod` (trilinear across mips, bilinear within a face, ClampToEdge).
    ///
    /// This is the CPU reference for the PBR shader's
    /// `textureCubeLod(envMap, reflectVec, roughnessToLod(roughness))`.
    #[must_use]
    pub fn sample_direction(&self, direction: &Vector3, lod: f32) -> [f32; 3] {
        let (face, u, v) = face_uv(direction);
        let Some(face_mips) = self.faces.get(face) else {
            return [0.0; 3];
        };
        sample_face_chain(&face_mips.mipmaps, u, v, lod)
    }
}

/// Trilinear sample of a face mip chain at UV `u, v` and fractional `lod`.
fn sample_face_chain(mipmaps: &[PmremMipmap], u: f32, v: f32, lod: f32) -> [f32; 3] {
    if mipmaps.is_empty() {
        return [0.0; 3];
    }

    let max_lod = (mipmaps.len() - 1) as f32;
    let lod = lod.clamp(0.0, max_lod);
    let lower = lod.floor() as usize;
    let upper = (lower + 1).min(mipmaps.len() - 1);
    let lower_mip = &mipmaps[lower];
    let a = bilinear_rgb(&lower_mip.data, lower_mip.width, lower_mip.height, u, v);
    if upper == lower {
        return a;
    }

    let frac = lod - lower as f32;
    if frac <= 0.0 {
        return a;
    }

    let upper_mip = &mipmaps[upper];
    let b = bilinear_rgb(&upper_mip.data, upper_mip.width, upper_mip.height, u, v);
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

/// A cube map with a full mip chain (the PMREM source target, upstream
/// `_sourceTarget`). Faces are ordered `+X, -X, +Y, -Y, +Z, -Z`.
#[derive(Clone, Debug, Default, PartialEq)]
struct CubeMap {
    /// Face size at mip level 0 (a power of two).
    size: u32,
    /// `faces[face][lod]` — six faces, each a full mip chain of RGB `f32`
    /// texels.
    faces: Vec<Vec<PmremMipmap>>,
}

impl CubeMap {
    /// Builds a cube map from an equirectangular RGB `f32` image and generates
    /// the full mip chain.
    fn from_equirect(
        data: &[f32],
        width: u32,
        height: u32,
        size: u32,
    ) -> Result<Self, TextureError> {
        if width < 4 {
            return Err(TextureError::InvalidEquirectWidth(width));
        }

        if height == 0 {
            return Err(TextureError::InvalidSize(height));
        }

        let expected = width as usize * height as usize * 3;
        if data.len() != expected {
            return Err(TextureError::DataLengthMismatch {
                expected,
                actual: data.len(),
                width,
                height,
                channels: 3,
            });
        }

        let mut faces = Vec::with_capacity(CUBE_FACE_COUNT);
        for face in 0..CUBE_FACE_COUNT {
            let mut level = PmremMipmap {
                width: size,
                height: size,
                data: vec![0.0f32; size as usize * size as usize * 3],
            };
            for y in 0..size {
                for x in 0..size {
                    let direction = face_direction(face, x, y, size);
                    let color = sample_equirect(data, width, height, &direction);
                    write_rgb(&mut level.data, x, y, size, color);
                }
            }

            faces.push(build_mip_chain(level));
        }

        Ok(Self { size, faces })
    }

    /// Builds a cube map from six RGB `f32` faces (each `input_size² * 3`
    /// values), resampling to `size` when the sizes differ, and generates the
    /// full mip chain.
    fn from_faces(faces: &[Vec<f32>], input_size: u32, size: u32) -> Result<Self, TextureError> {
        if faces.len() != CUBE_FACE_COUNT {
            return Err(TextureError::InvalidCubeFaces(faces.len()));
        }

        if input_size == 0 || size == 0 {
            return Err(TextureError::InvalidSize(input_size.max(size)));
        }

        let expected = input_size as usize * input_size as usize * 3;
        for face in faces {
            if face.len() != expected {
                return Err(TextureError::DataLengthMismatch {
                    expected,
                    actual: face.len(),
                    width: input_size,
                    height: input_size,
                    channels: 3,
                });
            }
        }

        let mut out_faces = Vec::with_capacity(CUBE_FACE_COUNT);
        if input_size == size {
            for face in faces {
                let level = PmremMipmap {
                    width: size,
                    height: size,
                    data: face.clone(),
                };
                out_faces.push(build_mip_chain(level));
            }
        } else {
            let input: Vec<PmremMipmap> = faces
                .iter()
                .map(|face| PmremMipmap {
                    width: input_size,
                    height: input_size,
                    data: face.clone(),
                })
                .collect();
            for face in 0..CUBE_FACE_COUNT {
                let mut level = PmremMipmap {
                    width: size,
                    height: size,
                    data: vec![0.0f32; size as usize * size as usize * 3],
                };
                for y in 0..size {
                    for x in 0..size {
                        let direction = face_direction(face, x, y, size);
                        let (in_face, u, v) = face_uv(&direction);
                        let color =
                            bilinear_rgb(&input[in_face].data, input_size, input_size, u, v);
                        write_rgb(&mut level.data, x, y, size, color);
                    }
                }

                out_faces.push(build_mip_chain(level));
            }
        }

        Ok(Self {
            size,
            faces: out_faces,
        })
    }

    /// Samples the cube map at `direction` and fractional `lod` (trilinear
    /// across mips, bilinear within a face, ClampToEdge).
    fn sample(&self, direction: &Vector3, lod: f32) -> [f32; 3] {
        let (face, u, v) = face_uv(direction);
        let Some(face_mips) = self.faces.get(face) else {
            return [0.0; 3];
        };
        sample_face_chain(face_mips, u, v, lod)
    }
}

/// Returns the world-space direction of texel `(x, y)` in cube `face`
/// (the OpenGL cube-map convention, `+X, -X, +Y, -Y, +Z, -Z`).
///
/// The result is **not** normalized (its length is up to `sqrt(3)`); the
/// sampling helpers normalize internally.
#[inline]
fn face_direction(face: usize, x: u32, y: u32, size: u32) -> Vector3 {
    let s = 2.0 * (x as f32 + 0.5) / size as f32 - 1.0;
    let t = 1.0 - 2.0 * (y as f32 + 0.5) / size as f32;
    match face {
        0 => Vector3::new(1.0, -t, -s),
        1 => Vector3::new(-1.0, -t, s),
        2 => Vector3::new(s, 1.0, t),
        3 => Vector3::new(s, -1.0, -t),
        4 => Vector3::new(s, -t, 1.0),
        _ => Vector3::new(-s, -t, -1.0),
    }
}

/// Maps a world-space direction to `(face, u, v)` with `u, v` in `[0, 1]`
/// image space (the inverse of [`face_direction`]).
///
/// The direction need not be normalized. Ties on a cube edge resolve to the
/// lower face index.
#[inline]
fn face_uv(direction: &Vector3) -> (usize, f32, f32) {
    let x = direction.x;
    let y = direction.y;
    let z = direction.z;
    if x == 0.0 && y == 0.0 && z == 0.0 {
        // Degenerate direction: sample the centre of the +X face instead of
        // dividing 0 / 0.
        return (0, 0.5, 0.5);
    }
    let ax = x.abs();
    let ay = y.abs();
    let az = z.abs();
    let (face, s, t) = if ax >= ay && ax >= az {
        if x >= 0.0 {
            (0, -z / x, -y / x)
        } else {
            (1, -z / x, y / x)
        }
    } else if ay >= ax && ay >= az {
        if y >= 0.0 {
            (2, x / y, z / y)
        } else {
            (3, -x / y, z / y)
        }
    } else if z >= 0.0 {
        (4, x / z, -y / z)
    } else {
        (5, x / z, y / z)
    };
    let u = (s + 1.0) * 0.5;
    let v = (1.0 - t) * 0.5;
    (face, u, v)
}

/// Bilinearly samples an equirectangular RGB `f32` image at `direction`
/// (upstream `equirectUv`: `u = atan(z, x) / 2π + 0.5`,
/// `v = asin(y) / π + 0.5`).
///
/// RepeatWrapping in `u` (seamless at the atan2 wrap), ClampToEdge in `v`.
/// The direction need not be normalized.
#[inline]
fn sample_equirect(data: &[f32], width: u32, height: u32, direction: &Vector3) -> [f32; 3] {
    let dir = (*direction).normalize();
    let u = dir.z.atan2(dir.x) * (1.0 / (2.0 * PI)) + 0.5;
    let v = dir.y.clamp(-1.0, 1.0).asin() * (1.0 / PI) + 0.5;
    let w = width as usize;
    let h = height as usize;
    let x = (u - u.floor()) * w as f32 - 0.5;
    let y = (v * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0);
    let x0 = x.floor() as isize;
    let y0 = y.floor() as usize;
    let x1 = x0 + 1;
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let x0 = x0.rem_euclid(w as isize) as usize;
    let x1 = x1.rem_euclid(w as isize) as usize;
    let idx = |ix: usize, iy: usize| (iy * w + ix) * 3;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let a = data[idx(x0, y0) + c];
        let b = data[idx(x1, y0) + c];
        let d = data[idx(x0, y1) + c];
        let e = data[idx(x1, y1) + c];
        out[c] = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (d * (1.0 - fx) + e * fx) * fy;
    }

    out
}

/// Bilinearly samples an RGB `f32` mip level at UV `u, v` in `[0, 1]`
/// (ClampToEdge).
#[inline]
fn bilinear_rgb(data: &[f32], width: u32, height: u32, u: f32, v: f32) -> [f32; 3] {
    let w = width as usize;
    let h = height as usize;
    let Some(needed) = w
        .checked_mul(h)
        .and_then(|texels| texels.checked_mul(3))
    else {
        return [0.0; 3];
    };
    if w == 0 || h == 0 || data.len() < needed {
        return [0.0; 3];
    }

    let x = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, w as f32 - 1.0);
    let y = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let idx = |ix: usize, iy: usize| (iy * w + ix) * 3;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let a = data[idx(x0, y0) + c];
        let b = data[idx(x1, y0) + c];
        let d = data[idx(x0, y1) + c];
        let e = data[idx(x1, y1) + c];
        out[c] = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (d * (1.0 - fx) + e * fx) * fy;
    }

    out
}

/// Writes an RGB texel at `(x, y)` into a row-major RGB buffer.
#[inline]
fn write_rgb(data: &mut [f32], x: u32, y: u32, width: u32, color: [f32; 3]) {
    let idx = (y as usize * width as usize + x as usize) * 3;
    data[idx] = color[0];
    data[idx + 1] = color[1];
    data[idx + 2] = color[2];
}

/// Builds a full mip chain from a level-0 RGB `f32` mip by repeated
/// [`downsample_premrem`].
fn build_mip_chain(level0: PmremMipmap) -> Vec<PmremMipmap> {
    let mut chain = Vec::new();
    let mut current = level0;
    loop {
        let next = if current.width <= 1 && current.height <= 1 {
            None
        } else {
            Some(downsample_premrem(&current))
        };
        chain.push(current);
        match next {
            Some(level) => current = level,
            None => break,
        }
    }

    chain
}

/// Samples a level-0 cube (six RGB `f32` mips) at `direction`.
fn sample_cube_level0(faces: &[PmremMipmap], direction: &Vector3) -> [f32; 3] {
    let (face, u, v) = face_uv(direction);
    let Some(mip) = faces.get(face) else {
        return [0.0; 3];
    };
    bilinear_rgb(&mip.data, mip.width, mip.height, u, v)
}

/// Van der Corput radical inverse (base 2), 32-bit bit reversal
/// (upstream `PMREMGenerator.radicalInverse_VdC`).
#[inline]
fn radical_inverse_vdc(bits: u32) -> f32 {
    let mut bits = bits;
    bits = bits.rotate_left(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xaaaa_aaaa) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xcccc_cccc) >> 2);
    bits = ((bits & 0x0f0f_0f0f) << 4) | ((bits & 0xf0f0_f0f0) >> 4);
    bits = ((bits & 0x00ff_00ff) << 8) | ((bits & 0xff00_ff00) >> 8);
    bits as f32 * 2.3283064365386963e-10 // / 0x100000000
}

/// Hammersley sequence point `i / N` for low-discrepancy sampling
/// (upstream `PMREMGenerator.hammersley`).
#[inline]
fn hammersley(i: u32, n: u32) -> Vector2 {
    Vector2::new(i as f32 / n as f32, radical_inverse_vdc(i))
}

/// Orthonormal tangent frame around `n` (the `up`-vector trick).
#[inline]
fn tangent_frame(n: Vector3) -> (Vector3, Vector3) {
    let up = if n.z.abs() < 0.999 {
        Vector3::UNIT_Z
    } else {
        Vector3::UNIT_X
    };
    let tangent = up.cross(&n).normalize();
    let bitangent = n.cross(&tangent);
    (tangent, bitangent)
}

/// GGX convolution using VNDF importance sampling (CPU mirror of the upstream
/// `PMREMGGXConvolution` shader, Heitz 2018).
///
/// `sample(direction, lod) -> rgb` is the environment lookup; `lod_bias`
/// matches the source mip to the sample solid angle. For very low roughness
/// (`< 0.001`) the environment is sampled directly.
///
/// ```
/// use three_materials::ggx_convolution;
/// use three_math::Vector3;
///
/// let constant = ggx_convolution(|_, _| [1.0f32, 2.0, 3.0], &Vector3::UNIT_Z, 0.5, 0.0, 16);
/// assert!((constant[0] - 1.0).abs() < 1e-3);
/// ```
#[must_use]
pub fn ggx_convolution(
    sample: impl Fn(&Vector3, f32) -> [f32; 3],
    direction: &Vector3,
    roughness: f32,
    lod_bias: f32,
    samples: u32,
) -> [f32; 3] {
    let n = (*direction).normalize();
    let roughness = if roughness.is_nan() {
        0.0
    } else {
        roughness.clamp(0.0, 1.0)
    };
    if roughness < 0.001 {
        // For very low roughness, just sample the environment directly.
        return sample(&n, 0.0);
    }

    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let (tangent, bitangent) = tangent_frame(n);
    let mut color = [0.0f32; 3];
    let mut total_weight = 0.0f32;
    for i in 0..samples {
        let xi = hammersley(i, samples);
        let inv_q = 1.0 / (1.0 - xi.x + alpha2 * xi.x);
        let ndot_l = (1.0 - xi.x - alpha2 * xi.x) * inv_q;
        if ndot_l > 0.0 {
            let phi = 2.0 * PI * xi.y;
            let sin_theta = 2.0 * alpha * (xi.x * (1.0 - xi.x)).sqrt() * inv_q;
            let l = n * ndot_l + (tangent * phi.cos() + bitangent * phi.sin()) * sin_theta;

            // Match the source mip to the sample's solid angle.
            let d = alpha2 * inv_q;
            let lod = (d.log2() + lod_bias).max(0.0);
            let c = sample(&l, lod);
            for (dst, src) in color.iter_mut().zip(c) {
                *dst += src * ndot_l;
            }

            total_weight += ndot_l;
        }
    }

    if total_weight > 0.0 {
        for c in color.iter_mut() {
            *c /= total_weight;
        }
    }

    color
}

/// GGX convolution that weights every texel of a small source mip (CPU mirror
/// of the upstream `PMREMGGXIntegration` shader). Used for the rough mip
/// levels to avoid sampling noise.
///
/// `source_size` is the width of the source mip; the kernel walks the three
/// positive cube faces. For very low roughness (`< 0.001`) the environment is
/// sampled directly — a CPU robustness guard: upstream never hits this path
/// because `MIN_SIZE = 256` keeps the integration levels at roughness > 0.
///
/// ```
/// use three_materials::ggx_integration;
/// use three_math::Vector3;
///
/// let constant = ggx_integration(|_, _| [1.0f32, 2.0, 3.0], &Vector3::UNIT_Z, 0.5, 0.0, 4);
/// assert!((constant[0] - 1.0).abs() < 1e-3);
/// ```
#[must_use]
pub fn ggx_integration(
    sample: impl Fn(&Vector3, f32) -> [f32; 3],
    direction: &Vector3,
    roughness: f32,
    source_lod: f32,
    source_size: u32,
) -> [f32; 3] {
    let n = (*direction).normalize();
    let roughness = if roughness.is_nan() {
        0.0
    } else {
        roughness.clamp(0.0, 1.0)
    };
    if roughness < 0.001 {
        return sample(&n, source_lod);
    }

    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let texel_size = 2.0 / source_size as f32;
    let mut color = [0.0f32; 3];
    let mut total_weight = 0.0f32;

    // Pair opposite texels: only the one in N's hemisphere contributes.
    for face in 0..3 {
        for y in 0..source_size {
            for x in 0..source_size {
                let u = (x as f32 + 0.5) * texel_size - 1.0;
                let v = (y as f32 + 0.5) * texel_size - 1.0;
                let texel_direction = match face {
                    0 => Vector3::new(1.0, u, v),
                    1 => Vector3::new(u, 1.0, v),
                    _ => Vector3::new(u, v, 1.0),
                };
                let inv_distance = 1.0 / (1.0 + u * u + v * v).sqrt();
                let mut ndot_l = n.dot(&texel_direction);
                let sign = if ndot_l < 0.0 { -1.0 } else { 1.0 };
                let texel_direction = texel_direction * sign;
                ndot_l = ndot_l.abs() * inv_distance;

                // With V = N, NdotH squared is (1 + NdotL) / 2. Common factors
                // in the GGX distribution and texel solid angle cancel when
                // normalized.
                let d = 1.0 + alpha2 + (alpha2 - 1.0) * ndot_l;
                let weight = ndot_l * inv_distance * inv_distance * inv_distance / (d * d);
                let c = sample(&texel_direction, source_lod);
                for (dst, src) in color.iter_mut().zip(c) {
                    *dst += src * weight;
                }

                total_weight += weight;
            }
        }
    }

    if total_weight > 0.0 {
        for c in color.iter_mut() {
            *c /= total_weight;
        }
    }

    color
}

/// Gaussian blur using stratified inverse-CDF samples on a golden-angle
/// spiral (CPU mirror of the upstream `PMREMSphericalGaussianBlur` shader).
///
/// Used by `PMREMGenerator.fromScene(sigma)` to pre-blur the captured cube
/// before GGX filtering. `sigma` is the blur radius in radians; `sigma <= 0`
/// (or `samples == 0`) returns the direct sample.
///
/// ```
/// use three_materials::spherical_gaussian_blur;
/// use three_math::Vector3;
///
/// let constant = spherical_gaussian_blur(|_| [1.0f32, 2.0, 3.0], &Vector3::UNIT_Z, 0.5, 20);
/// assert!((constant[0] - 1.0).abs() < 1e-3);
/// ```
#[must_use]
pub fn spherical_gaussian_blur(
    sample: impl Fn(&Vector3) -> [f32; 3],
    direction: &Vector3,
    sigma: f32,
    samples: u32,
) -> [f32; 3] {
    let output_direction = (*direction).normalize();
    if sigma <= 0.0 || sigma.is_nan() || samples == 0 {
        return sample(&output_direction);
    }
    // A blur radius beyond the antipode is equivalent to clamping at PI;
    // clamping also keeps +Inf finite.
    let sigma = sigma.min(PI);

    let (tangent, bitangent) = tangent_frame(output_direction);

    // Truncate the kernel at three standard deviations or at the antipode.
    let theta_max = (3.0 * sigma).min(PI);
    let truncation = 1.0 - (-0.5 * theta_max * theta_max / (sigma * sigma)).exp();
    let mut color = [0.0f32; 3];
    let mut accum_weight = 0.0f32;
    for i in 0..samples {
        // Stratified inverse-CDF sampling of the Gaussian, on a golden-angle
        // spiral.
        let stratum = (i as f32 + 0.5) / samples as f32;
        let theta = sigma * (-2.0 * (1.0 - stratum * truncation).ln()).sqrt();
        let phi = i as f32 * 2.39996322973; // GOLDEN_ANGLE
        let offset = tangent * phi.cos() + bitangent * phi.sin();
        let sample_direction = output_direction * theta.cos() + offset * theta.sin();

        // Correct the planar sample density to solid angle.
        let weight = theta.sin() / theta;
        let c = sample(&sample_direction);
        for (dst, src) in color.iter_mut().zip(c) {
            *dst += src * weight;
        }

        accum_weight += weight;
    }

    if accum_weight > 0.0 {
        for c in color.iter_mut() {
            *c /= accum_weight;
        }
    }

    color
}

/// Resolves a requested cube face size to
/// `max(PMREM_MIN_SIZE, floor_power_of_two(size))` (upstream `_setSize`).
#[inline]
fn resolve_pmrem_size(size: u32) -> u32 {
    let floored = floor_power_of_two(size as f32);
    PMREM_MIN_SIZE.max(floored as u32)
}

/// Applies the two-pass spherical Gaussian blur to a cube map in place
/// (upstream `_blur`: source → level 0 → source), then regenerates the mip
/// chain from the blurred level 0.
fn blur_cube_in_place(source: &mut CubeMap, sigma: f32, samples: u32) {
    if sigma <= 0.0 || samples == 0 {
        return;
    }

    let size = source.size;

    // Pass 1: source → temporary level-0 cube.
    let mut temp: Vec<PmremMipmap> = Vec::with_capacity(CUBE_FACE_COUNT);
    for face in 0..CUBE_FACE_COUNT {
        let mut level = PmremMipmap {
            width: size,
            height: size,
            data: vec![0.0f32; size as usize * size as usize * 3],
        };
        for y in 0..size {
            for x in 0..size {
                let direction = face_direction(face, x, y, size);
                let color = spherical_gaussian_blur(
                    |dir| source.sample(dir, 0.0),
                    &direction,
                    sigma,
                    samples,
                );
                write_rgb(&mut level.data, x, y, size, color);
            }
        }

        temp.push(level);
    }

    // Pass 2: temporary → source level 0.
    for (face, source_face) in source.faces.iter_mut().enumerate() {
        let mut level = PmremMipmap {
            width: size,
            height: size,
            data: vec![0.0f32; size as usize * size as usize * 3],
        };
        for y in 0..size {
            for x in 0..size {
                let direction = face_direction(face, x, y, size);
                let color = spherical_gaussian_blur(
                    |dir| sample_cube_level0(&temp, dir),
                    &direction,
                    sigma,
                    samples,
                );
                write_rgb(&mut level.data, x, y, size, color);
            }
        }

        source_face[0] = level;
    }

    // Regenerate the mip chain from the blurred level 0.
    for face in &mut source.faces {
        let level0 = std::mem::take(&mut face[0]);
        *face = build_mip_chain(level0);
    }
}

/// Generates a Prefiltered Mipmap Radiance Environment Map for image-based
/// lighting (upstream `src/extras/PMREMGenerator.js`).
///
/// The CPU port evaluates the upstream shader math per texel: the source
/// equirectangular / cubemap is converted into a cube map with a full mip
/// chain, then each PMREM mip level is prefiltered with GGX VNDF importance
/// sampling (sharp levels) or a small-mip texel integration (rough levels).
///
/// ```
/// use three_materials::PmremGenerator;
///
/// let generator = PmremGenerator::new();
/// let tuned = generator.clone().with_ggx_samples(64).with_integration_size(8);
/// assert_ne!(format!("{generator:?}"), format!("{tuned:?}"));
/// ```
#[derive(Clone, Debug)]
pub struct PmremGenerator {
    /// The resolved cube face size. `0` means "derive from the input"
    /// (upstream `_cubeSize`, set by `_setSize`).
    cube_size: u32,
    /// The cached source cube map (upstream `_sourceTarget`).
    source: Option<CubeMap>,
    /// GGX VNDF samples for the sharp mip levels (upstream `GGX_SAMPLES`).
    ggx_samples: u32,
    /// Integration source size for the rough mip levels
    /// (upstream `INTEGRATION_SIZE`).
    integration_size: u32,
    /// Number of rough mip levels that use the integration kernel
    /// (upstream `INTEGRATION_LEVELS`).
    integration_levels: u32,
}

impl Default for PmremGenerator {
    /// Returns [`PmremGenerator::new`]: the upstream default configuration
    /// (`GGX_SAMPLES`, `INTEGRATION_SIZE`, `INTEGRATION_LEVELS`), with the
    /// cube face size derived from the input.
    fn default() -> Self {
        Self {
            cube_size: 0,
            source: None,
            ggx_samples: PMREM_GGX_SAMPLES,
            integration_size: PMREM_INTEGRATION_SIZE,
            integration_levels: PMREM_INTEGRATION_LEVELS,
        }
    }
}

impl PmremGenerator {
    /// Creates a new PMREM generator with the upstream default configuration.
    ///
    /// The cube face size is derived from the input texture (equirectangular
    /// width / 4, or the cubemap face size), rounded down to a power of two
    /// and clamped to [`PMREM_MIN_SIZE`] (upstream `_setSize`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit cube face size, clamped to
    /// `max(PMREM_MIN_SIZE, floor_power_of_two(size))` (upstream `_setSize`).
    ///
    /// When unset, the size is derived from the input texture.
    #[must_use]
    pub fn with_size(mut self, size: u32) -> Self {
        self.cube_size = resolve_pmrem_size(size);
        self
    }

    /// Sets the GGX VNDF sample count for the sharp mip levels
    /// (default [`PMREM_GGX_SAMPLES`]).
    #[must_use]
    pub fn with_ggx_samples(mut self, samples: u32) -> Self {
        self.ggx_samples = samples;
        self
    }

    /// Sets the integration source size for the rough mip levels
    /// (default [`PMREM_INTEGRATION_SIZE`]).
    #[must_use]
    pub fn with_integration_size(mut self, size: u32) -> Self {
        self.integration_size = size;
        self
    }

    /// Sets the number of rough mip levels that use the integration kernel
    /// (default [`PMREM_INTEGRATION_LEVELS`]).
    #[must_use]
    pub fn with_integration_levels(mut self, levels: u32) -> Self {
        self.integration_levels = levels;
        self
    }

    /// Returns the roughness a mip level has been prefiltered for
    /// (upstream `PMREMGenerator.lodToRoughness`).
    ///
    /// ```
    /// use three_materials::PmremGenerator;
    ///
    /// assert_eq!(PmremGenerator::lod_to_roughness(0.0, 10.0), 0.0);
    /// assert_eq!(PmremGenerator::lod_to_roughness(10.0, 10.0), 1.0);
    /// ```
    #[must_use]
    pub fn lod_to_roughness(lod: f32, max_lod: f32) -> f32 {
        if max_lod > 0.0 {
            1.0 - (1.0 - lod / max_lod).sqrt()
        } else {
            0.0
        }
    }

    /// Generates a PMREM from an equirectangular texture
    /// (upstream `fromEquirectangular`).
    ///
    /// The cube face size is one quarter of the image width, rounded down to a
    /// power of two and at least [`PMREM_MIN_SIZE`]. The image is converted to
    /// RGB `f32`; returns [`TextureError::EmptyTexture`] when the source has no
    /// image data.
    pub fn from_equirectangular(
        &mut self,
        texture: &Texture,
    ) -> Result<PmremTexture, TextureError> {
        match &texture.source.data {
            TextureData::Image(image) => {
                let rgb = image.to_rgb32f();
                let width = rgb.width();
                let height = rgb.height();
                self.from_equirectangular_f32(rgb.as_raw(), width, height)
            }
            _ => Err(TextureError::EmptyTexture),
        }
    }

    /// Generates a PMREM from raw equirectangular RGB `f32` data
    /// (`width * height * 3` values).
    ///
    /// See [`PmremGenerator::from_equirectangular`] for the size resolution.
    pub fn from_equirectangular_f32(
        &mut self,
        data: &[f32],
        width: u32,
        height: u32,
    ) -> Result<PmremTexture, TextureError> {
        if width < 4 {
            return Err(TextureError::InvalidEquirectWidth(width));
        }

        let size = self.resolve_input_size(width / 4);
        let source = CubeMap::from_equirect(data, width, height, size)?;
        self.generate_from_source(source)
    }

    /// Generates a PMREM from a cubemap texture (upstream `fromCubemap`).
    ///
    /// The cube face size matches the input, rounded down to a power of two
    /// and at least [`PMREM_MIN_SIZE`]. Returns [`TextureError::InvalidCubeFaces`],
    /// [`TextureError::NonSquareFace`] or [`TextureError::FaceSizeMismatch`]
    /// for malformed input.
    pub fn from_cubemap(&mut self, cubemap: &CubeTexture) -> Result<PmremTexture, TextureError> {
        if cubemap.images.len() != CUBE_FACE_COUNT {
            return Err(TextureError::InvalidCubeFaces(cubemap.images.len()));
        }

        let mut faces = Vec::with_capacity(CUBE_FACE_COUNT);
        let mut input_size = 0u32;
        for (index, image) in cubemap.images.iter().enumerate() {
            if image.width() != image.height() {
                return Err(TextureError::NonSquareFace(image.width(), image.height()));
            }

            if index == 0 {
                input_size = image.width();
            } else if image.width() != input_size {
                return Err(TextureError::FaceSizeMismatch {
                    expected: input_size,
                    actual: image.width(),
                });
            }

            let rgb = image.to_rgb32f();
            faces.push(rgb.into_raw());
        }

        let size = self.resolve_input_size(input_size);
        let source = CubeMap::from_faces(&faces, input_size, size)?;
        self.generate_from_source(source)
    }

    /// Generates a PMREM from six raw RGB `f32` cube faces
    /// (each `input_size * input_size * 3` values), ordered
    /// `+X, -X, +Y, -Y, +Z, -Z`.
    pub fn from_cubemap_f32(
        &mut self,
        faces: &[Vec<f32>],
        input_size: u32,
    ) -> Result<PmremTexture, TextureError> {
        let size = self.resolve_input_size(input_size);
        let source = CubeMap::from_faces(faces, input_size, size)?;
        self.generate_from_source(source)
    }

    /// Blurs the cached source target with the two-pass spherical Gaussian
    /// blur (upstream `_blur`), then re-applies the PMREM convolution.
    ///
    /// This is the CPU equivalent of the `fromScene(sigma)` blur step: upstream
    /// splits the variance between two passes (`sigma / sqrt(2)`). Returns
    /// `None` when no source has been generated yet.
    pub fn blur(&mut self, sigma: f32) -> Option<PmremTexture> {
        let pass_sigma = sigma.min(PI) / std::f32::consts::SQRT_2;
        {
            let source = self.source.as_mut()?;
            blur_cube_in_place(source, pass_sigma, PMREM_BLUR_SAMPLES);
        }

        let blurred = self.source.take()?;
        self.generate_from_source(blurred).ok()
    }

    /// Releases the cached source target (upstream `dispose`).
    ///
    /// The PMREMs returned by this generator belong to the caller and are not
    /// disposed.
    pub fn dispose(&mut self) {
        self.source = None;
    }

    /// Resolves the cube face size from an input size (upstream `_setSize`).
    fn resolve_input_size(&self, input_size: u32) -> u32 {
        if self.cube_size > 0 {
            self.cube_size
        } else {
            resolve_pmrem_size(input_size)
        }
    }

    /// Runs the prefiltering convolution over the source cube map
    /// (upstream `_applyPMREM`).
    fn generate_from_source(&mut self, source: CubeMap) -> Result<PmremTexture, TextureError> {
        let size = source.size;
        if size < 8 || !size.is_power_of_two() {
            return Err(TextureError::InvalidSize(size));
        }

        let ggx_samples = self.ggx_samples.max(1);
        let integration_size = self.integration_size.max(1);
        let max_lod = size.trailing_zeros() - PMREM_LOD_MIN;
        let integration_threshold = max_lod as i64 - self.integration_levels as i64;
        let source_lod = (size as f32 / integration_size as f32).log2();
        let mut faces = Vec::with_capacity(CUBE_FACE_COUNT);
        for face in 0..CUBE_FACE_COUNT {
            let mut mipmaps = Vec::with_capacity(max_lod as usize + 1);
            for lod in 0..=max_lod {
                let level_size = size >> lod;
                let roughness = Self::lod_to_roughness(lod as f32, max_lod as f32);
                let mut data = vec![0.0f32; level_size as usize * level_size as usize * 3];
                if lod as i64 > integration_threshold {
                    for y in 0..level_size {
                        for x in 0..level_size {
                            let direction = face_direction(face, x, y, level_size);
                            let color = ggx_integration(
                                |dir, lod| source.sample(dir, lod),
                                &direction,
                                roughness,
                                source_lod,
                                integration_size,
                            );
                            write_rgb(&mut data, x, y, level_size, color);
                        }
                    }
                } else {
                    // For V = N, pdf(L) = D(H) / 4. Match the source texel
                    // solid angle to 1 / (GGX_SAMPLES * pdf), with a half-mip
                    // bias to reduce sampling noise.
                    let lod_bias = if roughness > 0.0 {
                        (size as f32).log2()
                            + 0.5 * (6.0 / (ggx_samples as f32 * roughness.powi(4))).log2()
                            + 0.5
                    } else {
                        0.0
                    };
                    for y in 0..level_size {
                        for x in 0..level_size {
                            let direction = face_direction(face, x, y, level_size);
                            let color = ggx_convolution(
                                |dir, lod| source.sample(dir, lod),
                                &direction,
                                roughness,
                                lod_bias,
                                ggx_samples,
                            );
                            write_rgb(&mut data, x, y, level_size, color);
                        }
                    }
                }

                mipmaps.push(PmremMipmap {
                    width: level_size,
                    height: level_size,
                    data,
                });
            }

            faces.push(PmremFace { mipmaps });
        }

        self.source = Some(source);
        Ok(PmremTexture {
            size,
            max_lod,
            faces,
            name: "PMREM".to_string(),
            is_pmrem_texture: true,
            mapping: TextureMapping::CubeReflection,
            min_filter: TextureFilter::LinearMipmapLinear,
            mag_filter: TextureFilter::Linear,
            type_: PixelType::HalfFloat,
            color_space: ColorSpace::LinearSrgb,
        })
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
        let source_uuid = source.uuid;
        let target_uuid = target.uuid;
        target.copy(&source);
        assert_eq!(target.version, 1);
        assert_eq!(target.uuid, target_uuid);
        assert_ne!(target.uuid, source_uuid);
        assert_eq!(target.source, source.source);
    }

    #[test]
    fn texture_transform_uv_clamp_and_flip() {
        let texture = Texture::new(); // ClampToEdge + flipY
        let mut uv = Vector2::new(2.0, -1.0);
        texture.transform_uv(&mut uv);

        // x > 1 clamps to 1; y < 0 clamps to 0; flipY: y = 1 - 0 = 1.
        assert_eq!(uv, Vector2::new(1.0, 1.0));
        let mut uv = Vector2::new(0.5, 0.5);
        texture.transform_uv(&mut uv);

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
        texture.transform_uv(&mut uv);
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
        texture.transform_uv(&mut uv);
        assert!((uv.x - 0.75).abs() < 1e-6);
        assert!((uv.y - 0.75).abs() < 1e-6);

        // floor(2.25) % 2 == 0 -> 2.25 - 2 == 0.25
        let mut uv = Vector2::new(2.25, 2.25);
        texture.transform_uv(&mut uv);
        assert!((uv.x - 0.25).abs() < 1e-6);
        assert!((uv.y - 0.25).abs() < 1e-6);

        // Negative: floor(-0.5) % 2 == -1, abs == 1 -> ceil(-0.5) - (-0.5) == 0.5
        let mut uv = Vector2::new(-0.5, -0.5);
        texture.transform_uv(&mut uv);
        assert!((uv.x - 0.5).abs() < 1e-6);
        assert!((uv.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn texture_transform_uv_non_uv_mapping_is_noop() {
        let texture = Texture::with_mapping(TextureMapping::CubeReflection);
        let mut uv = Vector2::new(2.0, -1.0);
        texture.transform_uv(&mut uv);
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
        texture.transform_uv(&mut uv);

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
        assert_eq!(
            texture.update_ranges[0],
            UpdateRange {
                start: 0,
                count: 16
            }
        );
        assert_eq!(
            texture.update_ranges[1],
            UpdateRange {
                start: 16,
                count: 32
            }
        );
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
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;
        let mut texture = Texture::new();
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);
        let id = texture.add_event_listener("dispose", move |event| {
            assert_eq!(event.event_type(), "dispose");
            c.fetch_add(1, Ordering::SeqCst);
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
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;
        let mut texture = Texture::new();
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);
        texture.add_event_listener("change", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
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
        assert_eq!(object["uuid"], texture.uuid.to_string());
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
        let uuid = texture.uuid.to_string();
        assert_eq!(uuid.len(), 36);
        assert_eq!(uuid.matches('-').count(), 4);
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
        use three_core::AlphaFormat;
        use three_core::ClampToEdgeWrapping;
        use three_core::CubeReflectionMapping;
        use three_core::DepthFormat;
        use three_core::DepthStencilFormat;
        use three_core::EquirectangularReflectionMapping;
        use three_core::EquirectangularRefractionMapping;
        use three_core::HalfFloatType;
        use three_core::LinearFilter;
        use three_core::LinearMipmapLinearFilter;
        use three_core::MirroredRepeatWrapping;
        use three_core::NearestFilter;
        use three_core::RGBAFormat;
        use three_core::RGFormat;
        use three_core::RedFormat;
        use three_core::RepeatWrapping;
        use three_core::UVMapping;
        use three_core::UnsignedByteType;
        assert_eq!(TextureMapping::Uv.as_u32(), UVMapping);
        assert_eq!(
            TextureMapping::CubeReflection.as_u32(),
            CubeReflectionMapping
        );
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
        texture.source.get_size_into(&mut target);
        assert_eq!(target, Vector3::new(5.0, 7.0, 0.0));
    }

    // ------------------------------------------------------------------
    // HDR mipmap generation
    // ------------------------------------------------------------------

    #[test]
    fn hdr_mipmap() {
        // Acceptance test: a 4x4 RGB ramp reduces 4x4 -> 2x2 -> 1x1 with
        // exact 2x2 box averages.
        let data: Vec<f32> = (0..48).map(|i| i as f32).collect();
        let mipmaps = generate_hdr_mipmaps(&data, 4, 4, 3).expect("valid data");
        assert_eq!(mipmaps.len(), 3);
        assert_eq!((mipmaps[0].width, mipmaps[0].height), (4, 4));
        assert_eq!(mipmaps[0].data, data);
        assert_eq!((mipmaps[1].width, mipmaps[1].height), (2, 2));
        assert_eq!(mipmaps[1].data.len(), 12);

        // Level-1 texel (0,0) averages texels (0,0),(1,0),(0,1),(1,1) = 0..12.
        assert_eq!(mipmaps[1].data[0..3], [7.5f32, 8.5, 9.5][..]);

        // Level-2 texel averages all 16 texels (channel sums 360/376/392 / 16).
        assert_eq!(mipmaps[2].data, vec![22.5f32, 23.5, 24.5]);
    }

    #[test]
    fn hdr_mipmap_odd_dimensions() {
        // 3x1 -> 1x1: the area-weighted filter averages all three texels.
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mipmaps = generate_hdr_mipmaps(&data, 3, 1, 3).expect("valid");
        assert_eq!(mipmaps.len(), 2);
        assert_eq!((mipmaps[1].width, mipmaps[1].height), (1, 1));
        assert_eq!(mipmaps[1].data, vec![4.0f32, 5.0, 6.0]);

        // 3x3 -> 1x1: average of all nine texels.
        let data: Vec<f32> = (0..27).map(|i| i as f32).collect();
        let mipmaps = generate_hdr_mipmaps(&data, 3, 3, 3).expect("valid");
        assert_eq!(mipmaps.len(), 2);

        // Channel 0 sum = 0+3+..+24 = 108, /9 = 12.
        assert_eq!(mipmaps[1].data, vec![12.0f32, 13.0, 14.0]);
    }

    #[test]
    fn hdr_mipmap_preserves_hdr_values() {
        // HDR radiance > 1.0 must survive the downsample (no clamping).
        let data = vec![
            100.0f32, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0,
            1200.0,
        ];
        let mipmaps = generate_hdr_mipmaps(&data, 2, 2, 3).expect("valid");
        assert_eq!(mipmaps[1].data, vec![550.0f32, 650.0, 750.0]);
        assert!(mipmaps[1].data.iter().all(|v| *v > 1.0));
    }

    #[test]
    fn hdr_mipmap_single_channel_and_rgba() {
        // 1 channel (luma) and 4 channels (RGBA) are both supported.
        let luma = generate_hdr_mipmaps(&[1.0f32, 3.0, 5.0, 7.0], 2, 2, 1).expect("valid");
        assert_eq!(luma.len(), 2);
        assert_eq!(luma[1].data, vec![4.0f32]);
        let rgba = generate_hdr_mipmaps(&[1.0f32; 16], 2, 2, 4).expect("valid");
        assert_eq!(rgba.len(), 2);
        assert_eq!(rgba[1].data, vec![1.0f32; 4]);
    }

    #[test]
    fn hdr_mipmap_errors() {
        assert_eq!(
            generate_hdr_mipmaps(&[0.0f32; 4], 2, 2, 0).unwrap_err(),
            TextureError::UnsupportedChannels(0)
        );
        assert_eq!(
            generate_hdr_mipmaps(&[0.0f32; 4], 2, 2, 5).unwrap_err(),
            TextureError::UnsupportedChannels(5)
        );
        assert_eq!(
            generate_hdr_mipmaps(&[0.0f32; 4], 2, 2, 3).unwrap_err(),
            TextureError::DataLengthMismatch {
                expected: 12,
                actual: 4,
                width: 2,
                height: 2,
                channels: 3,
            }
        );
        assert_eq!(
            generate_hdr_mipmaps(&[], 0, 2, 3).unwrap_err(),
            TextureError::InvalidSize(0)
        );
        assert_eq!(
            generate_hdr_mipmaps(&[], 2, 0, 3).unwrap_err(),
            TextureError::InvalidSize(0)
        );
    }

    #[test]
    fn texture_generate_hdr_mipmaps() {
        let texture = Texture::with_image(rgba(4, 4));
        let mipmaps = texture.generate_hdr_mipmaps().expect("image texture");
        assert_eq!(mipmaps.len(), 3);
        assert_eq!((mipmaps[0].width, mipmaps[0].height), (4, 4));

        // RGBA8 black -> RGB f32 zero.
        assert!(mipmaps[0].data.iter().all(|v| *v == 0.0));

        // Empty / non-image sources error out.
        let empty = Texture::new();
        assert_eq!(
            empty.generate_hdr_mipmaps().unwrap_err(),
            TextureError::EmptyTexture
        );
    }

    #[test]
    fn texture_generate_hdr_mipmaps_rgb_conversion() {
        // RGBA8 -> RGB f32 conversion normalizes to [0, 1] and drops alpha.
        let image = Image::ImageRgba8(image::ImageBuffer::from_pixel(
            2,
            2,
            image::Rgba([255u8, 128, 0, 255]),
        ));
        let texture = Texture::with_image(image);
        let mipmaps = texture.generate_hdr_mipmaps().expect("image texture");
        assert_eq!(mipmaps.len(), 2);
        assert!((mipmaps[0].data[0] - 1.0).abs() < 1e-6);
        assert!((mipmaps[0].data[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(mipmaps[0].data[2], 0.0);

        // 2x2 constant -> 1x1 constant.
        assert_eq!(mipmaps[1].data[0..3], mipmaps[0].data[0..3]);
    }

    // ------------------------------------------------------------------
    // PMREM generation
    // ------------------------------------------------------------------

    /// Builds a generator with a small explicit face size (test speed).
    ///
    /// The public [`PmremGenerator::with_size`] clamps to [`PMREM_MIN_SIZE`];
    /// the private override exercises the exact same pipeline at a fraction of
    /// the cost.
    fn pmrem_generator_at(size: u32) -> PmremGenerator {
        PmremGenerator {
            cube_size: size,
            ..PmremGenerator::default()
        }
    }

    #[test]
    fn pmrem_generate() {
        // Acceptance test: size 64 exercises both kernels — level 0 uses GGX
        // (roughness 0, direct sample) and levels 1..=3 use the integration
        // kernel (max_lod 3, integration threshold 0).
        let mut generator = pmrem_generator_at(64);
        let width = 16u32;
        let height = 8u32;
        let mut data = vec![0.0f32; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                data[idx] = x as f32 / width as f32; // R ramp
                data[idx + 1] = y as f32 / height as f32; // G ramp
                data[idx + 2] = 0.5; // B constant
            }
        }

        let pmrem = generator
            .from_equirectangular_f32(&data, width, height)
            .expect("valid equirect");
        assert_eq!(pmrem.size, 64);
        assert_eq!(pmrem.max_lod, 3);
        assert_eq!(pmrem.mipmap_count(), 4);
        assert_eq!(pmrem.faces.len(), 6);
        assert_eq!(pmrem.name, "PMREM");
        assert!(pmrem.is_pmrem_texture);
        assert_eq!(pmrem.mapping, TextureMapping::CubeReflection);
        assert_eq!(pmrem.min_filter, TextureFilter::LinearMipmapLinear);
        assert_eq!(pmrem.mag_filter, TextureFilter::Linear);
        assert_eq!(pmrem.type_, PixelType::HalfFloat);
        assert_eq!(pmrem.color_space, ColorSpace::LinearSrgb);
        for face in &pmrem.faces {
            assert_eq!(face.mipmaps.len(), 4);
            for (lod, mip) in face.mipmaps.iter().enumerate() {
                let expected = 64 >> lod;
                assert_eq!((mip.width, mip.height), (expected, expected));
                assert_eq!(mip.data.len(), expected as usize * expected as usize * 3);
                assert!(
                    mip.data.iter().all(|v| v.is_finite()),
                    "non-finite texel at lod {lod}"
                );
            }
        }

        // Roughness mapping (upstream lodToRoughness parity).
        assert!((pmrem.lod_to_roughness(0) - 0.0).abs() < 1e-6);
        assert!((pmrem.lod_to_roughness(3) - 1.0).abs() < 1e-6);
        let mid = pmrem.lod_to_roughness(1);
        assert!((mid - (1.0 - (1.0f32 - 1.0 / 3.0).sqrt())).abs() < 1e-6);

        // Inverse mapping (upstream roughnessToMip parity).
        assert!((pmrem.roughness_to_lod(0.0) - 0.0).abs() < 1e-6);
        assert!((pmrem.roughness_to_lod(1.0) - 3.0).abs() < 1e-6);
        assert!((pmrem.roughness_to_lod(0.5) - 2.25).abs() < 1e-6);
    }

    #[test]
    fn pmrem_constant_environment() {
        // A constant environment must survive every mip level unchanged
        // (energy preservation of both the GGX and integration kernels).
        let mut generator = pmrem_generator_at(64);
        let constant = [1.0f32, 2.0, 4.0];
        let data: Vec<f32> = (0..8 * 4).flat_map(|_| constant).collect();
        let pmrem = generator
            .from_equirectangular_f32(&data, 8, 4)
            .expect("valid");
        for face in &pmrem.faces {
            for mip in &face.mipmaps {
                for texel in mip.data.chunks_exact(3) {
                    assert!((texel[0] - constant[0]).abs() < 1e-3, "R {texel:?}");
                    assert!((texel[1] - constant[1]).abs() < 1e-3, "G {texel:?}");
                    assert!((texel[2] - constant[2]).abs() < 1e-3, "B {texel:?}");
                }
            }
        }

        // sample_direction returns the constant for any direction / lod.
        let dir = Vector3::new(0.3, -0.7, 0.2).normalize();
        for lod in [0.0, 1.5, 3.0] {
            let sampled = pmrem.sample_direction(&dir, lod);
            assert!((sampled[0] - constant[0]).abs() < 1e-3);
            assert!((sampled[1] - constant[1]).abs() < 1e-3);
            assert!((sampled[2] - constant[2]).abs() < 1e-3);
        }
    }

    #[test]
    fn pmrem_lod_to_roughness_parity() {
        // Hard-coded upstream PMREMGenerator.lodToRoughness cases.
        assert_eq!(PmremGenerator::lod_to_roughness(0.0, 10.0), 0.0);
        assert_eq!(PmremGenerator::lod_to_roughness(10.0, 10.0), 1.0);
        assert!((PmremGenerator::lod_to_roughness(5.0, 10.0) - (1.0 - 0.5f32.sqrt())).abs() < 1e-6);

        // max_lod <= 0 always maps to roughness 0 (upstream `maxLod > 0 ? ... : 0`).
        assert_eq!(PmremGenerator::lod_to_roughness(0.0, 0.0), 0.0);
        assert_eq!(PmremGenerator::lod_to_roughness(3.0, 0.0), 0.0);
    }

    #[test]
    fn pmrem_roughness_to_lod_parity() {
        // Hard-coded upstream PMREMUtils.roughnessToMip cases.
        let pmrem = PmremTexture {
            max_lod: 10,
            ..PmremTexture::default()
        };
        assert_eq!(pmrem.roughness_to_lod(0.0), 0.0);
        assert_eq!(pmrem.roughness_to_lod(1.0), 10.0);
        assert!((pmrem.roughness_to_lod(0.5) - 7.5).abs() < 1e-6);

        // Roughness is clamped to [0, 1].
        assert_eq!(pmrem.roughness_to_lod(2.0), 10.0);
        assert_eq!(pmrem.roughness_to_lod(-1.0), 0.0);
    }

    #[test]
    fn pmrem_hammersley_vdc_parity() {
        // Hard-coded upstream radicalInverse_VdC / hammersley cases.
        assert_eq!(radical_inverse_vdc(0), 0.0);
        assert!((radical_inverse_vdc(1) - 0.5).abs() < 1e-7);
        assert!((radical_inverse_vdc(2) - 0.25).abs() < 1e-7);
        assert!((radical_inverse_vdc(3) - 0.75).abs() < 1e-7);
        assert!((radical_inverse_vdc(4) - 0.125).abs() < 1e-7);
        let h = hammersley(1, 4);
        assert!((h.x - 0.25).abs() < 1e-7);
        assert!((h.y - 0.5).abs() < 1e-7);
    }

    #[test]
    fn pmrem_cube_face_roundtrip() {
        // face_uv(face_direction(f, x, y, size)) recovers the texel center.
        // Texel centers are strictly inside [-1, 1], so the face axis is
        // always the unique major component (no edge ties).
        for face in 0..6 {
            for (x, y) in [(0, 0), (7, 0), (0, 7), (7, 7), (3, 5)] {
                let size = 8;
                let direction = face_direction(face, x, y, size);
                let (f, u, v) = face_uv(&direction);
                assert_eq!(f, face);
                assert!((u - (x as f32 + 0.5) / size as f32).abs() < 1e-5);
                assert!((v - (y as f32 + 0.5) / size as f32).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn pmrem_equirect_sampling() {
        // A horizontal ramp equirect: u = atan2(z, x) / 2π + 0.5.
        let width = 16u32;
        let height = 8u32;
        let mut data = vec![0.0f32; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                data[((y * width + x) * 3) as usize] = x as f32 / width as f32;
            }
        }

        // +X -> u = 0.5 -> bilinear between columns 7 and 8 = (7/16 + 8/16)/2.
        let color = sample_equirect(&data, width, height, &Vector3::new(1.0, 0.0, 0.0));
        assert!((color[0] - 0.46875).abs() < 1e-5);

        // -X -> atan2 returns +π -> u = 1.0, which wraps to the u = 0 seam and
        // averages the last and first columns (the same 0.46875 for a ramp).
        let color = sample_equirect(&data, width, height, &Vector3::new(-1.0, 0.0, 0.0));
        assert!((color[0] - 0.46875).abs() < 1e-5);

        // -Z -> u = 0.25 -> bilinear between columns 3 and 4 = (3/16 + 4/16)/2.
        let color = sample_equirect(&data, width, height, &Vector3::new(0.0, 0.0, -1.0));
        assert!((color[0] - 0.21875).abs() < 1e-5);
    }

    #[test]
    fn pmrem_from_cubemap() {
        // Six constant faces with distinct colors; resampled 8 -> 16.
        let size = 8u32;
        let mut faces = Vec::new();
        for face in 0..6 {
            let value = face as f32 + 1.0;
            faces.push(vec![value; (size * size * 3) as usize]);
        }

        let mut generator = pmrem_generator_at(16);
        let pmrem = generator
            .from_cubemap_f32(&faces, size)
            .expect("valid cubemap");
        assert_eq!(pmrem.size, 16);
        for (face, pmrem_face) in pmrem.faces.iter().enumerate() {
            let expected = face as f32 + 1.0;
            let mip0 = &pmrem_face.mipmaps[0];
            for texel in mip0.data.chunks_exact(3) {
                assert!((texel[0] - expected).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn pmrem_from_cube_texture() {
        let images: Vec<Image> = (0..6).map(|_| Image::new_rgba8(4, 4)).collect();
        let cubemap = CubeTexture::with_images(images);
        let mut generator = pmrem_generator_at(8);
        let pmrem = generator.from_cubemap(&cubemap).expect("six faces");
        assert_eq!(pmrem.size, 8);
        assert!(pmrem.faces.iter().all(|face| face.mipmaps.len() == 1));

        // Black cube -> black PMREM.
        for face in &pmrem.faces {
            assert!(face.mipmaps[0].data.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn pmrem_cube_texture_errors() {
        let mut generator = pmrem_generator_at(8);

        // Wrong face count.
        let five: Vec<Image> = (0..5).map(|_| Image::new_rgba8(4, 4)).collect();
        let cubemap = CubeTexture::with_images(five);
        assert_eq!(
            generator.from_cubemap(&cubemap).unwrap_err(),
            TextureError::InvalidCubeFaces(5)
        );

        // Non-square face.
        let mut images: Vec<Image> = (0..6).map(|_| Image::new_rgba8(4, 4)).collect();
        images[2] = Image::new_rgba8(4, 8);
        let cubemap = CubeTexture::with_images(images);
        assert_eq!(
            generator.from_cubemap(&cubemap).unwrap_err(),
            TextureError::NonSquareFace(4, 8)
        );

        // Mismatched face sizes.
        let mut images: Vec<Image> = (0..6).map(|_| Image::new_rgba8(4, 4)).collect();
        images[3] = Image::new_rgba8(8, 8);
        let cubemap = CubeTexture::with_images(images);
        assert_eq!(
            generator.from_cubemap(&cubemap).unwrap_err(),
            TextureError::FaceSizeMismatch {
                expected: 4,
                actual: 8
            }
        );
    }

    #[test]
    fn pmrem_from_texture() {
        let image = Image::new_rgba8(64, 32);
        let texture = Texture::with_image(image);
        let mut generator = pmrem_generator_at(32);
        let pmrem = generator
            .from_equirectangular(&texture)
            .expect("image texture");
        assert_eq!(pmrem.size, 32);
        assert!(pmrem.is_pmrem_texture);

        // Empty texture -> EmptyTexture error.
        let empty = Texture::new();
        let mut generator = pmrem_generator_at(32);
        assert_eq!(
            generator.from_equirectangular(&empty).unwrap_err(),
            TextureError::EmptyTexture
        );
    }

    #[test]
    fn pmrem_errors() {
        let mut generator = pmrem_generator_at(16);

        // Equirect width < 4.
        assert_eq!(
            generator
                .from_equirectangular_f32(&[0.0f32; 12], 2, 2)
                .unwrap_err(),
            TextureError::InvalidEquirectWidth(2)
        );

        // Data length mismatch.
        assert_eq!(
            generator
                .from_equirectangular_f32(&[0.0f32; 4], 8, 4)
                .unwrap_err(),
            TextureError::DataLengthMismatch {
                expected: 96,
                actual: 4,
                width: 8,
                height: 4,
                channels: 3,
            }
        );

        // Wrong cube face count.
        assert_eq!(
            generator.from_cubemap_f32(&[], 8).unwrap_err(),
            TextureError::InvalidCubeFaces(0)
        );

        // Face data length mismatch.
        let short_faces: Vec<Vec<f32>> = (0..6).map(|_| vec![0.0f32; 4]).collect();
        assert_eq!(
            generator.from_cubemap_f32(&short_faces, 8).unwrap_err(),
            TextureError::DataLengthMismatch {
                expected: 192,
                actual: 4,
                width: 8,
                height: 8,
                channels: 3,
            }
        );
    }

    #[test]
    fn pmrem_with_size_clamps_to_min() {
        // Upstream _setSize: max(MIN_SIZE, floorPowerOfTwo(size)).
        assert_eq!(PmremGenerator::new().with_size(100).cube_size, 256);
        assert_eq!(PmremGenerator::new().with_size(512).cube_size, 512);
        assert_eq!(PmremGenerator::new().with_size(0).cube_size, 256);
    }

    #[test]
    fn pmrem_builder_knobs_and_dispose() {
        let generator = PmremGenerator::new()
            .with_ggx_samples(16)
            .with_integration_size(8)
            .with_integration_levels(2);
        assert_eq!(generator.ggx_samples, 16);
        assert_eq!(generator.integration_size, 8);
        assert_eq!(generator.integration_levels, 2);
        let mut generator = pmrem_generator_at(16);
        let data = vec![1.0f32; 8 * 4 * 3];
        generator
            .from_equirectangular_f32(&data, 8, 4)
            .expect("valid");
        assert!(generator.source.is_some());
        generator.dispose();
        assert!(generator.source.is_none());
    }

    #[test]
    fn pmrem_blur() {
        // The fromScene blur preserves a constant environment.
        let mut generator = pmrem_generator_at(16);
        let constant = [3.0f32, 5.0, 7.0];
        let data: Vec<f32> = (0..8 * 4).flat_map(|_| constant).collect();
        generator
            .from_equirectangular_f32(&data, 8, 4)
            .expect("valid");
        let blurred = generator.blur(0.5).expect("cached source");
        for face in &blurred.faces {
            for texel in face.mipmaps[0].data.chunks_exact(3) {
                assert!((texel[0] - constant[0]).abs() < 1e-3);
                assert!((texel[1] - constant[1]).abs() < 1e-3);
                assert!((texel[2] - constant[2]).abs() < 1e-3);
            }
        }

        // No cached source -> None.
        let mut empty = pmrem_generator_at(16);
        assert!(empty.blur(0.5).is_none());
    }

    #[test]
    fn pmrem_ggx_convolution_constant() {
        // Constant environment -> constant output for any roughness.
        let constant = [2.0f32, 4.0, 8.0];
        for roughness in [0.0, 0.1, 0.5, 1.0] {
            let out = ggx_convolution(|_, _| constant, &Vector3::UNIT_Z, roughness, 0.0, 16);
            assert!((out[0] - constant[0]).abs() < 1e-3);
            assert!((out[1] - constant[1]).abs() < 1e-3);
            assert!((out[2] - constant[2]).abs() < 1e-3);
        }
    }

    #[test]
    fn pmrem_ggx_integration_constant() {
        let constant = [2.0f32, 4.0, 8.0];
        for roughness in [0.0, 0.1, 0.5, 1.0] {
            let out = ggx_integration(|_, _| constant, &Vector3::UNIT_Z, roughness, 0.0, 4);
            assert!((out[0] - constant[0]).abs() < 1e-3);
            assert!((out[1] - constant[1]).abs() < 1e-3);
            assert!((out[2] - constant[2]).abs() < 1e-3);
        }
    }

    #[test]
    fn pmrem_blur_kernel_constant() {
        let constant = [1.0f32, 2.0, 3.0];
        for sigma in [0.1, 0.5, 1.0] {
            let out = spherical_gaussian_blur(|_| constant, &Vector3::UNIT_Z, sigma, 20);
            assert!((out[0] - constant[0]).abs() < 1e-3);
            assert!((out[1] - constant[1]).abs() < 1e-3);
            assert!((out[2] - constant[2]).abs() < 1e-3);
        }

        // sigma <= 0 returns the direct sample.
        let out = spherical_gaussian_blur(|_| constant, &Vector3::UNIT_Z, 0.0, 20);
        assert_eq!(out, constant);
    }

    #[test]
    fn pmrem_texture_accessors() {
        let mut pmrem = PmremTexture {
            size: 8,
            max_lod: 0,
            faces: vec![
                PmremFace {
                    mipmaps: vec![PmremMipmap {
                        width: 8,
                        height: 8,
                        data: vec![1.0f32; 8 * 8 * 3],
                    }],
                };
                6
            ],
            name: "PMREM".to_string(),
            is_pmrem_texture: true,
            mapping: TextureMapping::CubeReflection,
            min_filter: TextureFilter::LinearMipmapLinear,
            mag_filter: TextureFilter::Linear,
            type_: PixelType::HalfFloat,
            color_space: ColorSpace::LinearSrgb,
        };
        assert_eq!(pmrem.face(0).unwrap().mipmap(0).unwrap().width, 8);
        assert!(pmrem.face(6).is_none());
        assert!(pmrem.face_mut(5).is_some());
        assert_eq!(pmrem.mipmap_count(), 1);
        assert!(!pmrem.is_empty());

        // Bilinear sample of a constant face is the constant.
        let color = pmrem.sample(2, 0, 0.5, 0.5).expect("face 2");
        assert_eq!(color, [1.0f32, 1.0, 1.0]);
        assert!(pmrem.sample(6, 0, 0.5, 0.5).is_none());
        assert!(pmrem.sample(0, 1, 0.5, 0.5).is_none());

        // Out-of-range mip clamps in sample_direction.
        let sampled = pmrem.sample_direction(&Vector3::UNIT_X, 99.0);
        assert_eq!(sampled, [1.0f32, 1.0, 1.0]);

        // Face mutation is visible through the accessor.
        pmrem.face_mut(0).unwrap().mipmaps[0].data[0] = 9.0;
        assert_eq!(pmrem.face(0).unwrap().mipmaps[0].data[0], 9.0);
    }

    #[test]
    fn pmrem_texture_default_is_empty() {
        let pmrem = PmremTexture::default();
        assert!(pmrem.is_empty());
        assert_eq!(pmrem.mipmap_count(), 1);
        assert_eq!(pmrem.sample_direction(&Vector3::UNIT_Z, 0.0), [0.0; 3]);
        assert_eq!(PmremFace::default().mipmap(0), None);
    }

    #[test]
    fn pmrem_texture_send_sync() {
        // PMREM results are inserted into `World` as `Send + Sync` resources.
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<PmremTexture>();
        assert_send_sync::<PmremFace>();
        assert_send_sync::<PmremMipmap>();
        assert_send_sync::<HdrMipmap>();
        assert_send_sync::<PmremGenerator>();
        assert_send_sync::<TextureError>();
    }

    #[test]
    fn pmrem_degenerate_roughness_and_inputs_are_finite() {
        let pmrem = PmremTexture {
            max_lod: 10,
            ..PmremTexture::default()
        };
        assert_eq!(pmrem.roughness_to_lod(0.0), 0.0);
        assert_eq!(pmrem.roughness_to_lod(-1.0), 0.0);
        assert_eq!(pmrem.roughness_to_lod(2.0), 10.0);
        assert_eq!(pmrem.roughness_to_lod(f32::NAN), 0.0);
        assert!(pmrem.roughness_to_lod(f32::INFINITY).is_finite());
        assert_eq!(pmrem.lod_to_roughness(0), 0.0);
        assert!((pmrem.lod_to_roughness(10) - 1.0).abs() < 1e-6);

        let sample = |_: &Vector3, _: f32| [1.0f32, 2.0, 3.0];
        for roughness in [0.0, 0.5, 1.0, f32::NAN, -1.0, 2.0, f32::INFINITY] {
            let out = ggx_convolution(sample, &Vector3::UNIT_Z, roughness, 0.0, 8);
            assert!(out.iter().all(|v| v.is_finite()), "roughness {roughness}: {out:?}");
            let out = ggx_integration(sample, &Vector3::UNIT_Z, roughness, 0.0, 2);
            assert!(out.iter().all(|v| v.is_finite()), "roughness {roughness}: {out:?}");
        }
        for sigma in [0.0, f32::NAN, f32::INFINITY, 0.5] {
            let out = spherical_gaussian_blur(|_| [1.0, 2.0, 3.0], &Vector3::UNIT_Z, sigma, 8);
            assert!(out.iter().all(|v| v.is_finite()), "sigma {sigma}: {out:?}");
        }
        assert_eq!(spherical_gaussian_blur(|_| [1.0; 3], &Vector3::UNIT_Z, f32::INFINITY, 8), [1.0; 3]);

        // Zero direction and undersized PMREM data must not produce NaN or panic.
        let face = PmremFace {
            mipmaps: vec![PmremMipmap {
                width: 4,
                height: 4,
                data: vec![1.0; 4 * 4 * 3],
            }],
        };
        let pmrem = PmremTexture {
            faces: vec![face; 6],
            ..PmremTexture::default()
        };
        assert_eq!(pmrem.sample_direction(&Vector3::ZERO, 0.0), [1.0; 3]);
        let malformed = PmremTexture {
            max_lod: u32::MAX,
            faces: vec![PmremFace {
                mipmaps: vec![PmremMipmap {
                    width: 4,
                    height: 4,
                    data: vec![1.0; 2],
                }],
            }],
            ..PmremTexture::default()
        };
        assert_eq!(malformed.mipmap_count(), u32::MAX as usize + 1);
        assert_eq!(malformed.sample(0, 0, 0.5, 0.5), Some([0.0; 3]));
        assert_eq!(malformed.sample_direction(&Vector3::UNIT_X, 0.0), [0.0; 3]);
    }
}
