//! # three-materials prelude
//!
//! The ergonomic entry point for the [`three-materials`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_materials::prelude::*;`
//! instead of importing from each module individually. The re-exports are
//! glob-based so that new public items added to a module automatically appear
//! in the prelude without this file needing to be touched.
//!
//! ```rust
//! use three_materials::prelude::*;
//!
//! let texture = Texture::default();
//! assert!(texture.flip_y);
//! assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
//!
//! let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());
//! assert_eq!(material.opacity(), 1.0);
//! ```
//!
//! ## Modules re-exported
//!
//! * [`canvas_texture`] — `CanvasTexture`
//! * [`cube_texture`] — `CubeTexture`
//! * [`data_texture`] — `DataTexture`
//! * [`line_dashed_material`] — `LineDashedMaterial`, `LineDashedMaterialParameters`
//! * [`line_material`] — `LineBasicMaterial`, `LineBasicMaterialParameters`
//! * [`material`] — the [`Material`] trait, [`Side`], [`Blending`],
//!   [`BlendingFactor`], [`BlendingEquation`], [`Precision`], [`FrontFace`],
//!   [`CullFace`], [`Uuid`]
//! * [`mesh_basic`] — `MeshBasicMaterial`, `MeshBasicMaterialParameters`
//! * [`mesh_depth`] — `MeshDepthMaterial`, `MeshDepthMaterialParameters`
//! * [`mesh_distance`] — `MeshDistanceMaterial`, `MeshDistanceMaterialParameters`
//! * [`mesh_lambert`] — `MeshLambertMaterial`, `MeshLambertMaterialParameters`
//! * [`mesh_matcap`] — `MeshMatcapMaterial`, `MeshMatcapMaterialParameters`
//! * [`mesh_normal`] — `MeshNormalMaterial`, `MeshNormalMaterialParameters`
//! * [`mesh_phong`] — `MeshPhongMaterial`, `MeshPhongMaterialParameters`
//! * [`mesh_physical`] — `MeshPhysicalMaterial`, `MeshPhysicalMaterialParameters`
//! * [`mesh_standard`] — `MeshStandardMaterial`, `MeshStandardMaterialParameters`
//! * [`mesh_toon`] — `MeshToonMaterial`, `MeshToonMaterialParameters`
//! * [`points_material`] — `PointsMaterial`, `PointsMaterialParameters`
//! * [`raw_shader_material`] — `RawShaderMaterial`, `RawShaderMaterialParameters`
//! * [`shader_material`] — `ShaderMaterial`, `ShaderMaterialParameters`,
//!   `Uniform`, `UniformsGroup`, `GLSLVersion`
//! * [`shadow_material`] — `ShadowMaterial`, `ShadowMaterialParameters`
//! * [`sprite_material`] — `SpriteMaterial`, `SpriteMaterialParameters`
//! * [`texture`] — [`Texture`], [`TextureFilter`], [`Wrapping`],
//!   [`TextureMapping`], [`PixelFormat`], [`PixelType`], [`Mipmap`]
//! * [`texture_source`] — [`TextureSource`], [`TextureData`], [`Image`]
//! * [`video_texture`] — `VideoTexture`
//!
//! # Image conversion
//!
//! The [`image`] crate is the canonical source of raster data: it is what
//! `ImageLoader` / `TextureLoader` decode into. The free functions at the
//! bottom of this module bridge [`image::DynamicImage`] into the engine's
//! [`Texture`] / [`DataTexture`] model:
//!
//! * [`pixel_format_for_image`], [`pixel_type_for_image`] and
//!   [`pixel_format_name`] map an image's [`image::ColorType`] onto the
//!   engine's texture enums (RGBA8 -> [`PixelFormat::Rgba`],
//!   Luma8 -> [`PixelFormat::Red`]).
//! * [`generate_mipmaps`] builds a full mip chain with
//!   [`image::imageops::resize`] and a [`image::imageops::FilterType::Triangle`]
//!   filter, halving each level until 1x1.
//! * [`texture_from_image`] and [`data_texture_from_image`] build
//!   ready-to-upload textures.
//! * [`image_from_texture`] extracts the image payload back out of a texture.
//!
//! # HDR & PMREM
//!
//! For image-based lighting the prelude also bridges [`image::DynamicImage`]
//! into the floating-point pipeline:
//!
//! * [`hdr_mipmaps_from_image`] builds an [`HdrMipmap`] chain (raw `f32`
//!   texels) so HDR radiance values greater than `1.0` survive the downsample.
//! * [`pmrem_from_image`] generates a [`PmremTexture`] (Prefiltered Mipmap
//!   Radiance Environment Map) from an equirectangular image, and
//!   [`pmrem_from_image_with_size`] lets the caller pin the cube face size.
//!
//! [`image`]: https://docs.rs/image
//! [`image::DynamicImage`]: https://docs.rs/image/latest/image/enum.DynamicImage.html
//! [`image::ColorType`]: https://docs.rs/image/latest/image/enum.ColorType.html
//! [`image::imageops::resize`]: https://docs.rs/image/latest/image/imageops/fn.resize.html
//! [`image::imageops::FilterType::Triangle`]: https://docs.rs/image/latest/image/imageops/enum.FilterType.html#variant.Triangle

// NOTE: `prelude` itself is intentionally NOT re-exported (that would be a
// self-referential glob). Every other public module is.
#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]
// Defensive: the prelude mirrors the crate root's glob structure. If two
// modules ever re-export the same name (e.g. `Uuid` was briefly defined in
// both `material.rs` and `texture_source.rs` before the orchestrator
// centralized it in `three-core`), the prelude must not add a warning on top
// of the crate root's.
#![allow(
    ambiguous_glob_reexports,
    reason = "the prelude mirrors lib.rs's glob structure; keep it warning-free if a duplicate name ever reappears"
)]

use image::DynamicImage;
use image::imageops::FilterType;
use image::imageops::resize;

pub use crate::canvas_texture::*;
pub use crate::cube_texture::*;
pub use crate::data_texture::*;
pub use crate::line_dashed_material::*;
pub use crate::line_material::*;
pub use crate::material::*;
pub use crate::mesh_basic::*;
pub use crate::mesh_depth::*;
pub use crate::mesh_distance::*;
pub use crate::mesh_lambert::*;
pub use crate::mesh_matcap::*;
pub use crate::mesh_normal::*;
pub use crate::mesh_phong::*;
pub use crate::mesh_physical::*;
pub use crate::mesh_standard::*;
pub use crate::mesh_toon::*;
pub use crate::points_material::*;
pub use crate::raw_shader_material::*;
pub use crate::shader_material::*;
pub use crate::shadow_material::*;
pub use crate::sprite_material::*;
pub use crate::texture::*;
pub use crate::texture_source::*;
pub use crate::video_texture::*;

// NOTE: `DataTexture`, `Mipmap`, `PixelFormat`, `PixelType`, `Texture` and
// `TextureData` are already in scope through the `pub use crate::...::*;`
// glob re-exports above. Do not add explicit private imports for them: a
// private import shadows the public glob re-export (`hidden_glob_reexports`).

/// Maps an [`image::ColorType`] onto the engine's [`PixelFormat`].
///
/// The channel layout is what matters: Luma8 -> [`PixelFormat::Red`],
/// LumaA8 -> [`PixelFormat::Rg`], RGB8 -> [`PixelFormat::Rgb`] and
/// RGBA8 -> [`PixelFormat::Rgba`]. 16-bit and floating-point images keep their
/// channel layout (the bit depth is carried by [`PixelType`]).
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::{pixel_format_for_image, PixelFormat};
///
/// let rgba = DynamicImage::new_rgba8(1, 1);
/// assert_eq!(pixel_format_for_image(&rgba), PixelFormat::Rgba);
///
/// let luma = DynamicImage::new_luma8(1, 1);
/// assert_eq!(pixel_format_for_image(&luma), PixelFormat::Red);
/// ```
#[must_use]
#[inline]

pub fn pixel_format_for_image(image: &DynamicImage) -> PixelFormat {

    match image.color() {
        image::ColorType::L8 | image::ColorType::L16 => PixelFormat::Red,
        image::ColorType::La8 | image::ColorType::La16 => PixelFormat::Rg,
        image::ColorType::Rgb8 | image::ColorType::Rgb16 | image::ColorType::Rgb32F => {
            PixelFormat::Rgb
        }
        image::ColorType::Rgba8 | image::ColorType::Rgba16 | image::ColorType::Rgba32F => {
            PixelFormat::Rgba
        }
        _ => PixelFormat::Rgba,
    }
}

/// Maps an [`image::ColorType`] onto the engine's [`PixelType`].
///
/// 8-bit images map to [`PixelType::UnsignedByte`], 16-bit images to
/// [`PixelType::UnsignedShort`] and 32-bit float images to
/// [`PixelType::Float`].
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::{pixel_type_for_image, PixelType};
///
/// let rgba = DynamicImage::new_rgba8(1, 1);
/// assert_eq!(pixel_type_for_image(&rgba), PixelType::UnsignedByte);
/// ```
#[must_use]
#[inline]

pub fn pixel_type_for_image(image: &DynamicImage) -> PixelType {

    match image.color() {
        image::ColorType::L8
        | image::ColorType::La8
        | image::ColorType::Rgb8
        | image::ColorType::Rgba8 => PixelType::UnsignedByte,
        image::ColorType::L16
        | image::ColorType::La16
        | image::ColorType::Rgb16
        | image::ColorType::Rgba16 => PixelType::UnsignedShort,
        image::ColorType::Rgb32F | image::ColorType::Rgba32F => PixelType::Float,
        _ => PixelType::UnsignedByte,
    }
}

/// Returns the GPU internal-format name recorded on [`Texture::internal_format`]
/// for an image of the given color type.
///
/// The names are the conventional OpenGL/wgpu spellings (`R8`, `RGBA8`,
/// `RGBA16`, ...). Unknown color types fall back to `RGBA8`.
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::pixel_format_name;
///
/// assert_eq!(pixel_format_name(&DynamicImage::new_luma8(1, 1)), "R8");
/// assert_eq!(pixel_format_name(&DynamicImage::new_rgba8(1, 1)), "RGBA8");
/// ```
#[must_use]
#[inline]

pub fn pixel_format_name(image: &DynamicImage) -> &'static str {

    match image.color() {
        image::ColorType::L8 => "R8",
        image::ColorType::La8 => "LA8",
        image::ColorType::Rgb8 => "RGB8",
        image::ColorType::Rgba8 => "RGBA8",
        image::ColorType::L16 => "R16",
        image::ColorType::La16 => "LA16",
        image::ColorType::Rgb16 => "RGB16",
        image::ColorType::Rgba16 => "RGBA16",
        image::ColorType::Rgb32F => "RGB32F",
        image::ColorType::Rgba32F => "RGBA32F",
        _ => "RGBA8",
    }
}

/// Halves one mip level with a triangle filter.
///
/// The pixel layout of the input is preserved: RGBA8 stays RGBA8, Luma8 stays
/// Luma8, and so on. Images with an unsupported layout are converted to RGBA8.

fn halve_mipmap(level: &DynamicImage) -> DynamicImage {

    let next_width = (level.width() / 2).max(1);

    let next_height = (level.height() / 2).max(1);

    match level {
        DynamicImage::ImageRgba8(image) => {
            DynamicImage::ImageRgba8(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageLuma8(image) => {
            DynamicImage::ImageLuma8(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageRgb8(image) => {
            DynamicImage::ImageRgb8(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageLumaA8(image) => {
            DynamicImage::ImageLumaA8(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageRgba16(image) => {
            DynamicImage::ImageRgba16(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageLuma16(image) => {
            DynamicImage::ImageLuma16(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageRgba32F(image) => {
            DynamicImage::ImageRgba32F(resize(image, next_width, next_height, FilterType::Triangle))
        }
        DynamicImage::ImageRgb32F(image) => {
            DynamicImage::ImageRgb32F(resize(image, next_width, next_height, FilterType::Triangle))
        }
        _ => DynamicImage::ImageRgba8(resize(level, next_width, next_height, FilterType::Triangle)),
    }
}

/// Generates a complete mipmap chain for `image`.
///
/// Level 0 is the source image itself; every subsequent level is produced by
/// [`image::imageops::resize`] with [`image::imageops::FilterType::Triangle`]
/// at half the previous dimensions (clamped to a minimum of 1x1). The chain
/// therefore contains `floor(log2(max(width, height))) + 1` levels and always
/// terminates at 1x1.
///
/// Each [`Mipmap`] stores the raw, native-endian bytes of its level in the same
/// pixel layout as the source image (RGBA8 for an RGBA8 source, R8 for a Luma8
/// source, ...).
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::generate_mipmaps;
///
/// let mipmaps = generate_mipmaps(&DynamicImage::new_rgba8(8, 4));
/// assert_eq!(mipmaps.len(), 4);
/// assert_eq!((mipmaps[0].width, mipmaps[0].height), (8, 4));
/// assert_eq!((mipmaps[3].width, mipmaps[3].height), (1, 1));
/// ```
#[must_use]

pub fn generate_mipmaps(image: &DynamicImage) -> Vec<Mipmap> {

    let mut mipmaps = Vec::new();

    let mut level = image.clone();

    loop {

        let width = level.width();

        let height = level.height();

        mipmaps.push(Mipmap {
            width,
            height,
            data: level.as_bytes().to_vec(),
        });

        if width <= 1 && height <= 1 {

            break;
        }

        level = halve_mipmap(&level);
    }

    mipmaps
}

/// Builds a [`Texture`] from an [`image::DynamicImage`].
///
/// The image is stored in [`TextureData::Image`], `flip_y` is set to `true`
/// (the Three.js `Texture` default), `generate_mipmaps` is enabled, the
/// `source.needs_update` flag is raised, and a full mipmap chain is generated
/// with [`generate_mipmaps`]. The pixel [`PixelFormat`] / [`PixelType`] are
/// derived from the image color type, and the GPU internal-format name is
/// recorded in [`Texture::internal_format`] (RGBA8 -> `"RGBA8"`,
/// Luma8 -> `"R8"`).
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::{texture_from_image, PixelFormat, TextureData};
///
/// let texture = texture_from_image(&DynamicImage::new_rgba8(2, 2));
/// assert!(matches!(texture.source.data, TextureData::Image(_)));
/// assert!(texture.source.needs_update);
/// assert_eq!(texture.format, PixelFormat::Rgba);
/// assert_eq!(texture.mipmaps.len(), 2);
/// ```
#[must_use]

pub fn texture_from_image(image: &DynamicImage) -> Texture {

    let mut texture = Texture::default();

    texture.source.data = TextureData::Image(image.clone());

    texture.source.needs_update = true;

    texture.generate_mipmaps = true;

    texture.flip_y = true;

    texture.format = pixel_format_for_image(image);

    texture.type_ = pixel_type_for_image(image);

    texture.internal_format = Some(pixel_format_name(image).to_string());

    texture.mipmaps = generate_mipmaps(image);

    texture
}

/// Builds a [`DataTexture`] from an [`image::DynamicImage`].
///
/// Unlike [`texture_from_image`], the resulting texture follows the
/// `DataTexture` defaults from upstream `DataTexture.js`: `flip_y = false`,
/// `generate_mipmaps = false`, and the raw bytes are stored in
/// [`TextureData::Data`] (and duplicated into [`DataTexture::data`]).
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::{data_texture_from_image, TextureData};
///
/// let texture = data_texture_from_image(&DynamicImage::new_luma8(2, 2));
/// assert_eq!(texture.width, 2);
/// assert_eq!(texture.height, 2);
/// assert!(!texture.texture.flip_y);
/// assert!(!texture.texture.generate_mipmaps);
/// assert!(matches!(texture.texture.source.data, TextureData::Data(_)));
/// ```
#[must_use]

pub fn data_texture_from_image(image: &DynamicImage) -> DataTexture {

    let data = image.as_bytes().to_vec();

    let mut texture = texture_from_image(image);

    texture.flip_y = false;

    texture.generate_mipmaps = false;

    texture.mipmaps.clear();

    texture.source.data = TextureData::Data(data.clone());

    DataTexture {
        data,
        width: image.width(),
        height: image.height(),
        format: pixel_format_for_image(image),
        type_: pixel_type_for_image(image),
        texture,
    }
}

/// Extracts the [`image::DynamicImage`] payload from a texture's source.
///
/// Returns `None` for [`TextureData::Data`], [`TextureData::Canvas`],
/// [`TextureData::Video`] and [`TextureData::Empty`] sources.
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::{image_from_texture, texture_from_image};
///
/// let image = DynamicImage::new_rgba8(1, 1);
/// let texture = texture_from_image(&image);
/// assert!(image_from_texture(&texture).is_some());
/// ```
#[must_use]
#[inline]

pub fn image_from_texture(texture: &Texture) -> Option<&DynamicImage> {

    match &texture.source.data {
        TextureData::Image(image) => Some(image),
        _ => None,
    }
}

/// Generates an HDR (floating-point) mipmap chain from an
/// [`image::DynamicImage`].
///
/// The image is converted to RGB `f32` and passed to
/// [`generate_hdr_mipmaps`], so HDR radiance values greater than `1.0` survive
/// the downsample (unlike [`generate_mipmaps`], which stores `u8` texels).
/// The chain always terminates at 1×1.
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::prelude::hdr_mipmaps_from_image;
///
/// let mipmaps = hdr_mipmaps_from_image(&DynamicImage::new_rgba8(4, 4)).unwrap();
/// assert_eq!(mipmaps.len(), 3); // 4x4 -> 2x2 -> 1x1
/// assert_eq!((mipmaps[0].width, mipmaps[0].height), (4, 4));
/// ```

pub fn hdr_mipmaps_from_image(image: &DynamicImage) -> Result<Vec<HdrMipmap>, TextureError> {

    let rgb = image.to_rgb32f();

    generate_hdr_mipmaps(rgb.as_raw(), rgb.width(), rgb.height(), 3)
}

/// Generates a [`PmremTexture`] from an equirectangular [`image::DynamicImage`].
///
/// Convenience for `PmremGenerator::new().from_equirectangular(...)`: the cube
/// face size is one quarter of the image width, rounded down to a power of two
/// and clamped to [`PMREM_MIN_SIZE`] (upstream `PMREMGenerator.fromEquirectangular`).
///
/// Generating a full PMREM is expensive (the default face size is 256), so the
/// doctest only checks the signature; the unit tests exercise the small-size
/// path.
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::{PmremTexture, TextureError};
/// use three_materials::prelude::pmrem_from_image;
///
/// let _gen: fn(&DynamicImage) -> Result<PmremTexture, TextureError> = pmrem_from_image;
/// ```

pub fn pmrem_from_image(image: &DynamicImage) -> Result<PmremTexture, TextureError> {

    let texture = Texture::with_image(image.clone());

    PmremGenerator::new().from_equirectangular(&texture)
}

/// Generates a [`PmremTexture`] from an equirectangular [`image::DynamicImage`]
/// with an explicit cube face size.
///
/// The size is clamped to `max(PMREM_MIN_SIZE, floor_power_of_two(size))`
/// (upstream `_setSize`). Prefer [`pmrem_from_image`] when the default
/// width-derived size is acceptable.
///
/// ```rust
/// use image::DynamicImage;
/// use three_materials::{PmremTexture, TextureError};
/// use three_materials::prelude::pmrem_from_image_with_size;
///
/// let _gen: fn(&DynamicImage, u32) -> Result<PmremTexture, TextureError> =
///     pmrem_from_image_with_size;
/// ```

pub fn pmrem_from_image_with_size(
    image: &DynamicImage,
    size: u32,
) -> Result<PmremTexture, TextureError> {

    let texture = Texture::with_image(image.clone());

    PmremGenerator::new()
        .with_size(size)
        .from_equirectangular(&texture)
}
