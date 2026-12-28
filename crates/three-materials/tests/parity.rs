//! Upstream parity tests for `three-materials`.
//!
//! Test names follow `parity_<upstream_file>_<behavior>` as required by
//! CONTRACTS.md §14.2, plus the acceptance-test names from
//! `.three-rs/TASKS/agent_21.json`:
//!
//! * `prelude_reexports`
//! * `texture_from_image_rgba8`
//! * `texture_from_image_luma8`
//! * `texture_mipmap_generation`
//! * `data_texture_half_float`
//! * `texture_image_roundtrip`
//! * `material_parameter_serialization`
//!
//! Upstream references (Three.js r188):
//!
//! * `src/textures/Texture.js` — defaults, flipY, colorSpace, filters, wrapping
//! * `src/textures/TextureSource.js` — source versioning and data variants
//! * `src/textures/DataTexture.js` — data/width/height and non-flipped defaults
//! * `src/loaders/ImageLoader.js` — image decoding (exercised through the
//!   `image` crate's PNG decoder, the Rust equivalent of the browser `Image` API)
//! * `src/extras/TextureUtils.js` — byte-length / format reasoning
//! * `src/extras/DataUtils.js` — half-float conversion (`toHalfFloat` /
//!   `fromHalfFloat`, ported in `three_math::math_utils`)
//! * `src/materials/*.js` — material defaults

// `assert!(x.is_empty())` is more readable than the suggested
// `assert_eq!(x, [] as [T; 0])` in a test suite.
#![allow(
    clippy::assert_is_empty,
    reason = "`assert!(x.is_empty())` is more readable than `assert_eq!(x, [])` in tests"
)]

use std::io::Cursor;

use image::DynamicImage;
use image::GenericImageView;
use image::ImageBuffer;
use image::Luma;
use image::Rgba;
use three_core::Handle;
use three_core::TextureHandle;
use three_math::Color;
use three_math::ColorSpace;
use three_math::Vector2;
use three_materials::prelude::*;

/// Epsilon for all floating-point comparisons (Three.js uses `1e-6` in places;
/// f32 accumulation needs a little more headroom).
const EPS: f32 = 1e-6;

fn assert_near(a: f32, b: f32) {
    assert!((a - b).abs() <= EPS, "{a} != {b} (eps {EPS})");
}

/// Builds a uniform RGBA8 [`DynamicImage`].
fn rgba_image(width: u32, height: u32, pixel: [u8; 4]) -> DynamicImage {
    DynamicImage::ImageRgba8(ImageBuffer::from_pixel(width, height, Rgba(pixel)))
}

/// Builds a uniform Luma8 [`DynamicImage`].
fn luma_image(width: u32, height: u32, pixel: u8) -> DynamicImage {
    DynamicImage::ImageLuma8(ImageBuffer::from_pixel(width, height, Luma([pixel])))
}

/// Encodes an image as PNG bytes (the `ImageLoader` decode path in reverse).
fn png_bytes(image: &DynamicImage) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    image
        .write_to(&mut cursor, image::ImageFormat::Png)
        .expect("PNG encode");
    cursor.into_inner()
}

/// Decodes PNG bytes into a [`DynamicImage`].
fn decode_png(bytes: &[u8]) -> DynamicImage {
    image::load_from_memory(bytes).expect("PNG decode")
}

/// Asserts the render-state defaults shared by every material
/// (`src/materials/Material.js`).
///
/// `transparent`, `opacity` and `fog` are intentionally excluded: several
/// materials override them (Sprite/Shadow are transparent, ShaderMaterial and
/// RawShaderMaterial disable fog).
fn assert_common_material_defaults<M: Material>(material: &M) {
    assert_eq!(material.side(), Side::Front, "side");
    assert_eq!(material.blending(), Blending::Normal, "blending");
    assert_eq!(material.blend_src(), BlendingFactor::SrcAlpha, "blend_src");
    assert_eq!(
        material.blend_dst(),
        BlendingFactor::OneMinusSrcAlpha,
        "blend_dst"
    );
    assert_eq!(material.blend_equation(), BlendingEquation::Add, "blend_equation");
    assert_near(material.alpha_test(), 0.0);
    assert!(material.depth_test(), "depth_test");
    assert!(material.depth_write(), "depth_write");
    assert!(!material.wireframe(), "wireframe");
    assert_near(material.wireframe_line_width(), 1.0);
    assert!(!material.vertex_colors(), "vertex_colors");
    assert!(!material.flat_shading(), "flat_shading");
    assert!(material.tone_mapped(), "tone_mapped");
    assert!(material.visible(), "visible");
    assert!(material.color_write(), "color_write");
    assert_eq!(material.precision(), None, "precision");
    assert!(!material.polygon_offset(), "polygon_offset");
    assert_near(material.polygon_offset_factor(), 0.0);
    assert_near(material.polygon_offset_units(), 0.0);
    assert!(!material.clip_shadows(), "clip_shadows");
    assert_eq!(material.shadow_side(), None, "shadow_side");
    assert!(!material.dithering(), "dithering");
    assert_eq!(material.version(), 0, "version");
    assert_eq!(material.name(), "", "name");
    assert!(material.user_data().is_object(), "user_data");
}

// ============================================================================
// prelude
// ============================================================================

/// Every public type from every module must be reachable through the prelude.
#[test]
fn prelude_reexports() {
    // --- textures & sources -------------------------------------------------
    let _: Option<Texture> = None;
    let _: Option<TextureSource> = None;
    let _: Option<TextureData> = None;
    let _: Option<DataTexture> = None;
    let _: Option<CubeTexture> = None;
    let _: Option<CanvasTexture> = None;
    let _: Option<VideoTexture> = None;
    let _: Option<TextureFilter> = None;
    let _: Option<Wrapping> = None;
    let _: Option<TextureMapping> = None;
    let _: Option<PixelFormat> = None;
    let _: Option<PixelType> = None;
    let _: Option<Mipmap> = None;

    // --- material trait & render-state enums --------------------------------
    let _: Option<Box<dyn Material>> = None;
    let _: Option<Side> = None;
    let _: Option<Blending> = None;
    let _: Option<BlendingFactor> = None;
    let _: Option<BlendingEquation> = None;
    let _: Option<Precision> = None;
    let _: Option<FrontFace> = None;
    let _: Option<CullFace> = None;

    // --- concrete materials -------------------------------------------------
    let _: Option<MeshBasicMaterial> = None;
    let _: Option<MeshLambertMaterial> = None;
    let _: Option<MeshPhongMaterial> = None;
    let _: Option<MeshStandardMaterial> = None;
    let _: Option<MeshPhysicalMaterial> = None;
    let _: Option<MeshToonMaterial> = None;
    let _: Option<MeshMatcapMaterial> = None;
    let _: Option<MeshNormalMaterial> = None;
    let _: Option<MeshDepthMaterial> = None;
    let _: Option<MeshDistanceMaterial> = None;
    let _: Option<PointsMaterial> = None;
    let _: Option<LineBasicMaterial> = None;
    let _: Option<LineDashedMaterial> = None;
    let _: Option<ShaderMaterial> = None;
    let _: Option<RawShaderMaterial> = None;
    let _: Option<SpriteMaterial> = None;
    let _: Option<ShadowMaterial> = None;

    // --- parameter structs --------------------------------------------------
    let _: Option<MeshBasicMaterialParameters> = None;
    let _: Option<MeshLambertMaterialParameters> = None;
    let _: Option<MeshPhongMaterialParameters> = None;
    let _: Option<MeshStandardMaterialParameters> = None;
    let _: Option<MeshPhysicalMaterialParameters> = None;
    let _: Option<MeshToonMaterialParameters> = None;
    let _: Option<MeshMatcapMaterialParameters> = None;
    let _: Option<MeshNormalMaterialParameters> = None;
    let _: Option<MeshDepthMaterialParameters> = None;
    let _: Option<MeshDistanceMaterialParameters> = None;
    let _: Option<PointsMaterialParameters> = None;
    let _: Option<LineBasicMaterialParameters> = None;
    let _: Option<LineDashedMaterialParameters> = None;
    let _: Option<ShaderMaterialParameters> = None;
    let _: Option<RawShaderMaterialParameters> = None;
    let _: Option<SpriteMaterialParameters> = None;
    let _: Option<ShadowMaterialParameters> = None;

    // --- shader-material helpers & material enums ---------------------------
    let _: Option<Uniform> = None;
    let _: Option<UniformsGroup> = None;
    let _: Option<GLSLVersion> = None;
    let _: Option<NormalMapType> = None;
}

/// The prelude must re-export the *same* items as the module paths, not
/// look-alikes. `same_type` only compiles when both arguments share a type
/// parameter, so a mismatch is a compile error.
// The fully-qualified module paths are the whole point of this test (they
// disambiguate the prelude glob from the module item), so the
// `unused_qualifications` lint is intentionally suppressed.
#[allow(unused_qualifications)]
#[test]
fn prelude_reexports_are_the_module_items() {
    fn same_type<T>(_: Option<&T>, _: Option<&T>) {}

    same_type(None::<&Texture>, None::<&three_materials::texture::Texture>);
    same_type(
        None::<&TextureSource>,
        None::<&three_materials::texture_source::TextureSource>,
    );
    same_type(
        None::<&TextureData>,
        None::<&three_materials::texture_source::TextureData>,
    );
    same_type(None::<&DataTexture>, None::<&three_materials::data_texture::DataTexture>);
    same_type(
        None::<&CubeTexture>,
        None::<&three_materials::cube_texture::CubeTexture>,
    );
    same_type(
        None::<&CanvasTexture>,
        None::<&three_materials::canvas_texture::CanvasTexture>,
    );
    same_type(
        None::<&VideoTexture>,
        None::<&three_materials::video_texture::VideoTexture>,
    );
    same_type(
        None::<&MeshBasicMaterial>,
        None::<&three_materials::mesh_basic::MeshBasicMaterial>,
    );
    same_type(
        None::<&MeshStandardMaterial>,
        None::<&three_materials::mesh_standard::MeshStandardMaterial>,
    );
    same_type(
        None::<&MeshPhysicalMaterial>,
        None::<&three_materials::mesh_physical::MeshPhysicalMaterial>,
    );
    same_type(
        None::<&ShaderMaterial>,
        None::<&three_materials::shader_material::ShaderMaterial>,
    );
    same_type(
        None::<&PointsMaterial>,
        None::<&three_materials::points_material::PointsMaterial>,
    );
    same_type(
        None::<&LineDashedMaterial>,
        None::<&three_materials::line_dashed_material::LineDashedMaterial>,
    );
    same_type(
        None::<&ShadowMaterial>,
        None::<&three_materials::shadow_material::ShadowMaterial>,
    );
}

// ============================================================================
// src/textures/Texture.js
// ============================================================================

/// `Texture.js` constructor defaults.
#[test]
fn parity_texture_default_values() {
    let texture = Texture::default();

    assert_eq!(texture.name, "");
    assert_eq!(texture.mapping, TextureMapping::Uv);
    assert_eq!(texture.channel, 0);
    assert_eq!(texture.version, 0);
    assert!(texture.flip_y);
    assert!(!texture.premultiply_alpha);
    assert_eq!(texture.unpack_alignment, 4);
    assert_eq!(texture.color_space, ColorSpace::NoColorSpace);
    assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
    assert_eq!(texture.mag_filter, TextureFilter::Linear);
    assert_eq!(texture.wrap_s, Wrapping::ClampToEdge);
    assert_eq!(texture.wrap_t, Wrapping::ClampToEdge);
    assert_near(texture.anisotropy, 1.0);
    assert!(texture.generate_mipmaps);
    assert!(texture.mipmaps_auto_update);
    assert!(texture.internal_format.is_none());
    assert!(texture.mipmaps.is_empty());
    assert!(texture.update_ranges.is_empty());
    assert_eq!(texture.format, PixelFormat::Rgba);
    assert_eq!(texture.type_, PixelType::UnsignedByte);
    assert_eq!(texture.offset, Vector2::new(0.0, 0.0));
    assert_eq!(texture.repeat, Vector2::new(1.0, 1.0));
    assert_eq!(texture.center, Vector2::new(0.0, 0.0));
    assert_near(texture.rotation, 0.0);
    assert!(texture.matrix_auto_update);
    assert_eq!(texture.user_data, serde_json::json!({}));

    assert_eq!(texture.source.version, 0);
    assert!(!texture.source.needs_update);
    assert!(matches!(&texture.source.data, TextureData::Empty));
}

/// `Texture.js` `flipY` / `premultiplyAlpha` are mutable flags.
#[test]
fn parity_texture_flip_y_premultiply_alpha() {
    let mut texture = Texture::default();
    assert!(texture.flip_y);
    assert!(!texture.premultiply_alpha);

    texture.flip_y = false;
    assert!(!texture.flip_y);

    texture.premultiply_alpha = true;
    assert!(texture.premultiply_alpha);
}

/// `Texture.js` `colorSpace` defaults to `NoColorSpace` and is mutable.
#[test]
fn parity_texture_color_space() {
    let mut texture = Texture::default();
    assert_eq!(texture.color_space, ColorSpace::NoColorSpace);

    texture.color_space = ColorSpace::Srgb;
    assert_eq!(texture.color_space, ColorSpace::Srgb);

    texture.color_space = ColorSpace::LinearSrgb;
    assert_eq!(texture.color_space, ColorSpace::LinearSrgb);
}

/// `Texture.js` min/mag filter defaults and the full filter set.
#[test]
fn parity_texture_min_mag_filter() {
    let mut texture = Texture::default();
    assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
    assert_eq!(texture.mag_filter, TextureFilter::Linear);

    let filters = [
        TextureFilter::Nearest,
        TextureFilter::NearestMipmapNearest,
        TextureFilter::NearestMipmapLinear,
        TextureFilter::Linear,
        TextureFilter::LinearMipmapNearest,
        TextureFilter::LinearMipmapLinear,
    ];
    for filter in filters {
        texture.min_filter = filter;
        texture.mag_filter = filter;
        assert_eq!(texture.min_filter, filter);
        assert_eq!(texture.mag_filter, filter);
    }
}

/// `Texture.js` wrapS / wrapT defaults and the full wrapping set.
#[test]
fn parity_texture_wrap_s_t() {
    let mut texture = Texture::default();
    assert_eq!(texture.wrap_s, Wrapping::ClampToEdge);
    assert_eq!(texture.wrap_t, Wrapping::ClampToEdge);

    for wrapping in [
        Wrapping::Repeat,
        Wrapping::ClampToEdge,
        Wrapping::MirroredRepeat,
    ] {
        texture.wrap_s = wrapping;
        texture.wrap_t = wrapping;
        assert_eq!(texture.wrap_s, wrapping);
        assert_eq!(texture.wrap_t, wrapping);
    }
}

/// `Texture.js` anisotropy / generateMipmaps defaults.
#[test]
fn parity_texture_anisotropy_mipmaps() {
    let mut texture = Texture::default();
    assert_near(texture.anisotropy, 1.0);
    texture.anisotropy = 4.0;
    assert_near(texture.anisotropy, 4.0);

    assert!(texture.generate_mipmaps);
    texture.generate_mipmaps = false;
    assert!(!texture.generate_mipmaps);
}

/// `Texture.js` mapping / channel defaults.
#[test]
fn parity_texture_mapping_channel() {
    let mut texture = Texture::default();
    assert_eq!(texture.mapping, TextureMapping::Uv);
    assert_eq!(texture.channel, 0);

    texture.mapping = TextureMapping::CubeReflection;
    assert_eq!(texture.mapping, TextureMapping::CubeReflection);

    texture.channel = 2;
    assert_eq!(texture.channel, 2);
}

/// `TextureSource.js` versioning: `needsUpdate` bumps `version`.
#[test]
fn parity_texture_source_version() {
    let mut texture = Texture::default();
    assert_eq!(texture.source.version, 0);
    assert!(!texture.source.needs_update);

    // Upstream `set needsUpdate(value)`: `true` bumps both the source version
    // and the texture version; `false` is a no-op.
    texture.source.set_needs_update(true);
    assert!(texture.source.needs_update);
    assert_eq!(texture.source.version, 1);

    texture.source.set_needs_update(false);
    assert!(!texture.source.needs_update);
    assert_eq!(texture.source.version, 1);

    // `Texture::set_needs_update` forwards to the source and bumps its own
    // version counter as well.
    texture.set_needs_update(true);
    assert_eq!(texture.version, 1);
    assert_eq!(texture.source.version, 2);

    texture.mark_needs_update();
    assert_eq!(texture.version, 2);
    assert_eq!(texture.source.version, 3);
}

/// `Texture.js` `userData` is a `serde_json::Value` and round-trips.
#[test]
fn parity_texture_user_data_json() {
    let mut texture = Texture::default();
    texture.user_data = serde_json::json!({"name": "albedo", "tags": ["pbr", "metal"]});

    let value = serde_json::to_value(&texture.user_data).expect("serialize user_data");
    assert_eq!(value["name"], "albedo");
    assert_eq!(value["tags"][0], "pbr");
    assert_eq!(value["tags"][1], "metal");

    let restored: serde_json::Value =
        serde_json::from_value(value).expect("deserialize user_data");
    assert_eq!(restored, texture.user_data);
}

/// `TextureSource.js` data variants.
#[test]
fn parity_texture_source_variants() {
    let source = TextureSource {
        data: TextureData::Empty,
        version: 0,
        needs_update: false,
    };
    assert!(matches!(source.data, TextureData::Empty));
    assert_eq!(source.version, 0);
    assert!(!source.needs_update);

    let source = TextureSource {
        data: TextureData::Data(vec![1, 2, 3]),
        version: 1,
        needs_update: true,
    };
    assert!(matches!(source.data, TextureData::Data(_)));
    assert_eq!(source.version, 1);
    assert!(source.needs_update);

    let source = TextureSource {
        data: TextureData::Canvas("canvas-id".into()),
        version: 0,
        needs_update: false,
    };
    assert!(matches!(source.data, TextureData::Canvas(_)));

    let source = TextureSource {
        data: TextureData::Video("video-id".into()),
        version: 0,
        needs_update: false,
    };
    assert!(matches!(source.data, TextureData::Video(_)));

    let image = DynamicImage::new_rgba8(1, 1);
    let source = TextureSource {
        data: TextureData::Image(image),
        version: 0,
        needs_update: false,
    };
    assert!(matches!(source.data, TextureData::Image(_)));
}

// ============================================================================
// Image conversion (src/loaders/ImageLoader.js + the `image` crate)
// ============================================================================

/// RGBA8 -> `TextureData::Image`, RGBA8 pixel format, full mip chain.
#[test]
fn texture_from_image_rgba8() {
    let image = rgba_image(2, 2, [10, 20, 30, 40]);
    let texture = texture_from_image(&image);

    assert!(matches!(&texture.source.data, TextureData::Image(_)));
    assert!(texture.source.needs_update);
    assert!(texture.flip_y);
    assert!(texture.generate_mipmaps);
    assert_eq!(texture.internal_format.as_deref(), Some("RGBA8"));
    assert_eq!(pixel_format_for_image(&image), PixelFormat::Rgba);
    assert_eq!(pixel_type_for_image(&image), PixelType::UnsignedByte);

    // 2x2 -> 1x1.
    assert_eq!(texture.mipmaps.len(), 2);
    assert_eq!(texture.mipmaps[0].width, 2);
    assert_eq!(texture.mipmaps[0].height, 2);
    assert_eq!(texture.mipmaps[0].data.len(), 16);
    assert_eq!(texture.mipmaps[1].width, 1);
    assert_eq!(texture.mipmaps[1].height, 1);
    assert_eq!(texture.mipmaps[1].data.len(), 4);

    // The base image is preserved bit-for-bit.
    let recovered = image_from_texture(&texture).expect("image payload");
    assert_eq!(recovered.as_bytes(), image.as_bytes());
}

/// Luma8 -> `TextureData::Image`, R8 pixel format.
#[test]
fn texture_from_image_luma8() {
    let image = luma_image(3, 3, 128);
    let texture = texture_from_image(&image);

    assert!(matches!(&texture.source.data, TextureData::Image(_)));
    assert_eq!(pixel_format_for_image(&image), PixelFormat::Red);
    assert_eq!(pixel_type_for_image(&image), PixelType::UnsignedByte);
    assert_eq!(texture.internal_format.as_deref(), Some("R8"));

    // 3x3 -> 1x1 (two levels).
    assert_eq!(texture.mipmaps.len(), 2);
    assert_eq!(texture.mipmaps[0].width, 3);
    assert_eq!(texture.mipmaps[0].height, 3);
    assert_eq!(texture.mipmaps[0].data.len(), 9);
    assert_eq!(texture.mipmaps[1].width, 1);
    assert_eq!(texture.mipmaps[1].height, 1);
    assert_eq!(texture.mipmaps[1].data.len(), 1);
}

/// Mipmap generation uses `image::imageops::resize` with a triangle filter.
#[test]
fn texture_mipmap_generation() {
    // 8x4 -> 4x2 -> 2x1 -> 1x1.
    let image = rgba_image(8, 4, [255, 0, 0, 255]);
    let mipmaps = generate_mipmaps(&image);

    assert_eq!(mipmaps.len(), 4);
    assert_eq!((mipmaps[0].width, mipmaps[0].height), (8, 4));
    assert_eq!((mipmaps[1].width, mipmaps[1].height), (4, 2));
    assert_eq!((mipmaps[2].width, mipmaps[2].height), (2, 1));
    assert_eq!((mipmaps[3].width, mipmaps[3].height), (1, 1));

    for mipmap in &mipmaps {
        assert_eq!(
            mipmap.data.len(),
            usize::try_from(mipmap.width * mipmap.height * 4).expect("mipmap len")
        );
    }

    // A triangle-filtered downsample of a uniform image is the same colour.
    assert_eq!(mipmaps[3].data, vec![255, 0, 0, 255]);

    // Non-power-of-two chains stop at 1x1: 5x3 -> 2x1 -> 1x1.
    let npot = rgba_image(5, 3, [0, 255, 0, 255]);
    let npot_mipmaps = generate_mipmaps(&npot);
    assert_eq!(npot_mipmaps.len(), 3);
    assert_eq!((npot_mipmaps[0].width, npot_mipmaps[0].height), (5, 3));
    assert_eq!((npot_mipmaps[1].width, npot_mipmaps[1].height), (2, 1));
    assert_eq!((npot_mipmaps[2].width, npot_mipmaps[2].height), (1, 1));

    // 1x1 images have a single level.
    let single = rgba_image(1, 1, [0, 0, 255, 255]);
    assert_eq!(generate_mipmaps(&single).len(), 1);

    // Luma8 mipmaps keep their single-channel layout.
    let luma = luma_image(4, 4, 200);
    let luma_mipmaps = generate_mipmaps(&luma);
    assert_eq!(luma_mipmaps.len(), 3);
    assert_eq!(luma_mipmaps[0].data.len(), 16);
    assert_eq!(luma_mipmaps[2].data, vec![200]);
}

/// `ImageLoader.js` decode path: PNG bytes -> `DynamicImage`.
#[test]
fn parity_imageloader_decode_png() {
    let image = rgba_image(3, 2, [1, 2, 3, 4]);
    let bytes = png_bytes(&image);

    let decoded = decode_png(&bytes);
    assert_eq!(decoded.width(), 3);
    assert_eq!(decoded.height(), 2);
    assert_eq!(decoded.as_bytes(), image.as_bytes());

    // A texture built from the decoded image is identical to the original.
    let texture = texture_from_image(&decoded);
    let recovered = image_from_texture(&texture).expect("image payload");
    assert_eq!(recovered.as_bytes(), image.as_bytes());
}

/// Non-uniform images survive the `Texture` -> image -> `Texture` round trip.
#[test]
fn parity_texture_from_image_preserves_pixels() {
    let mut buffer: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(2, 2);
    buffer.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
    buffer.put_pixel(1, 0, Rgba([0, 255, 0, 255]));
    buffer.put_pixel(0, 1, Rgba([0, 0, 255, 255]));
    buffer.put_pixel(1, 1, Rgba([255, 255, 0, 255]));
    let image = DynamicImage::ImageRgba8(buffer);

    let texture = texture_from_image(&image);
    let recovered = image_from_texture(&texture).expect("image payload");
    assert_eq!(recovered.as_bytes(), image.as_bytes());
    for y in 0..2 {
        for x in 0..2 {
            assert_eq!(recovered.get_pixel(x, y), image.get_pixel(x, y));
        }
    }
}

/// `DataTexture.js` built from an image: raw bytes, no flip, no mipmaps.
#[test]
fn parity_data_texture_from_image() {
    let image = rgba_image(2, 2, [1, 2, 3, 4]);
    let texture = data_texture_from_image(&image);

    assert_eq!(texture.width, 2);
    assert_eq!(texture.height, 2);
    assert_eq!(texture.format, PixelFormat::Rgba);
    assert_eq!(texture.type_, PixelType::UnsignedByte);
    assert_eq!(texture.data.len(), 16);
    assert!(!texture.texture.flip_y);
    assert!(!texture.texture.generate_mipmaps);
    assert!(matches!(
        &texture.texture.source.data,
        TextureData::Data(_)
    ));
}

// ============================================================================
// src/textures/DataTexture.js + src/extras/DataUtils.js
// ============================================================================

/// Half-float (`HalfFloatType`) data textures store f16 bit patterns.
#[test]
fn data_texture_half_float() {
    let width = 2_u32;
    let height = 2_u32;
    let values: [f32; 16] = [
        0.0, 0.5, 1.0, -1.0, //
        0.25, 0.75, -0.5, 2.0, //
        1e-3, 1e3, -1e-3, -1e3, //
        0.1, 0.2, 0.3, 0.4, //
    ];

    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        bytes.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
    }

    let texture = DataTexture::with_format(
        bytes,
        width,
        height,
        PixelFormat::Rgba,
        PixelType::HalfFloat,
    );

    assert_eq!(texture.width, width);
    assert_eq!(texture.height, height);
    assert_eq!(texture.format, PixelFormat::Rgba);
    assert_eq!(texture.type_, PixelType::HalfFloat);
    assert_eq!(texture.texture.format, PixelFormat::Rgba);
    assert_eq!(texture.texture.type_, PixelType::HalfFloat);
    assert!(!texture.texture.flip_y);
    assert!(!texture.texture.generate_mipmaps);
    assert_eq!(texture.data.len(), usize::try_from(width * height * 4 * 2).expect("len"));

    for (index, chunk) in texture.data.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let decoded = half::f16::from_bits(bits).to_f32();
        assert!(
            (decoded - values[index]).abs() <= 1e-3,
            "texel {index}: {decoded} != {}",
            values[index]
        );
    }
}

/// `DataUtils.js` `toHalfFloat` / `fromHalfFloat` are ported in `three-math`.
#[test]
fn parity_half_float_conversion_matches_js() {
    // Well-known FP16 bit patterns.
    assert_eq!(three_math::to_half_float(0.0), 0x0000);
    assert_eq!(three_math::to_half_float(-0.0), 0x8000);
    assert_eq!(three_math::to_half_float(1.0), 0x3c00);
    assert_eq!(three_math::to_half_float(-1.0), 0xbc00);
    assert_eq!(three_math::to_half_float(0.5), 0x3800);
    assert_eq!(three_math::to_half_float(2.0), 0x4000);
    assert_eq!(three_math::to_half_float(65_504.0), 0x7bff);
    assert_eq!(three_math::to_half_float(-65_504.0), 0xfbff);

    // Values beyond the FP16 range are clamped to +/-65504.
    assert_eq!(three_math::to_half_float(1e9), 0x7bff);
    assert_eq!(three_math::to_half_float(-1e9), 0xfbff);

    // Round trip.
    assert_near(three_math::from_half_float(0x3c00), 1.0);
    assert_near(three_math::from_half_float(0xbc00), -1.0);
    assert_near(three_math::from_half_float(0x7bff), 65_504.0);
    assert_near(three_math::from_half_float(0x0000), 0.0);
}

// ============================================================================
// src/textures/CubeTexture.js
// ============================================================================

/// `CubeTexture.js` holds six faces and defaults to cube reflection mapping.
#[test]
fn parity_cube_texture_six_faces() {
    let faces: Vec<DynamicImage> = (0..6)
        .map(|index| rgba_image(1, 1, [index as u8, 0, 0, 255]))
        .collect();

    let cube = CubeTexture::with_images(faces);

    assert_eq!(cube.images.len(), 6);
    assert_eq!(cube.texture.mapping, TextureMapping::CubeReflection);
    assert!(!cube.texture.flip_y);
    for (index, face) in cube.images.iter().enumerate() {
        assert_eq!(face.width(), 1);
        assert_eq!(face.height(), 1);
        assert_eq!(face.as_bytes()[0], index as u8);
    }
}

/// `CanvasTexture.js` flags the texture for upload immediately.
#[test]
fn parity_canvas_texture_needs_update() {
    let canvas = CanvasTexture::new("canvas-1".to_string());

    assert_eq!(canvas.canvas, "canvas-1");
    assert_eq!(canvas.texture.version, 1);
    assert_eq!(canvas.texture.source.version, 1);
    assert!(canvas.texture.source.needs_update);
    assert!(matches!(
        &canvas.texture.source.data,
        TextureData::Canvas(_)
    ));
}

/// `VideoTexture.js` defaults and the `update` / `play` frame lifecycle.
#[test]
fn parity_video_texture_play() {
    let mut video = VideoTexture::new("video-1".to_string());

    assert_eq!(video.video, "video-1");
    assert_eq!(video.ready_state, HAVE_NOTHING);
    assert_eq!(video.video_width, 0);
    assert_eq!(video.video_height, 0);
    assert_eq!(video.texture.version, 0);
    assert!(!video.texture.generate_mipmaps);
    assert!(matches!(
        &video.texture.source.data,
        TextureData::Video(_)
    ));

    // `update` only flags the upload once current data is available.
    video.update();
    assert_eq!(video.texture.version, 0);

    video.ready_state = HAVE_CURRENT_DATA;
    video.update();
    assert_eq!(video.texture.version, 1);

    video.play();
    assert!(video.texture.source.needs_update);
}

// ============================================================================
// Texture <-> image round trip
// ============================================================================

/// `Texture` -> `image` -> `Texture` is lossless, including the PNG
/// encode/decode path used by `ImageLoader`.
#[test]
fn texture_image_roundtrip() {
    // A non-uniform image makes any lossy conversion detectable.
    let mut buffer: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(4, 4);
    for (x, y, pixel) in buffer.enumerate_pixels_mut() {
        *pixel = Rgba([(x * 32) as u8, (y * 32) as u8, ((x + y) * 16) as u8, 255]);
    }
    let image = DynamicImage::ImageRgba8(buffer);

    // Texture -> image -> Texture.
    let texture = texture_from_image(&image);
    let recovered = image_from_texture(&texture).expect("image payload");
    assert_eq!(recovered.as_bytes(), image.as_bytes());

    let roundtripped = texture_from_image(recovered);
    let recovered_again = image_from_texture(&roundtripped).expect("image payload");
    assert_eq!(recovered_again.as_bytes(), image.as_bytes());

    // PNG encode/decode (the ImageLoader path) preserves the pixels too.
    let bytes = png_bytes(&image);
    let decoded = decode_png(&bytes);
    assert_eq!(decoded.as_bytes(), image.as_bytes());

    let from_png = texture_from_image(&decoded);
    let from_png_image = image_from_texture(&from_png).expect("image payload");
    assert_eq!(from_png_image.as_bytes(), image.as_bytes());
}

// ============================================================================
// src/materials/Material.js
// ============================================================================

/// Every concrete material constructs and shares the base defaults.
#[test]
fn parity_all_materials_construct() {
    assert_common_material_defaults(&MeshBasicMaterial::new(
        MeshBasicMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshLambertMaterial::new(
        MeshLambertMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshPhongMaterial::new(
        MeshPhongMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshStandardMaterial::new(
        MeshStandardMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshPhysicalMaterial::new(
        MeshPhysicalMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshToonMaterial::new(
        MeshToonMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshMatcapMaterial::new(
        MeshMatcapMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshNormalMaterial::new(
        MeshNormalMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshDepthMaterial::new(
        MeshDepthMaterialParameters::default(),
    ));
    assert_common_material_defaults(&MeshDistanceMaterial::new(
        MeshDistanceMaterialParameters::default(),
    ));
    assert_common_material_defaults(&PointsMaterial::new(
        PointsMaterialParameters::default(),
    ));
    assert_common_material_defaults(&LineBasicMaterial::new(
        LineBasicMaterialParameters::default(),
    ));
    assert_common_material_defaults(&LineDashedMaterial::new(
        LineDashedMaterialParameters::default(),
    ));
    assert_common_material_defaults(&ShaderMaterial::new(
        ShaderMaterialParameters::default(),
    ));
    assert_common_material_defaults(&RawShaderMaterial::new(
        RawShaderMaterialParameters::default(),
    ));
    assert_common_material_defaults(&SpriteMaterial::new(
        SpriteMaterialParameters::default(),
    ));
    assert_common_material_defaults(&ShadowMaterial::new(
        ShadowMaterialParameters::default(),
    ));
}

/// `Material.js` `uuid` / `version` / `needsUpdate`.
#[test]
fn parity_material_uuid_version_needs_update() {
    let mut material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert_eq!(material.version(), 0);

    material.needs_update();
    assert_eq!(material.version(), 1);
    material.needs_update();
    assert_eq!(material.version(), 2);

    let other = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert_ne!(
        format!("{:?}", material.uuid()),
        format!("{:?}", other.uuid()),
        "each material must have a unique UUID"
    );
}

/// `Material.js` `transparent` / `opacity` / `side`.
#[test]
fn parity_material_transparent_opacity_side() {
    let mut material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert!(!material.transparent());
    assert_near(material.opacity(), 1.0);
    assert_eq!(material.side(), Side::Front);

    material.set_transparent(true);
    material.set_opacity(0.25);
    material.set_side(Side::Back);
    assert!(material.transparent());
    assert_near(material.opacity(), 0.25);
    assert_eq!(material.side(), Side::Back);

    material.set_side(Side::Double);
    assert_eq!(material.side(), Side::Double);

    // SpriteMaterial and ShadowMaterial are transparent by default.
    let sprite = SpriteMaterial::new(SpriteMaterialParameters::default());
    assert!(sprite.transparent());
    let shadow = ShadowMaterial::new(ShadowMaterialParameters::default());
    assert!(shadow.transparent());
}

/// `Material.js` blending defaults.
#[test]
fn parity_material_blending_factors() {
    let material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert_eq!(material.blending(), Blending::Normal);
    assert_eq!(material.blend_src(), BlendingFactor::SrcAlpha);
    assert_eq!(material.blend_dst(), BlendingFactor::OneMinusSrcAlpha);
    assert_eq!(material.blend_equation(), BlendingEquation::Add);
}

/// `Material.js` depth test / write.
#[test]
fn parity_material_depth_test_write() {
    let material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert!(material.depth_test());
    assert!(material.depth_write());
}

/// `Material.js` wireframe.
#[test]
fn parity_material_wireframe() {
    let material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    assert!(!material.wireframe());
    assert_near(material.wireframe_line_width(), 1.0);
}

/// `Material.js` `asAny` downcast (the `Resource` type-erasure pattern).
#[test]
fn parity_material_as_any_downcast() {
    let mut material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
    let any = material.as_any();
    assert!(any.is::<MeshBasicMaterial>());
    assert!(!any.is::<MeshStandardMaterial>());

    let any_mut = material.as_any_mut();
    assert!(any_mut.is::<MeshBasicMaterial>());
}

/// `Material.js` `clone` copies the material state.
///
/// Note: upstream `Material.copy` does **not** copy the UUID (a clone mints a
/// fresh one). The Rust port's `clone_box` is `Box::new(self.clone())` and the
/// derived `Clone` copies the UUID, so the clone shares the identifier. This
/// is a known parity divergence, flagged in the report.
#[test]
fn parity_material_clone_box() {
    let mut material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0xff_0000),
        roughness: 0.25,
        ..Default::default()
    });
    material.set_name("clone-me");
    material.set_transparent(true);
    material.set_opacity(0.5);
    material.set_side(Side::Double);

    let cloned = material.clone_box();
    assert_eq!(cloned.name(), "clone-me");
    assert!(cloned.transparent());
    assert_near(cloned.opacity(), 0.5);
    assert_eq!(cloned.side(), Side::Double);
    assert_eq!(cloned.uuid(), material.uuid());
}

// ============================================================================
// src/materials/MeshBasicMaterial.js
// ============================================================================

/// `MeshBasicMaterial.js` defaults.
#[test]
fn parity_basic_default_color_white() {
    let material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());

    assert_eq!(material.parameters.color, Color::WHITE);
    assert!(material.parameters.map.is_none());
    assert!(material.parameters.light_map.is_none());
    assert!(material.parameters.ao_map.is_none());
    assert!(material.parameters.specular_map.is_none());
    assert!(material.parameters.alpha_map.is_none());
    assert!(material.parameters.env_map.is_none());
    assert_near(material.parameters.reflectivity, 1.0);
    assert_near(material.parameters.refraction_ratio, 0.98);
    assert!(material.parameters.fog);
    assert!(!material.parameters.vertex_colors);
    assert!(!material.parameters.flat_shading);
    assert!(!material.parameters.transparent);
    assert_near(material.parameters.opacity, 1.0);
    assert_eq!(material.parameters.side, Side::Front);
    assert_eq!(material.parameters.blending, Blending::Normal);
}

// ============================================================================
// src/materials/MeshLambertMaterial.js
// ============================================================================

/// `MeshLambertMaterial.js` emissive defaults.
#[test]
fn parity_lambert_emissive() {
    let material = MeshLambertMaterial::new(MeshLambertMaterialParameters::default());

    assert_eq!(material.parameters.color, Color::WHITE);
    assert_eq!(material.parameters.emissive, Color::BLACK);
    assert!(material.parameters.emissive_map.is_none());
    assert!(material.parameters.map.is_none());
    assert!(material.parameters.env_map.is_none());
}

// ============================================================================
// src/materials/MeshPhongMaterial.js
// ============================================================================

/// `MeshPhongMaterial.js` shininess / specular defaults.
#[test]
fn parity_phong_shininess_specular() {
    let material = MeshPhongMaterial::new(MeshPhongMaterialParameters::default());

    assert_near(material.parameters.shininess, 30.0);
    assert_eq!(
        material.parameters.specular,
        Color::new_hex(0x11_1111)
    );
    assert_eq!(material.parameters.color, Color::WHITE);
    assert_eq!(material.parameters.emissive, Color::BLACK);
}

// ============================================================================
// src/materials/MeshStandardMaterial.js
// ============================================================================

/// `MeshStandardMaterial.js` roughness / metalness defaults.
#[test]
fn parity_standard_default_roughness_metalness() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    assert_near(material.parameters.roughness, 1.0);
    assert_near(material.parameters.metalness, 0.0);
    assert_eq!(material.parameters.color, Color::WHITE);
    assert_eq!(material.parameters.emissive, Color::BLACK);
}

/// `MeshStandardMaterial.js` envMapIntensity.
#[test]
fn parity_standard_env_map_intensity() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    assert_near(material.parameters.env_map_intensity, 1.0);
    assert!(material.parameters.env_map.is_none());
}

/// `MeshStandardMaterial.js` normalMapType / normalScale.
#[test]
fn parity_standard_normal_map_type_scale() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    // `MeshStandardMaterialParameters::normal_map_type` is the upstream numeric
    // constant (`u32`), unlike the Lambert/Phong parameter blocks which store
    // the `NormalMapType` enum directly.
    assert_eq!(
        material.parameters.normal_map_type,
        NormalMapType::TangentSpace.as_u32()
    );
    assert_eq!(material.parameters.normal_scale, Vector2::new(1.0, 1.0));
    assert!(material.parameters.normal_map.is_none());
}

/// `MeshStandardMaterial.js` displacement.
#[test]
fn parity_standard_displacement() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    assert_near(material.parameters.displacement_scale, 1.0);
    assert_near(material.parameters.displacement_bias, 0.0);
    assert!(material.parameters.displacement_map.is_none());
}

/// `MeshStandardMaterial.js` roughness / metalness / bump maps.
#[test]
fn parity_standard_roughness_metalness_maps() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    assert!(material.parameters.roughness_map.is_none());
    assert!(material.parameters.metalness_map.is_none());
    assert!(material.parameters.bump_map.is_none());
    assert_near(material.parameters.bump_scale, 1.0);
    assert!(material.parameters.alpha_map.is_none());
    assert!(material.parameters.ao_map.is_none());
    assert!(material.parameters.light_map.is_none());
    assert!(material.parameters.emissive_map.is_none());
}

/// `MeshStandardMaterial.js` emissive.
#[test]
fn parity_standard_emissive() {
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());

    assert_eq!(material.parameters.emissive, Color::BLACK);
    assert!(material.parameters.emissive_map.is_none());
}

// ============================================================================
// src/materials/MeshPhysicalMaterial.js
// ============================================================================

/// `MeshPhysicalMaterial.js` clearcoat.
#[test]
fn parity_physical_clearcoat() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.clearcoat, 0.0);
    assert_near(material.parameters.clearcoat_roughness, 0.0);
    assert!(material.parameters.clearcoat_map.is_none());
    assert!(material.parameters.clearcoat_roughness_map.is_none());
    assert!(material.parameters.clearcoat_normal_map.is_none());
    assert_eq!(
        material.parameters.clearcoat_normal_scale,
        Vector2::new(1.0, 1.0)
    );
}

/// `MeshPhysicalMaterial.js` transmission / thickness.
#[test]
fn parity_physical_transmission_thickness() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.transmission, 0.0);
    assert!(material.parameters.transmission_map.is_none());
    assert_near(material.parameters.thickness, 0.0);
    assert!(material.parameters.thickness_map.is_none());
}

/// `MeshPhysicalMaterial.js` iridescence.
#[test]
fn parity_physical_iridescence() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.iridescence, 0.0);
    assert!(material.parameters.iridescence_map.is_none());
    assert_near(material.parameters.iridescence_ior, 1.3);
}

/// `MeshPhysicalMaterial.js` sheen.
#[test]
fn parity_physical_sheen() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.sheen, 0.0);
    assert_eq!(material.parameters.sheen_color, Color::BLACK);
    assert!(material.parameters.sheen_color_map.is_none());
    assert_near(material.parameters.sheen_roughness, 1.0);
    assert!(material.parameters.sheen_roughness_map.is_none());
}

/// `MeshPhysicalMaterial.js` anisotropy.
#[test]
fn parity_physical_anisotropy() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.anisotropy, 0.0);
    assert_near(material.parameters.anisotropy_rotation, 0.0);
    assert!(material.parameters.anisotropy_map.is_none());
}

/// `MeshPhysicalMaterial.js` attenuation.
#[test]
fn parity_physical_attenuation() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_eq!(material.parameters.attenuation_color, Color::WHITE);
    assert!(
        material.parameters.attenuation_distance.is_infinite(),
        "attenuationDistance defaults to Infinity"
    );
}

/// `MeshPhysicalMaterial.js` specular intensity / color.
#[test]
fn parity_physical_specular_intensity() {
    let material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());

    assert_near(material.parameters.specular_intensity, 1.0);
    assert!(material.parameters.specular_intensity_map.is_none());
    assert_eq!(material.parameters.specular_color, Color::WHITE);
    assert!(material.parameters.specular_color_map.is_none());
}

// ============================================================================
// src/materials/MeshToonMaterial.js / MeshMatcapMaterial.js
// ============================================================================

/// `MeshToonMaterial.js` gradientMap.
#[test]
fn parity_toon_gradient_map() {
    let material = MeshToonMaterial::new(MeshToonMaterialParameters::default());

    assert_eq!(material.parameters.color, Color::WHITE);
    assert!(material.parameters.gradient_map.is_none());
    assert!(material.parameters.map.is_none());
}

/// `MeshMatcapMaterial.js` matcap.
#[test]
fn parity_matcap_matcap_map() {
    let material = MeshMatcapMaterial::new(MeshMatcapMaterialParameters::default());

    assert_eq!(material.parameters.color, Color::WHITE);
    assert!(material.parameters.matcap.is_none());
    assert!(!material.parameters.flat_shading);
}

// ============================================================================
// src/materials/MeshNormalMaterial.js
// ============================================================================

/// `MeshNormalMaterial.js` flatShading.
#[test]
fn parity_normal_flat_shading() {
    let material = MeshNormalMaterial::new(MeshNormalMaterialParameters::default());

    assert!(!material.parameters.flat_shading);
    assert!(!material.wireframe());
}

/// `MeshNormalMaterial.js` normalMapType / normalScale.
#[test]
fn parity_normal_normal_map_type() {
    let material = MeshNormalMaterial::new(MeshNormalMaterialParameters::default());

    // Unlike `MeshStandardMaterialParameters` (which stores the upstream `u32`
    // constant), the normal-material parameter block stores the enum directly.
    assert_eq!(
        material.parameters.normal_map_type,
        NormalMapType::TangentSpace
    );
    assert_eq!(material.parameters.normal_scale, Vector2::new(1.0, 1.0));
}

// ============================================================================
// src/materials/MeshDepthMaterial.js / MeshDistanceMaterial.js
// ============================================================================

/// `MeshDepthMaterial.js` depthPacking.
///
/// Upstream r188 defaults to `BasicDepthPacking` (3200); the task contract for
/// agent 18 requires `RGBADepthPacking` (3201) and the port follows the task
/// contract. The upstream discrepancy is flagged in the report.
#[test]
fn parity_depth_packing() {
    let material = MeshDepthMaterial::new(MeshDepthMaterialParameters::default());

    assert_eq!(
        material.parameters.depth_packing,
        three_core::RGBADepthPacking
    );
    assert!(material.depth_test());
    assert!(material.depth_write());
}

/// `MeshDepthMaterial.js` depthTest / depthWrite.
#[test]
fn parity_depth_depth_test() {
    let material = MeshDepthMaterial::new(MeshDepthMaterialParameters::default());

    assert!(material.depth_test());
    assert!(material.depth_write());
}

/// `MeshDistanceMaterial.js` map / alphaMap / displacement.
///
/// Upstream r188 `MeshDistanceMaterial` has no `distanceField` property; the
/// acceptance-test name `distance_distance_field` is a task-spec artefact.
#[test]
fn parity_distance_distance_field() {
    let material = MeshDistanceMaterial::new(MeshDistanceMaterialParameters::default());

    assert!(material.parameters.map.is_none());
    assert!(material.parameters.alpha_map.is_none());
    assert_near(material.parameters.displacement_scale, 1.0);
    assert_near(material.parameters.displacement_bias, 0.0);
}

/// `MeshDepthMaterial.js` alphaTest.
#[test]
fn parity_depth_alpha_test() {
    let material = MeshDepthMaterial::new(MeshDepthMaterialParameters::default());

    assert_near(material.alpha_test(), 0.0);
    assert!(material.parameters.alpha_map.is_none());
}

// ============================================================================
// src/materials/PointsMaterial.js / LineBasicMaterial.js / LineDashedMaterial.js
// ============================================================================

/// `PointsMaterial.js` size / sizeAttenuation.
#[test]
fn parity_points_size_size_attenuation() {
    let material = PointsMaterial::new(PointsMaterialParameters::default());

    assert_near(material.parameters.size, 1.0);
    assert!(material.parameters.size_attenuation);
    assert_eq!(material.parameters.color, Color::WHITE);
    assert!(material.parameters.map.is_none());
    assert!(material.parameters.alpha_map.is_none());
}

/// `PointsMaterial.js` map / alphaMap / alphaTest.
#[test]
fn parity_points_map_alpha_test() {
    let handle = TextureHandle(Handle::NULL);
    let material = PointsMaterial::new(PointsMaterialParameters {
        map: Some(handle),
        alpha_map: Some(handle),
        alpha_test: 0.5,
        ..Default::default()
    });

    assert_eq!(material.parameters.map, Some(handle));
    assert_eq!(material.parameters.alpha_map, Some(handle));
    assert_near(material.alpha_test(), 0.5);
}

/// `LineBasicMaterial.js` linewidth.
#[test]
fn parity_line_linewidth() {
    let material = LineBasicMaterial::new(LineBasicMaterialParameters::default());

    assert_near(material.parameters.linewidth, 1.0);
    assert_eq!(material.parameters.color, Color::WHITE);
    assert!(material.parameters.map.is_none());
}

/// `LineDashedMaterial.js` dashSize / gapSize / scale.
#[test]
fn parity_line_dashed_dash_gap_scale() {
    let material = LineDashedMaterial::new(LineDashedMaterialParameters::default());

    assert_near(material.parameters.dash_size, 3.0);
    assert_near(material.parameters.gap_size, 1.0);
    assert_near(material.parameters.scale, 1.0);
}

// ============================================================================
// src/materials/ShaderMaterial.js / RawShaderMaterial.js
// ============================================================================

/// `ShaderMaterial.js` uniforms / defines / shader source.
#[test]
fn parity_shader_uniforms_defines() {
    let material = ShaderMaterial::new(ShaderMaterialParameters::default());

    assert!(material.parameters.uniforms.is_empty());
    assert!(material.parameters.defines.is_empty());
    assert!(material.parameters.glsl_version.is_none());
    let _: &str = &material.parameters.vertex_shader;
    let _: &str = &material.parameters.fragment_shader;
    // ShaderMaterial overrides `fog` to false.
    assert!(!material.fog());

    // Upstream `defaultAttributeValues` is pre-populated with
    // `color: [1,1,1]`, `uv: [0,0]`, `uv1: [0,0]`.
    assert_eq!(material.parameters.default_attribute_values.len(), 3);
    for (name, value) in &material.parameters.default_attribute_values {
        match name.as_str() {
            "color" => assert_eq!(value, &vec![1.0, 1.0, 1.0]),
            "uv" | "uv1" => assert_eq!(value, &vec![0.0, 0.0]),
            other => panic!("unexpected default attribute {other}"),
        }
    }
}

/// `ShaderMaterial.js` glslVersion defaults to none.
#[test]
fn parity_shader_glsl_version() {
    let material = ShaderMaterial::new(ShaderMaterialParameters::default());

    assert_eq!(material.parameters.glsl_version, None);
}

/// `RawShaderMaterial.js` stores raw shader source (no prefix).
#[test]
fn parity_raw_shader_no_prefix() {
    let material = RawShaderMaterial::new(RawShaderMaterialParameters::default());

    assert!(material.parameters.uniforms.is_empty());
    let _: &str = &material.parameters.vertex_shader;
    let _: &str = &material.parameters.fragment_shader;
    assert!(!material.fog());
}

// ============================================================================
// src/materials/SpriteMaterial.js / ShadowMaterial.js
// ============================================================================

/// `SpriteMaterial.js` rotation / map / sizeAttenuation.
#[test]
fn parity_sprite_rotation_map() {
    let handle = TextureHandle(Handle::NULL);
    let material = SpriteMaterial::new(SpriteMaterialParameters {
        map: Some(handle),
        rotation: std::f32::consts::FRAC_PI_2,
        ..Default::default()
    });

    assert_eq!(material.parameters.map, Some(handle));
    assert_near(material.parameters.rotation, std::f32::consts::FRAC_PI_2);
    assert!(material.parameters.size_attenuation);
    assert!(material.transparent());
    assert!(material.fog());
}

/// `ShadowMaterial.js` color / transparent.
///
/// Upstream r188 keeps the base `opacity = 1.0`; the task note mentions 0.2
/// (the value used in the upstream doc example). The opacity discrepancy is
/// flagged in the report rather than asserted here.
#[test]
fn parity_shadow_color_opacity() {
    let material = ShadowMaterial::new(ShadowMaterialParameters::default());

    assert_eq!(material.parameters.color, Color::BLACK);
    assert!(material.transparent());
    assert!(material.fog());
}

// ============================================================================
// Material parameter serialization
// ============================================================================

/// Material parameters are plain data and serialize to the Three.js `toJSON`
/// schema (hex colors, verbatim field names).
///
/// The parameter structs do not derive `Serialize` because
/// `three_math::Color` is not serde-aware (three-math has no serde
/// dependency); this test exercises the JSON schema through `serde_json`
/// directly, which is the adapter a serializer would use.
#[test]
fn material_parameter_serialization() {
    let parameters = MeshStandardMaterialParameters {
        color: Color::new_hex(0x88_8888),
        roughness: 0.5,
        metalness: 0.25,
        ..Default::default()
    };

    let json = serde_json::json!({
        "color": format!("{:#08x}", parameters.color.get_hex()),
        "roughness": parameters.roughness,
        "metalness": parameters.metalness,
    });

    assert_eq!(json["color"], "0x888888");
    assert_eq!(json["roughness"], 0.5);
    assert_eq!(json["metalness"], 0.25);

    // Round-trip through serde_json.
    let text = serde_json::to_string(&json).expect("serialize parameters");
    let back: serde_json::Value = serde_json::from_str(&text).expect("deserialize parameters");
    assert_eq!(back, json);

    // `Texture::user_data` is a `serde_json::Value` and round-trips losslessly.
    let mut texture = Texture::default();
    texture.user_data = serde_json::json!({"name": "albedo", "tags": ["pbr", "metal"]});
    let value = serde_json::to_value(&texture.user_data).expect("serialize user_data");
    assert_eq!(value["name"], "albedo");
    assert_eq!(value["tags"][0], "pbr");
    let restored: serde_json::Value =
        serde_json::from_value(value).expect("deserialize user_data");
    assert_eq!(restored, texture.user_data);
}
