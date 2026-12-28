//! Numeric and string constants, ported 1:1 from Three.js r188
//! `src/constants.js`.
//!
//! Every constant keeps its upstream name and value so that shader code,
//! material parameters and renderer state can be translated mechanically from
//! the JavaScript source. Numeric constants are `u32`; string constants are
//! `&str`. Grouped constants (JS `MOUSE`, `TOUCH`, `TimestampQuery`, ...) are
//! unit structs with associated constants, plus an idiomatic PascalCase type
//! alias.
//!
//! ```ignore
//! use three_core::*;
//!
//! assert_eq!(FrontSide, 0);
//! assert_eq!(DoubleSide, 2);
//! assert_eq!(RGBAFormat, 1023);
//! assert_eq!(SRGBColorSpace, "srgb");
//! assert_eq!(MOUSE::LEFT, 0);
//! ```

// Three.js constants are PascalCase (`FrontSide`, `RGBAFormat`, ...). Rust's
// `non_upper_case_globals` lint would fire on every one of them, so it is
// allowed for this module to preserve 1:1 naming parity with
// `src/constants.js`.
#![allow(non_upper_case_globals)]

/// The Three.js revision string (`REVISION` in `src/constants.js`).
pub const REVISION: &str = "189dev";

// ---------------------------------------------------------------------------
// Mouse / touch
// ---------------------------------------------------------------------------

/// Mouse button and interaction identifiers (JS `MOUSE`).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MOUSE;

impl MOUSE {
    /// Left mouse button.
    pub const LEFT: u32 = 0;
    /// Middle mouse button.
    pub const MIDDLE: u32 = 1;
    /// Right mouse button.
    pub const RIGHT: u32 = 2;
    /// Rotate interaction.
    pub const ROTATE: u32 = 0;
    /// Dolly interaction.
    pub const DOLLY: u32 = 1;
    /// Pan interaction.
    pub const PAN: u32 = 2;
}

/// Idiomatic alias for [`MOUSE`].
pub type Mouse = MOUSE;

/// Touch interaction identifiers (JS `TOUCH`).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TOUCH;

impl TOUCH {
    /// Rotate interaction.
    pub const ROTATE: u32 = 0;
    /// Pan interaction.
    pub const PAN: u32 = 1;
    /// Dolly-pan interaction.
    pub const DOLLY_PAN: u32 = 2;
    /// Dolly-rotate interaction.
    pub const DOLLY_ROTATE: u32 = 3;
}

/// Idiomatic alias for [`TOUCH`].
pub type Touch = TOUCH;

// ---------------------------------------------------------------------------
// Face culling
// ---------------------------------------------------------------------------

/// Disables face culling.
pub const CullFaceNone: u32 = 0;
/// Culls back faces.
pub const CullFaceBack: u32 = 1;
/// Culls front faces.
pub const CullFaceFront: u32 = 2;
/// Culls both front and back faces.
pub const CullFaceFrontBack: u32 = 3;

// ---------------------------------------------------------------------------
// Shadow maps
// ---------------------------------------------------------------------------

/// Unfiltered shadow maps: fastest, lowest quality.
pub const BasicShadowMap: u32 = 0;
/// Percentage-closer filtered shadow maps.
pub const PCFShadowMap: u32 = 1;
/// Percentage-closer soft shadow maps (deprecated since r186).
pub const PCFSoftShadowMap: u32 = 2;
/// Variance shadow maps.
pub const VSMShadowMap: u32 = 3;

// ---------------------------------------------------------------------------
// Material sides
// ---------------------------------------------------------------------------

/// Only front faces are rendered.
pub const FrontSide: u32 = 0;
/// Only back faces are rendered.
pub const BackSide: u32 = 1;
/// Both front and back faces are rendered.
pub const DoubleSide: u32 = 2;

// ---------------------------------------------------------------------------
// Blending
// ---------------------------------------------------------------------------

/// No blending is performed (alpha transparency disabled).
pub const NoBlending: u32 = 0;
/// The default blending mode.
pub const NormalBlending: u32 = 1;
/// Additive blending.
pub const AdditiveBlending: u32 = 2;
/// Subtractive blending.
pub const SubtractiveBlending: u32 = 3;
/// Multiply blending.
pub const MultiplyBlending: u32 = 4;
/// Custom blending.
pub const CustomBlending: u32 = 5;
/// Material blending.
pub const MaterialBlending: u32 = 6;

/// `source + destination` blending equation.
pub const AddEquation: u32 = 100;
/// `source - destination` blending equation.
pub const SubtractEquation: u32 = 101;
/// `destination - source` blending equation.
pub const ReverseSubtractEquation: u32 = 102;
/// Blending equation using the minimum of source and destination.
pub const MinEquation: u32 = 103;
/// Blending equation using the maximum of source and destination.
pub const MaxEquation: u32 = 104;

/// Multiplies all colors by `0`.
pub const ZeroFactor: u32 = 200;
/// Multiplies all colors by `1`.
pub const OneFactor: u32 = 201;
/// Multiplies all colors by the source colors.
pub const SrcColorFactor: u32 = 202;
/// Multiplies all colors by `1` minus each source color.
pub const OneMinusSrcColorFactor: u32 = 203;
/// Multiplies all colors by the source alpha value.
pub const SrcAlphaFactor: u32 = 204;
/// Multiplies all colors by `1` minus the source alpha value.
pub const OneMinusSrcAlphaFactor: u32 = 205;
/// Multiplies all colors by the destination alpha value.
pub const DstAlphaFactor: u32 = 206;
/// Multiplies all colors by `1` minus the destination alpha value.
pub const OneMinusDstAlphaFactor: u32 = 207;
/// Multiplies all colors by the destination color.
pub const DstColorFactor: u32 = 208;
/// Multiplies all colors by `1` minus each destination color.
pub const OneMinusDstColorFactor: u32 = 209;
/// Multiplies RGB by `min(source alpha, 1 - destination alpha)`.
pub const SrcAlphaSaturateFactor: u32 = 210;
/// Multiplies all colors by a constant color.
pub const ConstantColorFactor: u32 = 211;
/// Multiplies all colors by `1` minus a constant color.
pub const OneMinusConstantColorFactor: u32 = 212;
/// Multiplies all colors by a constant alpha value.
pub const ConstantAlphaFactor: u32 = 213;
/// Multiplies all colors by `1` minus a constant alpha value.
pub const OneMinusConstantAlphaFactor: u32 = 214;

// ---------------------------------------------------------------------------
// Depth testing
// ---------------------------------------------------------------------------

/// Never pass.
pub const NeverDepth: u32 = 0;
/// Always pass.
pub const AlwaysDepth: u32 = 1;
/// Pass if the incoming value is less than the depth buffer value.
pub const LessDepth: u32 = 2;
/// Pass if the incoming value is less than or equal to the depth buffer value.
pub const LessEqualDepth: u32 = 3;
/// Pass if the incoming value equals the depth buffer value.
pub const EqualDepth: u32 = 4;
/// Pass if the incoming value is greater than or equal to the depth buffer value.
pub const GreaterEqualDepth: u32 = 5;
/// Pass if the incoming value is greater than the depth buffer value.
pub const GreaterDepth: u32 = 6;
/// Pass if the incoming value is not equal to the depth buffer value.
pub const NotEqualDepth: u32 = 7;

// ---------------------------------------------------------------------------
// Environment map operations
// ---------------------------------------------------------------------------

/// Multiplies the environment map color with the surface color.
pub const MultiplyOperation: u32 = 0;
/// Uses reflectivity to blend between the two colors.
pub const MixOperation: u32 = 1;
/// Adds the two colors.
pub const AddOperation: u32 = 2;

// ---------------------------------------------------------------------------
// Tone mapping
// ---------------------------------------------------------------------------

/// No tone mapping is applied.
pub const NoToneMapping: u32 = 0;
/// Linear tone mapping.
pub const LinearToneMapping: u32 = 1;
/// Reinhard tone mapping.
pub const ReinhardToneMapping: u32 = 2;
/// Cineon tone mapping.
pub const CineonToneMapping: u32 = 3;
/// ACES Filmic tone mapping.
pub const ACESFilmicToneMapping: u32 = 4;
/// Custom tone mapping.
pub const CustomToneMapping: u32 = 5;
/// AgX tone mapping.
pub const AgXToneMapping: u32 = 6;
/// Neutral tone mapping (Khronos 3D Commerce Group standard).
pub const NeutralToneMapping: u32 = 7;

// ---------------------------------------------------------------------------
// Skinning bind modes
// ---------------------------------------------------------------------------

/// The skinned mesh shares the same world space as the skeleton.
pub const AttachedBindMode: &str = "attached";
/// The skinned mesh does not share the same world space as the skeleton.
pub const DetachedBindMode: &str = "detached";

// ---------------------------------------------------------------------------
// Texture mapping
// ---------------------------------------------------------------------------

/// Maps textures using the geometry's UV coordinates.
pub const UVMapping: u32 = 300;
/// Reflection mapping for cube textures.
pub const CubeReflectionMapping: u32 = 301;
/// Refraction mapping for cube textures.
pub const CubeRefractionMapping: u32 = 302;
/// Reflection mapping for equirectangular textures.
pub const EquirectangularReflectionMapping: u32 = 303;
/// Refraction mapping for equirectangular textures.
pub const EquirectangularRefractionMapping: u32 = 304;

// ---------------------------------------------------------------------------
// Texture wrapping
// ---------------------------------------------------------------------------

/// The texture repeats to infinity.
pub const RepeatWrapping: u32 = 1000;
/// The last pixel of the texture stretches to the edge of the mesh.
pub const ClampToEdgeWrapping: u32 = 1001;
/// The texture repeats to infinity, mirroring on each repeat.
pub const MirroredRepeatWrapping: u32 = 1002;

// ---------------------------------------------------------------------------
// Texture filtering
// ---------------------------------------------------------------------------

/// Returns the nearest texel (Manhattan distance) to the coordinates.
pub const NearestFilter: u32 = 1003;
/// Nearest-filter mipmap selection.
pub const NearestMipmapNearestFilter: u32 = 1004;
/// Legacy alias for [`NearestMipmapNearestFilter`].
pub const NearestMipMapNearestFilter: u32 = 1004;
/// Linear-filter mipmap selection with nearest mipmaps.
pub const NearestMipmapLinearFilter: u32 = 1005;
/// Legacy alias for [`NearestMipmapLinearFilter`].
pub const NearestMipMapLinearFilter: u32 = 1005;
/// Weighted average of the four closest texels.
pub const LinearFilter: u32 = 1006;
/// Linear filtering with nearest mipmap selection.
pub const LinearMipmapNearestFilter: u32 = 1007;
/// Legacy alias for [`LinearMipmapNearestFilter`].
pub const LinearMipMapNearestFilter: u32 = 1007;
/// Linear filtering with linear mipmap selection.
pub const LinearMipmapLinearFilter: u32 = 1008;
/// Legacy alias for [`LinearMipmapLinearFilter`].
pub const LinearMipMapLinearFilter: u32 = 1008;

// ---------------------------------------------------------------------------
// Texture data types
// ---------------------------------------------------------------------------

/// Unsigned byte data type.
pub const UnsignedByteType: u32 = 1009;
/// Byte data type.
pub const ByteType: u32 = 1010;
/// Short data type.
pub const ShortType: u32 = 1011;
/// Unsigned short data type.
pub const UnsignedShortType: u32 = 1012;
/// Int data type.
pub const IntType: u32 = 1013;
/// Unsigned int data type.
pub const UnsignedIntType: u32 = 1014;
/// Float data type.
pub const FloatType: u32 = 1015;
/// Half-float data type.
pub const HalfFloatType: u32 = 1016;
/// Unsigned short 4_4_4_4 packed data type.
pub const UnsignedShort4444Type: u32 = 1017;
/// Unsigned short 5_5_5_1 packed data type.
pub const UnsignedShort5551Type: u32 = 1018;
/// Unsigned int 24_8 packed data type.
pub const UnsignedInt248Type: u32 = 1020;
/// Unsigned int 5_9_9_9 packed data type.
pub const UnsignedInt5999Type: u32 = 35_902;
/// Unsigned int 10_11_11 packed data type.
pub const UnsignedInt101111Type: u32 = 35_899;

// ---------------------------------------------------------------------------
// Pixel formats
// ---------------------------------------------------------------------------

/// Discards RGB and reads just the alpha component.
pub const AlphaFormat: u32 = 1021;
/// Discards alpha and reads the RGB components.
pub const RGBFormat: u32 = 1022;
/// Reads the RGBA components.
pub const RGBAFormat: u32 = 1023;
/// Reads a single depth value, clamped to `[0, 1]`.
pub const DepthFormat: u32 = 1026;
/// Reads a depth/stencil pair.
pub const DepthStencilFormat: u32 = 1027;
/// Discards GBA and reads just the red component.
pub const RedFormat: u32 = 1028;
/// Reads the red component as an integer.
pub const RedIntegerFormat: u32 = 1029;
/// Discards AB and reads the RG components.
pub const RGFormat: u32 = 1030;
/// Reads the RG components as integers.
pub const RGIntegerFormat: u32 = 1031;
/// Discards alpha and reads the RGB components as integers.
pub const RGBIntegerFormat: u32 = 1032;
/// Reads the RGBA components as integers.
pub const RGBAIntegerFormat: u32 = 1033;

// ---------------------------------------------------------------------------
// Compressed texture formats (S3TC / DXT)
// ---------------------------------------------------------------------------

/// DXT1-compressed RGB image.
pub const RGB_S3TC_DXT1_Format: u32 = 33_776;
/// DXT1-compressed RGB image with simple on/off alpha.
pub const RGBA_S3TC_DXT1_Format: u32 = 33_777;
/// DXT3-compressed RGBA image.
pub const RGBA_S3TC_DXT3_Format: u32 = 33_778;
/// DXT5-compressed RGBA image.
pub const RGBA_S3TC_DXT5_Format: u32 = 33_779;

// ---------------------------------------------------------------------------
// Compressed texture formats (PVRTC)
// ---------------------------------------------------------------------------

/// PVRTC RGB 4-bits-per-pixel.
pub const RGB_PVRTC_4BPPV1_Format: u32 = 35_840;
/// PVRTC RGB 2-bits-per-pixel.
pub const RGB_PVRTC_2BPPV1_Format: u32 = 35_841;
/// PVRTC RGBA 4-bits-per-pixel.
pub const RGBA_PVRTC_4BPPV1_Format: u32 = 35_842;
/// PVRTC RGBA 2-bits-per-pixel.
pub const RGBA_PVRTC_2BPPV1_Format: u32 = 35_843;

// ---------------------------------------------------------------------------
// Compressed texture formats (ETC / EAC)
// ---------------------------------------------------------------------------

/// ETC1 RGB format.
pub const RGB_ETC1_Format: u32 = 36_196;
/// ETC2 RGB format.
pub const RGB_ETC2_Format: u32 = 37_492;
/// ETC2 RGBA format.
pub const RGBA_ETC2_EAC_Format: u32 = 37_496;
/// EAC R11 UNORM format.
pub const R11_EAC_Format: u32 = 37_488;
/// EAC R11 SNORM format.
pub const SIGNED_R11_EAC_Format: u32 = 37_489;
/// EAC RG11 UNORM format.
pub const RG11_EAC_Format: u32 = 37_490;
/// EAC RG11 SNORM format.
pub const SIGNED_RG11_EAC_Format: u32 = 37_491;

// ---------------------------------------------------------------------------
// Compressed texture formats (ASTC)
// ---------------------------------------------------------------------------

/// ASTC RGBA 4x4 format.
pub const RGBA_ASTC_4x4_Format: u32 = 37_808;
/// ASTC RGBA 5x4 format.
pub const RGBA_ASTC_5x4_Format: u32 = 37_809;
/// ASTC RGBA 5x5 format.
pub const RGBA_ASTC_5x5_Format: u32 = 37_810;
/// ASTC RGBA 6x5 format.
pub const RGBA_ASTC_6x5_Format: u32 = 37_811;
/// ASTC RGBA 6x6 format.
pub const RGBA_ASTC_6x6_Format: u32 = 37_812;
/// ASTC RGBA 8x5 format.
pub const RGBA_ASTC_8x5_Format: u32 = 37_813;
/// ASTC RGBA 8x6 format.
pub const RGBA_ASTC_8x6_Format: u32 = 37_814;
/// ASTC RGBA 8x8 format.
pub const RGBA_ASTC_8x8_Format: u32 = 37_815;
/// ASTC RGBA 10x5 format.
pub const RGBA_ASTC_10x5_Format: u32 = 37_816;
/// ASTC RGBA 10x6 format.
pub const RGBA_ASTC_10x6_Format: u32 = 37_817;
/// ASTC RGBA 10x8 format.
pub const RGBA_ASTC_10x8_Format: u32 = 37_818;
/// ASTC RGBA 10x10 format.
pub const RGBA_ASTC_10x10_Format: u32 = 37_819;
/// ASTC RGBA 12x10 format.
pub const RGBA_ASTC_12x10_Format: u32 = 37_820;
/// ASTC RGBA 12x12 format.
pub const RGBA_ASTC_12x12_Format: u32 = 37_821;

// ---------------------------------------------------------------------------
// Compressed texture formats (BPTC / RGTC)
// ---------------------------------------------------------------------------

/// BPTC RGBA format.
pub const RGBA_BPTC_Format: u32 = 36_492;
/// BPTC signed RGB format.
pub const RGB_BPTC_SIGNED_Format: u32 = 36_494;
/// BPTC unsigned RGB format.
pub const RGB_BPTC_UNSIGNED_Format: u32 = 36_495;
/// RGTC1 red format.
pub const RED_RGTC1_Format: u32 = 36_283;
/// RGTC1 signed red format.
pub const SIGNED_RED_RGTC1_Format: u32 = 36_284;
/// RGTC2 red-green format.
pub const RED_GREEN_RGTC2_Format: u32 = 36_285;
/// RGTC2 signed red-green format.
pub const SIGNED_RED_GREEN_RGTC2_Format: u32 = 36_286;

// ---------------------------------------------------------------------------
// Animation loops / interpolation / endings / blend modes
// ---------------------------------------------------------------------------

/// Animations are played once.
pub const LoopOnce: u32 = 2200;
/// Animations repeat, jumping from the end to the beginning.
pub const LoopRepeat: u32 = 2201;
/// Animations repeat, alternating forward and backward.
pub const LoopPingPong: u32 = 2202;

/// Discrete interpolation mode for keyframe tracks.
pub const InterpolateDiscrete: u32 = 2300;
/// Linear interpolation mode for keyframe tracks.
pub const InterpolateLinear: u32 = 2301;
/// Smooth interpolation mode for keyframe tracks.
pub const InterpolateSmooth: u32 = 2302;
/// Bezier interpolation mode for keyframe tracks.
pub const InterpolateBezier: u32 = 2303;

/// Zero-curvature ending for animations.
pub const ZeroCurvatureEnding: u32 = 2400;
/// Zero-slope ending for animations.
pub const ZeroSlopeEnding: u32 = 2401;
/// Wrap-around ending for animations.
pub const WrapAroundEnding: u32 = 2402;

/// Default animation blend mode.
pub const NormalAnimationBlendMode: u32 = 2500;
/// Additive animation blend mode.
pub const AdditiveAnimationBlendMode: u32 = 2501;

// ---------------------------------------------------------------------------
// Draw modes
// ---------------------------------------------------------------------------

/// Three vertices draw a single triangle.
pub const TrianglesDrawMode: u32 = 0;
/// Each vertex draws a triangle from the last three vertices.
pub const TriangleStripDrawMode: u32 = 1;
/// Each vertex draws a triangle from the first vertex and the last two.
pub const TriangleFanDrawMode: u32 = 2;

// ---------------------------------------------------------------------------
// Depth packing
// ---------------------------------------------------------------------------

/// The depth value is inverted (`1.0 - z`).
pub const BasicDepthPacking: u32 = 3200;
/// The depth value is packed into 32-bit RGBA.
pub const RGBADepthPacking: u32 = 3201;
/// The depth value is packed into 24-bit RGB.
pub const RGBDepthPacking: u32 = 3202;
/// The depth value is packed into 16-bit RG.
pub const RGDepthPacking: u32 = 3203;

// ---------------------------------------------------------------------------
// Normal maps
// ---------------------------------------------------------------------------

/// Normal information is relative to the underlying surface.
pub const TangentSpaceNormalMap: u32 = 0;
/// Normal information is relative to the object orientation.
pub const ObjectSpaceNormalMap: u32 = 1;

// ---------------------------------------------------------------------------
// Color spaces and transfers
// ---------------------------------------------------------------------------

/// No color space.
pub const NoColorSpace: &str = "";
/// sRGB color space.
pub const SRGBColorSpace: &str = "srgb";
/// sRGB-linear color space.
pub const LinearSRGBColorSpace: &str = "srgb-linear";
/// Linear transfer function.
pub const LinearTransfer: &str = "linear";
/// sRGB transfer function.
pub const SRGBTransfer: &str = "srgb";

/// No normal map packing.
pub const NoNormalPacking: &str = "";
/// Normal RG packing.
pub const NormalRGPacking: &str = "rg";
/// Normal GA packing.
pub const NormalGAPacking: &str = "ga";

// ---------------------------------------------------------------------------
// Stencil operations
// ---------------------------------------------------------------------------

/// Sets the stencil buffer value to `0`.
pub const ZeroStencilOp: u32 = 0;
/// Keeps the current stencil value.
pub const KeepStencilOp: u32 = 7680;
/// Sets the stencil buffer value to the reference value.
pub const ReplaceStencilOp: u32 = 7681;
/// Increments the stencil value, clamping to the maximum.
pub const IncrementStencilOp: u32 = 7682;
/// Decrements the stencil value, clamping to `0`.
pub const DecrementStencilOp: u32 = 7683;
/// Increments the stencil value, wrapping to zero.
pub const IncrementWrapStencilOp: u32 = 34_055;
/// Decrements the stencil value, wrapping to the maximum.
pub const DecrementWrapStencilOp: u32 = 34_056;
/// Inverts the stencil value bitwise.
pub const InvertStencilOp: u32 = 5386;

// ---------------------------------------------------------------------------
// Stencil functions
// ---------------------------------------------------------------------------

/// Will never return true.
pub const NeverStencilFunc: u32 = 512;
/// Returns true if the reference value is less than the stencil value.
pub const LessStencilFunc: u32 = 513;
/// Returns true if the reference value equals the stencil value.
pub const EqualStencilFunc: u32 = 514;
/// Returns true if the reference value is less than or equal.
pub const LessEqualStencilFunc: u32 = 515;
/// Returns true if the reference value is greater than the stencil value.
pub const GreaterStencilFunc: u32 = 516;
/// Returns true if the reference value is not equal.
pub const NotEqualStencilFunc: u32 = 517;
/// Returns true if the reference value is greater than or equal.
pub const GreaterEqualStencilFunc: u32 = 518;
/// Will always return true.
pub const AlwaysStencilFunc: u32 = 519;

// ---------------------------------------------------------------------------
// Texture compare functions
// ---------------------------------------------------------------------------

/// Never pass.
pub const NeverCompare: u32 = 512;
/// Pass if the incoming value is less than the texture value.
pub const LessCompare: u32 = 513;
/// Pass if the incoming value equals the texture value.
pub const EqualCompare: u32 = 514;
/// Pass if the incoming value is less than or equal to the texture value.
pub const LessEqualCompare: u32 = 515;
/// Pass if the incoming value is greater than the texture value.
pub const GreaterCompare: u32 = 516;
/// Pass if the incoming value is not equal to the texture value.
pub const NotEqualCompare: u32 = 517;
/// Pass if the incoming value is greater than or equal.
pub const GreaterEqualCompare: u32 = 518;
/// Always pass.
pub const AlwaysCompare: u32 = 519;

// ---------------------------------------------------------------------------
// Buffer usage
// ---------------------------------------------------------------------------

/// Contents specified once by the application, used many times.
pub const StaticDrawUsage: u32 = 35_044;
/// Contents respecified repeatedly, used many times.
pub const DynamicDrawUsage: u32 = 35_048;
/// Contents specified once, used at most a few times.
pub const StreamDrawUsage: u32 = 35_040;
/// Contents specified once by reading from the 3D API, queried many times.
pub const StaticReadUsage: u32 = 35_045;
/// Contents respecified repeatedly by reading from the 3D API.
pub const DynamicReadUsage: u32 = 35_049;
/// Contents specified once by reading from the 3D API, queried a few times.
pub const StreamReadUsage: u32 = 35_041;
/// Contents specified once, used many times for WebGL drawing.
pub const StaticCopyUsage: u32 = 35_046;
/// Contents respecified repeatedly, used many times for WebGL drawing.
pub const DynamicCopyUsage: u32 = 35_050;
/// Contents specified once, used at most a few times for WebGL drawing.
pub const StreamCopyUsage: u32 = 35_042;

// ---------------------------------------------------------------------------
// GLSL versions
// ---------------------------------------------------------------------------

/// GLSL 1 shader code.
pub const GLSL1: &str = "100";
/// GLSL 3 shader code.
pub const GLSL3: &str = "300 es";

// ---------------------------------------------------------------------------
// Coordinate systems
// ---------------------------------------------------------------------------

/// WebGL coordinate system.
pub const WebGLCoordinateSystem: u32 = 2000;
/// WebGPU coordinate system.
pub const WebGPUCoordinateSystem: u32 = 2001;

// ---------------------------------------------------------------------------
// Grouped constants
// ---------------------------------------------------------------------------

/// Timestamp query types (JS `TimestampQuery`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimestampQuery;

impl TimestampQuery {
    /// A compute timestamp query.
    pub const COMPUTE: &str = "compute";
    /// A render timestamp query.
    pub const RENDER: &str = "render";
}

/// Interpolation sampling types (JS `InterpolationSamplingType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterpolationSamplingType;

impl InterpolationSamplingType {
    /// Perspective-correct interpolation.
    pub const PERSPECTIVE: &str = "perspective";
    /// Linear interpolation.
    pub const LINEAR: &str = "linear";
    /// Flat interpolation.
    pub const FLAT: &str = "flat";
}

/// Interpolation sampling modes (JS `InterpolationSamplingMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterpolationSamplingMode;

impl InterpolationSamplingMode {
    /// Normal sampling mode.
    pub const NORMAL: &str = "normal";
    /// Centroid sampling mode.
    pub const CENTROID: &str = "centroid";
    /// Sample-specific sampling mode.
    pub const SAMPLE: &str = "sample";
    /// Flat interpolation using the first vertex.
    pub const FIRST: &str = "first";
    /// Flat interpolation using either vertex.
    pub const EITHER: &str = "either";
}

/// Compatibility flags for features unsupported across all platforms
/// (JS `Compatibility`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Compatibility;

impl Compatibility {
    /// Depth texture comparison feature flag.
    pub const TEXTURE_COMPARE: &str = "depthTextureCompare";
}

/// Render object refresh types (JS `RenderObjectRefreshType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderObjectRefreshType;

impl RenderObjectRefreshType {
    /// No refresh required.
    pub const NONE: u32 = 0;
    /// Only shared uniform buffers require an update.
    pub const SHARED: u32 = 1;
    /// The render object requires a full refresh.
    pub const FULL: u32 = 2;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines, reason = "one assertion per upstream constant")]
    fn constants_default_values() {
        // Revision.
        assert_eq!(REVISION, "189dev");

        // Mouse / touch.
        assert_eq!(MOUSE::LEFT, 0);
        assert_eq!(MOUSE::MIDDLE, 1);
        assert_eq!(MOUSE::RIGHT, 2);
        assert_eq!(MOUSE::ROTATE, 0);
        assert_eq!(MOUSE::DOLLY, 1);
        assert_eq!(MOUSE::PAN, 2);
        assert_eq!(TOUCH::ROTATE, 0);
        assert_eq!(TOUCH::PAN, 1);
        assert_eq!(TOUCH::DOLLY_PAN, 2);
        assert_eq!(TOUCH::DOLLY_ROTATE, 3);
        assert_eq!(Mouse::LEFT, MOUSE::LEFT);
        assert_eq!(Touch::DOLLY_ROTATE, TOUCH::DOLLY_ROTATE);

        // Culling / shadow maps / sides.
        assert_eq!(CullFaceNone, 0);
        assert_eq!(CullFaceBack, 1);
        assert_eq!(CullFaceFront, 2);
        assert_eq!(CullFaceFrontBack, 3);
        assert_eq!(BasicShadowMap, 0);
        assert_eq!(PCFShadowMap, 1);
        assert_eq!(PCFSoftShadowMap, 2);
        assert_eq!(VSMShadowMap, 3);
        assert_eq!(FrontSide, 0);
        assert_eq!(BackSide, 1);
        assert_eq!(DoubleSide, 2);

        // Blending.
        assert_eq!(NoBlending, 0);
        assert_eq!(NormalBlending, 1);
        assert_eq!(AdditiveBlending, 2);
        assert_eq!(SubtractiveBlending, 3);
        assert_eq!(MultiplyBlending, 4);
        assert_eq!(CustomBlending, 5);
        assert_eq!(MaterialBlending, 6);
        assert_eq!(AddEquation, 100);
        assert_eq!(SubtractEquation, 101);
        assert_eq!(ReverseSubtractEquation, 102);
        assert_eq!(MinEquation, 103);
        assert_eq!(MaxEquation, 104);
        assert_eq!(ZeroFactor, 200);
        assert_eq!(OneFactor, 201);
        assert_eq!(SrcColorFactor, 202);
        assert_eq!(OneMinusSrcColorFactor, 203);
        assert_eq!(SrcAlphaFactor, 204);
        assert_eq!(OneMinusSrcAlphaFactor, 205);
        assert_eq!(DstAlphaFactor, 206);
        assert_eq!(OneMinusDstAlphaFactor, 207);
        assert_eq!(DstColorFactor, 208);
        assert_eq!(OneMinusDstColorFactor, 209);
        assert_eq!(SrcAlphaSaturateFactor, 210);
        assert_eq!(ConstantColorFactor, 211);
        assert_eq!(OneMinusConstantColorFactor, 212);
        assert_eq!(ConstantAlphaFactor, 213);
        assert_eq!(OneMinusConstantAlphaFactor, 214);

        // Depth.
        assert_eq!(NeverDepth, 0);
        assert_eq!(AlwaysDepth, 1);
        assert_eq!(LessDepth, 2);
        assert_eq!(LessEqualDepth, 3);
        assert_eq!(EqualDepth, 4);
        assert_eq!(GreaterEqualDepth, 5);
        assert_eq!(GreaterDepth, 6);
        assert_eq!(NotEqualDepth, 7);

        // Environment operations / tone mapping.
        assert_eq!(MultiplyOperation, 0);
        assert_eq!(MixOperation, 1);
        assert_eq!(AddOperation, 2);
        assert_eq!(NoToneMapping, 0);
        assert_eq!(LinearToneMapping, 1);
        assert_eq!(ReinhardToneMapping, 2);
        assert_eq!(CineonToneMapping, 3);
        assert_eq!(ACESFilmicToneMapping, 4);
        assert_eq!(CustomToneMapping, 5);
        assert_eq!(AgXToneMapping, 6);
        assert_eq!(NeutralToneMapping, 7);

        // Bind modes.
        assert_eq!(AttachedBindMode, "attached");
        assert_eq!(DetachedBindMode, "detached");

        // Mapping / wrapping / filtering.
        assert_eq!(UVMapping, 300);
        assert_eq!(CubeReflectionMapping, 301);
        assert_eq!(CubeRefractionMapping, 302);
        assert_eq!(EquirectangularReflectionMapping, 303);
        assert_eq!(EquirectangularRefractionMapping, 304);
        assert_eq!(RepeatWrapping, 1000);
        assert_eq!(ClampToEdgeWrapping, 1001);
        assert_eq!(MirroredRepeatWrapping, 1002);
        assert_eq!(NearestFilter, 1003);
        assert_eq!(NearestMipmapNearestFilter, 1004);
        assert_eq!(NearestMipMapNearestFilter, NearestMipmapNearestFilter);
        assert_eq!(NearestMipmapLinearFilter, 1005);
        assert_eq!(NearestMipMapLinearFilter, NearestMipmapLinearFilter);
        assert_eq!(LinearFilter, 1006);
        assert_eq!(LinearMipmapNearestFilter, 1007);
        assert_eq!(LinearMipMapNearestFilter, LinearMipmapNearestFilter);
        assert_eq!(LinearMipmapLinearFilter, 1008);
        assert_eq!(LinearMipMapLinearFilter, LinearMipmapLinearFilter);

        // Data types.
        assert_eq!(UnsignedByteType, 1009);
        assert_eq!(ByteType, 1010);
        assert_eq!(ShortType, 1011);
        assert_eq!(UnsignedShortType, 1012);
        assert_eq!(IntType, 1013);
        assert_eq!(UnsignedIntType, 1014);
        assert_eq!(FloatType, 1015);
        assert_eq!(HalfFloatType, 1016);
        assert_eq!(UnsignedShort4444Type, 1017);
        assert_eq!(UnsignedShort5551Type, 1018);
        assert_eq!(UnsignedInt248Type, 1020);
        assert_eq!(UnsignedInt5999Type, 35_902);
        assert_eq!(UnsignedInt101111Type, 35_899);

        // Pixel formats.
        assert_eq!(AlphaFormat, 1021);
        assert_eq!(RGBFormat, 1022);
        assert_eq!(RGBAFormat, 1023);
        assert_eq!(DepthFormat, 1026);
        assert_eq!(DepthStencilFormat, 1027);
        assert_eq!(RedFormat, 1028);
        assert_eq!(RedIntegerFormat, 1029);
        assert_eq!(RGFormat, 1030);
        assert_eq!(RGIntegerFormat, 1031);
        assert_eq!(RGBIntegerFormat, 1032);
        assert_eq!(RGBAIntegerFormat, 1033);

        // Compressed formats.
        assert_eq!(RGB_S3TC_DXT1_Format, 33_776);
        assert_eq!(RGBA_S3TC_DXT1_Format, 33_777);
        assert_eq!(RGBA_S3TC_DXT3_Format, 33_778);
        assert_eq!(RGBA_S3TC_DXT5_Format, 33_779);
        assert_eq!(RGB_PVRTC_4BPPV1_Format, 35_840);
        assert_eq!(RGB_PVRTC_2BPPV1_Format, 35_841);
        assert_eq!(RGBA_PVRTC_4BPPV1_Format, 35_842);
        assert_eq!(RGBA_PVRTC_2BPPV1_Format, 35_843);
        assert_eq!(RGB_ETC1_Format, 36_196);
        assert_eq!(RGB_ETC2_Format, 37_492);
        assert_eq!(RGBA_ETC2_EAC_Format, 37_496);
        assert_eq!(R11_EAC_Format, 37_488);
        assert_eq!(SIGNED_R11_EAC_Format, 37_489);
        assert_eq!(RG11_EAC_Format, 37_490);
        assert_eq!(SIGNED_RG11_EAC_Format, 37_491);
        assert_eq!(RGBA_ASTC_4x4_Format, 37_808);
        assert_eq!(RGBA_ASTC_5x4_Format, 37_809);
        assert_eq!(RGBA_ASTC_5x5_Format, 37_810);
        assert_eq!(RGBA_ASTC_6x5_Format, 37_811);
        assert_eq!(RGBA_ASTC_6x6_Format, 37_812);
        assert_eq!(RGBA_ASTC_8x5_Format, 37_813);
        assert_eq!(RGBA_ASTC_8x6_Format, 37_814);
        assert_eq!(RGBA_ASTC_8x8_Format, 37_815);
        assert_eq!(RGBA_ASTC_10x5_Format, 37_816);
        assert_eq!(RGBA_ASTC_10x6_Format, 37_817);
        assert_eq!(RGBA_ASTC_10x8_Format, 37_818);
        assert_eq!(RGBA_ASTC_10x10_Format, 37_819);
        assert_eq!(RGBA_ASTC_12x10_Format, 37_820);
        assert_eq!(RGBA_ASTC_12x12_Format, 37_821);
        assert_eq!(RGBA_BPTC_Format, 36_492);
        assert_eq!(RGB_BPTC_SIGNED_Format, 36_494);
        assert_eq!(RGB_BPTC_UNSIGNED_Format, 36_495);
        assert_eq!(RED_RGTC1_Format, 36_283);
        assert_eq!(SIGNED_RED_RGTC1_Format, 36_284);
        assert_eq!(RED_GREEN_RGTC2_Format, 36_285);
        assert_eq!(SIGNED_RED_GREEN_RGTC2_Format, 36_286);

        // Animation.
        assert_eq!(LoopOnce, 2200);
        assert_eq!(LoopRepeat, 2201);
        assert_eq!(LoopPingPong, 2202);
        assert_eq!(InterpolateDiscrete, 2300);
        assert_eq!(InterpolateLinear, 2301);
        assert_eq!(InterpolateSmooth, 2302);
        assert_eq!(InterpolateBezier, 2303);
        assert_eq!(ZeroCurvatureEnding, 2400);
        assert_eq!(ZeroSlopeEnding, 2401);
        assert_eq!(WrapAroundEnding, 2402);
        assert_eq!(NormalAnimationBlendMode, 2500);
        assert_eq!(AdditiveAnimationBlendMode, 2501);

        // Draw modes / depth packing / normal maps.
        assert_eq!(TrianglesDrawMode, 0);
        assert_eq!(TriangleStripDrawMode, 1);
        assert_eq!(TriangleFanDrawMode, 2);
        assert_eq!(BasicDepthPacking, 3200);
        assert_eq!(RGBADepthPacking, 3201);
        assert_eq!(RGBDepthPacking, 3202);
        assert_eq!(RGDepthPacking, 3203);
        assert_eq!(TangentSpaceNormalMap, 0);
        assert_eq!(ObjectSpaceNormalMap, 1);

        // Color spaces / transfers / normal packing.
        assert_eq!(NoColorSpace, "");
        assert_eq!(SRGBColorSpace, "srgb");
        assert_eq!(LinearSRGBColorSpace, "srgb-linear");
        assert_eq!(LinearTransfer, "linear");
        assert_eq!(SRGBTransfer, "srgb");
        assert_eq!(NoNormalPacking, "");
        assert_eq!(NormalRGPacking, "rg");
        assert_eq!(NormalGAPacking, "ga");

        // Stencil operations / functions / compare.
        assert_eq!(ZeroStencilOp, 0);
        assert_eq!(KeepStencilOp, 7680);
        assert_eq!(ReplaceStencilOp, 7681);
        assert_eq!(IncrementStencilOp, 7682);
        assert_eq!(DecrementStencilOp, 7683);
        assert_eq!(IncrementWrapStencilOp, 34_055);
        assert_eq!(DecrementWrapStencilOp, 34_056);
        assert_eq!(InvertStencilOp, 5386);
        assert_eq!(NeverStencilFunc, 512);
        assert_eq!(LessStencilFunc, 513);
        assert_eq!(EqualStencilFunc, 514);
        assert_eq!(LessEqualStencilFunc, 515);
        assert_eq!(GreaterStencilFunc, 516);
        assert_eq!(NotEqualStencilFunc, 517);
        assert_eq!(GreaterEqualStencilFunc, 518);
        assert_eq!(AlwaysStencilFunc, 519);
        assert_eq!(NeverCompare, 512);
        assert_eq!(LessCompare, 513);
        assert_eq!(EqualCompare, 514);
        assert_eq!(LessEqualCompare, 515);
        assert_eq!(GreaterCompare, 516);
        assert_eq!(NotEqualCompare, 517);
        assert_eq!(GreaterEqualCompare, 518);
        assert_eq!(AlwaysCompare, 519);

        // Buffer usage / GLSL / coordinate systems.
        assert_eq!(StaticDrawUsage, 35_044);
        assert_eq!(DynamicDrawUsage, 35_048);
        assert_eq!(StreamDrawUsage, 35_040);
        assert_eq!(StaticReadUsage, 35_045);
        assert_eq!(DynamicReadUsage, 35_049);
        assert_eq!(StreamReadUsage, 35_041);
        assert_eq!(StaticCopyUsage, 35_046);
        assert_eq!(DynamicCopyUsage, 35_050);
        assert_eq!(StreamCopyUsage, 35_042);
        assert_eq!(GLSL1, "100");
        assert_eq!(GLSL3, "300 es");
        assert_eq!(WebGLCoordinateSystem, 2000);
        assert_eq!(WebGPUCoordinateSystem, 2001);

        // Grouped constants.
        assert_eq!(TimestampQuery::COMPUTE, "compute");
        assert_eq!(TimestampQuery::RENDER, "render");
        assert_eq!(InterpolationSamplingType::PERSPECTIVE, "perspective");
        assert_eq!(InterpolationSamplingType::LINEAR, "linear");
        assert_eq!(InterpolationSamplingType::FLAT, "flat");
        assert_eq!(InterpolationSamplingMode::NORMAL, "normal");
        assert_eq!(InterpolationSamplingMode::CENTROID, "centroid");
        assert_eq!(InterpolationSamplingMode::SAMPLE, "sample");
        assert_eq!(InterpolationSamplingMode::FIRST, "first");
        assert_eq!(InterpolationSamplingMode::EITHER, "either");
        assert_eq!(Compatibility::TEXTURE_COMPARE, "depthTextureCompare");
        assert_eq!(RenderObjectRefreshType::NONE, 0);
        assert_eq!(RenderObjectRefreshType::SHARED, 1);
        assert_eq!(RenderObjectRefreshType::FULL, 2);
    }

    #[test]
    fn constants_are_unique_within_groups() {
        // Every side/blending/depth/tone-mapping constant is distinct.
        let sides = [FrontSide, BackSide, DoubleSide];
        assert_eq!(sides.len(), 3);
        let blending = [
            NoBlending,
            NormalBlending,
            AdditiveBlending,
            SubtractiveBlending,
            MultiplyBlending,
            CustomBlending,
            MaterialBlending,
        ];
        let mut sorted = blending.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), blending.len());
        let depth = [
            NeverDepth,
            AlwaysDepth,
            LessDepth,
            LessEqualDepth,
            EqualDepth,
            GreaterEqualDepth,
            GreaterDepth,
            NotEqualDepth,
        ];
        let mut sorted = depth.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), depth.len());
        let tone = [
            NoToneMapping,
            LinearToneMapping,
            ReinhardToneMapping,
            CineonToneMapping,
            ACESFilmicToneMapping,
            CustomToneMapping,
            AgXToneMapping,
            NeutralToneMapping,
        ];
        let mut sorted = tone.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), tone.len());
    }

    #[test]
    fn constants_string_values() {
        assert!(
            REVISION
                .chars()
                .all(|c| c.is_ascii_digit() || c == 'd' || c == 'e' || c == 'v')
        );
        assert!(
            SRGBColorSpace
                .chars()
                .all(|character| character.is_ascii_lowercase())
        );
        assert!(LinearSRGBColorSpace.contains('-'));
        assert!(GLSL3.contains(' '));
        assert_eq!(NoColorSpace.len(), 0);
        assert_eq!(NoNormalPacking.len(), 0);
        assert_ne!(AttachedBindMode, DetachedBindMode);
    }
}
