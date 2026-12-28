//! The [`Material`] trait, shared material-state enums and [`Uuid`].
//!
//! This module is the foundation of `three-materials`: every concrete material
//! ([`MeshBasicMaterial`](crate::MeshBasicMaterial),
//! [`MeshLambertMaterial`](crate::MeshLambertMaterial), ...) implements the
//! frozen [`Material`] trait and embeds the state fields defined by upstream
//! Three.js r188 `src/materials/Material.js`.
//!
//! # Design
//!
//! * **Plain data.** A material is a `#[repr(C)]` struct
//!   `{ uuid, name, version, parameters }`. The `parameters` field is a
//!   `*Parameters` struct whose fields map 1:1 onto the uniform buffers
//!   consumed by the WGSL shaders. No `Rc<RefCell<T>>`, no interior
//!   mutability: mutation is explicit through `&mut`.
//! * **Shared state via macros.** [`material_parameters`] generates a whole
//!   `*Parameters` struct (material-specific fields plus the fields upstream
//!   `Material.js` defines on the base class, with their upstream defaults);
//!   [`impl_material`] implements the frozen [`Material`] trait for any
//!   struct with the `{ uuid, name, version, parameters }` shape;
//!   [`copy_accessors`] / [`ref_accessors`] generate the inherent
//!   getter/setter surface. Concrete materials invoke these macros so the
//!   common state is written once and stays identical across material kinds.
//! * **Upstream parity.** Enum variants map onto the numeric constants of
//!   `src/constants.js` (`FrontSide = 0`, `NormalBlending = 1`,
//!   `SrcAlphaFactor = 204`, ...). [`Side::as_u32`] and friends return those
//!   exact values so shader defines and renderer state can be translated
//!   mechanically from the JavaScript source.
//!
//! # Name requirements of the shared macros
//!
//! [`material_parameters`] references the types `Color`, `Plane`, `Value`,
//! `Side`, `Blending`, `BlendingFactor`, `BlendingEquation`, `DepthFunc`,
//! `StencilFunc`, `StencilOp`, `Precision`, `CombineOperation`,
//! `NormalMapType` and the standard `Option` / `Vec` / `String` / `bool` /
//! `f32` / `u32` types. Invoke it from a module that imports those names (all
//! four concrete material modules do). [`impl_material`] additionally
//! requires `Material` and `std::any::Any` in scope.
//!
//! # Examples
//!
//! ```ignore
//! use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters, Material};
//! use three_math::Color;
//!
//! let mut material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
//!     color: Color::new_hex(0xff_0000),
//!     ..Default::default()
//! });
//! assert_eq!(material.color(), Color::new_hex(0xff_0000));
//! material.needs_update();
//! assert_eq!(material.version(), 1);
//! ```

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

// ---------------------------------------------------------------------------
// Uuid
// ---------------------------------------------------------------------------

/// A 128-bit universally unique identifier (upstream `Material#uuid`).
///
/// Three.js generates a random hex string with `generateUUID()`; `three-rs`
/// stores the same 128 bits of entropy as a `Copy` byte array so identifiers
/// can be compared, hashed and uploaded without allocation. [`Display`]
/// renders the canonical 8-4-4-4-12 form used by Three.js serialization and
/// [`FromStr`] parses it back (hyphens are optional).
///
/// This is the crate-canonical UUID type (re-exported by [`crate::prelude`]);
/// every material and texture should mint identifiers with [`Uuid::generate`]
/// rather than aliasing `String`, so `uuid` fields stay `Copy` and
/// allocation-free.
///
/// ```
/// use std::str::FromStr;
/// use three_materials::Uuid;
///
/// let uuid = Uuid::generate();
/// assert!(!uuid.is_nil());
/// assert_eq!(Uuid::from_str(&uuid.to_string()).unwrap(), uuid);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
#[repr(C)]
pub struct Uuid {
    /// The 16 bytes of the identifier, big-endian.
    pub bytes: [u8; 16],
}

impl Uuid {
    /// The nil UUID (all sixteen bytes zero).
    pub const NIL: Uuid = Uuid { bytes: [0; 16] };

    /// Constructs a UUID from 16 raw bytes.
    #[must_use]
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self { bytes }
    }

    /// Constructs a UUID from a big-endian `u128`.
    #[must_use]
    pub const fn from_u128(value: u128) -> Self {
        Self {
            bytes: value.to_be_bytes(),
        }
    }

    /// Returns the 16 raw bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.bytes
    }

    /// Returns the UUID as a big-endian `u128`.
    #[must_use]
    pub fn as_u128(&self) -> u128 {
        u128::from_be_bytes(self.bytes)
    }

    /// Returns `true` if every byte is zero ([`Uuid::NIL`]).
    #[must_use]
    pub fn is_nil(&self) -> bool {
        self.bytes.iter().all(|byte| *byte == 0)
    }

    /// Generates a random RFC 4122 version-4 UUID.
    ///
    /// The generator mixes a process-global xorshift64* stream with the
    /// system timestamp, so identifiers are unique across a process lifetime
    /// without pulling in a `uuid` dependency.
    #[must_use]
    pub fn generate() -> Self {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&next_u64().to_be_bytes());
        bytes[8..].copy_from_slice(&next_u64().to_be_bytes());
        // RFC 4122: version 4 (random) and the 10xx variant.
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        Self { bytes }
    }
}

/// Advances the process-global xorshift64* generator seeded with the clock.
fn next_u64() -> u64 {
    static STATE: AtomicU64 = AtomicU64::new(0x2545_F491_4F6C_DD1D);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    let mut x = STATE.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed) ^ nanos;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

impl fmt::Display for Uuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = &self.bytes;
        write!(
            f,
            "{:02x}{:02x}{:02x}{:02x}-\
             {:02x}{:02x}-\
             {:02x}{:02x}-\
             {:02x}{:02x}-\
             {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
            b[13], b[14], b[15]
        )
    }
}

/// Error returned by [`Uuid::from_str`] when the input is not a valid UUID.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ParseUuidError;

impl fmt::Display for ParseUuidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid UUID: expected 32 hexadecimal digits (hyphens optional)")
    }
}

impl std::error::Error for ParseUuidError {}

impl FromStr for Uuid {
    type Err = ParseUuidError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let hex: Vec<u8> = s
            .as_bytes()
            .iter()
            .copied()
            .filter(|byte| *byte != b'-')
            .collect();
        if hex.len() != 32 {
            return Err(ParseUuidError);
        }
        let mut bytes = [0u8; 16];
        for (index, byte) in bytes.iter_mut().enumerate() {
            let high = hex_digit(hex[2 * index]).ok_or(ParseUuidError)?;
            let low = hex_digit(hex[2 * index + 1]).ok_or(ParseUuidError)?;
            *byte = (high << 4) | low;
        }
        Ok(Self { bytes })
    }
}

/// Parses a single hexadecimal ASCII digit.
fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Shared state enums
// ---------------------------------------------------------------------------

/// Which faces of a primitive are rendered.
///
/// Mirrors upstream `FrontSide` (0), `BackSide` (1) and `DoubleSide` (2).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Side {
    /// Only front faces are rendered (upstream `FrontSide`, 0).
    #[default]
    Front,
    /// Only back faces are rendered (upstream `BackSide`, 1).
    Back,
    /// Both front and back faces are rendered (upstream `DoubleSide`, 2).
    Double,
}

impl_u32_conversions!(Side, { Front = 0, Back = 1, Double = 2 }, Front);

/// The blending mode used when compositing the material.
///
/// Mirrors upstream `NormalBlending` (1) through `CustomBlending` (5). The
/// frozen contract lists exactly these five variants; upstream
/// `NoBlending` (0) and `MaterialBlending` (6) are not part of the material
/// surface.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Blending {
    /// Normal alpha blending (upstream `NormalBlending`, 1).
    #[default]
    Normal,
    /// Additive blending (upstream `AdditiveBlending`, 2).
    Additive,
    /// Subtractive blending (upstream `SubtractiveBlending`, 3).
    Subtractive,
    /// Multiply blending (upstream `MultiplyBlending`, 4).
    Multiply,
    /// Custom blending via the blend factors and equation
    /// (upstream `CustomBlending`, 5).
    Custom,
}

impl_u32_conversions!(
    Blending,
    { Normal = 1, Additive = 2, Subtractive = 3, Multiply = 4, Custom = 5 },
    Normal
);

/// A source or destination blending factor (upstream `*Factor`, 200..=214).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum BlendingFactor {
    /// Multiplies all colors by `0` (upstream `ZeroFactor`, 200).
    Zero,
    /// Multiplies all colors by `1` (upstream `OneFactor`, 201).
    One,
    /// Multiplies by the source colors (upstream `SrcColorFactor`, 202).
    SrcColor,
    /// Multiplies by `1` minus the source colors (upstream `OneMinusSrcColorFactor`, 203).
    OneMinusSrcColor,
    /// Multiplies by the source alpha (upstream `SrcAlphaFactor`, 204).
    #[default]
    SrcAlpha,
    /// Multiplies by `1` minus the source alpha (upstream `OneMinusSrcAlphaFactor`, 205).
    OneMinusSrcAlpha,
    /// Multiplies by the destination alpha (upstream `DstAlphaFactor`, 206).
    DstAlpha,
    /// Multiplies by `1` minus the destination alpha (upstream `OneMinusDstAlphaFactor`, 207).
    OneMinusDstAlpha,
    /// Multiplies by the destination colors (upstream `DstColorFactor`, 208).
    DstColor,
    /// Multiplies by `1` minus the destination colors (upstream `OneMinusDstColorFactor`, 209).
    OneMinusDstColor,
    /// Multiplies RGB by `min(source alpha, 1 - destination alpha)`
    /// (upstream `SrcAlphaSaturateFactor`, 210).
    SrcAlphaSaturate,
    /// Multiplies by a constant color (upstream `ConstantColorFactor`, 211).
    ConstantColor,
    /// Multiplies by `1` minus a constant color (upstream `OneMinusConstantColorFactor`, 212).
    OneMinusConstantColor,
    /// Multiplies by a constant alpha (upstream `ConstantAlphaFactor`, 213).
    ConstantAlpha,
    /// Multiplies by `1` minus a constant alpha (upstream `OneMinusConstantAlphaFactor`, 214).
    OneMinusConstantAlpha,
}

impl_u32_conversions!(
    BlendingFactor,
    {
        Zero = 200,
        One = 201,
        SrcColor = 202,
        OneMinusSrcColor = 203,
        SrcAlpha = 204,
        OneMinusSrcAlpha = 205,
        DstAlpha = 206,
        OneMinusDstAlpha = 207,
        DstColor = 208,
        OneMinusDstColor = 209,
        SrcAlphaSaturate = 210,
        ConstantColor = 211,
        OneMinusConstantColor = 212,
        ConstantAlpha = 213,
        OneMinusConstantAlpha = 214
    },
    SrcAlpha
);

/// The equation used to combine source and destination colors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum BlendingEquation {
    /// `source + destination` (upstream `AddEquation`, 100).
    #[default]
    Add,
    /// `source - destination` (upstream `SubtractEquation`, 101).
    Subtract,
    /// `destination - source` (upstream `ReverseSubtractEquation`, 102).
    ReverseSubtract,
    /// `min(source, destination)` (upstream `MinEquation`, 103).
    Min,
    /// `max(source, destination)` (upstream `MaxEquation`, 104).
    Max,
}

impl_u32_conversions!(
    BlendingEquation,
    { Add = 100, Subtract = 101, ReverseSubtract = 102, Min = 103, Max = 104 },
    Add
);

/// Shader precision override (upstream `'highp' | 'mediump' | 'lowp'`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Precision {
    /// High precision (upstream `'highp'`).
    High,
    /// Medium precision (upstream `'mediump'`).
    Medium,
    /// Low precision (upstream `'lowp'`).
    Low,
}

impl Precision {
    /// Returns the upstream GLSL spelling (`"highp"`, `"mediump"`, `"lowp"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "highp",
            Self::Medium => "mediump",
            Self::Low => "lowp",
        }
    }
}

/// Winding order of front-facing triangles (WebGL `CW` / `CCW`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum FrontFace {
    /// Clockwise winding (WebGL `CW`, 0x0900).
    Cw,
    /// Counter-clockwise winding (WebGL `CCW`, 0x0901).
    #[default]
    Ccw,
}

impl_u32_conversions!(FrontFace, { Cw = 0x0900, Ccw = 0x0901 }, Ccw);

/// Face culling mode (upstream `CullFaceNone` .. `CullFaceFrontBack`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CullFace {
    /// No culling (upstream `CullFaceNone`, 0).
    #[default]
    None,
    /// Culls back faces (upstream `CullFaceBack`, 1).
    Back,
    /// Culls front faces (upstream `CullFaceFront`, 2).
    Front,
    /// Culls both faces (upstream `CullFaceFrontBack`, 3).
    FrontBack,
}

impl_u32_conversions!(
    CullFace,
    { None = 0, Back = 1, Front = 2, FrontBack = 3 },
    None
);

/// Depth comparison function (upstream `NeverDepth` .. `NotEqualDepth`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum DepthFunc {
    /// Never passes (upstream `NeverDepth`, 0).
    Never,
    /// Always passes (upstream `AlwaysDepth`, 1).
    Always,
    /// Passes if the incoming value is less than the stored value
    /// (upstream `LessDepth`, 2).
    Less,
    /// Passes if the incoming value is less than or equal to the stored value
    /// (upstream `LessEqualDepth`, 3).
    #[default]
    LessEqual,
    /// Passes if the incoming value equals the stored value (upstream `EqualDepth`, 4).
    Equal,
    /// Passes if the incoming value is greater than or equal to the stored value
    /// (upstream `GreaterEqualDepth`, 5).
    GreaterEqual,
    /// Passes if the incoming value is greater than the stored value
    /// (upstream `GreaterDepth`, 6).
    Greater,
    /// Passes if the incoming value is not equal to the stored value
    /// (upstream `NotEqualDepth`, 7).
    NotEqual,
}

impl_u32_conversions!(
    DepthFunc,
    {
        Never = 0,
        Always = 1,
        Less = 2,
        LessEqual = 3,
        Equal = 4,
        GreaterEqual = 5,
        Greater = 6,
        NotEqual = 7
    },
    LessEqual
);

/// Stencil comparison function (upstream `NeverStencilFunc` .. `AlwaysStencilFunc`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum StencilFunc {
    /// Never returns true (upstream `NeverStencilFunc`, 512).
    Never,
    /// True if the reference value is less than the stencil value
    /// (upstream `LessStencilFunc`, 513).
    Less,
    /// True if the reference value equals the stencil value
    /// (upstream `EqualStencilFunc`, 514).
    Equal,
    /// True if the reference value is less than or equal to the stencil value
    /// (upstream `LessEqualStencilFunc`, 515).
    LessEqual,
    /// True if the reference value is greater than the stencil value
    /// (upstream `GreaterStencilFunc`, 516).
    Greater,
    /// True if the reference value is not equal to the stencil value
    /// (upstream `NotEqualStencilFunc`, 517).
    NotEqual,
    /// True if the reference value is greater than or equal to the stencil value
    /// (upstream `GreaterEqualStencilFunc`, 518).
    GreaterEqual,
    /// Always returns true (upstream `AlwaysStencilFunc`, 519).
    #[default]
    Always,
}

impl_u32_conversions!(
    StencilFunc,
    {
        Never = 512,
        Less = 513,
        Equal = 514,
        LessEqual = 515,
        Greater = 516,
        NotEqual = 517,
        GreaterEqual = 518,
        Always = 519
    },
    Always
);

/// Stencil buffer operation (upstream `ZeroStencilOp` .. `InvertStencilOp`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum StencilOp {
    /// Sets the stencil value to `0` (upstream `ZeroStencilOp`, 0).
    Zero,
    /// Keeps the current stencil value (upstream `KeepStencilOp`, 7680).
    #[default]
    Keep,
    /// Sets the stencil value to the reference value (upstream `ReplaceStencilOp`, 7681).
    Replace,
    /// Increments, clamping to the maximum (upstream `IncrementStencilOp`, 7682).
    Increment,
    /// Decrements, clamping to `0` (upstream `DecrementStencilOp`, 7683).
    Decrement,
    /// Increments, wrapping to `0` (upstream `IncrementWrapStencilOp`, 34055).
    IncrementWrap,
    /// Decrements, wrapping to the maximum (upstream `DecrementWrapStencilOp`, 34056).
    DecrementWrap,
    /// Inverts bitwise (upstream `InvertStencilOp`, 5386).
    Invert,
}

impl_u32_conversions!(
    StencilOp,
    {
        Zero = 0,
        Keep = 7680,
        Replace = 7681,
        Increment = 7682,
        Decrement = 7683,
        IncrementWrap = 34_055,
        DecrementWrap = 34_056,
        Invert = 5386
    },
    Keep
);

/// How the surface color is combined with the environment map.
///
/// Mirrors upstream `MultiplyOperation` (0), `MixOperation` (1) and
/// `AddOperation` (2).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CombineOperation {
    /// Multiplies the environment map color with the surface color
    /// (upstream `MultiplyOperation`, 0).
    #[default]
    Multiply,
    /// Blends between the two colors using `reflectivity`
    /// (upstream `MixOperation`, 1).
    Mix,
    /// Adds the two colors (upstream `AddOperation`, 2).
    Add,
}

impl_u32_conversions!(
    CombineOperation,
    { Multiply = 0, Mix = 1, Add = 2 },
    Multiply
);

/// The space in which a normal map is authored.
///
/// Mirrors upstream `TangentSpaceNormalMap` (0) and `ObjectSpaceNormalMap` (1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum NormalMapType {
    /// Normals are relative to the underlying surface
    /// (upstream `TangentSpaceNormalMap`, 0).
    #[default]
    TangentSpace,
    /// Normals are relative to the object orientation
    /// (upstream `ObjectSpaceNormalMap`, 1).
    ObjectSpace,
}

impl_u32_conversions!(
    NormalMapType,
    { TangentSpace = 0, ObjectSpace = 1 },
    TangentSpace
);

/// Implements the numeric conversions shared by the material state enums.
///
/// Generates `as_u32` (the upstream `src/constants.js` value), `from_u32`
/// (unknown values map to the default variant) and the two `From` impls.
macro_rules! impl_u32_conversions {
    (
        $name:ident,
        { $($variant:ident = $value:literal),* $(,)? },
        $default:ident
    ) => {
        impl $name {
            /// Returns the upstream numeric constant (see `src/constants.js`).
            #[must_use]
            pub const fn as_u32(self) -> u32 {
                match self {
                    $(Self::$variant => $value,)*
                }
            }

            /// Maps an upstream numeric constant back to the enum.
            ///
            /// Unknown values map to [`$name::$default`].
            #[must_use]
            pub const fn from_u32(value: u32) -> Self {
                match value {
                    $($value => Self::$variant,)*
                    _ => Self::$default,
                }
            }
        }

        impl From<$name> for u32 {
            fn from(value: $name) -> Self {
                value.as_u32()
            }
        }

        impl From<u32> for $name {
            fn from(value: u32) -> Self {
                Self::from_u32(value)
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Material trait
// ---------------------------------------------------------------------------

/// The abstract base trait of every material.
///
/// 1:1 port of the frozen contract (CONTRACTS.md section 6.1), which mirrors
/// the state of upstream Three.js r188 `src/materials/Material.js`. Concrete
/// materials are `#[repr(C)]` structs `{ uuid, name, version, parameters }`
/// that implement this trait via [`impl_material`].
///
/// The trait is object-safe: `Box<dyn Material>` / `&dyn Material` can be
/// stored in the type-erased `World` resource arena and downcast back with
/// [`Material::as_any`] (or the convenience methods on [`dyn Material`]).
pub trait Material: Send + Sync {
    /// Returns the concrete material as a `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Returns the concrete material as a `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Returns the unique identifier (upstream `Material#uuid`).
    fn uuid(&self) -> Uuid;

    /// Returns the optional name (upstream `Material#name`).
    fn name(&self) -> &str;

    /// Sets the name (upstream `Material#name`).
    fn set_name(&mut self, name: &str);

    /// Whether the material is transparent (upstream `Material#transparent`).
    fn transparent(&self) -> bool;

    /// Sets transparency (upstream `Material#transparent`).
    fn set_transparent(&mut self, t: bool);

    /// The opacity in `[0, 1]` (upstream `Material#opacity`).
    fn opacity(&self) -> f32;

    /// Sets the opacity (upstream `Material#opacity`).
    fn set_opacity(&mut self, o: f32);

    /// Which faces are rendered (upstream `Material#side`).
    fn side(&self) -> Side;

    /// Sets the rendered faces (upstream `Material#side`).
    fn set_side(&mut self, s: Side);

    /// Whether the depth test is enabled (upstream `Material#depthTest`).
    fn depth_test(&self) -> bool;

    /// Whether the depth buffer is written (upstream `Material#depthWrite`).
    fn depth_write(&self) -> bool;

    /// The blending mode (upstream `Material#blending`).
    fn blending(&self) -> Blending;

    /// The source blending factor (upstream `Material#blendSrc`).
    fn blend_src(&self) -> BlendingFactor;

    /// The destination blending factor (upstream `Material#blendDst`).
    fn blend_dst(&self) -> BlendingFactor;

    /// The blending equation (upstream `Material#blendEquation`).
    fn blend_equation(&self) -> BlendingEquation;

    /// The alpha test threshold (upstream `Material#alphaTest`).
    fn alpha_test(&self) -> f32;

    /// Whether the geometry is rendered as a wireframe.
    fn wireframe(&self) -> bool;

    /// The wireframe thickness.
    fn wireframe_line_width(&self) -> f32;

    /// Whether vertex colors are used (upstream `Material#vertexColors`).
    fn vertex_colors(&self) -> bool;

    /// Whether flat shading is used.
    fn flat_shading(&self) -> bool;

    /// Whether the material is affected by fog.
    fn fog(&self) -> bool;

    /// Whether the material is tone mapped (upstream `Material#toneMapped`).
    fn tone_mapped(&self) -> bool;

    /// Whether objects using this material are visible (upstream `Material#visible`).
    fn visible(&self) -> bool;

    /// Whether the material's color is written (upstream `Material#colorWrite`).
    fn color_write(&self) -> bool;

    /// The shader precision override (upstream `Material#precision`).
    fn precision(&self) -> Option<Precision>;

    /// Whether polygon offset is enabled (upstream `Material#polygonOffset`).
    fn polygon_offset(&self) -> bool;

    /// The polygon offset scale factor (upstream `Material#polygonOffsetFactor`).
    fn polygon_offset_factor(&self) -> f32;

    /// The polygon offset constant (upstream `Material#polygonOffsetUnits`).
    fn polygon_offset_units(&self) -> f32;

    /// Whether shadows are clipped by the clipping planes
    /// (upstream `Material#clipShadows`).
    fn clip_shadows(&self) -> bool;

    /// Which faces cast shadows (upstream `Material#shadowSide`).
    fn shadow_side(&self) -> Option<Side>;

    /// Whether dithering is applied (upstream `Material#dithering`).
    fn dithering(&self) -> bool;

    /// The user-defined data (upstream `Material#userData`).
    fn user_data(&self) -> &Value;

    /// The version counter (upstream `Material#version`).
    fn version(&self) -> u32;

    /// Bumps the version counter (upstream `Material#needsUpdate = true`).
    fn needs_update(&mut self);

    /// Clones the material into a `Box<dyn Material>`.
    fn clone_box(&self) -> Box<dyn Material>;
}

/// Downcast convenience methods for [`dyn Material`] trait objects.
impl dyn Material {
    /// Returns `true` if the concrete material is of type `T`.
    #[must_use]
    pub fn is<T: Material + 'static>(&self) -> bool {
        self.as_any().is::<T>()
    }

    /// Downcasts the trait object to a concrete material reference.
    #[must_use]
    pub fn downcast_ref<T: Material + 'static>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }

    /// Downcasts the trait object to a concrete material mutable reference.
    #[must_use]
    pub fn downcast_mut<T: Material + 'static>(&mut self) -> Option<&mut T> {
        self.as_any_mut().downcast_mut::<T>()
    }
}

/// Implements the frozen [`Material`] trait for a concrete material.
///
/// The concrete struct must have the shape
/// `{ uuid: Uuid, name: String, version: u32, parameters: P }` where `P` is
/// generated by [`material_parameters`]. The struct must also implement
/// [`Clone`] (derive it) so [`Material::clone_box`] can copy it.
///
/// The following names must be in scope at the invocation site: `Material`,
/// `Any`, `Uuid`, `Value`, `Side`, `Blending`, `BlendingFactor`,
/// `BlendingEquation` and `Precision`.
macro_rules! impl_material {
    ($ty:ty) => {
        impl Material for $ty {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }

            fn uuid(&self) -> Uuid {
                self.uuid
            }

            fn name(&self) -> &str {
                &self.name
            }

            fn set_name(&mut self, name: &str) {
                self.name.clear();
                self.name.push_str(name);
            }

            fn transparent(&self) -> bool {
                self.parameters.transparent
            }

            fn set_transparent(&mut self, t: bool) {
                self.parameters.transparent = t;
            }

            fn opacity(&self) -> f32 {
                self.parameters.opacity
            }

            fn set_opacity(&mut self, o: f32) {
                self.parameters.opacity = o;
            }

            fn side(&self) -> Side {
                self.parameters.side
            }

            fn set_side(&mut self, s: Side) {
                self.parameters.side = s;
            }

            fn depth_test(&self) -> bool {
                self.parameters.depth_test
            }

            fn depth_write(&self) -> bool {
                self.parameters.depth_write
            }

            fn blending(&self) -> Blending {
                self.parameters.blending
            }

            fn blend_src(&self) -> BlendingFactor {
                self.parameters.blend_src
            }

            fn blend_dst(&self) -> BlendingFactor {
                self.parameters.blend_dst
            }

            fn blend_equation(&self) -> BlendingEquation {
                self.parameters.blend_equation
            }

            fn alpha_test(&self) -> f32 {
                self.parameters.alpha_test
            }

            fn wireframe(&self) -> bool {
                self.parameters.wireframe
            }

            fn wireframe_line_width(&self) -> f32 {
                self.parameters.wireframe_line_width
            }

            fn vertex_colors(&self) -> bool {
                self.parameters.vertex_colors
            }

            fn flat_shading(&self) -> bool {
                self.parameters.flat_shading
            }

            fn fog(&self) -> bool {
                self.parameters.fog
            }

            fn tone_mapped(&self) -> bool {
                self.parameters.tone_mapped
            }

            fn visible(&self) -> bool {
                self.parameters.visible
            }

            fn color_write(&self) -> bool {
                self.parameters.color_write
            }

            fn precision(&self) -> Option<Precision> {
                self.parameters.precision
            }

            fn polygon_offset(&self) -> bool {
                self.parameters.polygon_offset
            }

            fn polygon_offset_factor(&self) -> f32 {
                self.parameters.polygon_offset_factor
            }

            fn polygon_offset_units(&self) -> f32 {
                self.parameters.polygon_offset_units
            }

            fn clip_shadows(&self) -> bool {
                self.parameters.clip_shadows
            }

            fn shadow_side(&self) -> Option<Side> {
                self.parameters.shadow_side
            }

            fn dithering(&self) -> bool {
                self.parameters.dithering
            }

            fn user_data(&self) -> &Value {
                &self.parameters.user_data
            }

            fn version(&self) -> u32 {
                self.version
            }

            fn needs_update(&mut self) {
                self.version = self.version.wrapping_add(1);
            }

            fn clone_box(&self) -> Box<dyn Material> {
                Box::new(self.clone())
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Shared parameter fields
// ---------------------------------------------------------------------------

/// Defines a `*Parameters` struct with the shared upstream `Material.js`
/// state appended, plus its [`Default`] implementation.
///
/// Every concrete material's parameters struct is generated by this macro so
/// the ~50 fields of the base `Material.js` class (and their upstream
/// defaults) are written exactly once. The invocation lists only the
/// material-specific fields, each with its doc comment and default value:
///
/// ```ignore
/// material_parameters! {
///     /// Parameters for [`MeshBasicMaterial`].
///     MeshBasicMaterialParameters {
///         /// Color of the material (upstream `color`, default `0xffffff`).
///         color: Color = Color::new_hex(0xff_ffff),
///         /// The color map (upstream `map`).
///         map: Option<TextureHandle> = None,
///     }
/// }
/// ```
///
/// The generated struct is `#[repr(C)]`, derives `Clone` + `Debug`, and its
/// `Default` implementation uses the per-field defaults above followed by the
/// upstream base defaults (opacity `1`, side [`Side::Front`], blending
/// [`Blending::Normal`], depth test/write `true`, wireframe `false`, ...).
///
/// # Name requirements
///
/// The expansion references `Color`, `Plane`, `Value`, `Side`, `Blending`,
/// `BlendingFactor`, `BlendingEquation`, `DepthFunc`, `StencilFunc`,
/// `StencilOp`, `Precision`, `CombineOperation`, `NormalMapType`, `Option`,
/// `Vec`, `String`, `bool`, `f32` and `u32`; they must be imported by the
/// invoking module.
macro_rules! material_parameters {
    (
        $(#[$struct_doc:meta])*
        $name:ident {
            $(#[$field_doc:meta] $field:ident : $ty:ty = $default:expr),* $(,)?
        }
    ) => {
        $(#[$struct_doc])*
        #[derive(Clone, Debug)]
        #[repr(C)]
        pub struct $name {
            $(
                #[$field_doc]
                pub $field: $ty,
            )*

            /// Whether the material is transparent (upstream `Material#transparent`, default `false`).
            pub transparent: bool,
            /// The opacity of the material in `[0, 1]` (upstream `Material#opacity`, default `1`).
            pub opacity: f32,
            /// Which faces are rendered (upstream `Material#side`, default [`Side::Front`]).
            pub side: Side,
            /// The blending mode (upstream `Material#blending`, default [`Blending::Normal`]).
            pub blending: Blending,
            /// The source blending factor (upstream `Material#blendSrc`, default [`BlendingFactor::SrcAlpha`]).
            pub blend_src: BlendingFactor,
            /// The destination blending factor (upstream `Material#blendDst`, default [`BlendingFactor::OneMinusSrcAlpha`]).
            pub blend_dst: BlendingFactor,
            /// The blending equation (upstream `Material#blendEquation`, default [`BlendingEquation::Add`]).
            pub blend_equation: BlendingEquation,
            /// The source alpha blending factor, or `None` to use `blend_src`.
            pub blend_src_alpha: Option<BlendingFactor>,
            /// The destination alpha blending factor, or `None` to use `blend_dst`.
            pub blend_dst_alpha: Option<BlendingFactor>,
            /// The alpha blending equation, or `None` to use `blend_equation`.
            pub blend_equation_alpha: Option<BlendingEquation>,
            /// The constant blend color (upstream `Material#blendColor`, default black).
            pub blend_color: Color,
            /// The constant blend alpha (upstream `Material#blendAlpha`, default `0`).
            pub blend_alpha: f32,
            /// The depth comparison function (upstream `Material#depthFunc`, default [`DepthFunc::LessEqual`]).
            pub depth_func: DepthFunc,
            /// Whether the depth test is enabled (upstream `Material#depthTest`, default `true`).
            pub depth_test: bool,
            /// Whether the material writes to the depth buffer (upstream `Material#depthWrite`, default `true`).
            pub depth_write: bool,
            /// The stencil write mask (upstream `Material#stencilWriteMask`, default `0xff`).
            pub stencil_write_mask: u32,
            /// The stencil comparison function (upstream `Material#stencilFunc`, default [`StencilFunc::Always`]).
            pub stencil_func: StencilFunc,
            /// The stencil reference value (upstream `Material#stencilRef`, default `0`).
            pub stencil_ref: u32,
            /// The stencil comparison mask (upstream `Material#stencilFuncMask`, default `0xff`).
            pub stencil_func_mask: u32,
            /// The stencil operation when the comparison fails (upstream `Material#stencilFail`, default [`StencilOp::Keep`]).
            pub stencil_fail: StencilOp,
            /// The stencil operation when the depth test fails (upstream `Material#stencilZFail`, default [`StencilOp::Keep`]).
            pub stencil_z_fail: StencilOp,
            /// The stencil operation when both tests pass (upstream `Material#stencilZPass`, default [`StencilOp::Keep`]).
            pub stencil_z_pass: StencilOp,
            /// Whether stencil operations are performed (upstream `Material#stencilWrite`, default `false`).
            pub stencil_write: bool,
            /// User-defined clipping planes in world space (upstream `Material#clippingPlanes`).
            pub clipping_planes: Option<Vec<Plane>>,
            /// Whether only the intersection of clipping planes is clipped (upstream `Material#clipIntersection`, default `false`).
            pub clip_intersection: bool,
            /// Whether shadows are clipped by the clipping planes (upstream `Material#clipShadows`, default `false`).
            pub clip_shadows: bool,
            /// Which faces cast shadows, or `None` to derive it from `side` (upstream `Material#shadowSide`).
            pub shadow_side: Option<Side>,
            /// Whether the material's color is written (upstream `Material#colorWrite`, default `true`).
            pub color_write: bool,
            /// The shader precision override (upstream `Material#precision`).
            pub precision: Option<Precision>,
            /// Whether polygon offset is enabled (upstream `Material#polygonOffset`, default `false`).
            pub polygon_offset: bool,
            /// The polygon offset scale factor (upstream `Material#polygonOffsetFactor`, default `0`).
            pub polygon_offset_factor: f32,
            /// The polygon offset constant (upstream `Material#polygonOffsetUnits`, default `0`).
            pub polygon_offset_units: f32,
            /// Whether dithering is applied (upstream `Material#dithering`, default `false`).
            pub dithering: bool,
            /// Whether alpha hashed transparency is enabled (upstream `Material#alphaHash`, default `false`).
            pub alpha_hash: bool,
            /// The alpha test threshold (upstream `Material#alphaTest`, default `0`).
            pub alpha_test: f32,
            /// Whether alpha-to-coverage is enabled (upstream `Material#alphaToCoverage`, default `false`).
            pub alpha_to_coverage: bool,
            /// Whether alpha is premultiplied (upstream `Material#premultipliedAlpha`, default `false`).
            pub premultiplied_alpha: bool,
            /// Whether double-sided transparent objects render in a single pass (upstream `Material#forceSinglePass`, default `false`).
            pub force_single_pass: bool,
            /// Whether the material can be overridden by `Scene::override_material` (upstream `Material#allowOverride`, default `true`).
            pub allow_override: bool,
            /// Whether objects using this material are visible (upstream `Material#visible`, default `true`).
            pub visible: bool,
            /// Whether the material is tone mapped (upstream `Material#toneMapped`, default `true`).
            pub tone_mapped: bool,
            /// User-defined data (upstream `Material#userData`, default `{}`).
            pub user_data: Value,
            /// Whether the geometry is rendered as a wireframe (default `false`).
            pub wireframe: bool,
            /// The wireframe thickness (upstream `wireframeLinewidth`, default `1`).
            pub wireframe_line_width: f32,
            /// The wireframe end cap style (upstream `wireframeLinecap`, default `"round"`).
            pub wireframe_line_cap: String,
            /// The wireframe joint style (upstream `wireframeLinejoin`, default `"round"`).
            pub wireframe_line_join: String,
            /// Whether vertex colors are used (upstream `Material#vertexColors`, default `false`).
            pub vertex_colors: bool,
            /// Whether flat shading is used (default `false`).
            pub flat_shading: bool,
            /// Whether the material is affected by fog (default `true`).
            pub fog: bool,
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    $($field: $default,)*
                    transparent: false,
                    opacity: 1.0,
                    side: Side::Front,
                    blending: Blending::Normal,
                    blend_src: BlendingFactor::SrcAlpha,
                    blend_dst: BlendingFactor::OneMinusSrcAlpha,
                    blend_equation: BlendingEquation::Add,
                    blend_src_alpha: None,
                    blend_dst_alpha: None,
                    blend_equation_alpha: None,
                    blend_color: Color::new_hex(0x000000),
                    blend_alpha: 0.0,
                    depth_func: DepthFunc::LessEqual,
                    depth_test: true,
                    depth_write: true,
                    stencil_write_mask: 0xff,
                    stencil_func: StencilFunc::Always,
                    stencil_ref: 0,
                    stencil_func_mask: 0xff,
                    stencil_fail: StencilOp::Keep,
                    stencil_z_fail: StencilOp::Keep,
                    stencil_z_pass: StencilOp::Keep,
                    stencil_write: false,
                    clipping_planes: None,
                    clip_intersection: false,
                    clip_shadows: false,
                    shadow_side: None,
                    color_write: true,
                    precision: None,
                    polygon_offset: false,
                    polygon_offset_factor: 0.0,
                    polygon_offset_units: 0.0,
                    dithering: false,
                    alpha_hash: false,
                    alpha_test: 0.0,
                    alpha_to_coverage: false,
                    premultiplied_alpha: false,
                    force_single_pass: false,
                    allow_override: true,
                    visible: true,
                    tone_mapped: true,
                    user_data: Value::Object(serde_json::Map::new()),
                    wireframe: false,
                    wireframe_line_width: 1.0,
                    wireframe_line_cap: String::from("round"),
                    wireframe_line_join: String::from("round"),
                    vertex_colors: false,
                    flat_shading: false,
                    fog: true,
                }
            }
        }
    };
}

/// Generates inherent `getter` / `setter` accessors for `Copy` parameter
/// fields.
///
/// Each entry is `getter => setter : Type`. Invoked inside a concrete
/// material's `impl` block; the material must have a `parameters` field
/// containing the named fields. (Rust's `macro_rules!` cannot concatenate
/// identifiers, so the setter name is spelled out at the invocation site.)
macro_rules! copy_accessors {
    ($($getter:ident => $setter:ident : $ty:ty),* $(,)?) => {
        $(
            #[doc = concat!("Returns the `", stringify!($getter), "` parameter.")]
            #[must_use]
            pub fn $getter(&self) -> $ty {
                self.parameters.$getter
            }

            #[doc = concat!("Sets the `", stringify!($getter), "` parameter.")]
            pub fn $setter(&mut self, value: $ty) {
                self.parameters.$getter = value;
            }
        )*
    };
}

/// Generates inherent `getter` / `setter` accessors for non-`Copy` parameter
/// fields (returned by reference).
///
/// Each entry is `getter => setter : Type`. Invoked inside a concrete
/// material's `impl` block; the material must have a `parameters` field
/// containing the named fields.
macro_rules! ref_accessors {
    ($($getter:ident => $setter:ident : $ty:ty),* $(,)?) => {
        $(
            #[doc = concat!("Returns a reference to the `", stringify!($getter), "` parameter.")]
            #[must_use]
            pub fn $getter(&self) -> &$ty {
                &self.parameters.$getter
            }

            #[doc = concat!("Sets the `", stringify!($getter), "` parameter.")]
            pub fn $setter(&mut self, value: $ty) {
                self.parameters.$getter = value;
            }
        )*
    };
}

pub(crate) use {
    copy_accessors, impl_material, impl_u32_conversions, material_parameters, ref_accessors,
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::{Color, Plane};

    /// Minimal material exercising the shared macros and the trait.
    #[derive(Clone, Debug)]
    struct TestMaterial {
        uuid: Uuid,
        name: String,
        version: u32,
        parameters: TestParameters,
    }

    material_parameters! {
        /// Parameters of the minimal test material.
        TestParameters {
            /// Diffuse color.
            color: Color = Color::new_hex(0xff_ffff),
        }
    }

    impl TestMaterial {
        fn new() -> Self {
            Self {
                uuid: Uuid::generate(),
                name: String::new(),
                version: 0,
                parameters: TestParameters::default(),
            }
        }
    }

    impl_material!(TestMaterial);

    #[test]
    fn material_trait_defaults() {
        let material = TestMaterial::new();
        assert!(!material.transparent());
        assert_eq!(material.opacity(), 1.0);
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(material.depth_test());
        assert!(material.depth_write());
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        assert!(!material.vertex_colors());
        assert!(!material.flat_shading());
        assert!(material.fog());
        assert!(material.tone_mapped());
        assert!(material.visible());
        assert!(material.color_write());
        assert_eq!(material.precision(), None);
        assert!(!material.polygon_offset());
        assert_eq!(material.polygon_offset_factor(), 0.0);
        assert_eq!(material.polygon_offset_units(), 0.0);
        assert!(!material.clip_shadows());
        assert_eq!(material.shadow_side(), None);
        assert!(!material.dithering());
        assert_eq!(material.alpha_test(), 0.0);
        assert_eq!(material.blend_src(), BlendingFactor::SrcAlpha);
        assert_eq!(material.blend_dst(), BlendingFactor::OneMinusSrcAlpha);
        assert_eq!(material.blend_equation(), BlendingEquation::Add);
        assert_eq!(material.name(), "");
        assert_eq!(material.version(), 0);
        assert_eq!(material.parameters.color, Color::new_hex(0xff_ffff));
        assert!(material.user_data().is_object());
        assert!(material
            .user_data()
            .as_object()
            .is_some_and(serde_json::Map::is_empty));
        // Full base-state defaults.
        assert_eq!(material.parameters.depth_func, DepthFunc::LessEqual);
        assert_eq!(material.parameters.stencil_func, StencilFunc::Always);
        assert_eq!(material.parameters.stencil_write_mask, 0xff);
        assert_eq!(material.parameters.stencil_fail, StencilOp::Keep);
        assert_eq!(material.parameters.blend_color, Color::new_hex(0x000000));
        assert_eq!(material.parameters.wireframe_line_cap, "round");
        assert_eq!(material.parameters.wireframe_line_join, "round");
        assert!(material.parameters.allow_override);
        assert!(!material.parameters.alpha_hash);
        assert!(!material.parameters.premultiplied_alpha);
        assert!(!material.parameters.force_single_pass);
        assert!(!material.parameters.alpha_to_coverage);
        assert!(!material.parameters.clip_intersection);
        assert_eq!(material.parameters.clipping_planes, None);
    }

    #[test]
    fn material_uuid_version_needs_update() {
        let mut a = TestMaterial::new();
        let b = TestMaterial::new();
        assert!(!a.uuid().is_nil());
        assert_ne!(a.uuid(), b.uuid());
        assert_eq!(a.version(), 0);
        a.needs_update();
        assert_eq!(a.version(), 1);
        a.needs_update();
        assert_eq!(a.version(), 2);
        // The counter wraps instead of panicking in debug builds.
        let mut c = TestMaterial::new();
        c.version = u32::MAX;
        c.needs_update();
        assert_eq!(c.version(), 0);
    }

    #[test]
    fn material_transparent_opacity_side() {
        let mut material = TestMaterial::new();
        material.set_transparent(true);
        assert!(material.transparent());
        material.set_opacity(0.25);
        assert_eq!(material.opacity(), 0.25);
        material.set_side(Side::Double);
        assert_eq!(material.side(), Side::Double);
        material.set_side(Side::Back);
        assert_eq!(material.side(), Side::Back);
        material.set_name("hello");
        assert_eq!(material.name(), "hello");
        material.set_name("world");
        assert_eq!(material.name(), "world");
    }

    #[test]
    fn material_blending_factors() {
        let material = TestMaterial::new();
        assert_eq!(material.blend_src(), BlendingFactor::SrcAlpha);
        assert_eq!(material.blend_src().as_u32(), 204);
        assert_eq!(material.blend_dst().as_u32(), 205);
        assert_eq!(material.blend_equation().as_u32(), 100);
        assert_eq!(Blending::Custom.as_u32(), 5);
        assert_eq!(Side::Double.as_u32(), 2);
        // Round trips through the upstream numeric constants.
        assert_eq!(Side::from_u32(1), Side::Back);
        assert_eq!(Side::from_u32(99), Side::Front);
        assert_eq!(
            BlendingFactor::from_u32(214),
            BlendingFactor::OneMinusConstantAlpha
        );
        assert_eq!(BlendingEquation::from_u32(104), BlendingEquation::Max);
        assert_eq!(u32::from(Side::Double), 2);
        assert_eq!(Side::from(2u32), Side::Double);
        assert_eq!(Blending::from(3u32), Blending::Subtractive);
    }

    #[test]
    fn material_depth_test_write() {
        let mut material = TestMaterial::new();
        assert!(material.depth_test());
        assert!(material.depth_write());
        material.parameters.depth_test = false;
        material.parameters.depth_write = false;
        assert!(!material.depth_test());
        assert!(!material.depth_write());
    }

    #[test]
    fn material_wireframe() {
        let mut material = TestMaterial::new();
        assert!(!material.wireframe());
        material.parameters.wireframe = true;
        assert!(material.wireframe());
        material.parameters.wireframe_line_width = 2.5;
        assert_eq!(material.wireframe_line_width(), 2.5);
    }

    #[test]
    fn material_clone_box() {
        let mut material = TestMaterial::new();
        material.set_name("clone-me");
        material.set_opacity(0.5);
        let cloned: Box<dyn Material> = material.clone_box();
        assert_eq!(cloned.name(), "clone-me");
        assert_eq!(cloned.opacity(), 0.5);
        assert_eq!(cloned.uuid(), material.uuid());
        assert!(cloned.is::<TestMaterial>());
        assert!(cloned.downcast_ref::<TestMaterial>().is_some());
        let mut boxed: Box<dyn Material> = material.clone_box();
        if let Some(concrete) = boxed.downcast_mut::<TestMaterial>() {
            concrete.set_opacity(0.75);
        }
        assert_eq!(boxed.opacity(), 0.75);
        assert!(material.as_any().is::<TestMaterial>());
        assert!(material.as_any_mut().is::<TestMaterial>());
    }

    #[test]
    fn uuid_display_from_str_roundtrip() {
        let mut bytes = [0u8; 16];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = index as u8;
        }
        let uuid = Uuid::new(bytes);
        let text = uuid.to_string();
        assert_eq!(text, "00010203-0405-0607-0809-0a0b0c0d0e0f");
        assert_eq!(Uuid::from_str(&text), Ok(uuid));
        assert_eq!(Uuid::from_str("000102030405060708090a0b0c0d0e0f"), Ok(uuid));
        assert_eq!(Uuid::from_str("not-a-uuid"), Err(ParseUuidError));
        assert_eq!(Uuid::from_str("00010203-0405-0607-0809-0a0b0c0d0e0"), Err(ParseUuidError));
        assert_eq!(uuid.as_u128(), u128::from_be_bytes(bytes));
        assert_eq!(Uuid::from_u128(uuid.as_u128()), uuid);
        assert_eq!(uuid.as_bytes(), &bytes);
    }

    #[test]
    fn uuid_generate_unique_and_versioned() {
        let a = Uuid::generate();
        let b = Uuid::generate();
        assert_ne!(a, b);
        assert!(!a.is_nil());
        // RFC 4122 v4: version nibble 4, variant 10xx.
        assert_eq!(a.bytes[6] >> 4, 4);
        assert_eq!(a.bytes[8] >> 6, 0b10);
        assert_eq!(Uuid::NIL, Uuid::default());
        assert!(Uuid::NIL.is_nil());
        assert!(Uuid::NIL.is_nil());
    }

    #[test]
    fn enum_numeric_parity() {
        assert_eq!(DepthFunc::LessEqual.as_u32(), 3);
        assert_eq!(StencilFunc::Always.as_u32(), 519);
        assert_eq!(StencilOp::Keep.as_u32(), 7680);
        assert_eq!(StencilOp::Invert.as_u32(), 5386);
        assert_eq!(FrontFace::Cw.as_u32(), 0x0900);
        assert_eq!(FrontFace::Ccw.as_u32(), 0x0901);
        assert_eq!(CullFace::Back.as_u32(), 1);
        assert_eq!(CombineOperation::Mix.as_u32(), 1);
        assert_eq!(NormalMapType::ObjectSpace.as_u32(), 1);
        assert_eq!(Precision::High.as_str(), "highp");
        assert_eq!(Precision::Medium.as_str(), "mediump");
        assert_eq!(Precision::Low.as_str(), "lowp");
        // Defaults.
        assert_eq!(Side::default(), Side::Front);
        assert_eq!(Blending::default(), Blending::Normal);
        assert_eq!(BlendingFactor::default(), BlendingFactor::SrcAlpha);
        assert_eq!(BlendingEquation::default(), BlendingEquation::Add);
        assert_eq!(DepthFunc::default(), DepthFunc::LessEqual);
        assert_eq!(StencilFunc::default(), StencilFunc::Always);
        assert_eq!(StencilOp::default(), StencilOp::Keep);
        assert_eq!(FrontFace::default(), FrontFace::Ccw);
        assert_eq!(CullFace::default(), CullFace::None);
        assert_eq!(CombineOperation::default(), CombineOperation::Multiply);
        assert_eq!(NormalMapType::default(), NormalMapType::TangentSpace);
    }

    #[test]
    fn base_fields_are_public_and_mutable() {
        let mut parameters = TestParameters {
            clipping_planes: Some(vec![Plane {
                normal: three_math::Vector3::new(0.0, 1.0, 0.0),
                constant: -1.0,
            }]),
            ..Default::default()
        };
        assert_eq!(parameters.clipping_planes.as_ref().map_or(0, Vec::len), 1);
        parameters.user_data = serde_json::json!({"key": 1});
        assert_eq!(parameters.user_data["key"], 1);
        parameters.side = Side::Double;
        assert_eq!(parameters.side, Side::Double);
    }
}
