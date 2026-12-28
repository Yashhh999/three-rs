//! Color management: color spaces, transfer functions and conversions.
//!
//! 1:1 port of Three.js r188
//! [`ColorManagement.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/ColorManagement.js).
//!
//! Three.js stores every [`Color`](crate::Color) in the *working color space*,
//! which defaults to `LinearSRGBColorSpace` (`'srgb-linear'` in r188). Inputs
//! that conventionally use sRGB (hexadecimal triplets, CSS strings, X11 color
//! names) are converted to the working space automatically.
//!
//! The upstream implementation is a singleton object with mutable global state
//! (`enabled`, `workingColorSpace` and the `spaces` registry). Rust cannot
//! mutate a `static` without `unsafe`, so the state lives in a
//! [`OnceLock`]`<`[`RwLock`]`<...>>`. Reads and writes are therefore
//! thread-safe and do not require `unsafe` (the workspace denies it).
//!
//! ## r188 naming notes
//!
//! * `LinearSRGBColorSpace` is the string `'srgb-linear'` (it was
//!   `'linear-srgb'` in older releases). [`ColorSpace::LinearSrgb`] is the
//!   canonical Rust spelling; [`ColorSpace::SrgbLinear`] is kept as an alias
//!   variant because the frozen contract lists both.
//! * `SRGBTransfer` is the string `'srgb'` (it was `'sRGB'` in older releases).
//! * r188 only defines two transfer functions: `LinearTransfer` and
//!   `SRGBTransfer`.
//! * r188 only defines two color spaces: `SRGBColorSpace` and
//!   `LinearSRGBColorSpace` (plus the empty `NoColorSpace`).
//!
//! The upstream constants are copied verbatim from `ColorManagement.js` and are
//! deliberately written with full precision, so the two clippy lints below are
//! allowed for this module.
//!
//! Mutating methods return `&mut Color` for Three.js-style chaining; the return
//! value is frequently discarded on purpose, so `unused_results` is allowed.
#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp,
    unused_results
)]

use crate::color::Color;
use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Linear sRGB (REC709, D65) to XYZ, column-major.
///
/// Upstream `LINEAR_REC709_TO_XYZ = new Matrix3().set(...)`.
const LINEAR_REC709_TO_XYZ: [f32; 9] = [
    0.4123908, 0.3575843, 0.1804808, 0.2126390, 0.7151687, 0.0721923, 0.0193308, 0.1191948,
    0.9505322,
];

/// XYZ to linear sRGB (REC709, D65), column-major.
///
/// Upstream `XYZ_TO_LINEAR_REC709 = new Matrix3().set(...)`.
const XYZ_TO_LINEAR_REC709: [f32; 9] = [
    3.2409699, -1.5373832, -0.4986108, -0.9692436, 1.8759675, 0.0415551, 0.0556301, -0.2039770,
    1.0569715,
];

/// REC709 chromaticity coordinates `[rx, ry, gx, gy, bx, by]`.
const REC709_PRIMARIES: [f32; 6] = [0.640, 0.330, 0.300, 0.600, 0.150, 0.060];

/// REC709 luminance coefficients `[r, g, b]`.
const REC709_LUMINANCE_COEFFICIENTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// D65 reference white `[x, y]`.
const D65: [f32; 2] = [0.3127, 0.3290];

/// A color space identifier.
///
/// This is the Rust equivalent of the string constants exported by Three.js
/// `constants.js` (`SRGBColorSpace`, `LinearSRGBColorSpace`, `NoColorSpace`).
///
/// | Variant | Upstream string | Meaning |
/// | --- | --- | --- |
/// | [`Srgb`](Self::Srgb) | `'srgb'` | sRGB (gamma-encoded) |
/// | [`LinearSrgb`](Self::LinearSrgb) | `'srgb-linear'` | linear sRGB (default working space) |
/// | [`SrgbLinear`](Self::SrgbLinear) | `'srgb-linear'` | alias of [`LinearSrgb`](Self::LinearSrgb) |
/// | [`NoColorSpace`](Self::NoColorSpace) | `''` | no color space (falsy in JS) |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ColorSpace {
    /// Linear sRGB, the default working color space (`'srgb-linear'`).
    #[default]
    LinearSrgb = 0,
    /// sRGB, gamma-encoded (`'srgb'`).
    Srgb = 1,
    /// Alias of [`LinearSrgb`](Self::LinearSrgb) kept for contract parity.
    SrgbLinear = 2,
    /// No color space (`''`). Falsy in JavaScript, so conversions are skipped.
    NoColorSpace = 3,
}

#[allow(unsafe_code)]
// SAFETY: `ColorSpace` is a `#[repr(u8)]` fieldless enum and discriminant `0`
// (`LinearSrgb`) is a valid value, so an all-zero bit pattern is a valid
// `ColorSpace`. (bytemuck intentionally does not implement `Pod`/`AnyBitPattern`
// for enums because other discriminants would be invalid.)
unsafe impl bytemuck::Zeroable for ColorSpace {}

impl ColorSpace {
    /// sRGB (`'srgb'`).
    pub const SRGB: ColorSpace = ColorSpace::Srgb;
    /// Linear sRGB (`'srgb-linear'`).
    pub const LINEAR_SRGB: ColorSpace = ColorSpace::LinearSrgb;
    /// Alias of [`LINEAR_SRGB`](Self::LINEAR_SRGB).
    pub const SRGB_LINEAR: ColorSpace = ColorSpace::SrgbLinear;
    /// No color space (`''`).
    pub const NO_COLOR_SPACE: ColorSpace = ColorSpace::NoColorSpace;

    /// Returns the upstream string identifier (`'srgb'`, `'srgb-linear'`, `''`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ColorSpace::Srgb => "srgb",
            ColorSpace::LinearSrgb | ColorSpace::SrgbLinear => "srgb-linear",
            ColorSpace::NoColorSpace => "",
        }
    }

    /// Returns `true` for [`LinearSrgb`](Self::LinearSrgb) and
    /// [`SrgbLinear`](Self::SrgbLinear).
    #[must_use]
    pub const fn is_linear_srgb(self) -> bool {
        matches!(self, ColorSpace::LinearSrgb | ColorSpace::SrgbLinear)
    }

    /// Returns `true` for [`Srgb`](Self::Srgb).
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(self, ColorSpace::Srgb)
    }

    /// Returns `true` for [`NoColorSpace`](Self::NoColorSpace).
    #[must_use]
    pub const fn is_no_color_space(self) -> bool {
        matches!(self, ColorSpace::NoColorSpace)
    }
}

impl std::fmt::Display for ColorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by [`ColorSpace::from_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorSpaceParseError;

impl std::fmt::Display for ColorSpaceParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid color space identifier")
    }
}

impl std::error::Error for ColorSpaceParseError {}

impl std::str::FromStr for ColorSpace {
    type Err = ColorSpaceParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "srgb" => Ok(ColorSpace::Srgb),
            "srgb-linear" | "linear-srgb" => Ok(ColorSpace::LinearSrgb),
            "" => Ok(ColorSpace::NoColorSpace),
            _ => Err(ColorSpaceParseError),
        }
    }
}

/// A transfer function (upstream `LinearTransfer` / `SRGBTransfer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TransferFunction {
    /// Linear transfer (`'linear'`).
    #[default]
    Linear = 0,
    /// sRGB transfer (`'srgb'`).
    Srgb = 1,
}

#[allow(unsafe_code)]
// SAFETY: `TransferFunction` is a `#[repr(u8)]` fieldless enum and discriminant
// `0` (`Linear`) is a valid value, so an all-zero bit pattern is valid.
unsafe impl bytemuck::Zeroable for TransferFunction {}

impl TransferFunction {
    /// Returns the upstream string identifier (`'linear'` or `'srgb'`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            TransferFunction::Linear => "linear",
            TransferFunction::Srgb => "srgb",
        }
    }
}

impl std::fmt::Display for TransferFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A complete color space definition (upstream `ColorManagement.spaces[...]`).
///
/// All matrices are stored **column-major** in the same layout as
/// [`Matrix3`](crate::Matrix3) (`elements[0..3]` is column 0), matching the
/// upstream `Matrix3::set` argument order.
///
/// The two optional configuration fields use [`ColorSpace::NoColorSpace`] as
/// the "not defined" sentinel (Rust has no `Option` in a `Zeroable` type
/// without a niche).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorSpaceDefinition {
    /// Chromaticity coordinates `[rx, ry, gx, gy, bx, by]`.
    pub primaries: [f32; 6],
    /// Reference white `[x, y]`.
    pub white_point: [f32; 2],
    /// Transfer function.
    pub transfer: TransferFunction,
    /// RGB to XYZ transform, column-major.
    pub to_xyz: [f32; 9],
    /// XYZ to RGB transform, column-major.
    pub from_xyz: [f32; 9],
    /// RGB luminance coefficients `[r, g, b]`.
    pub luminance_coefficients: [f32; 3],
    /// Upstream `workingColorSpaceConfig.unpackColorSpace`;
    /// [`ColorSpace::NoColorSpace`] means "not defined".
    pub unpack_color_space: ColorSpace,
    /// Upstream `outputColorSpaceConfig.drawingBufferColorSpace`;
    /// [`ColorSpace::NoColorSpace`] means "not defined".
    pub drawing_buffer_color_space: ColorSpace,
}

#[allow(unsafe_code)]
// SAFETY: Every field is `Zeroable` (`[f32; N]`, `bool`-free, and the enums
// have a zero discriminant), so an all-zero `ColorSpaceDefinition` is valid.
unsafe impl bytemuck::Zeroable for ColorSpaceDefinition {}

impl ColorSpaceDefinition {
    /// Builds the built-in linear sRGB definition.
    #[must_use]
    pub const fn linear_srgb() -> Self {
        Self {
            primaries: REC709_PRIMARIES,
            white_point: D65,
            transfer: TransferFunction::Linear,
            to_xyz: LINEAR_REC709_TO_XYZ,
            from_xyz: XYZ_TO_LINEAR_REC709,
            luminance_coefficients: REC709_LUMINANCE_COEFFICIENTS,
            unpack_color_space: ColorSpace::Srgb,
            drawing_buffer_color_space: ColorSpace::Srgb,
        }
    }

    /// Builds the built-in sRGB definition.
    #[must_use]
    pub const fn srgb() -> Self {
        Self {
            primaries: REC709_PRIMARIES,
            white_point: D65,
            transfer: TransferFunction::Srgb,
            to_xyz: LINEAR_REC709_TO_XYZ,
            from_xyz: XYZ_TO_LINEAR_REC709,
            luminance_coefficients: REC709_LUMINANCE_COEFFICIENTS,
            unpack_color_space: ColorSpace::NoColorSpace,
            drawing_buffer_color_space: ColorSpace::Srgb,
        }
    }
}

/// The precomputed result of [`ColorManagement::get_conversion`].
///
/// Mirrors the sequence performed by the upstream `convert` function:
/// 1. apply the source transfer function (sRGB → linear),
/// 2. if the gamuts differ, apply `to_xyz` then `from_xyz`,
/// 3. apply the target transfer function (linear → sRGB).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorConversion {
    /// Transfer function of the source space.
    pub source_transfer: TransferFunction,
    /// Transfer function of the target space.
    pub target_transfer: TransferFunction,
    /// Source-space RGB → XYZ, column-major.
    pub to_xyz: [f32; 9],
    /// Target-space XYZ → RGB, column-major.
    pub from_xyz: [f32; 9],
    /// `true` when both spaces share primaries and white point (no matrix
    /// multiplication is needed).
    pub same_gamut: bool,
}

#[allow(unsafe_code)]
// SAFETY: Every field is `Zeroable` (`[f32; N]`, `bool` and zero-discriminant
// enums), so an all-zero `ColorConversion` is valid.
unsafe impl bytemuck::Zeroable for ColorConversion {}

/// Global color-management state, mirroring the upstream singleton object.
#[derive(Debug)]
struct ColorManagementState {
    enabled: bool,
    working_color_space: ColorSpace,
    spaces: BTreeMap<ColorSpace, ColorSpaceDefinition>,
}

impl ColorManagementState {
    fn new() -> Self {
        let mut spaces = BTreeMap::new();
        spaces.insert(ColorSpace::LinearSrgb, ColorSpaceDefinition::linear_srgb());
        spaces.insert(ColorSpace::Srgb, ColorSpaceDefinition::srgb());
        // `SrgbLinear` is an alias variant: keep the registry complete so
        // `get_color_space` never returns `None` for it.
        spaces.insert(ColorSpace::SrgbLinear, ColorSpaceDefinition::linear_srgb());
        Self {
            enabled: true,
            working_color_space: ColorSpace::LinearSrgb,
            spaces,
        }
    }
}

static MANAGEMENT: OnceLock<RwLock<ColorManagementState>> = OnceLock::new();

fn state() -> &'static RwLock<ColorManagementState> {
    MANAGEMENT.get_or_init(|| RwLock::new(ColorManagementState::new()))
}

fn read_state() -> RwLockReadGuard<'static, ColorManagementState> {
    state()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write_state() -> RwLockWriteGuard<'static, ColorManagementState> {
    state()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Color-management singleton (upstream `ColorManagement`).
///
/// All methods are associated functions; the type is never instantiated.
///
/// ```
/// use three_math::{Color, ColorManagement, ColorSpace};
///
/// assert_eq!(ColorManagement::working_color_space(), ColorSpace::LinearSrgb);
///
/// let mut c = Color::new_rgb(0.5, 0.5, 0.5);
/// ColorManagement::from_working_color_space(&mut c, ColorSpace::Srgb);
/// assert!((c.r - 0.735_360_6).abs() < 1e-6);
/// ```
pub struct ColorManagement;

impl ColorManagement {
    /// Returns `true` when color management is enabled (default `true`).
    ///
    /// When disabled, [`convert_color_space`](Self::convert_color_space) is a
    /// no-op.
    #[must_use]
    pub fn enabled() -> bool {
        read_state().enabled
    }

    /// Enables or disables color management.
    pub fn set_enabled(enabled: bool) {
        write_state().enabled = enabled;
    }

    /// Returns the current working color space (default
    /// [`LinearSrgb`](ColorSpace::LinearSrgb)).
    #[must_use]
    pub fn working_color_space() -> ColorSpace {
        read_state().working_color_space
    }

    /// Sets the working color space.
    pub fn set_working_color_space(space: ColorSpace) {
        write_state().working_color_space = space;
    }

    /// Returns the definition of `space`, or `None` when it is not registered
    /// (upstream `ColorManagement.spaces[colorSpace]`).
    #[must_use]
    pub fn get_color_space(space: ColorSpace) -> Option<ColorSpaceDefinition> {
        read_state().spaces.get(&space).copied()
    }

    /// Registers or replaces the definition of `space` (upstream `define`).
    pub fn set_color_space(space: ColorSpace, definition: ColorSpaceDefinition) {
        write_state().spaces.insert(space, definition);
    }

    /// Registers several color spaces at once (upstream `define`).
    pub fn define(spaces: &[(ColorSpace, ColorSpaceDefinition)]) {
        let mut state = write_state();
        for (space, definition) in spaces {
            state.spaces.insert(*space, *definition);
        }
    }

    /// Converts `color` from `source` to `target` in place.
    ///
    /// Mirrors the upstream `convert` function, including the early-out when
    /// color management is disabled, when the spaces are equal, or when either
    /// space is [`NoColorSpace`](ColorSpace::NoColorSpace).
    pub fn convert_color_space(
        color: &mut Color,
        source_color_space: ColorSpace,
        target_color_space: ColorSpace,
    ) -> &mut Color {
        if !Self::enabled()
            || source_color_space == target_color_space
            || source_color_space == ColorSpace::NoColorSpace
            || target_color_space == ColorSpace::NoColorSpace
        {
            return color;
        }

        let Some(conversion) = Self::get_conversion(source_color_space, target_color_space) else {
            return color;
        };

        if conversion.source_transfer == TransferFunction::Srgb {
            color.r = srgb_to_linear(color.r);
            color.g = srgb_to_linear(color.g);
            color.b = srgb_to_linear(color.b);
        }

        if !conversion.same_gamut {
            color.apply_matrix3(&conversion.to_xyz);
            color.apply_matrix3(&conversion.from_xyz);
        }

        if conversion.target_transfer == TransferFunction::Srgb {
            color.r = linear_to_srgb(color.r);
            color.g = linear_to_srgb(color.g);
            color.b = linear_to_srgb(color.b);
        }

        color
    }

    /// Functional variant of [`convert_color_space`](Self::convert_color_space).
    #[must_use]
    pub fn convert(
        color: Color,
        source_color_space: ColorSpace,
        target_color_space: ColorSpace,
    ) -> Color {
        let mut color = color;
        Self::convert_color_space(&mut color, source_color_space, target_color_space);
        color
    }

    /// Converts `color` from `source_color_space` to the working color space.
    ///
    /// Upstream `colorSpaceToWorking`.
    pub fn to_working_color_space(color: &mut Color, source_color_space: ColorSpace) -> &mut Color {
        let working = Self::working_color_space();
        Self::convert_color_space(color, source_color_space, working)
    }

    /// Converts `color` from the working color space to `target_color_space`.
    ///
    /// Upstream `workingToColorSpace`.
    pub fn from_working_color_space(
        color: &mut Color,
        target_color_space: ColorSpace,
    ) -> &mut Color {
        let working = Self::working_color_space();
        Self::convert_color_space(color, working, target_color_space)
    }

    /// Alias of [`to_working_color_space`](Self::to_working_color_space).
    pub fn color_space_to_working(color: &mut Color, source_color_space: ColorSpace) -> &mut Color {
        Self::to_working_color_space(color, source_color_space)
    }

    /// Alias of [`from_working_color_space`](Self::from_working_color_space).
    pub fn working_to_color_space(color: &mut Color, target_color_space: ColorSpace) -> &mut Color {
        Self::from_working_color_space(color, target_color_space)
    }

    /// Returns the precomputed conversion between two spaces, or `None` when
    /// either space is not registered.
    #[must_use]
    pub fn get_conversion(
        source_color_space: ColorSpace,
        target_color_space: ColorSpace,
    ) -> Option<ColorConversion> {
        let source = Self::get_color_space(source_color_space)?;
        let target = Self::get_color_space(target_color_space)?;
        Some(ColorConversion {
            source_transfer: source.transfer,
            target_transfer: target.transfer,
            to_xyz: source.to_xyz,
            from_xyz: target.from_xyz,
            same_gamut: Self::equals_gamut(source_color_space, target_color_space),
        })
    }

    /// Returns the composite `fromXYZ[target] * toXYZ[source]` matrix,
    /// column-major (upstream `_getMatrix`).
    #[must_use]
    pub fn get_matrix(
        source_color_space: ColorSpace,
        target_color_space: ColorSpace,
    ) -> Option<[f32; 9]> {
        let source = Self::get_color_space(source_color_space)?;
        let target = Self::get_color_space(target_color_space)?;
        Some(matrix3_multiply(&target.from_xyz, &source.to_xyz))
    }

    /// Returns the primaries of `space` (upstream `getPrimaries`).
    #[must_use]
    pub fn get_primaries(space: ColorSpace) -> Option<[f32; 6]> {
        Some(Self::get_color_space(space)?.primaries)
    }

    /// Returns the transfer function of `space`.
    ///
    /// [`NoColorSpace`](ColorSpace::NoColorSpace) returns
    /// [`Linear`](TransferFunction::Linear), matching upstream `getTransfer`.
    /// Unknown spaces also return [`Linear`](TransferFunction::Linear) instead
    /// of throwing.
    #[must_use]
    pub fn get_transfer(space: ColorSpace) -> TransferFunction {
        if space == ColorSpace::NoColorSpace {
            return TransferFunction::Linear;
        }
        Self::get_color_space(space)
            .map_or(TransferFunction::Linear, |definition| definition.transfer)
    }

    /// Returns the luminance coefficients of `space` (upstream
    /// `getLuminanceCoefficients`).
    #[must_use]
    pub fn get_luminance_coefficients(space: ColorSpace) -> Option<[f32; 3]> {
        Some(Self::get_color_space(space)?.luminance_coefficients)
    }

    /// Returns the tone-mapping mode of `space` (upstream `getToneMappingMode`).
    ///
    /// No built-in space defines `outputColorSpaceConfig.toneMappingMode`, so
    /// this always returns `"standard"`.
    #[must_use]
    pub fn get_tone_mapping_mode(_space: ColorSpace) -> &'static str {
        "standard"
    }

    /// Returns the drawing-buffer color space of `space` (upstream
    /// `_getDrawingBufferColorSpace`).
    #[must_use]
    pub fn get_drawing_buffer_color_space(space: ColorSpace) -> Option<ColorSpace> {
        let definition = Self::get_color_space(space)?;
        if definition.drawing_buffer_color_space == ColorSpace::NoColorSpace {
            None
        } else {
            Some(definition.drawing_buffer_color_space)
        }
    }

    /// Returns the unpack color space of `space` (upstream `_getUnpackColorSpace`).
    #[must_use]
    pub fn get_unpack_color_space(space: ColorSpace) -> Option<ColorSpace> {
        let definition = Self::get_color_space(space)?;
        if definition.unpack_color_space == ColorSpace::NoColorSpace {
            None
        } else {
            Some(definition.unpack_color_space)
        }
    }

    /// Returns `true` when two spaces share primaries, white point and transfer
    /// function (upstream `equals`).
    #[must_use]
    pub fn equals(a: ColorSpace, b: ColorSpace) -> bool {
        let (Some(a), Some(b)) = (Self::get_color_space(a), Self::get_color_space(b)) else {
            return false;
        };
        a.primaries == b.primaries && a.white_point == b.white_point && a.transfer == b.transfer
    }

    /// Returns `true` when two spaces share primaries and white point, ignoring
    /// the transfer function (upstream `equalsGamut`).
    ///
    /// Upstream compares the `primaries` / `whitePoint` arrays by reference;
    /// this port compares them by value, which is equivalent for the built-in
    /// spaces and more useful for user-defined ones.
    #[must_use]
    pub fn equals_gamut(a: ColorSpace, b: ColorSpace) -> bool {
        let (Some(a), Some(b)) = (Self::get_color_space(a), Self::get_color_space(b)) else {
            return false;
        };
        a.primaries == b.primaries && a.white_point == b.white_point
    }

    /// sRGB → linear sRGB (upstream `SRGBToLinear`).
    #[must_use]
    pub fn srgb_to_linear(c: f32) -> f32 {
        srgb_to_linear(c)
    }

    /// Linear sRGB → sRGB (upstream `LinearToSRGB`).
    #[must_use]
    pub fn linear_to_srgb(c: f32) -> f32 {
        linear_to_srgb(c)
    }
}

/// sRGB → linear sRGB (upstream `SRGBToLinear`).
///
/// ```
/// use three_math::color_management::srgb_to_linear;
/// assert!((srgb_to_linear(0.5) - 0.214_041_14).abs() < 1e-6);
/// ```
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    // Evaluate in f64 to match `Math.pow` as closely as possible, then round
    // once to f32.
    let c = c as f64;
    let value = if c < 0.04045 {
        c * 0.0773993808
    } else {
        (c * 0.9478672986 + 0.0521327014).powf(2.4)
    };
    value as f32
}

/// Linear sRGB → sRGB (upstream `LinearToSRGB`).
///
/// ```
/// use three_math::color_management::linear_to_srgb;
/// assert!((linear_to_srgb(0.5) - 0.735_360_64).abs() < 1e-6);
/// ```
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c as f64;
    let value = if c < 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(0.41666) - 0.055
    };
    value as f32
}

#[cfg(test)]
impl ColorManagement {
    /// Restores the built-in color spaces, the default working space and the
    /// enabled flag. Test-only helper.
    pub fn reset_for_tests() {
        *write_state() = ColorManagementState::new();
    }
}

/// Serializes every test that touches the global color-management state.
///
/// Shared with [`crate::color`]'s tests so that color tests cannot observe a
/// transient working space while another test mutates it.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Multiplies two column-major 3×3 matrices (`a * b`).
#[must_use]
fn matrix3_multiply(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for col in 0..3 {
        for row in 0..3 {
            let mut sum = 0.0_f32;
            for k in 0..3 {
                sum += a[k * 3 + row] * b[col * 3 + k];
            }
            out[col * 3 + row] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn near(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn color_management_working_color_space() {
        let _g = lock();
        ColorManagement::reset_for_tests();
        assert!(ColorManagement::enabled());
        assert_eq!(
            ColorManagement::working_color_space(),
            ColorSpace::LinearSrgb
        );
        assert_eq!(ColorSpace::LinearSrgb.as_str(), "srgb-linear");
        assert_eq!(ColorSpace::Srgb.as_str(), "srgb");
        assert_eq!(ColorSpace::NoColorSpace.as_str(), "");

        ColorManagement::set_working_color_space(ColorSpace::Srgb);
        assert_eq!(ColorManagement::working_color_space(), ColorSpace::Srgb);
        ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);
        assert_eq!(
            ColorManagement::working_color_space(),
            ColorSpace::LinearSrgb
        );

        ColorManagement::set_enabled(false);
        assert!(!ColorManagement::enabled());
        ColorManagement::set_enabled(true);
        assert!(ColorManagement::enabled());
        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_management_convert_color_space() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        // sRGB -> linear sRGB
        let mut c = Color::new_rgb(0.2, 0.4, 0.6);
        ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::LinearSrgb);
        assert!(near(c.r, 0.033104766, 1e-6));
        assert!(near(c.g, 0.13286832, 1e-6));
        assert!(near(c.b, 0.31854678, 1e-6));

        // linear sRGB -> sRGB
        let mut c = Color::new_rgb(0.2, 0.4, 0.6);
        ColorManagement::convert_color_space(&mut c, ColorSpace::LinearSrgb, ColorSpace::Srgb);
        assert!(near(c.r, 0.48453499, 1e-6));
        assert!(near(c.g, 0.66518948, 1e-6));
        assert!(near(c.b, 0.79774064, 1e-6));

        // same space: no-op
        let mut c = Color::new_rgb(0.2, 0.4, 0.6);
        ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::Srgb);
        assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));

        // NoColorSpace: no-op
        let mut c = Color::new_rgb(0.2, 0.4, 0.6);
        ColorManagement::convert_color_space(&mut c, ColorSpace::NoColorSpace, ColorSpace::Srgb);
        assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));

        // disabled: no-op
        ColorManagement::set_enabled(false);
        let mut c = Color::new_rgb(0.2, 0.4, 0.6);
        ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::LinearSrgb);
        assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));
        ColorManagement::set_enabled(true);

        // functional variant
        let c = ColorManagement::convert(
            Color::new_rgb(0.2, 0.4, 0.6),
            ColorSpace::Srgb,
            ColorSpace::LinearSrgb,
        );
        assert!(near(c.r, 0.033104766, 1e-6));

        // working-space helpers. The sRGB round-trip uses the truncated
        // 0.41666 exponent, so 0x808080 comes back as 0.5019665 (matching the
        // JS reference) rather than 0.5019608.
        let mut c = Color::new_hex(0x808080);
        ColorManagement::from_working_color_space(&mut c, ColorSpace::Srgb);
        assert!(near(c.r, 0.5019665, 1e-5));
        let mut c = Color::new_rgb(0.5019608, 0.5019608, 0.5019608);
        ColorManagement::to_working_color_space(&mut c, ColorSpace::Srgb);
        assert!(near(c.r, 0.2158605, 1e-6));

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_management_spaces() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        assert!(ColorManagement::get_color_space(ColorSpace::Srgb).is_some());
        assert!(ColorManagement::get_color_space(ColorSpace::LinearSrgb).is_some());
        assert!(ColorManagement::get_color_space(ColorSpace::SrgbLinear).is_some());
        assert!(ColorManagement::get_color_space(ColorSpace::NoColorSpace).is_none());

        assert_eq!(
            ColorManagement::get_primaries(ColorSpace::Srgb),
            Some([0.640, 0.330, 0.300, 0.600, 0.150, 0.060])
        );
        assert_eq!(
            ColorManagement::get_luminance_coefficients(ColorSpace::Srgb),
            Some([0.2126, 0.7152, 0.0722])
        );
        assert_eq!(
            ColorManagement::get_transfer(ColorSpace::Srgb),
            TransferFunction::Srgb
        );
        assert_eq!(
            ColorManagement::get_transfer(ColorSpace::LinearSrgb),
            TransferFunction::Linear
        );
        assert_eq!(
            ColorManagement::get_transfer(ColorSpace::NoColorSpace),
            TransferFunction::Linear
        );

        assert!(ColorManagement::equals(ColorSpace::Srgb, ColorSpace::Srgb));
        assert!(!ColorManagement::equals(
            ColorSpace::Srgb,
            ColorSpace::LinearSrgb
        ));
        assert!(ColorManagement::equals_gamut(
            ColorSpace::Srgb,
            ColorSpace::LinearSrgb
        ));
        assert!(!ColorManagement::equals_gamut(
            ColorSpace::Srgb,
            ColorSpace::NoColorSpace
        ));

        assert_eq!(
            ColorManagement::get_drawing_buffer_color_space(ColorSpace::Srgb),
            Some(ColorSpace::Srgb)
        );
        assert_eq!(
            ColorManagement::get_drawing_buffer_color_space(ColorSpace::LinearSrgb),
            Some(ColorSpace::Srgb)
        );
        assert_eq!(
            ColorManagement::get_unpack_color_space(ColorSpace::LinearSrgb),
            Some(ColorSpace::Srgb)
        );
        assert_eq!(
            ColorManagement::get_unpack_color_space(ColorSpace::Srgb),
            None
        );

        assert_eq!(
            ColorManagement::get_tone_mapping_mode(ColorSpace::Srgb),
            "standard"
        );

        // The composite matrix between two spaces with identical gamuts is the
        // identity (up to floating point noise).
        let m = ColorManagement::get_matrix(ColorSpace::Srgb, ColorSpace::LinearSrgb).unwrap();
        for (i, expected) in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
        {
            assert!(near(m[i], expected, 1e-5), "m[{i}] = {}", m[i]);
        }

        // Custom space registration.
        let custom = ColorSpaceDefinition {
            primaries: [0.64, 0.33, 0.3, 0.6, 0.15, 0.06],
            white_point: [0.3127, 0.329],
            transfer: TransferFunction::Srgb,
            to_xyz: LINEAR_REC709_TO_XYZ,
            from_xyz: XYZ_TO_LINEAR_REC709,
            luminance_coefficients: REC709_LUMINANCE_COEFFICIENTS,
            unpack_color_space: ColorSpace::NoColorSpace,
            drawing_buffer_color_space: ColorSpace::NoColorSpace,
        };
        ColorManagement::set_color_space(ColorSpace::SrgbLinear, custom);
        assert_eq!(
            ColorManagement::get_color_space(ColorSpace::SrgbLinear)
                .unwrap()
                .transfer,
            TransferFunction::Srgb
        );
        ColorManagement::define(&[(ColorSpace::SrgbLinear, ColorSpaceDefinition::linear_srgb())]);
        assert_eq!(
            ColorManagement::get_color_space(ColorSpace::SrgbLinear)
                .unwrap()
                .transfer,
            TransferFunction::Linear
        );

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_management_conversion_struct() {
        let _g = lock();
        ColorManagement::reset_for_tests();
        let conv =
            ColorManagement::get_conversion(ColorSpace::Srgb, ColorSpace::LinearSrgb).unwrap();
        assert_eq!(conv.source_transfer, TransferFunction::Srgb);
        assert_eq!(conv.target_transfer, TransferFunction::Linear);
        assert!(conv.same_gamut);
        assert_eq!(conv.to_xyz, LINEAR_REC709_TO_XYZ);
        assert_eq!(conv.from_xyz, XYZ_TO_LINEAR_REC709);
        assert!(
            ColorManagement::get_conversion(ColorSpace::NoColorSpace, ColorSpace::Srgb).is_none()
        );
        ColorManagement::reset_for_tests();
    }

    #[test]
    fn srgb_linear_roundtrip() {
        let _g = lock();
        for &c in &[0.0_f32, 0.0031308, 0.04045, 0.5, 1.0, 2.0] {
            let back = linear_to_srgb(srgb_to_linear(c));
            // The truncated 0.41666 exponent is not the exact inverse of 2.4,
            // so the round-trip error grows with the magnitude of `c`.
            assert!(near(back, c, 1e-4), "c = {c}: back = {back}");
        }
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(srgb_to_linear(1.0), 1.0);
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert_eq!(linear_to_srgb(1.0), 1.0);
        assert!(near(srgb_to_linear(0.5), 0.21404114, 1e-6));
        assert!(near(linear_to_srgb(0.5), 0.73536064, 1e-6));
        assert!(near(srgb_to_linear(0.04045), 0.0031308073, 1e-6));
        assert!(near(linear_to_srgb(0.0031308), 0.040453577, 1e-6));
    }

    #[test]
    fn color_space_parsing() {
        assert_eq!("srgb".parse::<ColorSpace>(), Ok(ColorSpace::Srgb));
        assert_eq!(
            "srgb-linear".parse::<ColorSpace>(),
            Ok(ColorSpace::LinearSrgb)
        );
        assert_eq!(
            "linear-srgb".parse::<ColorSpace>(),
            Ok(ColorSpace::LinearSrgb)
        );
        assert_eq!("".parse::<ColorSpace>(), Ok(ColorSpace::NoColorSpace));
        assert!("nope".parse::<ColorSpace>().is_err());
        assert_eq!(ColorSpace::Srgb.to_string(), "srgb");
        assert_eq!(ColorSpace::LinearSrgb.to_string(), "srgb-linear");
        assert_eq!(ColorSpace::SrgbLinear.to_string(), "srgb-linear");
        assert_eq!(ColorSpace::NoColorSpace.to_string(), "");
        assert_eq!(TransferFunction::Srgb.to_string(), "srgb");
        assert_eq!(TransferFunction::Linear.to_string(), "linear");
    }

    #[test]
    fn pod_and_zeroable() {
        assert_eq!(size_of::<ColorSpace>(), 1);
        assert_eq!(size_of::<TransferFunction>(), 1);
        assert_eq!(align_of::<ColorSpaceDefinition>(), 4);
        // 24 (primaries) + 8 (white point) + 1 (transfer) + 3 (padding)
        // + 36 (to_xyz) + 36 (from_xyz) + 12 (luminance) + 1 + 1 + 2 (padding)
        assert_eq!(size_of::<ColorSpaceDefinition>(), 124);
        let z = <ColorSpace as bytemuck::Zeroable>::zeroed();
        assert_eq!(z, ColorSpace::LinearSrgb);
        let z = <TransferFunction as bytemuck::Zeroable>::zeroed();
        assert_eq!(z, TransferFunction::Linear);
        let z = <ColorSpaceDefinition as bytemuck::Zeroable>::zeroed();
        assert_eq!(z.transfer, TransferFunction::Linear);
        let z = <ColorConversion as bytemuck::Zeroable>::zeroed();
        assert_eq!(z.source_transfer, TransferFunction::Linear);
        assert!(!z.same_gamut);
        // `ColorSpace` is `#[repr(u8)]` with `Srgb = 1`.
        assert_eq!(ColorSpace::Srgb as u8, 1);
        assert_eq!(ColorSpace::LinearSrgb as u8, 0);
    }
}
