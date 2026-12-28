//! `MathUtils` — 1:1 Rust port of Three.js r188 `src/math/MathUtils.js`,
//! plus the half-float converters from `src/extras/DataUtils.js`.
//!
//! # Numerical parity
//!
//! Every function mirrors the JavaScript source operation-for-operation,
//! including its floating-point quirks:
//!
//! * `clamp` is `Math.max(min, Math.min(max, value))` and therefore propagates
//!   `NaN` instead of panicking like `f32::clamp`.
//! * `euclidean_modulo` is `((n % m) + m) % m`, so negative inputs wrap into
//!   `[0, m)`.
//! * `smoothstep` and `smootherstep` clamp `x` into `[0, 1]` and then evaluate
//!   the polynomial.
//! * `is_power_of_two` reproduces `2 ** Math.round(Math.log2(value)) === value`.
//!
//! # Random numbers
//!
//! JavaScript's `Math.random()` is not seedable. This port uses a global
//! Mulberry32 generator (the same algorithm as `MathUtils.seededRandom`) so
//! that tests are reproducible. Call [`set_monte_carlo`] to reseed it.
//!
//! # Half floats
//!
//! [`to_half_float`] and [`from_half_float`] reproduce the table-driven
//! converters in `src/extras/DataUtils.js` bit-for-bit (truncating rounding,
//! clamping to `[-65504, 65504]`).
//!
//! # Buffer attributes
//!
//! `three-math` cannot depend on `three-geometries` (the dependency graph is
//! acyclic), so vector deserialization is expressed through the
//! [`BufferAttributeView`] trait.

// Clippy allows for the 1:1 Three.js port. These idioms are intentional and
// must not be "fixed":
// * `self -> Self` methods mirror JS `return this` (no `#[must_use]`).
// * Inherent `add`/`sub`/`mul`/`div` mirror the JS method names.
// * `(a + c) / 2` mirrors JS exactly; `midpoint` would change the bits.
// * Exact JS float literals, `== 0.0` comparisons and `!=` are required for
//   numerical parity.
#![allow(clippy::return_self_not_must_use)]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::manual_midpoint)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::mixed_attributes_style)]
#![allow(clippy::if_same_then_else)]
#![allow(clippy::if_not_else)]
#![allow(clippy::type_complexity)]
#![allow(clippy::decimal_bitwise_operands)]
#![allow(clippy::used_underscore_binding)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::bool_assert_comparison)]

use std::f32::consts::PI;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::quaternion::Quaternion;

/// `Math.PI / 180`.
pub const DEG2RAD: f32 = PI / 180.0;

/// `180 / Math.PI`.
pub const RAD2DEG: f32 = 180.0 / PI;

/// Read-only view over a buffer attribute, mirroring `BufferAttribute.getX/Y/Z/W`.
///
/// `three-math` cannot depend on `three-geometries` (the dependency graph is
/// acyclic), so [`Vector2::from_buffer_attribute`],
/// [`Vector3::from_buffer_attribute`] and
/// [`Vector4::from_buffer_attribute`] are generic over this trait. Implement it
/// for your attribute type (a one-line forwarding impl per component).
pub trait BufferAttributeView {
    /// Returns the x component of the vertex at `index`.
    fn get_x(&self, index: u32) -> f32;
    /// Returns the y component of the vertex at `index`.
    fn get_y(&self, index: u32) -> f32;
    /// Returns the z component of the vertex at `index`.
    fn get_z(&self, index: u32) -> f32;
    /// Returns the w component of the vertex at `index`.
    fn get_w(&self, index: u32) -> f32;
}

/// The component type of a typed array, used by [`normalize`] and [`denormalize`].
///
/// Mirrors the `array.constructor` switch in `MathUtils.getNormalizationScale`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComponentType {
    /// `Float32Array` — values are already normalized.
    F32,
    /// `Float16Array` — values are already normalized.
    F16,
    /// `Uint32Array`.
    U32,
    /// `Uint16Array`.
    U16,
    /// `Uint8Array`.
    U8,
    /// `Uint8ClampedArray`.
    U8Clamped,
    /// `Int32Array`.
    I32,
    /// `Int16Array`.
    I16,
    /// `Int8Array`.
    I8,
}

/// JavaScript-compatible `Math.min`: propagates `NaN` and preserves `-0.0`.
#[allow(clippy::float_cmp)]
pub(crate) fn js_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// JavaScript-compatible `Math.max`: propagates `NaN` and preserves `-0.0`.
#[allow(clippy::float_cmp)]
pub(crate) fn js_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a.is_sign_negative() {
        b
    } else {
        a
    }
}

/// JavaScript's `value || 1` idiom: returns `1.0` for `0.0`, `-0.0` and `NaN`.
#[allow(clippy::float_cmp)]
pub(crate) fn or_one(value: f32) -> f32 {
    if value == 0.0 || value.is_nan() {
        1.0
    } else {
        value
    }
}

/// JavaScript's `Math.round` (ties toward `+Infinity`), computed in `f64` so
/// that large `f32` inputs do not lose precision.
pub(crate) fn js_round(value: f32) -> f32 {
    (value as f64 + 0.5).floor() as f32
}

/// Clamps `value` between `min` and `max`.
///
/// This is `Math.max(min, Math.min(max, value))`, so `NaN` propagates and
/// `min > max` does not panic (unlike [`f32::clamp`]).
#[allow(clippy::float_cmp)]
pub fn clamp(value: f32, min: f32, max: f32) -> f32 {
    js_max(min, js_min(max, value))
}

/// Computes the Euclidean modulo `( ( n % m ) + m ) % m`.
///
/// Unlike the `%` operator this always returns a non-negative result for
/// positive `m`, e.g. `euclidean_modulo(-1.0, 4.0) == 3.0`.
#[allow(clippy::float_cmp)]
pub fn euclidean_modulo(n: f32, m: f32) -> f32 {
    ((n % m) + m) % m
}

/// Performs a linear mapping from range `[a1, a2]` to range `[b1, b2]`.
#[allow(clippy::float_cmp)]
pub fn map_linear(x: f32, a1: f32, a2: f32, b1: f32, b2: f32) -> f32 {
    b1 + (x - a1) * (b2 - b1) / (a2 - a1)
}

/// Returns the interpolation factor of `value` between `x` and `y`.
///
/// The result is not clamped. Returns `0.0` when `x == y`.
#[allow(clippy::float_cmp)]
pub fn inverse_lerp(x: f32, y: f32, value: f32) -> f32 {
    if x != y { (value - x) / (y - x) } else { 0.0 }
}

/// Returns a value linearly interpolated from `x` to `y` by `t`.
#[allow(clippy::float_cmp)]
pub fn lerp(x: f32, y: f32, t: f32) -> f32 {
    (1.0 - t) * x + t * y
}

/// Smoothly interpolates from `x` to `y` in a frame-rate independent way.
#[allow(clippy::float_cmp)]
pub fn damp(x: f32, y: f32, lambda: f32, dt: f32) -> f32 {
    lerp(x, y, 1.0 - (-lambda * dt).exp())
}

/// Returns a value that alternates between `0` and `length`.
#[allow(clippy::float_cmp)]
pub fn pingpong(x: f32, length: f32) -> f32 {
    length - (euclidean_modulo(x, length * 2.0) - length).abs()
}

/// Returns a value in `[0, 1]` representing the smoothed percentage that `x`
/// has moved between `min` and `max`.
///
/// `x` is clamped into `[0, 1]` first, then `x * x * (3 - 2 * x)` is returned.
#[allow(clippy::float_cmp)]
pub fn smoothstep(x: f32, min: f32, max: f32) -> f32 {
    if x <= min {
        return 0.0;
    }
    if x >= max {
        return 1.0;
    }
    let x = (x - min) / (max - min);
    x * x * (3.0 - 2.0 * x)
}

/// A variation on [`smoothstep`] with zero 1st and 2nd order derivatives at
/// `x = 0` and `x = 1`.
#[allow(clippy::float_cmp)]
pub fn smootherstep(x: f32, min: f32, max: f32) -> f32 {
    if x <= min {
        return 0.0;
    }
    if x >= max {
        return 1.0;
    }
    let x = (x - min) / (max - min);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// Returns a random integer from the closed interval `[low, high]`.
pub fn rand_int(low: i32, high: i32) -> i32 {
    let span = (high as i64 - low as i64 + 1) as f64;
    low + (next_random_f64() * span).floor() as i32
}

/// Returns a random float from the closed interval `[low, high]`.
pub fn rand_float(low: f32, high: f32) -> f32 {
    (low as f64 + next_random_f64() * ((high - low) as f64)) as f32
}

/// Returns a random float from the interval `[-range / 2, range / 2]`.
pub fn rand_float_spread(range: f32) -> f32 {
    (range as f64 * (0.5 - next_random_f64())) as f32
}

/// Returns a random float from the half-open interval `[0, 1)`.
pub fn rand() -> f32 {
    rand_float(0.0, 1.0)
}

/// Reseeds the global random generator used by [`rand`], [`rand_float`],
/// [`rand_int`], [`rand_float_spread`] and the vectors' `random` methods.
///
/// This is a Rust-only extension: JavaScript's `Math.random()` cannot be
/// seeded. The default seed is `0`, which makes tests deterministic.
pub fn set_monte_carlo(seed: u64) {
    RANDOM_STATE.store(seed as u32, Ordering::Relaxed);
}

/// Returns a deterministic pseudo-random float in `[0, 1]`.
///
/// Passing `Some(seed)` resets the internal seed first (mirroring
/// `seededRandom(s)`); passing `None` continues the current sequence.
pub fn seeded_random(seed: Option<i32>) -> f32 {
    if let Some(seed) = seed {
        SEEDED_STATE.store(seed as u32, Ordering::Relaxed);
    }
    ((mulberry32(&SEEDED_STATE) as f64) / 4_294_967_296.0) as f32
}

/// Convenience wrapper around [`seeded_random`] that always reseeds.
pub fn seeded_random_with_seed(seed: i32) -> f32 {
    seeded_random(Some(seed))
}

/// Converts degrees to radians.
#[allow(clippy::float_cmp)]
pub fn deg_to_rad(degrees: f32) -> f32 {
    degrees * DEG2RAD
}

/// Converts radians to degrees.
#[allow(clippy::float_cmp)]
pub fn rad_to_deg(radians: f32) -> f32 {
    radians * RAD2DEG
}

/// Returns `true` if `value` is a power of two.
///
/// Mirrors `value > 0 && Number.isInteger(value) && 2 ** Math.round(Math.log2(value)) === value`.
#[allow(clippy::float_cmp)]
pub fn is_power_of_two(value: f32) -> bool {
    value > 0.0 && is_integer(value) && 2f32.powf(value.log2().round()) == value
}

/// Returns the smallest power of two greater than or equal to `value`.
pub fn ceil_power_of_two(value: f32) -> f32 {
    2f32.powf(value.log2().ceil())
}

/// Returns the largest power of two less than or equal to `value`.
pub fn floor_power_of_two(value: f32) -> f32 {
    2f32.powf(value.log2().floor())
}

/// Returns `true` if `value` is a finite integer (`Number.isInteger`).
#[allow(clippy::float_cmp)]
pub fn is_integer(value: f32) -> bool {
    value.is_finite() && value.fract() == 0.0
}

/// Returns the nearest power of two to `value` (`2 ** Math.round(Math.log2(value))`).
pub fn nearest_power_of_two(value: f32) -> f32 {
    2f32.powf(value.log2().round())
}

/// Returns the next power of two greater than or equal to `value`.
pub fn next_power_of_two(value: f32) -> f32 {
    ceil_power_of_two(value)
}

/// Wraps `value` into the half-open interval `[min, max)`.
pub fn wrap(value: f32, min: f32, max: f32) -> f32 {
    euclidean_modulo(value - min, max - min) + min
}

/// Wraps `value` into `[min, max)` (alias of [`wrap`]).
pub fn wrap_x(value: f32, min: f32, max: f32) -> f32 {
    wrap(value, min, max)
}

/// Wraps `value` into `[min, max)` (alias of [`wrap`]).
pub fn wrap_y(value: f32, min: f32, max: f32) -> f32 {
    wrap(value, min, max)
}

/// Wraps `value` into `[min, max)` (alias of [`wrap`]).
pub fn wrap_z(value: f32, min: f32, max: f32) -> f32 {
    wrap(value, min, max)
}

/// Linearly interpolates from `y` back to `x` by `t` (`y + (x - y) * t`).
#[allow(clippy::float_cmp)]
pub fn reverse_lerp(x: f32, y: f32, t: f32) -> f32 {
    y + (x - y) * t
}

/// JavaScript's `Math.sign`: `1`, `-1`, `±0` or `NaN`.
#[allow(clippy::float_cmp)]
pub fn sign(value: f32) -> f32 {
    if value.is_nan() {
        f32::NAN
    } else if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        value
    }
}

/// Generates a random UUID (version 4, variant `10xx`).
pub fn generate_uuid() -> String {
    let mut bytes = [0u8; 16];
    for byte in &mut bytes {
        *byte = (next_random_u32() >> 24) as u8;
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    use std::fmt::Write as _;
    let mut uuid = String::with_capacity(36);
    for (i, byte) in bytes.iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            uuid.push('-');
        }
        let _ = write!(uuid, "{byte:02x}");
    }
    uuid
}

/// Alias for [`generate_uuid`].
pub fn uuid() -> String {
    generate_uuid()
}

/// Returns the normalization scale for `component_type`, or `None` for float
/// arrays (whose values are already normalized).
pub fn get_normalization_scale(component_type: ComponentType) -> Option<f32> {
    match component_type {
        ComponentType::U32 => Some(4_294_967_295.0),
        ComponentType::U16 => Some(65_535.0),
        ComponentType::U8 | ComponentType::U8Clamped => Some(255.0),
        ComponentType::I32 => Some(2_147_483_647.0),
        ComponentType::I16 => Some(32_767.0),
        ComponentType::I8 => Some(127.0),
        ComponentType::F32 | ComponentType::F16 => None,
    }
}

/// Denormalizes `value` according to `component_type`.
///
/// Float arrays are returned unchanged; integer arrays are divided by their
/// normalization scale and clamped to `[-1.0, 1.0]` (lower bound only).
pub fn denormalize(value: f32, component_type: ComponentType) -> f32 {
    match get_normalization_scale(component_type) {
        None => value,
        Some(scale) => js_max(value / scale, -1.0),
    }
}

/// Normalizes `value` according to `component_type`.
///
/// Float arrays are returned unchanged; integer arrays are multiplied by their
/// normalization scale and rounded with JavaScript's `Math.round`.
pub fn normalize(value: f32, component_type: ComponentType) -> f32 {
    match get_normalization_scale(component_type) {
        None => value,
        Some(scale) => js_round(value * scale),
    }
}

/// Sets the quaternion `q` from the intrinsic proper Euler angles `a`, `b`,
/// `c` and `order` (`"XYX"`, `"XZX"`, `"YXY"`, `"YZY"`, `"ZXZ"`, `"ZYZ"`).
///
/// Unknown orders are ignored (the JavaScript source calls `warn`).
pub fn set_quaternion_from_proper_euler(q: &mut Quaternion, a: f32, b: f32, c: f32, order: &str) {
    let c2 = (b / 2.0).cos();
    let s2 = (b / 2.0).sin();
    let c13 = ((a + c) / 2.0).cos();
    let s13 = ((a + c) / 2.0).sin();
    let c1_3 = ((a - c) / 2.0).cos();
    let s1_3 = ((a - c) / 2.0).sin();
    let c3_1 = ((c - a) / 2.0).cos();
    let s3_1 = ((c - a) / 2.0).sin();

    match order {
        "XYX" => {
            q.set(c2 * s13, s2 * c1_3, s2 * s1_3, c2 * c13);
        }
        "YZY" => {
            q.set(s2 * s1_3, c2 * s13, s2 * c1_3, c2 * c13);
        }
        "ZXZ" => {
            q.set(s2 * c1_3, s2 * s1_3, c2 * s13, c2 * c13);
        }
        "XZX" => {
            q.set(c2 * s13, s2 * s3_1, s2 * c3_1, c2 * c13);
        }
        "YXY" => {
            q.set(s2 * c3_1, c2 * s13, s2 * s3_1, c2 * c13);
        }
        "ZYZ" => {
            q.set(s2 * s3_1, s2 * c3_1, c2 * s13, c2 * c13);
        }
        _ => {}
    }
}

/// Converts a single-precision float to its FP16 bit pattern.
///
/// Reproduces `DataUtils.toHalfFloat`: values are clamped to `[-65504, 65504]`
/// and the mantissa is truncated (round toward zero).
pub fn to_half_float(val: f32) -> u16 {
    let val = clamp(val, -65_504.0, 65_504.0);
    let f = val.to_bits();
    let e = (((f >> 23) & 0x1ff) as usize) & 0x1ff;
    let (base_table, shift_table, _, _, _) = &HALF_TABLES;
    (base_table[e] as u32 + ((f & 0x007f_ffff) >> shift_table[e] as u32)) as u16
}

/// Converts an FP16 bit pattern to a single-precision float.
///
/// Reproduces `DataUtils.fromHalfFloat`.
pub fn from_half_float(val: u16) -> f32 {
    let m = (val >> 10) as usize;
    let (_, _, mantissa_table, exponent_table, offset_table) = &HALF_TABLES;
    let index = offset_table[m] as usize + (val & 0x3ff) as usize;
    f32::from_bits(mantissa_table[index] + exponent_table[m])
}

/// Generates the half-float lookup tables used by [`to_half_float`] and
/// [`from_half_float`] at compile time.
const fn generate_half_tables() -> ([u16; 512], [u8; 512], [u32; 2048], [u32; 64], [u32; 64]) {
    let mut base_table = [0u16; 512];
    let mut shift_table = [0u8; 512];
    let mut i = 0usize;
    while i < 256 {
        let e = i as i32 - 127;
        if e < -27 {
            base_table[i] = 0x0000;
            base_table[i | 0x100] = 0x8000;
            shift_table[i] = 24;
            shift_table[i | 0x100] = 24;
        } else if e < -14 {
            let b = 0x0400u16 >> ((-e - 14) as u32);
            base_table[i] = b;
            base_table[i | 0x100] = b | 0x8000;
            let s = (-e - 1) as u8;
            shift_table[i] = s;
            shift_table[i | 0x100] = s;
        } else if e <= 15 {
            let b = ((e + 15) as u16) << 10;
            base_table[i] = b;
            base_table[i | 0x100] = b | 0x8000;
            shift_table[i] = 13;
            shift_table[i | 0x100] = 13;
        } else if e < 128 {
            base_table[i] = 0x7c00;
            base_table[i | 0x100] = 0xfc00;
            shift_table[i] = 24;
            shift_table[i | 0x100] = 24;
        } else {
            base_table[i] = 0x7c00;
            base_table[i | 0x100] = 0xfc00;
            shift_table[i] = 13;
            shift_table[i | 0x100] = 13;
        }
        i += 1;
    }

    let mut mantissa_table = [0u32; 2048];
    let mut exponent_table = [0u32; 64];
    let mut offset_table = [0u32; 64];

    let mut j = 1usize;
    while j < 1024 {
        let mut m = (j as u32) << 13;
        let mut e = 0u32;
        while (m & 0x0080_0000) == 0 {
            m <<= 1;
            e = e.wrapping_sub(0x0080_0000);
        }
        m &= !0x0080_0000;
        e = e.wrapping_add(0x3880_0000);
        mantissa_table[j] = m | e;
        j += 1;
    }

    let mut k = 1024usize;
    while k < 2048 {
        mantissa_table[k] = 0x3800_0000 + (((k - 1024) as u32) << 13);
        k += 1;
    }

    let mut l = 1usize;
    while l < 31 {
        exponent_table[l] = (l as u32) << 23;
        l += 1;
    }
    exponent_table[31] = 0x4780_0000;
    exponent_table[32] = 0x8000_0000;

    let mut n = 33usize;
    while n < 63 {
        exponent_table[n] = 0x8000_0000 + (((n - 32) as u32) << 23);
        n += 1;
    }
    exponent_table[63] = 0xc780_0000;

    let mut o = 1usize;
    while o < 64 {
        if o != 32 {
            offset_table[o] = 1024;
        }
        o += 1;
    }

    (
        base_table,
        shift_table,
        mantissa_table,
        exponent_table,
        offset_table,
    )
}

static HALF_TABLES: ([u16; 512], [u8; 512], [u32; 2048], [u32; 64], [u32; 64]) =
    generate_half_tables();

/// Global state of the unseeded random generator (Mulberry32).
static RANDOM_STATE: AtomicU32 = AtomicU32::new(0);

/// Global state of the deterministic `seeded_random` generator (Mulberry32).
/// JavaScript initialises `_seed = 1234567`.
static SEEDED_STATE: AtomicU32 = AtomicU32::new(1_234_567);

/// Advances a Mulberry32 state by one step and returns the next 32-bit word.
fn mulberry32(state: &AtomicU32) -> u32 {
    let mut t = state
        .fetch_add(0x6d2b_79f5, Ordering::Relaxed)
        .wrapping_add(0x6d2b_79f5);
    t = (t ^ (t >> 15)).wrapping_mul(t | 1);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
    t ^ (t >> 14)
}

/// Returns the next 32-bit word of the global random generator.
fn next_random_u32() -> u32 {
    mulberry32(&RANDOM_STATE)
}

/// Returns the next random float in `[0, 1)` as an `f64`.
fn next_random_f64() -> f64 {
    (next_random_u32() as f64) / 4_294_967_296.0
}

/// Namespace mirroring the `THREE.MathUtils` object.
///
/// All free functions in this module are re-exported here so that
/// `MathUtils::clamp(x, 0.0, 1.0)` works exactly like the JavaScript API.
#[allow(non_snake_case)] // mirrors the `THREE.MathUtils` camel-case object name
pub mod MathUtils {
    //! Implementation detail: re-export the free functions.
    pub use super::*;
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, PI};

    use bytemuck::Zeroable;

    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn mathutils_deg_to_rad_rad_to_deg() {
        assert!(approx(deg_to_rad(180.0), PI));
        assert!(approx(deg_to_rad(90.0), FRAC_PI_2));
        assert!(approx(rad_to_deg(PI), 180.0));
        assert!(approx(rad_to_deg(FRAC_PI_2), 90.0));
        assert!(approx(deg_to_rad(0.0), 0.0));
        assert!(approx(rad_to_deg(0.0), 0.0));
        assert!(approx(DEG2RAD, PI / 180.0));
        assert!(approx(RAD2DEG, 180.0 / PI));
        // Round-trip (f32 has ~7 significant digits, so allow a looser epsilon).
        assert!((rad_to_deg(deg_to_rad(37.5)) - 37.5).abs() < 1e-4);
    }

    #[test]
    fn mathutils_euclidean_modulo() {
        assert!(approx(euclidean_modulo(5.0, 3.0), 2.0));
        assert!(approx(euclidean_modulo(-5.0, 3.0), 1.0));
        assert!(approx(euclidean_modulo(5.0, -3.0), -1.0));
        assert!(approx(euclidean_modulo(-5.0, -3.0), -2.0));
        assert!(approx(euclidean_modulo(0.0, 4.0), 0.0));
        assert!(approx(euclidean_modulo(4.0, 4.0), 0.0));
        assert!(approx(euclidean_modulo(-1.0, 4.0), 3.0));
        assert!(approx(euclidean_modulo(-4.0, 4.0), 0.0));
        assert!(approx(euclidean_modulo(7.5, 2.0), 1.5));
        // Always non-negative for positive modulus.
        for n in -20..20 {
            let r = euclidean_modulo(n as f32, 5.0);
            assert!(r >= 0.0 && r < 5.0, "n={n} r={r}");
        }
    }

    #[test]
    fn mathutils_smoothstep_smootherstep() {
        // End points and clamping.
        assert_eq!(smoothstep(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(smoothstep(0.0, 0.0, 1.0), 0.0);
        assert_eq!(smoothstep(1.0, 0.0, 1.0), 1.0);
        assert_eq!(smoothstep(2.0, 0.0, 1.0), 1.0);
        assert!(approx(smoothstep(0.5, 0.0, 1.0), 0.5));
        assert!(approx(smoothstep(0.25, 0.0, 1.0), 0.15625));
        // Non-unit range.
        assert!(approx(smoothstep(5.0, 0.0, 10.0), 0.5));
        assert!(approx(smoothstep(2.0, 0.0, 10.0), 0.104));
        // NaN propagates.
        assert!(smoothstep(f32::NAN, 0.0, 1.0).is_nan());

        assert_eq!(smootherstep(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(smootherstep(1.0, 0.0, 1.0), 1.0);
        assert!(approx(smootherstep(0.5, 0.0, 1.0), 0.5));
        assert!(approx(smootherstep(0.25, 0.0, 1.0), 0.103515625));
        assert!(approx(smootherstep(0.75, 0.0, 1.0), 0.896484375));
        assert!(smootherstep(f32::NAN, 0.0, 1.0).is_nan());
    }

    #[test]
    fn mathutils_is_power_of_two() {
        for e in 0..20 {
            let p = 2f32.powi(e);
            assert!(is_power_of_two(p), "2^{e}");
        }
        assert!(!is_power_of_two(0.0));
        assert!(!is_power_of_two(-1.0));
        assert!(!is_power_of_two(3.0));
        assert!(!is_power_of_two(5.0));
        assert!(!is_power_of_two(6.0));
        assert!(!is_power_of_two(f32::NAN));
        assert!(!is_power_of_two(f32::INFINITY));
        assert!(is_power_of_two(1.0));
        assert!(!is_power_of_two(1.5));

        assert_eq!(ceil_power_of_two(1.0), 1.0);
        assert_eq!(ceil_power_of_two(3.0), 4.0);
        assert_eq!(ceil_power_of_two(4.0), 4.0);
        assert_eq!(ceil_power_of_two(5.0), 8.0);
        assert_eq!(floor_power_of_two(1.0), 1.0);
        assert_eq!(floor_power_of_two(3.0), 2.0);
        assert_eq!(floor_power_of_two(4.0), 4.0);
        assert_eq!(floor_power_of_two(5.0), 4.0);
        assert_eq!(nearest_power_of_two(3.0), 4.0);
        assert_eq!(nearest_power_of_two(5.0), 4.0);
        assert_eq!(next_power_of_two(5.0), 8.0);
        assert!(!is_integer(1.5));
        assert!(is_integer(2.0));
        assert!(!is_integer(f32::NAN));
        assert!(!is_integer(f32::INFINITY));
    }

    #[test]
    fn mathutils_clamp_map_linear_inverse_lerp() {
        assert_eq!(clamp(5.0, 0.0, 1.0), 1.0);
        assert_eq!(clamp(-5.0, 0.0, 1.0), 0.0);
        assert_eq!(clamp(0.5, 0.0, 1.0), 0.5);
        assert!(clamp(f32::NAN, 0.0, 1.0).is_nan());
        // min > max does not panic (JS returns min, i.e. Math.max(min, ...)).
        assert_eq!(clamp(0.5, 1.0, 0.0), 1.0);

        assert!(approx(map_linear(0.5, 0.0, 1.0, 0.0, 10.0), 5.0));
        assert!(approx(map_linear(0.0, 0.0, 1.0, 0.0, 10.0), 0.0));
        assert!(approx(map_linear(1.0, 0.0, 1.0, 0.0, 10.0), 10.0));
        assert!(approx(map_linear(2.0, 0.0, 1.0, 0.0, 10.0), 20.0));
        assert!(approx(map_linear(5.0, 0.0, 10.0, 0.0, 1.0), 0.5));

        assert!(approx(inverse_lerp(0.0, 1.0, 0.5), 0.5));
        assert!(approx(inverse_lerp(0.0, 1.0, 2.0), 2.0));
        assert!(approx(inverse_lerp(0.0, 1.0, -1.0), -1.0));
        assert_eq!(inverse_lerp(1.0, 1.0, 1.0), 0.0);
        assert!(approx(inverse_lerp(10.0, 0.0, 5.0), 0.5));

        assert!(approx(lerp(0.0, 10.0, 0.5), 5.0));
        assert!(approx(lerp(0.0, 10.0, 0.0), 0.0));
        assert!(approx(lerp(0.0, 10.0, 1.0), 10.0));
        assert!(approx(
            damp(0.0, 10.0, 1.0, 1.0),
            10.0 * (1.0 - (-1.0f32).exp())
        ));
        assert!(approx(pingpong(0.25, 1.0), 0.25));
        assert!(approx(pingpong(0.75, 1.0), 0.75));
        assert!(approx(pingpong(1.25, 1.0), 0.75));
        assert!(approx(pingpong(2.0, 1.0), 0.0));
        assert!(approx(reverse_lerp(0.0, 10.0, 0.5), 5.0));
        assert_eq!(sign(3.0), 1.0);
        assert_eq!(sign(-3.0), -1.0);
        assert_eq!(sign(0.0), 0.0);
        assert!(sign(f32::NAN).is_nan());
        assert!(approx(wrap(5.0, 0.0, 3.0), 2.0));
        assert!(approx(wrap(-1.0, 0.0, 3.0), 2.0));
        assert!(approx(wrap_x(-1.0, 0.0, 3.0), 2.0));
        assert!(approx(wrap_y(-1.0, 0.0, 3.0), 2.0));
        assert!(approx(wrap_z(-1.0, 0.0, 3.0), 2.0));
    }

    #[test]
    fn mathutils_rand_seed_deterministic() {
        // seeded_random is deterministic for a given seed.
        let a = seeded_random(Some(42));
        let b = seeded_random_with_seed(42);
        assert_eq!(a, b);
        let _ = seeded_random(Some(42));
        let c = seeded_random(None);
        let _ = seeded_random(Some(42));
        let d = seeded_random(None);
        assert_eq!(c, d);
        // Different seeds give different values.
        let e = seeded_random(Some(43));
        assert_ne!(a, e);
        // Range.
        for _ in 0..100 {
            let v = seeded_random(None);
            assert!(v >= 0.0 && v < 1.0, "v={v}");
        }
        // set_monte_carlo reseeds the global generator.
        set_monte_carlo(7);
        let r1 = rand();
        let f1 = rand_float(0.0, 1.0);
        let i1 = rand_int(0, 10);
        set_monte_carlo(7);
        assert_eq!(r1, rand());
        assert_eq!(f1, rand_float(0.0, 1.0));
        assert_eq!(i1, rand_int(0, 10));
        // Ranges.
        for _ in 0..100 {
            let v = rand_float(2.0, 5.0);
            assert!(v >= 2.0 && v < 5.0, "v={v}");
            let w = rand_float_spread(4.0);
            assert!(w >= -2.0 && w < 2.0, "w={w}");
            let k = rand_int(3, 7);
            assert!(k >= 3 && k <= 7, "k={k}");
        }
        assert!(rand().ge(&0.0) && rand() < 1.0);
    }

    #[test]
    fn mathutils_uuid_format() {
        let u = generate_uuid();
        assert_eq!(u.len(), 36);
        let bytes: Vec<u8> = u.as_bytes().to_vec();
        assert_eq!(bytes[8], b'-');
        assert_eq!(bytes[13], b'-');
        assert_eq!(bytes[18], b'-');
        assert_eq!(bytes[23], b'-');
        // version 4
        assert_eq!(bytes[14], b'4');
        // variant 10xx
        assert!(bytes[19] == b'8' || bytes[19] == b'9' || bytes[19] == b'a' || bytes[19] == b'b');
        let v = uuid();
        assert_eq!(v.len(), 36);
        assert_ne!(u, v);
    }

    #[test]
    fn mathutils_half_float_roundtrip() {
        // Exact values.
        assert_eq!(to_half_float(1.0), 0x3c00);
        assert_eq!(to_half_float(-1.0), 0xbc00);
        assert_eq!(to_half_float(0.0), 0x0000);
        assert_eq!(to_half_float(-0.0), 0x8000);
        assert_eq!(to_half_float(65504.0), 0x7bff);
        assert_eq!(to_half_float(-65504.0), 0xfbff);
        // Upstream clamps to [-65504, 65504] before converting, so infinities
        // saturate to the largest finite half value (and warn).
        assert_eq!(to_half_float(f32::INFINITY), 0x7bff);
        assert_eq!(to_half_float(f32::NEG_INFINITY), 0xfbff);
        assert_eq!(to_half_float(f32::NAN) & 0x7c00, 0x7c00);
        // Clamping.
        assert_eq!(to_half_float(1e10), 0x7bff);
        assert_eq!(to_half_float(-1e10), 0xfbff);
        // Round-trip through from_half_float.
        for bits in [
            0x0000u16, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x0400, 0x3800,
        ] {
            let f = from_half_float(bits);
            assert_eq!(to_half_float(f), bits, "bits={bits:#06x}");
        }
        assert_eq!(from_half_float(0x3c00), 1.0);
        assert_eq!(from_half_float(0xbc00), -1.0);
        assert_eq!(from_half_float(0x0000), 0.0);
        assert_eq!(from_half_float(0x8000), -0.0);
        assert_eq!(from_half_float(0x7c00), f32::INFINITY);
        assert_eq!(from_half_float(0xfc00), f32::NEG_INFINITY);
        assert!(from_half_float(0x7e00).is_nan());
        // Denormals: the smallest half denormal is 2^-24.
        assert!(from_half_float(0x0001) > 0.0);
        assert!(from_half_float(0x0001) < 1e-6);
    }

    #[test]
    fn mathutils_normalization() {
        assert_eq!(get_normalization_scale(ComponentType::F32), None);
        assert_eq!(get_normalization_scale(ComponentType::F16), None);
        assert_eq!(
            get_normalization_scale(ComponentType::U32),
            Some(4_294_967_295.0)
        );
        assert_eq!(get_normalization_scale(ComponentType::U16), Some(65_535.0));
        assert_eq!(get_normalization_scale(ComponentType::U8), Some(255.0));
        assert_eq!(
            get_normalization_scale(ComponentType::U8Clamped),
            Some(255.0)
        );
        assert_eq!(
            get_normalization_scale(ComponentType::I32),
            Some(2_147_483_647.0)
        );
        assert_eq!(get_normalization_scale(ComponentType::I16), Some(32_767.0));
        assert_eq!(get_normalization_scale(ComponentType::I8), Some(127.0));

        assert_eq!(denormalize(0.5, ComponentType::F32), 0.5);
        assert!(approx(denormalize(127.5, ComponentType::U8), 0.5));
        assert_eq!(denormalize(-1.0, ComponentType::U8), -1.0 / 255.0);
        assert_eq!(denormalize(-300.0, ComponentType::U8), -1.0);
        assert!(approx(normalize(0.5, ComponentType::F32), 0.5));
        assert_eq!(normalize(0.5, ComponentType::U8), 128.0);
        assert_eq!(normalize(0.25, ComponentType::U16), 16_384.0);
    }

    #[test]
    fn mathutils_proper_euler() {
        let mut q = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        set_quaternion_from_proper_euler(&mut q, 0.0, 0.0, 0.0, "XYX");
        assert_eq!(q, Quaternion::new(0.0, 0.0, 0.0, 1.0));
        // Unknown order is a no-op.
        let before = q;
        set_quaternion_from_proper_euler(&mut q, 1.0, 2.0, 3.0, "NOPE");
        assert_eq!(q, before);
        // 180 degree rotation about X is (1, 0, 0, 0).
        set_quaternion_from_proper_euler(&mut q, PI, 0.0, 0.0, "XYX");
        assert!(approx(q.w, 0.0));
        assert!(approx(q.x, 1.0));
    }

    #[test]
    fn pod_size_matches_repr_c() {
        use std::mem::{align_of, size_of};

        use crate::vector2::Vector2;
        use crate::vector3::Vector3;
        use crate::vector4::Vector4;

        assert_eq!(size_of::<Vector2>(), 8);
        assert_eq!(size_of::<Vector3>(), 12);
        assert_eq!(size_of::<Vector4>(), 16);
        assert_eq!(align_of::<Vector2>(), 4);
        assert_eq!(align_of::<Vector3>(), 4);
        assert_eq!(align_of::<Vector4>(), 4);

        // Pod + Zeroable are actually implemented.
        let v3 = Vector3::zeroed();
        assert_eq!(v3, Vector3::ZERO);
        let v3 = Vector3::new(1.0, 2.0, 3.0);
        let bytes = bytemuck::bytes_of(&v3);
        assert_eq!(bytes.len(), 12);
        let v2 = Vector2::zeroed();
        assert_eq!(v2, Vector2::ZERO);
        let v4 = Vector4::zeroed();
        assert_eq!(v4, Vector4::ZERO);
    }
}
