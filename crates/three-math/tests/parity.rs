//! Integration parity tests for the color / color-management / interpolant
//! modules and the crate prelude.
//!
//! Every test in this file exercises the **public** API only (`three_math::…`)
//! and asserts values taken from the Three.js r188 JavaScript reference
//! (`C:\Users\gupta\AppData\Local\Temp\threejs-ref`). The 16 test names below
//! are the acceptance tests from `.three-rs/TASKS/agent_05.json`.
//!
//! Run with:
//!
//! ```text
//! cargo test -p three-math --test parity
//! ```

//! Mutating methods return `&mut Self` for Three.js-style chaining, so the
//! return value is frequently discarded on purpose. The crate-root
//! qualifications in `prelude_reexports_all_types` are deliberate (they prove
//! the prelude and the crate root expose the same types).
#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp,
    unused_results,
    unused_qualifications
)]

use std::sync::Mutex;
use three_math::prelude::*;

/// Serializes tests that touch the global color-management state.
static PARITY_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    PARITY_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn near(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

fn assert_color_near(color: Color, r: f32, g: f32, b: f32, eps: f32) {
    assert!(near(color.r, r, eps), "r: {} != {r}", color.r);
    assert!(near(color.g, g, eps), "g: {} != {g}", color.g);
    assert!(near(color.b, b, eps), "b: {} != {b}", color.b);
}

fn assert_slice_near(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(near(*a, *e, eps), "index {i}: {a} != {e}");
    }
}

// ---------------------------------------------------------------------------
// Acceptance tests
// ---------------------------------------------------------------------------

#[test]
fn color_new_hex_rgb_hsl() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    // `new THREE.Color()` is white.
    assert_eq!(Color::new(), Color::WHITE);
    assert_eq!(Color::default(), Color::WHITE);

    // Hex triplet: sRGB input converted to the linear working space.
    let color = Color::new_hex(0x112233);
    assert_color_near(color, 0.0056053916, 0.0159962934, 0.0331047666, 1e-6);
    assert_eq!(color.get_hex(), 0x112233);
    assert_eq!(color.get_hex_string(), "112233");

    // Bits above bit 23 are ignored (JS `hex >> 16 & 255`).
    assert_eq!(Color::new_hex(0xff00).get_hex(), 0x00ff00);
    assert_eq!(Color::new_hex(0xff).get_hex(), 0x0000ff);

    // RGB components are already in the working space.
    let color = Color::new_rgb(1.0, 0.5, 0.0);
    assert_color_near(color, 1.0, 0.5, 0.0, 0.0);

    // HSL: h is euclidean-modulo'd, s and l are clamped.
    let color = Color::new_hsl(0.0, 1.0, 0.5);
    assert_color_near(color, 1.0, 0.0, 0.0, 1e-6);
    let color = Color::new_hsl(1.0 / 3.0, 1.0, 0.5);
    assert_color_near(color, 0.0, 1.0, 0.0, 1e-6);
    let color = Color::new_hsl(0.5, 1.0, 0.5);
    assert_color_near(color, 0.0, 1.0, 1.0, 1e-6);
    let color = Color::new_hsl(1.5, 2.0, -1.0);
    assert_color_near(color, 0.0, 0.0, 0.0, 0.0);
    let color = Color::new_hsl(-0.25, 0.5, 0.5);
    assert_color_near(color, 0.5, 0.25, 0.75, 1e-6);

    // Copy constructors.
    assert_eq!(Color::new_color(color), color);
    assert_eq!(color.clone(), color);
    assert_eq!(Color::new_color(color).to_array(), color.to_array());

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_set_style_named_colors() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    // All 148 X11 / CSS names resolve and round-trip through `getHex`.
    for (name, hex) in Color::NAMES {
        let mut color = Color::new_hex(0x123456);
        color.set_style(name);
        assert_eq!(color.get_hex(), hex, "name {name}");
        assert_eq!(color_name_hex(name), Some(hex));
        assert_eq!(color_name_hex(&name.to_uppercase()), Some(hex));
    }
    assert_eq!(Color::NAMES.len(), 148);
    assert_eq!(COLOR_NAMES.len(), 148);
    assert_eq!(color_name_hex("not-a-color"), None);

    // Case-insensitive named lookup.
    let mut color = Color::new();
    color.set_style("ReD");
    assert_eq!(color.get_hex(), 0xff0000);
    color.set_style("skyblue");
    assert_eq!(color.get_hex_string(), "87ceeb");
    color.set_style("aliceblue");
    assert_eq!(color.get_hex_string(), "f0f8ff");

    // Unknown names leave the color untouched.
    let mut color = Color::new_hex(0x123456);
    color.set_style("notacolor");
    assert_eq!(color.get_hex(), 0x123456);
    color.set_style("");
    assert_eq!(color.get_hex(), 0x123456);

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_get_hex_string() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let cases: &[(u32, &str)] = &[
        (0x112233, "112233"),
        (0xff0000, "ff0000"),
        (0x00ff00, "00ff00"),
        (0x0000ff, "0000ff"),
        (0xffffff, "ffffff"),
        (0x000000, "000000"),
        (0x808080, "808080"),
        (0x123456, "123456"),
    ];
    for (hex, expected) in cases {
        let color = Color::new_hex(*hex);
        assert_eq!(color.get_hex(), *hex);
        assert_eq!(color.get_hex_string(), *expected);
        assert_eq!(
            color.get_style(),
            format!(
                "rgb({},{},{})",
                *hex >> 16 & 255,
                *hex >> 8 & 255,
                *hex & 255
            )
        );
    }

    // CSS Color Module Level 4 syntax for non-sRGB spaces.
    assert_eq!(
        Color::new_hex(0x808080).get_style_in(ColorSpace::LinearSrgb),
        "color(srgb-linear 0.216 0.216 0.216)"
    );
    assert_eq!(
        Color::new_rgb(1.0, 2.0, 3.0).get_style_in(ColorSpace::LinearSrgb),
        "color(srgb-linear 1.000 2.000 3.000)"
    );
    assert_eq!(
        Color::new_hex(0x808080).get_style_in(ColorSpace::NoColorSpace),
        "color( 0.216 0.216 0.216)"
    );

    // `getHex` in the working space skips the sRGB transfer.
    assert_eq!(
        Color::new_hex(0x808080).get_hex_in(ColorSpace::LinearSrgb),
        0x373737
    );

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_convert_srgb_to_linear() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.convert_srgb_to_linear();
    assert_color_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

    let mut color = Color::new_rgb(1.0, 0.0, 0.5);
    color.convert_srgb_to_linear();
    assert_color_near(color, 1.0, 0.0, 0.21404114, 1e-6);

    let mut color = Color::new();
    color.copy_srgb_to_linear(&Color::new_rgb(0.5, 0.5, 0.5));
    assert_color_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

    // `setRGB` with an explicit sRGB space converts.
    let mut color = Color::new();
    color.set_rgb_in(0.5, 0.5, 0.5, ColorSpace::Srgb);
    assert_color_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

    // `setHex` with an explicit linear space does not convert.
    let mut color = Color::new();
    color.set_hex_in(0x808080, ColorSpace::LinearSrgb);
    assert_color_near(color, 0.5019608, 0.5019608, 0.5019608, 1e-6);

    // Identity endpoints.
    let mut color = Color::new_rgb(0.0, 1.0, 0.04045);
    color.convert_srgb_to_linear();
    assert_color_near(color, 0.0, 1.0, 0.0031308073, 1e-6);

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_convert_linear_to_srgb() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.convert_linear_to_srgb();
    assert_color_near(color, 0.73536064, 0.73536064, 0.73536064, 1e-6);

    let mut color = Color::new_rgb(1.0, 0.0, 0.5);
    color.convert_linear_to_srgb();
    assert_color_near(color, 1.0, 0.0, 0.73536064, 1e-6);

    let mut color = Color::new();
    color.copy_linear_to_srgb(&Color::new_rgb(0.5, 0.5, 0.5));
    assert_color_near(color, 0.73536064, 0.73536064, 0.73536064, 1e-6);

    // `setHSL` with an explicit sRGB space converts.
    let mut color = Color::new();
    color.set_hsl_in(0.5, 1.0, 0.5, ColorSpace::Srgb);
    assert_color_near(color, 0.0, 1.0, 1.0, 1e-6);
    assert_eq!(color.get_hex_string(), "00ffff");

    // Identity endpoints.
    let mut color = Color::new_rgb(0.0, 1.0, 0.0031308);
    color.convert_linear_to_srgb();
    assert_color_near(color, 0.0, 1.0, 0.040453577, 1e-6);

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_lerp_add_multiply() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.lerp(&Color::new_rgb(1.0, 1.0, 1.0), 0.5);
    assert_color_near(color, 0.75, 0.75, 0.75, 1e-6);

    let mut color = Color::new();
    color.lerp_colors(
        &Color::new_rgb(0.0, 0.0, 0.0),
        &Color::new_rgb(1.0, 1.0, 1.0),
        0.25,
    );
    assert_color_near(color, 0.25, 0.25, 0.25, 1e-6);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.add(&Color::new_rgb(0.25, 0.5, 0.75));
    assert_color_near(color, 0.75, 1.0, 1.25, 1e-6);

    let mut color = Color::new();
    color.add_colors(
        &Color::new_rgb(0.1, 0.2, 0.3),
        &Color::new_rgb(0.4, 0.5, 0.6),
    );
    assert_color_near(color, 0.5, 0.7, 0.9, 1e-6);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.add_scalar(0.2);
    assert_color_near(color, 0.7, 0.7, 0.7, 1e-6);

    // `sub` clamps to zero.
    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.sub(&Color::new_rgb(0.2, 0.7, 0.1));
    assert_color_near(color, 0.3, 0.0, 0.4, 1e-6);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.multiply(&Color::new_rgb(0.2, 0.7, 0.1));
    assert_color_near(color, 0.1, 0.35, 0.05, 1e-6);

    let mut color = Color::new_rgb(0.5, 0.5, 0.5);
    color.multiply_scalar(2.0);
    assert_color_near(color, 1.0, 1.0, 1.0, 1e-6);

    // Chaining.
    let mut color = Color::new_rgb(1.0, 1.0, 1.0);
    color.multiply_scalar(0.5).add_scalar(0.25);
    assert_color_near(color, 0.75, 0.75, 0.75, 1e-6);

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_offset_hsl() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let mut color = Color::new_hex(0x808080);
    color.offset_hsl(0.1, 0.1, 0.1);
    assert_color_near(color, 0.34744655, 0.3221777, 0.28427445, 1e-5);
    assert_eq!(color.get_hex_string(), "9f9a91");

    let mut color = Color::new_hex(0x808080);
    color.offset_hsl(-0.5, 0.5, -0.5);
    assert_color_near(color, 0.0, 0.0, 0.0, 1e-6);
    assert_eq!(color.get_hex_string(), "000000");

    let mut color = Color::new_hex(0x808080);
    color.offset_hsl(0.5, -0.2, 0.2);
    assert_color_near(color, 0.4158605, 0.4158605, 0.4158605, 1e-5);
    assert_eq!(color.get_hex_string(), "adadad");

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_equals() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let a = Color::new_hex(0x112233);
    let b = Color::new_hex(0x112233);
    let c = Color::new_hex(0x112234);
    assert!(a.equals(&b));
    assert_eq!(a, b);
    assert!(!a.equals(&c));
    assert_ne!(a, c);

    // NaN components are not equal (JS `===` semantics).
    let nan = Color::new_rgb(f32::NAN, 0.0, 0.0);
    assert!(!nan.equals(&nan));
    assert_ne!(nan, nan);

    // `is_black` / `is_white` / `is_gray`.
    assert!(Color::BLACK.is_black());
    assert!(Color::WHITE.is_white());
    assert!(Color::new_rgb(0.2, 0.2, 0.2).is_gray());
    assert!(!Color::RED.is_gray());

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_management_working_color_space() {
    let _g = lock();
    let original_space = ColorManagement::working_color_space();
    let original_enabled = ColorManagement::enabled();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);
    ColorManagement::set_enabled(true);

    // The default working space is LinearSRGB (`'srgb-linear'` in r188).
    assert!(ColorManagement::enabled());
    assert_eq!(
        ColorManagement::working_color_space(),
        ColorSpace::LinearSrgb
    );
    assert_eq!(ColorSpace::LinearSrgb.as_str(), "srgb-linear");
    assert_eq!(ColorSpace::Srgb.as_str(), "srgb");
    assert_eq!(ColorSpace::NoColorSpace.as_str(), "");
    assert_eq!(ColorSpace::SrgbLinear, ColorSpace::SrgbLinear);
    assert!(ColorSpace::LinearSrgb.is_linear_srgb());
    assert!(ColorSpace::SrgbLinear.is_linear_srgb());
    assert!(ColorSpace::Srgb.is_srgb());
    assert!(ColorSpace::NoColorSpace.is_no_color_space());

    // Round-trip through the setter.
    ColorManagement::set_working_color_space(ColorSpace::Srgb);
    assert_eq!(ColorManagement::working_color_space(), ColorSpace::Srgb);
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);
    assert_eq!(
        ColorManagement::working_color_space(),
        ColorSpace::LinearSrgb
    );

    // Enabled flag.
    ColorManagement::set_enabled(false);
    assert!(!ColorManagement::enabled());
    ColorManagement::set_enabled(true);
    assert!(ColorManagement::enabled());

    ColorManagement::set_working_color_space(original_space);
    ColorManagement::set_enabled(original_enabled);
}

#[test]
fn color_management_convert_color_space() {
    let _g = lock();
    let original_space = ColorManagement::working_color_space();
    let original_enabled = ColorManagement::enabled();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);
    ColorManagement::set_enabled(true);

    // sRGB -> linear sRGB.
    let mut c = Color::new_rgb(0.2, 0.4, 0.6);
    ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::LinearSrgb);
    assert_color_near(c, 0.033104766, 0.13286832, 0.31854678, 1e-6);

    // linear sRGB -> sRGB.
    let mut c = Color::new_rgb(0.2, 0.4, 0.6);
    ColorManagement::convert_color_space(&mut c, ColorSpace::LinearSrgb, ColorSpace::Srgb);
    assert_color_near(c, 0.48453499, 0.66518948, 0.79774064, 1e-6);

    // Same space: no-op.
    let mut c = Color::new_rgb(0.2, 0.4, 0.6);
    ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::Srgb);
    assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));

    // NoColorSpace: no-op.
    let mut c = Color::new_rgb(0.2, 0.4, 0.6);
    ColorManagement::convert_color_space(&mut c, ColorSpace::NoColorSpace, ColorSpace::Srgb);
    assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));

    // Disabled: no-op.
    ColorManagement::set_enabled(false);
    let mut c = Color::new_rgb(0.2, 0.4, 0.6);
    ColorManagement::convert_color_space(&mut c, ColorSpace::Srgb, ColorSpace::LinearSrgb);
    assert_eq!(c, Color::new_rgb(0.2, 0.4, 0.6));
    ColorManagement::set_enabled(true);

    // Functional variant and working-space helpers.
    let c = ColorManagement::convert(
        Color::new_rgb(0.2, 0.4, 0.6),
        ColorSpace::Srgb,
        ColorSpace::LinearSrgb,
    );
    assert_color_near(c, 0.033104766, 0.13286832, 0.31854678, 1e-6);

    let mut c = Color::new_hex(0x808080);
    ColorManagement::from_working_color_space(&mut c, ColorSpace::Srgb);
    assert!(near(c.r, 0.5019665, 1e-5));
    let mut c = Color::new_rgb(0.5019608, 0.5019608, 0.5019608);
    ColorManagement::to_working_color_space(&mut c, ColorSpace::Srgb);
    assert!(near(c.r, 0.2158605, 1e-6));

    // Space registry and conversion metadata.
    assert!(ColorManagement::get_color_space(ColorSpace::Srgb).is_some());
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
    assert!(!ColorManagement::equals(
        ColorSpace::Srgb,
        ColorSpace::LinearSrgb
    ));
    assert!(ColorManagement::equals_gamut(
        ColorSpace::Srgb,
        ColorSpace::LinearSrgb
    ));
    assert_eq!(
        ColorManagement::get_tone_mapping_mode(ColorSpace::Srgb),
        "standard"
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

    let conversion =
        ColorManagement::get_conversion(ColorSpace::Srgb, ColorSpace::LinearSrgb).unwrap();
    assert_eq!(conversion.source_transfer, TransferFunction::Srgb);
    assert_eq!(conversion.target_transfer, TransferFunction::Linear);
    assert!(conversion.same_gamut);
    assert!(ColorManagement::get_conversion(ColorSpace::NoColorSpace, ColorSpace::Srgb).is_none());

    // The composite matrix between two spaces with identical gamuts is the
    // identity (up to floating point noise).
    let matrix = ColorManagement::get_matrix(ColorSpace::Srgb, ColorSpace::LinearSrgb).unwrap();
    for (i, expected) in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        .into_iter()
        .enumerate()
    {
        assert!(near(matrix[i], expected, 1e-5), "m[{i}] = {}", matrix[i]);
    }

    ColorManagement::set_working_color_space(original_space);
    ColorManagement::set_enabled(original_enabled);
}

#[test]
fn linear_interpolant_evaluate() {
    let times = [0.0, 1.0, 2.0, 3.0];
    let values = [0.0, 10.0, 20.0, 30.0];
    let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
    let expected = [
        [0.0],
        [0.0],
        [5.0],
        [10.0],
        [15.0],
        [20.0],
        [25.0],
        [30.0],
        [30.0],
    ];

    let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
    for (t, expected) in ts.into_iter().zip(expected) {
        assert_slice_near(interpolant.evaluate(t), &expected, 1e-6);
    }

    // vec3 stride.
    let values = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 3);
    assert_slice_near(interpolant.evaluate(0.5), &[0.5, 1.0, 1.5], 1e-6);
    assert_slice_near(interpolant.evaluate(1.5), &[2.5, 3.5, 4.5], 1e-6);
    assert_slice_near(interpolant.evaluate(2.5), &[5.5, 6.5, 7.5], 1e-6);
    assert_slice_near(interpolant.evaluate(-1.0), &[0.0, 0.0, 0.0], 1e-6);
    assert_slice_near(interpolant.evaluate(4.0), &[7.0, 8.0, 9.0], 1e-6);
}

#[test]
fn cubic_interpolant_evaluate() {
    let times = [0.0, 1.0, 2.0, 3.0];
    let values = [0.0, 10.0, 20.0, 30.0];
    let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
    let expected = [
        [0.0],
        [0.0],
        [5.0],
        [10.0],
        [15.0],
        [20.0],
        [25.0],
        [30.0],
        [30.0],
    ];

    let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
    for (t, expected) in ts.into_iter().zip(expected) {
        assert_slice_near(interpolant.evaluate(t), &expected, 1e-5);
    }

    // vec3 stride.
    let values3 = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let mut interpolant = CubicInterpolant::new(times.to_vec(), values3.to_vec(), 3);
    assert_slice_near(interpolant.evaluate(0.5), &[0.375, 0.9375, 1.5], 1e-5);
    assert_slice_near(interpolant.evaluate(1.5), &[2.375, 3.4375, 4.5], 1e-5);
    assert_slice_near(interpolant.evaluate(2.5), &[5.5, 6.5, 7.5], 1e-5);

    // Zero-slope endings.
    let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
    interpolant.set_settings(Some(InterpolantSettings {
        ending_start: Ending::ZeroSlope,
        ending_end: Ending::ZeroSlope,
    }));
    assert_slice_near(interpolant.evaluate(0.5), &[3.75], 1e-5);
    assert_slice_near(interpolant.evaluate(2.5), &[25.625], 1e-5);

    // Wrap-around endings.
    let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
    interpolant.set_settings(Some(InterpolantSettings {
        ending_start: Ending::WrapAround,
        ending_end: Ending::WrapAround,
    }));
    assert_slice_near(interpolant.evaluate(0.5), &[3.125], 1e-5);
    assert_slice_near(interpolant.evaluate(2.5), &[26.875], 1e-5);

    // Default settings are zero-curvature.
    let interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
    assert_eq!(
        interpolant.get_settings(),
        InterpolantSettings {
            ending_start: Ending::ZeroCurvature,
            ending_end: Ending::ZeroCurvature,
        }
    );
}

#[test]
fn discrete_interpolant_evaluate() {
    let times = [0.0, 1.0, 2.0, 3.0];
    let values = [0.0, 10.0, 20.0, 30.0];
    let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
    let expected = [
        [0.0],
        [0.0],
        [0.0],
        [10.0],
        [10.0],
        [20.0],
        [20.0],
        [30.0],
        [30.0],
    ];

    let mut interpolant = DiscreteInterpolant::new(times.to_vec(), values.to_vec(), 1);
    for (t, expected) in ts.into_iter().zip(expected) {
        assert_slice_near(interpolant.evaluate(t), &expected, 1e-6);
    }
}

#[test]
fn quaternion_linear_interpolant_evaluate() {
    // 90-degree rotation about Z: identity -> (0,0,sqrt(1/2),sqrt(1/2)).
    let values = [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
    assert_slice_near(interpolant.evaluate(0.0), &[0.0, 0.0, 0.0, 1.0], 1e-6);
    assert_slice_near(
        interpolant.evaluate(0.5),
        &[0.0, 0.0, 0.38268343, 0.92387953],
        1e-6,
    );
    assert_slice_near(
        interpolant.evaluate(1.0),
        &[0.0, 0.0, 0.70710677, 0.70710677],
        1e-6,
    );

    // Shortest path: (1,0,0,0) -> (0,1,0,0) is a 180-degree rotation; the
    // dot product is 0, so slerp takes the short way through (0.707,0.707,0,0).
    let values = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
    assert_slice_near(
        interpolant.evaluate(0.5),
        &[0.70710677, 0.70710677, 0.0, 0.0],
        1e-6,
    );

    // Negative dot product is flipped (shortest-path fix).
    let values = [1.0, 0.0, 0.0, 0.0, -0.5, -0.8660254, 0.0, 0.0];
    let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
    assert_slice_near(interpolant.evaluate(0.5), &[0.8660254, 0.5, 0.0, 0.0], 1e-6);

    // Two quaternions per sample (stride 8). `slerpFlat` always writes to
    // `dstOffset = 0`, so the second quaternion overwrites the first.
    let values = [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2, // sample 0
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0, // sample 1
    ];
    let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 8);
    assert_slice_near(
        interpolant.evaluate(0.0),
        &[0.0, 0.0, 0.70710677, 0.70710677, 0.0, 0.0, 0.0, 0.0],
        1e-6,
    );
    assert_slice_near(
        interpolant.evaluate(0.5),
        &[0.0, 0.70710677, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        1e-6,
    );
    assert_slice_near(
        interpolant.evaluate(1.0),
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        1e-6,
    );
}

#[test]
fn interpolant_evaluate_interval() {
    // The seek algorithm: sequential access, random access, boundary clamping
    // and the cached-index fast path must all agree.
    let times = [0.0, 1.0, 2.0, 3.0];
    let values = [0.0, 10.0, 20.0, 30.0];

    let mut sequential = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
    let mut random = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);

    let ts = [0.5, 2.5, 1.5, 0.25, 3.0, -5.0, 0.0, 1.0, 2.0, 3.5, 1.25];
    for t in ts {
        let a = sequential.evaluate(t)[0];
        let b = random.evaluate(t)[0];
        assert!(near(a, b, 1e-6), "t = {t}: {a} != {b}");
    }

    // Exact expected values from the JS reference.
    let expected = [5.0, 25.0, 15.0, 2.5, 30.0, 0.0, 0.0, 10.0, 20.0, 30.0, 12.5];
    for (t, expected) in ts.into_iter().zip(expected) {
        assert!(near(random.evaluate(t)[0], expected, 1e-6), "t = {t}");
    }

    // Boundary clamping: before the first sample copies sample 0, after the
    // last sample copies the last sample.
    let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
    assert_slice_near(interpolant.evaluate(-100.0), &[0.0], 1e-6);
    assert_eq!(interpolant.cached_index(), 0);
    assert_slice_near(interpolant.evaluate(100.0), &[30.0], 1e-6);
    assert_eq!(interpolant.cached_index(), 4);

    // Single sample: every t evaluates to that sample.
    let mut interpolant = LinearInterpolant::new(vec![0.0], vec![5.0], 1);
    assert_slice_near(interpolant.evaluate(-1.0), &[5.0], 1e-6);
    assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);
    assert_slice_near(interpolant.evaluate(1.0), &[5.0], 1e-6);

    let mut interpolant = CubicInterpolant::new(vec![0.0], vec![5.0], 1);
    assert_slice_near(interpolant.evaluate(-1.0), &[5.0], 1e-6);
    assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);
    assert_slice_near(interpolant.evaluate(1.0), &[5.0], 1e-6);

    let mut interpolant = DiscreteInterpolant::new(vec![0.0], vec![5.0], 1);
    assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);

    // Empty sample set: out-of-range reads become NaN (JS undefined).
    let mut interpolant = LinearInterpolant::new(Vec::new(), Vec::new(), 1);
    assert!(interpolant.evaluate(0.0)[0].is_nan());
}

#[test]
fn prelude_reexports_all_types() {
    // `use three_math::prelude::*;` at the top of this file brings every
    // public item of every module into scope. Each of the types below is
    // owned by the color / color-management / interpolant modules; the glob
    // re-exports also cover the remaining (currently stubbed) modules.
    let color: Color = Color::new_hex(0xff0000);
    let hsl: Hsl = color.to_hsl();
    let source: ColorSource<'static> = 0xff0000.into();
    let names: [(&str, u32); 148] = Color::NAMES;
    let space: ColorSpace = ColorSpace::LinearSrgb;
    let transfer: TransferFunction = TransferFunction::Srgb;
    let definition: ColorSpaceDefinition = ColorSpaceDefinition::linear_srgb();
    let conversion: ColorConversion =
        ColorManagement::get_conversion(ColorSpace::Srgb, ColorSpace::LinearSrgb).unwrap();
    let management: fn() -> ColorSpace = ColorManagement::working_color_space;
    let settings: InterpolantSettings = InterpolantSettings::default();
    let ending: Ending = Ending::ZeroCurvature;
    let base: InterpolantBase = InterpolantBase::new(vec![0.0], vec![0.0], 1);
    let mut linear: LinearInterpolant = LinearInterpolant::new(vec![0.0], vec![0.0], 1);
    let mut cubic: CubicInterpolant = CubicInterpolant::new(vec![0.0], vec![0.0], 1);
    let mut discrete: DiscreteInterpolant = DiscreteInterpolant::new(vec![0.0], vec![0.0], 1);
    let mut quaternion: QuaternionLinearInterpolant =
        QuaternionLinearInterpolant::new(vec![0.0], vec![0.0, 0.0, 0.0, 1.0], 4);

    assert_eq!(color.get_hex(), 0xff0000);
    assert_eq!(hsl.h, 0.0);
    assert_eq!(source, ColorSource::Hex(0xff0000));
    assert_eq!(names.len(), 148);
    assert_eq!(space, ColorSpace::LinearSrgb);
    assert_eq!(transfer, TransferFunction::Srgb);
    assert_eq!(definition.transfer, TransferFunction::Linear);
    assert!(conversion.same_gamut);
    assert_eq!(management(), ColorSpace::LinearSrgb);
    assert_eq!(settings, InterpolantSettings::default());
    assert_eq!(ending, Ending::ZeroCurvature);
    assert_eq!(base.value_size(), 1);
    assert_eq!(linear.evaluate(0.0), &[0.0]);
    assert_eq!(cubic.evaluate(0.0), &[0.0]);
    assert_eq!(discrete.evaluate(0.0), &[0.0]);
    assert_eq!(quaternion.evaluate(0.0), &[0.0, 0.0, 0.0, 1.0]);

    let trait_object: &dyn Interpolant = &linear;
    assert_eq!(trait_object.value_size(), 1);

    // The prelude and the crate root expose the *same* types (compile-time
    // type-identity check).
    fn same_type<T>(_: T, _: T) {}
    same_type(Color::new(), three_math::Color::new());
    same_type(ColorSpace::Srgb, three_math::ColorSpace::Srgb);
    same_type(Ending::ZeroCurvature, three_math::Ending::ZeroCurvature);
    same_type(
        LinearInterpolant::new(Vec::new(), Vec::new(), 0),
        three_math::LinearInterpolant::new(Vec::new(), Vec::new(), 0),
    );
    same_type(
        InterpolantSettings::default(),
        three_math::InterpolantSettings::default(),
    );
}

// ---------------------------------------------------------------------------
// Additional integration parity checks
// ---------------------------------------------------------------------------

#[test]
fn color_pod_layout_is_gpu_ready() {
    assert_eq!(size_of::<Color>(), 12);
    assert_eq!(align_of::<Color>(), 4);
    assert_eq!(size_of::<Hsl>(), 12);
    assert_eq!(align_of::<Hsl>(), 4);

    let color = Color::new_rgb(1.0, 2.0, 3.0);
    let bytes = bytemuck::bytes_of(&color);
    assert_eq!(bytes.len(), 12);
    assert_eq!(bytes[0..4], 1.0f32.to_le_bytes());
    assert_eq!(bytes[4..8], 2.0f32.to_le_bytes());
    assert_eq!(bytes[8..12], 3.0f32.to_le_bytes());

    let zero = <Color as bytemuck::Zeroable>::zeroed();
    assert_eq!(zero, Color::BLACK);
    let zero = <Hsl as bytemuck::Zeroable>::zeroed();
    assert_eq!(zero, Hsl::default());
}

#[test]
fn color_set_style_formats() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let cases: &[(&str, &str)] = &[
        ("#f00", "ff0000"),
        ("#ff0000", "ff0000"),
        ("#FF0000", "ff0000"),
        ("#00ff00", "00ff00"),
        ("#0000ff", "0000ff"),
        ("#ffffff", "ffffff"),
        ("#000000", "000000"),
        ("rgb(255,0,0)", "ff0000"),
        ("rgb( 255 , 0 , 0 )", "ff0000"),
        ("rgb(100%, 0%, 0%)", "ff0000"),
        ("rgb(50.5%,0%,0%)", "810000"),
        ("rgb(.5%,0%,0%)", "010000"),
        ("rgba(255,0,0,0.5)", "ff0000"),
        ("rgba(255,0,0)", "ff0000"),
        ("rgb(255,0,0,0.5)", "ff0000"),
        ("rgb(300,0,0)", "ff0000"),
        ("hsl(120,50%,50%)", "40bf40"),
        ("hsl(120, 50%, 50%)", "40bf40"),
        ("hsla(120,50%,50%,0.5)", "40bf40"),
        ("hsl(-120,50%,50%)", "4040bf"),
        ("hsl(+120,50%,50%)", "40bf40"),
        ("hsl(0,0%,0%)", "000000"),
    ];
    for (style, expected) in cases {
        let mut color = Color::new();
        color.set_style(style);
        assert_eq!(color.get_hex_string(), *expected, "style {style}");
    }

    // Invalid / unknown styles leave the color untouched.
    let invalid: &[&str] = &[
        "#ff0000\n",
        "#ff0000\r\n",
        "#ff0000 ",
        "#ff00000",
        "#ggg",
        "#",
        "rgb(255.0,0,0)",
        "rgb(255,0,0,)",
        "rgb(-1,0,0)",
        "rgb(255,0,0",
        "RGB(255,0,0)",
        "  red  ",
        "foo(1,2,3)",
    ];
    for style in invalid {
        let mut color = Color::new_hex(0x123456);
        color.set_style(style);
        assert_eq!(color.get_hex(), 0x123456, "style {style}");
    }

    // The function form matches and trailing text is ignored.
    let mut color = Color::new();
    color.set_style("rgb(1,2,3)extra");
    assert_eq!(color.get_hex_string(), "010203");

    ColorManagement::set_working_color_space(original);
}

#[test]
fn color_hsl_and_array_roundtrips() {
    let _g = lock();
    let original = ColorManagement::working_color_space();
    ColorManagement::set_working_color_space(ColorSpace::LinearSrgb);

    let cases: &[(f32, f32, f32)] = &[
        (0.0, 1.0, 0.5),
        (1.0 / 3.0, 1.0, 0.5),
        (0.5, 1.0, 0.5),
        (0.25, 0.5, 0.25),
        (0.0, 0.0, 0.5),
        (0.75, 0.3, 0.6),
    ];
    for &(h, s, l) in cases {
        let color = Color::new_hsl(h, s, l);
        let hsl = color.to_hsl();
        let hue_error = (hsl.h - h).abs().min(1.0 - (hsl.h - h).abs());
        assert!(hue_error < 1e-5, "h {h} -> {}", hsl.h);
        assert!(near(hsl.s, s, 1e-5), "s {s} -> {}", hsl.s);
        assert!(near(hsl.l, l, 1e-5), "l {l} -> {}", hsl.l);
    }

    let mut color = Color::new();
    color.from_array(&[0.1, 0.2, 0.3, 0.4], 1);
    assert_color_near(color, 0.2, 0.3, 0.4, 0.0);
    assert_eq!(color.to_array(), [0.2, 0.3, 0.4]);

    let mut array = [0.0_f32; 5];
    color.to_array_writable(&mut array, 2);
    assert_eq!(array, [0.0, 0.0, 0.2, 0.3, 0.4]);

    let mut color = Color::new();
    color.copy_array(&[0.5, 0.6, 0.7]);
    assert_color_near(color, 0.5, 0.6, 0.7, 0.0);

    let mut color = Color::new();
    color.set_scalar(0.3);
    assert_color_near(color, 0.3, 0.3, 0.3, 0.0);

    let mut color = Color::new();
    color.set_from_vector3([0.1, 0.2, 0.3]);
    assert_color_near(color, 0.1, 0.2, 0.3, 0.0);

    // applyMatrix3 (column-major elements).
    let mut color = Color::new_rgb(1.0, 2.0, 3.0);
    color.apply_matrix3(&[1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);
    assert_color_near(color, 14.0, 32.0, 50.0, 1e-5);

    assert_eq!(Color::new_hex(0x112233).to_json(), 0x112233);

    ColorManagement::set_working_color_space(original);
}

#[test]
fn interpolant_result_buffer_and_settings() {
    let mut interpolant = LinearInterpolant::with_result_buffer(
        vec![0.0, 1.0],
        vec![1.0, 2.0, 3.0, 4.0],
        2,
        vec![9.0, 9.0],
    );
    assert_eq!(interpolant.result_buffer(), &[9.0, 9.0]);
    assert_slice_near(interpolant.copy_sample_value(1), &[3.0, 4.0], 0.0);
    assert_slice_near(interpolant.evaluate(0.5), &[2.0, 3.0], 1e-6);
    assert_eq!(interpolant.result_buffer(), &[2.0, 3.0]);

    let mut interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![1.0, 2.0], 1);
    assert!(interpolant.copy_sample_value(5)[0].is_nan());

    let mut interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
    assert_eq!(interpolant.value_size(), 1);
    assert_eq!(interpolant.parameter_positions(), &[0.0, 1.0]);
    assert_eq!(interpolant.sample_values(), &[0.0, 1.0]);
    assert_eq!(interpolant.cached_index(), 0);
    assert_eq!(interpolant.get_settings(), InterpolantSettings::default());

    let settings = InterpolantSettings {
        ending_start: Ending::ZeroSlope,
        ending_end: Ending::WrapAround,
    };
    interpolant.set_settings(Some(settings));
    assert_eq!(interpolant.get_settings(), settings);
    interpolant.set_settings(None);
    assert_eq!(interpolant.get_settings(), InterpolantSettings::default());

    // Base storage is reachable through the trait.
    let base = Interpolant::base(&interpolant);
    assert_eq!(base.value_size(), 1);
    let base = Interpolant::base_mut(&mut interpolant);
    base.set_cached_index(1);
    assert_eq!(interpolant.cached_index(), 1);
}

#[test]
fn interpolant_pod_and_ending_constants() {
    assert_eq!(size_of::<Ending>(), 2);
    assert_eq!(size_of::<InterpolantSettings>(), 4);
    let zero = <Ending as bytemuck::Zeroable>::zeroed();
    assert_eq!(zero, Ending::ZeroCurvature);
    let zero = <InterpolantSettings as bytemuck::Zeroable>::zeroed();
    assert_eq!(zero, InterpolantSettings::default());

    assert_eq!(Ending::ZeroCurvature.as_str(), "ZeroCurvatureEnding");
    assert_eq!(Ending::ZeroSlope.as_str(), "ZeroSlopeEnding");
    assert_eq!(Ending::WrapAround.as_str(), "WrapAroundEnding");
    assert_eq!(Ending::ZERO_CURVATURE_ENDING, 2400);
    assert_eq!(Ending::ZERO_SLOPE_ENDING, 2401);
    assert_eq!(Ending::WRAP_AROUND_ENDING, 2402);
}

#[test]
fn color_space_parsing_and_display() {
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
fn srgb_linear_functions() {
    assert_eq!(srgb_to_linear(0.0), 0.0);
    assert_eq!(srgb_to_linear(1.0), 1.0);
    assert_eq!(linear_to_srgb(0.0), 0.0);
    assert_eq!(linear_to_srgb(1.0), 1.0);
    assert!(near(srgb_to_linear(0.5), 0.21404114, 1e-6));
    assert!(near(linear_to_srgb(0.5), 0.73536064, 1e-6));
    assert!(near(srgb_to_linear(0.04045), 0.0031308073, 1e-6));
    assert!(near(linear_to_srgb(0.0031308), 0.040453577, 1e-6));
    assert_eq!(ColorManagement::srgb_to_linear(0.5), srgb_to_linear(0.5));
    assert_eq!(ColorManagement::linear_to_srgb(0.5), linear_to_srgb(0.5));
}
