//! Colors: RGB, HSL, CSS-style parsing and color-space conversion.
//!
//! 1:1 port of Three.js r188
//! [`Color.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Color.js).
//!
//! A [`Color`] stores its `r`, `g`, `b` components in the **linear working
//! color space** (see [`ColorManagement`](crate::ColorManagement)), which
//! defaults to `LinearSRGBColorSpace`. Inputs that conventionally use sRGB —
//! hexadecimal triplets, CSS strings and X11 color names — are converted to the
//! working space automatically.
//!
//! ```
//! use three_math::Color;
//!
//! let color = Color::new_hex(0x112233);
//! assert_eq!(color.get_hex(), 0x112233);
//! assert_eq!(color.get_hex_string(), "112233");
//! assert_eq!(color.get_style(), "rgb(17,34,51)");
//!
//! let mut color = Color::new();
//! color.set_style("hsl(120, 50%, 50%)");
//! assert_eq!(color.get_hex_string(), "40bf40");
//! ```
//!
//! ## API shape
//!
//! Three.js methods return `this` for chaining. Rust methods take `&mut self`
//! and return `&mut Self`, so `color.set_rgb(..).multiply_scalar(..)` works.
//! Because `Color` is `Copy`, mutating methods can also be called on a
//! temporary in a chain: `Color::new_hex(0xff0000).multiply_scalar(0.5);`.
//!
//! Upstream overloads that take an optional `colorSpace` argument are split
//! into a defaulted method (`set_rgb`, `get_hex`, ...) and an explicit
//! `*_in`/`*_with` variant (`set_rgb_in`, `get_hex_in`, ...).
//!
//! The upstream constants and the test fixtures are copied verbatim from the
//! JavaScript source with full precision, so the two clippy lints below are
//! allowed for this module.
//!
//! Mutating methods return `&mut Self` for Three.js-style chaining; the return
//! value is frequently discarded on purpose, so `unused_results` is allowed.
#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint,
    unused_results
)]

use crate::color_management::{ColorManagement, ColorSpace};

/// The X11 / CSS named-color table (upstream `Color.NAMES`).
///
/// 148 entries: the 147 unique CSS named colors plus the duplicates
/// (`aqua`/`cyan`, `fuchsia`/`magenta`, `gray`/`grey`, ...). Names are
/// lower-case; lookups are case-insensitive.
pub const COLOR_NAMES: [(&str, u32); 148] = [
    ("aliceblue", 0xF0F8FF),
    ("antiquewhite", 0xFAEBD7),
    ("aqua", 0x00FFFF),
    ("aquamarine", 0x7FFFD4),
    ("azure", 0xF0FFFF),
    ("beige", 0xF5F5DC),
    ("bisque", 0xFFE4C4),
    ("black", 0x000000),
    ("blanchedalmond", 0xFFEBCD),
    ("blue", 0x0000FF),
    ("blueviolet", 0x8A2BE2),
    ("brown", 0xA52A2A),
    ("burlywood", 0xDEB887),
    ("cadetblue", 0x5F9EA0),
    ("chartreuse", 0x7FFF00),
    ("chocolate", 0xD2691E),
    ("coral", 0xFF7F50),
    ("cornflowerblue", 0x6495ED),
    ("cornsilk", 0xFFF8DC),
    ("crimson", 0xDC143C),
    ("cyan", 0x00FFFF),
    ("darkblue", 0x00008B),
    ("darkcyan", 0x008B8B),
    ("darkgoldenrod", 0xB8860B),
    ("darkgray", 0xA9A9A9),
    ("darkgreen", 0x006400),
    ("darkgrey", 0xA9A9A9),
    ("darkkhaki", 0xBDB76B),
    ("darkmagenta", 0x8B008B),
    ("darkolivegreen", 0x556B2F),
    ("darkorange", 0xFF8C00),
    ("darkorchid", 0x9932CC),
    ("darkred", 0x8B0000),
    ("darksalmon", 0xE9967A),
    ("darkseagreen", 0x8FBC8F),
    ("darkslateblue", 0x483D8B),
    ("darkslategray", 0x2F4F4F),
    ("darkslategrey", 0x2F4F4F),
    ("darkturquoise", 0x00CED1),
    ("darkviolet", 0x9400D3),
    ("deeppink", 0xFF1493),
    ("deepskyblue", 0x00BFFF),
    ("dimgray", 0x696969),
    ("dimgrey", 0x696969),
    ("dodgerblue", 0x1E90FF),
    ("firebrick", 0xB22222),
    ("floralwhite", 0xFFFAF0),
    ("forestgreen", 0x228B22),
    ("fuchsia", 0xFF00FF),
    ("gainsboro", 0xDCDCDC),
    ("ghostwhite", 0xF8F8FF),
    ("gold", 0xFFD700),
    ("goldenrod", 0xDAA520),
    ("gray", 0x808080),
    ("green", 0x008000),
    ("greenyellow", 0xADFF2F),
    ("grey", 0x808080),
    ("honeydew", 0xF0FFF0),
    ("hotpink", 0xFF69B4),
    ("indianred", 0xCD5C5C),
    ("indigo", 0x4B0082),
    ("ivory", 0xFFFFF0),
    ("khaki", 0xF0E68C),
    ("lavender", 0xE6E6FA),
    ("lavenderblush", 0xFFF0F5),
    ("lawngreen", 0x7CFC00),
    ("lemonchiffon", 0xFFFACD),
    ("lightblue", 0xADD8E6),
    ("lightcoral", 0xF08080),
    ("lightcyan", 0xE0FFFF),
    ("lightgoldenrodyellow", 0xFAFAD2),
    ("lightgray", 0xD3D3D3),
    ("lightgreen", 0x90EE90),
    ("lightgrey", 0xD3D3D3),
    ("lightpink", 0xFFB6C1),
    ("lightsalmon", 0xFFA07A),
    ("lightseagreen", 0x20B2AA),
    ("lightskyblue", 0x87CEFA),
    ("lightslategray", 0x778899),
    ("lightslategrey", 0x778899),
    ("lightsteelblue", 0xB0C4DE),
    ("lightyellow", 0xFFFFE0),
    ("lime", 0x00FF00),
    ("limegreen", 0x32CD32),
    ("linen", 0xFAF0E6),
    ("magenta", 0xFF00FF),
    ("maroon", 0x800000),
    ("mediumaquamarine", 0x66CDAA),
    ("mediumblue", 0x0000CD),
    ("mediumorchid", 0xBA55D3),
    ("mediumpurple", 0x9370DB),
    ("mediumseagreen", 0x3CB371),
    ("mediumslateblue", 0x7B68EE),
    ("mediumspringgreen", 0x00FA9A),
    ("mediumturquoise", 0x48D1CC),
    ("mediumvioletred", 0xC71585),
    ("midnightblue", 0x191970),
    ("mintcream", 0xF5FFFA),
    ("mistyrose", 0xFFE4E1),
    ("moccasin", 0xFFE4B5),
    ("navajowhite", 0xFFDEAD),
    ("navy", 0x000080),
    ("oldlace", 0xFDF5E6),
    ("olive", 0x808000),
    ("olivedrab", 0x6B8E23),
    ("orange", 0xFFA500),
    ("orangered", 0xFF4500),
    ("orchid", 0xDA70D6),
    ("palegoldenrod", 0xEEE8AA),
    ("palegreen", 0x98FB98),
    ("paleturquoise", 0xAFEEEE),
    ("palevioletred", 0xDB7093),
    ("papayawhip", 0xFFEFD5),
    ("peachpuff", 0xFFDAB9),
    ("peru", 0xCD853F),
    ("pink", 0xFFC0CB),
    ("plum", 0xDDA0DD),
    ("powderblue", 0xB0E0E6),
    ("purple", 0x800080),
    ("rebeccapurple", 0x663399),
    ("red", 0xFF0000),
    ("rosybrown", 0xBC8F8F),
    ("royalblue", 0x4169E1),
    ("saddlebrown", 0x8B4513),
    ("salmon", 0xFA8072),
    ("sandybrown", 0xF4A460),
    ("seagreen", 0x2E8B57),
    ("seashell", 0xFFF5EE),
    ("sienna", 0xA0522D),
    ("silver", 0xC0C0C0),
    ("skyblue", 0x87CEEB),
    ("slateblue", 0x6A5ACD),
    ("slategray", 0x708090),
    ("slategrey", 0x708090),
    ("snow", 0xFFFAFA),
    ("springgreen", 0x00FF7F),
    ("steelblue", 0x4682B4),
    ("tan", 0xD2B48C),
    ("teal", 0x008080),
    ("thistle", 0xD8BFD8),
    ("tomato", 0xFF6347),
    ("turquoise", 0x40E0D0),
    ("violet", 0xEE82EE),
    ("wheat", 0xF5DEB3),
    ("white", 0xFFFFFF),
    ("whitesmoke", 0xF5F5F5),
    ("yellow", 0xFFFF00),
    ("yellowgreen", 0x9ACD32),
];

/// Looks up an X11 / CSS color name (case-insensitive).
///
/// ```
/// use three_math::color::color_name_hex;
/// assert_eq!(color_name_hex("ReD"), Some(0xFF0000));
/// assert_eq!(color_name_hex("not-a-color"), None);
/// ```
#[must_use]
pub fn color_name_hex(name: &str) -> Option<u32> {
    COLOR_NAMES
        .iter()
        .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
        .map(|(_, hex)| *hex)
}

/// A color in the linear working color space.
///
/// `r`, `g` and `b` are `f32` components. The default color is white
/// (`r = g = b = 1`), matching `new THREE.Color()`.
///
/// ```
/// use three_math::Color;
/// let white = Color::new();
/// assert_eq!(white, Color::WHITE);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    /// Red component (linear working space).
    pub r: f32,
    /// Green component (linear working space).
    pub g: f32,
    /// Blue component (linear working space).
    pub b: f32,
}

#[allow(unsafe_code)]
// SAFETY: `Color` is a `#[repr(C)]` struct of three `f32`s with no padding.
// Every bit pattern is a valid `Color` and it contains no pointers or interior
// mutability, so it is safe to cast to/from bytes.
unsafe impl bytemuck::Pod for Color {}

#[allow(unsafe_code)]
// SAFETY: All-zero bytes produce a valid `Color` (`r = g = b = 0.0`).
unsafe impl bytemuck::Zeroable for Color {}

impl Default for Color {
    /// Returns white (`r = g = b = 1`), matching `new THREE.Color()`.
    fn default() -> Self {
        Self::WHITE
    }
}

impl Color {
    /// Black (`0x000000`).
    pub const BLACK: Color = Color {
        r: 0.0,
        g: 0.0,
        b: 0.0,
    };
    /// White (`0xffffff`).
    pub const WHITE: Color = Color {
        r: 1.0,
        g: 1.0,
        b: 1.0,
    };
    /// Red (`0xff0000`).
    pub const RED: Color = Color {
        r: 1.0,
        g: 0.0,
        b: 0.0,
    };
    /// Green (`0x00ff00`).
    pub const GREEN: Color = Color {
        r: 0.0,
        g: 1.0,
        b: 0.0,
    };
    /// Blue (`0x0000ff`).
    pub const BLUE: Color = Color {
        r: 0.0,
        g: 0.0,
        b: 1.0,
    };

    /// The X11 / CSS named-color table (upstream `Color.NAMES`).
    pub const NAMES: [(&'static str, u32); 148] = COLOR_NAMES;

    /// Constructs a new white color (`new THREE.Color()`).
    #[must_use]
    pub const fn new() -> Self {
        Self::WHITE
    }

    /// Constructs a color from a hexadecimal triplet, interpreted as sRGB
    /// (upstream `new Color(hex)`).
    #[must_use]
    pub fn new_hex(hex: u32) -> Self {
        let mut color = Self::new();
        color.set_hex(hex);
        color
    }

    /// Constructs a color from RGB components in the working color space
    /// (upstream `new Color(r, g, b)`).
    #[must_use]
    pub fn new_rgb(r: f32, g: f32, b: f32) -> Self {
        let mut color = Self::new();
        color.set_rgb(r, g, b);
        color
    }

    /// Constructs a color from HSL components in the working color space.
    #[must_use]
    pub fn new_hsl(h: f32, s: f32, l: f32) -> Self {
        let mut color = Self::new();
        color.set_hsl(h, s, l);
        color
    }

    /// Constructs a copy of `color`.
    #[must_use]
    pub const fn new_color(color: Color) -> Self {
        color
    }

    /// Sets the color from a single source: a [`Color`], a hexadecimal
    /// triplet, a CSS-style string, an `(r, g, b)` tuple or a scalar.
    ///
    /// This mirrors the JS overload `set(r, g, b)`:
    ///
    /// ```
    /// use three_math::Color;
    /// let mut c = Color::new();
    /// c.set(0xff0000);          // hex
    /// c.set("red");             // CSS string
    /// c.set((1.0, 0.0, 0.0));   // RGB tuple
    /// c.set(Color::BLUE);       // another color
    /// ```
    pub fn set<'a, S: Into<ColorSource<'a>>>(&mut self, source: S) -> &mut Self {
        match source.into() {
            ColorSource::Color(color) => *self = color,
            ColorSource::Hex(hex) => {
                self.set_hex(hex);
            }
            ColorSource::Style(style) => {
                self.set_style(style);
            }
            ColorSource::Rgb(r, g, b) => {
                self.set_rgb(r, g, b);
            }
        }
        self
    }

    /// Sets all three components to `scalar`.
    pub fn set_scalar(&mut self, scalar: f32) -> &mut Self {
        self.r = scalar;
        self.g = scalar;
        self.b = scalar;
        self
    }

    /// Sets the color from a hexadecimal triplet interpreted as sRGB
    /// (upstream `setHex(hex)`).
    ///
    /// Bits above bit 23 are ignored, matching the JS `hex >> 16 & 255`
    /// arithmetic.
    pub fn set_hex(&mut self, hex: u32) -> &mut Self {
        self.set_hex_in(hex, ColorSpace::Srgb)
    }

    /// Sets the color from a hexadecimal triplet in `color_space`
    /// (upstream `setHex(hex, colorSpace)`).
    pub fn set_hex_in(&mut self, hex: u32, color_space: ColorSpace) -> &mut Self {
        self.r = (((hex >> 16) & 255) as f32) / 255.0;
        self.g = (((hex >> 8) & 255) as f32) / 255.0;
        self.b = ((hex & 255) as f32) / 255.0;
        ColorManagement::color_space_to_working(self, color_space);
        self
    }

    /// Sets the color from RGB components in the current working color space
    /// (upstream `setRGB(r, g, b)`).
    ///
    /// No clamping is performed, matching upstream.
    pub fn set_rgb(&mut self, r: f32, g: f32, b: f32) -> &mut Self {
        let working = ColorManagement::working_color_space();
        self.set_rgb_in(r, g, b, working)
    }

    /// Sets the color from RGB components in `color_space`
    /// (upstream `setRGB(r, g, b, colorSpace)`).
    pub fn set_rgb_in(&mut self, r: f32, g: f32, b: f32, color_space: ColorSpace) -> &mut Self {
        self.r = r;
        self.g = g;
        self.b = b;
        ColorManagement::color_space_to_working(self, color_space);
        self
    }

    /// Sets the color from HSL components in the current working color space
    /// (upstream `setHSL(h, s, l)`).
    ///
    /// `h = euclidean_modulo(h, 1)`, `s = clamp(s, 0, 1)`, `l = clamp(l, 0, 1)`.
    pub fn set_hsl(&mut self, h: f32, s: f32, l: f32) -> &mut Self {
        let working = ColorManagement::working_color_space();
        self.set_hsl_in(h, s, l, working)
    }

    /// Sets the color from HSL components in `color_space`
    /// (upstream `setHSL(h, s, l, colorSpace)`).
    ///
    /// `h = euclidean_modulo(h, 1)`, `s = clamp(s, 0, 1)`, `l = clamp(l, 0, 1)`.
    pub fn set_hsl_in(&mut self, h: f32, s: f32, l: f32, color_space: ColorSpace) -> &mut Self {
        // h, s, l ranges are in 0.0 - 1.0
        let h = euclidean_modulo(h, 1.0);
        let s = s.clamp(0.0, 1.0);
        let l = l.clamp(0.0, 1.0);

        if s == 0.0 {
            self.r = l;
            self.g = l;
            self.b = l;
        } else {
            let p = if l <= 0.5 {
                l * (1.0 + s)
            } else {
                l + s - (l * s)
            };
            let q = (2.0 * l) - p;

            self.r = hue2rgb(q, p, h + 1.0 / 3.0);
            self.g = hue2rgb(q, p, h);
            self.b = hue2rgb(q, p, h - 1.0 / 3.0);
        }

        ColorManagement::color_space_to_working(self, color_space);
        self
    }

    /// Sets the color from a CSS-style string interpreted as sRGB
    /// (upstream `setStyle(style)`).
    ///
    /// Supports `#rgb`, `#rrggbb`, `rgb()`, `rgba()`, `hsl()`, `hsla()` and all
    /// 148 X11 color names. Alpha components are ignored (upstream only emits
    /// a warning).
    ///
    /// ```
    /// use three_math::Color;
    /// let mut c = Color::new();
    /// c.set_style("#f00");
    /// assert_eq!(c.get_hex(), 0xff0000);
    /// ```
    pub fn set_style(&mut self, style: &str) -> &mut Self {
        self.set_style_in(style, ColorSpace::Srgb)
    }

    /// Sets the color from a CSS-style string in `color_space`
    /// (upstream `setStyle(style, colorSpace)`).
    ///
    /// Supports `#rgb`, `#rrggbb`, `rgb()`, `rgba()`, `hsl()`, `hsla()` and all
    /// 148 X11 color names. Alpha components are ignored (upstream only emits
    /// a warning).
    pub fn set_style_in(&mut self, style: &str, color_space: ColorSpace) -> &mut Self {
        // 1. rgb / hsl function form: /^(\w+)\(([^\)]*)\)/
        if let Some((name, components)) = parse_function_form(style) {
            match name {
                "rgb" | "rgba" => {
                    // rgb(255,0,0) rgba(255,0,0,0.5)
                    if let Some((r, g, b, _alpha)) = parse_rgb_int(components) {
                        return self.set_rgb_in(
                            (r.min(255) as f32) / 255.0,
                            (g.min(255) as f32) / 255.0,
                            (b.min(255) as f32) / 255.0,
                            color_space,
                        );
                    }
                    // rgb(100%,0%,0%) rgb(50.5%,0%,0%)
                    if let Some((r, g, b, _alpha)) = parse_rgb_percent(components) {
                        return self.set_rgb_in(
                            r.min(100.0) / 100.0,
                            g.min(100.0) / 100.0,
                            b.min(100.0) / 100.0,
                            color_space,
                        );
                    }
                }
                "hsl" | "hsla" => {
                    // hsl(120,50%,50%) hsl(-120,50%,50%)
                    if let Some((h, s, l, _alpha)) = parse_hsl(components) {
                        return self.set_hsl_in(h / 360.0, s / 100.0, l / 100.0, color_space);
                    }
                }
                _ => {
                    // Upstream warns: "Color: Unknown color model <style>".
                }
            }
            // The function form matched: never fall through to hex / names.
            return self;
        }

        // 2. hex color: /^\#([A-Fa-f\d]+)$/
        if let Some(hex) = parse_hex(style) {
            match hex.len() {
                3 => {
                    // #ff0
                    return self.set_rgb_in(
                        hex_digit(hex.as_bytes()[0]) as f32 / 15.0,
                        hex_digit(hex.as_bytes()[1]) as f32 / 15.0,
                        hex_digit(hex.as_bytes()[2]) as f32 / 15.0,
                        color_space,
                    );
                }
                6 => {
                    // #ff0000
                    let value = u32::from_str_radix(hex, 16).unwrap_or(0);
                    return self.set_hex_in(value, color_space);
                }
                _ => {
                    // Upstream warns: "Color: Invalid hex color <style>".
                }
            }
            return self;
        }

        // 3. X11 color name
        if !style.is_empty() {
            return self.set_name_in(style, color_space);
        }

        self
    }

    /// Sets the color from an X11 color name interpreted as sRGB
    /// (upstream `setColorName(style)`).
    ///
    /// Unknown names leave the color unchanged (upstream only warns).
    pub fn set_name(&mut self, name: &str) -> &mut Self {
        self.set_name_in(name, ColorSpace::Srgb)
    }

    /// Sets the color from an X11 color name in `color_space`
    /// (upstream `setColorName(style, colorSpace)`).
    pub fn set_name_in(&mut self, name: &str, color_space: ColorSpace) -> &mut Self {
        if let Some(hex) = color_name_hex(name) {
            self.set_hex_in(hex, color_space);
        }
        self
    }

    /// Alias of [`set_name_in`](Self::set_name_in).
    pub fn set_color_name(&mut self, name: &str, color_space: ColorSpace) -> &mut Self {
        self.set_name_in(name, color_space)
    }

    /// Copies the components of `color` into `self` (upstream `copy`).
    ///
    /// Use the derived [`Clone::clone`] for a copy of this color.
    #[allow(clippy::should_implement_trait)]
    pub fn copy(&mut self, color: &Color) -> &mut Self {
        self.r = color.r;
        self.g = color.g;
        self.b = color.b;
        self
    }

    /// Copies `color` and converts it from sRGB to linear sRGB
    /// (upstream `copySRGBToLinear`).
    pub fn copy_srgb_to_linear(&mut self, color: &Color) -> &mut Self {
        self.r = ColorManagement::srgb_to_linear(color.r);
        self.g = ColorManagement::srgb_to_linear(color.g);
        self.b = ColorManagement::srgb_to_linear(color.b);
        self
    }

    /// Copies `color` and converts it from linear sRGB to sRGB
    /// (upstream `copyLinearToSRGB`).
    pub fn copy_linear_to_srgb(&mut self, color: &Color) -> &mut Self {
        self.r = ColorManagement::linear_to_srgb(color.r);
        self.g = ColorManagement::linear_to_srgb(color.g);
        self.b = ColorManagement::linear_to_srgb(color.b);
        self
    }

    /// Converts this color from sRGB to linear sRGB
    /// (upstream `convertSRGBToLinear`).
    pub fn convert_srgb_to_linear(&mut self) -> &mut Self {
        let color = *self;
        self.copy_srgb_to_linear(&color)
    }

    /// Converts this color from linear sRGB to sRGB
    /// (upstream `convertLinearToSRGB`).
    pub fn convert_linear_to_srgb(&mut self) -> &mut Self {
        let color = *self;
        self.copy_linear_to_srgb(&color)
    }

    /// Returns the hexadecimal triplet of this color, converting from the
    /// working space to sRGB (upstream `getHex()`).
    #[must_use]
    pub fn get_hex(&self) -> u32 {
        self.get_hex_in(ColorSpace::Srgb)
    }

    /// Returns the hexadecimal triplet of this color in `color_space`
    /// (upstream `getHex(colorSpace)`).
    #[must_use]
    pub fn get_hex_in(&self, color_space: ColorSpace) -> u32 {
        let mut color = *self;
        ColorManagement::from_working_color_space(&mut color, color_space);
        let r = js_round(clamp(color.r * 255.0, 0.0, 255.0)) as u32;
        let g = js_round(clamp(color.g * 255.0, 0.0, 255.0)) as u32;
        let b = js_round(clamp(color.b * 255.0, 0.0, 255.0)) as u32;
        r * 65536 + g * 256 + b
    }

    /// Returns the hexadecimal triplet as a six-character string
    /// (upstream `getHexString()`).
    #[must_use]
    pub fn get_hex_string(&self) -> String {
        self.get_hex_string_in(ColorSpace::Srgb)
    }

    /// Returns the hexadecimal triplet as a six-character string in
    /// `color_space` (upstream `getHexString(colorSpace)`).
    #[must_use]
    pub fn get_hex_string_in(&self, color_space: ColorSpace) -> String {
        format!("{:06x}", self.get_hex_in(color_space) & 0xFFFFFF)
    }

    /// Converts this color to HSL and stores the result in `target`
    /// (upstream `getHSL(target)`), using the working color space.
    pub fn get_hsl<'a>(&self, target: &'a mut Hsl) -> &'a mut Hsl {
        let working = ColorManagement::working_color_space();
        self.get_hsl_in(target, working)
    }

    /// Converts this color to HSL and stores the result in `target`
    /// (upstream `getHSL(target, colorSpace)`).
    pub fn get_hsl_in<'a>(&self, target: &'a mut Hsl, color_space: ColorSpace) -> &'a mut Hsl {
        let mut color = *self;
        ColorManagement::from_working_color_space(&mut color, color_space);

        let r = color.r;
        let g = color.g;
        let b = color.b;

        let max = js_max3(r, g, b);
        let min = js_min3(r, g, b);

        let lightness = (min + max) / 2.0;

        let (hue, saturation) = if min == max {
            (0.0, 0.0)
        } else {
            let delta = max - min;
            let saturation = if lightness <= 0.5 {
                delta / (max + min)
            } else {
                delta / (2.0 - max - min)
            };
            let hue = if max == r {
                (g - b) / delta + if g < b { 6.0 } else { 0.0 }
            } else if max == g {
                (b - r) / delta + 2.0
            } else {
                (r - g) / delta + 4.0
            };
            (hue / 6.0, saturation)
        };

        target.h = hue;
        target.s = saturation;
        target.l = lightness;
        target
    }

    /// Returns the HSL representation of this color in the working space.
    #[must_use]
    pub fn to_hsl(&self) -> Hsl {
        let mut hsl = Hsl::default();
        self.get_hsl(&mut hsl);
        hsl
    }

    /// Copies this color, converted to `color_space`, into `target`
    /// (upstream `getRGB(target, colorSpace)`).
    pub fn get_rgb<'a>(&self, target: &'a mut Color) -> &'a mut Color {
        let working = ColorManagement::working_color_space();
        self.get_rgb_in(target, working)
    }

    /// Copies this color, converted to `color_space`, into `target`
    /// (upstream `getRGB(target, colorSpace)`).
    pub fn get_rgb_in<'a>(&self, target: &'a mut Color, color_space: ColorSpace) -> &'a mut Color {
        let mut color = *self;
        ColorManagement::from_working_color_space(&mut color, color_space);
        *target = color;
        target
    }

    /// Returns the CSS style string of this color in sRGB
    /// (upstream `getStyle()`), e.g. `rgb(255,0,0)`.
    #[must_use]
    pub fn get_style(&self) -> String {
        self.get_style_in(ColorSpace::Srgb)
    }

    /// Returns the CSS style string of this color in `color_space`
    /// (upstream `getStyle(colorSpace)`).
    ///
    /// For sRGB this is `rgb(r,g,b)`; for any other space it is the CSS Color
    /// Module Level 4 form `color(<space> r g b)` with three decimal places.
    #[must_use]
    pub fn get_style_in(&self, color_space: ColorSpace) -> String {
        let mut color = *self;
        ColorManagement::from_working_color_space(&mut color, color_space);

        let r = color.r;
        let g = color.g;
        let b = color.b;

        if color_space != ColorSpace::Srgb {
            // Requires CSS Color Module Level 4.
            return format!(
                "color({} {} {} {})",
                color_space.as_str(),
                js_to_fixed(r, 3),
                js_to_fixed(g, 3),
                js_to_fixed(b, 3),
            );
        }

        format!(
            "rgb({},{},{})",
            js_round(r * 255.0) as i32,
            js_round(g * 255.0) as i32,
            js_round(b * 255.0) as i32,
        )
    }

    /// Adds the HSL offsets to this color (upstream `offsetHSL(h, s, l)`).
    pub fn offset_hsl(&mut self, h: f32, s: f32, l: f32) -> &mut Self {
        let mut hsl = Hsl::default();
        self.get_hsl(&mut hsl);
        self.set_hsl(hsl.h + h, hsl.s + s, hsl.l + l)
    }

    /// Adds the components of `color` to `self` (upstream `add`).
    pub fn add(&mut self, color: &Color) -> &mut Self {
        self.r += color.r;
        self.g += color.g;
        self.b += color.b;
        self
    }

    /// Sets `self` to `color1 + color2` (upstream `addColors`).
    pub fn add_colors(&mut self, color1: &Color, color2: &Color) -> &mut Self {
        self.r = color1.r + color2.r;
        self.g = color1.g + color2.g;
        self.b = color1.b + color2.b;
        self
    }

    /// Adds `s` to every component (upstream `addScalar`).
    pub fn add_scalar(&mut self, s: f32) -> &mut Self {
        self.r += s;
        self.g += s;
        self.b += s;
        self
    }

    /// Subtracts `color` from `self`, clamping each component to a minimum of
    /// `0` (upstream `sub`).
    pub fn sub(&mut self, color: &Color) -> &mut Self {
        self.r = js_max(0.0, self.r - color.r);
        self.g = js_max(0.0, self.g - color.g);
        self.b = js_max(0.0, self.b - color.b);
        self
    }

    /// Multiplies `self` component-wise by `color` (upstream `multiply`).
    pub fn multiply(&mut self, color: &Color) -> &mut Self {
        self.r *= color.r;
        self.g *= color.g;
        self.b *= color.b;
        self
    }

    /// Multiplies every component by `s` (upstream `multiplyScalar`).
    pub fn multiply_scalar(&mut self, s: f32) -> &mut Self {
        self.r *= s;
        self.g *= s;
        self.b *= s;
        self
    }

    /// Linearly interpolates `self` toward `color` by `alpha`
    /// (upstream `lerp`).
    pub fn lerp(&mut self, color: &Color, alpha: f32) -> &mut Self {
        self.r += (color.r - self.r) * alpha;
        self.g += (color.g - self.g) * alpha;
        self.b += (color.b - self.b) * alpha;
        self
    }

    /// Linearly interpolates between `color1` and `color2` by `alpha`
    /// (upstream `lerpColors`).
    pub fn lerp_colors(&mut self, color1: &Color, color2: &Color, alpha: f32) -> &mut Self {
        self.r = color1.r + (color2.r - color1.r) * alpha;
        self.g = color1.g + (color2.g - color1.g) * alpha;
        self.b = color1.b + (color2.b - color1.b) * alpha;
        self
    }

    /// Linearly interpolates the HSL representation of `self` toward `color`
    /// by `alpha` (upstream `lerpHSL`).
    pub fn lerp_hsl(&mut self, color: &Color, alpha: f32) -> &mut Self {
        let mut a = Hsl::default();
        let mut b = Hsl::default();
        self.get_hsl(&mut a);
        color.get_hsl(&mut b);

        // grays have no hue, so use the hue of the other color
        if a.s == 0.0 {
            a.h = b.h;
        }
        if b.s == 0.0 {
            b.h = a.h;
        }

        let h = js_lerp(a.h, b.h, alpha);
        let s = js_lerp(a.s, b.s, alpha);
        let l = js_lerp(a.l, b.l, alpha);

        self.set_hsl(h, s, l)
    }

    /// Sets the components from a `[r, g, b]` array
    /// (upstream `setFromVector3`).
    pub fn set_from_vector3(&mut self, v: [f32; 3]) -> &mut Self {
        self.r = v[0];
        self.g = v[1];
        self.b = v[2];
        self
    }

    /// Transforms this color with a column-major 3×3 matrix
    /// (upstream `applyMatrix3`).
    ///
    /// `elements` is the `Matrix3::elements` array (`elements[0..3]` is
    /// column 0).
    pub fn apply_matrix3(&mut self, elements: &[f32; 9]) -> &mut Self {
        let r = self.r;
        let g = self.g;
        let b = self.b;
        let e = elements;

        self.r = e[0] * r + e[3] * g + e[6] * b;
        self.g = e[1] * r + e[4] * g + e[7] * b;
        self.b = e[2] * r + e[5] * g + e[8] * b;
        self
    }

    /// Returns `true` when all components are exactly equal
    /// (upstream `equals`).
    #[must_use]
    pub const fn equals(&self, c: &Color) -> bool {
        c.r == self.r && c.g == self.g && c.b == self.b
    }

    /// Sets the components from `array[offset..offset + 3]`
    /// (upstream `fromArray`).
    ///
    /// Missing components become `NaN`, matching JavaScript `undefined`
    /// arithmetic.
    pub fn from_array(&mut self, array: &[f32], offset: usize) -> &mut Self {
        self.r = array.get(offset).copied().unwrap_or(f32::NAN);
        self.g = array.get(offset + 1).copied().unwrap_or(f32::NAN);
        self.b = array.get(offset + 2).copied().unwrap_or(f32::NAN);
        self
    }

    /// Sets the components from the first three entries of `array`
    /// (upstream `fromArray(array, 0)`).
    pub fn copy_array(&mut self, array: &[f32]) -> &mut Self {
        self.from_array(array, 0)
    }

    /// Returns the components as `[r, g, b]` (upstream `toArray()`).
    #[must_use]
    pub const fn to_array(&self) -> [f32; 3] {
        [self.r, self.g, self.b]
    }

    /// Writes the components into `array[offset..offset + 3]`
    /// (upstream `toArray(array, offset)`).
    ///
    /// Components that do not fit are silently dropped; returns `array`.
    pub fn to_array_writable<'a>(&self, array: &'a mut [f32], offset: usize) -> &'a mut [f32] {
        let values = self.to_array();
        for (i, value) in values.into_iter().enumerate() {
            if let Some(slot) = array.get_mut(offset + i) {
                *slot = value;
            }
        }
        array
    }

    /// Serializes the color as its sRGB hexadecimal triplet
    /// (upstream `toJSON`).
    #[must_use]
    pub fn to_json(&self) -> u32 {
        self.get_hex()
    }

    /// Returns `true` when all components are exactly `0`.
    #[must_use]
    pub const fn is_black(&self) -> bool {
        self.r == 0.0 && self.g == 0.0 && self.b == 0.0
    }

    /// Returns `true` when all components are exactly `1`.
    #[must_use]
    pub const fn is_white(&self) -> bool {
        self.r == 1.0 && self.g == 1.0 && self.b == 1.0
    }

    /// Returns `true` when all three components are exactly equal.
    #[must_use]
    pub const fn is_gray(&self) -> bool {
        self.r == self.g && self.g == self.b
    }
}

/// A source value for [`Color::set`].
///
/// ```
/// use three_math::{Color, ColorSource};
/// let source: ColorSource = 0xff0000.into();
/// assert_eq!(source, ColorSource::Hex(0xff0000));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorSource<'a> {
    /// A [`Color`] (upstream `value.isColor`).
    Color(Color),
    /// A hexadecimal triplet (upstream `typeof value === 'number'`).
    Hex(u32),
    /// A CSS-style string (upstream `typeof value === 'string'`).
    Style(&'a str),
    /// Explicit RGB components in the working color space.
    Rgb(f32, f32, f32),
}

impl From<Color> for ColorSource<'_> {
    fn from(color: Color) -> Self {
        ColorSource::Color(color)
    }
}

impl From<u32> for ColorSource<'_> {
    fn from(hex: u32) -> Self {
        ColorSource::Hex(hex)
    }
}

impl From<i32> for ColorSource<'_> {
    fn from(hex: i32) -> Self {
        ColorSource::Hex(hex as u32)
    }
}

impl From<i64> for ColorSource<'_> {
    fn from(hex: i64) -> Self {
        ColorSource::Hex(hex as u32)
    }
}

impl From<f32> for ColorSource<'_> {
    fn from(hex: f32) -> Self {
        ColorSource::Hex(js_floor(hex) as u32)
    }
}

impl From<f64> for ColorSource<'_> {
    fn from(hex: f64) -> Self {
        ColorSource::Hex(js_floor(hex as f32) as u32)
    }
}

impl<'a> From<&'a str> for ColorSource<'a> {
    fn from(style: &'a str) -> Self {
        ColorSource::Style(style)
    }
}

impl From<(f32, f32, f32)> for ColorSource<'_> {
    fn from((r, g, b): (f32, f32, f32)) -> Self {
        ColorSource::Rgb(r, g, b)
    }
}

/// An HSL color, used by [`Color::get_hsl`] and friends.
///
/// All components are in `0.0 ..= 1.0` (hue is wrapped into that range).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hsl {
    /// Hue in `0.0 ..= 1.0`.
    pub h: f32,
    /// Saturation in `0.0 ..= 1.0`.
    pub s: f32,
    /// Lightness in `0.0 ..= 1.0`.
    pub l: f32,
}

#[allow(unsafe_code)]
// SAFETY: `Hsl` is a `#[repr(C)]` struct of three `f32`s with no padding;
// every bit pattern is valid and it contains no pointers.
unsafe impl bytemuck::Pod for Hsl {}

#[allow(unsafe_code)]
// SAFETY: All-zero bytes produce a valid `Hsl`.
unsafe impl bytemuck::Zeroable for Hsl {}

/// Upstream `hue2rgb(p, q, t)`.
fn hue2rgb(p: f32, q: f32, t: f32) -> f32 {
    let mut t = t;
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 1.0 / 2.0 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * 6.0 * (2.0 / 3.0 - t);
    }
    p
}

/// Upstream `MathUtils.euclideanModulo(n, m) = ((n % m) + m) % m`.
fn euclidean_modulo(n: f32, m: f32) -> f32 {
    ((n % m) + m) % m
}

/// JavaScript `Math.max(a, b)` (propagates `NaN`).
fn js_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// JavaScript `Math.min(a, b)` (propagates `NaN`).
fn js_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// JavaScript `Math.max(r, g, b)`.
fn js_max3(r: f32, g: f32, b: f32) -> f32 {
    js_max(js_max(r, g), b)
}

/// JavaScript `Math.min(r, g, b)`.
fn js_min3(r: f32, g: f32, b: f32) -> f32 {
    js_min(js_min(r, g), b)
}

/// JavaScript `Math.round` (half toward `+Infinity`, i.e. `floor(x + 0.5)`).
fn js_round(value: f32) -> f32 {
    if value.is_nan() || value.is_infinite() || value == 0.0 {
        value
    } else {
        (value + 0.5).floor()
    }
}

/// JavaScript `Math.floor`.
fn js_floor(value: f32) -> f32 {
    value.floor()
}

/// JavaScript `MathUtils.lerp(x, y, t) = x + (y - x) * t`.
fn js_lerp(x: f32, y: f32, t: f32) -> f32 {
    x + (y - x) * t
}

/// JavaScript `MathUtils.clamp(value, min, max)` with `NaN` propagation.
fn clamp(value: f32, min: f32, max: f32) -> f32 {
    js_max(min, js_min(max, value))
}

/// Parses a single hex digit (`0-9`, `a-f`, `A-F`).
fn hex_digit(byte: u8) -> u32 {
    match byte {
        b'0'..=b'9' => u32::from(byte - b'0'),
        b'a'..=b'f' => u32::from(byte - b'a') + 10,
        b'A'..=b'F' => u32::from(byte - b'A') + 10,
        _ => 0,
    }
}

/// JavaScript `Number.prototype.toFixed(digits)` with exact decimal rounding.
///
/// The mantissa is decomposed into `m * 2^e` and scaled by `10^digits` using
/// integer arithmetic, so ties round toward `+Infinity` exactly like the
/// ECMAScript specification (Rust's `format!("{:.n}")` rounds half to even and
/// would differ on exact ties such as `(0.0625).toFixed(3)`).
fn js_to_fixed(value: f32, digits: u32) -> String {
    let x = value as f64;
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }

    let negative = x < 0.0;
    let abs = x.abs();
    let prec = digits as usize;

    if abs == 0.0 {
        // JavaScript `(-0).toFixed(n)` is `"0.000..."` (no sign).
        return if prec == 0 {
            "0".to_string()
        } else {
            format!("0.{}", "0".repeat(prec))
        };
    }

    // Decompose `abs` into `mantissa * 2^exponent` with `mantissa < 2^53`.
    let bits = abs.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), biased - 1075)
    };

    // abs * 10^digits = mantissa * 5^digits * 2^(exponent + digits)
    let mut scaled: u128 = u128::from(mantissa);
    for _ in 0..digits {
        scaled *= 5;
    }
    let k = exponent + i32::try_from(digits).unwrap_or(i32::MAX);

    let rounded: u128 = if k >= 0 {
        let shift = k as u32;
        // `checked_shl` only validates the shift amount; also reject shifts
        // that would drop set bits.
        if shift < 128 && scaled.leading_zeros() >= shift {
            scaled << shift
        } else {
            // Out of the exact-integer range: fall back to Rust's formatter.
            return format!("{x:.prec$}");
        }
    } else {
        let k = (-k) as u32;
        if k >= 128 {
            0
        } else {
            let half = 1u128 << (k - 1);
            let mask = (1u128 << k) - 1;
            let quotient = scaled >> k;
            let remainder = scaled & mask;
            if remainder >= half {
                quotient + 1
            } else {
                quotient
            }
        }
    };

    let mut text = rounded.to_string();
    if prec > 0 {
        if text.len() <= prec {
            text = format!("0.{}{}", "0".repeat(prec - text.len()), text);
        } else {
            let split = text.len() - prec;
            text = format!("{}.{}", &text[..split], &text[split..]);
        }
    }
    if negative { format!("-{text}") } else { text }
}

/// Matches the upstream function-form regex `/^(\w+)\(([^\)]*)\)/`.
///
/// Returns the function name and the raw component string. Trailing characters
/// after the first `)` are ignored, matching the unanchored JS regex.
fn parse_function_form(style: &str) -> Option<(&str, &str)> {
    let bytes = style.as_bytes();
    let mut index = 0;
    while index < bytes.len() && is_word_byte(bytes[index]) {
        index += 1;
    }
    if index == 0 || index >= bytes.len() || bytes[index] != b'(' {
        return None;
    }
    let name = &style[..index];
    let rest = &style[index + 1..];
    let end = rest.find(')')?;
    Some((name, &rest[..end]))
}

/// JavaScript `\w` = `[A-Za-z0-9_]`.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Matches the upstream hex regex `/^\#([A-Fa-f\d]+)$/`.
fn parse_hex(style: &str) -> Option<&str> {
    let hex = style.strip_prefix('#')?;
    if hex.is_empty() {
        return None;
    }
    if hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(hex)
    } else {
        None
    }
}

/// A tiny backtracking-free parser for the CSS component regexes.
struct ComponentParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ComponentParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn at_end(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// JavaScript `\s` (ASCII whitespace plus Unicode whitespace and BOM).
    fn skip_ws(&mut self) {
        while let Some(byte) = self.peek() {
            if byte < 0x80 {
                if matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
                    self.pos += 1;
                } else {
                    break;
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..]).unwrap_or("");
                let Some(ch) = rest.chars().next() else { break };
                if ch.is_whitespace() || ch == '\u{feff}' {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
    }

    /// JavaScript `\d+`, saturating at `u64::MAX`.
    fn digits(&mut self) -> Option<u64> {
        let start = self.pos;
        while let Some(byte) = self.peek() {
            if !byte.is_ascii_digit() {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let mut value: u64 = 0;
        for &byte in &self.bytes[start..self.pos] {
            value = value
                .saturating_mul(10)
                .saturating_add(u64::from(byte - b'0'));
        }
        Some(value)
    }

    /// JavaScript `(\d+(?:\.\d+)?|\.\d+)`.
    fn number(&mut self) -> Option<f32> {
        let start = self.pos;
        let mut index = start;
        let mut int_digits = 0;
        while let Some(byte) = self.bytes.get(index) {
            if !byte.is_ascii_digit() {
                break;
            }
            index += 1;
            int_digits += 1;
        }

        let end = if int_digits > 0 {
            // Optional fractional part: `\.\d+`.
            let mut end = index;
            if self.bytes.get(index) == Some(&b'.') {
                let mut frac = index + 1;
                while let Some(byte) = self.bytes.get(frac) {
                    if !byte.is_ascii_digit() {
                        break;
                    }
                    frac += 1;
                }
                if frac > index + 1 {
                    end = frac;
                }
            }
            end
        } else if self.bytes.get(index) == Some(&b'.') {
            let mut frac = index + 1;
            while let Some(byte) = self.bytes.get(frac) {
                if !byte.is_ascii_digit() {
                    break;
                }
                frac += 1;
            }
            if frac == index + 1 {
                return None;
            }
            frac
        } else {
            return None;
        };

        self.pos = end;
        let text = std::str::from_utf8(&self.bytes[start..end]).ok()?;
        text.parse::<f64>().ok().map(|value| value as f32)
    }

    fn expect(&mut self, byte: u8) -> Option<()> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Some(())
        } else {
            None
        }
    }

    /// Optional sign for the HSL hue.
    fn sign(&mut self) -> f32 {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                1.0
            }
            Some(b'-') => {
                self.pos += 1;
                -1.0
            }
            _ => 1.0,
        }
    }
}

/// Matches `/^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/`.
fn parse_rgb_int(text: &str) -> Option<(u64, u64, u64, Option<f32>)> {
    let mut parser = ComponentParser::new(text);
    parser.skip_ws();
    let r = parser.digits()?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let g = parser.digits()?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let b = parser.digits()?;
    parser.skip_ws();
    let mut alpha = None;
    if parser.expect(b',').is_some() {
        parser.skip_ws();
        alpha = Some(parser.number()?);
        parser.skip_ws();
    }
    if !parser.at_end() {
        return None;
    }
    Some((r, g, b, alpha))
}

/// Matches `/^\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/`.
fn parse_rgb_percent(text: &str) -> Option<(f32, f32, f32, Option<f32>)> {
    let mut parser = ComponentParser::new(text);
    parser.skip_ws();
    let r = parser.number()?;
    parser.expect(b'%')?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let g = parser.number()?;
    parser.expect(b'%')?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let b = parser.number()?;
    parser.expect(b'%')?;
    parser.skip_ws();
    let mut alpha = None;
    if parser.expect(b',').is_some() {
        parser.skip_ws();
        alpha = Some(parser.number()?);
        parser.skip_ws();
    }
    if !parser.at_end() {
        return None;
    }
    Some((r, g, b, alpha))
}

/// Matches `/^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/`.
fn parse_hsl(text: &str) -> Option<(f32, f32, f32, Option<f32>)> {
    let mut parser = ComponentParser::new(text);
    parser.skip_ws();
    let h = parser.sign() * parser.number()?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let s = parser.number()?;
    parser.expect(b'%')?;
    parser.skip_ws();
    parser.expect(b',')?;
    parser.skip_ws();
    let l = parser.number()?;
    parser.expect(b'%')?;
    parser.skip_ws();
    let mut alpha = None;
    if parser.expect(b',').is_some() {
        parser.skip_ws();
        alpha = Some(parser.number()?);
        parser.skip_ws();
    }
    if !parser.at_end() {
        return None;
    }
    Some((h, s, l, alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color_management::TEST_LOCK;
    use std::sync::MutexGuard;

    fn lock() -> MutexGuard<'static, ()> {
        TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn near(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_near(color: Color, r: f32, g: f32, b: f32, eps: f32) {
        assert!(near(color.r, r, eps), "r: {} != {r}", color.r);
        assert!(near(color.g, g, eps), "g: {} != {g}", color.g);
        assert!(near(color.b, b, eps), "b: {} != {b}", color.b);
    }

    #[test]
    fn color_new_hex_rgb_hsl() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let color = Color::new();
        assert_eq!(color, Color::WHITE);
        assert!(color.is_white());

        let color = Color::new_hex(0x112233);
        assert_near(color, 0.0056053916, 0.0159962934, 0.0331047666, 1e-6);
        assert_eq!(color.get_hex(), 0x112233);

        // Bits above 23 are ignored.
        assert_eq!(Color::new_hex(0xff00).get_hex(), 0x00ff00);
        assert_eq!(Color::new_hex(0xff).get_hex(), 0x0000ff);
        assert_eq!(Color::new_hex(0x000000).get_hex(), 0);
        assert_eq!(Color::new_hex(0xffffff).get_hex(), 0xffffff);

        let color = Color::new_rgb(1.0, 0.5, 0.0);
        assert_near(color, 1.0, 0.5, 0.0, 0.0);
        // 0.5 linear -> sRGB 0.7354 -> 188 = 0xBC.
        assert_eq!(color.get_hex_string(), "ffbc00");

        let color = Color::new_hsl(0.0, 1.0, 0.5);
        assert_near(color, 1.0, 0.0, 0.0, 1e-6);
        let color = Color::new_hsl(1.0 / 3.0, 1.0, 0.5);
        assert_near(color, 0.0, 1.0, 0.0, 1e-6);
        let color = Color::new_hsl(0.5, 1.0, 0.5);
        assert_near(color, 0.0, 1.0, 1.0, 1e-6);

        // h is euclidean-modulo'd, s and l are clamped.
        let color = Color::new_hsl(1.5, 2.0, -1.0);
        assert_near(color, 0.0, 0.0, 0.0, 0.0);
        let color = Color::new_hsl(-0.25, 0.5, 0.5);
        assert_near(color, 0.5, 0.25, 0.75, 1e-6);

        // new_color / clone
        let copy = Color::new_color(color);
        assert_eq!(copy, color);
        assert_eq!(color.clone(), color);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_set_style_named_colors() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        // All 148 names resolve and round-trip through getHex.
        for (name, hex) in COLOR_NAMES {
            let mut color = Color::new_hex(0x123456);
            color.set_style(name);
            assert_eq!(color.get_hex(), hex, "name {name}");
            assert_eq!(color_name_hex(name), Some(hex));
            assert_eq!(color_name_hex(&name.to_uppercase()), Some(hex));
        }
        assert_eq!(COLOR_NAMES.len(), 148);
        assert_eq!(Color::NAMES.len(), 148);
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

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_set_style_formats() {
        let _g = lock();
        ColorManagement::reset_for_tests();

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
            ("rgb(0.5%,0%,0%)", "010000"),
            ("rgba(255,0,0,0.5)", "ff0000"),
            ("rgba(255,0,0)", "ff0000"),
            ("rgb(255,0,0,0.5)", "ff0000"),
            ("rgb(255,0,0,1)", "ff0000"),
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
            "rgb(1,2,3)extra",
        ];
        for style in invalid {
            let mut color = Color::new_hex(0x123456);
            color.set_style(style);
            if *style == "rgb(1,2,3)extra" {
                // The function form matches and trailing text is ignored.
                assert_eq!(color.get_hex_string(), "010203", "style {style}");
            } else {
                assert_eq!(color.get_hex(), 0x123456, "style {style}");
            }
        }

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_get_hex_string() {
        let _g = lock();
        ColorManagement::reset_for_tests();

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
                    color.get_hex() >> 16 & 255,
                    color.get_hex() >> 8 & 255,
                    color.get_hex() & 255
                )
            );
        }

        // getStyle for a non-sRGB space uses the CSS Color 4 syntax.
        let color = Color::new_hex(0x808080);
        assert_eq!(
            color.get_style_in(ColorSpace::LinearSrgb),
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

        // getHex in the working space (no sRGB transfer applied).
        assert_eq!(
            Color::new_hex(0x808080).get_hex_in(ColorSpace::LinearSrgb),
            0x373737
        );

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_convert_srgb_to_linear() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.convert_srgb_to_linear();
        assert_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

        let mut color = Color::new_rgb(1.0, 0.0, 0.5);
        color.convert_srgb_to_linear();
        assert_near(color, 1.0, 0.0, 0.21404114, 1e-6);

        // copy variant
        let mut color = Color::new();
        color.copy_srgb_to_linear(&Color::new_rgb(0.5, 0.5, 0.5));
        assert_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

        // setRGB with an explicit sRGB space converts.
        let mut color = Color::new();
        color.set_rgb_in(0.5, 0.5, 0.5, ColorSpace::Srgb);
        assert_near(color, 0.21404114, 0.21404114, 0.21404114, 1e-6);

        // setHex with an explicit linear space does not convert.
        let mut color = Color::new();
        color.set_hex_in(0x808080, ColorSpace::LinearSrgb);
        assert_near(color, 0.5019608, 0.5019608, 0.5019608, 1e-6);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_convert_linear_to_srgb() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.convert_linear_to_srgb();
        assert_near(color, 0.73536064, 0.73536064, 0.73536064, 1e-6);

        let mut color = Color::new_rgb(1.0, 0.0, 0.5);
        color.convert_linear_to_srgb();
        assert_near(color, 1.0, 0.0, 0.73536064, 1e-6);

        let mut color = Color::new();
        color.copy_linear_to_srgb(&Color::new_rgb(0.5, 0.5, 0.5));
        assert_near(color, 0.73536064, 0.73536064, 0.73536064, 1e-6);

        // setHSL with an explicit sRGB space converts.
        let mut color = Color::new();
        color.set_hsl_in(0.5, 1.0, 0.5, ColorSpace::Srgb);
        assert_near(color, 0.0, 1.0, 1.0, 1e-6);
        assert_eq!(color.get_hex_string(), "00ffff");

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_lerp_add_multiply() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.lerp(&Color::new_rgb(1.0, 1.0, 1.0), 0.5);
        assert_near(color, 0.75, 0.75, 0.75, 1e-6);

        let mut color = Color::new();
        color.lerp_colors(
            &Color::new_rgb(0.0, 0.0, 0.0),
            &Color::new_rgb(1.0, 1.0, 1.0),
            0.25,
        );
        assert_near(color, 0.25, 0.25, 0.25, 1e-6);

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.add(&Color::new_rgb(0.25, 0.5, 0.75));
        assert_near(color, 0.75, 1.0, 1.25, 1e-6);

        let mut color = Color::new();
        color.add_colors(
            &Color::new_rgb(0.1, 0.2, 0.3),
            &Color::new_rgb(0.4, 0.5, 0.6),
        );
        assert_near(color, 0.5, 0.7, 0.9, 1e-6);

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.add_scalar(0.2);
        assert_near(color, 0.7, 0.7, 0.7, 1e-6);

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.sub(&Color::new_rgb(0.2, 0.7, 0.1));
        assert_near(color, 0.3, 0.0, 0.4, 1e-6);

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.multiply(&Color::new_rgb(0.2, 0.7, 0.1));
        assert_near(color, 0.1, 0.35, 0.05, 1e-6);

        let mut color = Color::new_rgb(0.5, 0.5, 0.5);
        color.multiply_scalar(2.0);
        assert_near(color, 1.0, 1.0, 1.0, 1e-6);

        // Chaining.
        let mut color = Color::new_rgb(1.0, 1.0, 1.0);
        color.multiply_scalar(0.5).add_scalar(0.25);
        assert_near(color, 0.75, 0.75, 0.75, 1e-6);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_offset_hsl() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new_hex(0x808080);
        color.offset_hsl(0.1, 0.1, 0.1);
        assert_near(color, 0.34744655, 0.3221777, 0.28427445, 1e-5);
        assert_eq!(color.get_hex_string(), "9f9a91");

        let mut color = Color::new_hex(0x808080);
        color.offset_hsl(-0.5, 0.5, -0.5);
        assert_near(color, 0.0, 0.0, 0.0, 1e-6);
        assert_eq!(color.get_hex_string(), "000000");

        let mut color = Color::new_hex(0x808080);
        color.offset_hsl(0.5, -0.2, 0.2);
        assert_near(color, 0.4158605, 0.4158605, 0.4158605, 1e-5);
        assert_eq!(color.get_hex_string(), "adadad");

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_equals() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let a = Color::new_hex(0x112233);
        let b = Color::new_hex(0x112233);
        let c = Color::new_hex(0x112234);
        assert!(a.equals(&b));
        assert_eq!(a, b);
        assert!(!a.equals(&c));
        assert_ne!(a, c);

        // NaN components are not equal (JS === semantics).
        let nan = Color::new_rgb(f32::NAN, 0.0, 0.0);
        assert!(!nan.equals(&nan));
        assert_ne!(nan, nan);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_hsl_roundtrip() {
        let _g = lock();
        ColorManagement::reset_for_tests();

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
            // Hue is circular: 0.99999994 and 0.0 are the same hue.
            let hue_error = (hsl.h - h).abs().min(1.0 - (hsl.h - h).abs());
            assert!(hue_error < 1e-5, "h {h} -> {}", hsl.h);
            assert!(near(hsl.s, s, 1e-5), "s {s} -> {}", hsl.s);
            assert!(near(hsl.l, l, 1e-5), "l {l} -> {}", hsl.l);
        }

        // getHSL with an explicit sRGB space. The sRGB round-trip uses the
        // truncated 0.41666 exponent, so 0x808080 comes back as 0.5019665
        // (matching the JS reference) rather than 0.5019608.
        let mut target = Hsl::default();
        Color::new_hex(0x808080).get_hsl_in(&mut target, ColorSpace::Srgb);
        assert!(near(target.l, 0.5019665, 1e-5));
        assert_eq!(target.h, 0.0);
        assert_eq!(target.s, 0.0);

        // getRGB
        let mut target = Color::new();
        Color::new_hex(0x808080).get_rgb_in(&mut target, ColorSpace::Srgb);
        assert_near(target, 0.5019665, 0.5019665, 0.5019665, 1e-5);
        Color::new_hex(0x808080).get_rgb(&mut target);
        assert_near(target, 0.2158605, 0.2158605, 0.2158605, 1e-6);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_lerp_hsl() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new_hex(0xff0000);
        color.lerp_hsl(&Color::new_hex(0x0000ff), 0.25);
        assert_eq!(color.get_hex_string(), "ffff00");
        let mut color = Color::new_hex(0xff0000);
        color.lerp_hsl(&Color::new_hex(0x0000ff), 0.5);
        assert_eq!(color.get_hex_string(), "00ff00");
        let mut color = Color::new_hex(0xff0000);
        color.lerp_hsl(&Color::new_hex(0x0000ff), 1.0);
        assert_eq!(color.get_hex_string(), "0000ff");

        // Grays adopt the hue of the other color.
        let mut color = Color::new_hex(0x808080);
        color.lerp_hsl(&Color::new_hex(0xff0000), 0.5);
        assert_eq!(color.get_hex_string(), "c27575");
        let mut color = Color::new_hex(0x808080);
        color.lerp_hsl(&Color::new_hex(0xff0000), 0.25);
        assert_eq!(color.get_hex_string(), "a18080");

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_array_and_misc() {
        let _g = lock();
        ColorManagement::reset_for_tests();

        let mut color = Color::new();
        color.from_array(&[0.1, 0.2, 0.3, 0.4], 1);
        assert_near(color, 0.2, 0.3, 0.4, 0.0);
        assert_eq!(color.to_array(), [0.2, 0.3, 0.4]);

        let mut array = [0.0_f32; 5];
        color.to_array_writable(&mut array, 2);
        assert_eq!(array, [0.0, 0.0, 0.2, 0.3, 0.4]);

        let mut color = Color::new();
        color.copy_array(&[0.5, 0.6, 0.7]);
        assert_near(color, 0.5, 0.6, 0.7, 0.0);

        let mut color = Color::new();
        color.set_scalar(0.3);
        assert_near(color, 0.3, 0.3, 0.3, 0.0);

        let mut color = Color::new();
        color.set_from_vector3([0.1, 0.2, 0.3]);
        assert_near(color, 0.1, 0.2, 0.3, 0.0);

        // applyMatrix3 (column-major elements).
        let mut color = Color::new_rgb(1.0, 2.0, 3.0);
        color.apply_matrix3(&[1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);
        assert_near(color, 14.0, 32.0, 50.0, 1e-5);

        // toJSON
        assert_eq!(Color::new_hex(0x112233).to_json(), 0x112233);

        // is_black / is_white / is_gray
        assert!(Color::BLACK.is_black());
        assert!(Color::WHITE.is_white());
        assert!(Color::new_rgb(0.2, 0.2, 0.2).is_gray());
        assert!(!Color::RED.is_gray());

        // set() overloads
        let mut color = Color::new();
        color.set(0xff0000);
        assert_eq!(color.get_hex(), 0xff0000);
        color.set("red");
        assert_eq!(color.get_hex(), 0xff0000);
        color.set(Color::GREEN);
        assert_eq!(color.get_hex(), 0x00ff00);
        color.set((1.0, 0.0, 0.0));
        assert_eq!(color.get_hex(), 0xff0000);
        color.set(0u32);
        assert_eq!(color.get_hex(), 0);

        // copy
        let mut color = Color::new();
        color.copy(&Color::new_hex(0x123456));
        assert_eq!(color.get_hex(), 0x123456);

        ColorManagement::reset_for_tests();
    }

    #[test]
    fn color_pod_and_consts() {
        assert_eq!(size_of::<Color>(), 12);
        assert_eq!(align_of::<Color>(), 4);
        assert_eq!(size_of::<Hsl>(), 12);
        let color = Color::new_rgb(1.0, 2.0, 3.0);
        let bytes = bytemuck::bytes_of(&color);
        assert_eq!(bytes.len(), 12);
        let zero = <Color as bytemuck::Zeroable>::zeroed();
        assert_eq!(zero, Color::BLACK);
        let zero = <Hsl as bytemuck::Zeroable>::zeroed();
        assert_eq!(zero, Hsl::default());
        assert_eq!(Color::NAMES[0], ("aliceblue", 0xF0F8FF));
        assert_eq!(Color::NAMES[147], ("yellowgreen", 0x9ACD32));
    }

    #[test]
    fn js_to_fixed_matches_js() {
        // Exact ties round toward +Infinity, like ECMAScript.
        assert_eq!(js_to_fixed(0.0625, 3), "0.063");
        assert_eq!(js_to_fixed(0.0005, 3), "0.001");
        assert_eq!(js_to_fixed(1.005, 2), "1.00");
        // `2.0005` is below the tie in f32 (it is 2.00049996...), so it rounds
        // down. The f64 literal used by JS is above the tie and rounds up.
        assert_eq!(js_to_fixed(2.0005, 3), "2.000");
        assert_eq!(js_to_fixed(0.2158605, 3), "0.216");
        assert_eq!(js_to_fixed(0.0, 3), "0.000");
        assert_eq!(js_to_fixed(-0.0, 3), "0.000");
        assert_eq!(js_to_fixed(-0.5, 3), "-0.500");
        assert_eq!(js_to_fixed(1.0, 0), "1");
        assert_eq!(js_to_fixed(1.5, 0), "2");
        assert_eq!(js_to_fixed(2.5, 0), "3");
        assert_eq!(js_to_fixed(f32::NAN, 3), "NaN");
        assert_eq!(js_to_fixed(f32::INFINITY, 3), "Infinity");
        assert_eq!(js_to_fixed(f32::NEG_INFINITY, 3), "-Infinity");
        assert_eq!(js_to_fixed(1.0 / 3.0, 3), "0.333");
        assert_eq!(js_to_fixed(123.456, 3), "123.456");
    }

    #[test]
    fn hue2rgb_and_modulo() {
        assert_near(Color::new_hsl(0.0, 1.0, 0.5), 1.0, 0.0, 0.0, 1e-6);
        assert!(near(euclidean_modulo(-0.25, 1.0), 0.75, 1e-6));
        assert!(near(euclidean_modulo(1.25, 1.0), 0.25, 1e-6));
        assert!(near(euclidean_modulo(0.0, 1.0), 0.0, 0.0));
        assert!(near(js_lerp(0.0, 1.0, 0.25), 0.25, 1e-6));
        assert!(near(clamp(2.0, 0.0, 1.0), 1.0, 0.0));
        assert!(near(clamp(-1.0, 0.0, 1.0), 0.0, 0.0));
        assert!(clamp(f32::NAN, 0.0, 1.0).is_nan());
        assert!(js_max(0.0, f32::NAN).is_nan());
        assert!(js_min(0.0, f32::NAN).is_nan());
    }
}
