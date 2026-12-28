//! `LineBasicMaterial` — 1:1 Rust port of Three.js r188
//! [`LineBasicMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/LineBasicMaterial.js).
//!
//! A material for rendering line primitives.
//!
//! ```js
//! const material = new THREE.LineBasicMaterial( { color: 0xffffff } );
//! ```
//!
//! # Rust notes
//!
//! * Upstream `linecap` / `linejoin` are strings (`'butt' | 'round' | 'square'`
//!   and `'round' | 'bevel' | 'miter'`). Rust models them as the [`LineCap`] and
//!   [`LineJoin`] enums; [`LineCap::as_str`] / [`LineJoin::as_str`] recover the
//!   exact upstream strings.
//! * Upstream documents that `linewidth`, `linecap` and `linejoin` only affect
//!   `SVGRenderer`; WebGL and WebGPU ignore them and always render one-pixel
//!   lines. The fields are still stored for serialization parity.
//! * `fog` defaults to `true` (upstream `LineBasicMaterial` sets it explicitly).
//!
//! # Numerical parity
//!
//! Default values are copied verbatim from the upstream constructor:
//! `color = 0xffffff`, `linewidth = 1`, `linecap = 'round'`,
//! `linejoin = 'round'`, `fog = true`.

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;
use std::fmt;
use std::str::FromStr;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Plane};

use crate::material::{
    copy_accessors, impl_material, ref_accessors, Blending, BlendingEquation, BlendingFactor,
    DepthFunc, Material, Precision, Side, StencilFunc, StencilOp, Uuid,
};
use crate::points_material::{base_material_defaults, base_material_fields};

/// Defines the appearance of line ends (upstream `linecap`).
///
/// Can only be used with `SVGRenderer`; WebGL and WebGPU ignore it.
///
/// ```
/// use three_materials::LineCap;
/// assert_eq!(LineCap::Round.as_str(), "round");
/// assert_eq!(LineCap::default(), LineCap::Round);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineCap {
    /// `'butt'` — flat ends flush with the endpoint.
    Butt,
    /// `'round'` — rounded ends (upstream default).
    #[default]
    Round,
    /// `'square'` — square ends extending half a linewidth past the endpoint.
    Square,
}

impl LineCap {
    /// Returns the upstream string (`"butt"`, `"round"` or `"square"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Butt => "butt",
            Self::Round => "round",
            Self::Square => "square",
        }
    }
}

impl FromStr for LineCap {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "butt" => Ok(Self::Butt),
            "round" => Ok(Self::Round),
            "square" => Ok(Self::Square),
            other => Err(format!(
                "LineCap: unknown linecap '{other}', expected 'butt', 'round' or 'square'"
            )),
        }
    }
}

impl fmt::Display for LineCap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Defines the appearance of line joints (upstream `linejoin`).
///
/// Can only be used with `SVGRenderer`; WebGL and WebGPU ignore it.
///
/// ```
/// use three_materials::LineJoin;
/// assert_eq!(LineJoin::Round.as_str(), "round");
/// assert_eq!(LineJoin::default(), LineJoin::Round);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineJoin {
    /// `'round'` — rounded joints (upstream default).
    #[default]
    Round,
    /// `'bevel'` — beveled joints.
    Bevel,
    /// `'miter'` — sharp miter joints.
    Miter,
}

impl LineJoin {
    /// Returns the upstream string (`"round"`, `"bevel"` or `"miter"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Round => "round",
            Self::Bevel => "bevel",
            Self::Miter => "miter",
        }
    }
}

impl FromStr for LineJoin {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "round" => Ok(Self::Round),
            "bevel" => Ok(Self::Bevel),
            "miter" => Ok(Self::Miter),
            other => Err(format!(
                "LineJoin: unknown linejoin '{other}', expected 'round', 'bevel' or 'miter'"
            )),
        }
    }
}

impl fmt::Display for LineJoin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parameters for [`LineBasicMaterial`].
///
/// Mirrors the upstream `LineBasicMaterial` constructor plus every inherited
/// [`Material`](crate::material::Material) property, because upstream
/// `setValues( parameters )` accepts inherited fields too.
///
/// ```
/// use three_materials::LineBasicMaterialParameters;
/// use three_math::Color;
///
/// let params = LineBasicMaterialParameters {
///     color: Color::new_hex(0xff_0000),
///     linewidth: 2.0,
///     ..Default::default()
/// };
/// assert_eq!(params.linewidth, 2.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct LineBasicMaterialParameters {
    /// Color of the material (upstream `color`, default `0xffffff`).
    pub color: Color,
    /// Sets the color of the lines using data from a texture (upstream `map`).
    ///
    /// `map` represents color data and the texture must be assigned an sRGB
    /// color space. The texture color is modulated by [`Self::color`].
    pub map: Option<TextureHandle>,
    /// Controls line thickness (upstream `linewidth`, default `1`).
    ///
    /// Only used by `SVGRenderer`; WebGL and WebGPU always render one-pixel
    /// lines.
    pub linewidth: f32,
    /// Defines the appearance of line ends (upstream `linecap`, default
    /// `'round'`).
    pub linecap: LineCap,
    /// Defines the appearance of line joints (upstream `linejoin`, default
    /// `'round'`).
    pub linejoin: LineJoin,
    base_material_fields!();
}

impl Default for LineBasicMaterialParameters {
    /// Upstream defaults: `color = 0xffffff`, `linewidth = 1`,
    /// `linecap = 'round'`, `linejoin = 'round'`, `fog = true`, plus the base
    /// `Material` defaults.
    fn default() -> Self {
        Self {
            color: Color::new_hex(0xff_ffff),
            map: None,
            linewidth: 1.0,
            linecap: LineCap::Round,
            linejoin: LineJoin::Round,
            base_material_defaults!(),
        }
    }
}

/// A material for rendering line primitives.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{LineBasicMaterial, LineBasicMaterialParameters};
/// use three_math::Color;
///
/// let material = LineBasicMaterial::new(LineBasicMaterialParameters {
///     color: Color::new_hex(0xff_ffff),
///     ..Default::default()
/// });
/// assert_eq!(material.linewidth(), 1.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct LineBasicMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: LineBasicMaterialParameters,
}

impl LineBasicMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: LineBasicMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isLineBasicMaterial = true`.
    #[must_use]
    pub const fn is_line_basic_material(&self) -> bool {
        true
    }

    /// Sets the alpha test threshold, bumping the version when crossing the
    /// zero boundary.
    ///
    /// Mirrors the upstream `alphaTest` setter quirk: the version is
    /// incremented only when `(old > 0) != (new > 0)`.
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version = self.version.wrapping_add(1);
        }
        self.parameters.alpha_test = value;
    }

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `LineBasicMaterial.copy( source )`.
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &LineBasicMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut LineBasicMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        map => set_map: Option<TextureHandle>,
        linewidth => set_linewidth: f32,
        linecap => set_linecap: LineCap,
        linejoin => set_linejoin: LineJoin,
        fog => set_fog: bool,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for LineBasicMaterial {
    /// Constructs a default [`LineBasicMaterial`] (upstream `new LineBasicMaterial()`).
    fn default() -> Self {
        Self::new(LineBasicMaterialParameters::default())
    }
}

impl_material!(LineBasicMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::Material;
    use three_core::Handle;

    fn texture(index: u32) -> TextureHandle {
        TextureHandle::from_handle(Handle::new(index, 0))
    }

    #[test]
    fn line_default_values_match_upstream() {
        let material = LineBasicMaterial::default();

        // Upstream `new LineBasicMaterial()` constructor defaults.
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
        assert_eq!(material.map(), None);
        assert_eq!(material.linewidth(), 1.0);
        assert_eq!(material.linecap(), LineCap::Round);
        assert_eq!(material.linejoin(), LineJoin::Round);
        assert!(material.fog());

        // Upstream base `Material` defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36);
        assert!(material.name.is_empty());
        assert_eq!(material.version, 0);
        assert_eq!(material.opacity(), 1.0);
        assert!(!material.transparent());
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(material.depth_test());
        assert!(material.depth_write());
        assert!(material.visible());
        assert!(material.tone_mapped());
        assert_eq!(material.alpha_test(), 0.0);
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        assert!(!material.flat_shading());
        assert!(material.user_data().is_object());
    }

    #[test]
    fn line_linewidth() {
        let mut material = LineBasicMaterial::new(LineBasicMaterialParameters {
            linewidth: 2.5,
            ..Default::default()
        });
        assert_eq!(material.linewidth(), 2.5);

        // WebGL/WebGPU ignore linewidth, but the value round-trips for SVG / JSON.
        material.set_linewidth(0.0);
        assert_eq!(material.linewidth(), 0.0);
        material.set_linewidth(10.0);
        assert_eq!(material.linewidth(), 10.0);

        // Negative widths are stored verbatim (upstream does not clamp).
        material.set_linewidth(-1.0);
        assert_eq!(material.linewidth(), -1.0);
    }

    #[test]
    fn line_map_and_fog() {
        let map = texture(7);
        let mut material = LineBasicMaterial::new(LineBasicMaterialParameters {
            map: Some(map),
            fog: false,
            ..Default::default()
        });
        assert_eq!(material.map(), Some(map));
        assert!(!material.fog());

        material.set_map(None);
        assert_eq!(material.map(), None);
        material.set_fog(true);
        assert!(material.fog());
    }

    #[test]
    fn line_cap_join_strings_parity() {
        // Upstream string values, exactly.
        assert_eq!(LineCap::Butt.as_str(), "butt");
        assert_eq!(LineCap::Round.as_str(), "round");
        assert_eq!(LineCap::Square.as_str(), "square");
        assert_eq!(LineJoin::Round.as_str(), "round");
        assert_eq!(LineJoin::Bevel.as_str(), "bevel");
        assert_eq!(LineJoin::Miter.as_str(), "miter");

        // Display emits the upstream string.
        assert_eq!(LineCap::Round.to_string(), "round");
        assert_eq!(LineJoin::Miter.to_string(), "miter");

        // FromStr round-trips.
        assert_eq!("butt".parse::<LineCap>(), Ok(LineCap::Butt));
        assert_eq!("round".parse::<LineCap>(), Ok(LineCap::Round));
        assert_eq!("square".parse::<LineCap>(), Ok(LineCap::Square));
        assert_eq!("bevel".parse::<LineJoin>(), Ok(LineJoin::Bevel));
        assert_eq!("miter".parse::<LineJoin>(), Ok(LineJoin::Miter));
        assert!("nope".parse::<LineCap>().is_err());
        assert!("nope".parse::<LineJoin>().is_err());

        // Defaults are 'round' / 'round'.
        assert_eq!(LineCap::default(), LineCap::Round);
        assert_eq!(LineJoin::default(), LineJoin::Round);
    }

    #[test]
    fn line_copy_from_and_clone() {
        let mut source = LineBasicMaterial::default();
        source.set_name("line");
        source.set_linewidth(3.0);
        source.set_linecap(LineCap::Square);
        source.set_color(Color::new_hex(0x00ff00));
        source.needs_update();

        let mut target = LineBasicMaterial::default();
        let target_uuid = target.uuid;
        target.copy_from(&source);

        // Upstream `copy()` does not copy uuid / version.
        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "line");
        assert_eq!(target.linewidth(), 3.0);
        assert_eq!(target.linecap(), LineCap::Square);
        assert_eq!(target.color().get_hex(), 0x00ff00);

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.linewidth(), source.linewidth());
        assert_eq!(cloned.color(), source.color());
        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<LineBasicMaterial>());
    }

    #[test]
    fn line_trait_setters_and_alpha_test() {
        let mut material = LineBasicMaterial::default();
        material.set_transparent(true);
        material.set_opacity(0.5);
        material.set_side(Side::Back);
        material.set_name("basic");

        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.5);
        assert_eq!(material.side(), Side::Back);
        assert_eq!(material.name(), "basic");

        // alphaTest setter bumps version only when crossing zero.
        material.set_alpha_test(0.1);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.9);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn line_color_hex_parity() {
        // Upstream: `new THREE.Color(0xff0000).getHex() === 0xff0000`.
        let color = Color::new_hex(0xff_0000);
        assert_eq!(color.get_hex(), 0xff_0000);
        assert_eq!(color.r, 1.0);
        assert_eq!(color.g, 0.0);
        assert_eq!(color.b, 0.0);

        let material = LineBasicMaterial::new(LineBasicMaterialParameters {
            color,
            ..Default::default()
        });
        assert_eq!(material.color().get_hex(), 0xff_0000);
    }

    #[test]
    fn line_mutable_base_state() {
        let mut material = LineBasicMaterial::default();
        material.parameters.depth_func = DepthFunc::LessEqual;
        material.parameters.stencil_func = StencilFunc::Always;
        material.parameters.stencil_fail = StencilOp::Keep;
        material.parameters.clipping_planes = None;
        assert_eq!(material.parameters.depth_func, DepthFunc::LessEqual);
        assert_eq!(material.parameters.stencil_func, StencilFunc::Always);
        assert_eq!(material.parameters.stencil_fail, StencilOp::Keep);
        assert!(material.parameters.clipping_planes.is_none());
        // Base wireframe state is shared across all materials.
        assert!(!material.wireframe());
        material.parameters.wireframe = true;
        assert!(material.wireframe());
    }
}
