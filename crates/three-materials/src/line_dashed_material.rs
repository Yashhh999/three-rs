//! `LineDashedMaterial` — 1:1 Rust port of Three.js r188
//! [`LineDashedMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/LineDashedMaterial.js).
//!
//! A material for rendering dashed line primitives.
//!
//! The material requires the `lineDistance` attribute, so call
//! `Line::computeLineDistances` on the line. Otherwise, it renders solid.
//!
//! ```js
//! const material = new THREE.LineDashedMaterial( {
//!   color: 0xffffff,
//!   scale: 1,
//!   dashSize: 3,
//!   gapSize: 1,
//! } );
//! const line = new THREE.Line( geometry, material );
//! line.computeLineDistances();
//! ```
//!
//! # Rust notes
//!
//! Upstream `LineDashedMaterial` extends `LineBasicMaterial` and adds only
//! `scale`, `dashSize` and `gapSize`. Rust has no inheritance, so
//! [`LineDashedMaterialParameters`] repeats every [`LineBasicMaterialParameters`]
//! field (same names, same defaults) plus the three dashed-line fields, and
//! [`LineDashedMaterial`] implements [`Material`](crate::material::Material)
//! directly.
//!
//! # Numerical parity
//!
//! Default values are copied verbatim from the upstream constructor:
//! `scale = 1`, `dashSize = 3`, `gapSize = 1` (inherited `LineBasicMaterial`
//! defaults: `color = 0xffffff`, `linewidth = 1`, `linecap = 'round'`,
//! `linejoin = 'round'`, `fog = true`).
//!
//! The GPU dash pattern (upstream `linedashed.glsl.js`) is
//! `vLineDistance = scale * lineDistance` in the vertex shader and
//! `mod( vLineDistance, dashSize + gapSize ) > dashSize` → `discard` in the
//! fragment shader, i.e. a fragment is a dash when
//! `mod( scale * distance, dashSize + gapSize ) <= dashSize`.

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Plane};

use crate::line_material::{LineCap, LineJoin};
use crate::material::{
    copy_accessors, impl_material, ref_accessors, Blending, BlendingEquation, BlendingFactor,
    DepthFunc, Material, Precision, Side, StencilFunc, StencilOp, Uuid,
};
use crate::points_material::{base_material_defaults, base_material_fields};

/// Parameters for [`LineDashedMaterial`].
///
/// Mirrors the upstream `LineDashedMaterial` constructor (which extends
/// `LineBasicMaterial`) plus every inherited
/// [`Material`](crate::material::Material) property.
///
/// ```
/// use three_materials::LineDashedMaterialParameters;
///
/// let params = LineDashedMaterialParameters {
///     dash_size: 6.0,
///     gap_size: 2.0,
///     ..Default::default()
/// };
/// assert_eq!(params.dash_size, 6.0);
/// assert_eq!(params.scale, 1.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct LineDashedMaterialParameters {
    /// Scales the line distances before dashing (upstream `scale`, default `1`).
    ///
    /// Values greater than `1` make dashes and gaps shorter.
    pub scale: f32,
    /// The length of each dash (upstream `dashSize`, default `3`).
    pub dash_size: f32,
    /// The size of the gap (upstream `gapSize`, default `1`).
    pub gap_size: f32,
    /// Color of the material (inherited, upstream `color`, default `0xffffff`).
    pub color: Color,
    /// Sets the color of the lines using data from a texture (inherited,
    /// upstream `map`).
    pub map: Option<TextureHandle>,
    /// Controls line thickness (inherited, upstream `linewidth`, default `1`).
    ///
    /// Only used by `SVGRenderer`; WebGL and WebGPU always render one-pixel
    /// lines.
    pub linewidth: f32,
    /// Defines the appearance of line ends (inherited, upstream `linecap`,
    /// default `'round'`).
    pub linecap: LineCap,
    /// Defines the appearance of line joints (inherited, upstream `linejoin`,
    /// default `'round'`).
    pub linejoin: LineJoin,
    base_material_fields!();
}

impl Default for LineDashedMaterialParameters {
    /// Upstream defaults: `scale = 1`, `dashSize = 3`, `gapSize = 1`, plus the
    /// inherited `LineBasicMaterial` / base `Material` defaults.
    fn default() -> Self {
        Self {
            scale: 1.0,
            dash_size: 3.0,
            gap_size: 1.0,
            color: Color::new_hex(0xff_ffff),
            map: None,
            linewidth: 1.0,
            linecap: LineCap::Round,
            linejoin: LineJoin::Round,
            base_material_defaults!(),
        }
    }
}

/// A material for rendering dashed line primitives.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{LineDashedMaterial, LineDashedMaterialParameters};
///
/// let material = LineDashedMaterial::new(LineDashedMaterialParameters {
///     dash_size: 6.0,
///     ..Default::default()
/// });
/// assert_eq!(material.dash_size(), 6.0);
/// assert_eq!(material.gap_size(), 1.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct LineDashedMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: LineDashedMaterialParameters,
}

impl LineDashedMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: LineDashedMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isLineDashedMaterial = true`.
    #[must_use]
    pub const fn is_line_dashed_material(&self) -> bool {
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
    /// mirroring upstream `LineDashedMaterial.copy( source )` (which calls
    /// `super.copy( source )` first).
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &LineDashedMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut LineDashedMaterialParameters {
        &mut self.parameters
    }

    /// Returns the total length of one dash + gap period, i.e.
    /// `dash_size + gap_size` (the modulo period used by the upstream shader).
    #[must_use]
    pub fn dash_period(&self) -> f32 {
        self.parameters.dash_size + self.parameters.gap_size
    }

    /// Evaluates the upstream dash predicate for a given `lineDistance`,
    /// returning `true` when the fragment is inside a dash.
    ///
    /// Mirrors upstream `linedashed.glsl.js`: the vertex shader computes
    /// `vLineDistance = scale * lineDistance` and the fragment shader discards
    /// when `mod( vLineDistance, dashSize + gapSize ) > dashSize`. A fragment
    /// is therefore a dash when
    /// `mod( scale * distance, dashSize + gapSize ) <= dashSize`.
    ///
    /// This is the CPU-side reference for the GPU logic; the renderer evaluates
    /// it per-fragment in WGSL.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{LineDashedMaterial, LineDashedMaterialParameters};
    /// let material = LineDashedMaterial::default();
    /// assert!(material.is_dash_at(1.0)); // inside the first dash [0, 3]
    /// assert!(!material.is_dash_at(3.5)); // inside the first gap (3, 4)
    /// ```
    #[must_use]
    pub fn is_dash_at(&self, distance: f32) -> bool {
        let period = self.dash_period();
        if period <= 0.0 {
            // Degenerate dash/gap sizes: upstream `mod(x, 0)` is NaN, which
            // compares false — every fragment is a gap.
            return false;
        }
        let scaled = self.parameters.scale * distance;
        let wrapped = scaled % period;
        wrapped <= self.parameters.dash_size
    }

    copy_accessors!(
        scale => set_scale: f32,
        dash_size => set_dash_size: f32,
        gap_size => set_gap_size: f32,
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

impl Default for LineDashedMaterial {
    /// Constructs a default [`LineDashedMaterial`] (upstream `new LineDashedMaterial()`).
    fn default() -> Self {
        Self::new(LineDashedMaterialParameters::default())
    }
}

impl_material!(LineDashedMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::Material;

    #[test]
    fn line_dashed_default_values_match_upstream() {
        let material = LineDashedMaterial::default();

        // Upstream `new LineDashedMaterial()` constructor defaults.
        assert_eq!(material.scale(), 1.0);
        assert_eq!(material.dash_size(), 3.0);
        assert_eq!(material.gap_size(), 1.0);

        // Inherited LineBasicMaterial defaults.
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
        assert_eq!(material.map(), None);
        assert_eq!(material.linewidth(), 1.0);
        assert_eq!(material.linecap(), LineCap::Round);
        assert_eq!(material.linejoin(), LineJoin::Round);
        assert!(material.fog());

        // Base Material defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36);
        assert_eq!(material.version, 0);
        assert_eq!(material.opacity(), 1.0);
        assert!(!material.transparent());
        assert_eq!(material.side(), Side::Front);
        assert!(!material.wireframe());
        assert!(!material.flat_shading());
    }

    #[test]
    fn line_dashed_dash_gap_scale() {
        let mut material = LineDashedMaterial::new(LineDashedMaterialParameters {
            scale: 2.0,
            dash_size: 6.0,
            gap_size: 2.0,
            ..Default::default()
        });
        assert_eq!(material.scale(), 2.0);
        assert_eq!(material.dash_size(), 6.0);
        assert_eq!(material.gap_size(), 2.0);
        assert_eq!(material.dash_period(), 8.0);

        // Zero is stored verbatim (upstream does not clamp).
        material.set_dash_size(0.0);
        material.set_gap_size(0.0);
        assert_eq!(material.dash_size(), 0.0);
        assert_eq!(material.gap_size(), 0.0);
    }

    #[test]
    fn line_dashed_is_dash_at_parity() {
        // Upstream linedashed.glsl.js:
        //   vertex:   vLineDistance = scale * lineDistance
        //   fragment: discard when mod( vLineDistance, totalSize ) > dashSize
        // Defaults: dashSize = 3, gapSize = 1, scale = 1 -> totalSize 4.
        let material = LineDashedMaterial::default();
        assert_eq!(material.dash_period(), 4.0);
        assert!(material.is_dash_at(0.0));
        assert!(material.is_dash_at(1.5));
        assert!(material.is_dash_at(3.0)); // inclusive: discard only when strictly > dashSize
        assert!(!material.is_dash_at(3.0001));
        assert!(!material.is_dash_at(3.5));
        assert!(material.is_dash_at(4.0)); // wraps to 0 -> dash again
        assert!(material.is_dash_at(5.0)); // second period, inside dash
        assert!(!material.is_dash_at(7.5)); // second period, inside gap

        // scale multiplies the distance (not the dash size): scale = 2 means
        // vLineDistance = 2 * distance, period stays 4.
        let scaled = LineDashedMaterial::new(LineDashedMaterialParameters {
            scale: 2.0,
            ..Default::default()
        });
        assert!(scaled.is_dash_at(0.0)); // mod(0, 4) = 0 <= 3
        assert!(scaled.is_dash_at(1.5)); // mod(3, 4) = 3 <= 3
        assert!(!scaled.is_dash_at(1.75)); // mod(3.5, 4) = 3.5 > 3
        assert!(scaled.is_dash_at(2.0)); // mod(4, 4) = 0 <= 3

        // Degenerate period (dashSize = gapSize = 0) -> never a dash.
        let degenerate = LineDashedMaterial::new(LineDashedMaterialParameters {
            dash_size: 0.0,
            gap_size: 0.0,
            ..Default::default()
        });
        assert!(!degenerate.is_dash_at(0.0));
        assert!(!degenerate.is_dash_at(1.0));
    }

    #[test]
    fn line_dashed_copy_from_and_clone() {
        let mut source = LineDashedMaterial::default();
        source.set_name("dashed");
        source.set_dash_size(10.0);
        source.set_gap_size(4.0);
        source.set_scale(0.5);
        source.needs_update();

        let mut target = LineDashedMaterial::default();
        let target_uuid = target.uuid;
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "dashed");
        assert_eq!(target.dash_size(), 10.0);
        assert_eq!(target.gap_size(), 4.0);
        assert_eq!(target.scale(), 0.5);

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.dash_size(), source.dash_size());
        assert_eq!(cloned.gap_size(), source.gap_size());
        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<LineDashedMaterial>());
    }

    #[test]
    fn line_dashed_trait_setters() {
        let mut material = LineDashedMaterial::default();
        material.set_transparent(true);
        material.set_opacity(0.75);
        material.set_side(Side::Double);
        material.set_name("dashed-line");

        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.75);
        assert_eq!(material.side(), Side::Double);
        assert_eq!(material.name(), "dashed-line");
        assert!(material.fog());
        assert_eq!(material.linewidth(), 1.0);
    }

    #[test]
    fn line_dashed_alpha_test_version_bump() {
        let mut material = LineDashedMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn line_dashed_mutable_base_state() {
        let mut material = LineDashedMaterial::default();
        material.parameters.depth_func = DepthFunc::Less;
        material.parameters.stencil_func = StencilFunc::Always;
        material.parameters.stencil_fail = StencilOp::Keep;
        material.parameters.clipping_planes = None;
        assert_eq!(material.parameters.depth_func, DepthFunc::Less);
        assert_eq!(material.parameters.stencil_func, StencilFunc::Always);
        assert_eq!(material.parameters.stencil_fail, StencilOp::Keep);
        assert!(material.parameters.clipping_planes.is_none());
    }
}
