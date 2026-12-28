//! `PointsMaterial` — 1:1 Rust port of Three.js r188
//! [`PointsMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/PointsMaterial.js).
//!
//! A material for rendering point primitives.
//!
//! ```js
//! const vertices = [];
//! for ( let i = 0; i < 10000; i ++ ) {
//!   vertices.push( x, y, z );
//! }
//! const geometry = new THREE.BufferGeometry();
//! geometry.setAttribute( 'position', new THREE.Float32BufferAttribute( vertices, 3 ) );
//! const material = new THREE.PointsMaterial( { color: 0x888888 } );
//! const points = new THREE.Points( geometry, material );
//! scene.add( points );
//! ```
//!
//! # Rust notes
//!
//! * Upstream `map` / `alphaMap` are nullable `Texture` references. Rust stores
//!   them as [`Option<TextureHandle>`] into the `World` texture arena, matching
//!   the crate-wide convention that materials never own textures.
//! * `size` is in pixels. When [`PointsMaterialParameters::size_attenuation`]
//!   is `true` and a perspective camera is used, the GPU additionally scales it
//!   by `( 0.5 * canvasHeight ) / viewDepth` (see upstream `points_vert`).
//! * `fog` defaults to `true` (upstream `PointsMaterial` sets it explicitly).
//!
//! # Numerical parity
//!
//! Default values are copied verbatim from the upstream constructor:
//! `color = 0xffffff`, `size = 1`, `sizeAttenuation = true`, `fog = true`.
//!
//! # Shared parameters macro
//!
//! This module defines [`material_parameters`], an override-capable variant of
//! the crate's `material_parameters!` macro. It generates a whole `*Parameters`
//! struct (material-specific fields plus the shared base `Material.js` state)
//! and its `Default` implementation, and accepts an optional `overrides { ... }`
//! block for base defaults that a specific material changes after the base
//! constructor (e.g. `SpriteMaterial`'s `transparent = true`,
//! `ShadowMaterial`'s `opacity = 0.2`, `ShaderMaterial`'s `fog = false`).
//! It is `pub(crate)` and re-exported for the sibling material modules.

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Plane};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, DepthFunc, Material, Precision, Side, StencilFunc,
    StencilOp, Uuid, copy_accessors, impl_material, ref_accessors,
};

/// Generates a `*Parameters` struct (material-specific fields plus the shared
/// base `Material.js` state) and its [`Default`] implementation.
///
/// This is an override-capable variant of the crate's `material_parameters!`
/// macro (see [`crate::material`]). It is used by the materials in this crate
/// that change a base default after the base constructor — `SpriteMaterial`
/// (`transparent = true`), `ShadowMaterial` (`transparent = true`,
/// `opacity = 0.2`), `ShaderMaterial` / `RawShaderMaterial` (`fog = false`,
/// `forceSinglePass = true`). Materials that keep every base default can use
/// either macro; the generated struct shape is identical.
///
/// # Invocation
///
/// ```ignore
/// material_parameters! {
///     /// Parameters for [`PointsMaterial`].
///     PointsMaterialParameters {
///         /// Color of the material (upstream `color`, default `0xffffff`).
///         color: Color = Color::new_hex(0xff_ffff),
///         /// The color map (upstream `map`).
///         map: Option<TextureHandle> = None,
///     }
/// }
/// ```
///
/// With base-default overrides:
///
/// ```ignore
/// material_parameters! {
///     /// Parameters for [`ShadowMaterial`].
///     ShadowMaterialParameters {
///         /// Color of the material (upstream `color`, default `0x000000`).
///         color: Color = Color::new_hex(0x000000),
///     }
///     overrides { transparent => true, opacity => 0.2 }
/// }
/// ```
///
/// # Name requirements
///
/// The expansion references `Color`, `Plane`, `Value`, `Side`, `Blending`,
/// `BlendingFactor`, `BlendingEquation`, `DepthFunc`, `StencilFunc`,
/// `StencilOp`, `Precision`, `Option`, `Vec`, `String`, `bool`, `f32` and
/// `u32`; they must be imported by the invoking module.
macro_rules! material_parameters {
    (
        $(#[$struct_doc:meta])*
        $name:ident {
            $(
                $(#[$field_doc:meta])*
                $field:ident : $ty:ty = $default:expr
            ),* $(,)?
        }
        $(overrides { $($ov:ident => $ov_val:expr),* $(,)? })?
    ) => {
        $(#[$struct_doc])*
        #[derive(Clone, Debug)]
        #[repr(C)]
        pub struct $name {
            $(
                $(#[$field_doc])*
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
                // `mut` is only needed when the optional `overrides` block is
                // present; the allow keeps override-free materials warning-free.
                #[allow(unused_mut)]
                let mut parameters = Self {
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
                };
                $(
                    $(
                        parameters.$ov = $ov_val;
                    )*
                )?
                parameters
            }
        }
    };
}

pub(crate) use material_parameters;

material_parameters! {
    /// Parameters for [`PointsMaterial`].
    ///
    /// Mirrors the upstream `PointsMaterial` constructor plus every inherited
    /// [`Material`](crate::material::Material) property, because upstream
    /// `setValues( parameters )` accepts inherited fields too.
    ///
    /// ```
    /// use three_materials::PointsMaterialParameters;
    /// use three_math::Color;
    ///
    /// let params = PointsMaterialParameters {
    ///     color: Color::new_hex(0x888888),
    ///     size: 4.0,
    ///     ..Default::default()
    /// };
    /// assert_eq!(params.size, 4.0);
    /// ```
    PointsMaterialParameters {
        /// Color of the material (upstream `color`, default `0xffffff`).
        color: Color = Color::new_hex(0xff_ffff),
        /// The color map, optionally with an alpha channel (upstream `map`).
        ///
        /// `map` represents color data and the texture must be assigned an sRGB
        /// color space. The texture color is modulated by [`Self::color`].
        map: Option<TextureHandle> = None,
        /// The alpha map, a grayscale texture controlling opacity (upstream `alphaMap`).
        ///
        /// Only the color of the texture is used, ignoring the alpha channel. The
        /// renderer samples the green channel for extra precision.
        alpha_map: Option<TextureHandle> = None,
        /// The size of the points in pixels (upstream `size`, default `1`).
        ///
        /// Might be capped by hardware-dependent parameters such as
        /// `ALIASED_POINT_SIZE_RANGE`.
        size: f32 = 1.0,
        /// Whether point size is attenuated by camera depth (upstream `sizeAttenuation`,
        /// default `true`, perspective camera only).
        size_attenuation: bool = true,
    }
}

/// A material for rendering point primitives.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{PointsMaterial, PointsMaterialParameters};
/// use three_math::Color;
///
/// let material = PointsMaterial::new(PointsMaterialParameters {
///     color: Color::new_hex(0x888888),
///     ..Default::default()
/// });
/// assert_eq!(material.color(), Color::new_hex(0x888888));
/// assert_eq!(material.size(), 1.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct PointsMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: PointsMaterialParameters,
}

impl PointsMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: PointsMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isPointsMaterial = true`.
    #[must_use]
    pub const fn is_points_material(&self) -> bool {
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
    /// mirroring upstream `PointsMaterial.copy( source )`.
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name.clone_from(&source.name);
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &PointsMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut PointsMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        map => set_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        size => set_size: f32,
        size_attenuation => set_size_attenuation: bool,
        fog => set_fog: bool,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for PointsMaterial {
    /// Constructs a default [`PointsMaterial`] (upstream `new PointsMaterial()`).
    fn default() -> Self {
        Self::new(PointsMaterialParameters::default())
    }
}

impl_material!(PointsMaterial);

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
    fn points_default_values_match_upstream() {
        let material = PointsMaterial::default();

        // Upstream `new PointsMaterial()` constructor defaults.
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
        assert_eq!(material.map(), None);
        assert_eq!(material.alpha_map(), None);
        assert_eq!(material.size(), 1.0);
        assert!(material.size_attenuation());
        assert!(material.fog());

        // Upstream base `Material` defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36); // 8-4-4-4-12 form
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
        assert!(material.color_write());
        assert!(!material.dithering());
        assert!(!material.polygon_offset());
        assert_eq!(material.polygon_offset_factor(), 0.0);
        assert_eq!(material.polygon_offset_units(), 0.0);
        assert!(!material.clip_shadows());
        assert_eq!(material.shadow_side(), None);
        assert_eq!(material.precision(), None);
        assert_eq!(material.alpha_test(), 0.0);
        assert!(!material.vertex_colors());
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        assert!(!material.flat_shading());
        assert!(material.user_data().is_object());
        assert!(
            material
                .user_data()
                .as_object()
                .is_some_and(serde_json::Map::is_empty)
        );
    }

    #[test]
    fn points_size_size_attenuation() {
        let mut material = PointsMaterial::new(PointsMaterialParameters {
            size: 4.5,
            size_attenuation: false,
            ..Default::default()
        });

        assert_eq!(material.size(), 4.5);
        assert!(!material.size_attenuation());

        // Zero is a legal (if degenerate) point size.
        material.set_size(0.0);
        assert_eq!(material.size(), 0.0);

        // Attenuation can be toggled at runtime.
        material.set_size_attenuation(true);
        assert!(material.size_attenuation());

        // Negative sizes are stored verbatim (upstream does not clamp).
        material.set_size(-2.0);
        assert_eq!(material.size(), -2.0);
    }

    #[test]
    fn points_map_alpha_test() {
        let map = texture(1);
        let alpha_map = texture(2);

        let mut material = PointsMaterial::new(PointsMaterialParameters {
            map: Some(map),
            alpha_map: Some(alpha_map),
            alpha_test: 0.5,
            transparent: true,
            ..Default::default()
        });

        assert_eq!(material.map(), Some(map));
        assert_eq!(material.alpha_map(), Some(alpha_map));
        assert_eq!(material.alpha_test(), 0.5);
        assert!(material.transparent());

        // The alphaTest setter bumps `version` only when crossing zero.
        assert_eq!(material.version, 0);
        material.set_alpha_test(0.25); // still > 0: no bump
        assert_eq!(material.version, 0);
        assert_eq!(material.alpha_test(), 0.25);
        material.set_alpha_test(0.0); // crosses zero: bump
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0); // stays at zero: no bump
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.75); // crosses zero: bump
        assert_eq!(material.version, 2);
    }

    #[test]
    fn points_color_hex_parity() {
        // Upstream: `new THREE.Color(0x888888).getHex() === 0x888888`.
        let color = Color::new_hex(0x888888);
        assert_eq!(color.get_hex(), 0x888888);
        // Gray stays gray through the sRGB -> linear working-space conversion.
        assert_eq!(color.r, color.g);
        assert_eq!(color.g, color.b);
        // White and black are exact in every color space.
        assert_eq!(Color::new_hex(0xff_ffff).r, 1.0);
        assert_eq!(Color::new_hex(0x000000).r, 0.0);

        let material = PointsMaterial::new(PointsMaterialParameters {
            color,
            ..Default::default()
        });
        assert_eq!(material.color().get_hex(), 0x888888);
    }

    #[test]
    fn points_copy_from_preserves_uuid_and_version() {
        let mut source = PointsMaterial::default();
        source.set_name("source");
        source.set_size(8.0);
        source.set_color(Color::new_hex(0xff_0000));
        source.needs_update();
        assert_eq!(source.version, 1);

        let mut target = PointsMaterial::default();
        let target_uuid = target.uuid;
        target.set_name("target");

        target.copy_from(&source);

        // Upstream `copy()` does not copy uuid / version / id.
        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "source");
        assert_eq!(target.size(), 8.0);
        assert_eq!(target.color(), Color::new_hex(0xff_0000));
    }

    #[test]
    fn points_clone_and_clone_box() {
        let mut material = PointsMaterial::default();
        material.set_name("clone-me");
        material.needs_update();

        let cloned = material.clone();
        assert_eq!(cloned.uuid, material.uuid);
        assert_eq!(cloned.name(), "clone-me");
        assert_eq!(cloned.version, 1);

        let boxed = material.clone_box();
        assert_eq!(boxed.uuid(), material.uuid());
        assert_eq!(boxed.name(), "clone-me");
        assert_eq!(boxed.version(), 1);
        // Downcast round-trip via `as_any`.
        assert!(boxed.as_any().is::<PointsMaterial>());
        assert!(boxed.downcast_ref::<PointsMaterial>().is_some());
    }

    #[test]
    fn points_trait_setters() {
        let mut material = PointsMaterial::default();
        material.set_transparent(true);
        material.set_opacity(0.25);
        material.set_side(Side::Double);
        material.set_name("points");

        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.25);
        assert_eq!(material.side(), Side::Double);
        assert_eq!(material.name(), "points");
    }

    #[test]
    fn points_is_points_material_flag() {
        let material = PointsMaterial::default();
        assert!(material.is_points_material());
        assert!(material.as_any().is::<PointsMaterial>());
        let other = PointsMaterial::default();
        assert_ne!(material.uuid, other.uuid);
    }

    #[test]
    fn points_mutable_base_state() {
        let mut material = PointsMaterial::default();
        material.parameters.blending = Blending::Additive;
        material.parameters.blend_src = BlendingFactor::One;
        material.parameters.blend_dst = BlendingFactor::One;
        material.parameters.blend_equation = BlendingEquation::Add;
        assert_eq!(material.blending(), Blending::Additive);
        assert_eq!(material.blend_src(), BlendingFactor::One);
        assert_eq!(material.blend_dst(), BlendingFactor::One);
        assert_eq!(material.blend_equation(), BlendingEquation::Add);

        material.parameters.precision = Some(Precision::High);
        assert_eq!(material.precision(), Some(Precision::High));
        material.parameters.shadow_side = Some(Side::Back);
        assert_eq!(material.shadow_side(), Some(Side::Back));
        material.parameters.polygon_offset = true;
        material.parameters.polygon_offset_factor = 1.0;
        material.parameters.polygon_offset_units = 2.0;
        assert!(material.polygon_offset());
        assert_eq!(material.polygon_offset_factor(), 1.0);
        assert_eq!(material.polygon_offset_units(), 2.0);

        material.parameters.dithering = true;
        material.parameters.clip_shadows = true;
        assert!(material.dithering());
        assert!(material.clip_shadows());
        material.parameters.tone_mapped = false;
        material.parameters.visible = false;
        material.parameters.color_write = false;
        assert!(!material.tone_mapped());
        assert!(!material.visible());
        assert!(!material.color_write());

        // Stencil / depth-func base state is present and mutable.
        material.parameters.depth_func = DepthFunc::Less;
        material.parameters.stencil_write = true;
        material.parameters.stencil_write_mask = 0xff;
        assert_eq!(material.parameters.depth_func, DepthFunc::Less);
        assert!(material.parameters.stencil_write);
        assert_eq!(material.parameters.stencil_write_mask, 0xff);
    }
}
