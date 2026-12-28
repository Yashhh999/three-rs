//! `MeshPhysicalMaterial` — 1:1 Rust port of three.js r188
//! [`MeshPhysicalMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/MeshPhysicalMaterial.js).
//!
//! An extension of [`MeshStandardMaterial`] providing the advanced
//! physically-based rendering properties:
//!
//! * **Anisotropy** — brushed-metal directional highlights.
//! * **Clearcoat** — a thin translucent layer over the base layer (car paint).
//! * **Diffuse roughness** — the EON energy-preserving rough diffuse model.
//! * **Iridescence** — angle-dependent RGB colour shift (soap bubbles).
//! * **Transmission** — physically-based transparency (glass).
//! * **Retroreflection** — specular light redirected back to the source.
//! * **Sheen** — cloth / fabric retroreflection.
//! * **Specular** — flexible reflectivity for non-metals.
//!
//! # Extending `MeshStandardMaterial`
//!
//! Rust has no inheritance, so [`MeshPhysicalMaterialParameters`] *flattens*
//! every field of [`MeshStandardMaterialParameters`] and adds the physical
//! fields on top. This keeps the upstream field names at the top level
//! (`params.color`, `params.clearcoat`, ...) and allows
//! `..Default::default()` struct-update syntax. The relationship is made
//! explicit through [`From`] conversions in both directions and through
//! [`MeshPhysicalMaterial::from_standard`].
//!
//! # Numerical / behavioural parity
//!
//! * The feature-strength properties (`anisotropy`, `clearcoat`,
//!   `diffuse_roughness`, `dispersion`, `iridescence`, `retroreflectivity`,
//!   `sheen`, `transmission`) bump `version` whenever they cross the `0`
//!   boundary, exactly like the upstream setters.
//! * `reflectivity` is a *computed* property: the getter returns
//!   `clamp(2.5 * (ior - 1) / (ior + 1), 0, 1)` and the setter inverts it to
//!   `ior = (1 + 0.4 * r) / (1 - 0.4 * r)`.
//! * `iridescence_thickness_range` is the deprecated two-element alias of
//!   `iridescence_thickness_minimum` / `iridescence_thickness_maximum`.
//! * `attenuation_distance` defaults to `f32::INFINITY`.
//!
//! ```
//! use three_materials::{MeshPhysicalMaterial, MeshPhysicalMaterialParameters};
//!
//! let mat = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters {
//!     clearcoat: 1.0,
//!     clearcoat_roughness: 0.1,
//!     ..Default::default()
//! });
//! assert_eq!(mat.clearcoat(), 1.0);
//! ```

#![allow(clippy::float_cmp)] // 1:1 parity with the JS `> 0` version-bump tests.
#![allow(clippy::missing_const_for_fn)] // Accessors could be `const`; parity first.
#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&Color` / `&Vector2` params.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)] // hex color literals

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;
use three_math::math_utils::clamp;
use three_math::{Color, Euler, Plane, Vector2};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, DepthFunc, Material, NormalMapType, Precision,
    Side, StencilFunc, StencilOp, Uuid, copy_accessors, impl_material, material_parameters,
    ref_accessors,
};
use crate::mesh_standard::{MeshStandardMaterial, MeshStandardMaterialParameters};

/// Copies the standard-material subset (standard-specific + base fields) between
/// two parameter structs.
///
/// Used by the two [`From`] conversions so the flattened inheritance stays
/// mechanical and cannot drift.
macro_rules! copy_standard_params {
    ($dst:ident, $src:ident) => {
        $dst.color = $src.color;
        $dst.roughness = $src.roughness;
        $dst.metalness = $src.metalness;
        $dst.map = $src.map;
        $dst.light_map = $src.light_map;
        $dst.light_map_intensity = $src.light_map_intensity;
        $dst.ao_map = $src.ao_map;
        $dst.ao_map_intensity = $src.ao_map_intensity;
        $dst.emissive = $src.emissive;
        $dst.emissive_map = $src.emissive_map;
        $dst.emissive_intensity = $src.emissive_intensity;
        $dst.bump_map = $src.bump_map;
        $dst.bump_scale = $src.bump_scale;
        $dst.normal_map = $src.normal_map;
        $dst.normal_map_type = $src.normal_map_type;
        $dst.normal_scale = $src.normal_scale;
        $dst.displacement_map = $src.displacement_map;
        $dst.displacement_scale = $src.displacement_scale;
        $dst.displacement_bias = $src.displacement_bias;
        $dst.roughness_map = $src.roughness_map;
        $dst.metalness_map = $src.metalness_map;
        $dst.alpha_map = $src.alpha_map;
        $dst.env_map = $src.env_map;
        $dst.env_map_rotation = $src.env_map_rotation;
        $dst.env_map_intensity = $src.env_map_intensity;
        $dst.transparent = $src.transparent;
        $dst.opacity = $src.opacity;
        $dst.side = $src.side;
        $dst.blending = $src.blending;
        $dst.blend_src = $src.blend_src;
        $dst.blend_dst = $src.blend_dst;
        $dst.blend_equation = $src.blend_equation;
        $dst.blend_src_alpha = $src.blend_src_alpha;
        $dst.blend_dst_alpha = $src.blend_dst_alpha;
        $dst.blend_equation_alpha = $src.blend_equation_alpha;
        $dst.blend_color = $src.blend_color;
        $dst.blend_alpha = $src.blend_alpha;
        $dst.depth_func = $src.depth_func;
        $dst.depth_test = $src.depth_test;
        $dst.depth_write = $src.depth_write;
        $dst.stencil_write_mask = $src.stencil_write_mask;
        $dst.stencil_func = $src.stencil_func;
        $dst.stencil_ref = $src.stencil_ref;
        $dst.stencil_func_mask = $src.stencil_func_mask;
        $dst.stencil_fail = $src.stencil_fail;
        $dst.stencil_z_fail = $src.stencil_z_fail;
        $dst.stencil_z_pass = $src.stencil_z_pass;
        $dst.stencil_write = $src.stencil_write;
        $dst.clip_intersection = $src.clip_intersection;
        $dst.clip_shadows = $src.clip_shadows;
        $dst.shadow_side = $src.shadow_side;
        $dst.color_write = $src.color_write;
        $dst.precision = $src.precision;
        $dst.polygon_offset = $src.polygon_offset;
        $dst.polygon_offset_factor = $src.polygon_offset_factor;
        $dst.polygon_offset_units = $src.polygon_offset_units;
        $dst.dithering = $src.dithering;
        $dst.alpha_hash = $src.alpha_hash;
        $dst.alpha_test = $src.alpha_test;
        $dst.alpha_to_coverage = $src.alpha_to_coverage;
        $dst.premultiplied_alpha = $src.premultiplied_alpha;
        $dst.force_single_pass = $src.force_single_pass;
        $dst.allow_override = $src.allow_override;
        $dst.visible = $src.visible;
        $dst.tone_mapped = $src.tone_mapped;
        $dst.wireframe = $src.wireframe;
        $dst.wireframe_line_width = $src.wireframe_line_width;
        $dst.vertex_colors = $src.vertex_colors;
        $dst.flat_shading = $src.flat_shading;
        $dst.fog = $src.fog;
        $dst.clipping_planes = $src.clipping_planes;
        $dst.wireframe_line_cap = $src.wireframe_line_cap;
        $dst.wireframe_line_join = $src.wireframe_line_join;
        $dst.user_data = $src.user_data;
    };
}

/// Generates a feature-strength setter that bumps `version` when the value
/// crosses the `0` boundary (the upstream `get/set` pair).
macro_rules! feature_param {
    ($field:ident, $set:ident : $ty:ty) => {
        #[doc = concat!("Returns the `", stringify!($field), "` parameter.")]
        #[must_use]
        #[inline]
        pub fn $field(&self) -> $ty {
            self.parameters.$field
        }

        #[doc = concat!("Sets the `", stringify!($field), "` parameter, bumping `version` when it crosses the `0` boundary.")]
        #[inline]
        pub fn $set(&mut self, value: $ty) {
            if (self.parameters.$field > 0.0) != (value > 0.0) {
                self.version = self.version.wrapping_add(1);
            }
            self.parameters.$field = value;
        }
    };
}

material_parameters! {
    /// Parameters for [`MeshPhysicalMaterial`]. Every field of [`MeshStandardMaterialParameters`] is repeated here (flattened inheritance) together with the physical-material fields. The base `Material.js` state is appended automatically.
    MeshPhysicalMaterialParameters {
        /// Diffuse color. Default white (`0xffffff`).
        color: Color = Color::WHITE,
        /// How rough the material appears. Default `1.0`.
        roughness: f32 = 1.0,
        /// How much the material is like a metal. Default `0.0`.
        metalness: f32 = 0.0,
        /// The color map. Default `null`.
        map: Option<TextureHandle> = None,
        /// The light map. Default `null`.
        light_map: Option<TextureHandle> = None,
        /// Intensity of the baked light. Default `1.0`.
        light_map_intensity: f32 = 1.0,
        /// Ambient occlusion map. Default `null`.
        ao_map: Option<TextureHandle> = None,
        /// Intensity of the ambient occlusion effect. Default `1.0`.
        ao_map_intensity: f32 = 1.0,
        /// Emissive color. Default black.
        emissive: Color = Color::BLACK,
        /// Emissive map. Default `null`.
        emissive_map: Option<TextureHandle> = None,
        /// Intensity of the emissive light. Default `1.0`.
        emissive_intensity: f32 = 1.0,
        /// Bump map. Default `null`.
        bump_map: Option<TextureHandle> = None,
        /// Bump map strength. Default `1.0`.
        bump_scale: f32 = 1.0,
        /// Normal map. Default `null`.
        normal_map: Option<TextureHandle> = None,
        /// Normal map type (upstream `normalMapType`, inherited from `MeshStandardMaterial`). Default [`NormalMapType::TangentSpace`].
        normal_map_type: NormalMapType = NormalMapType::TangentSpace,
        /// Normal map strength. Default `Vector2(1, 1)`.
        normal_scale: Vector2 = Vector2::new(1.0, 1.0),
        /// Displacement map. Default `null`.
        displacement_map: Option<TextureHandle> = None,
        /// Displacement scale. Default `1.0`.
        displacement_scale: f32 = 1.0,
        /// Displacement bias. Default `0.0`.
        displacement_bias: f32 = 0.0,
        /// Roughness map. Default `null`.
        roughness_map: Option<TextureHandle> = None,
        /// Metalness map. Default `null`.
        metalness_map: Option<TextureHandle> = None,
        /// Alpha map. Default `null`.
        alpha_map: Option<TextureHandle> = None,
        /// Environment map. Default `null`.
        env_map: Option<TextureHandle> = None,
        /// Environment map rotation. Default `(0, 0, 0)`.
        env_map_rotation: Euler = Euler::default(),
        /// Environment map intensity. Default `1.0`.
        env_map_intensity: f32 = 1.0,

        /// Rotation of the anisotropy in tangent/bitangent space, in radians. Default `0.0`.
        anisotropy_rotation: f32 = 0.0,
        /// Anisotropy direction/strength map. Default `null`.
        anisotropy_map: Option<TextureHandle> = None,
        /// Anisotropy strength, in `[0, 1]`. Default `0.0`.
        anisotropy: f32 = 0.0,
        /// Intensity of the clear coat layer, in `[0, 1]`. Default `0.0`.
        clearcoat: f32 = 0.0,
        /// Clear coat intensity map (red channel). Default `null`.
        clearcoat_map: Option<TextureHandle> = None,
        /// Roughness of the clear coat layer. Default `0.0`.
        clearcoat_roughness: f32 = 0.0,
        /// Clear coat roughness map (green channel). Default `null`.
        clearcoat_roughness_map: Option<TextureHandle> = None,
        /// Clear coat normal map. Default `null`.
        clearcoat_normal_map: Option<TextureHandle> = None,
        /// Clear coat normal map strength. Default `Vector2(1, 1)`.
        clearcoat_normal_scale: Vector2 = Vector2::new(1.0, 1.0),
        /// Roughness of the diffuse layer. Default `0.0`.
        diffuse_roughness: f32 = 0.0,
        /// Diffuse roughness map (red channel). Default `null`.
        diffuse_roughness_map: Option<TextureHandle> = None,
        /// Chromatic aberration strength for transmissive volumes. Default `0.0`.
        dispersion: f32 = 0.0,
        /// Index of refraction for non-metals, in `[1.0, 2.333]`. Default `1.5`.
        ior: f32 = 1.5,
        /// Iridescence strength, in `[0, 1]`. Default `0.0`.
        iridescence: f32 = 0.0,
        /// Iridescence map (red channel). Default `null`.
        iridescence_map: Option<TextureHandle> = None,
        /// Iridescence index of refraction. Default `1.3`.
        iridescence_ior: f32 = 1.3,
        /// Minimum iridescence layer thickness, in nanometres. Default `100.0`.
        iridescence_thickness_minimum: f32 = 100.0,
        /// Maximum iridescence layer thickness, in nanometres. Default `400.0`.
        iridescence_thickness_maximum: f32 = 400.0,
        /// Deprecated two-element alias of the min/max thickness. Default `[100.0, 400.0]`.
        iridescence_thickness_range: [f32; 2] = [100.0, 400.0],
        /// Iridescence thickness map (green channel). Default `null`.
        iridescence_thickness_map: Option<TextureHandle> = None,
        /// Retroreflection strength, in `[0, 1]`. Default `0.0`.
        retroreflectivity: f32 = 0.0,
        /// Retroreflection map (red channel). Default `null`.
        retroreflectivity_map: Option<TextureHandle> = None,
        /// Sheen intensity, in `[0, 1]`. Default `0.0`.
        sheen: f32 = 0.0,
        /// Sheen tint. Default black.
        sheen_color: Color = Color::BLACK,
        /// Sheen colour map. Default `null`.
        sheen_color_map: Option<TextureHandle> = None,
        /// Sheen layer roughness. Default `1.0`.
        sheen_roughness: f32 = 1.0,
        /// Sheen roughness map (alpha channel). Default `null`.
        sheen_roughness_map: Option<TextureHandle> = None,
        /// Transmission (optical transparency), in `[0, 1]`. Default `0.0`.
        transmission: f32 = 0.0,
        /// Transmission map (red channel). Default `null`.
        transmission_map: Option<TextureHandle> = None,
        /// Volume thickness beneath the surface. Default `0.0`.
        thickness: f32 = 0.0,
        /// Thickness map (green channel). Default `null`.
        thickness_map: Option<TextureHandle> = None,
        /// Mean free path of light in the medium. Default `f32::INFINITY`.
        attenuation_distance: f32 = f32::INFINITY,
        /// Colour white light turns into at the attenuation distance. Default white.
        attenuation_color: Color = Color::WHITE,
        /// Specular reflection scale for non-metals. Default `1.0`.
        specular_intensity: f32 = 1.0,
        /// Specular intensity map (alpha channel). Default `null`.
        specular_intensity_map: Option<TextureHandle> = None,
        /// Specular reflection tint for non-metals. Default white.
        specular_color: Color = Color::WHITE,
        /// Specular colour map. Default `null`.
        specular_color_map: Option<TextureHandle> = None,
    }
}

/// A physically based material extending [`MeshStandardMaterial`].
///
/// See [`MeshPhysicalMaterialParameters`] for the individual fields.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct MeshPhysicalMaterial {
    /// Universally unique identifier (fresh for every construction).
    pub uuid: Uuid,
    /// Optional display name. Empty by default.
    pub name: String,
    /// Incremented by [`Material::needs_update`] and feature toggles. Starts at
    /// `0`.
    pub version: u32,
    /// The material parameters (standard fields + physical extension).
    pub parameters: MeshPhysicalMaterialParameters,
}

impl MeshPhysicalMaterial {
    /// The shader `defines` emitted for this material: `STANDARD` + `PHYSICAL`.
    pub const DEFINES: &'static [(&'static str, &'static str)] =
        &[("STANDARD", ""), ("PHYSICAL", "")];

    /// The three.js type string: `"MeshPhysicalMaterial"`.
    pub const TYPE: &'static str = "MeshPhysicalMaterial";

    /// Constructs a material from `parameters`, assigning a fresh UUID and a
    /// zero `version`.
    #[must_use]
    pub fn new(parameters: MeshPhysicalMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Constructs a physical material from a standard material, preserving the
    /// standard parameters and name.
    #[must_use]
    pub fn from_standard(standard: MeshStandardMaterial) -> Self {
        Self {
            parameters: MeshPhysicalMaterialParameters::from(standard.parameters),
            uuid: Uuid::generate(),
            name: standard.name,
            version: standard.version,
        }
    }

    /// Returns a reference to the parameter block.
    #[must_use]
    #[inline]
    pub fn parameters(&self) -> &MeshPhysicalMaterialParameters {
        &self.parameters
    }

    /// Returns a mutable reference to the parameter block.
    #[inline]
    pub fn parameters_mut(&mut self) -> &mut MeshPhysicalMaterialParameters {
        &mut self.parameters
    }

    /// Returns the standard-material subset of the parameters.
    #[must_use]
    pub fn to_standard_parameters(&self) -> MeshStandardMaterialParameters {
        MeshStandardMaterialParameters::from(self.parameters.clone())
    }

    /// Returns `true` — the three.js `isMeshPhysicalMaterial` type flag.
    #[must_use]
    #[inline]
    pub fn is_mesh_physical_material(&self) -> bool {
        true
    }

    /// Returns the shader `defines` for this material.
    #[must_use]
    #[inline]
    pub fn defines(&self) -> &'static [(&'static str, &'static str)] {
        Self::DEFINES
    }

    /// Returns the three.js type string.
    #[must_use]
    #[inline]
    pub fn material_type(&self) -> &'static str {
        Self::TYPE
    }

    /// Sets the alpha test threshold, bumping `version` when it crosses `0`.
    #[inline]
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version = self.version.wrapping_add(1);
        }
        self.parameters.alpha_test = value;
    }

    /// Returns the wireframe line cap style.
    #[must_use]
    #[inline]
    pub fn wireframe_line_cap(&self) -> &str {
        &self.parameters.wireframe_line_cap
    }

    /// Sets the wireframe line cap style.
    #[inline]
    pub fn set_wireframe_line_cap(&mut self, value: impl Into<String>) {
        self.parameters.wireframe_line_cap = value.into();
    }

    /// Returns the wireframe line join style.
    #[must_use]
    #[inline]
    pub fn wireframe_line_join(&self) -> &str {
        &self.parameters.wireframe_line_join
    }

    /// Sets the wireframe line join style.
    #[inline]
    pub fn set_wireframe_line_join(&mut self, value: impl Into<String>) {
        self.parameters.wireframe_line_join = value.into();
    }

    /// Returns the reflectivity of non-metallic materials, derived from `ior`.
    ///
    /// This is the upstream computed property
    /// `clamp(2.5 * (ior - 1) / (ior + 1), 0, 1)`.
    #[must_use]
    #[inline]
    pub fn reflectivity(&self) -> f32 {
        clamp(
            2.5 * (self.parameters.ior - 1.0) / (self.parameters.ior + 1.0),
            0.0,
            1.0,
        )
    }

    /// Sets the reflectivity, inverting the upstream formula to store `ior`.
    ///
    /// `ior = (1 + 0.4 * reflectivity) / (1 - 0.4 * reflectivity)`.
    #[inline]
    pub fn set_reflectivity(&mut self, reflectivity: f32) {
        self.parameters.ior = (1.0 + 0.4 * reflectivity) / (1.0 - 0.4 * reflectivity);
    }

    /// Returns the minimum iridescence layer thickness, in nanometres.
    #[must_use]
    #[inline]
    pub fn iridescence_thickness_minimum(&self) -> f32 {
        self.parameters.iridescence_thickness_minimum
    }

    /// Returns the maximum iridescence layer thickness, in nanometres.
    #[must_use]
    #[inline]
    pub fn iridescence_thickness_maximum(&self) -> f32 {
        self.parameters.iridescence_thickness_maximum
    }

    /// Returns the deprecated `[minimum, maximum]` iridescence thickness range.
    #[must_use]
    #[inline]
    pub fn iridescence_thickness_range(&self) -> [f32; 2] {
        [
            self.parameters.iridescence_thickness_minimum,
            self.parameters.iridescence_thickness_maximum,
        ]
    }

    /// Sets the deprecated `[minimum, maximum]` iridescence thickness range.
    #[inline]
    pub fn set_iridescence_thickness_range(&mut self, range: [f32; 2]) {
        self.parameters.iridescence_thickness_minimum = range[0];
        self.parameters.iridescence_thickness_maximum = range[1];
        self.parameters.iridescence_thickness_range = range;
    }

    /// Sets the minimum iridescence thickness and mirrors it into the deprecated
    /// range field.
    #[inline]
    pub fn set_iridescence_thickness_minimum(&mut self, value: f32) {
        self.parameters.iridescence_thickness_minimum = value;
        self.parameters.iridescence_thickness_range[0] = value;
    }

    /// Sets the maximum iridescence thickness and mirrors it into the deprecated
    /// range field.
    #[inline]
    pub fn set_iridescence_thickness_maximum(&mut self, value: f32) {
        self.parameters.iridescence_thickness_maximum = value;
        self.parameters.iridescence_thickness_range[1] = value;
    }

    copy_accessors!(
        color => set_color: Color,
        roughness => set_roughness: f32,
        metalness => set_metalness: f32,
        map => set_map: Option<TextureHandle>,
        light_map => set_light_map: Option<TextureHandle>,
        light_map_intensity => set_light_map_intensity: f32,
        ao_map => set_ao_map: Option<TextureHandle>,
        ao_map_intensity => set_ao_map_intensity: f32,
        emissive => set_emissive: Color,
        emissive_map => set_emissive_map: Option<TextureHandle>,
        emissive_intensity => set_emissive_intensity: f32,
        bump_map => set_bump_map: Option<TextureHandle>,
        bump_scale => set_bump_scale: f32,
        normal_map => set_normal_map: Option<TextureHandle>,
        normal_map_type => set_normal_map_type: NormalMapType,
        normal_scale => set_normal_scale: Vector2,
        displacement_map => set_displacement_map: Option<TextureHandle>,
        displacement_scale => set_displacement_scale: f32,
        displacement_bias => set_displacement_bias: f32,
        roughness_map => set_roughness_map: Option<TextureHandle>,
        metalness_map => set_metalness_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        env_map => set_env_map: Option<TextureHandle>,
        env_map_rotation => set_env_map_rotation: Euler,
        env_map_intensity => set_env_map_intensity: f32,
        transparent => set_transparent: bool,
        opacity => set_opacity: f32,
        side => set_side: Side,
        blending => set_blending: Blending,
        blend_src => set_blend_src: BlendingFactor,
        blend_dst => set_blend_dst: BlendingFactor,
        blend_equation => set_blend_equation: BlendingEquation,
        blend_src_alpha => set_blend_src_alpha: Option<BlendingFactor>,
        blend_dst_alpha => set_blend_dst_alpha: Option<BlendingFactor>,
        blend_equation_alpha => set_blend_equation_alpha: Option<BlendingEquation>,
        blend_color => set_blend_color: Color,
        blend_alpha => set_blend_alpha: f32,
        depth_func => set_depth_func: DepthFunc,
        depth_test => set_depth_test: bool,
        depth_write => set_depth_write: bool,
        stencil_write_mask => set_stencil_write_mask: u32,
        stencil_func => set_stencil_func: StencilFunc,
        stencil_ref => set_stencil_ref: u32,
        stencil_func_mask => set_stencil_func_mask: u32,
        stencil_fail => set_stencil_fail: StencilOp,
        stencil_z_fail => set_stencil_z_fail: StencilOp,
        stencil_z_pass => set_stencil_z_pass: StencilOp,
        stencil_write => set_stencil_write: bool,
        clip_intersection => set_clip_intersection: bool,
        clip_shadows => set_clip_shadows: bool,
        shadow_side => set_shadow_side: Option<Side>,
        color_write => set_color_write: bool,
        precision => set_precision: Option<Precision>,
        polygon_offset => set_polygon_offset: bool,
        polygon_offset_factor => set_polygon_offset_factor: f32,
        polygon_offset_units => set_polygon_offset_units: f32,
        dithering => set_dithering: bool,
        alpha_hash => set_alpha_hash: bool,
        alpha_to_coverage => set_alpha_to_coverage: bool,
        premultiplied_alpha => set_premultiplied_alpha: bool,
        force_single_pass => set_force_single_pass: bool,
        allow_override => set_allow_override: bool,
        visible => set_visible: bool,
        tone_mapped => set_tone_mapped: bool,
        wireframe => set_wireframe: bool,
        wireframe_line_width => set_wireframe_line_width: f32,
        vertex_colors => set_vertex_colors: bool,
        flat_shading => set_flat_shading: bool,
        fog => set_fog: bool,
        anisotropy_rotation => set_anisotropy_rotation: f32,
        anisotropy_map => set_anisotropy_map: Option<TextureHandle>,
        clearcoat_map => set_clearcoat_map: Option<TextureHandle>,
        clearcoat_roughness => set_clearcoat_roughness: f32,
        clearcoat_roughness_map => set_clearcoat_roughness_map: Option<TextureHandle>,
        clearcoat_normal_map => set_clearcoat_normal_map: Option<TextureHandle>,
        clearcoat_normal_scale => set_clearcoat_normal_scale: Vector2,
        diffuse_roughness_map => set_diffuse_roughness_map: Option<TextureHandle>,
        ior => set_ior: f32,
        iridescence_map => set_iridescence_map: Option<TextureHandle>,
        iridescence_ior => set_iridescence_ior: f32,
        iridescence_thickness_map => set_iridescence_thickness_map: Option<TextureHandle>,
        retroreflectivity_map => set_retroreflectivity_map: Option<TextureHandle>,
        sheen_color => set_sheen_color: Color,
        sheen_color_map => set_sheen_color_map: Option<TextureHandle>,
        sheen_roughness => set_sheen_roughness: f32,
        sheen_roughness_map => set_sheen_roughness_map: Option<TextureHandle>,
        transmission_map => set_transmission_map: Option<TextureHandle>,
        thickness => set_thickness: f32,
        thickness_map => set_thickness_map: Option<TextureHandle>,
        attenuation_distance => set_attenuation_distance: f32,
        attenuation_color => set_attenuation_color: Color,
        specular_intensity => set_specular_intensity: f32,
        specular_intensity_map => set_specular_intensity_map: Option<TextureHandle>,
        specular_color => set_specular_color: Color,
        specular_color_map => set_specular_color_map: Option<TextureHandle>,
    );

    ref_accessors!(
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
        user_data => set_user_data: Value,
    );

    feature_param!(anisotropy, set_anisotropy: f32);
    feature_param!(clearcoat, set_clearcoat: f32);
    feature_param!(diffuse_roughness, set_diffuse_roughness: f32);
    feature_param!(dispersion, set_dispersion: f32);
    feature_param!(iridescence, set_iridescence: f32);
    feature_param!(retroreflectivity, set_retroreflectivity: f32);
    feature_param!(sheen, set_sheen: f32);
    feature_param!(transmission, set_transmission: f32);

    /// Copies `name` and the parameter block from `source`.
    ///
    /// `uuid` and `version` are deliberately **not** copied.
    #[must_use]
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.name.clone_from(&source.name);
        self.parameters = source.parameters.clone();
        self
    }
}

impl Default for MeshPhysicalMaterial {
    /// Returns a material with all upstream defaults.
    fn default() -> Self {
        Self::new(MeshPhysicalMaterialParameters::default())
    }
}

impl From<MeshPhysicalMaterialParameters> for MeshPhysicalMaterial {
    /// Converts a parameter block into a material with a fresh UUID.
    fn from(parameters: MeshPhysicalMaterialParameters) -> Self {
        Self::new(parameters)
    }
}

impl From<MeshStandardMaterial> for MeshPhysicalMaterial {
    /// Converts a standard material into a physical one, preserving the
    /// standard parameters and name.
    fn from(standard: MeshStandardMaterial) -> Self {
        Self::from_standard(standard)
    }
}

impl From<MeshStandardMaterialParameters> for MeshPhysicalMaterialParameters {
    /// Lifts a standard parameter block into a physical one, keeping the
    /// standard values and defaulting the physical extension.
    fn from(standard: MeshStandardMaterialParameters) -> Self {
        let mut physical = Self::default();
        copy_standard_params!(physical, standard);
        physical
    }
}

impl From<MeshPhysicalMaterialParameters> for MeshStandardMaterialParameters {
    /// Projects a physical parameter block onto the standard subset, dropping
    /// the physical extension.
    fn from(physical: MeshPhysicalMaterialParameters) -> Self {
        let mut standard = Self::default();
        copy_standard_params!(standard, physical);
        standard
    }
}

impl_material!(MeshPhysicalMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::unnecessary_wraps, clippy::field_reassign_with_default)]

    use super::*;
    use three_core::{Handle, ObjectSpaceNormalMap, TangentSpaceNormalMap};

    /// Builds a texture handle with a known dense index.
    fn texture(index: u32) -> Option<TextureHandle> {
        Some(TextureHandle::new(Handle::new(index, 0)))
    }

    #[test]
    fn physical_default_clearcoat() {
        let m = MeshPhysicalMaterial::default();
        assert_eq!(m.clearcoat(), 0.0);
        assert_eq!(m.clearcoat_roughness(), 0.0);
        assert_eq!(m.clearcoat_normal_scale(), Vector2::new(1.0, 1.0));
        assert!(m.clearcoat_map().is_none());
        assert!(m.clearcoat_roughness_map().is_none());
        assert!(m.clearcoat_normal_map().is_none());
    }

    #[test]
    fn physical_clearcoat() {
        let mut m = MeshPhysicalMaterial::default();
        m.set_clearcoat(0.75);
        m.set_clearcoat_roughness(0.2);
        m.set_clearcoat_normal_scale(Vector2::new(0.5, 1.5));
        m.set_clearcoat_map(texture(10));
        m.set_clearcoat_roughness_map(texture(11));
        m.set_clearcoat_normal_map(texture(12));
        assert_eq!(m.clearcoat(), 0.75);
        assert_eq!(m.clearcoat_roughness(), 0.2);
        assert_eq!(m.clearcoat_normal_scale(), Vector2::new(0.5, 1.5));
        assert_eq!(m.clearcoat_map().unwrap().index(), 10);
        assert_eq!(m.clearcoat_roughness_map().unwrap().index(), 11);
        assert_eq!(m.clearcoat_normal_map().unwrap().index(), 12);
    }

    #[test]
    fn physical_transmission_thickness() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.transmission(), 0.0);
        assert_eq!(m.thickness(), 0.0);
        assert!(m.transmission_map().is_none());
        assert!(m.thickness_map().is_none());
        m.set_transmission(0.9);
        m.set_thickness(2.5);
        m.set_transmission_map(texture(13));
        m.set_thickness_map(texture(14));
        assert_eq!(m.transmission(), 0.9);
        assert_eq!(m.thickness(), 2.5);
        assert_eq!(m.transmission_map().unwrap().index(), 13);
        assert_eq!(m.thickness_map().unwrap().index(), 14);
    }

    #[test]
    fn physical_iridescence() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.iridescence(), 0.0);
        assert_eq!(m.iridescence_ior(), 1.3);
        assert_eq!(m.iridescence_thickness_minimum(), 100.0);
        assert_eq!(m.iridescence_thickness_maximum(), 400.0);
        assert_eq!(m.iridescence_thickness_range(), [100.0, 400.0]);
        m.set_iridescence(0.8);
        m.set_iridescence_ior(1.8);
        m.set_iridescence_thickness_range([200.0, 600.0]);
        m.set_iridescence_map(texture(15));
        m.set_iridescence_thickness_map(texture(16));
        assert_eq!(m.iridescence(), 0.8);
        assert_eq!(m.iridescence_ior(), 1.8);
        assert_eq!(m.iridescence_thickness_minimum(), 200.0);
        assert_eq!(m.iridescence_thickness_maximum(), 600.0);
        assert_eq!(m.iridescence_thickness_range(), [200.0, 600.0]);
        assert_eq!(m.iridescence_map().unwrap().index(), 15);
        assert_eq!(m.iridescence_thickness_map().unwrap().index(), 16);
    }

    #[test]
    fn physical_sheen() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.sheen(), 0.0);
        assert_eq!(m.sheen_color(), Color::BLACK);
        assert_eq!(m.sheen_roughness(), 1.0);
        assert!(m.sheen_color_map().is_none());
        assert!(m.sheen_roughness_map().is_none());
        m.set_sheen(0.5);
        m.set_sheen_color(Color::new_hex(0xff8800));
        m.set_sheen_roughness(0.4);
        m.set_sheen_color_map(texture(17));
        m.set_sheen_roughness_map(texture(18));
        assert_eq!(m.sheen(), 0.5);
        assert_eq!(m.sheen_color(), Color::new_hex(0xff8800));
        assert_eq!(m.sheen_roughness(), 0.4);
        assert_eq!(m.sheen_color_map().unwrap().index(), 17);
        assert_eq!(m.sheen_roughness_map().unwrap().index(), 18);
    }

    #[test]
    fn physical_anisotropy() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.anisotropy(), 0.0);
        assert_eq!(m.anisotropy_rotation(), 0.0);
        assert!(m.anisotropy_map().is_none());
        m.set_anisotropy(0.6);
        m.set_anisotropy_rotation(std::f32::consts::FRAC_PI_4);
        m.set_anisotropy_map(texture(19));
        assert_eq!(m.anisotropy(), 0.6);
        assert_eq!(m.anisotropy_rotation(), std::f32::consts::FRAC_PI_4);
        assert_eq!(m.anisotropy_map().unwrap().index(), 19);
    }

    #[test]
    fn physical_attenuation() {
        let mut m = MeshPhysicalMaterial::default();
        assert!(m.attenuation_distance().is_infinite());
        assert_eq!(m.attenuation_color(), Color::WHITE);
        m.set_attenuation_distance(1.5);
        m.set_attenuation_color(Color::new_hex(0x00ff00));
        assert_eq!(m.attenuation_distance(), 1.5);
        assert_eq!(m.attenuation_color(), Color::new_hex(0x00ff00));
    }

    #[test]
    fn physical_specular_intensity() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.specular_intensity(), 1.0);
        assert_eq!(m.specular_color(), Color::WHITE);
        assert!(m.specular_intensity_map().is_none());
        assert!(m.specular_color_map().is_none());
        m.set_specular_intensity(0.3);
        m.set_specular_color(Color::new_hex(0x88ccff));
        m.set_specular_intensity_map(texture(20));
        m.set_specular_color_map(texture(21));
        assert_eq!(m.specular_intensity(), 0.3);
        assert_eq!(m.specular_color(), Color::new_hex(0x88ccff));
        assert_eq!(m.specular_intensity_map().unwrap().index(), 20);
        assert_eq!(m.specular_color_map().unwrap().index(), 21);
    }

    #[test]
    fn physical_reflectivity_ior_roundtrip() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.ior(), 1.5);
        assert!((m.reflectivity() - 0.5).abs() < 1e-6);
        m.set_reflectivity(0.5);
        assert!((m.ior() - 1.5).abs() < 1e-6);
        m.set_reflectivity(0.0);
        assert!((m.ior() - 1.0).abs() < 1e-6);
        m.set_reflectivity(1.0);
        assert!((m.ior() - 7.0 / 3.0).abs() < 1e-6);
        m.set_ior(2.0);
        assert!((m.reflectivity() - 2.5 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn physical_extends_standard() {
        let m = MeshPhysicalMaterial::default();
        assert_eq!(m.color(), Color::WHITE);
        assert_eq!(m.roughness(), 1.0);
        assert_eq!(m.metalness(), 0.0);
        assert_eq!(m.normal_scale(), Vector2::new(1.0, 1.0));
        assert_eq!(m.env_map_intensity(), 1.0);
        assert_eq!(m.emissive(), Color::BLACK);

        let standard = MeshStandardMaterial::default();
        let physical = MeshPhysicalMaterial::from_standard(standard);
        assert_eq!(physical.roughness(), 1.0);
        assert_eq!(physical.clearcoat(), 0.0);
    }

    #[test]
    fn physical_from_standard_parameters() {
        let standard = MeshStandardMaterialParameters {
            roughness: 0.4,
            metalness: 0.6,
            color: Color::new_hex(0xabcdef),
            ..Default::default()
        };
        let physical = MeshPhysicalMaterialParameters::from(standard);
        assert_eq!(physical.roughness, 0.4);
        assert_eq!(physical.metalness, 0.6);
        assert_eq!(physical.color, Color::new_hex(0xabcdef));
        assert_eq!(physical.clearcoat, 0.0);

        let back = MeshStandardMaterialParameters::from(physical);
        assert_eq!(back.roughness, 0.4);
        assert_eq!(back.metalness, 0.6);
        assert_eq!(back.color, Color::new_hex(0xabcdef));
    }

    /// Acceptance (v2 agent 05): the physical material stores `normal_map_type`
    /// as the [`NormalMapType`] enum, identical to [`MeshStandardMaterial`].
    #[test]
    fn physical_normal_map_type_enum() {
        // Compile-time proof that the parameter field is exactly `NormalMapType`.
        let parameters = MeshPhysicalMaterialParameters::default();
        let map_type: NormalMapType = parameters.normal_map_type;
        assert_eq!(map_type, NormalMapType::TangentSpace);
        assert_eq!(map_type.as_u32(), TangentSpaceNormalMap);

        // Getter / setter roundtrip through the enum.
        let mut material = MeshPhysicalMaterial::default();
        material.set_normal_map_type(NormalMapType::ObjectSpace);
        let got: NormalMapType = material.normal_map_type();
        assert_eq!(got, NormalMapType::ObjectSpace);
        assert_eq!(got.as_u32(), ObjectSpaceNormalMap);

        // The standard <-> physical parameter conversions preserve the enum.
        let standard = MeshStandardMaterialParameters {
            normal_map_type: NormalMapType::ObjectSpace,
            ..Default::default()
        };
        let physical = MeshPhysicalMaterialParameters::from(standard);
        assert_eq!(physical.normal_map_type, NormalMapType::ObjectSpace);
        let back = MeshStandardMaterialParameters::from(physical);
        assert_eq!(back.normal_map_type, NormalMapType::ObjectSpace);

        // `from_standard` preserves the enum as well.
        let mut standard_material = MeshStandardMaterial::default();
        standard_material.set_normal_map_type(NormalMapType::ObjectSpace);
        let converted = MeshPhysicalMaterial::from_standard(standard_material);
        assert_eq!(converted.normal_map_type(), NormalMapType::ObjectSpace);
    }

    #[test]
    fn physical_material_trait_defaults() {
        let mut m = MeshPhysicalMaterial::default();
        assert!(!m.transparent());
        assert_eq!(m.opacity(), 1.0);
        assert_eq!(m.side(), Side::Front);
        assert_eq!(m.name(), "");
        assert_eq!(m.version(), 0);
        assert!(m.depth_test());
        assert!(m.depth_write());
        assert_eq!(m.blending(), Blending::Normal);
        assert!(m.fog());
        assert!(m.tone_mapped());
        assert!(m.visible());
        assert!(m.color_write());

        m.set_transparent(true);
        m.set_opacity(0.25);
        m.set_side(Side::Back);
        m.set_name("glass");
        assert!(m.transparent());
        assert_eq!(m.opacity(), 0.25);
        assert_eq!(m.side(), Side::Back);
        assert_eq!(m.name(), "glass");
        m.needs_update();
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn physical_feature_version_bumps() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.version(), 0);
        m.set_clearcoat(0.5);
        assert_eq!(m.version(), 1);
        m.set_clearcoat(0.6);
        assert_eq!(m.version(), 1, "staying above zero must not bump");
        m.set_clearcoat(0.0);
        assert_eq!(m.version(), 2, "crossing back to zero must bump");

        m.set_transmission(0.5);
        assert_eq!(m.version(), 3);
        m.set_sheen(0.5);
        assert_eq!(m.version(), 4);
        m.set_iridescence(0.5);
        assert_eq!(m.version(), 5);
        m.set_anisotropy(0.5);
        assert_eq!(m.version(), 6);
        m.set_dispersion(0.5);
        assert_eq!(m.version(), 7);
        m.set_diffuse_roughness(0.5);
        assert_eq!(m.version(), 8);
        m.set_retroreflectivity(0.5);
        assert_eq!(m.version(), 9);
    }

    #[test]
    fn physical_clone_box_and_copy() {
        let mut a = MeshPhysicalMaterial::default();
        a.set_name("a");
        a.set_clearcoat(0.9);
        a.set_transmission(0.5);

        let mut b = MeshPhysicalMaterial::default();
        let _ = b.copy(&a);
        assert_eq!(b.name(), "a");
        assert_eq!(b.clearcoat(), 0.9);
        assert_eq!(b.transmission(), 0.5);
        assert_ne!(a.uuid(), b.uuid());

        let boxed: Box<dyn Material> = a.clone_box();
        let downcast = boxed
            .as_any()
            .downcast_ref::<MeshPhysicalMaterial>()
            .expect("clone_box must downcast to MeshPhysicalMaterial");
        assert_eq!(downcast.name(), "a");
        assert_eq!(downcast.clearcoat(), 0.9);

        let cloned = a.clone();
        assert_eq!(cloned.clearcoat(), 0.9);
    }

    #[test]
    fn physical_defines_and_type() {
        let m = MeshPhysicalMaterial::default();
        assert_eq!(m.material_type(), "MeshPhysicalMaterial");
        assert!(m.is_mesh_physical_material());
        assert_eq!(m.defines(), &[("STANDARD", ""), ("PHYSICAL", "")]);
    }

    #[test]
    fn physical_diffuse_roughness_and_retroreflectivity() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.diffuse_roughness(), 0.0);
        assert_eq!(m.retroreflectivity(), 0.0);
        assert!(m.diffuse_roughness_map().is_none());
        assert!(m.retroreflectivity_map().is_none());
        m.set_diffuse_roughness(0.3);
        m.set_retroreflectivity(0.7);
        m.set_diffuse_roughness_map(texture(22));
        m.set_retroreflectivity_map(texture(23));
        assert_eq!(m.diffuse_roughness(), 0.3);
        assert_eq!(m.retroreflectivity(), 0.7);
        assert_eq!(m.diffuse_roughness_map().unwrap().index(), 22);
        assert_eq!(m.retroreflectivity_map().unwrap().index(), 23);
    }

    #[test]
    fn physical_dispersion_and_ior() {
        let mut m = MeshPhysicalMaterial::default();
        assert_eq!(m.dispersion(), 0.0);
        assert_eq!(m.ior(), 1.5);
        m.set_dispersion(0.25);
        m.set_ior(1.33);
        assert_eq!(m.dispersion(), 0.25);
        assert_eq!(m.ior(), 1.33);
    }

    #[test]
    fn physical_user_data() {
        let mut m = MeshPhysicalMaterial::default();
        assert!(m.user_data().is_object());
        let data = serde_json::json!({ "kind": "glass" });
        m.set_user_data(data.clone());
        assert_eq!(m.user_data(), &data);
        assert_eq!(Material::user_data(&m), &data);
    }

    #[test]
    fn physical_alpha_test_version_bump() {
        let mut m = MeshPhysicalMaterial::default();
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);
        m.set_alpha_test(0.0);
        assert_eq!(m.version(), 2);
    }

    #[test]
    fn physical_standard_texture_slots() {
        let m = MeshPhysicalMaterial::default();
        assert!(m.map().is_none());
        assert!(m.light_map().is_none());
        assert!(m.ao_map().is_none());
        assert!(m.emissive_map().is_none());
        assert!(m.bump_map().is_none());
        assert!(m.normal_map().is_none());
        assert!(m.displacement_map().is_none());
        assert!(m.roughness_map().is_none());
        assert!(m.metalness_map().is_none());
        assert!(m.alpha_map().is_none());
        assert!(m.env_map().is_none());
    }

    #[test]
    fn physical_to_standard_parameters() {
        let mut m = MeshPhysicalMaterial::default();
        m.set_roughness(0.35);
        m.set_metalness(0.65);
        m.set_clearcoat(0.9);
        let standard = m.to_standard_parameters();
        assert_eq!(standard.roughness, 0.35);
        assert_eq!(standard.metalness, 0.65);
    }

    #[test]
    fn physical_uuid_is_fresh() {
        let a = MeshPhysicalMaterial::default();
        let b = MeshPhysicalMaterial::default();
        assert!(!a.uuid().is_nil());
        assert_ne!(a.uuid(), b.uuid());
        assert_eq!(a.name, "");
        assert_eq!(a.version, 0);
    }
}
