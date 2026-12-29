//! `OBJLoader` and `MTLLoader` — 1:1 Rust ports of Three.js r188's
//! `examples/jsm/loaders/OBJLoader.js` and `examples/jsm/loaders/MTLLoader.js`.
//!
//! # Behaviour
//!
//! * `v` / `vt` / `vn` / `f` / `l` / `p` / `o` / `g` / `usemtl` / `mtllib` /
//!   `usemap` / `s` records are supported.
//! * Negative indices are resolved relative to the end of the current list
//!   (`index + len / 3` for vertices and normals, `index + len / 2` for UVs).
//! * n-gons are triangulated as a fan from the first vertex.
//! * Faces without normals get a computed face normal `(C - B) × (A - B)`,
//!   normalized; faces without UVs get `(0, 0)` placeholders.
//! * `usemtl` starts a new material group; `s off` / `s 0` disable smooth
//!   shading (which maps to `flat_shading = true`).
//!
//! # Differences from upstream
//!
//! * The upstream `parse` returns a `THREE.Group`. This port returns an
//!   [`ObjDocument`] of plain data plus an [`ObjDocument::to_scene`] builder.
//! * Malformed numeric data returns [`ObjError::Parse`] instead of producing
//!   `NaN` indices.
//! * MTL texture maps (`map_kd`, ...) are parsed (including `-bm`, `-mm`, `-s`
//!   and `-o` parameters) but not loaded: `TextureLoader` is not part of this
//!   module. Use [`MaterialCreator::get_texture_params`] to inspect them.
//! * `LineSegments` / `Points` are represented as meshes with
//!   [`LineBasicMaterial`] / [`PointsMaterial`].
//! * [`MaterialCreator::create`] does not cache materials (upstream
//!   `MaterialCreator` memoizes by name); every call returns a fresh
//!   [`MeshPhongMaterial`] with a fresh UUID.
//! * [`MaterialCreator::get_index`] searches the parsed definitions directly
//!   (upstream `getIndex` only works after `getAsArray` populated its internal
//!   name lookup).
//!
//! # Errors
//!
//! [`ObjError`] is returned for I/O, UTF-8 and parse failures.

#![allow(clippy::cast_lossless, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_possible_truncation, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_precision_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::cast_sign_loss, reason = "1:1 JS numeric port")]
#![allow(clippy::default_trait_access, reason = "JS parity")]
#![allow(clippy::excessive_precision, reason = "1:1 JS numeric port")]
#![allow(clippy::float_cmp, reason = "1:1 JS numeric port")]
#![allow(clippy::float_cmp_const, reason = "1:1 JS numeric port")]
#![allow(clippy::imprecise_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::items_after_statements, reason = "JS parity")]
#![allow(clippy::manual_midpoint, reason = "JS parity: (min + max) * 0.5")]
#![allow(clippy::missing_const_for_fn, reason = "JS parity")]
#![allow(clippy::module_name_repetitions, reason = "Three.js-shaped names")]
#![allow(clippy::multiple_inherent_impl, reason = "JS parity")]
#![allow(clippy::op_ref, reason = "JS parity")]
#![allow(clippy::similar_names, reason = "ia/ib/ic mirror the JS locals")]
#![allow(clippy::suboptimal_flops, reason = "1:1 JS numeric port")]
#![allow(clippy::trivially_copy_pass_by_ref, reason = "JS parity")]
#![allow(clippy::too_many_lines, reason = "1:1 port of long JS functions")]
#![allow(clippy::type_complexity, reason = "1:1 JS data model")]
#![allow(clippy::unreadable_literal, reason = "1:1 JS numeric port")]

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;

use thiserror::Error;
use three_core::{MaterialHandle, Scene, World};

use crate::loader::Loader;
use three_geometries::{Attribute, BufferGeometry};
use three_materials::{
    LineBasicMaterial, Material, MeshPhongMaterial, MeshPhongMaterialParameters, PointsMaterial,
    PointsMaterialParameters, Side, Wrapping,
};
use three_math::{Color, ColorManagement, ColorSpace, Vector2};

/// Errors produced by the OBJ and MTL loaders.
#[derive(Debug, Error)]
pub enum ObjError {
    /// An I/O error while reading a file.
    #[error("OBJ/MTL I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The input is not valid UTF-8.
    #[error("OBJ/MTL input is not valid UTF-8: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    /// A syntax or semantic error in the file.
    #[error("OBJ/MTL parse error: {0}")]
    Parse(String),
    /// A feature required by the file is not supported.
    #[error("OBJ/MTL unsupported feature: {0}")]
    Unsupported(String),
}

/// A loader for the Wavefront OBJ format.
///
/// 1:1 Rust port of `examples/jsm/loaders/OBJLoader.js`.
///
/// ```
/// use three_loaders::ObjLoader;
///
/// let loader = ObjLoader::new();
/// let document = loader.parse(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
/// assert_eq!(document.objects.len(), 1);
/// ```
#[derive(Clone, Debug, Default)]
pub struct ObjLoader {
    /// Optional material creator (upstream `materials`).
    pub materials: Option<MaterialCreator>,
}

impl ObjLoader {
    /// Creates a new OBJ loader with no material creator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the material creator used to build materials from `usemtl` names.
    ///
    /// Mirrors upstream `OBJLoader.setMaterials`.
    #[must_use]
    pub fn set_materials(&mut self, materials: MaterialCreator) -> &mut Self {
        self.materials = Some(materials);
        self
    }

    /// Parses OBJ `data` into an [`ObjDocument`].
    ///
    /// # Errors
    ///
    /// Returns [`ObjError::Utf8`] when the input is not valid UTF-8 and
    /// [`ObjError::Parse`] for malformed numeric data or out-of-range indices.
    pub fn parse(&self, data: &[u8]) -> Result<ObjDocument, ObjError> {
        let text = String::from_utf8(data.to_vec())?;
        let state = ParserState::parse(&text)?;
        Ok(state.into_document(self.materials.as_ref()))
    }

    /// Loads and parses an OBJ file from `url`.
    ///
    /// # Errors
    ///
    /// Returns [`ObjError::Io`] when the file cannot be read, plus every error
    /// from [`ObjLoader::parse`].
    pub fn load(&self, url: &str) -> Result<ObjDocument, ObjError> {
        let data = crate::loader::read_url_bytes(url)?;
        self.parse(&data)
    }

    /// Asynchronously loads and parses an OBJ file from `url`.
    ///
    /// # Errors
    ///
    /// Same as [`ObjLoader::load`].
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<ObjDocument, ObjError>> {
        std::future::ready(self.load(url))
    }
}

impl Loader<ObjDocument> for ObjLoader {
    /// The error type returned by every method.
    type Error = ObjError;

    /// Constructs a new OBJ loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an OBJ file from `url`.
    fn load(&self, url: &str) -> Result<ObjDocument, Self::Error> {
        ObjLoader::load(self, url)
    }

    /// Asynchronously loads and parses an OBJ file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<ObjDocument, Self::Error>> {
        ObjLoader::load_async(self, url)
    }

    /// Parses OBJ `data` into an [`ObjDocument`].
    fn parse(&self, data: &[u8]) -> Result<ObjDocument, Self::Error> {
        ObjLoader::parse(self, data)
    }
}

/// A parsed OBJ document.
///
/// The upstream `parse` returns a `THREE.Group`; this port keeps the parsed
/// data as plain values so it can be inspected without a scene graph. Use
/// [`ObjDocument::to_scene`] to build a [`Scene`].
#[derive(Clone, Debug, Default)]
pub struct ObjDocument {
    /// `mtllib` references in file order (upstream `container.materialLibraries`).
    pub material_libraries: Vec<String>,
    /// The parsed objects, in file order.
    pub objects: Vec<ObjObject>,
}

impl ObjDocument {
    /// Builds a [`Scene`] from the parsed objects.
    ///
    /// Each object becomes one mesh. Objects with more than one material group
    /// become one mesh per group, all sharing the same geometry and using
    /// [`three_core::Mesh::draw_range`] to select the group.
    #[must_use]
    pub fn to_scene(&self) -> Scene {
        let mut scene = Scene::new();
        for object in &self.objects {
            let geometry = scene.world.insert_geometry(object.geometry.clone());
            if object.materials.len() <= 1 {
                let material = if let Some(first) = object.materials.first() {
                    first.kind.insert_into(&mut scene.world)
                } else {
                    scene.world.insert_material(MeshPhongMaterial::default())
                };
                let mesh = scene.create_mesh(geometry, material);
                scene.object_mut(mesh.into()).name.clone_from(&object.name);
                scene.add(mesh);
            } else {
                for material in &object.materials {
                    let material_handle = material.kind.insert_into(&mut scene.world);
                    let mesh = scene.create_mesh(geometry, material_handle);
                    scene.mesh_mut(mesh).draw_range = (material.group_start, material.group_count);
                    scene.object_mut(mesh.into()).name.clone_from(&object.name);
                    scene.add(mesh);
                }
            }
        }
        scene
    }
}

/// A single `o`/`g` object from an OBJ file.
#[derive(Clone, Debug)]
pub struct ObjObject {
    /// The object/group name.
    pub name: String,
    /// The primitive kind.
    pub primitive: ObjPrimitive,
    /// The non-indexed geometry.
    pub geometry: BufferGeometry,
    /// The material slots, in `usemtl` order.
    pub materials: Vec<ObjMaterial>,
}

/// The primitive kind of an [`ObjObject`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjPrimitive {
    /// A triangle mesh (the default).
    #[default]
    Mesh,
    /// A line segment set (`l` records).
    Line,
    /// A point set (`p` records).
    Points,
}

/// A material slot of an [`ObjObject`].
#[derive(Clone, Debug)]
pub struct ObjMaterial {
    /// The `usemtl` name (empty for the implicit default material).
    pub name: String,
    /// The `mtllib` that was active when this material was declared.
    pub mtllib: String,
    /// Whether smooth shading was enabled when this material was declared.
    pub smooth: bool,
    /// First vertex of the draw group.
    pub group_start: u32,
    /// Number of vertices in the draw group.
    pub group_count: u32,
    /// The concrete material.
    pub kind: ObjMaterialKind,
}

/// The concrete material created for an [`ObjMaterial`].
#[derive(Clone, Debug)]
pub enum ObjMaterialKind {
    /// A triangle mesh material.
    Mesh(MeshPhongMaterial),
    /// A line material.
    Line(LineBasicMaterial),
    /// A point material.
    Points(PointsMaterial),
}

impl ObjMaterialKind {
    /// Returns the material as a trait object.
    #[must_use]
    pub fn as_material(&self) -> &dyn Material {
        match self {
            Self::Mesh(material) => material,
            Self::Line(material) => material,
            Self::Points(material) => material,
        }
    }

    /// Inserts the material into `world` and returns its handle.
    pub fn insert_into(&self, world: &mut World) -> MaterialHandle {
        match self {
            Self::Mesh(material) => world.insert_material(material.clone()),
            Self::Line(material) => world.insert_material(material.clone()),
            Self::Points(material) => world.insert_material(material.clone()),
        }
    }
}

/// Options controlling MTL material conversion (upstream `MTLLoader~MaterialOptions`).
#[derive(Clone, Debug, Default)]
pub struct MaterialOptions {
    /// Which faces are rendered. Upstream defaults to `FrontSide`.
    pub side: Option<Side>,
    /// Texture wrapping mode. Upstream defaults to `RepeatWrapping`.
    pub wrap: Option<Wrapping>,
    /// Whether RGB colors should be normalized from `0-255` to `0-1`.
    pub normalize_rgb: bool,
    /// Ignore `Ka` / `Kd` / `Ks` values that are all zero.
    pub ignore_zero_rgbs: bool,
    /// Invert the `Tr` transparency property.
    pub invert_tr_property: bool,
}

/// A raw MTL value: either an RGB triple or a text property.
#[derive(Clone, Debug, PartialEq)]
pub enum MtlValue {
    /// An RGB triple (`Ka`, `Kd`, `Ks`, `Ke`).
    Color([f32; 3]),
    /// Any other property.
    Text(String),
}

/// The properties of one MTL material, in file order.
pub type MtlMaterialInfo = Vec<(String, MtlValue)>;

/// A loader for the MTL format.
///
/// 1:1 Rust port of `examples/jsm/loaders/MTLLoader.js`.
#[derive(Clone, Debug, Default)]
pub struct MtlLoader {
    /// Loader path prefix (upstream `Loader#path`).
    pub path: PathBuf,
    /// Resource path override (upstream `resourcePath`).
    pub resource_path: String,
    /// Material conversion options.
    pub material_options: MaterialOptions,
}

impl MtlLoader {
    /// Creates a new MTL loader.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the material conversion options.
    #[must_use]
    pub fn set_material_options(&mut self, options: MaterialOptions) -> &mut Self {
        self.material_options = options;
        self
    }

    /// Parses MTL `data` into a [`MaterialCreator`].
    ///
    /// `path` is the URL base used to resolve relative texture paths (upstream
    /// `MTLLoader.parse(text, path)`).
    ///
    /// # Errors
    ///
    /// Returns [`ObjError::Utf8`] when the input is not valid UTF-8.
    pub fn parse(&self, data: &[u8], path: &str) -> Result<MaterialCreator, ObjError> {
        let text = String::from_utf8(data.to_vec())?;
        let mut materials: Vec<(String, MtlMaterialInfo)> = Vec::new();
        // Upstream `materialsInfo` is a plain object: a repeated `newmtl` name
        // overwrites the previous definition in place (first position, last
        // properties). `current` is the index of the active definition.
        let mut current: Option<usize> = None;

        for raw_line in text.split('\n') {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, value) = match line.find(' ') {
                Some(pos) => (line[..pos].to_ascii_lowercase(), line[pos + 1..].trim()),
                None => (line.to_ascii_lowercase(), ""),
            };

            if key == "newmtl" {
                if let Some(index) = materials
                    .iter()
                    .position(|(name, _)| name.as_str() == value)
                {
                    materials[index].1.clear();
                    current = Some(index);
                } else {
                    materials.push((value.to_string(), Vec::new()));
                    current = Some(materials.len() - 1);
                }
            } else if let Some(index) = current {
                let properties = &mut materials[index].1;
                if matches!(key.as_str(), "ka" | "kd" | "ks" | "ke") {
                    let mut parts = value.split_whitespace();
                    let r = parse_f32(parts.next().unwrap_or(""));
                    let g = parse_f32(parts.next().unwrap_or(""));
                    let b = parse_f32(parts.next().unwrap_or(""));
                    properties.push((key, MtlValue::Color([r, g, b])));
                } else {
                    properties.push((key, MtlValue::Text(value.to_string())));
                }
            }
        }

        let base_url = if self.resource_path.is_empty() {
            path
        } else {
            &self.resource_path
        };
        Ok(MaterialCreator::new(
            base_url,
            self.material_options.clone(),
            materials,
        ))
    }

    /// Loads and parses an MTL file from `url`.
    ///
    /// # Errors
    ///
    /// Returns [`ObjError::Io`] when the file cannot be read, plus every error
    /// from [`MtlLoader::parse`].
    pub fn load(&self, url: &str) -> Result<MaterialCreator, ObjError> {
        let data = crate::loader::read_url_bytes(url)?;
        // Upstream `MTLLoader.load`: `this.path` when set, otherwise
        // `LoaderUtils.extractUrlBase(url)`.
        let path = if self.path.as_os_str().is_empty() {
            extract_url_base(url)
        } else {
            self.path.to_string_lossy().into_owned()
        };
        self.parse(&data, &path)
    }

    /// Asynchronously loads and parses an MTL file from `url`.
    ///
    /// # Errors
    ///
    /// Same as [`MtlLoader::load`].
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<MaterialCreator, ObjError>> {
        std::future::ready(self.load(url))
    }
}

impl Loader<MaterialCreator> for MtlLoader {
    /// The error type returned by every method.
    type Error = ObjError;

    /// Constructs a new MTL loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an MTL file from `url`.
    fn load(&self, url: &str) -> Result<MaterialCreator, Self::Error> {
        MtlLoader::load(self, url)
    }

    /// Asynchronously loads and parses an MTL file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<MaterialCreator, Self::Error>> {
        MtlLoader::load_async(self, url)
    }

    /// Parses MTL `data` with an empty base path.
    fn parse(&self, data: &[u8]) -> Result<MaterialCreator, Self::Error> {
        MtlLoader::parse(self, data, "")
    }
}

/// Texture parameters parsed from an MTL texture property (upstream `texParams`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureParams {
    /// Texture repeat scale (`-s`).
    pub scale: Vector2,
    /// Texture offset (`-o`).
    pub offset: Vector2,
    /// The texture URL, after removing the option flags.
    pub url: String,
}

/// Creates materials from parsed MTL definitions (upstream `MaterialCreator`).
#[derive(Clone, Debug)]
pub struct MaterialCreator {
    /// Base URL used to resolve relative texture paths.
    pub base_url: String,
    /// Material conversion options.
    pub options: MaterialOptions,
    /// Material definitions in file order (upstream `materialsInfo`).
    pub materials: Vec<(String, MtlMaterialInfo)>,
    /// Which faces are rendered (upstream `side`).
    pub side: Side,
    /// Texture wrapping mode (upstream `wrap`).
    pub wrap: Wrapping,
}

impl MaterialCreator {
    /// Creates a material creator.
    #[must_use]
    pub fn new(
        base_url: &str,
        options: MaterialOptions,
        materials: Vec<(String, MtlMaterialInfo)>,
    ) -> Self {
        let side = options.side.unwrap_or(Side::Front);
        let wrap = options.wrap.unwrap_or(Wrapping::Repeat);
        Self {
            base_url: base_url.to_string(),
            options,
            materials,
            side,
            wrap,
        }
    }

    /// Returns the index of the material named `material_name`, if present.
    #[must_use]
    pub fn get_index(&self, material_name: &str) -> Option<usize> {
        self.materials
            .iter()
            .position(|(name, _)| name == material_name)
    }

    /// Creates every material in file order.
    #[must_use]
    pub fn get_as_array(&self) -> Vec<MeshPhongMaterial> {
        self.materials
            .iter()
            .map(|(name, _)| self.create_material(name))
            .collect()
    }

    /// Creates (or recreates) the material named `material_name`.
    ///
    /// Unlike upstream, the result is not cached: every call returns a fresh
    /// [`MeshPhongMaterial`] with a fresh UUID.
    #[must_use]
    pub fn create(&self, material_name: &str) -> MeshPhongMaterial {
        self.create_material(material_name)
    }

    /// Parses the texture-option prefix of an MTL texture property.
    ///
    /// Handles `-bm` (bump scale), `-mm` (displacement bias/scale), `-s`
    /// (scale) and `-o` (offset), removing the consumed tokens from the URL.
    #[must_use]
    pub fn get_texture_params(
        value: &str,
        mat_params: &mut MeshPhongMaterialParameters,
    ) -> TextureParams {
        let mut tex_params = TextureParams {
            scale: Vector2::new(1.0, 1.0),
            offset: Vector2::new(0.0, 0.0),
            url: String::new(),
        };
        let mut items: Vec<&str> = value.split_whitespace().collect();

        if let Some(pos) = items.iter().position(|item| *item == "-bm") {
            // `parseFloat(undefined)` is `NaN`, so a missing operand yields NaN.
            mat_params.bump_scale = parse_f32(items.get(pos + 1).copied().unwrap_or(""));
            let end = (pos + 2).min(items.len());
            items.drain(pos..end);
        }
        if let Some(pos) = items.iter().position(|item| *item == "-mm") {
            mat_params.displacement_bias = parse_f32(items.get(pos + 1).copied().unwrap_or(""));
            mat_params.displacement_scale = parse_f32(items.get(pos + 2).copied().unwrap_or(""));
            let end = (pos + 3).min(items.len());
            items.drain(pos..end);
        }
        if let Some(pos) = items.iter().position(|item| *item == "-s") {
            tex_params.scale.x = parse_f32(items.get(pos + 1).copied().unwrap_or(""));
            tex_params.scale.y = parse_f32(items.get(pos + 2).copied().unwrap_or(""));
            let end = (pos + 4).min(items.len());
            items.drain(pos..end);
        }
        if let Some(pos) = items.iter().position(|item| *item == "-o") {
            tex_params.offset.x = parse_f32(items.get(pos + 1).copied().unwrap_or(""));
            tex_params.offset.y = parse_f32(items.get(pos + 2).copied().unwrap_or(""));
            let end = (pos + 4).min(items.len());
            items.drain(pos..end);
        }

        tex_params.url = items.join(" ").trim().to_string();
        tex_params
    }

    /// Builds the material named `material_name` from the parsed definitions.
    fn create_material(&self, material_name: &str) -> MeshPhongMaterial {
        let mut params = MeshPhongMaterialParameters {
            side: self.side,
            ..Default::default()
        };
        // Upstream `setMapForType` keeps the first encountered texture of each
        // type; later duplicates are ignored, including their parameter side
        // effects. Textures are not loaded here, but the `-bm` / `-mm` / `-s`
        // / `-o` parameters still mutate `params`, so the "first wins" rule is
        // reproduced with a bitmask.
        let mut seen_maps: u8 = 0;

        if let Some((_, info)) = self
            .materials
            .iter()
            .find(|(name, _)| name.as_str() == material_name)
        {
            for (property, value) in info {
                let lower = property.to_ascii_lowercase();
                // Upstream `createMaterial_` skips empty property values
                // (`if ( value === '' ) continue;`).
                if let MtlValue::Text(text) = value
                    && text.is_empty()
                {
                    continue;
                }
                match lower.as_str() {
                    "kd" | "ka" | "ks" => {
                        let MtlValue::Color(rgb) = value else {
                            continue;
                        };
                        let mut rgb = *rgb;
                        if self.options.normalize_rgb {
                            rgb = [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0];
                        }
                        if self.options.ignore_zero_rgbs && rgb == [0.0, 0.0, 0.0] {
                            continue;
                        }
                        let color = srgb_to_working(rgb);
                        match lower.as_str() {
                            "kd" => params.color = color,
                            "ks" => params.specular = color,
                            // `ka` is normalized by upstream `convert` but
                            // `MeshPhongMaterial` has no ambient property.
                            _ => {}
                        }
                    }
                    "ke" => {
                        // Upstream `convert` only normalizes Ka/Kd/Ks; `Ke` is
                        // used verbatim (still converted sRGB -> working).
                        let MtlValue::Color(rgb) = value else {
                            continue;
                        };
                        params.emissive = srgb_to_working(*rgb);
                    }
                    "map_kd" | "map_ks" | "map_ke" | "norm" | "map_bump" | "bump" | "disp"
                    | "map_d" => {
                        if let MtlValue::Text(text) = value {
                            let bit = match lower.as_str() {
                                "map_kd" => 1,
                                "map_ks" => 2,
                                "map_ke" => 4,
                                "norm" => 8,
                                "map_bump" | "bump" => 16,
                                "disp" => 32,
                                "map_d" => 64,
                                _ => 0,
                            };
                            if (seen_maps & bit) == 0 {
                                seen_maps |= bit;
                                // Texture files are not loaded by this module;
                                // the parsed parameters are still applied.
                                let _texture = Self::get_texture_params(text, &mut params);
                            }
                            // Upstream sets `transparent = true` for `map_d`
                            // regardless of whether the texture was already seen.
                            if lower == "map_d" {
                                params.transparent = true;
                            }
                        }
                    }
                    "ns" => {
                        if let MtlValue::Text(text) = value {
                            params.shininess = parse_f32(text);
                        }
                    }
                    "d" => {
                        if let MtlValue::Text(text) = value {
                            let opacity = parse_f32(text);
                            if opacity < 1.0 {
                                params.opacity = opacity;
                                params.transparent = true;
                            }
                        }
                    }
                    "tr" => {
                        if let MtlValue::Text(text) = value {
                            let mut transparency = parse_f32(text);
                            if self.options.invert_tr_property {
                                transparency = 1.0 - transparency;
                            }
                            if transparency > 0.0 {
                                params.opacity = 1.0 - transparency;
                                params.transparent = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut material = MeshPhongMaterial::new(params);
        material.name = material_name.to_string();
        material
    }
}

/// Converts an sRGB RGB triple into the working color space.
fn srgb_to_working(rgb: [f32; 3]) -> Color {
    let mut color = Color::new();
    // `set_rgb` stores the components in the working space without conversion;
    // the explicit `color_space_to_working` call performs the single sRGB ->
    // working conversion (upstream `new Color().fromArray(value)` +
    // `ColorManagement.colorSpaceToWorking`).
    color.set_rgb(rgb[0], rgb[1], rgb[2]);
    ColorManagement::color_space_to_working(&mut color, ColorSpace::Srgb);
    color
}

/// Copies the base [`Material`] state from a [`MeshPhongMaterial`] into another
/// material parameter struct.
macro_rules! copy_material_base {
    ($src:expr, $dst:expr) => {{
        let src = &$src.parameters;
        let dst = &mut $dst.parameters;
        dst.transparent = src.transparent;
        dst.opacity = src.opacity;
        dst.side = src.side;
        dst.blending = src.blending;
        dst.blend_src = src.blend_src;
        dst.blend_dst = src.blend_dst;
        dst.blend_equation = src.blend_equation;
        dst.blend_src_alpha = src.blend_src_alpha;
        dst.blend_dst_alpha = src.blend_dst_alpha;
        dst.blend_equation_alpha = src.blend_equation_alpha;
        dst.blend_color = src.blend_color;
        dst.blend_alpha = src.blend_alpha;
        dst.depth_func = src.depth_func;
        dst.depth_test = src.depth_test;
        dst.depth_write = src.depth_write;
        dst.stencil_write_mask = src.stencil_write_mask;
        dst.stencil_func = src.stencil_func;
        dst.stencil_ref = src.stencil_ref;
        dst.stencil_func_mask = src.stencil_func_mask;
        dst.stencil_fail = src.stencil_fail;
        dst.stencil_z_fail = src.stencil_z_fail;
        dst.stencil_z_pass = src.stencil_z_pass;
        dst.stencil_write = src.stencil_write;
        dst.clipping_planes = src.clipping_planes.clone();
        dst.clip_intersection = src.clip_intersection;
        dst.clip_shadows = src.clip_shadows;
        dst.shadow_side = src.shadow_side;
        dst.color_write = src.color_write;
        dst.precision = src.precision;
        dst.polygon_offset = src.polygon_offset;
        dst.polygon_offset_factor = src.polygon_offset_factor;
        dst.polygon_offset_units = src.polygon_offset_units;
        dst.dithering = src.dithering;
        dst.alpha_hash = src.alpha_hash;
        dst.alpha_test = src.alpha_test;
        dst.alpha_to_coverage = src.alpha_to_coverage;
        dst.premultiplied_alpha = src.premultiplied_alpha;
        dst.force_single_pass = src.force_single_pass;
        dst.allow_override = src.allow_override;
        dst.visible = src.visible;
        dst.tone_mapped = src.tone_mapped;
        dst.user_data = src.user_data.clone();
        dst.wireframe = src.wireframe;
        dst.wireframe_line_width = src.wireframe_line_width;
        dst.wireframe_line_cap = src.wireframe_line_cap.clone();
        dst.wireframe_line_join = src.wireframe_line_join.clone();
        dst.vertex_colors = src.vertex_colors;
        dst.flat_shading = src.flat_shading;
        dst.fog = src.fog;
    }};
}

/// A parsed face vertex (`v`, `vt`, `vn` parts of an `f` record).
#[derive(Clone, Debug, Default)]
struct FaceVertex {
    vertex: Option<String>,
    uv: Option<String>,
    normal: Option<String>,
}

/// Parses one `f` token into its `v` / `vt` / `vn` parts.
fn parse_face_vertex(token: &str) -> FaceVertex {
    let parts: Vec<&str> = token.split('/').collect();
    FaceVertex {
        vertex: parts.first().map(|part| (*part).to_string()),
        uv: parts.get(1).map(|part| (*part).to_string()),
        normal: parts.get(2).map(|part| (*part).to_string()),
    }
}

/// The primitive kind and raw arrays of one object being parsed.
#[derive(Clone, Debug, Default)]
struct ObjGeometryState {
    vertices: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    uvs: Vec<f32>,
    has_uv_indices: bool,
    primitive: ObjPrimitive,
}

impl ObjGeometryState {
    /// Converts the raw arrays into a [`BufferGeometry`].
    fn into_buffer_geometry(self) -> BufferGeometry {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::f32(self.vertices, 3));
        if !self.normals.is_empty() {
            geometry.set_attribute("normal", Attribute::f32(self.normals, 3));
        }
        if !self.colors.is_empty() {
            geometry.set_attribute("color", Attribute::f32(self.colors, 3));
        }
        if self.has_uv_indices {
            geometry.set_attribute("uv", Attribute::f32(self.uvs, 2));
        }
        geometry
    }
}

/// One material slot while parsing.
#[derive(Clone, Debug)]
struct ObjMaterialState {
    index: usize,
    name: String,
    mtllib: String,
    smooth: bool,
    group_start: u32,
    group_end: i64,
    group_count: i64,
    inherited: bool,
}

/// One `o`/`g` object while parsing.
#[derive(Clone, Debug)]
struct ObjObjectState {
    name: String,
    from_declaration: bool,
    geometry: ObjGeometryState,
    materials: Vec<ObjMaterialState>,
    smooth: bool,
}

impl Default for ObjObjectState {
    fn default() -> Self {
        Self::new("", false)
    }
}

impl ObjObjectState {
    /// Creates a new object state.
    fn new(name: &str, from_declaration: bool) -> Self {
        Self {
            name: name.to_string(),
            from_declaration,
            geometry: ObjGeometryState::default(),
            materials: Vec::new(),
            smooth: true,
        }
    }

    /// Returns the last material slot, if any.
    fn current_material(&self) -> Option<&ObjMaterialState> {
        self.materials.last()
    }

    /// Starts a new material slot (upstream `startMaterial`).
    fn start_material(&mut self, name: &str, libraries: &[String]) -> &mut ObjMaterialState {
        let previous = self.finalize(false);
        if let Some(previous) = &previous
            && (previous.inherited || previous.group_count <= 0)
            && previous.index < self.materials.len()
        {
            self.materials.remove(previous.index);
        }

        let index = self.materials.len();
        let mtllib = libraries.last().cloned().unwrap_or_default();
        let smooth = previous
            .as_ref()
            .map_or(self.smooth, |material| material.smooth);
        let group_start = previous
            .as_ref()
            .map_or(0, |material| material.group_end.max(0) as u32);

        self.materials.push(ObjMaterialState {
            index,
            name: name.to_string(),
            mtllib,
            smooth,
            group_start,
            group_end: -1,
            group_count: -1,
            inherited: false,
        });
        self.materials
            .last_mut()
            .expect("ObjObjectState::start_material: material was just pushed")
    }

    /// Finalizes the current material slot (upstream `_finalize`).
    fn finalize(&mut self, end: bool) -> Option<ObjMaterialState> {
        let needs_finalize = self
            .current_material()
            .is_some_and(|material| material.group_end == -1);
        if needs_finalize {
            let group_end = (self.geometry.vertices.len() / 3) as i64;
            if let Some(material) = self.materials.last_mut() {
                material.group_end = group_end;
                material.group_count = group_end - material.group_start as i64;
                material.inherited = false;
            }
        }

        // Upstream returns a reference to the (already updated) material, so
        // the clone must be taken after the group fields are finalized.
        let last_multi_material = self.current_material().cloned();

        if end && self.materials.len() > 1 {
            let mut mi = self.materials.len();
            while mi > 0 {
                mi -= 1;
                if self.materials[mi].group_count <= 0 {
                    self.materials.remove(mi);
                }
            }
        }

        if end && self.materials.is_empty() {
            self.materials.push(ObjMaterialState {
                index: 0,
                name: String::new(),
                mtllib: String::new(),
                smooth: self.smooth,
                group_start: 0,
                group_end: -1,
                group_count: -1,
                inherited: false,
            });
        }

        last_multi_material
    }
}

/// The OBJ parser state (upstream `ParserState`).
#[derive(Clone, Debug, Default)]
struct ParserState {
    objects: Vec<ObjObjectState>,
    object: ObjObjectState,
    vertices: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<Option<f32>>,
    uvs: Vec<f32>,
    material_libraries: Vec<String>,
    material_cache: HashMap<String, ObjMaterialKind>,
}

impl ParserState {
    /// Creates the initial parser state with one implicit object.
    fn new() -> Self {
        let mut state = Self {
            object: ObjObjectState::new("", false),
            ..Default::default()
        };
        let _ = &mut state.object;
        state
    }

    /// Parses the whole OBJ text.
    fn parse(text: &str) -> Result<Self, ObjError> {
        let mut state = Self::new();
        let text = if text.contains("\r\n") {
            text.replace("\r\n", "\n")
        } else {
            text.to_string()
        };
        let text = if text.contains("\\\n") {
            text.replace("\\\n", "")
        } else {
            text
        };

        for raw_line in text.split('\n') {
            let line = raw_line.trim_start();
            if line.is_empty() {
                continue;
            }
            let first = line.as_bytes()[0];

            if first == b'#' {
                continue;
            }

            if first == b'v' {
                let data: Vec<&str> = line.split_whitespace().collect();
                match data.first().copied() {
                    Some("v") => {
                        let x = parse_f32(data.get(1).copied().unwrap_or(""));
                        let y = parse_f32(data.get(2).copied().unwrap_or(""));
                        let z = parse_f32(data.get(3).copied().unwrap_or(""));
                        state.vertices.push(x);
                        state.vertices.push(y);
                        state.vertices.push(z);
                        if data.len() >= 7 {
                            let r = parse_f32(data[4]);
                            let g = parse_f32(data[5]);
                            let b = parse_f32(data[6]);
                            let mut color = Color::new();
                            color.set_rgb_in(r, g, b, ColorSpace::Srgb);
                            state.colors.push(Some(color.r));
                            state.colors.push(Some(color.g));
                            state.colors.push(Some(color.b));
                        } else {
                            state.colors.push(None);
                            state.colors.push(None);
                            state.colors.push(None);
                        }
                    }
                    Some("vn") => {
                        let x = parse_f32(data.get(1).copied().unwrap_or(""));
                        let y = parse_f32(data.get(2).copied().unwrap_or(""));
                        let z = parse_f32(data.get(3).copied().unwrap_or(""));
                        state.normals.push(x);
                        state.normals.push(y);
                        state.normals.push(z);
                    }
                    Some("vt") => {
                        let u = parse_f32(data.get(1).copied().unwrap_or(""));
                        let v = parse_f32(data.get(2).copied().unwrap_or(""));
                        state.uvs.push(u);
                        state.uvs.push(v);
                    }
                    _ => {}
                }
            } else if first == b'f' {
                let line_data = line[1..].trim();
                let vertex_data: Vec<&str> = line_data.split_whitespace().collect();
                let face_vertices: Vec<FaceVertex> = vertex_data
                    .iter()
                    .filter(|vertex| !vertex.is_empty())
                    .map(|vertex| parse_face_vertex(vertex))
                    .collect();

                if !face_vertices.is_empty() {
                    let first_vertex = &face_vertices[0];
                    let last = face_vertices.len().saturating_sub(1);
                    for j in 1..last {
                        let second = &face_vertices[j];
                        let third = &face_vertices[j + 1];
                        state.add_face(first_vertex, second, third)?;
                    }
                }
            } else if first == b'l' {
                let line_data = line[1..].trim();
                let line_parts: Vec<&str> = line_data.split_whitespace().collect();
                let mut line_vertices: Vec<String> = Vec::new();
                let mut line_uvs: Vec<String> = Vec::new();

                if line_data.contains('/') {
                    for part in &line_parts {
                        let parts: Vec<&str> = part.split('/').collect();
                        if let Some(vertex) = parts.first()
                            && !vertex.is_empty()
                        {
                            line_vertices.push((*vertex).to_string());
                        }
                        if let Some(uv) = parts.get(1)
                            && !uv.is_empty()
                        {
                            line_uvs.push((*uv).to_string());
                        }
                    }
                } else {
                    line_vertices = line_parts.iter().map(|part| (*part).to_string()).collect();
                }
                state.add_line_geometry(&line_vertices, &line_uvs)?;
            } else if first == b'p' {
                let line_data = line[1..].trim();
                let point_data: Vec<String> =
                    line_data.split_whitespace().map(str::to_string).collect();
                state.add_point_geometry(&point_data)?;
            } else if first == b'o' || first == b'g' {
                let name = line[1..].trim();
                state.start_object(name, true);
            } else if let Some(name) = line.strip_prefix("usemtl ") {
                let name = name.trim();
                let libraries = std::mem::take(&mut state.material_libraries);
                state.object.start_material(name, &libraries);
                state.material_libraries = libraries;
            } else if let Some(name) = line.strip_prefix("mtllib ") {
                let name = name.trim();
                state.material_libraries.push(name.to_string());
            } else if line.starts_with("usemap ") {
                log::warn!(
                    "THREE.OBJLoader: Rendering identifier \"usemap\" not supported. \
                     Textures must be defined in MTL files."
                );
            } else if first == b's' {
                let parts: Vec<&str> = line.split(' ').collect();
                if parts.len() > 1 {
                    let value = parts[1].trim().to_ascii_lowercase();
                    state.object.smooth = value != "0" && value != "off";
                } else {
                    state.object.smooth = true;
                }
                let smooth = state.object.smooth;
                if let Some(material) = state.object.materials.last_mut() {
                    material.smooth = smooth;
                }
            } else if line == "\0" {
                // Handle null terminated files without exception.
            } else {
                log::warn!("THREE.OBJLoader: Unexpected line: \"{line}\"");
            }
        }

        state.finalize();
        Ok(state)
    }

    /// Starts a new object (upstream `startObject`).
    fn start_object(&mut self, name: &str, from_declaration: bool) {
        if !self.object.from_declaration {
            self.object.name = name.to_string();
            self.object.from_declaration = from_declaration;
            return;
        }

        let previous_material = self.object.current_material().cloned();
        self.object.finalize(true);

        let mut new_object = ObjObjectState::new(name, from_declaration);
        if let Some(previous) = previous_material
            && !previous.name.is_empty()
        {
            let mut declared = previous;
            declared.index = 0;
            declared.group_start = 0;
            declared.group_end = -1;
            declared.group_count = -1;
            declared.inherited = true;
            new_object.materials.push(declared);
        }

        self.objects
            .push(std::mem::replace(&mut self.object, new_object));
    }

    /// Finalizes the current object (upstream `finalize`).
    fn finalize(&mut self) {
        self.object.finalize(true);
        self.objects.push(std::mem::replace(
            &mut self.object,
            ObjObjectState::new("", false),
        ));
    }

    /// Resolves a vertex index to a component offset (upstream `parseVertexIndex`).
    fn parse_vertex_index(value: &str, len: usize) -> Result<usize, ObjError> {
        let index = parse_int_prefix(value);
        if index.is_nan() {
            return Err(ObjError::Parse(format!("invalid vertex index '{value}'")));
        }
        let index = index as i64;
        let resolved: i128 = if index >= 0 {
            i128::from(index) - 1
        } else {
            i128::from(index) + (len as i128) / 3
        };
        let component = resolved * 3;
        if component < 0 || component + 2 >= len as i128 {
            return Err(ObjError::Parse(format!(
                "vertex index {index} out of range (length {len})"
            )));
        }
        Ok(component as usize)
    }

    /// Resolves a normal index to a component offset (upstream `parseNormalIndex`).
    fn parse_normal_index(value: &str, len: usize) -> Result<usize, ObjError> {
        let index = parse_int_prefix(value);
        if index.is_nan() {
            return Err(ObjError::Parse(format!("invalid normal index '{value}'")));
        }
        let index = index as i64;
        let resolved: i128 = if index >= 0 {
            i128::from(index) - 1
        } else {
            i128::from(index) + (len as i128) / 3
        };
        let component = resolved * 3;
        if component < 0 || component + 2 >= len as i128 {
            return Err(ObjError::Parse(format!(
                "normal index {index} out of range (length {len})"
            )));
        }
        Ok(component as usize)
    }

    /// Resolves a UV index to a component offset (upstream `parseUVIndex`).
    fn parse_uv_index(value: &str, len: usize) -> Result<usize, ObjError> {
        let index = parse_int_prefix(value);
        if index.is_nan() {
            return Err(ObjError::Parse(format!("invalid UV index '{value}'")));
        }
        let index = index as i64;
        let resolved: i128 = if index >= 0 {
            i128::from(index) - 1
        } else {
            i128::from(index) + (len as i128) / 2
        };
        let component = resolved * 2;
        if component < 0 || component + 1 >= len as i128 {
            return Err(ObjError::Parse(format!(
                "UV index {index} out of range (length {len})"
            )));
        }
        Ok(component as usize)
    }

    /// Appends three vertices (upstream `addVertex`).
    fn add_vertex(&mut self, a: usize, b: usize, c: usize) {
        let src = &self.vertices;
        let dst = &mut self.object.geometry.vertices;
        for index in [a, b, c] {
            dst.push(src[index]);
            dst.push(src[index + 1]);
            dst.push(src[index + 2]);
        }
    }

    /// Appends one point vertex (upstream `addVertexPoint`).
    fn add_vertex_point(&mut self, a: usize) {
        let src = &self.vertices;
        let dst = &mut self.object.geometry.vertices;
        dst.push(src[a]);
        dst.push(src[a + 1]);
        dst.push(src[a + 2]);
    }

    /// Appends one line vertex (upstream `addVertexLine`).
    fn add_vertex_line(&mut self, a: usize) {
        let src = &self.vertices;
        let dst = &mut self.object.geometry.vertices;
        dst.push(src[a]);
        dst.push(src[a + 1]);
        dst.push(src[a + 2]);
    }

    /// Appends three normals (upstream `addNormal`).
    fn add_normal(&mut self, a: usize, b: usize, c: usize) {
        let src = &self.normals;
        let dst = &mut self.object.geometry.normals;
        for index in [a, b, c] {
            dst.push(src[index]);
            dst.push(src[index + 1]);
            dst.push(src[index + 2]);
        }
    }

    /// Computes and appends a face normal (upstream `addFaceNormal`).
    fn add_face_normal(&mut self, a: usize, b: usize, c: usize) {
        let src = &self.vertices;
        let ax = src[a];
        let ay = src[a + 1];
        let az = src[a + 2];
        let bx = src[b];
        let by = src[b + 1];
        let bz = src[b + 2];
        let cx = src[c];
        let cy = src[c + 1];
        let cz = src[c + 2];

        let cbx = cx - bx;
        let cby = cy - by;
        let cbz = cz - bz;
        let abx = ax - bx;
        let aby = ay - by;
        let abz = az - bz;

        let mut nx = cby * abz - cbz * aby;
        let mut ny = cbz * abx - cbx * abz;
        let mut nz = cbx * aby - cby * abx;
        let length = (nx * nx + ny * ny + nz * nz).sqrt();
        let length = if length > 0.0 { length } else { 1.0 };
        nx /= length;
        ny /= length;
        nz /= length;

        let dst = &mut self.object.geometry.normals;
        for _ in 0..3 {
            dst.push(nx);
            dst.push(ny);
            dst.push(nz);
        }
    }

    /// Appends three colors (upstream `addColor`).
    fn add_color(&mut self, a: usize, b: usize, c: usize) {
        let src = &self.colors;
        let dst = &mut self.object.geometry.colors;
        for index in [a, b, c] {
            if src.get(index).is_some_and(Option::is_some) {
                dst.push(src[index].unwrap_or(f32::NAN));
                dst.push(src[index + 1].unwrap_or(f32::NAN));
                dst.push(src[index + 2].unwrap_or(f32::NAN));
            }
        }
    }

    /// Appends one point color (upstream `addColor` with a single index).
    fn add_color_point(&mut self, a: usize) {
        let src = &self.colors;
        let dst = &mut self.object.geometry.colors;
        if src.get(a).is_some_and(Option::is_some) {
            dst.push(src[a].unwrap_or(f32::NAN));
            dst.push(src[a + 1].unwrap_or(f32::NAN));
            dst.push(src[a + 2].unwrap_or(f32::NAN));
        }
    }

    /// Appends three UVs (upstream `addUV`).
    fn add_uv(&mut self, a: usize, b: usize, c: usize) {
        let src = &self.uvs;
        let dst = &mut self.object.geometry.uvs;
        for index in [a, b, c] {
            dst.push(src[index]);
            dst.push(src[index + 1]);
        }
    }

    /// Appends three default UVs (upstream `addDefaultUV`).
    fn add_default_uv(&mut self) {
        let dst = &mut self.object.geometry.uvs;
        for _ in 0..3 {
            dst.push(0.0);
            dst.push(0.0);
        }
    }

    /// Appends one line UV (upstream `addUVLine`).
    fn add_uv_line(&mut self, a: usize) {
        let src = &self.uvs;
        let dst = &mut self.object.geometry.uvs;
        dst.push(src[a]);
        dst.push(src[a + 1]);
    }

    /// Adds one triangulated face (upstream `addFace`).
    fn add_face(
        &mut self,
        v1: &FaceVertex,
        v2: &FaceVertex,
        v3: &FaceVertex,
    ) -> Result<(), ObjError> {
        let v_len = self.vertices.len();
        let mut ia = Self::parse_vertex_index(v1.vertex.as_deref().unwrap_or(""), v_len)?;
        let mut ib = Self::parse_vertex_index(v2.vertex.as_deref().unwrap_or(""), v_len)?;
        let mut ic = Self::parse_vertex_index(v3.vertex.as_deref().unwrap_or(""), v_len)?;

        self.add_vertex(ia, ib, ic);
        self.add_color(ia, ib, ic);

        if v1
            .normal
            .as_deref()
            .is_some_and(|normal| !normal.is_empty())
        {
            let n_len = self.normals.len();
            ia = Self::parse_normal_index(v1.normal.as_deref().unwrap_or(""), n_len)?;
            ib = Self::parse_normal_index(v2.normal.as_deref().unwrap_or(""), n_len)?;
            ic = Self::parse_normal_index(v3.normal.as_deref().unwrap_or(""), n_len)?;
            self.add_normal(ia, ib, ic);
        } else {
            self.add_face_normal(ia, ib, ic);
        }

        if v1.uv.as_deref().is_some_and(|uv| !uv.is_empty()) {
            let uv_len = self.uvs.len();
            ia = Self::parse_uv_index(v1.uv.as_deref().unwrap_or(""), uv_len)?;
            ib = Self::parse_uv_index(v2.uv.as_deref().unwrap_or(""), uv_len)?;
            ic = Self::parse_uv_index(v3.uv.as_deref().unwrap_or(""), uv_len)?;
            self.add_uv(ia, ib, ic);
            self.object.geometry.has_uv_indices = true;
        } else {
            self.add_default_uv();
        }

        Ok(())
    }

    /// Adds point geometry (upstream `addPointGeometry`).
    fn add_point_geometry(&mut self, vertices: &[String]) -> Result<(), ObjError> {
        self.object.geometry.primitive = ObjPrimitive::Points;
        let v_len = self.vertices.len();
        for vertex in vertices {
            let index = Self::parse_vertex_index(vertex, v_len)?;
            self.add_vertex_point(index);
            self.add_color_point(index);
        }
        Ok(())
    }

    /// Adds line geometry (upstream `addLineGeometry`).
    fn add_line_geometry(&mut self, vertices: &[String], uvs: &[String]) -> Result<(), ObjError> {
        self.object.geometry.primitive = ObjPrimitive::Line;
        let v_len = self.vertices.len();
        let uv_len = self.uvs.len();

        for vi in 0..vertices.len().saturating_sub(1) {
            let a = Self::parse_vertex_index(&vertices[vi], v_len)?;
            let b = Self::parse_vertex_index(&vertices[vi + 1], v_len)?;
            self.add_vertex_line(a);
            self.add_vertex_line(b);
        }
        for uvi in 0..uvs.len().saturating_sub(1) {
            let a = Self::parse_uv_index(&uvs[uvi], uv_len)?;
            let b = Self::parse_uv_index(&uvs[uvi + 1], uv_len)?;
            self.add_uv_line(a);
            self.add_uv_line(b);
        }
        Ok(())
    }

    /// Converts the parser state into an [`ObjDocument`].
    fn into_document(mut self, creator: Option<&MaterialCreator>) -> ObjDocument {
        let material_libraries = std::mem::take(&mut self.material_libraries);
        let mut material_cache = std::mem::take(&mut self.material_cache);
        let has_primitives =
            !(self.objects.len() == 1 && self.objects[0].geometry.vertices.is_empty());
        let mut objects = Vec::new();

        if has_primitives {
            for object in std::mem::take(&mut self.objects) {
                if object.geometry.vertices.is_empty() {
                    continue;
                }
                let primitive = object.geometry.primitive;
                let mut geometry = object.geometry.into_buffer_geometry();
                let has_vertex_colors = geometry.has_attribute("color");
                let mut materials = Vec::new();

                for source in &object.materials {
                    let material_hash =
                        format!("{}_{}_{}", source.name, source.smooth, has_vertex_colors);
                    let kind = if let Some(creator) = creator {
                        let material = creator.create(&source.name);
                        match primitive {
                            ObjPrimitive::Line => {
                                let mut line = LineBasicMaterial::default();
                                copy_material_base!(material, line);
                                line.parameters.color = material.color();
                                // Upstream copies `Material` state and `color`
                                // only; `map` is intentionally not copied to
                                // line materials.
                                line.name.clone_from(&material.name);
                                ObjMaterialKind::Line(line)
                            }
                            ObjPrimitive::Points => {
                                let mut points = PointsMaterial::new(PointsMaterialParameters {
                                    size: 10.0,
                                    size_attenuation: false,
                                    ..Default::default()
                                });
                                copy_material_base!(material, points);
                                points.parameters.color = material.color();
                                points.parameters.map = material.map();
                                points.name.clone_from(&material.name);
                                ObjMaterialKind::Points(points)
                            }
                            ObjPrimitive::Mesh => ObjMaterialKind::Mesh(material),
                        }
                    } else if let Some(cached) = material_cache.get(&material_hash) {
                        cached.clone()
                    } else {
                        let kind = match primitive {
                            ObjPrimitive::Line => {
                                let mut material = LineBasicMaterial {
                                    name: source.name.clone(),
                                    ..Default::default()
                                };
                                material.parameters.flat_shading = !source.smooth;
                                material.parameters.vertex_colors = has_vertex_colors;
                                ObjMaterialKind::Line(material)
                            }
                            ObjPrimitive::Points => {
                                let mut material = PointsMaterial::new(PointsMaterialParameters {
                                    size: 1.0,
                                    size_attenuation: false,
                                    ..Default::default()
                                });
                                material.name.clone_from(&source.name);
                                material.parameters.flat_shading = !source.smooth;
                                material.parameters.vertex_colors = has_vertex_colors;
                                ObjMaterialKind::Points(material)
                            }
                            ObjPrimitive::Mesh => {
                                let mut material = MeshPhongMaterial {
                                    name: source.name.clone(),
                                    ..Default::default()
                                };
                                material.parameters.flat_shading = !source.smooth;
                                material.parameters.vertex_colors = has_vertex_colors;
                                ObjMaterialKind::Mesh(material)
                            }
                        };
                        material_cache.insert(material_hash, kind.clone());
                        kind
                    };

                    materials.push(ObjMaterial {
                        name: source.name.clone(),
                        mtllib: source.mtllib.clone(),
                        smooth: source.smooth,
                        group_start: source.group_start,
                        group_count: source.group_count.max(0) as u32,
                        kind,
                    });
                }

                // Upstream adds one draw group per material when the object is
                // rendered as a multi-material mesh.
                if materials.len() > 1 {
                    for (material_index, material) in materials.iter().enumerate() {
                        geometry.add_group(
                            material.group_start,
                            material.group_count,
                            material_index as u32,
                        );
                    }
                }

                objects.push(ObjObject {
                    name: object.name,
                    primitive,
                    geometry,
                    materials,
                });
            }
        } else if !self.vertices.is_empty() {
            // No o/g declaration followed by faces: interpret the data as a
            // point cloud (upstream fallback).
            let vertices = std::mem::take(&mut self.vertices);
            let colors = std::mem::take(&mut self.colors);
            let mut geometry = BufferGeometry::new();
            geometry.set_attribute("position", Attribute::f32(vertices, 3));
            let has_vertex_colors = colors.first().is_some_and(Option::is_some);
            if has_vertex_colors {
                let colors: Vec<f32> = colors.into_iter().flatten().collect();
                geometry.set_attribute("color", Attribute::f32(colors, 3));
            }
            let mut material = PointsMaterial::new(PointsMaterialParameters {
                size: 1.0,
                size_attenuation: false,
                ..Default::default()
            });
            material.parameters.vertex_colors = has_vertex_colors;
            objects.push(ObjObject {
                name: String::new(),
                primitive: ObjPrimitive::Points,
                geometry,
                materials: vec![ObjMaterial {
                    name: String::new(),
                    mtllib: String::new(),
                    smooth: true,
                    group_start: 0,
                    group_count: 0,
                    kind: ObjMaterialKind::Points(material),
                }],
            });
        }

        ObjDocument {
            material_libraries,
            objects,
        }
    }
}

/// Mirrors `LoaderUtils.extractUrlBase`: the URL up to and including its last
/// `/`, or `"./"` when the URL has no directory component.
///
/// `\` is accepted as well because the Rust API takes a filesystem path while
/// upstream operates on URL strings.
fn extract_url_base(url: &str) -> String {
    match url.rfind(['/', '\\']) {
        Some(index) => url[..=index].to_string(),
        None => "./".to_string(),
    }
}

/// Parses a JavaScript `parseFloat`-style floating point prefix.
fn parse_float_prefix(text: &str) -> f64 {
    let text = text.trim_start();
    // `parseFloat` recognizes the exact (case-sensitive) `Infinity` literal.
    if text.starts_with("Infinity") {
        return f64::INFINITY;
    }
    if text.starts_with("+Infinity") {
        return f64::INFINITY;
    }
    if text.starts_with("-Infinity") {
        return f64::NEG_INFINITY;
    }
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut has_digit = false;

    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        has_digit = true;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            has_digit = true;
        }
    }
    if !has_digit {
        return f64::NAN;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exponent_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exponent_start {
            i = j;
        }
    }
    text[..i].parse::<f64>().unwrap_or(f64::NAN)
}

/// Parses a JavaScript `parseInt`-style integer prefix (radix 10).
fn parse_int_prefix(text: &str) -> f64 {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut sign = 1.0;

    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        if bytes[i] == b'-' {
            sign = -1.0;
        }
        i += 1;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digit_start {
        return f64::NAN;
    }
    text[digit_start..i]
        .parse::<f64>()
        .map_or(f64::NAN, |value| sign * value)
}

/// Parses a JavaScript `parseFloat`-style value into an `f32`.
fn parse_f32(text: &str) -> f32 {
    parse_float_prefix(text) as f32
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // exact-value parity assertions

    use super::*;
    use three_core::ObjectKind;
    use three_geometries::{Group, IndexArray};

    fn f32_attribute<'a>(geometry: &'a BufferGeometry, name: &str) -> &'a [f32] {
        match geometry.get_attribute(name) {
            Some(Attribute::F32(attribute)) => &attribute.array,
            other => panic!("expected F32 attribute '{name}', got {other:?}"),
        }
    }

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        f32_attribute(geometry, "position")
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    }

    fn normals(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        f32_attribute(geometry, "normal")
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    }

    fn uvs(geometry: &BufferGeometry) -> Vec<[f32; 2]> {
        f32_attribute(geometry, "uv")
            .chunks_exact(2)
            .map(|chunk| [chunk[0], chunk[1]])
            .collect()
    }

    #[test]
    fn obj_parse_v_vt_vn_f() {
        let loader = ObjLoader::new();
        let text = concat!(
            "# a comment\n",
            "mtllib test.mtl\n",
            "o Cube\n",
            "v 0.0 0.0 0.0\n",
            "v 1.0 0.0 0.0\n",
            "v 1.0 1.0 0.0\n",
            "v 0.0 1.0 0.0\n",
            "vt 0.0 0.0\n",
            "vt 1.0 0.0\n",
            "vt 1.0 1.0\n",
            "vt 0.0 1.0\n",
            "vn 0.0 0.0 1.0\n",
            "usemtl Red\n",
            "f 1/1/1 2/2/1 3/3/1\n",
            "f 1/1/1 3/3/1 4/4/1\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.material_libraries, vec!["test.mtl".to_string()]);
        assert_eq!(document.objects.len(), 1);

        let object = &document.objects[0];
        assert_eq!(object.name, "Cube");
        assert_eq!(object.primitive, ObjPrimitive::Mesh);
        assert_eq!(
            positions(&object.geometry),
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        );
        assert_eq!(normals(&object.geometry), vec![[0.0, 0.0, 1.0]; 6]);
        assert_eq!(
            uvs(&object.geometry),
            vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        );
        assert_eq!(object.materials.len(), 1);
        assert_eq!(object.materials[0].name, "Red");
        assert_eq!(object.materials[0].group_start, 0);
        assert_eq!(object.materials[0].group_count, 6);
        assert!(object.materials[0].smooth);
    }

    #[test]
    fn obj_parse_g_o_usemtl() {
        let loader = ObjLoader::new();
        let text = concat!(
            "g First\n",
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 0 1 0\n",
            "usemtl A\n",
            "f 1 2 3\n",
            "g Second\n",
            "f -3 -2 -1\n",
            "usemtl B\n",
            "f 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.objects.len(), 2);
        assert_eq!(document.objects[0].name, "First");
        assert_eq!(document.objects[1].name, "Second");
        assert_eq!(document.objects[0].materials.len(), 1);
        assert_eq!(document.objects[0].materials[0].name, "A");
        assert_eq!(document.objects[1].materials.len(), 2);
        // The inherited material is preserved for the second group.
        assert_eq!(document.objects[1].materials[0].name, "A");
        assert_eq!(document.objects[1].materials[1].name, "B");
        assert_eq!(document.objects[1].materials[0].group_count, 3);
        assert_eq!(document.objects[1].materials[1].group_start, 3);
        assert_eq!(document.objects[1].materials[1].group_count, 3);
    }

    #[test]
    fn obj_parse_negative_indices() {
        let loader = ObjLoader::new();
        let text = concat!("v 0 0 0\n", "v 1 0 0\n", "v 0 1 0\n", "f -3 -2 -1\n",);
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(
            positions(&document.objects[0].geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],]
        );
    }

    #[test]
    fn obj_parse_materials() {
        let loader = ObjLoader::new();
        let text = concat!(
            "mtllib test.mtl\n",
            "usemtl A\n",
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 0 1 0\n",
            "f 1 2 3\n",
            "usemtl B\n",
            "f 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        let object = &document.objects[0];
        assert_eq!(object.materials.len(), 2);
        assert_eq!(object.materials[0].name, "A");
        assert_eq!(object.materials[0].group_start, 0);
        assert_eq!(object.materials[0].group_count, 3);
        assert_eq!(object.materials[1].name, "B");
        assert_eq!(object.materials[1].group_start, 3);
        assert_eq!(object.materials[1].group_count, 3);

        let scene = document.to_scene();
        let root = scene.root();
        assert_eq!(scene.object(root).children.len(), 2);
        for child in scene.object(root).children.iter().copied() {
            assert!(matches!(scene.object(child).kind, ObjectKind::Mesh(_)));
        }
    }

    #[test]
    fn obj_geometry_normals_uv() {
        let loader = ObjLoader::new();
        // No vn / vt: the face normal is computed. The upstream only sets the
        // `uv` attribute when at least one `vt` was declared (`hasUVIndices`),
        // even though default UVs are pushed into the array.
        let text = concat!("v 0 0 0\n", "v 1 0 0\n", "v 0 1 0\n", "f 1 2 3\n",);
        let document = loader.parse(text.as_bytes()).unwrap();
        let geometry = &document.objects[0].geometry;
        assert_eq!(normals(geometry), vec![[0.0, 0.0, 1.0]; 3]);
        assert!(geometry.get_attribute("uv").is_none());
    }

    #[test]
    fn obj_parse_lines_and_points() {
        let loader = ObjLoader::new();
        let text = concat!(
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 1 1 0\n",
            "l 1 2 3\n",
            "p 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        // Without an o/g declaration both records land in the same object; the
        // last primitive kind wins (upstream behaviour).
        assert_eq!(document.objects.len(), 1);
        let object = &document.objects[0];
        assert_eq!(object.primitive, ObjPrimitive::Points);
        assert_eq!(positions(&object.geometry).len(), 7);
    }

    #[test]
    fn obj_parse_point_cloud_fallback() {
        let loader = ObjLoader::new();
        let text = "v 0 0 0\nv 1 1 1\n";
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(document.objects.len(), 1);
        assert_eq!(document.objects[0].primitive, ObjPrimitive::Points);
        assert_eq!(
            positions(&document.objects[0].geometry),
            vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0],]
        );
    }

    #[test]
    fn obj_parse_vertex_colors() {
        let loader = ObjLoader::new();
        let text = concat!(
            "v 0 0 0 1 0 0\n",
            "v 1 0 0 0 1 0\n",
            "v 0 1 0 0 0 1\n",
            "f 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        let geometry = &document.objects[0].geometry;
        let colors = f32_attribute(geometry, "color");
        assert_eq!(colors.len(), 9);
        // sRGB red/green/blue are converted to linear working space.
        assert!((colors[0] - 1.0).abs() < 1e-6);
        assert!((colors[1] - 0.0).abs() < 1e-6);
        assert!((colors[4] - 1.0).abs() < 1e-6);
        assert!((colors[8] - 1.0).abs() < 1e-6);
        assert!(matches!(
            document.objects[0].materials[0].kind,
            ObjMaterialKind::Mesh(_)
        ));
    }

    #[test]
    fn obj_parse_smooth_off() {
        let loader = ObjLoader::new();
        let text = concat!(
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 0 1 0\n",
            "s off\n",
            "f 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        let material = &document.objects[0].materials[0];
        assert!(!material.smooth);
        match &material.kind {
            ObjMaterialKind::Mesh(mesh) => assert!(mesh.parameters.flat_shading),
            _ => panic!("expected a mesh material"),
        }
    }

    #[test]
    fn obj_parse_ngon() {
        let loader = ObjLoader::new();
        let text = concat!(
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 1 1 0\n",
            "v 0 1 0\n",
            "f 1 2 3 4\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(positions(&document.objects[0].geometry).len(), 6);
    }

    #[test]
    fn obj_parse_empty() {
        let loader = ObjLoader::new();
        let document = loader.parse(b"").unwrap();
        assert!(document.objects.is_empty());
        assert_eq!(document.material_libraries.len(), 0);
    }

    #[test]
    fn obj_parse_bad_index_errors() {
        let loader = ObjLoader::new();
        let text = "v 0 0 0\nf 1 2 3\n";
        assert!(loader.parse(text.as_bytes()).is_err());
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n";
        assert!(loader.parse(text.as_bytes()).is_err());
    }

    #[test]
    fn obj_parse_crlf_and_continuation() {
        let loader = ObjLoader::new();
        let text = "v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nf 1 2 \\\n3\r\n";
        let document = loader.parse(text.as_bytes()).unwrap();
        assert_eq!(positions(&document.objects[0].geometry).len(), 3);
    }

    #[test]
    fn mtl_parse_colors_and_scalars() {
        let loader = MtlLoader::new();
        let text = concat!(
            "# material library\n",
            "newmtl Red\n",
            "Ka 0.1 0.1 0.1\n",
            "Kd 1 0 0\n",
            "Ks 0.5 0.5 0.5\n",
            "Ns 30\n",
            "d 0.5\n",
            "newmtl Blue\n",
            "Kd 0 0 1\n",
            "Tr 0.25\n",
        );
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        assert_eq!(creator.materials.len(), 2);
        assert_eq!(creator.get_index("Red"), Some(0));
        assert_eq!(creator.get_index("Blue"), Some(1));
        assert_eq!(creator.get_index("Missing"), None);

        let red = creator.create("Red");
        assert_eq!(red.name, "Red");
        assert_eq!(red.color(), Color::new_hex(0xff_0000));
        assert_eq!(red.shininess(), 30.0);
        assert!((red.opacity() - 0.5).abs() < 1e-6);
        assert!(red.transparent());

        let blue = creator.create("Blue");
        assert_eq!(blue.color(), Color::new_hex(0x00_00ff));
        assert!((blue.opacity() - 0.75).abs() < 1e-6);
        assert!(blue.transparent());

        assert_eq!(creator.get_as_array().len(), 2);
    }

    #[test]
    fn mtl_parse_options() {
        let mut loader = MtlLoader::new();
        let _ = loader.set_material_options(MaterialOptions {
            normalize_rgb: true,
            ignore_zero_rgbs: true,
            invert_tr_property: true,
            side: Some(Side::Double),
            wrap: Some(Wrapping::MirroredRepeat),
        });
        let text = concat!("newmtl A\n", "Kd 255 0 0\n", "Ka 0 0 0\n", "Tr 0.5\n",);
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        assert_eq!(creator.side, Side::Double);
        assert_eq!(creator.wrap, Wrapping::MirroredRepeat);
        let material = creator.create("A");
        assert_eq!(material.side(), Side::Double);
        // 255 / 255 == 1.0 in sRGB.
        assert_eq!(material.color(), Color::new_hex(0xff_0000));
        // Tr 0.5 inverted -> 0.5 -> opacity 0.5.
        assert!((material.opacity() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mtl_texture_params() {
        let mut params = MeshPhongMaterialParameters::default();
        // Upstream `splice(pos, 4)` consumes the flag plus THREE parameters,
        // so `-s` / `-o` are followed by three numbers each.
        let texture = MaterialCreator::get_texture_params(
            "-bm 2 -mm 0.1 3 -s 2 3 4 -o 5 6 7 texture.png",
            &mut params,
        );
        assert_eq!(params.bump_scale, 2.0);
        assert_eq!(params.displacement_bias, 0.1);
        assert_eq!(params.displacement_scale, 3.0);
        assert_eq!(texture.scale, Vector2::new(2.0, 3.0));
        assert_eq!(texture.offset, Vector2::new(5.0, 6.0));
        assert_eq!(texture.url, "texture.png");
    }

    #[test]
    fn obj_loader_load_missing_file() {
        let loader = ObjLoader::new();
        assert!(loader.load("definitely-does-not-exist.obj").is_err());
    }

    #[test]
    fn obj_document_debug_clone() {
        let loader = ObjLoader::new();
        let document = loader
            .parse(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            .unwrap();
        let cloned = document.clone();
        assert_eq!(cloned.objects.len(), 1);
        let _ = format!("{document:?}");
    }

    #[test]
    fn obj_index_array_is_u16_for_small_models() {
        // Sanity check that the geometry helpers used by the loader behave as
        // expected when an index buffer is built from a small model.
        let index = IndexArray::from_slice(&[0, 1, 2]);
        assert!(!index.is_u32());
        assert_eq!(index.to_vec(), vec![0, 1, 2]);
    }

    #[test]
    fn obj_loader_trait_impl() {
        use crate::loader::Loader;

        let loader = <ObjLoader as Loader<ObjDocument>>::new();
        let document = <ObjLoader as Loader<ObjDocument>>::parse(
            &loader,
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .unwrap();
        assert_eq!(document.objects.len(), 1);

        let mtl = MtlLoader::new();
        let creator =
            <MtlLoader as Loader<MaterialCreator>>::parse(&mtl, b"newmtl A\nKd 1 0 0\n").unwrap();
        assert_eq!(creator.materials.len(), 1);
    }

    #[test]
    fn mtl_parse_ke_emissive_applied() {
        let loader = MtlLoader::new();
        let text = concat!("newmtl A\n", "Ke 1 0 0\n",);
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        let material = creator.create("A");
        // `Ke` is applied to the emissive color (sRGB -> working conversion).
        assert_eq!(material.emissive(), Color::new_hex(0xff_0000));
    }

    #[test]
    fn mtl_parse_ke_not_normalized() {
        let mut loader = MtlLoader::new();
        let _ = loader.set_material_options(MaterialOptions {
            normalize_rgb: true,
            ..Default::default()
        });
        let text = concat!("newmtl A\n", "Kd 255 0 0\n", "Ke 255 0 0\n",);
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        let material = creator.create("A");
        // Kd is normalized to 1.0; Ke is used verbatim (upstream `convert`
        // only normalizes Ka/Kd/Ks), so its linear value is far above 1.0.
        assert_eq!(material.color(), Color::new_hex(0xff_0000));
        assert!(material.emissive().r > 1.0);
    }

    #[test]
    fn mtl_parse_empty_value_skipped() {
        let loader = MtlLoader::new();
        // `Ns` with no value is skipped by upstream (`value === ''`), so the
        // default shininess (30) is preserved instead of becoming NaN.
        let text = concat!("newmtl A\n", "Ns\n", "Kd 1 0 0\n",);
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        let material = creator.create("A");
        assert_eq!(material.shininess(), 30.0);
    }

    #[test]
    fn mtl_parse_map_d_transparent() {
        let loader = MtlLoader::new();
        let text = concat!("newmtl A\n", "map_d alpha.png\n",);
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        let material = creator.create("A");
        assert!(material.transparent());
    }

    #[test]
    fn mtl_parse_duplicate_newmtl_overwrites() {
        let loader = MtlLoader::new();
        let text = concat!(
            "newmtl A\n",
            "Kd 1 0 0\n",
            "newmtl B\n",
            "Kd 0 1 0\n",
            "newmtl A\n",
            "Kd 0 0 1\n",
        );
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        // Upstream `materialsInfo` is an object: the second `A` overwrites the
        // first in place, so the length stays 2 and `A` keeps position 0.
        assert_eq!(creator.materials.len(), 2);
        assert_eq!(creator.get_index("A"), Some(0));
        assert_eq!(creator.get_index("B"), Some(1));
        let a = creator.create("A");
        assert_eq!(a.color(), Color::new_hex(0x00_00ff));
    }

    #[test]
    fn mtl_parse_first_texture_wins() {
        let loader = MtlLoader::new();
        // Upstream `setMapForType` keeps the first encountered texture of each
        // type; the second `map_kd` (and its `-bm`) is ignored.
        let text = concat!(
            "newmtl A\n",
            "map_kd -bm 2 first.png\n",
            "map_kd -bm 3 second.png\n",
        );
        let creator = loader.parse(text.as_bytes(), "").unwrap();
        let material = creator.create("A");
        assert_eq!(material.bump_scale(), 2.0);
    }

    #[test]
    fn mtl_texture_params_missing_operands_nan() {
        // `parseFloat(undefined)` is NaN: a flag with no operands yields NaN.
        let mut params = MeshPhongMaterialParameters::default();
        let texture = MaterialCreator::get_texture_params("-s", &mut params);
        assert!(texture.scale.x.is_nan());
        assert!(texture.scale.y.is_nan());
        assert_eq!(texture.url, "");

        let mut params = MeshPhongMaterialParameters::default();
        let texture = MaterialCreator::get_texture_params("-bm", &mut params);
        assert!(params.bump_scale.is_nan());
        assert_eq!(texture.url, "");

        let mut params = MeshPhongMaterialParameters::default();
        let texture = MaterialCreator::get_texture_params("-mm 1", &mut params);
        assert_eq!(params.displacement_bias, 1.0);
        assert!(params.displacement_scale.is_nan());
        assert_eq!(texture.url, "");
    }

    #[test]
    fn parse_float_prefix_infinity() {
        assert_eq!(parse_float_prefix("Infinity"), f64::INFINITY);
        assert_eq!(parse_float_prefix("+Infinity"), f64::INFINITY);
        assert_eq!(parse_float_prefix("-Infinity"), f64::NEG_INFINITY);
        assert_eq!(parse_float_prefix("Infinityx"), f64::INFINITY);
        // `parseFloat` is case-sensitive and requires the full literal.
        assert!(parse_float_prefix("infinity").is_nan());
        assert!(parse_float_prefix("Inf").is_nan());
    }

    #[test]
    fn extract_url_base_matches_loader_utils() {
        assert_eq!(extract_url_base("models/foo.mtl"), "models/");
        assert_eq!(extract_url_base("models\\foo.mtl"), "models\\");
        assert_eq!(extract_url_base("foo.mtl"), "./");
        assert_eq!(extract_url_base("a/b/c/foo.mtl"), "a/b/c/");
        assert_eq!(extract_url_base("/foo.mtl"), "/");
    }

    #[test]
    fn obj_parse_geometry_groups() {
        let loader = ObjLoader::new();
        let text = concat!(
            "v 0 0 0\n",
            "v 1 0 0\n",
            "v 0 1 0\n",
            "usemtl A\n",
            "f 1 2 3\n",
            "usemtl B\n",
            "f 1 2 3\n",
        );
        let document = loader.parse(text.as_bytes()).unwrap();
        let geometry = &document.objects[0].geometry;
        assert_eq!(geometry.groups.len(), 2);
        assert_eq!(geometry.groups[0], Group::new(0, 3, 0));
        assert_eq!(geometry.groups[1], Group::new(3, 3, 1));
    }

    #[test]
    fn obj_parse_single_material_has_no_groups() {
        let loader = ObjLoader::new();
        let text = concat!("v 0 0 0\n", "v 1 0 0\n", "v 0 1 0\n", "f 1 2 3\n",);
        let document = loader.parse(text.as_bytes()).unwrap();
        assert!(document.objects[0].geometry.groups.is_empty());
    }

    #[test]
    fn obj_huge_indices_return_errors_instead_of_overflowing() {
        let loader = ObjLoader::new();
        for index in [
            "10000000000000000000",
            "9223372036854775807",
            "-99999999999999999999",
        ] {
            let text = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf {index} 2 3\n");
            assert!(
                loader.parse(text.as_bytes()).is_err(),
                "index {index} should be out of range"
            );
        }
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//10000000000000000000 2//1 3//1\n";
        assert!(loader.parse(text.as_bytes()).is_err());
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/10000000000000000000 2/1 3/1\n";
        assert!(loader.parse(text.as_bytes()).is_err());
    }
}
