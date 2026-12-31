//! glTF 2.0 loader Ã¢â‚¬â€ a 1:1 Rust port of Three.js r188
//! [`GLTFLoader.js`](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/loaders/GLTFLoader.js).
//!
//! # Scope
//!
//! This module implements the full glTF 2.0 core specification plus the
//! extensions that map onto the `three-rs` type system:
//!
//! * **Core** Ã¢â‚¬â€ scenes, nodes, meshes, primitives, materials (metallic-roughness
//!   and unlit), textures, samplers, images, accessors (including sparse and
//!   interleaved), skins / skeletons, animations (linear / step / cubic-spline)
//!   and cameras.
//! * **`KHR_lights_punctual`** Ã¢â‚¬â€ directional / point / spot lights.
//! * **`KHR_materials_*`** Ã¢â‚¬â€ clearcoat, sheen, transmission, volume, ior,
//!   specular, emissive-strength, iridescence, anisotropy, dispersion,
//!   diffuse-roughness, retroreflection and `EXT_materials_bump`. The legacy
//!   `KHR_materials_pbrSpecularGlossiness` (dropped from three.js after r125)
//!   is mapped onto `MeshPhysicalMaterial` — see
//!   [`EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS`].
//! * **`KHR_texture_transform`** Ã¢â‚¬â€ UV offset / rotation / scale.
//! * **`EXT_mesh_gpu_instancing`** Ã¢â‚¬â€ instanced meshes.
//! * **`KHR_mesh_quantization`** Ã¢â‚¬â€ normalized integer accessors.
//!
//! # Decoder hooks
//!
//! Draco (`KHR_draco_mesh_compression`), Meshopt (`EXT_meshopt_compression` /
//! `KHR_meshopt_compression`) and KTX2 (`KHR_texture_basisu`) are **hooks**:
//! register a [`DracoDecoder`], [`MeshoptDecoder`] or [`Ktx2Decoder`] with
//! [`GltfLoader::set_draco_decoder`], [`GltfLoader::set_meshopt_decoder`] or
//! [`GltfLoader::set_ktx2_decoder`] respectively. When the corresponding
//! extension is encountered and no decoder is registered, the loader returns
//! [`LoaderError::UnsupportedFeature`] instead of failing hard, so callers can
//! decide whether to install a decoder or skip the asset.
//!
//! Two hooks ship with a built-in decoder:
//!
//! * **Meshopt** (`meshopt` feature, enabled by default): [`MeshoptDecoder::new`]
//!   wraps the pure-Rust `meshoptimizer` crate, so `EXT_meshopt_compression`
//!   buffer views decode automatically with no setter call.
//! * **Draco** (`draco` feature, opt-in): [`DracoDecoder::new`] wraps the
//!   pure-Rust `draco-core` crate, so `KHR_draco_mesh_compression` primitives
//!   decode automatically.
//!
//! KTX2 has no built-in transcoder; register a [`Ktx2Decoder`] callback.
//!
//! # Design notes
//!
//! * The `gltf` crate (with `features = ["utils"]`) parses the container and
//!   loads buffer bytes; the structural definitions are read from the raw JSON
//!   so that extension data (which the `gltf` crate only exposes behind its
//!   `extensions` feature) is available without extra dependencies.
//! * Each glTF scene becomes a [`three_core::Scene`] with its own [`World`].
//!   `GltfDocument::textures` holds the texture handles of the **default**
//!   scene (`GltfDocument::scene`); handles from other scenes are valid in
//!   their own `scenes[i].world`.
//! * `GltfDocument::skeletons` is a single [`SkeletonStore`] shared by every
//!   scene; a skeleton handle is valid in the world of the scene that created
//!   it.
//!
//! ```
//! use three_loaders::gltf_loader::GltfLoader;
//!
//! // A minimal glTF JSON document with a single triangle.
//! let json = r#"{
//!   "asset": { "version": "2.0" },
//!   "scenes": [{ "nodes": [0] }],
//!   "nodes": [{ "mesh": 0 }],
//!   "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
//!   "accessors": [{
//!     "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
//!     "min": [0, 0, 0], "max": [1, 1, 0]
//!   }],
//!   "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
//!   "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==" }]
//! }"#;
//!
//! let document = GltfLoader::new().parse(json.as_bytes()).unwrap();
//! assert_eq!(document.scenes.len(), 1);
//! assert_eq!(document.scene, 0);
//! ```

// Lints that are either false positives or required for 1:1 JS parity.
#![allow(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "the URI is lowercased before the extension check"
)]
#![allow(clippy::manual_midpoint, reason = "1:1 JS parity: (min + max) * 0.5")]
#![allow(
    clippy::field_reassign_with_default,
    reason = "incremental glTF JSON definition parsing"
)]
#![allow(
    clippy::manual_async_fn,
    reason = "the frozen Loader trait uses the RPITIT signature"
)]

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use three_animation::{
    AnimationClip, InterpolateMode, KeyframeTrack, Skeleton, SkeletonStore, update_morph_targets,
};
use three_core::{
    Camera, CameraHandle, CameraKind, GeometryHandle, Light, LightHandle, LightKind, MaterialHandle,
    Mesh, MeshHandle, Object3D, ObjectHandle, ObjectKind, Scene, SkeletonHandle, TextureHandle,
    World, object3d,
};
use three_geometries::{Attribute, BufferAttribute, BufferGeometry, IndexArray, Value as GeoValue};
use three_materials::{
    LineBasicMaterial, LineBasicMaterialParameters, MeshBasicMaterial, MeshBasicMaterialParameters,
    MeshPhysicalMaterial, MeshPhysicalMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, PointsMaterial, PointsMaterialParameters, Side, Texture,
    TextureData, TextureFilter, Wrapping,
};
use three_math::{Color, ColorSpace, Matrix4, Quaternion, Vector2, Vector3};

use crate::loader::{Loader, LoaderError, Result, base64_decode, read_file, resolve_path};

// ---------------------------------------------------------------------------
// Extension names
// ---------------------------------------------------------------------------

/// `KHR_binary_glTF` Ã¢â‚¬â€ legacy binary container.
pub const EXTENSION_KHR_BINARY_GLTF: &str = "KHR_binary_glTF";
/// `KHR_draco_mesh_compression` Ã¢â‚¬â€ Draco-compressed primitives.
pub const EXTENSION_KHR_DRACO_MESH_COMPRESSION: &str = "KHR_draco_mesh_compression";
/// `KHR_lights_punctual` Ã¢â‚¬â€ punctual lights.
pub const EXTENSION_KHR_LIGHTS_PUNCTUAL: &str = "KHR_lights_punctual";
/// `KHR_materials_clearcoat` Ã¢â‚¬â€ clearcoat physical material.
pub const EXTENSION_KHR_MATERIALS_CLEARCOAT: &str = "KHR_materials_clearcoat";
/// `KHR_materials_diffuse_roughness` Ã¢â‚¬â€ diffuse roughness.
pub const EXTENSION_KHR_MATERIALS_DIFFUSE_ROUGHNESS: &str = "KHR_materials_diffuse_roughness";
/// `KHR_materials_dispersion` Ã¢â‚¬â€ dispersion.
pub const EXTENSION_KHR_MATERIALS_DISPERSION: &str = "KHR_materials_dispersion";
/// `KHR_materials_ior` Ã¢â‚¬â€ index of refraction.
pub const EXTENSION_KHR_MATERIALS_IOR: &str = "KHR_materials_ior";
/// `KHR_materials_retroreflection` Ã¢â‚¬â€ retroreflection.
pub const EXTENSION_KHR_MATERIALS_RETROREFLECTION: &str = "KHR_materials_retroreflection";
/// `KHR_materials_sheen` Ã¢â‚¬â€ sheen.
pub const EXTENSION_KHR_MATERIALS_SHEEN: &str = "KHR_materials_sheen";
/// `KHR_materials_specular` Ã¢â‚¬â€ specular.
pub const EXTENSION_KHR_MATERIALS_SPECULAR: &str = "KHR_materials_specular";
/// `KHR_materials_pbrSpecularGlossiness` Ã¢â‚¬â€ legacy specular-glossiness PBR.
///
/// Deprecated by the glTF spec in favour of metallic-roughness +
/// `KHR_materials_specular`, and removed from three.js after r125 (r188 has no
/// support). three-rs keeps it as a legacy-compat extension: the loader maps it
/// onto [`MeshPhysicalMaterial`] (see [`GltfLoader::parse`]).
pub const EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS: &str =
    "KHR_materials_pbrSpecularGlossiness";
/// `KHR_materials_transmission` Ã¢â‚¬â€ transmission.
pub const EXTENSION_KHR_MATERIALS_TRANSMISSION: &str = "KHR_materials_transmission";
/// `KHR_materials_iridescence` Ã¢â‚¬â€ iridescence.
pub const EXTENSION_KHR_MATERIALS_IRIDESCENCE: &str = "KHR_materials_iridescence";
/// `KHR_materials_anisotropy` Ã¢â‚¬â€ anisotropy.
pub const EXTENSION_KHR_MATERIALS_ANISOTROPY: &str = "KHR_materials_anisotropy";
/// `KHR_materials_unlit` Ã¢â‚¬â€ unlit material.
pub const EXTENSION_KHR_MATERIALS_UNLIT: &str = "KHR_materials_unlit";
/// `KHR_materials_volume` Ã¢â‚¬â€ transmission volume.
pub const EXTENSION_KHR_MATERIALS_VOLUME: &str = "KHR_materials_volume";
/// `KHR_materials_emissive_strength` Ã¢â‚¬â€ emissive strength.
pub const EXTENSION_KHR_MATERIALS_EMISSIVE_STRENGTH: &str = "KHR_materials_emissive_strength";
/// `KHR_texture_basisu` Ã¢â‚¬â€ KTX2 / Basis Universal textures.
pub const EXTENSION_KHR_TEXTURE_BASISU: &str = "KHR_texture_basisu";
/// `KHR_texture_transform` Ã¢â‚¬â€ UV transform.
pub const EXTENSION_KHR_TEXTURE_TRANSFORM: &str = "KHR_texture_transform";
/// `KHR_mesh_quantization` Ã¢â‚¬â€ quantized accessors.
pub const EXTENSION_KHR_MESH_QUANTIZATION: &str = "KHR_mesh_quantization";
/// `EXT_materials_bump` Ã¢â‚¬â€ bump map.
pub const EXTENSION_EXT_MATERIALS_BUMP: &str = "EXT_materials_bump";
/// `EXT_texture_webp` Ã¢â‚¬â€ WebP textures.
pub const EXTENSION_EXT_TEXTURE_WEBP: &str = "EXT_texture_webp";
/// `EXT_texture_avif` Ã¢â‚¬â€ AVIF textures.
pub const EXTENSION_EXT_TEXTURE_AVIF: &str = "EXT_texture_avif";
/// `EXT_meshopt_compression` Ã¢â‚¬â€ Meshopt-compressed buffer views.
pub const EXTENSION_EXT_MESHOPT_COMPRESSION: &str = "EXT_meshopt_compression";
/// `KHR_meshopt_compression` Ã¢â‚¬â€ Meshopt-compressed buffer views.
pub const EXTENSION_KHR_MESHOPT_COMPRESSION: &str = "KHR_meshopt_compression";
/// `EXT_mesh_gpu_instancing` Ã¢â‚¬â€ GPU instancing.
pub const EXTENSION_EXT_MESH_GPU_INSTANCING: &str = "EXT_mesh_gpu_instancing";

/// Binary glTF header magic (`b"glTF"`).
pub const BINARY_EXTENSION_HEADER_MAGIC: &[u8; 4] = b"glTF";
/// Binary glTF header length in bytes.
pub const BINARY_EXTENSION_HEADER_LENGTH: usize = 12;
/// JSON chunk type (`0x4E4F534A`).
pub const BINARY_EXTENSION_CHUNK_TYPE_JSON: u32 = 0x4E4F534A;
/// BIN chunk type (`0x004E4942`).
pub const BINARY_EXTENSION_CHUNK_TYPE_BIN: u32 = 0x004E4942;

// ---------------------------------------------------------------------------
// Public document types
// ---------------------------------------------------------------------------

/// Metadata about the glTF asset (the `asset` object).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfAsset {
    /// The glTF version (`"2.0"`).
    pub version: String,
    /// The generator string (tool that produced the asset).
    pub generator: String,
    /// Copyright / license information.
    pub copyright: Option<String>,
    /// The minimum glTF version required.
    pub min_version: Option<String>,
    /// Root-level extension data.
    pub extensions: Option<Value>,
    /// Root-level application-specific data.
    pub extras: Option<Value>,
}

/// The result of loading a glTF asset.
///
/// Mirrors the upstream `GLTFLoader~LoadObject` typedef:
///
/// | Field | Upstream |
/// | --- | --- |
/// | `scenes` | `scenes: Group[]` |
/// | `scene` | `scene: Group` (index of the default scene) |
/// | `animations` | `animations: AnimationClip[]` |
/// | `cameras` | `cameras: Camera[]` |
/// | `textures` | texture handles of the default scene |
/// | `asset` | `asset: GLTF.Asset` |
/// | `userData` | `userData: Object` |
/// | `skeletons` | (extension) skeletons of every scene |
#[derive(Debug, Default)]
pub struct GltfDocument {
    /// Every scene in the asset, each with its own [`World`].
    pub scenes: Vec<Scene>,
    /// The index of the default scene (glTF `scene`, or `0`).
    pub scene: usize,
    /// The animation clips defined by the asset.
    pub animations: Vec<AnimationClip>,
    /// The camera payloads defined by the asset.
    pub cameras: Vec<Camera>,
    /// Texture handles of the default scene (valid in `scenes[scene].world`).
    pub textures: Vec<TextureHandle>,
    /// Asset metadata.
    pub asset: GltfAsset,
    /// Root-level application-specific data (glTF `extras`).
    pub user_data: Value,
    /// Skeletons of every scene. A skeleton handle is valid in the world of
    /// the scene that created it.
    pub skeletons: SkeletonStore,
}

// ---------------------------------------------------------------------------
// Decoder hooks
// ---------------------------------------------------------------------------

/// The `KHR_draco_mesh_compression` attribute mapping: glTF semantic name
/// (e.g. `POSITION`) to Draco unique attribute ID.
pub type DracoAttributes = BTreeMap<String, usize>;

/// A Draco decoder hook for `KHR_draco_mesh_compression`.
///
/// With the `draco` feature enabled, [`DracoDecoder::new`] returns a fully
/// functional decoder backed by the pure-Rust `draco-core` crate, so
/// compressed primitives decode automatically. Without the feature it is an
/// empty hook that reports [`LoaderError::UnsupportedFeature`].
///
/// Register a custom decoder with [`DracoDecoder::with_decode_fn`]; the
/// callback receives the raw Draco buffer-view bytes and the extension's
/// [`DracoAttributes`] map, and returns a [`BufferGeometry`] whose attributes
/// are already decompressed.
#[derive(Clone)]
pub struct DracoDecoder {
    /// Path to the Draco decoder WASM/JS files (informational).
    pub decoder_path: PathBuf,
    /// Maximum number of worker threads (informational).
    pub worker_limit: u32,
    /// The decode callback, if a real decoder was registered.
    pub decode_fn:
        Option<Arc<dyn Fn(&[u8], &DracoAttributes) -> Result<BufferGeometry> + Send + Sync>>,
}

impl std::fmt::Debug for DracoDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DracoDecoder")
            .field("decoder_path", &self.decoder_path)
            .field("worker_limit", &self.worker_limit)
            .field("decode_fn", &self.decode_fn.is_some())
            .finish()
    }
}

impl Default for DracoDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DracoDecoder {
    /// Creates a decoder.
    ///
    /// With the `draco` feature this wraps the pure-Rust `draco-core` crate;
    /// without it, the decoder is an empty hook that reports
    /// [`LoaderError::UnsupportedFeature`].
    #[must_use]
    pub fn new() -> Self {
        #[cfg(feature = "draco")]
        {
            Self {
                decoder_path: PathBuf::new(),
                worker_limit: 0,
                decode_fn: Some(Arc::new(decode_draco_buffer)),
            }
        }
        #[cfg(not(feature = "draco"))]
        {
            Self {
                decoder_path: PathBuf::new(),
                worker_limit: 0,
                decode_fn: None,
            }
        }
    }

    /// Sets the decoder path.
    #[must_use]
    pub fn with_decoder_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.decoder_path = path.into();
        self
    }

    /// Sets the maximum number of worker threads.
    #[must_use]
    pub fn with_worker_limit(mut self, worker_limit: u32) -> Self {
        self.worker_limit = worker_limit;
        self
    }

    /// Registers a decode callback.
    #[must_use]
    pub fn with_decode_fn<F>(mut self, decode_fn: F) -> Self
    where
        F: Fn(&[u8], &DracoAttributes) -> Result<BufferGeometry> + Send + Sync + 'static,
    {
        self.decode_fn = Some(Arc::new(decode_fn));
        self
    }

    /// Decodes raw Draco bytes into a [`BufferGeometry`].
    ///
    /// `attributes` is the `KHR_draco_mesh_compression` extension's semantic
    /// to Draco unique ID map; it determines the glTF attribute names.
    ///
    /// Returns [`LoaderError::UnsupportedFeature`] when no callback is
    /// registered.
    pub fn decode(&self, data: &[u8], attributes: &DracoAttributes) -> Result<BufferGeometry> {
        match &self.decode_fn {
            Some(decode_fn) => decode_fn(data, attributes),
            None => Err(draco_unsupported()),
        }
    }
}

/// A KTX2 / Basis Universal decoder hook for `KHR_texture_basisu`.
///
/// The default implementation reports [`LoaderError::UnsupportedFeature`].
/// Register a real transcoder with [`Ktx2Decoder::with_decode_fn`]; the
/// callback receives the raw KTX2 container bytes and returns a configured
/// [`Texture`].
#[derive(Clone, Default)]
pub struct Ktx2Decoder {
    /// Path to the Basis transcoder WASM/JS files (informational).
    pub transcoder_path: PathBuf,
    /// Maximum number of worker threads (informational).
    pub worker_limit: u32,
    /// Whether the GPU supports a transcodable compressed format.
    pub supported: bool,
    /// The decode callback, if a real transcoder was registered.
    pub decode_fn: Option<Arc<dyn Fn(&[u8]) -> Result<Texture> + Send + Sync>>,
}

impl std::fmt::Debug for Ktx2Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ktx2Decoder")
            .field("transcoder_path", &self.transcoder_path)
            .field("worker_limit", &self.worker_limit)
            .field("supported", &self.supported)
            .field("decode_fn", &self.decode_fn.is_some())
            .finish()
    }
}

impl Ktx2Decoder {
    /// Creates an empty hook (no transcoder registered).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the transcoder path.
    #[must_use]
    pub fn with_transcoder_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.transcoder_path = path.into();
        self
    }

    /// Sets the maximum number of worker threads.
    #[must_use]
    pub fn with_worker_limit(mut self, worker_limit: u32) -> Self {
        self.worker_limit = worker_limit;
        self
    }

    /// Sets whether the GPU supports a transcodable format.
    #[must_use]
    pub fn with_supported(mut self, supported: bool) -> Self {
        self.supported = supported;
        self
    }

    /// Registers a decode callback.
    #[must_use]
    pub fn with_decode_fn<F>(mut self, decode_fn: F) -> Self
    where
        F: Fn(&[u8]) -> Result<Texture> + Send + Sync + 'static,
    {
        self.decode_fn = Some(Arc::new(decode_fn));
        self
    }

    /// Decodes raw KTX2 bytes into a [`Texture`].
    ///
    /// Returns [`LoaderError::UnsupportedFeature`] when no callback is
    /// registered.
    pub fn decode(&self, data: &[u8]) -> Result<Texture> {
        match &self.decode_fn {
            Some(decode_fn) => decode_fn(data),
            None => Err(LoaderError::UnsupportedFeature(
                EXTENSION_KHR_TEXTURE_BASISU.to_string(),
            )),
        }
    }
}

/// A Meshopt decoder hook for `EXT_meshopt_compression` /
/// `KHR_meshopt_compression`.
///
/// With the `meshopt` feature enabled (the default), [`MeshoptDecoder::new`]
/// returns a fully functional decoder backed by the pure-Rust `meshoptimizer`
/// crate, so compressed buffer views decode automatically. Without the
/// feature it is an empty hook that reports [`LoaderError::UnsupportedFeature`].
///
/// Register a custom decoder with [`MeshoptDecoder::with_decode_fn`]; the
/// callback mirrors the JavaScript `decodeGltfBuffer(count, stride, source,
/// mode, filter)` and returns `count * stride` decoded bytes.
#[derive(Clone)]
pub struct MeshoptDecoder {
    /// Whether the decoder is available (mirrors `MeshoptDecoder.supported`).
    pub supported: bool,
    /// The decode callback, if a real decoder was registered.
    pub decode_fn:
        Option<Arc<dyn Fn(usize, usize, &[u8], &str, &str) -> Result<Vec<u8>> + Send + Sync>>,
}

impl std::fmt::Debug for MeshoptDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshoptDecoder")
            .field("supported", &self.supported)
            .field("decode_fn", &self.decode_fn.is_some())
            .finish()
    }
}

impl Default for MeshoptDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshoptDecoder {
    /// Creates a decoder.
    ///
    /// With the `meshopt` feature this wraps the pure-Rust `meshoptimizer`
    /// crate; without it, the decoder is an empty hook that reports
    /// [`LoaderError::UnsupportedFeature`].
    #[must_use]
    pub fn new() -> Self {
        #[cfg(feature = "meshopt")]
        {
            Self {
                supported: true,
                decode_fn: Some(Arc::new(decode_meshopt_buffer)),
            }
        }
        #[cfg(not(feature = "meshopt"))]
        {
            Self {
                supported: false,
                decode_fn: None,
            }
        }
    }

    /// Sets the `supported` flag.
    #[must_use]
    pub fn with_supported(mut self, supported: bool) -> Self {
        self.supported = supported;
        self
    }

    /// Registers a decode callback.
    #[must_use]
    pub fn with_decode_fn<F>(mut self, decode_fn: F) -> Self
    where
        F: Fn(usize, usize, &[u8], &str, &str) -> Result<Vec<u8>> + Send + Sync + 'static,
    {
        self.decode_fn = Some(Arc::new(decode_fn));
        self
    }

    /// Decodes a Meshopt-compressed buffer view.
    ///
    /// Returns [`LoaderError::UnsupportedFeature`] when no callback is
    /// registered or [`MeshoptDecoder::supported`] is `false`.
    pub fn decode(
        &self,
        count: usize,
        stride: usize,
        source: &[u8],
        mode: &str,
        filter: &str,
    ) -> Result<Vec<u8>> {
        if !self.supported {
            return Err(LoaderError::UnsupportedFeature(
                EXTENSION_EXT_MESHOPT_COMPRESSION.to_string(),
            ));
        }
        match &self.decode_fn {
            Some(decode_fn) => decode_fn(count, stride, source, mode, filter),
            None => Err(LoaderError::UnsupportedFeature(
                EXTENSION_EXT_MESHOPT_COMPRESSION.to_string(),
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in decoders (feature-gated)
// ---------------------------------------------------------------------------

/// Decodes a Meshopt-compressed buffer view with the pure-Rust `meshoptimizer`
/// crate (the `meshopt` feature).
///
/// Mirrors the JavaScript `MeshoptDecoder.decodeGltfBuffer(count, stride,
/// source, mode, filter)`: `ATTRIBUTES` decodes a vertex buffer and applies
/// the optional filter (`OCTAHEDRAL`, `QUATERNION`, `EXPONENTIAL`, `COLOR`),
/// `TRIANGLES` decodes an index buffer of 2- or 4-byte indices.
#[cfg(feature = "meshopt")]
fn decode_meshopt_buffer(
    count: usize,
    stride: usize,
    source: &[u8],
    mode: &str,
    filter: &str,
) -> Result<Vec<u8>> {
    match mode {
        "ATTRIBUTES" => {
            let mut decoded = vec![0u8; count * stride];
            meshoptimizer::decode_vertex_buffer(
                &mut decoded,
                count,
                stride,
                source,
                source.len(),
            )
            .map_err(meshopt_decode_error)?;
            let filter_fn: Option<
                fn(&mut [u8], usize, usize) -> meshoptimizer::Result<()>,
            > = match filter {
                "NONE" | "" => None,
                "OCTAHEDRAL" => Some(meshoptimizer::decode_filter_oct),
                "QUATERNION" => Some(meshoptimizer::decode_filter_quat),
                "EXPONENTIAL" => Some(meshoptimizer::decode_filter_exp),
                "COLOR" => Some(meshoptimizer::decode_filter_color),
                other => {
                    return Err(LoaderError::InvalidData(format!(
                        "THREE.GLTFLoader: meshopt filter must be NONE, OCTAHEDRAL, QUATERNION, EXPONENTIAL or COLOR, got {other}."
                    )));
                }
            };
            if let Some(filter_fn) = filter_fn {
                filter_fn(&mut decoded, count, stride).map_err(meshopt_decode_error)?;
            }
            Ok(decoded)
        }
        "TRIANGLES" => {
            let mut decoded = vec![0u8; count * stride];
            match stride {
                2 => {
                    let mut indices = vec![0u16; count];
                    meshoptimizer::decode_index_buffer::<u16>(
                        &mut indices,
                        count,
                        source,
                        source.len(),
                    )
                    .map_err(meshopt_decode_error)?;
                    for (dst, &index) in decoded.chunks_exact_mut(2).zip(&indices) {
                        dst.copy_from_slice(&index.to_le_bytes());
                    }
                }
                4 => {
                    let mut indices = vec![0u32; count];
                    meshoptimizer::decode_index_buffer::<u32>(
                        &mut indices,
                        count,
                        source,
                        source.len(),
                    )
                    .map_err(meshopt_decode_error)?;
                    for (dst, &index) in decoded.chunks_exact_mut(4).zip(&indices) {
                        dst.copy_from_slice(&index.to_le_bytes());
                    }
                }
                _ => {
                    return Err(LoaderError::InvalidData(format!(
                        "THREE.GLTFLoader: meshopt index stride must be 2 or 4, got {stride}."
                    )));
                }
            }
            Ok(decoded)
        }
        _ => Err(LoaderError::InvalidData(format!(
            "THREE.GLTFLoader: meshopt mode must be ATTRIBUTES or TRIANGLES, got {mode}."
        ))),
    }
}

/// Maps a `meshoptimizer` decode error onto [`LoaderError`].
#[cfg(feature = "meshopt")]
fn meshopt_decode_error(error: meshoptimizer::Error) -> LoaderError {
    LoaderError::InvalidData(format!("THREE.GLTFLoader: meshopt decode failed: {error}"))
}

/// Decodes a Draco bitstream with the pure-Rust `draco-core` crate (the
/// `draco` feature).
///
/// `attributes` is the `KHR_draco_mesh_compression` extension's semantic to
/// Draco unique ID map; it determines the glTF attribute names. When the map
/// is empty (standalone `.drc` decoding), attributes fall back to their
/// Draco semantic type.
#[cfg(feature = "draco")]
fn decode_draco_buffer(data: &[u8], attributes: &DracoAttributes) -> Result<BufferGeometry> {
    let mesh = draco_core::MeshDecoder::new()
        .decode_bytes(data, draco_core::DecodeLimits::default())
        .map_err(|error| {
            LoaderError::InvalidData(format!(
                "THREE.GLTFLoader: Draco decode failed: {error}"
            ))
        })?;
    draco_mesh_to_geometry(&mesh, attributes)
}

/// Converts a decoded Draco mesh into a [`BufferGeometry`], mapping Draco
/// unique IDs to glTF attribute names via `attributes`.
#[cfg(feature = "draco")]
fn draco_mesh_to_geometry(
    mesh: &draco_core::Mesh,
    attributes: &DracoAttributes,
) -> Result<BufferGeometry> {
    let mut geometry = BufferGeometry::new();
    let num_points = mesh.num_points();
    for (semantic, unique_id) in attributes {
        let name = attribute_name(semantic);
        if geometry.has_attribute(&name) {
            continue;
        }
        let unique_id = u32::try_from(*unique_id).map_err(|_| {
            LoaderError::InvalidData(format!(
                "THREE.GLTFLoader: Draco attribute id {unique_id} is out of range."
            ))
        })?;
        let attribute = mesh.attribute_by_unique_id(unique_id).ok_or_else(|| {
            LoaderError::InvalidData(format!(
                "THREE.GLTFLoader: Draco attribute {unique_id} ({semantic}) is missing from the bitstream."
            ))
        })?;
        let attribute = draco_point_attribute(attribute, num_points, semantic)?;
        geometry.set_attribute(&name, attribute);
    }
    if mesh.num_faces() > 0 {
        let mut indices = Vec::with_capacity(mesh.num_faces() * 3);
        for face in mesh.faces() {
            for point in face {
                indices.push(point.0);
            }
        }
        geometry.set_index(IndexArray::U32(BufferAttribute::new(indices, 1)));
    }
    Ok(geometry)
}

/// Reads one Draco point attribute into a three-rs [`Attribute`], preserving
/// the Draco component type and normalized flag.
///
/// `COLOR_*` and `WEIGHTS_0` attributes are forced normalized when stored as
/// integers, matching three.js `DRACOLoader`: Draco encoders leave the
/// normalized flag unset for those semantics.
#[cfg(feature = "draco")]
fn draco_point_attribute(
    attribute: &draco_core::PointAttribute,
    num_points: usize,
    semantic: &str,
) -> Result<Attribute> {
    let components = u32::from(attribute.num_components());
    let data_type = attribute.data_type();
    let mut normalized = attribute.normalized();
    if !normalized
        && data_type.is_integral()
        && (semantic.starts_with("COLOR_") || semantic == "WEIGHTS_0")
    {
        normalized = true;
    }
    let map_err = |error: draco_core::DracoError| {
        LoaderError::InvalidData(format!(
            "THREE.GLTFLoader: Draco attribute {semantic} decode failed: {error}"
        ))
    };
    let attribute = match data_type {
        draco_core::DataType::Float32 => Attribute::F32(BufferAttribute::with_normalized(
            attribute.read_values::<f32>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Float64 => {
            let values = attribute.read_values::<f64>(num_points).map_err(map_err)?;
            Attribute::F32(BufferAttribute::with_normalized(
                values.iter().map(|&value| value as f32).collect(),
                components,
                normalized,
            ))
        }
        draco_core::DataType::Uint8 => Attribute::U8(BufferAttribute::with_normalized(
            attribute.read_values::<u8>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Uint16 => Attribute::U16(BufferAttribute::with_normalized(
            attribute.read_values::<u16>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Uint32 => Attribute::U32(BufferAttribute::with_normalized(
            attribute.read_values::<u32>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Int8 => Attribute::I8(BufferAttribute::with_normalized(
            attribute.read_values::<i8>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Int16 => Attribute::I16(BufferAttribute::with_normalized(
            attribute.read_values::<i16>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Int32 => Attribute::I32(BufferAttribute::with_normalized(
            attribute.read_values::<i32>(num_points).map_err(map_err)?,
            components,
            normalized,
        )),
        draco_core::DataType::Int64
        | draco_core::DataType::Uint64
        | draco_core::DataType::Bool
        | draco_core::DataType::Invalid => {
            return Err(LoaderError::UnsupportedFeature(format!(
                "Draco attribute {semantic} has unsupported data type {data_type:?}"
            )));
        }
    };
    Ok(attribute)
}

/// The error returned when a Draco-compressed primitive is encountered
/// without a registered decoder.
fn draco_unsupported() -> LoaderError {
    LoaderError::UnsupportedFeature(format!(
        "{}: Draco-compressed glTF requires a Draco decoder; set one via GltfLoader::set_draco_decoder or use an uncompressed asset",
        EXTENSION_KHR_DRACO_MESH_COMPRESSION
    ))
}

// ---------------------------------------------------------------------------
// GltfLoader
// ---------------------------------------------------------------------------

/// A loader for the glTF 2.0 format.
///
/// ```
/// use three_loaders::gltf_loader::GltfLoader;
///
/// let loader = GltfLoader::new()
///     .set_path("assets/models")
///     .set_resource_path("assets/models");
/// ```
#[derive(Clone, Debug)]
pub struct GltfLoader {
    /// The base path from which the asset is loaded (upstream `path`).
    pub path: PathBuf,
    /// The base path from which dependent resources are loaded (upstream
    /// `resourcePath`). When empty, derived from the asset URL.
    pub resource_path: PathBuf,
    /// The Draco decoder hook. Installed by default with the `draco` feature.
    pub draco_decoder: Option<DracoDecoder>,
    /// The KTX2 decoder hook, if registered.
    pub ktx2_decoder: Option<Ktx2Decoder>,
    /// The Meshopt decoder hook. Installed by default with the `meshopt`
    /// feature.
    pub meshopt_decoder: Option<MeshoptDecoder>,
}

impl Default for GltfLoader {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            resource_path: PathBuf::new(),
            draco_decoder: default_draco_decoder(),
            ktx2_decoder: None,
            meshopt_decoder: default_meshopt_decoder(),
        }
    }
}

/// The default Draco decoder: the pure-Rust `draco-core`-backed decoder when
/// the `draco` feature is enabled, otherwise no decoder (compressed assets
/// report [`LoaderError::UnsupportedFeature`]).
#[cfg(feature = "draco")]
fn default_draco_decoder() -> Option<DracoDecoder> {
    Some(DracoDecoder::new())
}

/// The default Draco decoder when the `draco` feature is disabled.
#[cfg(not(feature = "draco"))]
fn default_draco_decoder() -> Option<DracoDecoder> {
    None
}

/// The default Meshopt decoder: the pure-Rust `meshoptimizer`-backed decoder
/// when the `meshopt` feature is enabled, otherwise no decoder (compressed
/// assets report [`LoaderError::UnsupportedFeature`]).
#[cfg(feature = "meshopt")]
fn default_meshopt_decoder() -> Option<MeshoptDecoder> {
    Some(MeshoptDecoder::new())
}

/// The default Meshopt decoder when the `meshopt` feature is disabled.
#[cfg(not(feature = "meshopt"))]
fn default_meshopt_decoder() -> Option<MeshoptDecoder> {
    None
}

impl GltfLoader {
    /// Creates a new loader with the upstream default configuration.
    ///
    /// With the `meshopt` feature (the default) a Meshopt decoder is
    /// installed, so `EXT_meshopt_compression` assets decode without a setter
    /// call. With the `draco` feature a Draco decoder is installed likewise.
    /// Both can be replaced or removed with
    /// [`GltfLoader::set_meshopt_decoder`] / [`GltfLoader::set_draco_decoder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the base path from which the asset is loaded.
    #[must_use]
    pub fn set_path(&mut self, path: impl Into<PathBuf>) -> &mut Self {
        self.path = path.into();
        self
    }

    /// Sets the base path from which dependent resources are loaded.
    #[must_use]
    pub fn set_resource_path(&mut self, path: impl Into<PathBuf>) -> &mut Self {
        self.resource_path = path.into();
        self
    }

    /// Sets the Draco decoder hook.
    #[must_use]
    pub fn set_draco_decoder(&mut self, decoder: Option<DracoDecoder>) -> &mut Self {
        self.draco_decoder = decoder;
        self
    }

    /// Sets the KTX2 decoder hook.
    #[must_use]
    pub fn set_ktx2_decoder(&mut self, decoder: Option<Ktx2Decoder>) -> &mut Self {
        self.ktx2_decoder = decoder;
        self
    }

    /// Sets the Meshopt decoder hook.
    #[must_use]
    pub fn set_meshopt_decoder(&mut self, decoder: Option<MeshoptDecoder>) -> &mut Self {
        self.meshopt_decoder = decoder;
        self
    }

    /// Loads and parses the glTF asset at `url`.
    ///
    /// The URL is resolved against [`GltfLoader::path`]; external buffers and
    /// images are resolved against [`GltfLoader::resource_path`] (or the
    /// asset's directory when `resource_path` is empty).
    ///
    /// Like the upstream `FileLoader`, `url` may also be a `data:` URI holding
    /// the whole asset (1:1 with upstream `GLTFLoader.load`: *"This can also be
    /// a data URI"*). Both `;base64` and percent-encoded data URIs are
    /// accepted.
    pub fn load(&self, url: &str) -> Result<GltfDocument> {
        // Upstream `FileLoader` fetches `data:` URIs directly instead of
        // touching the file system.
        if url.to_ascii_lowercase().starts_with("data:") {
            let data = read_uri_bytes(url, Path::new(""))?;
            let base = if self.resource_path.as_os_str().is_empty() {
                self.path.clone()
            } else {
                self.resource_path.clone()
            };
            return self.parse_with_base(&data, &base);
        }
        let file_path = if Path::new(url).is_absolute() {
            PathBuf::from(url)
        } else {
            self.path.join(url)
        };
        let data = read_file(&file_path)?;
        let base = if self.resource_path.as_os_str().is_empty() {
            file_path
                .parent()
                .map_or_else(PathBuf::new, Path::to_path_buf)
        } else {
            self.resource_path.clone()
        };
        self.parse_with_base(&data, &base)
    }

    /// Asynchronous version of [`GltfLoader::load`].
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<GltfDocument>> {
        async move { self.load(url) }
    }

    /// Parses an already-loaded glTF (JSON or GLB) byte buffer.
    ///
    /// External resources are resolved against [`GltfLoader::resource_path`]
    /// (or [`GltfLoader::path`] when `resource_path` is empty).
    pub fn parse(&self, data: &[u8]) -> Result<GltfDocument> {
        let base = if self.resource_path.as_os_str().is_empty() {
            self.path.clone()
        } else {
            self.resource_path.clone()
        };
        self.parse_with_base(data, &base)
    }

    /// Parses an already-loaded glTF byte buffer with an explicit base path.
    ///
    /// Embedded buffers (`data:` URIs and the GLB `BIN` chunk) are decoded
    /// in-memory; external buffers are resolved against `base` (1:1 with
    /// upstream `GLTFParser.loadBuffer`, which resolves the URI against
    /// `options.path`).
    pub fn parse_with_base(&self, data: &[u8], base: &Path) -> Result<GltfDocument> {
        let gltf = gltf::Gltf::from_slice_without_validation(data).map_err(map_gltf_error)?;
        let json = parse_json(data)?;
        validate_buffer_types(&json)?;
        let gltf::Gltf { document, blob } = gltf;
        let buffers = gltf::import_buffers(&document, Some(base), blob).map_err(map_gltf_error)?;
        let images = load_images(&document, &buffers, base)?;
        let parser = GltfParser {
            document,
            json,
            buffers,
            images,
            draco_decoder: self.draco_decoder.clone(),
            ktx2_decoder: self.ktx2_decoder.clone(),
            meshopt_decoder: self.meshopt_decoder.clone(),
        };
        parser.build_document()
    }
}

impl Loader<GltfDocument> for GltfLoader {
    type Error = LoaderError;

    fn new() -> Self {
        Self::default()
    }

    fn load(&self, url: &str) -> std::result::Result<GltfDocument, Self::Error> {
        GltfLoader::load(self, url)
    }

    fn load_async(
        &self,
        url: &str,
    ) -> impl Future<Output = std::result::Result<GltfDocument, Self::Error>> {
        async move { GltfLoader::load(self, url) }
    }

    fn parse(&self, data: &[u8]) -> std::result::Result<GltfDocument, Self::Error> {
        GltfLoader::parse(self, data)
    }
}

// ---------------------------------------------------------------------------
// JSON / GLB container helpers
// ---------------------------------------------------------------------------

/// Extracts the JSON document from a GLB or plain-JSON byte buffer.
fn parse_json(data: &[u8]) -> Result<Value> {
    if data.starts_with(BINARY_EXTENSION_HEADER_MAGIC) {
        let chunk = extract_glb_json(data)?;
        Ok(serde_json::from_slice(&chunk)?)
    } else {
        Ok(serde_json::from_slice(data)?)
    }
}

/// Walks the GLB chunk table and returns the JSON chunk.
fn extract_glb_json(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < BINARY_EXTENSION_HEADER_LENGTH {
        return Err(LoaderError::InvalidData(
            "THREE.GLTFLoader: GLB header too short.".to_string(),
        ));
    }
    let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if version < 2 {
        return Err(LoaderError::InvalidData(
            "THREE.GLTFLoader: Legacy binary file detected.".to_string(),
        ));
    }
    let mut offset = BINARY_EXTENSION_HEADER_LENGTH;
    while offset + 8 <= data.len() {
        let chunk_length = u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]);
        offset += 8;
        if offset + chunk_length > data.len() {
            return Err(LoaderError::InvalidData(
                "THREE.GLTFLoader: GLB chunk out of bounds.".to_string(),
            ));
        }
        if chunk_type == BINARY_EXTENSION_CHUNK_TYPE_JSON {
            return Ok(data[offset..offset + chunk_length].to_vec());
        }
        offset += chunk_length;
    }
    Err(LoaderError::InvalidData(
        "THREE.GLTFLoader: JSON content not found.".to_string(),
    ))
}

/// Validates the `type` field of every buffer definition.
///
/// 1:1 with upstream `GLTFParser.loadBuffer`:
///
/// ```js
/// if ( bufferDef.type && bufferDef.type !== 'arraybuffer' ) {
///     throw new Error( 'THREE.GLTFLoader: ' + bufferDef.type +
///                      ' buffer type is not supported.' );
/// }
/// ```
///
/// The `gltf` crate ignores the non-standard `type` field, so the check is
/// performed on the raw JSON before the buffers are imported.
fn validate_buffer_types(json: &Value) -> Result<()> {
    let Some(buffers) = json.get("buffers").and_then(Value::as_array) else {
        return Ok(());
    };
    for buffer in buffers {
        let Some(type_) = buffer.get("type").and_then(Value::as_str) else {
            continue;
        };
        if type_ != "arraybuffer" {
            return Err(LoaderError::InvalidData(format!(
                "THREE.GLTFLoader: {type_} buffer type is not supported."
            )));
        }
    }
    Ok(())
}

/// Maps a `gltf` crate error onto [`LoaderError`], preserving the dedicated
/// buffer / I/O variants frozen in `.three-rs/CONTRACTS.md` §11 instead of
/// burying them inside [`LoaderError::Gltf`].
fn map_gltf_error(error: gltf::Error) -> LoaderError {
    match error {
        gltf::Error::BufferLength {
            buffer,
            expected,
            actual,
        } => LoaderError::BufferLength {
            buffer,
            expected,
            actual,
        },
        gltf::Error::MissingBlob => LoaderError::MissingBlob,
        gltf::Error::ExternalReferenceInSliceImport => LoaderError::ExternalReferenceInSliceImport,
        gltf::Error::Io(io) => LoaderError::Io(io),
        other => LoaderError::Gltf(other),
    }
}

/// Loads every image source into raw bytes plus a MIME type.
fn load_images(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    base: &Path,
) -> Result<Vec<GltfImage>> {
    let mut images = Vec::new();
    for image in document.images() {
        match image.source() {
            gltf::image::Source::View { view, mime_type } => {
                let buffer = buffers.get(view.buffer().index()).ok_or_else(|| {
                    LoaderError::InvalidData(
                        "THREE.GLTFLoader: image buffer index out of range.".to_string(),
                    )
                })?;
                let start = view.offset();
                let end = start + view.length();
                if end > buffer.len() {
                    return Err(LoaderError::InvalidData(
                        "THREE.GLTFLoader: image bufferView out of range.".to_string(),
                    ));
                }
                images.push(GltfImage {
                    bytes: buffer[start..end].to_vec(),
                    mime_type: mime_type.to_string(),
                });
            }
            gltf::image::Source::Uri { uri, mime_type } => {
                let bytes = read_uri_bytes(uri, base)?;
                let mime = mime_type.map_or_else(|| guess_mime_type(uri, &bytes), str::to_string);
                images.push(GltfImage {
                    bytes,
                    mime_type: mime,
                });
            }
        }
    }
    Ok(images)
}

/// Reads a resource URI (data URI, `file://`, or relative path) into bytes.
///
/// `data:` URIs are decoded in-memory: `;base64` payloads with
/// [`base64_decode`], everything else percent-decoded (1:1 with the browser
/// `fetch` behaviour upstream `FileLoader` relies on). `file://` URIs and
/// relative paths are resolved against `base` and read from disk.
fn read_uri_bytes(uri: &str, base: &Path) -> Result<Vec<u8>> {
    let lower = uri.to_ascii_lowercase();
    if lower.starts_with("data:") {
        let Some(comma) = uri.find(',') else {
            return Err(LoaderError::InvalidData(
                "THREE.GLTFLoader: malformed data URI.".to_string(),
            ));
        };
        let header = &uri[..comma];
        let payload = &uri[comma + 1..];
        if !header.to_ascii_lowercase().contains(";base64") {
            return Ok(percent_decode_bytes(payload));
        }
        return base64_decode(payload);
    }
    let path = resolve_path(base, uri)?;
    read_file(&path)
}

/// Decodes `%XX` percent-encoding into raw bytes.
///
/// Unlike [`crate::loader::percent_decode`] (which returns a `String` and is
/// therefore lossy for non-UTF-8 payloads) this keeps the exact byte values,
/// which is required for binary image / buffer data URIs.
fn percent_decode_bytes(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out.push((hi * 16 + lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

/// Guesses a MIME type from the URI extension or the image magic bytes.
fn guess_mime_type(uri: &str, bytes: &[u8]) -> String {
    let lower = uri.to_ascii_lowercase();
    if lower.ends_with(".png") {
        return "image/png".to_string();
    }
    if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        return "image/jpeg".to_string();
    }
    if lower.ends_with(".webp") {
        return "image/webp".to_string();
    }
    if lower.ends_with(".ktx2") {
        return "image/ktx2".to_string();
    }
    if lower.ends_with(".gif") {
        return "image/gif".to_string();
    }
    if lower.ends_with(".bmp") {
        return "image/bmp".to_string();
    }
    match image::guess_format(bytes) {
        Ok(image::ImageFormat::Png) => "image/png".to_string(),
        Ok(image::ImageFormat::Jpeg) => "image/jpeg".to_string(),
        Ok(image::ImageFormat::WebP) => "image/webp".to_string(),
        Ok(image::ImageFormat::Gif) => "image/gif".to_string(),
        Ok(image::ImageFormat::Bmp) => "image/bmp".to_string(),
        _ => "image/png".to_string(),
    }
}

/// A raw image plus its MIME type.
struct GltfImage {
    /// The encoded image bytes.
    bytes: Vec<u8>,
    /// The MIME type (`image/png`, `image/ktx2`, Ã¢â‚¬Â¦).
    mime_type: String,
}

// ---------------------------------------------------------------------------
// JSON definition structs
// ---------------------------------------------------------------------------

/// A parsed glTF node definition.
#[derive(Clone, Debug, Default)]
struct NodeDef {
    name: Option<String>,
    mesh: Option<usize>,
    camera: Option<usize>,
    skin: Option<usize>,
    light: Option<usize>,
    children: Vec<usize>,
    matrix: Option<[f32; 16]>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    weights: Option<Vec<f32>>,
    extras: Option<Value>,
}

/// A parsed glTF primitive definition.
#[derive(Clone, Debug, Default)]
struct PrimitiveDef {
    attributes: BTreeMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
    targets: Vec<BTreeMap<String, usize>>,
    draco_buffer_view: Option<usize>,
    draco_attributes: BTreeMap<String, usize>,
    extras: Option<Value>,
}

/// A parsed glTF mesh definition.
#[derive(Clone, Debug, Default)]
struct MeshDef {
    name: Option<String>,
    primitives: Vec<PrimitiveDef>,
    weights: Option<Vec<f32>>,
    extras: Option<Value>,
}

/// A parsed glTF material definition.
#[derive(Clone, Debug, Default)]
struct MaterialDef {
    name: Option<String>,
    json: Value,
}

/// A parsed glTF texture definition.
#[derive(Clone, Debug, Default)]
struct TextureDef {
    name: Option<String>,
    source: usize,
    sampler: Option<usize>,
}

/// A parsed glTF sampler definition.
#[derive(Clone, Debug, Default)]
struct SamplerDef {
    mag_filter: Option<u32>,
    min_filter: Option<u32>,
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
}

/// A parsed glTF camera definition.
#[derive(Clone, Debug)]
enum CameraProjection {
    /// A perspective projection.
    Perspective {
        yfov: f32,
        aspect_ratio: Option<f32>,
        znear: f32,
        zfar: Option<f32>,
    },
    /// An orthographic projection.
    Orthographic {
        xmag: f32,
        ymag: f32,
        znear: f32,
        zfar: f32,
    },
}

/// A parsed glTF camera definition.
#[derive(Clone, Debug)]
struct CameraDef {
    name: Option<String>,
    projection: CameraProjection,
}

/// A parsed glTF skin definition.
#[derive(Clone, Debug, Default)]
struct SkinDef {
    joints: Vec<usize>,
    inverse_bind_matrices: Option<usize>,
}

/// A parsed glTF animation channel target.
#[derive(Clone, Debug, Default)]
struct AnimationTarget {
    node: usize,
    path: String,
}

/// A parsed glTF animation sampler.
#[derive(Clone, Debug, Default)]
struct AnimationSampler {
    input: usize,
    output: usize,
    interpolation: String,
}

/// A parsed glTF animation channel.
#[derive(Clone, Debug, Default)]
struct AnimationChannel {
    sampler: usize,
    target: AnimationTarget,
}

/// A parsed glTF animation definition.
#[derive(Clone, Debug, Default)]
struct AnimationDef {
    name: Option<String>,
    channels: Vec<AnimationChannel>,
    samplers: Vec<AnimationSampler>,
}

/// A parsed glTF accessor definition.
#[derive(Clone, Debug, Default)]
struct AccessorDef {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    type_: String,
    normalized: bool,
    sparse: Option<SparseDef>,
}

/// A parsed glTF sparse accessor definition.
#[derive(Clone, Debug, Default)]
struct SparseDef {
    count: usize,
    indices_buffer_view: usize,
    indices_byte_offset: usize,
    indices_component_type: u32,
    values_buffer_view: usize,
    values_byte_offset: usize,
}

/// A parsed glTF buffer view definition.
#[derive(Clone, Debug, Default)]
struct BufferViewDef {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

/// A parsed `EXT_meshopt_compression` / `KHR_meshopt_compression` extension.
#[derive(Clone, Debug, Default)]
struct MeshoptDef {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    count: usize,
    byte_stride: usize,
    mode: String,
    filter: String,
}

// ---------------------------------------------------------------------------
// GltfParser Ã¢â‚¬â€ document-level parsing (no scene graph)
// ---------------------------------------------------------------------------

/// Document-level parser: owns the glTF document, raw JSON, buffer bytes and
/// raw images. Scene graphs are built by [`SceneBuilder`].
struct GltfParser {
    document: gltf::Document,
    json: Value,
    buffers: Vec<gltf::buffer::Data>,
    images: Vec<GltfImage>,
    draco_decoder: Option<DracoDecoder>,
    ktx2_decoder: Option<Ktx2Decoder>,
    meshopt_decoder: Option<MeshoptDecoder>,
}

impl GltfParser {
    /// Builds the complete [`GltfDocument`].
    fn build_document(&self) -> Result<GltfDocument> {
        let default_scene = self
            .document
            .default_scene()
            .map_or(0, |scene| scene.index());
        let scene_count = self.document.scenes().count();

        let mut skeletons = SkeletonStore::new();
        let mut scenes = Vec::with_capacity(scene_count);
        let mut default_textures = Vec::new();
        let mut animations = Vec::new();

        for scene_index in 0..scene_count {
            let builder = SceneBuilder::new(self, &mut skeletons);
            let (scene, textures, node_cache) = builder.build(scene_index)?;
            if scene_index == default_scene {
                default_textures = textures;
                animations = self.build_animations(&scene.world, &node_cache)?;
            }
            scenes.push(scene);
        }

        let cameras = self.build_cameras()?;
        let asset = self.asset()?;
        let user_data = self.json.get("extras").cloned().unwrap_or(Value::Null);

        Ok(GltfDocument {
            scenes,
            scene: default_scene,
            animations,
            cameras,
            textures: default_textures,
            asset,
            user_data,
            skeletons,
        })
    }

    /// Builds the animation clips.
    ///
    /// Track names use the *sanitized* node names assigned by the scene
    /// builder (so they match the objects in the default scene). When the
    /// default scene is unavailable, the raw node index is used as a
    /// fallback.
    fn build_animations(
        &self,
        world: &World,
        node_cache: &HashMap<usize, ObjectHandle>,
    ) -> Result<Vec<AnimationClip>> {
        let mut animations = Vec::new();
        let count = self
            .json
            .get("animations")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        for animation_index in 0..count {
            let animation = self.animation_def(animation_index)?;
            let name = animation
                .name
                .unwrap_or_else(|| format!("animation_{animation_index}"));
            let mut tracks = Vec::new();

            for channel in &animation.channels {
                let sampler = animation.samplers.get(channel.sampler).ok_or_else(|| {
                    LoaderError::InvalidData(format!(
                        "animation sampler {} out of range",
                        channel.sampler
                    ))
                })?;
                let times = self.accessor_f32(sampler.input)?;
                let values = self.accessor_f32(sampler.output)?;
                let item_size = self.accessor_multiplicity(sampler.output)?;
                let raw_value_size = if times.is_empty() {
                    item_size
                } else {
                    values.len() / times.len()
                };
                let (values, value_size) = if sampler.interpolation == "CUBICSPLINE" {
                    (extract_cubic_spline_vertices(&values, item_size), item_size)
                } else {
                    (values, raw_value_size)
                };
                let interpolation = match sampler.interpolation.as_str() {
                    "STEP" => InterpolateMode::Discrete,
                    "CUBICSPLINE" => InterpolateMode::Linear,
                    _ => InterpolateMode::Linear,
                };

                let node_name = node_name_for_animation(world, node_cache, channel.target.node);
                let property = path_property(&channel.target.path);

                if channel.target.path == "weights" {
                    // Upstream creates one track per mesh in the node's
                    // shallow subtree; a node without any mesh contributes no
                    // tracks at all.
                    let mut names = Vec::new();
                    if let Some(&handle) = node_cache.get(&channel.target.node) {
                        collect_morph_target_names(world, handle, &mut names);
                    }
                    for target_name in names {
                        let track_name = format!("{target_name}.{property}");
                        let track = KeyframeTrack::try_new(
                            &track_name,
                            times.clone(),
                            values.clone(),
                            value_size,
                            interpolation,
                        )
                        .map_err(|error| LoaderError::Parse(error.to_string()))?;
                        tracks.push(track);
                    }
                } else {
                    let track_name = format!("{node_name}.{property}");
                    let track = KeyframeTrack::try_new(
                        &track_name,
                        times,
                        values,
                        value_size,
                        interpolation,
                    )
                    .map_err(|error| LoaderError::Parse(error.to_string()))?;
                    tracks.push(track);
                }
            }

            animations.push(AnimationClip::new(&name).with_tracks(tracks));
        }
        Ok(animations)
    }

    /// Builds the camera payloads.
    fn build_cameras(&self) -> Result<Vec<Camera>> {
        let mut cameras = Vec::new();
        let count = self
            .json
            .get("cameras")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        for index in 0..count {
            let camera = self.camera_def(index)?;
            let mut camera = match camera.projection {
                CameraProjection::Perspective {
                    yfov,
                    aspect_ratio,
                    znear,
                    zfar,
                } => {
                    let mut camera = Camera::new_with_kind(CameraKind::Perspective {
                        fov: yfov.to_degrees(),
                        aspect: aspect_ratio.unwrap_or(1.0),
                    });
                    camera.near = if znear == 0.0 { 1.0 } else { znear };
                    camera.far = zfar.filter(|&v| v != 0.0).unwrap_or(2e6);
                    camera
                }
                CameraProjection::Orthographic {
                    xmag,
                    ymag,
                    znear,
                    zfar,
                } => {
                    let mut camera = Camera::new_with_kind(CameraKind::Orthographic {
                        left: -xmag,
                        right: xmag,
                        top: ymag,
                        bottom: -ymag,
                    });
                    camera.near = znear;
                    camera.far = zfar;
                    camera
                }
            };
            camera.update_projection_matrix();
            cameras.push(camera);
        }
        Ok(cameras)
    }

    /// Returns the asset metadata.
    fn asset(&self) -> Result<GltfAsset> {
        let asset = self.json.get("asset").ok_or_else(|| {
            LoaderError::InvalidData(
                "THREE.GLTFLoader: Unsupported asset. glTF versions >=2.0 are supported."
                    .to_string(),
            )
        })?;
        let version = asset
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if version.is_empty() || version.chars().next().is_some_and(|c| c < '2') {
            return Err(LoaderError::InvalidData(
                "THREE.GLTFLoader: Unsupported asset. glTF versions >=2.0 are supported."
                    .to_string(),
            ));
        }
        Ok(GltfAsset {
            version,
            generator: asset
                .get("generator")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            copyright: asset
                .get("copyright")
                .and_then(Value::as_str)
                .map(str::to_string),
            min_version: asset
                .get("minVersion")
                .and_then(Value::as_str)
                .map(str::to_string),
            extensions: asset.get("extensions").cloned(),
            extras: asset.get("extras").cloned(),
        })
    }

    // -- definition accessors ------------------------------------------------

    fn node_def(&self, index: usize) -> Result<NodeDef> {
        let value = self
            .json
            .get("nodes")
            .and_then(Value::as_array)
            .and_then(|nodes| nodes.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("node {index} out of range")))?;
        let mut def = NodeDef::default();
        def.name = value
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        def.mesh = value
            .get("mesh")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.camera = value
            .get("camera")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.skin = value
            .get("skin")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.children = value
            .get("children")
            .and_then(Value::as_array)
            .map(|array| {
                array
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        def.matrix = value
            .get("matrix")
            .and_then(Value::as_array)
            .and_then(|array| {
                if array.len() == 16 {
                    let mut m = [0.0f32; 16];
                    for (i, v) in array.iter().enumerate() {
                        m[i] = v.as_f64()? as f32;
                    }
                    Some(m)
                } else {
                    None
                }
            });
        def.translation = f32_array3(value.get("translation"));
        def.rotation = f32_array4(value.get("rotation"));
        def.scale = f32_array3(value.get("scale"));
        def.weights = value.get("weights").and_then(Value::as_array).map(|array| {
            array
                .iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect()
        });
        def.extras = value.get("extras").cloned();
        if let Some(light) = value
            .get("extensions")
            .and_then(|ext| ext.get(EXTENSION_KHR_LIGHTS_PUNCTUAL))
            .and_then(|light| light.get("light"))
            .and_then(Value::as_u64)
        {
            def.light = Some(light as usize);
        }
        Ok(def)
    }

    fn mesh_def(&self, index: usize) -> Result<MeshDef> {
        let value = self
            .json
            .get("meshes")
            .and_then(Value::as_array)
            .and_then(|meshes| meshes.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("mesh {index} out of range")))?;
        let mut def = MeshDef::default();
        def.name = value
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        def.weights = value.get("weights").and_then(Value::as_array).map(|array| {
            array
                .iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect()
        });
        def.extras = value.get("extras").cloned();
        if let Some(primitives) = value.get("primitives").and_then(Value::as_array) {
            for primitive in primitives {
                def.primitives.push(self.primitive_def(primitive));
            }
        }
        Ok(def)
    }

    fn primitive_def(&self, value: &Value) -> PrimitiveDef {
        let mut def = PrimitiveDef::default();
        if let Some(attributes) = value.get("attributes").and_then(Value::as_object) {
            for (semantic, accessor) in attributes {
                if let Some(index) = accessor.as_u64() {
                    def.attributes.insert(semantic.clone(), index as usize);
                }
            }
        }
        def.indices = value
            .get("indices")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.material = value
            .get("material")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.mode = value.get("mode").and_then(Value::as_u64).map(|v| v as u32);
        def.extras = value.get("extras").cloned();
        if let Some(targets) = value.get("targets").and_then(Value::as_array) {
            for target in targets {
                let mut map = BTreeMap::new();
                if let Some(attributes) = target.as_object() {
                    for (semantic, accessor) in attributes {
                        if let Some(index) = accessor.as_u64() {
                            map.insert(semantic.clone(), index as usize);
                        }
                    }
                }
                def.targets.push(map);
            }
        }
        if let Some(draco) = value
            .get("extensions")
            .and_then(|ext| ext.get(EXTENSION_KHR_DRACO_MESH_COMPRESSION))
        {
            def.draco_buffer_view = draco
                .get("bufferView")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            if let Some(attributes) = draco.get("attributes").and_then(Value::as_object) {
                for (semantic, accessor) in attributes {
                    if let Some(index) = accessor.as_u64() {
                        def.draco_attributes
                            .insert(semantic.clone(), index as usize);
                    }
                }
            }
        }
        def
    }

    fn material_def(&self, index: usize) -> Result<MaterialDef> {
        let value = self
            .json
            .get("materials")
            .and_then(Value::as_array)
            .and_then(|materials| materials.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("material {index} out of range")))?;
        Ok(MaterialDef {
            name: value
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string),
            json: value.clone(),
        })
    }

    fn texture_def(&self, index: usize) -> Result<TextureDef> {
        let value = self
            .json
            .get("textures")
            .and_then(Value::as_array)
            .and_then(|textures| textures.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("texture {index} out of range")))?;
        let source = value.get("source").and_then(Value::as_u64).ok_or_else(|| {
            LoaderError::InvalidData(format!("texture {index} is missing a source"))
        })? as usize;
        Ok(TextureDef {
            name: value
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string),
            source,
            sampler: value
                .get("sampler")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
        })
    }

    fn sampler_def(&self, index: usize) -> Result<SamplerDef> {
        let value = self
            .json
            .get("samplers")
            .and_then(Value::as_array)
            .and_then(|samplers| samplers.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("sampler {index} out of range")))?;
        Ok(SamplerDef {
            mag_filter: value
                .get("magFilter")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            min_filter: value
                .get("minFilter")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            wrap_s: value.get("wrapS").and_then(Value::as_u64).map(|v| v as u32),
            wrap_t: value.get("wrapT").and_then(Value::as_u64).map(|v| v as u32),
        })
    }

    fn camera_def(&self, index: usize) -> Result<CameraDef> {
        let value = self
            .json
            .get("cameras")
            .and_then(Value::as_array)
            .and_then(|cameras| cameras.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("camera {index} out of range")))?;
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        let type_ = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| LoaderError::InvalidData(format!("camera {index} is missing a type")))?;
        let projection = match type_ {
            "perspective" => {
                let params = value.get("perspective").ok_or_else(|| {
                    LoaderError::InvalidData(format!(
                        "camera {index} is missing perspective parameters"
                    ))
                })?;
                CameraProjection::Perspective {
                    yfov: params.get("yfov").and_then(Value::as_f64).ok_or_else(|| {
                        LoaderError::InvalidData("perspective camera is missing yfov".to_string())
                    })? as f32,
                    aspect_ratio: params
                        .get("aspectRatio")
                        .and_then(Value::as_f64)
                        .map(|v| v as f32),
                    znear: params.get("znear").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    zfar: params.get("zfar").and_then(Value::as_f64).map(|v| v as f32),
                }
            }
            "orthographic" => {
                let params = value.get("orthographic").ok_or_else(|| {
                    LoaderError::InvalidData(format!(
                        "camera {index} is missing orthographic parameters"
                    ))
                })?;
                CameraProjection::Orthographic {
                    xmag: params.get("xmag").and_then(Value::as_f64).ok_or_else(|| {
                        LoaderError::InvalidData("orthographic camera is missing xmag".to_string())
                    })? as f32,
                    ymag: params.get("ymag").and_then(Value::as_f64).ok_or_else(|| {
                        LoaderError::InvalidData("orthographic camera is missing ymag".to_string())
                    })? as f32,
                    znear: params.get("znear").and_then(Value::as_f64).ok_or_else(|| {
                        LoaderError::InvalidData("orthographic camera is missing znear".to_string())
                    })? as f32,
                    zfar: params.get("zfar").and_then(Value::as_f64).ok_or_else(|| {
                        LoaderError::InvalidData("orthographic camera is missing zfar".to_string())
                    })? as f32,
                }
            }
            other => {
                return Err(LoaderError::InvalidData(format!(
                    "THREE.GLTFLoader: Unknown camera type: {other}"
                )));
            }
        };
        Ok(CameraDef { name, projection })
    }

    fn skin_def(&self, index: usize) -> Result<SkinDef> {
        let value = self
            .json
            .get("skins")
            .and_then(Value::as_array)
            .and_then(|skins| skins.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("skin {index} out of range")))?;
        let joints = value
            .get("joints")
            .and_then(Value::as_array)
            .map(|array| {
                array
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        let inverse_bind_matrices = value
            .get("inverseBindMatrices")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        Ok(SkinDef {
            joints,
            inverse_bind_matrices,
        })
    }

    fn animation_def(&self, index: usize) -> Result<AnimationDef> {
        let value = self
            .json
            .get("animations")
            .and_then(Value::as_array)
            .and_then(|animations| animations.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("animation {index} out of range")))?;
        let mut def = AnimationDef::default();
        def.name = value
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(samplers) = value.get("samplers").and_then(Value::as_array) {
            for sampler in samplers {
                def.samplers.push(AnimationSampler {
                    input: sampler
                        .get("input")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidData(
                                "animation sampler is missing input".to_string(),
                            )
                        })? as usize,
                    output: sampler
                        .get("output")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidData(
                                "animation sampler is missing output".to_string(),
                            )
                        })? as usize,
                    interpolation: sampler
                        .get("interpolation")
                        .and_then(Value::as_str)
                        .unwrap_or("LINEAR")
                        .to_string(),
                });
            }
        }
        if let Some(channels) = value.get("channels").and_then(Value::as_array) {
            for channel in channels {
                let target = channel.get("target").ok_or_else(|| {
                    LoaderError::InvalidData("animation channel is missing target".to_string())
                })?;
                def.channels.push(AnimationChannel {
                    sampler: channel
                        .get("sampler")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidData(
                                "animation channel is missing sampler".to_string(),
                            )
                        })? as usize,
                    target: AnimationTarget {
                        node: target.get("node").and_then(Value::as_u64).ok_or_else(|| {
                            LoaderError::InvalidData(
                                "animation channel target is missing node".to_string(),
                            )
                        })? as usize,
                        path: target
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    },
                });
            }
        }
        Ok(def)
    }

    fn accessor_def(&self, index: usize) -> Result<AccessorDef> {
        let value = self
            .json
            .get("accessors")
            .and_then(Value::as_array)
            .and_then(|accessors| accessors.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("accessor {index} out of range")))?;
        let mut def = AccessorDef::default();
        def.buffer_view = value
            .get("bufferView")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        def.byte_offset = value.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        def.component_type = value
            .get("componentType")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                LoaderError::InvalidData(format!("accessor {index} is missing componentType"))
            })? as u32;
        def.count =
            value.get("count").and_then(Value::as_u64).ok_or_else(|| {
                LoaderError::InvalidData(format!("accessor {index} is missing count"))
            })? as usize;
        def.type_ = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| LoaderError::InvalidData(format!("accessor {index} is missing type")))?
            .to_string();
        def.normalized = value
            .get("normalized")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(sparse) = value.get("sparse") {
            let indices = sparse.get("indices").ok_or_else(|| {
                LoaderError::InvalidData(format!("accessor {index} sparse is missing indices"))
            })?;
            let values = sparse.get("values").ok_or_else(|| {
                LoaderError::InvalidData(format!("accessor {index} sparse is missing values"))
            })?;
            def.sparse = Some(SparseDef {
                count: sparse.get("count").and_then(Value::as_u64).unwrap_or(0) as usize,
                indices_buffer_view: indices
                    .get("bufferView")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        LoaderError::InvalidData(
                            "sparse indices are missing bufferView".to_string(),
                        )
                    })? as usize,
                indices_byte_offset: indices
                    .get("byteOffset")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                indices_component_type: indices
                    .get("componentType")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        LoaderError::InvalidData(
                            "sparse indices are missing componentType".to_string(),
                        )
                    })? as u32,
                values_buffer_view: values
                    .get("bufferView")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        LoaderError::InvalidData("sparse values are missing bufferView".to_string())
                    })? as usize,
                values_byte_offset: values
                    .get("byteOffset")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
            });
        }
        Ok(def)
    }

    fn buffer_view_def(&self, index: usize) -> Result<BufferViewDef> {
        let value = self
            .json
            .get("bufferViews")
            .and_then(Value::as_array)
            .and_then(|views| views.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("bufferView {index} out of range")))?;
        Ok(BufferViewDef {
            buffer: value.get("buffer").and_then(Value::as_u64).ok_or_else(|| {
                LoaderError::InvalidData(format!("bufferView {index} is missing buffer"))
            })? as usize,
            byte_offset: value.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize,
            byte_length: value
                .get("byteLength")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    LoaderError::InvalidData(format!("bufferView {index} is missing byteLength"))
                })? as usize,
            byte_stride: value
                .get("byteStride")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
        })
    }

    fn buffer_view_meshopt(&self, index: usize) -> Result<Option<MeshoptDef>> {
        let value = self
            .json
            .get("bufferViews")
            .and_then(Value::as_array)
            .and_then(|views| views.get(index))
            .ok_or_else(|| LoaderError::InvalidData(format!("bufferView {index} out of range")))?;
        for extension in [
            EXTENSION_EXT_MESHOPT_COMPRESSION,
            EXTENSION_KHR_MESHOPT_COMPRESSION,
        ] {
            if let Some(ext) = value.get("extensions").and_then(|ext| ext.get(extension)) {
                return Ok(Some(MeshoptDef {
                    buffer: ext.get("buffer").and_then(Value::as_u64).ok_or_else(|| {
                        LoaderError::InvalidData("meshopt extension is missing buffer".to_string())
                    })? as usize,
                    byte_offset: ext.get("byteOffset").and_then(Value::as_u64).unwrap_or(0)
                        as usize,
                    byte_length: ext
                        .get("byteLength")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidData(
                                "meshopt extension is missing byteLength".to_string(),
                            )
                        })? as usize,
                    count: ext.get("count").and_then(Value::as_u64).ok_or_else(|| {
                        LoaderError::InvalidData("meshopt extension is missing count".to_string())
                    })? as usize,
                    byte_stride: ext
                        .get("byteStride")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidData(
                                "meshopt extension is missing byteStride".to_string(),
                            )
                        })? as usize,
                    mode: ext
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    filter: ext
                        .get("filter")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                }));
            }
        }
        Ok(None)
    }

    // -- binary access -------------------------------------------------------

    /// Returns the bytes of a buffer view, decoding Meshopt compression when
    /// the extension is present.
    fn buffer_view_data(&self, index: usize) -> Result<Cow<'_, [u8]>> {
        let view = self.buffer_view_def(index)?;
        if let Some(meshopt) = self.buffer_view_meshopt(index)? {
            let decoder = self.meshopt_decoder.as_ref().ok_or_else(|| {
                LoaderError::UnsupportedFeature(EXTENSION_EXT_MESHOPT_COMPRESSION.to_string())
            })?;
            let buffer = self.buffers.get(meshopt.buffer).ok_or_else(|| {
                LoaderError::InvalidData(format!("meshopt buffer {} out of range", meshopt.buffer))
            })?;
            let start = meshopt.byte_offset;
            let end = start + meshopt.byte_length;
            if end > buffer.len() {
                return Err(LoaderError::InvalidData(
                    "THREE.GLTFLoader: meshopt bufferView out of range.".to_string(),
                ));
            }
            let decoded = decoder.decode(
                meshopt.count,
                meshopt.byte_stride,
                &buffer[start..end],
                &meshopt.mode,
                &meshopt.filter,
            )?;
            return Ok(Cow::Owned(decoded));
        }
        let buffer = self.buffers.get(view.buffer).ok_or_else(|| {
            LoaderError::InvalidData(format!("buffer {} out of range", view.buffer))
        })?;
        let start = view.byte_offset;
        let end = start + view.byte_length;
        if end > buffer.len() {
            return Err(LoaderError::BufferLength {
                buffer: view.buffer,
                expected: end,
                actual: buffer.len(),
            });
        }
        Ok(Cow::Borrowed(&buffer[start..end]))
    }

    /// Reads an accessor into a typed [`Attribute`].
    fn read_accessor(&self, index: usize) -> Result<Attribute> {
        let def = self.accessor_def(index)?;
        let item_size = type_multiplicity(&def.type_)?;
        let component_size = component_size(def.component_type);
        let element_size = component_size * item_size;
        let count = def.count;

        if def.buffer_view.is_none() && def.sparse.is_none() {
            return Ok(zero_attribute(
                def.component_type,
                item_size,
                count,
                def.normalized,
            ));
        }

        let mut bytes = vec![0u8; count * element_size];
        if let Some(view_index) = def.buffer_view {
            let view = self.buffer_view_def(view_index)?;
            let view_data = self.buffer_view_data(view_index)?;
            let byte_offset = def.byte_offset;
            match view.byte_stride {
                Some(stride) if stride != element_size => {
                    for i in 0..count {
                        let src = byte_offset + i * stride;
                        let dst = i * element_size;
                        if src + element_size > view_data.len() {
                            return Err(LoaderError::InvalidData(
                                "THREE.GLTFLoader: accessor out of range.".to_string(),
                            ));
                        }
                        bytes[dst..dst + element_size]
                            .copy_from_slice(&view_data[src..src + element_size]);
                    }
                }
                _ => {
                    let len = count * element_size;
                    if byte_offset + len > view_data.len() {
                        return Err(LoaderError::InvalidData(
                            "THREE.GLTFLoader: accessor out of range.".to_string(),
                        ));
                    }
                    bytes.copy_from_slice(&view_data[byte_offset..byte_offset + len]);
                }
            }
        }

        if let Some(sparse) = &def.sparse {
            let indices = self.read_sparse_indices(sparse)?;
            let values = self.read_sparse_values(sparse, def.component_type, item_size)?;
            for (i, &vertex) in indices.iter().enumerate() {
                let dst = vertex * element_size;
                let src = i * element_size;
                if dst + element_size > bytes.len() {
                    return Err(LoaderError::InvalidData(
                        "THREE.GLTFLoader: sparse accessor index out of range.".to_string(),
                    ));
                }
                bytes[dst..dst + element_size].copy_from_slice(&values[src..src + element_size]);
            }
        }

        Ok(bytes_to_attribute(
            &bytes,
            def.component_type,
            item_size,
            def.normalized,
        ))
    }

    /// Reads the index buffer of a primitive.
    fn read_index_accessor(&self, index: usize) -> Result<IndexArray> {
        let def = self.accessor_def(index)?;
        let attribute = self.read_accessor(index)?;
        let values: Vec<u32> = match &attribute {
            Attribute::U8(a) => a.array.iter().map(|&v| u32::from(v)).collect(),
            Attribute::U16(a) => a.array.iter().map(|&v| u32::from(v)).collect(),
            Attribute::U32(a) => a.array.clone(),
            Attribute::I8(a) => a.array.iter().map(|&v| v as u32).collect(),
            Attribute::I16(a) => a.array.iter().map(|&v| v as u32).collect(),
            Attribute::I32(a) => a.array.iter().map(|&v| v as u32).collect(),
            _ => {
                return Err(LoaderError::InvalidData(
                    "THREE.GLTFLoader: index accessor must be an integer type.".to_string(),
                ));
            }
        };
        if def.component_type == 5125 {
            Ok(IndexArray::U32(BufferAttribute::new(values, 1)))
        } else {
            Ok(IndexArray::U16(BufferAttribute::new(
                values.iter().map(|&v| v as u16).collect(),
                1,
            )))
        }
    }

    /// Reads an accessor as a flat `f32` array (used by animations).
    ///
    /// Normalized accessors are scaled by the KHR_mesh_quantization factor.
    fn accessor_f32(&self, index: usize) -> Result<Vec<f32>> {
        let def = self.accessor_def(index)?;
        let attribute = self.read_accessor(index)?;
        let mut values = match attribute {
            Attribute::F32(a) => a.array,
            Attribute::U8(a) => a.array.iter().map(|&v| f32::from(v)).collect(),
            Attribute::U16(a) => a.array.iter().map(|&v| f32::from(v)).collect(),
            Attribute::U32(a) => a.array.iter().map(|&v| v as f32).collect(),
            Attribute::I8(a) => a.array.iter().map(|&v| v as f32).collect(),
            Attribute::I16(a) => a.array.iter().map(|&v| v as f32).collect(),
            Attribute::I32(a) => a.array.iter().map(|&v| v as f32).collect(),
            _ => Vec::new(),
        };
        if def.normalized {
            if let Some(scale) = normalized_component_scale(def.component_type) {
                for value in &mut values {
                    *value *= scale;
                }
            }
        }
        Ok(values)
    }

    /// Returns the number of components of an accessor (`SCALAR` Ã¢â€ â€™ 1, Ã¢â‚¬Â¦).
    fn accessor_multiplicity(&self, index: usize) -> Result<usize> {
        let def = self.accessor_def(index)?;
        type_multiplicity(&def.type_)
    }

    fn read_sparse_indices(&self, sparse: &SparseDef) -> Result<Vec<usize>> {
        let view = self.buffer_view_def(sparse.indices_buffer_view)?;
        let data = self.buffer_view_data(sparse.indices_buffer_view)?;
        let start = sparse.indices_byte_offset;
        let count = sparse.count;
        let mut indices = Vec::with_capacity(count);
        match sparse.indices_component_type {
            5121 => {
                for i in 0..count {
                    let offset = start + i;
                    if offset >= data.len() {
                        return Err(LoaderError::InvalidData(
                            "sparse indices out of range.".to_string(),
                        ));
                    }
                    indices.push(data[offset] as usize);
                }
            }
            5123 => {
                for i in 0..count {
                    let offset = start + i * 2;
                    if offset + 2 > data.len() {
                        return Err(LoaderError::InvalidData(
                            "sparse indices out of range.".to_string(),
                        ));
                    }
                    indices.push(u16::from_le_bytes([data[offset], data[offset + 1]]) as usize);
                }
            }
            5125 => {
                for i in 0..count {
                    let offset = start + i * 4;
                    if offset + 4 > data.len() {
                        return Err(LoaderError::InvalidData(
                            "sparse indices out of range.".to_string(),
                        ));
                    }
                    indices.push(u32::from_le_bytes([
                        data[offset],
                        data[offset + 1],
                        data[offset + 2],
                        data[offset + 3],
                    ]) as usize);
                }
            }
            other => {
                return Err(LoaderError::InvalidData(format!(
                    "THREE.GLTFLoader: unsupported sparse index component type {other}."
                )));
            }
        }
        let _ = view;
        Ok(indices)
    }

    fn read_sparse_values(
        &self,
        sparse: &SparseDef,
        component_type: u32,
        item_size: usize,
    ) -> Result<Vec<u8>> {
        let data = self.buffer_view_data(sparse.values_buffer_view)?;
        let component_size = component_size(component_type);
        let element_size = component_size * item_size;
        let start = sparse.values_byte_offset;
        let len = sparse.count * element_size;
        if start + len > data.len() {
            return Err(LoaderError::InvalidData(
                "THREE.GLTFLoader: sparse values out of range.".to_string(),
            ));
        }
        Ok(data[start..start + len].to_vec())
    }
}

// ---------------------------------------------------------------------------
// SceneBuilder Ã¢â‚¬â€ per-scene graph construction
// ---------------------------------------------------------------------------

/// Material flags that force a per-primitive material clone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct MaterialFlags {
    vertex_colors: bool,
    flat_shading: bool,
    derivative_tangents: bool,
}

/// The renderable kind of a primitive, selecting the material class.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
enum MaterialKind {
    /// Triangles (the glTF default).
    #[default]
    Triangle,
    /// Lines (`GL_LINES`, `GL_LINE_STRIP`, `GL_LINE_LOOP`).
    Line,
    /// Points (`GL_POINTS`).
    Point,
}

impl MaterialKind {
    /// Maps a glTF primitive mode to a [`MaterialKind`].
    #[must_use]
    pub fn from_mode(mode: Option<u32>) -> Self {
        match mode.unwrap_or(4) {
            0 => Self::Point,
            1..=3 => Self::Line,
            _ => Self::Triangle,
        }
    }
}

/// Builds one glTF scene into a [`World`].
struct SceneBuilder<'p, 's> {
    parser: &'p GltfParser,
    skeletons: &'s mut SkeletonStore,
    world: World,
    node_cache: HashMap<usize, ObjectHandle>,
    mesh_object_cache: HashMap<usize, ObjectHandle>,
    camera_object_cache: HashMap<usize, ObjectHandle>,
    light_object_cache: HashMap<usize, ObjectHandle>,
    mesh_refs: HashMap<usize, (u32, u32)>,
    camera_refs: HashMap<usize, (u32, u32)>,
    light_refs: HashMap<usize, (u32, u32)>,
    primitive_cache: HashMap<String, BufferGeometry>,
    texture_cache: HashMap<String, TextureHandle>,
    material_cache: HashMap<(Option<usize>, MaterialFlags, MaterialKind), MaterialHandle>,
    node_names_used: HashMap<String, u32>,
    textures: Vec<TextureHandle>,
    bone_nodes: HashSet<usize>,
    /// Mesh definitions marked `isSkinnedMesh` by a node's `skin` reference
    /// (upstream `_markDefs`).
    skinned_mesh_defs: HashSet<usize>,
    /// Geometry handles of meshes that upstream would instantiate as a
    /// `SkinnedMesh` (skinned mesh definition + `skinIndex` / `skinWeight`
    /// attributes). Shared by every instance of the mesh definition.
    skinned_geometries: HashSet<GeometryHandle>,
    /// Skeleton cache, one entry per glTF skin index (upstream
    /// `getDependency('skin', index)`).
    skin_cache: HashMap<usize, SkeletonHandle>,
    /// Nodes whose full `load_node` (children + skin binding) has completed
    /// (upstream `getDependency('node', index)` cache).
    loaded_nodes: HashSet<usize>,
}

impl<'p, 's> SceneBuilder<'p, 's> {
    /// Creates a new builder for the given parser.
    fn new(parser: &'p GltfParser, skeletons: &'s mut SkeletonStore) -> Self {
        let mut bone_nodes = HashSet::new();
        if let Some(skins) = parser.json.get("skins").and_then(Value::as_array) {
            for skin in skins {
                if let Some(joints) = skin.get("joints").and_then(Value::as_array) {
                    for joint in joints.iter().filter_map(Value::as_u64) {
                        bone_nodes.insert(joint as usize);
                    }
                }
            }
        }

        // `_markDefs`: a mesh definition referenced by a node carrying a
        // `skin` is instantiated as a `SkinnedMesh` for *every* node that
        // references it.
        let mut skinned_mesh_defs = HashSet::new();
        if let Some(nodes) = parser.json.get("nodes").and_then(Value::as_array) {
            for node in nodes {
                if node.get("skin").and_then(Value::as_u64).is_some() {
                    if let Some(mesh) = node.get("mesh").and_then(Value::as_u64) {
                        skinned_mesh_defs.insert(mesh as usize);
                    }
                }
            }
        }

        let mut mesh_refs = HashMap::new();
        let mut camera_refs = HashMap::new();
        let mut light_refs = HashMap::new();
        if let Some(nodes) = parser.json.get("nodes").and_then(Value::as_array) {
            for node in nodes {
                if let Some(mesh) = node.get("mesh").and_then(Value::as_u64) {
                    mesh_refs.entry(mesh as usize).or_insert((0, 0)).0 += 1;
                }
                if let Some(camera) = node.get("camera").and_then(Value::as_u64) {
                    camera_refs.entry(camera as usize).or_insert((0, 0)).0 += 1;
                }
                if let Some(light) = node
                    .get("extensions")
                    .and_then(|ext| ext.get(EXTENSION_KHR_LIGHTS_PUNCTUAL))
                    .and_then(|light| light.get("light"))
                    .and_then(Value::as_u64)
                {
                    light_refs.entry(light as usize).or_insert((0, 0)).0 += 1;
                }
            }
        }

        Self {
            parser,
            skeletons,
            world: World::new(),
            node_cache: HashMap::new(),
            mesh_object_cache: HashMap::new(),
            camera_object_cache: HashMap::new(),
            light_object_cache: HashMap::new(),
            mesh_refs,
            camera_refs,
            light_refs,
            primitive_cache: HashMap::new(),
            texture_cache: HashMap::new(),
            material_cache: HashMap::new(),
            node_names_used: HashMap::new(),
            textures: Vec::new(),
            bone_nodes,
            skinned_mesh_defs,
            skinned_geometries: HashSet::new(),
            skin_cache: HashMap::new(),
            loaded_nodes: HashSet::new(),
        }
    }

    /// Builds the scene and returns it together with its texture handles and
    /// node cache.
    fn build(
        mut self,
        scene_index: usize,
    ) -> Result<(Scene, Vec<TextureHandle>, HashMap<usize, ObjectHandle>)> {
        let scene_def = self
            .parser
            .json
            .get("scenes")
            .and_then(Value::as_array)
            .and_then(|scenes| scenes.get(scene_index))
            .ok_or_else(|| LoaderError::InvalidData(format!("scene {scene_index} out of range")))?;
        let root = self.world.insert_object(Object3D::new());
        if let Some(scene_name) = scene_def.get("name").and_then(Value::as_str) {
            let name = create_unique_name(scene_name, &mut self.node_names_used);
            if let Some(object) = self.world.object_mut(root) {
                object.name = name;
            }
        }
        let node_ids: Vec<usize> = scene_def
            .get("nodes")
            .and_then(Value::as_array)
            .map(|nodes| {
                nodes
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        // Create the mesh objects before the rest of the scene graph. The mesh
        // arena is indexed by object dense index (the
        // `MeshHandle::index() == ObjectHandle::index()` invariant), so
        // creating the meshes first keeps the arena at one payload per mesh
        // plus the root padding instead of one payload per scene object. The
        // main pass reuses the cached mesh objects (`load_mesh`).
        self.precreate_meshes(&node_ids)?;
        for node_index in node_ids {
            let node = self.load_node(node_index)?;
            object3d::add(&mut self.world.objects, root, node);
        }

        let SceneBuilder {
            world,
            textures,
            node_cache,
            ..
        } = self;
        let mut scene = Scene {
            world,
            background: None,
            environment: None,
            fog: None,
            override_material: None,
            auto_update: true,
        };
        scene.update_matrix_world(true);
        Ok((scene, textures, node_cache))
    }

    /// Creates the mesh objects for every scene-reachable mesh node before the
    /// scene graph is built.
    ///
    /// `insert_mesh_object` pads `World::meshes` so the payload lands at the
    /// object's dense index (the `MeshHandle::index() == ObjectHandle::index()`
    /// invariant that `From<MeshHandle> for ObjectHandle` relies on). Loading
    /// the meshes first therefore keeps the arena at one payload per mesh plus
    /// the root padding, instead of one payload per scene object (bones,
    /// empty nodes, groups). The main pass reuses the cached mesh objects via
    /// `load_mesh` / `mesh_object_cache`; shared-mesh cloning still happens in
    /// `create_node_mesh`.
    fn precreate_meshes(&mut self, roots: &[usize]) -> Result<()> {
        let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
        let mut visited = HashSet::new();
        while let Some(node_index) = stack.pop() {
            if !visited.insert(node_index) {
                continue;
            }
            let node = self.parser.node_def(node_index)?;
            // A joint node is instantiated as a `Bone`; upstream ignores its
            // mesh / camera / light, so there is nothing to pre-create.
            if !self.bone_nodes.contains(&node_index)
                && let Some(mesh_index) = node.mesh
            {
                self.load_mesh(mesh_index)?;
            }
            stack.extend(node.children.iter().rev().copied());
        }
        Ok(())
    }

    // -- nodes ---------------------------------------------------------------

    fn load_node(&mut self, node_index: usize) -> Result<ObjectHandle> {
        // Upstream caches the full `loadNode` promise in the dependency cache;
        // `node_cache` only holds the shallow object (joints are loaded
        // shallow by `load_skin` before the scene graph reaches them).
        if self.loaded_nodes.contains(&node_index) {
            return self.node_cache.get(&node_index).copied().ok_or_else(|| {
                LoaderError::InvalidData(format!("node {node_index} out of range"))
            });
        }
        let node = self.parser.node_def(node_index)?;
        let handle = self.load_node_shallow(node_index)?;
        self.loaded_nodes.insert(node_index);

        // Upstream binds the skeleton *before* the child nodes are added, so
        // the traverse only visits the objects created by `_loadNodeShallow`.
        if let Some(skin_index) = node.skin {
            let skeleton = self.load_skin(skin_index)?;
            self.bind_skin(handle, skeleton);
        }

        for child_index in node.children {
            let child = self.load_node(child_index)?;
            object3d::add(&mut self.world.objects, handle, child);
        }
        Ok(handle)
    }

    fn load_node_shallow(&mut self, node_index: usize) -> Result<ObjectHandle> {
        if let Some(&handle) = self.node_cache.get(&node_index) {
            return Ok(handle);
        }
        let node = self.parser.node_def(node_index)?;
        let node_name = match &node.name {
            Some(name) => create_unique_name(name, &mut self.node_names_used),
            None => String::new(),
        };

        let mut objects: Vec<ObjectHandle> = Vec::new();
        if let Some(mesh_index) = node.mesh {
            objects.push(self.create_node_mesh(mesh_index)?);
        }
        if let Some(camera_index) = node.camera {
            objects.push(self.create_node_camera(camera_index)?);
        }
        if let Some(light_index) = node.light {
            objects.push(self.create_node_light(light_index)?);
        }

        let is_bone = self.bone_nodes.contains(&node_index);
        let handle = if is_bone {
            self.world
                .insert_object(Object3D::with_kind(ObjectKind::Bone))
        } else if objects.len() > 1 {
            let group = self
                .world
                .insert_object(Object3D::with_kind(ObjectKind::Group));
            for object in &objects {
                object3d::add(&mut self.world.objects, group, *object);
            }
            group
        } else if objects.len() == 1 {
            objects[0]
        } else {
            self.world.insert_object(Object3D::new())
        };

        if let Some(object) = self.world.object_mut(handle) {
            if node.name.is_some() {
                object.name = node_name;
            }
            if let Some(matrix) = node.matrix {
                let matrix = Matrix4::from_slice(&matrix);
                object.apply_matrix4(&matrix);
            } else {
                if let Some(translation) = node.translation {
                    object.position = Vector3::new(translation[0], translation[1], translation[2]);
                }
                if let Some(rotation) = node.rotation {
                    object.quaternion = Quaternion::from_array(&rotation);
                }
                if let Some(scale) = node.scale {
                    object.scale = Vector3::new(scale[0], scale[1], scale[2]);
                }
            }
        }

        // `createNodeMesh`: node-level `weights` override the mesh-level
        // weights on every mesh in the node's (shallow) subtree.
        if let Some(weights) = &node.weights {
            apply_node_weights(&mut self.world, handle, weights);
        }

        self.node_cache.insert(node_index, handle);
        Ok(handle)
    }

    fn create_node_mesh(&mut self, mesh_index: usize) -> Result<ObjectHandle> {
        let mesh = self.load_mesh(mesh_index)?;
        let (refs, uses) = {
            let entry = self.mesh_refs.entry(mesh_index).or_insert((0, 0));
            (entry.0, entry.1)
        };
        if refs <= 1 {
            return Ok(mesh);
        }
        let clone = clone_object_subtree(&mut self.world, mesh);
        let name = self
            .world
            .object(clone)
            .map_or_else(String::new, |object| object.name.clone());
        self.mesh_refs.entry(mesh_index).or_insert((0, 0)).1 += 1;
        if let Some(object) = self.world.object_mut(clone) {
            object.name = format!("{name}_instance_{uses}");
        }
        Ok(clone)
    }

    fn create_node_camera(&mut self, camera_index: usize) -> Result<ObjectHandle> {
        let camera = self.load_camera(camera_index)?;
        let (refs, uses) = {
            let entry = self.camera_refs.entry(camera_index).or_insert((0, 0));
            (entry.0, entry.1)
        };
        if refs <= 1 {
            return Ok(camera);
        }
        let clone = clone_object_subtree(&mut self.world, camera);
        let name = self
            .world
            .object(clone)
            .map_or_else(String::new, |object| object.name.clone());
        self.camera_refs.entry(camera_index).or_insert((0, 0)).1 += 1;
        if let Some(object) = self.world.object_mut(clone) {
            object.name = format!("{name}_instance_{uses}");
        }
        Ok(clone)
    }

    fn create_node_light(&mut self, light_index: usize) -> Result<ObjectHandle> {
        let light = self.load_light(light_index)?;
        let (refs, uses) = {
            let entry = self.light_refs.entry(light_index).or_insert((0, 0));
            (entry.0, entry.1)
        };
        if refs <= 1 {
            return Ok(light);
        }
        let clone = clone_object_subtree(&mut self.world, light);
        let name = self
            .world
            .object(clone)
            .map_or_else(String::new, |object| object.name.clone());
        self.light_refs.entry(light_index).or_insert((0, 0)).1 += 1;
        if let Some(object) = self.world.object_mut(clone) {
            object.name = format!("{name}_instance_{uses}");
        }
        Ok(clone)
    }

    // -- meshes --------------------------------------------------------------

    fn load_mesh(&mut self, mesh_index: usize) -> Result<ObjectHandle> {
        if let Some(&handle) = self.mesh_object_cache.get(&mesh_index) {
            return Ok(handle);
        }
        let mesh_def = self.parser.mesh_def(mesh_index)?;
        let mut mesh_objects = Vec::with_capacity(mesh_def.primitives.len());
        for (primitive_index, primitive) in mesh_def.primitives.iter().enumerate() {
            let geometry_handle =
                self.load_primitive_geometry(mesh_index, primitive_index, primitive)?;
            let flags = {
                let geometry = self
                    .world
                    .geometry::<BufferGeometry>(geometry_handle)
                    .ok_or_else(|| {
                        LoaderError::InvalidData(
                            "geometry handle is not a BufferGeometry".to_string(),
                        )
                    })?;
                MaterialFlags {
                    vertex_colors: geometry.has_attribute("color"),
                    flat_shading: !geometry.has_attribute("normal"),
                    derivative_tangents: !geometry.has_attribute("tangent"),
                }
            };
            let material = self.load_material(
                primitive.material,
                flags,
                MaterialKind::from_mode(primitive.mode),
            )?;
            // `Mesh.updateMorphTargets()` is only invoked when the geometry
            // actually has morph attributes (`Object.keys(morphAttributes)`).
            let morph_count = self
                .world
                .geometry::<BufferGeometry>(geometry_handle)
                .filter(|geometry| !geometry.morph_attributes.is_empty())
                .and_then(|geometry| geometry.morph_attributes.values().next())
                .map(Vec::len);
            let (object, mesh_handle) =
                create_mesh_object(&mut self.world, geometry_handle, material);
            if let Some(mesh) = self.world.mesh_mut(mesh_handle) {
                update_morph_targets_from_def(mesh, &mesh_def, morph_count);
            }
            // `_markDefs` + `loadMesh`: a skinned mesh definition is
            // instantiated as a `SkinnedMesh` (and its weights normalized)
            // only when the geometry carries the skinning attributes.
            if self.skinned_mesh_defs.contains(&mesh_index) {
                let has_skinning_attributes = self
                    .world
                    .geometry::<BufferGeometry>(geometry_handle)
                    .is_some_and(|geometry| {
                        geometry.has_attribute("skinIndex") && geometry.has_attribute("skinWeight")
                    });
                if has_skinning_attributes {
                    self.skinned_geometries.insert(geometry_handle);
                } else {
                    log::warn!(
                        "THREE.GLTFLoader: Missing skinIndex or skinWeight attributes. \
                         Skinning disabled."
                    );
                }
            }
            if let Some(object) = self.world.object_mut(object) {
                object.name = create_unique_name(
                    mesh_def
                        .name
                        .as_deref()
                        .unwrap_or(&format!("mesh_{mesh_index}")),
                    &mut self.node_names_used,
                );
            }
            mesh_objects.push(object);
        }

        let handle = if mesh_objects.len() == 1 {
            mesh_objects[0]
        } else {
            let group = self
                .world
                .insert_object(Object3D::with_kind(ObjectKind::Group));
            for object in &mesh_objects {
                object3d::add(&mut self.world.objects, group, *object);
            }
            group
        };
        self.mesh_object_cache.insert(mesh_index, handle);
        Ok(handle)
    }

    fn load_primitive_geometry(
        &mut self,
        mesh_index: usize,
        primitive_index: usize,
        primitive: &PrimitiveDef,
    ) -> Result<GeometryHandle> {
        let _ = primitive_index;
        let key = create_primitive_key(primitive);
        if let Some(geometry) = self.primitive_cache.get(&key) {
            let geometry = geometry.clone();
            return Ok(self.world.insert_geometry(geometry));
        }

        let mut geometry = BufferGeometry::new();
        if let Some(buffer_view) = primitive.draco_buffer_view {
            let decoder = self
                .parser
                .draco_decoder
                .as_ref()
                .ok_or_else(draco_unsupported)?;
            let bytes = self.parser.buffer_view_data(buffer_view)?.into_owned();
            geometry = decoder.decode(&bytes, &primitive.draco_attributes)?;
            self.add_primitive_attributes(&mut geometry, primitive)?;
        } else {
            self.add_primitive_attributes(&mut geometry, primitive)?;
        }

        match primitive.mode {
            Some(5) => to_triangles_draw_mode(&mut geometry, true)?,
            Some(6) => to_triangles_draw_mode(&mut geometry, false)?,
            _ => {}
        }

        // `SkinnedMesh.normalizeSkinWeights()` runs once per skinned mesh
        // creation; normalizing before the primitive cache stores the geometry
        // keeps every instance (and the cached copy) consistent.
        if self.skinned_mesh_defs.contains(&mesh_index)
            && geometry.has_attribute("skinIndex")
            && geometry.has_attribute("skinWeight")
        {
            normalize_skin_weights(&mut geometry);
        }

        self.primitive_cache.insert(key, geometry.clone());
        Ok(self.world.insert_geometry(geometry))
    }

    fn add_primitive_attributes(
        &mut self,
        geometry: &mut BufferGeometry,
        primitive: &PrimitiveDef,
    ) -> Result<()> {
        for (semantic, accessor_index) in &primitive.attributes {
            let name = attribute_name(semantic);
            if geometry.attributes.contains_key(&name) {
                continue;
            }
            let attribute = self.parser.read_accessor(*accessor_index)?;
            geometry.set_attribute(&name, attribute);
        }
        if let Some(indices) = primitive.indices {
            if geometry.index.is_none() {
                let index = self.parser.read_index_accessor(indices)?;
                geometry.set_index(index);
            }
        }
        if let Some(extras) = &primitive.extras {
            assign_extras_to_geometry(extras, geometry);
        }
        compute_bounds(geometry, primitive, self.parser)?;
        if !primitive.targets.is_empty() {
            add_morph_targets(geometry, &primitive.targets, self.parser)?;
        }
        Ok(())
    }

    // -- materials -----------------------------------------------------------

    fn load_material(
        &mut self,
        material_index: Option<usize>,
        flags: MaterialFlags,
        kind: MaterialKind,
    ) -> Result<MaterialHandle> {
        if let Some(&handle) = self.material_cache.get(&(material_index, flags, kind)) {
            return Ok(handle);
        }
        let handle = match kind {
            MaterialKind::Point => self.create_point_material(material_index, flags),
            MaterialKind::Line => self.create_line_material(material_index, flags),
            MaterialKind::Triangle => match material_index {
                None => Ok(self.create_default_material(flags)),
                Some(index) => self.create_material(index, flags),
            },
        }?;
        self.material_cache
            .insert((material_index, flags, kind), handle);
        Ok(handle)
    }

    fn create_point_material(
        &mut self,
        material_index: Option<usize>,
        flags: MaterialFlags,
    ) -> Result<MaterialHandle> {
        let mut parameters = PointsMaterialParameters::default();
        // glTF spec says points should be 1px.
        parameters.size_attenuation = false;
        let mut name = String::new();
        if let Some(index) = material_index {
            let material = self.parser.material_def(index)?;
            let json = &material.json;
            name = material.name.clone().unwrap_or_default();
            if let Some(pbr) = json.get("pbrMetallicRoughness") {
                if let Some(factor) = pbr.get("baseColorFactor").and_then(Value::as_array) {
                    if factor.len() >= 4 {
                        parameters.color = Color::new_rgb(
                            as_f32(&factor[0]),
                            as_f32(&factor[1]),
                            as_f32(&factor[2]),
                        );
                        parameters.opacity = as_f32(&factor[3]);
                    }
                }
                if let Some(texture) = pbr.get("baseColorTexture") {
                    let handle = self.load_texture_handle(texture, Some(ColorSpace::Srgb))?;
                    parameters.map = Some(handle);
                }
            }
        }
        apply_material_flags_points(&mut parameters, flags);
        let mut material = PointsMaterial::new(parameters);
        material.name = name;
        Ok(self.world.insert_material(material))
    }

    fn create_line_material(
        &mut self,
        material_index: Option<usize>,
        flags: MaterialFlags,
    ) -> Result<MaterialHandle> {
        let mut parameters = LineBasicMaterialParameters::default();
        let mut name = String::new();
        if let Some(index) = material_index {
            let material = self.parser.material_def(index)?;
            let json = &material.json;
            name = material.name.clone().unwrap_or_default();
            if let Some(pbr) = json.get("pbrMetallicRoughness") {
                if let Some(factor) = pbr.get("baseColorFactor").and_then(Value::as_array) {
                    if factor.len() >= 4 {
                        parameters.color = Color::new_rgb(
                            as_f32(&factor[0]),
                            as_f32(&factor[1]),
                            as_f32(&factor[2]),
                        );
                        parameters.opacity = as_f32(&factor[3]);
                    }
                }
                if let Some(texture) = pbr.get("baseColorTexture") {
                    let handle = self.load_texture_handle(texture, Some(ColorSpace::Srgb))?;
                    parameters.map = Some(handle);
                }
            }
        }
        apply_material_flags_line(&mut parameters, flags);
        let mut material = LineBasicMaterial::new(parameters);
        material.name = name;
        Ok(self.world.insert_material(material))
    }

    fn create_default_material(&mut self, flags: MaterialFlags) -> MaterialHandle {
        let mut parameters = MeshStandardMaterialParameters {
            color: Color::WHITE,
            emissive: Color::BLACK,
            metalness: 1.0,
            roughness: 1.0,
            transparent: false,
            depth_test: true,
            side: Side::Front,
            ..Default::default()
        };
        apply_material_flags(&mut parameters, flags);
        self.world
            .insert_material(MeshStandardMaterial::new(parameters))
    }

    fn create_material(
        &mut self,
        material_index: usize,
        flags: MaterialFlags,
    ) -> Result<MaterialHandle> {
        let material = self.parser.material_def(material_index)?;
        let json = &material.json;
        let name = material.name.clone().unwrap_or_default();
        let extensions = json.get("extensions");

        // Upstream r125 checks the legacy specular-glossiness extension before
        // unlit; r188 dropped it entirely. Keep the historical precedence.
        if extensions
            .and_then(|ext| ext.get(EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS))
            .is_some()
        {
            return self.create_specular_glossiness_material(json, flags);
        }

        if extensions
            .and_then(|ext| ext.get(EXTENSION_KHR_MATERIALS_UNLIT))
            .is_some()
        {
            return self.create_unlit_material(json, flags);
        }

        let physical = extensions.is_some_and(|ext| {
            [
                EXTENSION_KHR_MATERIALS_CLEARCOAT,
                EXTENSION_KHR_MATERIALS_SHEEN,
                EXTENSION_KHR_MATERIALS_TRANSMISSION,
                EXTENSION_KHR_MATERIALS_VOLUME,
                EXTENSION_KHR_MATERIALS_IOR,
                EXTENSION_KHR_MATERIALS_SPECULAR,
                EXTENSION_KHR_MATERIALS_IRIDESCENCE,
                EXTENSION_KHR_MATERIALS_ANISOTROPY,
                EXTENSION_KHR_MATERIALS_DISPERSION,
                EXTENSION_KHR_MATERIALS_DIFFUSE_ROUGHNESS,
                EXTENSION_KHR_MATERIALS_RETROREFLECTION,
                EXTENSION_EXT_MATERIALS_BUMP,
            ]
            .iter()
            .any(|name| ext.get(*name).is_some())
        });

        let mut parameters = MeshPhysicalMaterialParameters::default();
        self.fill_standard_parameters(&mut parameters, json)?;
        if physical {
            self.fill_physical_parameters(&mut parameters, json)?;
        }
        apply_material_flags_physical(&mut parameters, flags);

        if physical {
            let mut material = MeshPhysicalMaterial::new(parameters);
            material.name = name;
            Ok(self.world.insert_material(material))
        } else {
            let standard = MeshStandardMaterialParameters::from(parameters);
            let mut material = MeshStandardMaterial::new(standard);
            material.name = name;
            Ok(self.world.insert_material(material))
        }
    }

    fn create_unlit_material(
        &mut self,
        json: &Value,
        flags: MaterialFlags,
    ) -> Result<MaterialHandle> {
        let mut parameters = MeshBasicMaterialParameters::default();
        parameters.color = Color::WHITE;
        parameters.opacity = 1.0;
        if let Some(pbr) = json.get("pbrMetallicRoughness") {
            if let Some(factor) = pbr.get("baseColorFactor").and_then(Value::as_array) {
                if factor.len() >= 4 {
                    parameters.color =
                        Color::new_rgb(as_f32(&factor[0]), as_f32(&factor[1]), as_f32(&factor[2]));
                    parameters.opacity = as_f32(&factor[3]);
                }
            }
            if let Some(texture) = pbr.get("baseColorTexture") {
                let handle = self.load_texture_handle(texture, Some(ColorSpace::Srgb))?;
                parameters.map = Some(handle);
            }
        }
        apply_material_flags_basic(&mut parameters, flags);
        let mut material = MeshBasicMaterial::new(parameters);
        material.name = json
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok(self.world.insert_material(material))
    }

    fn fill_standard_parameters(
        &mut self,
        parameters: &mut MeshPhysicalMaterialParameters,
        json: &Value,
    ) -> Result<()> {
        parameters.color = Color::WHITE;
        parameters.opacity = 1.0;

        if let Some(pbr) = json.get("pbrMetallicRoughness") {
            if let Some(factor) = pbr.get("baseColorFactor").and_then(Value::as_array) {
                if factor.len() >= 4 {
                    parameters.color =
                        Color::new_rgb(as_f32(&factor[0]), as_f32(&factor[1]), as_f32(&factor[2]));
                    parameters.opacity = as_f32(&factor[3]);
                }
            }
            if let Some(texture) = pbr.get("baseColorTexture") {
                self.assign_texture(parameters, "map", texture, Some(ColorSpace::Srgb))?;
            }
            parameters.metalness = pbr
                .get("metallicFactor")
                .and_then(Value::as_f64)
                .map_or(1.0, |v| v as f32);
            parameters.roughness = pbr
                .get("roughnessFactor")
                .and_then(Value::as_f64)
                .map_or(1.0, |v| v as f32);
            if let Some(texture) = pbr.get("metallicRoughnessTexture") {
                self.assign_texture(parameters, "metalnessMap", texture, None)?;
                self.assign_texture(parameters, "roughnessMap", texture, None)?;
            }
        }

        self.fill_common_parameters(parameters, json)?;
        Ok(())
    }

    /// Fills the material-definition fields shared by every material type
    /// (upstream `loadMaterial`, after the type-specific branch): `doubleSided`,
    /// `alphaMode` / `alphaCutoff`, `normalTexture`, `occlusionTexture`,
    /// `emissiveFactor` and `emissiveTexture`.
    fn fill_common_parameters(
        &mut self,
        parameters: &mut MeshPhysicalMaterialParameters,
        json: &Value,
    ) -> Result<()> {
        if json
            .get("doubleSided")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            parameters.side = Side::Double;
        }

        let alpha_mode = json
            .get("alphaMode")
            .and_then(Value::as_str)
            .unwrap_or("OPAQUE");
        if alpha_mode == "BLEND" {
            parameters.transparent = true;
            parameters.depth_write = false;
        } else {
            parameters.transparent = false;
            if alpha_mode == "MASK" {
                parameters.alpha_test = json
                    .get("alphaCutoff")
                    .and_then(Value::as_f64)
                    .map_or(0.5, |v| v as f32);
            }
        }

        if let Some(normal) = json.get("normalTexture") {
            self.assign_texture(parameters, "normalMap", normal, None)?;
            parameters.normal_scale = Vector2::new(1.0, 1.0);
            if let Some(scale) = normal.get("scale").and_then(Value::as_f64) {
                parameters.normal_scale = Vector2::new(scale as f32, scale as f32);
            }
        }
        if let Some(occlusion) = json.get("occlusionTexture") {
            self.assign_texture(parameters, "aoMap", occlusion, None)?;
            if let Some(strength) = occlusion.get("strength").and_then(Value::as_f64) {
                parameters.ao_map_intensity = strength as f32;
            }
        }
        if let Some(emissive) = json.get("emissiveFactor").and_then(Value::as_array) {
            if emissive.len() >= 3 {
                parameters.emissive = Color::new_rgb(
                    as_f32(&emissive[0]),
                    as_f32(&emissive[1]),
                    as_f32(&emissive[2]),
                );
            }
        }
        if let Some(emissive) = json.get("emissiveTexture") {
            self.assign_texture(parameters, "emissiveMap", emissive, Some(ColorSpace::Srgb))?;
        }
        Ok(())
    }

    /// Creates a material for the legacy `KHR_materials_pbrSpecularGlossiness`
    /// extension (upstream r125 `GLTFMaterialsPbrSpecularGlossinessExtension`).
    ///
    /// three.js r126+ and r188 dropped the extension, and three-rs has no
    /// specular-glossiness material type, so the payload is mapped onto
    /// [`MeshPhysicalMaterial`]:
    ///
    /// | glTF SG | three-rs |
    /// | --- | --- |
    /// | `diffuseFactor` | `color` / `opacity` |
    /// | `diffuseTexture` | `map` |
    /// | `specularFactor` | `specular_color` (`specular_intensity` stays `1.0`) |
    /// | `glossinessFactor` | `roughness = 1.0 - glossiness` |
    /// | `specularGlossinessTexture` | preserved in `user_data` (RGB specular, A glossiness — no 1:1 physical-map layout) |
    ///
    /// The raw extension JSON is preserved under the
    /// `KHR_materials_pbrSpecularGlossiness` key of `user_data` so exporters can
    /// round-trip the payload.
    fn create_specular_glossiness_material(
        &mut self,
        json: &Value,
        flags: MaterialFlags,
    ) -> Result<MaterialHandle> {
        let extension = json
            .get("extensions")
            .and_then(|ext| ext.get(EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS))
            .ok_or_else(|| {
                LoaderError::InvalidData(
                    "KHR_materials_pbrSpecularGlossiness extension is missing".to_string(),
                )
            })?;

        // Upstream `extendParams`: white colour, opacity 1, black emissive,
        // glossiness default 1.0, specular default white.
        let mut parameters = MeshPhysicalMaterialParameters::default();
        parameters.color = Color::WHITE;
        parameters.opacity = 1.0;
        parameters.emissive = Color::BLACK;
        parameters.specular_color = Color::WHITE;
        parameters.specular_intensity = 1.0;
        parameters.roughness = 0.0;

        if let Some(factor) = extension
            .get("diffuseFactor")
            .and_then(Value::as_array)
        {
            if factor.len() >= 4 {
                parameters.color = Color::new_rgb(
                    as_f32(&factor[0]),
                    as_f32(&factor[1]),
                    as_f32(&factor[2]),
                );
                parameters.opacity = as_f32(&factor[3]);
            }
        }
        if let Some(texture) = extension.get("diffuseTexture") {
            self.assign_texture(&mut parameters, "map", texture, Some(ColorSpace::Srgb))?;
        }
        if let Some(factor) = extension
            .get("specularFactor")
            .and_then(Value::as_array)
        {
            if factor.len() >= 3 {
                parameters.specular_color = Color::new_rgb(
                    as_f32(&factor[0]),
                    as_f32(&factor[1]),
                    as_f32(&factor[2]),
                );
            }
        }
        // glossiness = 1 - roughness, the standard specular-glossiness ->
        // metallic-roughness approximation (upstream used a custom shader).
        let glossiness = extension
            .get("glossinessFactor")
            .and_then(Value::as_f64)
            .map_or(1.0, |v| v as f32);
        parameters.roughness = 1.0 - glossiness;

        // The specular-glossiness texture packs specular RGB + glossiness A.
        // No `MeshPhysicalMaterial` map has that layout, so the handle is
        // preserved in `user_data` together with the raw extension JSON.
        let mut user_data = serde_json::Map::new();
        user_data.insert(
            EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS.to_string(),
            extension.clone(),
        );
        if let Some(texture) = extension.get("specularGlossinessTexture") {
            let handle = self.load_texture_handle(texture, None)?;
            let mut handle_json = serde_json::Map::new();
            handle_json.insert(
                "index".to_string(),
                Value::from(handle.get().index),
            );
            handle_json.insert(
                "generation".to_string(),
                Value::from(handle.get().generation),
            );
            user_data.insert(
                "specularGlossinessTexture".to_string(),
                Value::Object(handle_json),
            );
        }
        parameters.user_data = Value::Object(user_data);

        self.fill_common_parameters(&mut parameters, json)?;
        apply_material_flags_physical(&mut parameters, flags);

        let mut material = MeshPhysicalMaterial::new(parameters);
        material.name = json
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok(self.world.insert_material(material))
    }

    fn fill_physical_parameters(
        &mut self,
        parameters: &mut MeshPhysicalMaterialParameters,
        json: &Value,
    ) -> Result<()> {
        let extensions = match json.get("extensions") {
            Some(extensions) => extensions,
            None => return Ok(()),
        };

        if let Some(clearcoat) = extensions.get(EXTENSION_KHR_MATERIALS_CLEARCOAT) {
            if let Some(factor) = clearcoat.get("clearcoatFactor").and_then(Value::as_f64) {
                parameters.clearcoat = factor as f32;
            }
            if let Some(texture) = clearcoat.get("clearcoatTexture") {
                self.assign_texture(parameters, "clearcoatMap", texture, None)?;
            }
            if let Some(factor) = clearcoat
                .get("clearcoatRoughnessFactor")
                .and_then(Value::as_f64)
            {
                parameters.clearcoat_roughness = factor as f32;
            }
            if let Some(texture) = clearcoat.get("clearcoatRoughnessTexture") {
                self.assign_texture(parameters, "clearcoatRoughnessMap", texture, None)?;
            }
            if let Some(texture) = clearcoat.get("clearcoatNormalTexture") {
                self.assign_texture(parameters, "clearcoatNormalMap", texture, None)?;
                if let Some(scale) = texture.get("scale").and_then(Value::as_f64) {
                    parameters.clearcoat_normal_scale = Vector2::new(scale as f32, scale as f32);
                }
            }
        }

        if let Some(sheen) = extensions.get(EXTENSION_KHR_MATERIALS_SHEEN) {
            // Upstream sets these unconditionally when the extension is present
            // (the material defaults are sheen 0 / sheenRoughness 1).
            parameters.sheen_color = Color::BLACK;
            parameters.sheen_roughness = 0.0;
            parameters.sheen = 1.0;
            if let Some(factor) = sheen.get("sheenColorFactor").and_then(Value::as_array) {
                if factor.len() >= 3 {
                    parameters.sheen_color =
                        Color::new_rgb(as_f32(&factor[0]), as_f32(&factor[1]), as_f32(&factor[2]));
                }
            }
            if let Some(factor) = sheen.get("sheenRoughnessFactor").and_then(Value::as_f64) {
                parameters.sheen_roughness = factor as f32;
            }
            if let Some(texture) = sheen.get("sheenColorTexture") {
                self.assign_texture(parameters, "sheenColorMap", texture, Some(ColorSpace::Srgb))?;
            }
            if let Some(texture) = sheen.get("sheenRoughnessTexture") {
                self.assign_texture(parameters, "sheenRoughnessMap", texture, None)?;
            }
        }

        if let Some(transmission) = extensions.get(EXTENSION_KHR_MATERIALS_TRANSMISSION) {
            if let Some(factor) = transmission
                .get("transmissionFactor")
                .and_then(Value::as_f64)
            {
                parameters.transmission = factor as f32;
            }
            if let Some(texture) = transmission.get("transmissionTexture") {
                self.assign_texture(parameters, "transmissionMap", texture, None)?;
            }
        }

        if let Some(volume) = extensions.get(EXTENSION_KHR_MATERIALS_VOLUME) {
            if let Some(factor) = volume.get("thicknessFactor").and_then(Value::as_f64) {
                parameters.thickness = factor as f32;
            }
            if let Some(texture) = volume.get("thicknessTexture") {
                self.assign_texture(parameters, "thicknessMap", texture, None)?;
            }
            if let Some(distance) = volume.get("attenuationDistance").and_then(Value::as_f64) {
                // Upstream: `materialParams.attenuationDistance = extension.attenuationDistance || Infinity`
                // — a falsy (0) distance becomes Infinity.
                parameters.attenuation_distance = if distance == 0.0 {
                    f32::INFINITY
                } else {
                    distance as f32
                };
            }
            if let Some(color) = volume.get("attenuationColor").and_then(Value::as_array) {
                if color.len() >= 3 {
                    parameters.attenuation_color =
                        Color::new_rgb(as_f32(&color[0]), as_f32(&color[1]), as_f32(&color[2]));
                }
            }
        }

        if let Some(ior) = extensions.get(EXTENSION_KHR_MATERIALS_IOR) {
            // Upstream: `materialParams.ior = extension.ior !== undefined ? extension.ior : 1.5;
            // if (materialParams.ior === 0) materialParams.ior = 1000;` (three.js #26167).
            parameters.ior = ior
                .get("ior")
                .and_then(Value::as_f64)
                .map_or(1.5, |v| v as f32);
            if parameters.ior == 0.0 {
                parameters.ior = 1000.0;
            }
        }

        if let Some(specular) = extensions.get(EXTENSION_KHR_MATERIALS_SPECULAR) {
            if let Some(factor) = specular.get("specularFactor").and_then(Value::as_f64) {
                parameters.specular_intensity = factor as f32;
            }
            if let Some(texture) = specular.get("specularTexture") {
                self.assign_texture(parameters, "specularIntensityMap", texture, None)?;
            }
            if let Some(factor) = specular
                .get("specularColorFactor")
                .and_then(Value::as_array)
            {
                if factor.len() >= 3 {
                    parameters.specular_color =
                        Color::new_rgb(as_f32(&factor[0]), as_f32(&factor[1]), as_f32(&factor[2]));
                }
            }
            if let Some(texture) = specular.get("specularColorTexture") {
                self.assign_texture(
                    parameters,
                    "specularColorMap",
                    texture,
                    Some(ColorSpace::Srgb),
                )?;
            }
        }

        if let Some(emissive) = extensions.get(EXTENSION_KHR_MATERIALS_EMISSIVE_STRENGTH) {
            if let Some(strength) = emissive.get("emissiveStrength").and_then(Value::as_f64) {
                parameters.emissive_intensity = strength as f32;
            }
        }

        if let Some(iridescence) = extensions.get(EXTENSION_KHR_MATERIALS_IRIDESCENCE) {
            if let Some(factor) = iridescence.get("iridescenceFactor").and_then(Value::as_f64) {
                parameters.iridescence = factor as f32;
            }
            if let Some(texture) = iridescence.get("iridescenceTexture") {
                self.assign_texture(parameters, "iridescenceMap", texture, None)?;
            }
            if let Some(ior) = iridescence.get("iridescenceIor").and_then(Value::as_f64) {
                parameters.iridescence_ior = ior as f32;
            }
            if let Some(min) = iridescence
                .get("iridescenceThicknessMinimum")
                .and_then(Value::as_f64)
            {
                parameters.iridescence_thickness_minimum = min as f32;
            }
            if let Some(max) = iridescence
                .get("iridescenceThicknessMaximum")
                .and_then(Value::as_f64)
            {
                parameters.iridescence_thickness_maximum = max as f32;
            }
            if let Some(texture) = iridescence.get("iridescenceThicknessTexture") {
                self.assign_texture(parameters, "iridescenceThicknessMap", texture, None)?;
            }
        }

        if let Some(anisotropy) = extensions.get(EXTENSION_KHR_MATERIALS_ANISOTROPY) {
            // The glTF field is `anisotropyStrength` (not `anisotropyFactor`).
            if let Some(factor) = anisotropy
                .get("anisotropyStrength")
                .and_then(Value::as_f64)
            {
                parameters.anisotropy = factor as f32;
            }
            if let Some(texture) = anisotropy.get("anisotropyTexture") {
                self.assign_texture(parameters, "anisotropyMap", texture, None)?;
            }
            if let Some(rotation) = anisotropy.get("anisotropyRotation").and_then(Value::as_f64) {
                parameters.anisotropy_rotation = rotation as f32;
            }
        }

        if let Some(dispersion) = extensions.get(EXTENSION_KHR_MATERIALS_DISPERSION) {
            if let Some(factor) = dispersion.get("dispersion").and_then(Value::as_f64) {
                parameters.dispersion = factor as f32;
            }
        }

        if let Some(roughness) = extensions.get(EXTENSION_KHR_MATERIALS_DIFFUSE_ROUGHNESS) {
            if let Some(factor) = roughness
                .get("diffuseRoughnessFactor")
                .and_then(Value::as_f64)
            {
                parameters.diffuse_roughness = factor as f32;
            }
            if let Some(texture) = roughness.get("diffuseRoughnessTexture") {
                self.assign_texture(parameters, "diffuseRoughnessMap", texture, None)?;
            }
        }

        if let Some(retro) = extensions.get(EXTENSION_KHR_MATERIALS_RETROREFLECTION) {
            if let Some(factor) = retro.get("retroreflectionFactor").and_then(Value::as_f64) {
                parameters.retroreflectivity = factor as f32;
            }
            if let Some(texture) = retro.get("retroreflectionTexture") {
                self.assign_texture(parameters, "retroreflectivityMap", texture, None)?;
            }
        }

        if let Some(bump) = extensions.get(EXTENSION_EXT_MATERIALS_BUMP) {
            // Upstream: `materialParams.bumpScale = extension.bumpFactor !== undefined ? extension.bumpFactor : 1.0;`
            // — the glTF field is `bumpFactor` (not `bumpScale`).
            parameters.bump_scale = bump
                .get("bumpFactor")
                .and_then(Value::as_f64)
                .map_or(1.0, |v| v as f32);
            if let Some(texture) = bump.get("bumpTexture") {
                self.assign_texture(parameters, "bumpMap", texture, None)?;
            }
        }

        Ok(())
    }

    fn assign_texture(
        &mut self,
        parameters: &mut MeshPhysicalMaterialParameters,
        map_name: &str,
        map_def: &Value,
        color_space: Option<ColorSpace>,
    ) -> Result<()> {
        let texture = self.load_texture_handle(map_def, color_space)?;
        set_texture_field(parameters, map_name, texture);
        Ok(())
    }

    /// Loads a texture from a glTF `textureInfo` object, applying `texCoord`
    /// and `KHR_texture_transform`, and returns its handle.
    fn load_texture_handle(
        &mut self,
        map_def: &Value,
        color_space: Option<ColorSpace>,
    ) -> Result<TextureHandle> {
        let index = map_def
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| LoaderError::InvalidData("texture info is missing index".to_string()))?
            as usize;
        let mut texture = self.load_texture(index)?;

        if let Some(tex_coord) = map_def.get("texCoord").and_then(Value::as_u64) {
            if tex_coord > 0 {
                let mut clone = self
                    .world
                    .texture::<Texture>(texture)
                    .ok_or_else(|| {
                        LoaderError::InvalidData("texture handle is not a Texture".to_string())
                    })?
                    .clone();
                clone.channel = tex_coord as u32;
                texture = self.world.insert_texture(clone);
            }
        }

        if let Some(transform) = map_def
            .get("extensions")
            .and_then(|ext| ext.get(EXTENSION_KHR_TEXTURE_TRANSFORM))
        {
            // Upstream `GLTFTextureTransformExtension.extendTexture` returns the
            // original texture (no clone) when the transform is a no-op
            // (three.js #21819).
            let tex_coord = transform.get("texCoord").and_then(Value::as_u64);
            let channel = self
                .world
                .texture::<Texture>(texture)
                .map_or(0, |t| t.channel);
            let no_op = tex_coord.is_none_or(|v| v as u32 == channel)
                && transform.get("offset").is_none()
                && transform.get("rotation").is_none()
                && transform.get("scale").is_none();
            if !no_op {
                let mut clone = self
                    .world
                    .texture::<Texture>(texture)
                    .ok_or_else(|| {
                        LoaderError::InvalidData("texture handle is not a Texture".to_string())
                    })?
                    .clone();
                if let Some(tex_coord) = tex_coord {
                    clone.channel = tex_coord as u32;
                }
                if let Some(offset) = transform.get("offset").and_then(Value::as_array) {
                    if offset.len() >= 2 {
                        clone.offset = Vector2::new(as_f32(&offset[0]), as_f32(&offset[1]));
                    }
                }
                if let Some(rotation) = transform.get("rotation").and_then(Value::as_f64) {
                    clone.rotation = rotation as f32;
                }
                if let Some(scale) = transform.get("scale").and_then(Value::as_array) {
                    if scale.len() >= 2 {
                        clone.repeat = Vector2::new(as_f32(&scale[0]), as_f32(&scale[1]));
                    }
                }
                if transform.get("rotation").is_some() {
                    let c = clone.rotation.cos();
                    let s = clone.rotation.sin();
                    clone.matrix.set(
                        clone.repeat.x * c,
                        clone.repeat.y * s,
                        clone.offset.x,
                        -clone.repeat.x * s,
                        clone.repeat.y * c,
                        clone.offset.y,
                        0.0,
                        0.0,
                        1.0,
                    );
                    clone.matrix_auto_update = false;
                }
                clone.mark_needs_update();
                texture = self.world.insert_texture(clone);
            }
        }

        if let Some(color_space) = color_space {
            let texture = self.world.texture_mut::<Texture>(texture).ok_or_else(|| {
                LoaderError::InvalidData("texture handle is not a Texture".to_string())
            })?;
            texture.color_space = color_space;
        }

        Ok(texture)
    }

    // -- textures ------------------------------------------------------------

    fn load_texture(&mut self, texture_index: usize) -> Result<TextureHandle> {
        let texture_def = self.parser.texture_def(texture_index)?;
        let cache_key = format!(
            "{}:{}",
            texture_def.source,
            texture_def.sampler.unwrap_or(0)
        );
        if let Some(&handle) = self.texture_cache.get(&cache_key) {
            return Ok(handle);
        }

        let image = self.parser.images.get(texture_def.source).ok_or_else(|| {
            LoaderError::InvalidData(format!("image {} out of range", texture_def.source))
        })?;

        let (mag_filter, min_filter, wrap_s, wrap_t) =
            self.parser.sampler_params(texture_def.sampler)?;

        let mut texture = Texture::new();
        texture.flip_y = false;
        texture.name = texture_def
            .name
            .clone()
            .or_else(|| self.parser.image_name(texture_def.source))
            .unwrap_or_default();
        if texture.name.is_empty() {
            if let Some(uri) = self.parser.image_uri(texture_def.source) {
                if !uri.starts_with("data:image/") {
                    texture.name.clone_from(&uri);
                }
            }
        }
        texture.mag_filter = mag_filter;
        texture.min_filter = min_filter;
        texture.wrap_s = wrap_s;
        texture.wrap_t = wrap_t;
        texture.generate_mipmaps =
            min_filter != TextureFilter::Nearest && min_filter != TextureFilter::Linear;

        let mime = image.mime_type.to_ascii_lowercase();
        if mime.contains("ktx2") {
            let decoder = self.parser.ktx2_decoder.as_ref().ok_or_else(|| {
                LoaderError::UnsupportedFeature(EXTENSION_KHR_TEXTURE_BASISU.to_string())
            })?;
            let decoded = decoder.decode(&image.bytes)?;
            texture.source = decoded.source;
            texture.format = decoded.format;
            texture.type_ = decoded.type_;
            texture.mapping = decoded.mapping;
        } else {
            let decoded = image::load_from_memory(&image.bytes)?;
            texture.source.data = TextureData::Image(decoded);
        }
        texture.mark_needs_update();

        let handle = self.world.insert_texture(texture);
        self.texture_cache.insert(cache_key, handle);
        self.textures.push(handle);
        Ok(handle)
    }

    // -- cameras / lights / skins --------------------------------------------

    fn load_camera(&mut self, camera_index: usize) -> Result<ObjectHandle> {
        if let Some(&handle) = self.camera_object_cache.get(&camera_index) {
            return Ok(handle);
        }
        let camera_def = self.parser.camera_def(camera_index)?;
        let mut camera = match camera_def.projection {
            CameraProjection::Perspective {
                yfov,
                aspect_ratio,
                znear,
                zfar,
            } => {
                let mut camera = Camera::new_with_kind(CameraKind::Perspective {
                    fov: yfov.to_degrees(),
                    aspect: aspect_ratio.unwrap_or(1.0),
                });
                camera.near = if znear == 0.0 { 1.0 } else { znear };
                camera.far = zfar.filter(|&v| v != 0.0).unwrap_or(2e6);
                camera
            }
            CameraProjection::Orthographic {
                xmag,
                ymag,
                znear,
                zfar,
            } => {
                let mut camera = Camera::new_with_kind(CameraKind::Orthographic {
                    left: -xmag,
                    right: xmag,
                    top: ymag,
                    bottom: -ymag,
                });
                camera.near = znear;
                camera.far = zfar;
                camera
            }
        };
        camera.update_projection_matrix();
        let (object, _camera_handle) =
            insert_camera_object(&mut self.world, Object3D::new(), camera);
        if let Some(name) = camera_def.name {
            if let Some(object) = self.world.object_mut(object) {
                object.name = create_unique_name(&name, &mut self.node_names_used);
            }
        }
        self.camera_object_cache.insert(camera_index, object);
        Ok(object)
    }

    fn load_light(&mut self, light_index: usize) -> Result<ObjectHandle> {
        if let Some(&handle) = self.light_object_cache.get(&light_index) {
            return Ok(handle);
        }
        let light_def = self.parser.light_def(light_index)?;
        let color = Color::new_rgb(light_def.color[0], light_def.color[1], light_def.color[2]);
        let kind = match light_def.type_.as_str() {
            "directional" => LightKind::Directional,
            "point" => LightKind::Point,
            "spot" => LightKind::Spot,
            other => {
                return Err(LoaderError::InvalidData(format!(
                    "THREE.GLTFLoader: Unexpected light type: {other}"
                )));
            }
        };
        // `three_core::Light` only carries kind / color / intensity; the
        // point/spot distance, cone angle and penumbra live on the
        // `three-lights` concrete light types, which the renderer instantiates
        // from `LightKind`.
        let light = Light {
            kind,
            color,
            intensity: light_def.intensity,
            cast_shadow: false,
            shadow: None,
        };
        let (object, _light_handle) = insert_light_object(&mut self.world, Object3D::new(), light);
        if let Some(object) = self.world.object_mut(object) {
            object.name = create_unique_name(
                light_def
                    .name
                    .as_deref()
                    .unwrap_or(&format!("light_{light_index}")),
                &mut self.node_names_used,
            );
        }
        self.light_object_cache.insert(light_index, object);
        Ok(object)
    }

    fn load_skin(&mut self, skin_index: usize) -> Result<SkeletonHandle> {
        // Upstream caches the skin dependency: every node referencing the same
        // glTF skin shares one `Skeleton`.
        if let Some(&handle) = self.skin_cache.get(&skin_index) {
            return Ok(handle);
        }
        let skin = self.parser.skin_def(skin_index)?;
        let inverse_bind_matrices = skin
            .inverse_bind_matrices
            .map(|index| self.parser.accessor_f32(index))
            .transpose()?;
        let mut bones = Vec::with_capacity(skin.joints.len());
        let mut bone_inverses = Vec::with_capacity(skin.joints.len());
        for (i, &joint_index) in skin.joints.iter().enumerate() {
            // Joints are loaded shallow: their children are added when the
            // scene graph reaches them (upstream `_loadNodeShallow`).
            let joint = self.load_node_shallow(joint_index)?;
            bones.push(joint);
            let mut matrix = Matrix4::identity();
            if let Some(values) = &inverse_bind_matrices {
                let start = i * 16;
                if start + 16 <= values.len() {
                    matrix = Matrix4::from_slice(&values[start..start + 16]);
                }
            }
            bone_inverses.push(matrix);
        }
        let mut skeleton = Skeleton::with_bone_inverses(bones, bone_inverses);
        skeleton.init(&self.world);
        let handle = self.skeletons.insert(skeleton);
        self.skin_cache.insert(skin_index, handle);
        Ok(handle)
    }

    fn bind_skin(&mut self, root: ObjectHandle, skeleton: SkeletonHandle) {
        let mut stack = vec![root];
        while let Some(handle) = stack.pop() {
            let children = self
                .world
                .object(handle)
                .map_or_else(Vec::new, |object| object.children.clone());
            stack.extend(children);
            let mesh_handle = self
                .world
                .object(handle)
                .and_then(|object| match object.kind {
                    ObjectKind::Mesh(mesh) => Some(mesh),
                    _ => None,
                });
            let Some(mesh_handle) = mesh_handle else {
                continue;
            };
            // Only meshes marked `isSkinnedMesh` by `_markDefs` are bound,
            // mirroring upstream's `if (!mesh.isSkinnedMesh) return`.
            let geometry_handle = self.world.mesh(mesh_handle).map(|mesh| mesh.geometry);
            let Some(geometry_handle) = geometry_handle else {
                continue;
            };
            if !self.skinned_geometries.contains(&geometry_handle) {
                continue;
            }
            // `mesh.bind(skeleton, _identityMatrix)`.
            if let Some(mesh) = self.world.mesh_mut(mesh_handle) {
                mesh.skeleton = Some(skeleton);
                mesh.bind_matrix = Matrix4::identity();
                mesh.bind_matrix_inverse = Matrix4::identity();
            }
        }
    }
}

/// A parsed glTF light definition.
///
/// `range`, `spot_inner` and `spot_outer` are parsed for completeness but are
/// not stored on [`three_core::Light`] (which only carries kind / color /
/// intensity); the renderer instantiates the concrete `three-lights` types
/// from [`LightKind`].
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
struct LightDef {
    name: Option<String>,
    type_: String,
    color: [f32; 3],
    intensity: f32,
    range: f32,
    spot_inner: f32,
    spot_outer: f32,
}

impl GltfParser {
    /// Parses a `KHR_lights_punctual` light definition.
    fn light_def(&self, index: usize) -> Result<LightDef> {
        let root = self
            .json
            .get("extensions")
            .and_then(|ext| ext.get(EXTENSION_KHR_LIGHTS_PUNCTUAL))
            .and_then(|ext| ext.get("lights"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                LoaderError::InvalidData("KHR_lights_punctual lights array is missing".to_string())
            })?;
        let value = root
            .get(index)
            .ok_or_else(|| LoaderError::InvalidData(format!("light {index} out of range")))?;
        let type_ = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let color = value
            .get("color")
            .and_then(Value::as_array)
            .map_or([1.0, 1.0, 1.0], |array| {
                [
                    array.first().and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    array.get(1).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    array.get(2).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                ]
            });
        let intensity = value
            .get("intensity")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32;
        let range = value.get("range").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let spot = value.get("spot");
        let spot_inner = spot
            .and_then(|spot| spot.get("innerConeAngle"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let spot_outer = spot
            .and_then(|spot| spot.get("outerConeAngle"))
            .and_then(Value::as_f64)
            .unwrap_or(std::f64::consts::FRAC_PI_4) as f32;
        Ok(LightDef {
            name: value
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string),
            type_,
            color,
            intensity,
            range,
            spot_inner,
            spot_outer,
        })
    }

    /// Returns the sampler parameters for a texture.
    fn sampler_params(
        &self,
        sampler: Option<usize>,
    ) -> Result<(TextureFilter, TextureFilter, Wrapping, Wrapping)> {
        let Some(index) = sampler else {
            return Ok((
                TextureFilter::Linear,
                TextureFilter::LinearMipmapLinear,
                Wrapping::Repeat,
                Wrapping::Repeat,
            ));
        };
        let def = self.sampler_def(index)?;
        let mag_filter = match def.mag_filter {
            Some(9728) => TextureFilter::Nearest,
            _ => TextureFilter::Linear,
        };
        let min_filter = match def.min_filter {
            Some(9728) => TextureFilter::Nearest,
            Some(9729) => TextureFilter::Linear,
            Some(9984) => TextureFilter::NearestMipmapNearest,
            Some(9985) => TextureFilter::LinearMipmapNearest,
            Some(9986) => TextureFilter::NearestMipmapLinear,
            _ => TextureFilter::LinearMipmapLinear,
        };
        let wrap_s = match def.wrap_s {
            Some(33071) => Wrapping::ClampToEdge,
            Some(33648) => Wrapping::MirroredRepeat,
            _ => Wrapping::Repeat,
        };
        let wrap_t = match def.wrap_t {
            Some(33071) => Wrapping::ClampToEdge,
            Some(33648) => Wrapping::MirroredRepeat,
            _ => Wrapping::Repeat,
        };
        Ok((mag_filter, min_filter, wrap_s, wrap_t))
    }

    /// Returns the name of an image source.
    fn image_name(&self, source: usize) -> Option<String> {
        self.json
            .get("images")
            .and_then(Value::as_array)
            .and_then(|images| images.get(source))
            .and_then(|image| image.get("name"))
            .and_then(Value::as_str)
            .map(str::to_string)
    }

    /// Returns the URI of an image source.
    fn image_uri(&self, source: usize) -> Option<String> {
        self.json
            .get("images")
            .and_then(Value::as_array)
            .and_then(|images| images.get(source))
            .and_then(|image| image.get("uri"))
            .and_then(Value::as_str)
            .map(str::to_string)
    }
}

// ---------------------------------------------------------------------------
// Free helper functions
// ---------------------------------------------------------------------------

/// Maps a glTF attribute semantic to its Three.js attribute name.
fn attribute_name(semantic: &str) -> String {
    match semantic {
        "POSITION" => "position".to_string(),
        "NORMAL" => "normal".to_string(),
        "TANGENT" => "tangent".to_string(),
        "TEXCOORD_0" => "uv".to_string(),
        "TEXCOORD_1" => "uv1".to_string(),
        "TEXCOORD_2" => "uv2".to_string(),
        "TEXCOORD_3" => "uv3".to_string(),
        "COLOR_0" => "color".to_string(),
        "WEIGHTS_0" => "skinWeight".to_string(),
        "JOINTS_0" => "skinIndex".to_string(),
        other => other.to_ascii_lowercase(),
    }
}

/// Maps a glTF animation path to its Three.js property name.
fn path_property(path: &str) -> &'static str {
    match path {
        "scale" => "scale",
        "translation" => "position",
        "rotation" => "quaternion",
        "weights" => "morphTargetInfluences",
        _ => "position",
    }
}

/// Sanitizes a node name for `PropertyBinding` (1:1 with upstream
/// `PropertyBinding.sanitizeNodeName`).
fn sanitize_node_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_whitespace() {
            out.push('_');
        } else if !matches!(ch, '[' | ']' | '.' | ':' | '/') {
            out.push(ch);
        }
    }
    out
}

/// Returns a unique name, appending `_{count}` when the sanitized name was
/// already used (1:1 with upstream `GLTFParser.createUniqueName`).
fn create_unique_name(original_name: &str, used: &mut HashMap<String, u32>) -> String {
    let sanitized = sanitize_node_name(original_name);
    if let Some(count) = used.get_mut(&sanitized) {
        *count += 1;
        format!("{sanitized}_{count}")
    } else {
        used.insert(sanitized.clone(), 0);
        sanitized
    }
}

/// Returns the number of components of a glTF accessor type.
fn type_multiplicity(type_: &str) -> Result<usize> {
    match type_ {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        other => Err(LoaderError::InvalidData(format!(
            "THREE.GLTFLoader: Unsupported accessor type: {other}"
        ))),
    }
}

/// Returns the byte size of a glTF component type.
fn component_size(component_type: u32) -> usize {
    match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 4,
    }
}

/// Returns the KHR_mesh_quantization scale factor for a component type.
fn normalized_component_scale(component_type: u32) -> Option<f32> {
    match component_type {
        5120 => Some(1.0 / 127.0),
        5121 => Some(1.0 / 255.0),
        5122 => Some(1.0 / 32767.0),
        5123 => Some(1.0 / 65535.0),
        _ => None,
    }
}

/// Creates a zero-filled attribute of the given component type.
fn zero_attribute(
    component_type: u32,
    item_size: usize,
    count: usize,
    normalized: bool,
) -> Attribute {
    let item_size = item_size as u32;
    let len = count * item_size as usize;
    match component_type {
        5126 => Attribute::F32(BufferAttribute::with_normalized(
            vec![0.0; len],
            item_size,
            normalized,
        )),
        5121 => Attribute::U8(BufferAttribute::with_normalized(
            vec![0; len],
            item_size,
            normalized,
        )),
        5123 => Attribute::U16(BufferAttribute::with_normalized(
            vec![0; len],
            item_size,
            normalized,
        )),
        5125 => Attribute::U32(BufferAttribute::with_normalized(
            vec![0; len],
            item_size,
            normalized,
        )),
        5120 => Attribute::I8(BufferAttribute::with_normalized(
            vec![0; len],
            item_size,
            normalized,
        )),
        5122 => Attribute::I16(BufferAttribute::with_normalized(
            vec![0; len],
            item_size,
            normalized,
        )),
        _ => Attribute::F32(BufferAttribute::new(Vec::new(), item_size)),
    }
}

/// Converts little-endian bytes into a typed [`Attribute`].
fn bytes_to_attribute(
    bytes: &[u8],
    component_type: u32,
    item_size: usize,
    normalized: bool,
) -> Attribute {
    let item_size = item_size as u32;
    match component_type {
        5126 => {
            let values = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Attribute::F32(BufferAttribute::with_normalized(
                values, item_size, normalized,
            ))
        }
        5121 => Attribute::U8(BufferAttribute::with_normalized(
            bytes.to_vec(),
            item_size,
            normalized,
        )),
        5123 => {
            let values = bytes
                .chunks_exact(2)
                .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
                .collect();
            Attribute::U16(BufferAttribute::with_normalized(
                values, item_size, normalized,
            ))
        }
        5125 => {
            let values = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Attribute::U32(BufferAttribute::with_normalized(
                values, item_size, normalized,
            ))
        }
        5120 => Attribute::I8(BufferAttribute::with_normalized(
            bytes.iter().map(|&byte| byte as i8).collect(),
            item_size,
            normalized,
        )),
        5122 => {
            let values = bytes
                .chunks_exact(2)
                .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
                .collect();
            Attribute::I16(BufferAttribute::with_normalized(
                values, item_size, normalized,
            ))
        }
        _ => Attribute::F32(BufferAttribute::new(Vec::new(), item_size)),
    }
}

/// Inserts an object + mesh payload pair, keeping the
/// `MeshHandle::index() == ObjectHandle::index()` invariant that
/// `From<MeshHandle> for ObjectHandle` relies on (mirrors `Scene::create_mesh`).
///
/// The mesh arena is padded with placeholder payloads so the real payload
/// lands at the object's dense index; the side arenas therefore contain
/// placeholders at indices owned by objects of other kinds. Always dispatch
/// on [`ObjectKind`] before reading them.
fn insert_mesh_object(
    world: &mut World,
    object: Object3D,
    mesh: Mesh,
) -> (ObjectHandle, MeshHandle) {
    let object_handle = world.insert_object(object);
    let object_index = object_handle.index() as u32;
    while (world.meshes.slots_len() as u32) < object_index {
        let _ = world.meshes.insert(Mesh::default());
    }
    let mesh_handle = world.insert_mesh(mesh);
    if let Some(object) = world.object_mut(object_handle) {
        object.kind = ObjectKind::Mesh(mesh_handle);
    }
    (object_handle, mesh_handle)
}

/// Inserts an object + camera payload pair, keeping the
/// `CameraHandle::index() == ObjectHandle::index()` invariant (mirrors
/// `Scene::create_camera`).
fn insert_camera_object(
    world: &mut World,
    object: Object3D,
    camera: Camera,
) -> (ObjectHandle, CameraHandle) {
    let object_handle = world.insert_object(object);
    let object_index = object_handle.index() as u32;
    while (world.cameras.slots_len() as u32) < object_index {
        let _ = world.cameras.insert(Camera::new());
    }
    let camera_handle = world.insert_camera(camera);
    if let Some(object) = world.object_mut(object_handle) {
        object.kind = ObjectKind::Camera(camera_handle);
    }
    (object_handle, camera_handle)
}

/// Inserts an object + light payload pair, keeping the
/// `LightHandle::index() == ObjectHandle::index()` invariant (mirrors
/// `Scene::create_light`).
fn insert_light_object(
    world: &mut World,
    object: Object3D,
    light: Light,
) -> (ObjectHandle, LightHandle) {
    let object_handle = world.insert_object(object);
    let object_index = object_handle.index() as u32;
    while (world.lights.slots_len() as u32) < object_index {
        let _ = world.lights.insert(Light::new());
    }
    let light_handle = world.insert_light(light);
    if let Some(object) = world.object_mut(object_handle) {
        object.kind = ObjectKind::Light(light_handle);
    }
    (object_handle, light_handle)
}

/// Creates a mesh object + payload pair.
fn create_mesh_object(
    world: &mut World,
    geometry: GeometryHandle,
    material: MaterialHandle,
) -> (ObjectHandle, MeshHandle) {
    insert_mesh_object(
        world,
        Object3D::new(),
        Mesh {
            geometry,
            material,
            ..Mesh::default()
        },
    )
}

/// Applies the glTF mesh definition's morph target state (upstream
/// `updateMorphTargets(mesh, meshDef)`).
///
/// `morph_count` is `None` when the geometry has no morph attributes, in which
/// case upstream leaves the mesh untouched. Otherwise the influences are
/// zero-initialised, overridden by `meshDef.weights`, and the dictionary is
/// replaced by `extras.targetNames` when the lengths match.
fn update_morph_targets_from_def(mesh: &mut Mesh, mesh_def: &MeshDef, morph_count: Option<usize>) {
    let Some(morph_count) = morph_count else {
        return;
    };
    // `Mesh.updateMorphTargets()`: glTF morph attributes carry no
    // `BufferAttribute.name`, so the dictionary falls back to the index string
    // (`morphAttribute[m].name || String(m)`).
    let names: Vec<String> = (0..morph_count).map(|index| index.to_string()).collect();
    let (influences, dictionary) = update_morph_targets(&names);
    mesh.morph_target_influences = influences;
    mesh.morph_target_dictionary = dictionary.into_iter().collect();

    // `meshDef.weights` overrides the zero-initialised influences. Upstream
    // assigns past the end of the array, extending it.
    if let Some(weights) = &mesh_def.weights {
        if mesh.morph_target_influences.len() < weights.len() {
            mesh.morph_target_influences.resize(weights.len(), 0.0);
        }
        for (index, weight) in weights.iter().enumerate() {
            mesh.morph_target_influences[index] = *weight;
        }
    }

    // `.extras.targetNames` replaces the dictionary when the lengths match.
    if let Some(extras) = &mesh_def.extras {
        if let Some(target_names) = extras.get("targetNames").and_then(Value::as_array) {
            if mesh.morph_target_influences.len() == target_names.len() {
                let mut dictionary = HashMap::new();
                for (index, name) in target_names.iter().enumerate() {
                    if let Some(name) = name.as_str() {
                        dictionary.insert(name.to_string(), index as u32);
                    }
                }
                mesh.morph_target_dictionary = dictionary.into_iter().collect();
            } else {
                log::warn!("THREE.GLTFLoader: Invalid extras.targetNames length. Ignoring names.");
            }
        }
    }
}

/// Overrides the morph target influences of every mesh in `root`'s subtree
/// with the node-level `weights` (upstream `createNodeMesh`:
/// `o.morphTargetInfluences[i] = nodeDef.weights[i]`).
fn apply_node_weights(world: &mut World, root: ObjectHandle, weights: &[f32]) {
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        let children = world
            .object(handle)
            .map_or_else(Vec::new, |object| object.children.clone());
        stack.extend(children);
        let mesh_handle = world.object(handle).and_then(|object| match object.kind {
            ObjectKind::Mesh(mesh) => Some(mesh),
            _ => None,
        });
        let Some(mesh_handle) = mesh_handle else {
            continue;
        };
        if let Some(mesh) = world.mesh_mut(mesh_handle) {
            if mesh.morph_target_influences.len() < weights.len() {
                mesh.morph_target_influences.resize(weights.len(), 0.0);
            }
            for (index, weight) in weights.iter().enumerate() {
                mesh.morph_target_influences[index] = *weight;
            }
        }
    }
}

/// Normalizes the `skinWeight` attribute of `geometry` in place (upstream
/// `SkinnedMesh.normalizeSkinWeights`, called for every skinned mesh to fix
/// malformed assets, see three.js #15319).
///
/// Each vertex weight vector is scaled by `1 / manhattanLength`; a zero-length
/// vector is replaced with `(1, 0, 0, 0)`.
fn normalize_skin_weights(geometry: &mut BufferGeometry) {
    let Some(attribute) = geometry.attributes.get_mut("skinWeight") else {
        return;
    };
    // glTF requires WEIGHTS_0 to be a VEC4; a shorter attribute cannot hold
    // the four normalized components.
    if attribute.item_size() < 4 {
        return;
    }
    for index in 0..attribute.count() {
        let x = attribute.get_component(index, 0);
        let y = attribute.get_component(index, 1);
        let z = attribute.get_component(index, 2);
        let w = attribute.get_component(index, 3);
        let scale = 1.0 / (x.abs() + y.abs() + z.abs() + w.abs());
        // Upstream: `if (scale !== Infinity) multiplyScalar(scale) else
        // set(1, 0, 0, 0)`. `is_infinite` also rejects NaN, matching the
        // `!== Infinity` comparison.
        let (x, y, z, w) = if !scale.is_infinite() {
            (x * scale, y * scale, z * scale, w * scale)
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        attribute.set_component(index, 0, x);
        attribute.set_component(index, 1, y);
        attribute.set_component(index, 2, z);
        attribute.set_component(index, 3, w);
    }
}

/// Deep-clones an object subtree (mirrors `Object3D.clone(true)`).
fn clone_object_subtree(world: &mut World, handle: ObjectHandle) -> ObjectHandle {
    let (clone, kind, children) = {
        let Some(source) = world.object(handle) else {
            return handle;
        };
        let mut clone = source.clone_with(false);
        clone.children.clear();
        (clone, source.kind, source.children.clone())
    };
    let new_handle = match kind {
        ObjectKind::Mesh(mesh_handle) => match world.mesh(mesh_handle).cloned() {
            Some(mesh) => insert_mesh_object(world, clone, mesh).0,
            None => world.insert_object(clone),
        },
        ObjectKind::Camera(camera_handle) => match world.camera(camera_handle).copied() {
            Some(camera) => insert_camera_object(world, clone, camera).0,
            None => world.insert_object(clone),
        },
        ObjectKind::Light(light_handle) => match world.light(light_handle).cloned() {
            Some(light) => insert_light_object(world, clone, light).0,
            None => world.insert_object(clone),
        },
        _ => world.insert_object(clone),
    };
    for child in children {
        let new_child = clone_object_subtree(world, child);
        object3d::add(&mut world.objects, new_handle, new_child);
    }
    new_handle
}

/// Creates a primitive cache key (1:1 with upstream `createPrimitiveKey`).
fn create_primitive_key(primitive: &PrimitiveDef) -> String {
    let mut key = if let Some(buffer_view) = primitive.draco_buffer_view {
        format!(
            "draco:{}:{}:{}",
            buffer_view,
            attributes_key(&primitive.draco_attributes),
            attributes_key(&primitive.attributes)
        )
    } else {
        format!(
            "{}:{}:{}",
            primitive.indices.unwrap_or(0),
            attributes_key(&primitive.attributes),
            primitive.mode.unwrap_or(4)
        )
    };
    for target in &primitive.targets {
        key.push(':');
        key.push_str(&attributes_key(target));
    }
    key
}

/// Serializes an attribute map as `key:value;` pairs (1:1 with upstream
/// `createAttributesKey`).
fn attributes_key(attributes: &BTreeMap<String, usize>) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (key, value) in attributes {
        let _ = write!(out, "{key}:{value};");
    }
    out
}

/// Computes the geometry bounds from the POSITION accessor min/max (1:1 with
/// upstream `computeBounds`).
fn compute_bounds(
    geometry: &mut BufferGeometry,
    primitive: &PrimitiveDef,
    parser: &GltfParser,
) -> Result<()> {
    let Some(position_index) = primitive.attributes.get("POSITION") else {
        return Ok(());
    };
    let value = parser
        .json
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|accessors| accessors.get(*position_index))
        .ok_or_else(|| {
            LoaderError::InvalidData(format!("accessor {position_index} out of range"))
        })?;
    let min = value.get("min").and_then(Value::as_array);
    let max = value.get("max").and_then(Value::as_array);
    let (Some(min), Some(max)) = (min, max) else {
        return Ok(());
    };
    if min.len() < 3 || max.len() < 3 {
        return Ok(());
    }
    let mut box_min = Vector3::new(as_f32(&min[0]), as_f32(&min[1]), as_f32(&min[2]));
    let mut box_max = Vector3::new(as_f32(&max[0]), as_f32(&max[1]), as_f32(&max[2]));
    if value
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let component_type = value
            .get("componentType")
            .and_then(Value::as_u64)
            .unwrap_or(5126) as u32;
        if let Some(scale) = normalized_component_scale(component_type) {
            box_min = box_min.multiply_scalar(scale);
            box_max = box_max.multiply_scalar(scale);
        }
    }
    let mut max_displacement = Vector3::new(0.0, 0.0, 0.0);
    for target in &primitive.targets {
        let Some(target_position) = target.get("POSITION") else {
            continue;
        };
        let Some(target_value) = parser
            .json
            .get("accessors")
            .and_then(Value::as_array)
            .and_then(|accessors| accessors.get(*target_position))
        else {
            continue;
        };
        let (Some(tmin), Some(tmax)) = (
            target_value.get("min").and_then(Value::as_array),
            target_value.get("max").and_then(Value::as_array),
        ) else {
            continue;
        };
        if tmin.len() < 3 || tmax.len() < 3 {
            continue;
        }
        let mut vector = Vector3::new(
            as_f32(&tmin[0]).abs().max(as_f32(&tmax[0]).abs()),
            as_f32(&tmin[1]).abs().max(as_f32(&tmax[1]).abs()),
            as_f32(&tmin[2]).abs().max(as_f32(&tmax[2]).abs()),
        );
        if target_value
            .get("normalized")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let component_type = target_value
                .get("componentType")
                .and_then(Value::as_u64)
                .unwrap_or(5126) as u32;
            if let Some(scale) = normalized_component_scale(component_type) {
                vector = vector.multiply_scalar(scale);
            }
        }
        max_displacement = Vector3::new(
            max_displacement.x.max(vector.x),
            max_displacement.y.max(vector.y),
            max_displacement.z.max(vector.z),
        );
    }
    box_min = Vector3::new(
        box_min.x - max_displacement.x,
        box_min.y - max_displacement.y,
        box_min.z - max_displacement.z,
    );
    box_max = Vector3::new(
        box_max.x + max_displacement.x,
        box_max.y + max_displacement.y,
        box_max.z + max_displacement.z,
    );
    geometry.bounding_box = Some(three_math::Box3 {
        min: box_min,
        max: box_max,
    });
    let center = Vector3::new(
        (box_min.x + box_max.x) * 0.5,
        (box_min.y + box_max.y) * 0.5,
        (box_min.z + box_max.z) * 0.5,
    );
    let radius = box_min.distance_to(&box_max) * 0.5;
    geometry.bounding_sphere = Some(three_math::Sphere { center, radius });
    Ok(())
}

/// Adds morph target attributes to a geometry (1:1 with upstream
/// `addMorphTargets`).
///
/// Handles `POSITION`, `NORMAL` and `COLOR_0` morph targets. A target that
/// omits a semantic falls back to the geometry's base attribute (upstream
/// `geometry.attributes.<name>`).
fn add_morph_targets(
    geometry: &mut BufferGeometry,
    targets: &[BTreeMap<String, usize>],
    parser: &GltfParser,
) -> Result<()> {
    let mut has_position = false;
    let mut has_normal = false;
    let mut has_color = false;
    for target in targets {
        if target.contains_key("POSITION") {
            has_position = true;
        }
        if target.contains_key("NORMAL") {
            has_normal = true;
        }
        if target.contains_key("COLOR_0") {
            has_color = true;
        }
    }
    if !has_position && !has_normal && !has_color {
        return Ok(());
    }

    let mut positions: Vec<Attribute> = Vec::with_capacity(targets.len());
    let mut normals: Vec<Attribute> = Vec::with_capacity(targets.len());
    let mut colors: Vec<Attribute> = Vec::with_capacity(targets.len());
    for target in targets {
        if has_position {
            let accessor = if let Some(index) = target.get("POSITION") {
                parser.read_accessor(*index)?
            } else {
                geometry
                    .get_attribute("position")
                    .cloned()
                    .ok_or_else(|| LoaderError::InvalidData("morph target is missing POSITION and the geometry has no position attribute".to_string()))?
            };
            positions.push(accessor);
        }
        if has_normal {
            let accessor = if let Some(index) = target.get("NORMAL") {
                parser.read_accessor(*index)?
            } else {
                geometry.get_attribute("normal").cloned().ok_or_else(|| {
                    LoaderError::InvalidData(
                        "morph target is missing NORMAL and the geometry has no normal attribute"
                            .to_string(),
                    )
                })?
            };
            normals.push(accessor);
        }
        if has_color {
            let accessor = if let Some(index) = target.get("COLOR_0") {
                parser.read_accessor(*index)?
            } else {
                geometry.get_attribute("color").cloned().ok_or_else(|| {
                    LoaderError::InvalidData(
                        "morph target is missing COLOR_0 and the geometry has no color attribute"
                            .to_string(),
                    )
                })?
            };
            colors.push(accessor);
        }
    }
    if has_position {
        geometry
            .morph_attributes
            .insert("position".to_string(), positions);
    }
    if has_normal {
        geometry
            .morph_attributes
            .insert("normal".to_string(), normals);
    }
    if has_color {
        geometry
            .morph_attributes
            .insert("color".to_string(), colors);
    }
    geometry.morph_targets_relative = true;
    Ok(())
}

/// Converts a triangle strip / fan geometry to triangles (1:1 with upstream
/// `BufferGeometryUtils.toTrianglesDrawMode`).
fn to_triangles_draw_mode(geometry: &mut BufferGeometry, triangle_fan: bool) -> Result<()> {
    let index = if let Some(index) = geometry.index.clone() {
        index
    } else {
        let Some(position) = geometry.get_attribute("position").cloned() else {
            return Err(LoaderError::InvalidData(
                "THREE.GLTFLoader: Undefined position attribute. Processing not possible."
                    .to_string(),
            ));
        };
        let values: Vec<u32> = (0..position.count()).collect();
        let index = IndexArray::from_vec(values);
        geometry.set_index(index.clone());
        index
    };

    let count = index.count();
    if count < 3 {
        return Ok(());
    }
    let number_of_triangles = count - 2;
    let mut new_indices = Vec::with_capacity(number_of_triangles as usize * 3);
    if triangle_fan {
        let first = index.get(0);
        for i in 1..=number_of_triangles {
            new_indices.push(first);
            new_indices.push(index.get(i));
            new_indices.push(index.get(i + 1));
        }
    } else {
        for i in 0..number_of_triangles {
            if i % 2 == 0 {
                new_indices.push(index.get(i));
                new_indices.push(index.get(i + 1));
                new_indices.push(index.get(i + 2));
            } else {
                new_indices.push(index.get(i + 2));
                new_indices.push(index.get(i + 1));
                new_indices.push(index.get(i));
            }
        }
    }
    geometry.set_index(IndexArray::from_vec(new_indices));
    geometry.clear_groups();
    Ok(())
}

/// Extracts the spline-vertex values from a CUBICSPLINE output accessor.
///
/// glTF stores `[inTangent, splineVertex, outTangent]` per keyframe; the
/// `three-animation` crate has no CUBICSPLINE interpolant, so the loader bakes
/// the spline vertices into a LINEAR track (the keyframe values are exact; the
/// tangents are dropped).
fn extract_cubic_spline_vertices(values: &[f32], value_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len() / 3);
    for chunk in values.chunks_exact(value_size * 3) {
        out.extend_from_slice(&chunk[value_size..value_size * 2]);
    }
    out
}

/// Collects the morph target track names of a node (1:1 with upstream
/// `_createAnimationTracks.collectMorphTargets`).
///
/// Every `Mesh` owns a `morphTargetInfluences` array (possibly empty), so
/// every mesh in the *shallow* subtree contributes its name: the node itself,
/// plus its direct children when the node is a `Group` (multi-primitive
/// meshes). Empty names are skipped because `Object3D` has no `uuid` fallback
/// in three-rs and an empty track name cannot be bound.
fn collect_morph_target_names(world: &World, root: ObjectHandle, names: &mut Vec<String>) {
    collect_morph_target_name(world, root, names);
    let is_group = world
        .object(root)
        .is_some_and(|object| object.kind == ObjectKind::Group);
    if is_group {
        let children = world
            .object(root)
            .map_or_else(Vec::new, |object| object.children.clone());
        for child in children {
            collect_morph_target_name(world, child, names);
        }
    }
}

/// Collects `object.name` when `object` is a mesh (upstream
/// `collectMorphTargets`).
fn collect_morph_target_name(world: &World, handle: ObjectHandle, names: &mut Vec<String>) {
    let Some(object) = world.object(handle) else {
        return;
    };
    if !matches!(object.kind, ObjectKind::Mesh(_)) {
        return;
    }
    if !object.name.is_empty() {
        names.push(object.name.clone());
    }
}

/// Returns the animation target name for a node.
fn node_name_for_animation(
    world: &World,
    node_cache: &HashMap<usize, ObjectHandle>,
    node_index: usize,
) -> String {
    if let Some(&handle) = node_cache.get(&node_index) {
        if let Some(object) = world.object(handle) {
            if !object.name.is_empty() {
                return object.name.clone();
            }
        }
    }
    node_index.to_string()
}

/// Sets a texture field on the physical material parameters by name.
fn set_texture_field(
    parameters: &mut MeshPhysicalMaterialParameters,
    name: &str,
    texture: TextureHandle,
) {
    match name {
        "map" => parameters.map = Some(texture),
        "metalnessMap" => parameters.metalness_map = Some(texture),
        "roughnessMap" => parameters.roughness_map = Some(texture),
        "normalMap" => parameters.normal_map = Some(texture),
        "aoMap" => parameters.ao_map = Some(texture),
        "emissiveMap" => parameters.emissive_map = Some(texture),
        "bumpMap" => parameters.bump_map = Some(texture),
        "displacementMap" => parameters.displacement_map = Some(texture),
        "alphaMap" => parameters.alpha_map = Some(texture),
        "envMap" => parameters.env_map = Some(texture),
        "clearcoatMap" => parameters.clearcoat_map = Some(texture),
        "clearcoatRoughnessMap" => parameters.clearcoat_roughness_map = Some(texture),
        "clearcoatNormalMap" => parameters.clearcoat_normal_map = Some(texture),
        "sheenColorMap" => parameters.sheen_color_map = Some(texture),
        "sheenRoughnessMap" => parameters.sheen_roughness_map = Some(texture),
        "transmissionMap" => parameters.transmission_map = Some(texture),
        "thicknessMap" => parameters.thickness_map = Some(texture),
        "specularIntensityMap" => parameters.specular_intensity_map = Some(texture),
        "specularColorMap" => parameters.specular_color_map = Some(texture),
        "iridescenceMap" => parameters.iridescence_map = Some(texture),
        "iridescenceThicknessMap" => parameters.iridescence_thickness_map = Some(texture),
        "anisotropyMap" => parameters.anisotropy_map = Some(texture),
        "diffuseRoughnessMap" => parameters.diffuse_roughness_map = Some(texture),
        "retroreflectivityMap" => parameters.retroreflectivity_map = Some(texture),
        _ => {}
    }
}

/// Applies the per-primitive material flags to standard parameters.
fn apply_material_flags(parameters: &mut MeshStandardMaterialParameters, flags: MaterialFlags) {
    if flags.vertex_colors {
        parameters.vertex_colors = true;
    }
    if flags.flat_shading {
        parameters.flat_shading = true;
    }
    if flags.derivative_tangents {
        parameters.normal_scale.y *= -1.0;
    }
}

/// Applies the per-primitive material flags to physical parameters.
fn apply_material_flags_physical(
    parameters: &mut MeshPhysicalMaterialParameters,
    flags: MaterialFlags,
) {
    if flags.vertex_colors {
        parameters.vertex_colors = true;
    }
    if flags.flat_shading {
        parameters.flat_shading = true;
    }
    if flags.derivative_tangents {
        parameters.normal_scale.y *= -1.0;
        parameters.clearcoat_normal_scale.y *= -1.0;
    }
}

/// Applies the per-primitive material flags to basic parameters.
fn apply_material_flags_basic(parameters: &mut MeshBasicMaterialParameters, flags: MaterialFlags) {
    if flags.vertex_colors {
        parameters.vertex_colors = true;
    }
    if flags.flat_shading {
        parameters.flat_shading = true;
    }
    let _ = flags.derivative_tangents;
}

/// Applies the per-primitive material flags to points parameters.
fn apply_material_flags_points(parameters: &mut PointsMaterialParameters, flags: MaterialFlags) {
    if flags.vertex_colors {
        parameters.vertex_colors = true;
    }
    if flags.flat_shading {
        parameters.flat_shading = true;
    }
    let _ = flags.derivative_tangents;
}

/// Applies the per-primitive material flags to line parameters.
fn apply_material_flags_line(parameters: &mut LineBasicMaterialParameters, flags: MaterialFlags) {
    if flags.vertex_colors {
        parameters.vertex_colors = true;
    }
    if flags.flat_shading {
        parameters.flat_shading = true;
    }
    let _ = flags.derivative_tangents;
}

/// Reads a `f32` from a JSON value (default `0.0`).
fn as_f32(value: &Value) -> f32 {
    value.as_f64().map_or(0.0, |v| v as f32)
}

/// Reads a 3-element `f32` array from a JSON value.
fn f32_array3(value: Option<&Value>) -> Option<[f32; 3]> {
    let array = value?.as_array()?;
    if array.len() < 3 {
        return None;
    }
    Some([as_f32(&array[0]), as_f32(&array[1]), as_f32(&array[2])])
}

/// Reads a 4-element `f32` array from a JSON value.
fn f32_array4(value: Option<&Value>) -> Option<[f32; 4]> {
    let array = value?.as_array()?;
    if array.len() < 4 {
        return None;
    }
    Some([
        as_f32(&array[0]),
        as_f32(&array[1]),
        as_f32(&array[2]),
        as_f32(&array[3]),
    ])
}

/// Assigns glTF `extras` to a geometry's `user_data`.
fn assign_extras_to_geometry(extras: &Value, geometry: &mut BufferGeometry) {
    if let Some(object) = extras.as_object() {
        let mut user_data = GeoValue::Object(HashMap::new());
        for (key, value) in object {
            if let Some(converted) = json_to_geo_value(value) {
                if let GeoValue::Object(map) = &mut user_data {
                    map.insert(key.clone(), converted);
                }
            }
        }
        geometry.user_data = user_data;
    }
}

/// Converts a JSON value to the crate-local [`GeoValue`].
fn json_to_geo_value(value: &Value) -> Option<GeoValue> {
    match value {
        Value::Null => Some(GeoValue::Null),
        Value::Bool(boolean) => Some(GeoValue::Bool(*boolean)),
        Value::Number(number) => number.as_f64().map(GeoValue::Number),
        Value::String(string) => Some(GeoValue::String(string.clone())),
        Value::Array(array) => {
            let mut out = Vec::with_capacity(array.len());
            for item in array {
                out.push(json_to_geo_value(item)?);
            }
            Some(GeoValue::Array(out))
        }
        Value::Object(object) => {
            let mut map = HashMap::new();
            for (key, item) in object {
                map.insert(key.clone(), json_to_geo_value(item)?);
            }
            Some(GeoValue::Object(map))
        }
    }
}

#[cfg(test)]
mod tests {
    // `assert!(x.is_empty())` is the idiomatic test assertion; clippy's
    // preferred `assert_eq!(x, [])` is less readable here.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use three_core::MeshHandle;
    use three_geometries::BufferGeometry;

    // ------------------------------------------------------------------
    // Test helpers
    // ------------------------------------------------------------------

    /// A minimal triangle glTF: one mesh, one node, one scene.
    fn triangle_json() -> (Value, Vec<u8>) {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::with_capacity(36);
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0", "generator": "three-rs-test" },
            "scene": 0,
            "scenes": [{ "name": "Scene", "nodes": [0] }],
            "nodes": [{ "name": "Triangle", "mesh": 0, "translation": [1.0, 2.0, 3.0] }],
            "meshes": [{
                "name": "TriMesh",
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "mode": 4
                }]
            }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36, "target": 34962 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        (json, bin)
    }

    /// Encodes bytes as base64 (test-only).
    fn base64_encode(input: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
            out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
            if chunk.len() > 1 {
                out.push(ALPHABET[(triple >> 6) as usize & 63] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(ALPHABET[triple as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    /// Wraps a JSON document and a BIN payload into a GLB container.
    fn glb_from(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while bin_bytes.len() % 4 != 0 {
            bin_bytes.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(BINARY_EXTENSION_HEADER_MAGIC);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&BINARY_EXTENSION_CHUNK_TYPE_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&BINARY_EXTENSION_CHUNK_TYPE_BIN.to_le_bytes());
        out.extend_from_slice(&bin_bytes);
        out
    }

    /// Parses the triangle glTF from JSON + base64 buffer.
    fn parse_triangle_json() -> GltfDocument {
        let (json, _) = triangle_json();
        let bytes = serde_json::to_vec(&json).unwrap();
        GltfLoader::new().parse(&bytes).unwrap()
    }

    /// Parses the triangle glTF from a GLB container.
    fn parse_triangle_glb() -> GltfDocument {
        let (json, bin) = triangle_json();
        let bytes = glb_from(&json, &bin);
        GltfLoader::new().parse(&bytes).unwrap()
    }

    /// Returns the first mesh handle in a scene.
    fn first_mesh(scene: &Scene) -> (ObjectHandle, MeshHandle) {
        let root = scene.root();
        let object = scene.object(root);
        let child = object.children[0];
        let mesh = match scene.object(child).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected a mesh, got {other:?}"),
        };
        (child, mesh)
    }

    // ------------------------------------------------------------------
    // Container parsing
    // ------------------------------------------------------------------

    #[test]
    fn gltf_load_binary() {
        let document = parse_triangle_glb();
        assert_eq!(document.scenes.len(), 1);
        assert_eq!(document.scene, 0);
        assert_eq!(document.asset.version, "2.0");
        assert_eq!(document.asset.generator, "three-rs-test");
    }

    #[test]
    fn gltf_load_gltf_json() {
        let document = parse_triangle_json();
        assert_eq!(document.scenes.len(), 1);
        assert_eq!(document.asset.version, "2.0");
    }

    #[test]
    fn gltf_parse_scene_graph() {
        let document = parse_triangle_json();
        let scene = &document.scenes[0];
        let root = scene.root();
        assert_eq!(scene.object(root).name, "Scene");
        assert_eq!(scene.object(root).children.len(), 1);
        let child = scene.object(root).children[0];
        assert_eq!(scene.object(child).name, "Triangle");
        assert_eq!(scene.object(child).position, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(scene.object(child).parent, Some(root));
    }

    #[test]
    fn gltf_parse_meshes() {
        let document = parse_triangle_json();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        assert!(!mesh.geometry.is_null());
        assert!(!mesh.material.is_null());
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        assert_eq!(geometry.get_attribute("position").unwrap().count(), 3);
        assert_eq!(geometry.get_attribute("position").unwrap().item_size(), 3);
        assert!(geometry.index().is_none());
        assert!(geometry.bounding_box.is_some());
        assert!(geometry.bounding_sphere.is_some());
        let bbox = geometry.bounding_box.as_ref().unwrap();
        assert!((bbox.min.x - 0.0).abs() < 1e-6);
        assert!((bbox.max.x - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gltf_parse_position_values() {
        let document = parse_triangle_json();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        let position = match geometry.get_attribute("position").unwrap() {
            Attribute::F32(attribute) => attribute,
            other => panic!("expected F32 attribute, got {other:?}"),
        };
        assert_eq!(position.array.len(), 9);
        assert!((position.array[0] - 0.0).abs() < 1e-6);
        assert!((position.array[3] - 1.0).abs() < 1e-6);
        assert!((position.array[7] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gltf_parse_indexed_mesh() {
        let positions: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let indices: [u16; 6] = [0, 1, 2, 1, 3, 2];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        for value in indices {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "mode": 4
            }] }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
                { "buffer": 0, "byteOffset": 48, "byteLength": 12 }
            ],
            "buffers": [{ "byteLength": 60, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        assert_eq!(geometry.index().unwrap().count(), 6);
        let index = geometry.index().unwrap();
        assert_eq!(index.get(0), 0);
        assert_eq!(index.get(5), 2);
    }

    #[test]
    fn gltf_parse_triangle_strip() {
        let positions: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "mode": 5
            }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 48 }],
            "buffers": [{ "byteLength": 48, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        // 4 vertices -> 2 triangles -> 6 indices.
        assert_eq!(geometry.index().unwrap().count(), 6);
    }

    // ------------------------------------------------------------------
    // Materials
    // ------------------------------------------------------------------

    #[test]
    fn gltf_parse_materials() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "RedMetal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.2, 0.1, 1.0],
                    "metallicFactor": 0.75,
                    "roughnessFactor": 0.25
                },
                "doubleSided": true,
                "alphaMode": "BLEND"
            }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshStandardMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "RedMetal");
        assert!((material.parameters.color.r - 0.8).abs() < 1e-6);
        assert!((material.parameters.color.g - 0.2).abs() < 1e-6);
        assert!((material.parameters.color.b - 0.1).abs() < 1e-6);
        assert!((material.parameters.opacity - 1.0).abs() < 1e-6);
        assert!((material.parameters.metalness - 0.75).abs() < 1e-6);
        assert!((material.parameters.roughness - 0.25).abs() < 1e-6);
        assert_eq!(material.parameters.side, Side::Double);
        assert!(material.parameters.transparent);
        assert!(!material.parameters.depth_write);
    }

    #[test]
    fn gltf_parse_unlit_material() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "Unlit",
                "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 0.0, 1.0] },
                "extensions": { "KHR_materials_unlit": {} }
            }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshBasicMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "Unlit");
        assert!((material.parameters.color.g - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gltf_parse_physical_material() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "CarPaint",
                "pbrMetallicRoughness": { "baseColorFactor": [0.1, 0.2, 0.3, 1.0] },
                "extensions": {
                    "KHR_materials_clearcoat": {
                        "clearcoatFactor": 1.0,
                        "clearcoatRoughnessFactor": 0.05
                    }
                }
            }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "CarPaint");
        assert!((material.parameters.clearcoat - 1.0).abs() < 1e-6);
        assert!((material.parameters.clearcoat_roughness - 0.05).abs() < 1e-6);
    }

    // ------------------------------------------------------------------
    // Textures
    // ------------------------------------------------------------------

    /// A 2x2 red PNG.
    fn red_png() -> Vec<u8> {
        // Minimal PNG: 2x2, RGBA, all red.
        let mut png = Vec::new();
        // Signature
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        // IHDR
        let ihdr: [u8; 13] = [
            0, 0, 0, 2, // width
            0, 0, 0, 2, // height
            8, // bit depth
            6, // color type RGBA
            0, 0, 0,
        ];
        write_png_chunk(&mut png, *b"IHDR", &ihdr);
        // IDAT: 2 scanlines, each filter byte 0 + 4 bytes RGBA
        let mut raw = Vec::new();
        for _ in 0..2 {
            raw.push(0);
            raw.extend_from_slice(&[255, 0, 0, 255, 255, 0, 0, 255]);
        }
        let mut compressed = Vec::new();
        // Stored (uncompressed) deflate blocks.
        compressed.push(0x78);
        compressed.push(0x01);
        let len = raw.len() as u16;
        compressed.push(0x01); // final block, stored
        compressed.extend_from_slice(&len.to_le_bytes());
        compressed.extend_from_slice(&(!len).to_le_bytes());
        compressed.extend_from_slice(&raw);
        let crc = crc32(&compressed);
        compressed.extend_from_slice(&crc.to_be_bytes());
        write_png_chunk(&mut png, *b"IDAT", &compressed);
        write_png_chunk(&mut png, *b"IEND", &[]);
        png
    }

    fn write_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(&kind);
        crc_input.extend_from_slice(data);
        let crc = crc32(&crc_input);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn gltf_parse_textures() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let png = red_png();
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let png_start = bin.len();
        bin.extend_from_slice(&png);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 }
                }
            }],
            "textures": [{ "source": 0, "sampler": 0 }],
            "samplers": [{ "magFilter": 9728, "minFilter": 9987, "wrapS": 33071, "wrapT": 10497 }],
            "images": [{ "bufferView": 1, "mimeType": "image/png", "name": "red" }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": png_start, "byteLength": png.len() }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let texture = scene
            .world
            .texture::<Texture>(document.textures[0])
            .unwrap();
        assert_eq!(texture.name, "red");
        assert_eq!(texture.mag_filter, TextureFilter::Nearest);
        assert_eq!(texture.min_filter, TextureFilter::LinearMipmapLinear);
        assert_eq!(texture.wrap_s, Wrapping::ClampToEdge);
        assert_eq!(texture.wrap_t, Wrapping::Repeat);
        assert!(!texture.flip_y);
        assert!(texture.source.data.as_image().is_some());
        let image = texture.source.data.as_image().unwrap();
        assert_eq!(image.width(), 2);
        assert_eq!(image.height(), 2);
    }

    // ------------------------------------------------------------------
    // Animations
    // ------------------------------------------------------------------

    #[test]
    fn gltf_parse_animations() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // times: [0, 1]; translations: [0,0,0] -> [1,2,3]
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let times_start = bin.len();
        for value in [0.0f32, 1.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let output_start = bin.len();
        for value in [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Animated", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "animations": [{
                "name": "Move",
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }],
                "samplers": [{ "input": 1, "output": 2, "interpolation": "LINEAR" }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR",
                  "min": [0.0], "max": [1.0] },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 2.0, 3.0] }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": times_start, "byteLength": 8 },
                { "buffer": 0, "byteOffset": output_start, "byteLength": 24 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.animations.len(), 1);
        let clip = &document.animations[0];
        assert_eq!(clip.name, "Move");
        assert_eq!(clip.tracks.len(), 1);
        let track = &clip.tracks[0];
        assert_eq!(track.name(), "Animated.position");
        assert_eq!(track.times(), &[0.0, 1.0]);
        assert_eq!(track.values(), &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        assert!((clip.duration - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gltf_parse_animation_step() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let times_start = bin.len();
        for value in [0.0f32, 1.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let output_start = bin.len();
        for value in [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Animated", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "animations": [{
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }],
                "samplers": [{ "input": 1, "output": 2, "interpolation": "STEP" }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": times_start, "byteLength": 8 },
                { "buffer": 0, "byteOffset": output_start, "byteLength": 24 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let track = &document.animations[0].tracks[0];
        assert_eq!(track.interpolation(), InterpolateMode::Discrete);
    }

    #[test]
    fn gltf_parse_animation_cubic_spline() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let times_start = bin.len();
        for value in [0.0f32, 1.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let output_start = bin.len();
        // CUBICSPLINE: 2 keyframes * 3 (in, vertex, out) * 3 components.
        for value in [
            0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Animated", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "animations": [{
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }],
                "samplers": [{ "input": 1, "output": 2, "interpolation": "CUBICSPLINE" }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": times_start, "byteLength": 8 },
                { "buffer": 0, "byteOffset": output_start, "byteLength": 72 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        let track = &document.animations[0].tracks[0];
        assert_eq!(track.times(), &[0.0, 1.0]);
        assert_eq!(track.values().len(), 6);
        assert_eq!(track.interpolation(), InterpolateMode::Linear);
    }

    // ------------------------------------------------------------------
    // Cameras
    // ------------------------------------------------------------------

    #[test]
    fn gltf_parse_cameras() {
        let yfov = std::f32::consts::FRAC_PI_4;
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Persp", "camera": 0 },
                { "name": "Ortho", "camera": 1 }
            ],
            "cameras": [
                {
                    "name": "MainCamera",
                    "type": "perspective",
                    "perspective": { "yfov": yfov, "znear": 0.1, "zfar": 100.0, "aspectRatio": 1.5 }
                },
                {
                    "name": "OrthoCamera",
                    "type": "orthographic",
                    "orthographic": { "xmag": 10.0, "ymag": 10.0, "znear": 0.1, "zfar": 100.0 }
                }
            ]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.cameras.len(), 2);
        let perspective = &document.cameras[0];
        assert!(perspective.is_perspective());
        assert!((perspective.fov().unwrap() - 45.0).abs() < 1e-3);
        assert!((perspective.aspect().unwrap() - 1.5).abs() < 1e-6);
        assert!((perspective.near - 0.1).abs() < 1e-6);
        assert!((perspective.far - 100.0).abs() < 1e-6);
        let orthographic = &document.cameras[1];
        assert!(orthographic.is_orthographic());
        let bounds = orthographic.ortho_bounds().unwrap();
        assert!((bounds.0 - -10.0).abs() < 1e-6);
        assert!((bounds.1 - 10.0).abs() < 1e-6);
        assert!((bounds.2 - 10.0).abs() < 1e-6);
        assert!((bounds.3 - -10.0).abs() < 1e-6);
    }

    // ------------------------------------------------------------------
    // Skins
    // ------------------------------------------------------------------

    /// Appends little-endian `f32` values to `bin`.
    fn push_f32_slice(bin: &mut Vec<u8>, values: &[f32]) {
        for value in values {
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// A standard skinned-mesh fixture: 3 vertices with POSITION + JOINTS_0 +
    /// WEIGHTS_0, one bone and one skin with an identity inverse bind matrix.
    ///
    /// The caller may mutate the returned JSON (extra nodes / meshes / skins)
    /// before parsing; the binary payload is already embedded.
    fn skinned_fixture(weights: [f32; 12]) -> (Value, Vec<u8>) {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let joints: [u8; 12] = [0; 12];
        let mut bin = Vec::new();
        push_f32_slice(&mut bin, &positions);
        bin.extend_from_slice(&joints);
        push_f32_slice(&mut bin, &weights);
        let ibm_start = bin.len();
        for i in 0..16 {
            let value = if i % 5 == 0 { 1.0f32 } else { 0.0 };
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Bone0", "translation": [0.0, 0.0, 0.0] },
                { "name": "Skinned", "mesh": 0, "skin": 0 }
            ],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
                "mode": 4
            }] }],
            "skins": [{ "joints": [0], "inverseBindMatrices": 3 }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": 36, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 1, "componentType": 5126, "count": 1, "type": "MAT4" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 96 },
                { "buffer": 0, "byteOffset": ibm_start, "byteLength": 64 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        (json, bin)
    }

    /// A morph-target fixture with `target_count` POSITION targets.
    ///
    /// `mesh_weights` / `node_weights` are injected as mesh / node `weights`;
    /// `extras` is injected as the mesh `extras`.
    fn morph_fixture(
        target_count: usize,
        mesh_weights: Option<Vec<f32>>,
        node_weights: Option<Vec<f32>>,
        extras: Option<Value>,
    ) -> Value {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // A relative morph delta: vertex 1 moves +1 on Y.
        let delta: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let mut bin = Vec::new();
        push_f32_slice(&mut bin, &positions);
        let mut accessors = vec![serde_json::json!({
            "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
        })];
        let mut targets = Vec::new();
        for _ in 0..target_count {
            let start = bin.len();
            push_f32_slice(&mut bin, &delta);
            accessors.push(serde_json::json!({
                "bufferView": 0, "byteOffset": start, "componentType": 5126, "count": 3,
                "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 0.0]
            }));
            targets.push(serde_json::json!({ "POSITION": accessors.len() - 1 }));
        }
        let mut mesh = serde_json::json!({
            "name": "MorphMesh",
            "primitives": [{ "attributes": { "POSITION": 0 }, "targets": targets, "mode": 4 }]
        });
        if let Some(weights) = mesh_weights {
            mesh["weights"] = serde_json::json!(weights);
        }
        if let Some(extras) = extras {
            mesh["extras"] = extras;
        }
        let mut node = serde_json::json!({ "name": "Morphy", "mesh": 0 });
        if let Some(weights) = node_weights {
            node["weights"] = serde_json::json!(weights);
        }
        serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [node],
            "meshes": [mesh],
            "accessors": accessors,
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        })
    }

    /// Collects every mesh (object handle + payload) in a scene subtree.
    fn collect_meshes(
        scene: &Scene,
        handle: ObjectHandle,
        out: &mut Vec<(ObjectHandle, MeshHandle)>,
    ) {
        let object = scene.object(handle);
        if let ObjectKind::Mesh(mesh) = object.kind {
            out.push((handle, mesh));
        }
        for &child in &object.children {
            collect_meshes(scene, child, out);
        }
    }

    /// Parses a glTF JSON value.
    fn parse_skinned(json: Value) -> GltfDocument {
        GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap()
    }

    #[test]
    fn gltf_skins() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        // Two bones, each with a 4x4 identity inverse bind matrix.
        let ibm_start = bin.len();
        for _ in 0..2 {
            for i in 0..16 {
                let value = if i % 5 == 0 { 1.0f32 } else { 0.0 };
                bin.extend_from_slice(&value.to_le_bytes());
            }
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 3] }],
            "nodes": [
                { "name": "Armature", "children": [1, 2] },
                { "name": "Bone0", "translation": [0.0, 0.0, 0.0] },
                { "name": "Bone1", "translation": [1.0, 0.0, 0.0] },
                { "name": "Skinned", "mesh": 0, "skin": 0 }
            ],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
                "mode": 4
            }] }],
            "skins": [{ "joints": [1, 2], "inverseBindMatrices": 3 }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": 36, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "MAT4" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 96 },
                { "buffer": 0, "byteOffset": ibm_start, "byteLength": 128 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.skeletons.len(), 1);
        let scene = &document.scenes[0];
        let root = scene.root();
        let armature = scene.object(root).children[0];
        assert_eq!(scene.object(armature).children.len(), 2);
        let bone0 = scene.object(armature).children[0];
        assert_eq!(scene.object(bone0).kind, ObjectKind::Bone);
        // Find the skinned mesh.
        let mut skinned = None;
        for (_, object) in scene.world.objects.iter() {
            if let ObjectKind::Mesh(mesh) = object.kind {
                if scene.mesh(mesh).skeleton.is_some() {
                    skinned = Some(mesh);
                }
            }
        }
        let mesh = skinned.expect("a skinned mesh");
        let mesh = scene.mesh(mesh);
        let skeleton_handle = mesh.skeleton.unwrap();
        let skeleton = document.skeletons.get(skeleton_handle).unwrap();
        assert_eq!(skeleton.bones.len(), 2);
        assert_eq!(skeleton.bone_inverses.len(), 2);
        // `mesh.bind(skeleton, _identityMatrix)`.
        assert_eq!(mesh.bind_matrix, Matrix4::identity());
        assert_eq!(mesh.bind_matrix_inverse, Matrix4::identity());
        // The geometry carries the skinning attributes.
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        assert!(geometry.has_attribute("skinIndex"));
        assert!(geometry.has_attribute("skinWeight"));
    }

    /// The loader creates exactly one mesh object per glTF primitive.
    ///
    /// Regression test for the comparison-harness gap "the glTF loader creates
    /// extra mesh objects" (Fox.glb: 28 meshes for 1 skinned mesh;
    /// TransmissionTest: 27 meshes for 22 primitives). The scene graph must
    /// contain one `ObjectKind::Mesh` per primitive, and the mesh arena must
    /// stay dense: one payload per mesh object plus the root padding slot
    /// (`insert_mesh_object` indexes payloads by object dense index). Loading
    /// the meshes before the rest of the graph keeps the arena at 5 slots for
    /// 4 primitives; without the pre-pass it grows to the full object count.
    #[test]
    fn gltf_mesh_count_matches_primitives() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "Root", "children": [1, 2, 3, 4, 5] },
                { "name": "Empty0" },
                { "name": "Empty1" },
                { "name": "Single0", "mesh": 0 },
                { "name": "Single1", "mesh": 1 },
                { "name": "Multi", "mesh": 2 }
            ],
            "meshes": [
                { "name": "Mesh0", "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] },
                { "name": "Mesh1", "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] },
                { "name": "Mesh2", "primitives": [
                    { "attributes": { "POSITION": 0 }, "mode": 4 },
                    { "attributes": { "POSITION": 0 }, "mode": 4 }
                ] }
            ],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let mut meshes = Vec::new();
        collect_meshes(scene, scene.root(), &mut meshes);
        assert_eq!(meshes.len(), 4, "one mesh object per primitive");
        // 4 mesh payloads + the root padding slot. The two empty nodes and the
        // multi-primitive group must not add payloads.
        assert_eq!(scene.world.meshes.len(), 5);
    }

    /// A skinned mesh is a single mesh object regardless of the bone count.
    ///
    /// Fox.glb has 24 bones and one skinned mesh; the bones are `Bone` objects,
    /// not meshes.
    #[test]
    fn gltf_skinned_mesh_count() {
        let (json, _) =
            skinned_fixture([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let mut meshes = Vec::new();
        collect_meshes(scene, scene.root(), &mut meshes);
        assert_eq!(meshes.len(), 1, "one skinned mesh object");
        // 1 mesh payload + the root padding slot; the bone node adds none.
        assert_eq!(scene.world.meshes.len(), 2);
    }

    #[test]
    fn gltf_skin_shared_skin_cache() {
        let (mut json, _) =
            skinned_fixture([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // Two nodes reference the same mesh definition and the same skin.
        json["scenes"][0]["nodes"] = serde_json::json!([0, 1, 2]);
        json["nodes"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "name": "SkinnedB", "mesh": 0, "skin": 0 }));
        let document = parse_skinned(json);
        // Upstream caches the skin dependency: one Skeleton for both nodes.
        assert_eq!(document.skeletons.len(), 1);
        let scene = &document.scenes[0];
        let mut meshes = Vec::new();
        collect_meshes(scene, scene.root(), &mut meshes);
        assert_eq!(meshes.len(), 2);
        let first = scene.mesh(meshes[0].1).skeleton;
        let second = scene.mesh(meshes[1].1).skeleton;
        assert!(first.is_some());
        assert_eq!(first, second);
    }

    #[test]
    fn gltf_skin_normalize_weights() {
        // Malformed weights: vertex 0 sums to 2, vertex 1 to 0, vertex 2 to 1.
        let (json, _) =
            skinned_fixture([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]);
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let mut meshes = Vec::new();
        collect_meshes(scene, scene.root(), &mut meshes);
        let mesh = scene.mesh(meshes[0].1);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        let weights = match geometry.get_attribute("skinWeight").unwrap() {
            Attribute::F32(attribute) => attribute,
            other => panic!("expected F32 skinWeight, got {other:?}"),
        };
        // `normalizeSkinWeights`: 1 / manhattanLength, zero -> (1, 0, 0, 0).
        assert!((weights.array[0] - 1.0).abs() < 1e-6);
        assert!((weights.array[4] - 1.0).abs() < 1e-6);
        assert!((weights.array[8] - 0.5).abs() < 1e-6);
        assert!((weights.array[9] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn gltf_skin_bind_before_children() {
        // The skin is on the parent node; the child mesh must NOT be bound
        // (upstream binds the skeleton before the children are added).
        let (mut json, _) =
            skinned_fixture([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        json["scenes"][0]["nodes"] = serde_json::json!([0, 1]);
        json["nodes"] = serde_json::json!([
            { "name": "Bone0", "translation": [0.0, 0.0, 0.0] },
            { "name": "Parent", "mesh": 0, "skin": 0, "children": [2] },
            { "name": "Child", "mesh": 1 }
        ]);
        json["meshes"] = serde_json::json!([
            { "primitives": [{ "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }, "mode": 4 }] },
            { "primitives": [{ "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }, "mode": 4 }] }
        ]);
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let parent = scene.object(root).children[1];
        let ObjectKind::Mesh(parent_mesh) = scene.object(parent).kind else {
            panic!("expected a mesh");
        };
        assert!(scene.mesh(parent_mesh).skeleton.is_some());
        let child = scene.object(parent).children[0];
        let ObjectKind::Mesh(child_mesh) = scene.object(child).kind else {
            panic!("expected a mesh");
        };
        assert!(scene.mesh(child_mesh).skeleton.is_none());
    }

    #[test]
    fn gltf_skin_joint_in_scene_graph() {
        // The joint is loaded shallow by the skin *before* the scene graph
        // reaches it; its children must still be added (the upstream
        // dependency cache only short-circuits the full loadNode).
        let (mut json, _) =
            skinned_fixture([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // Scene roots: Skinned first, then Bone0 (which has a child).
        json["scenes"][0]["nodes"] = serde_json::json!([1, 0]);
        json["nodes"] = serde_json::json!([
            { "name": "Bone0", "children": [2] },
            { "name": "Skinned", "mesh": 0, "skin": 0 },
            { "name": "ChildOfBone" }
        ]);
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let skinned = scene.object(root).children[0];
        let bone0 = scene.object(root).children[1];
        assert_eq!(scene.object(bone0).name, "Bone0");
        assert_eq!(scene.object(bone0).children.len(), 1);
        let child = scene.object(bone0).children[0];
        assert_eq!(scene.object(child).name, "ChildOfBone");
        // The skinned mesh is still bound.
        let ObjectKind::Mesh(mesh) = scene.object(skinned).kind else {
            panic!("expected a mesh");
        };
        assert!(scene.mesh(mesh).skeleton.is_some());
    }

    // ------------------------------------------------------------------
    // Morph targets
    // ------------------------------------------------------------------

    #[test]
    fn gltf_morph() {
        // Node-level weights override mesh-level weights (upstream
        // `createNodeMesh`: `o.morphTargetInfluences[i] = nodeDef.weights[i]`).
        let json = morph_fixture(
            1,
            Some(vec![0.25]),
            Some(vec![0.5]),
            Some(serde_json::json!({ "targetNames": ["smile"] })),
        );
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        assert_eq!(mesh.morph_target_influences, vec![0.5]);
        assert_eq!(mesh.morph_target_dictionary.len(), 1);
        assert_eq!(mesh.morph_target_dictionary.get("smile"), Some(&0));
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        assert!(geometry.morph_targets_relative);
        let morphs = geometry.morph_attributes.get("position").unwrap();
        assert_eq!(morphs.len(), 1);
        match &morphs[0] {
            Attribute::F32(attribute) => {
                assert_eq!(attribute.array.len(), 9);
                assert!((attribute.array[4] - 1.0).abs() < 1e-6);
            }
            other => panic!("expected F32 morph attribute, got {other:?}"),
        }
    }

    #[test]
    fn gltf_morph_dictionary_index_names() {
        // No extras.targetNames: the dictionary falls back to the index
        // strings (`morphAttribute[m].name || String(m)`), and influences are
        // zero-initialised even without explicit weights.
        let document = parse_skinned(morph_fixture(2, None, None, None));
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        assert_eq!(mesh.morph_target_influences, vec![0.0, 0.0]);
        assert_eq!(mesh.morph_target_dictionary.len(), 2);
        assert_eq!(mesh.morph_target_dictionary.get("0"), Some(&0));
        assert_eq!(mesh.morph_target_dictionary.get("1"), Some(&1));
    }

    #[test]
    fn gltf_morph_target_names_mismatch() {
        // Invalid extras.targetNames length: the names are ignored and the
        // index-based dictionary is kept (upstream logs a warning).
        let document = parse_skinned(morph_fixture(
            1,
            None,
            None,
            Some(serde_json::json!({ "targetNames": ["a", "b"] })),
        ));
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        assert_eq!(mesh.morph_target_dictionary.len(), 1);
        assert_eq!(mesh.morph_target_dictionary.get("0"), Some(&0));
        assert!(mesh.morph_target_dictionary.get("a").is_none());
    }

    #[test]
    fn gltf_morph_color_target() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let colors: [f32; 12] = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let morph_positions: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let morph_colors: [f32; 12] = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let mut bin = Vec::new();
        push_f32_slice(&mut bin, &positions);
        let colors_start = bin.len();
        push_f32_slice(&mut bin, &colors);
        let morph_positions_start = bin.len();
        push_f32_slice(&mut bin, &morph_positions);
        let morph_colors_start = bin.len();
        push_f32_slice(&mut bin, &morph_colors);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Morphy", "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "COLOR_0": 1 },
                "targets": [{ "POSITION": 2, "COLOR_0": 3 }],
                "mode": 4
            }] }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": colors_start, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 0, "byteOffset": morph_positions_start, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": morph_colors_start, "componentType": 5126, "count": 3, "type": "VEC4" }
            ],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_skinned(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        assert!(geometry.morph_targets_relative);
        assert_eq!(geometry.morph_attributes.get("position").unwrap().len(), 1);
        let colors = geometry.morph_attributes.get("color").unwrap();
        assert_eq!(colors.len(), 1);
        match &colors[0] {
            Attribute::F32(attribute) => {
                assert_eq!(attribute.array.len(), 12);
                assert!((attribute.array[5] - 1.0).abs() < 1e-6);
            }
            other => panic!("expected F32 morph color, got {other:?}"),
        }
    }

    #[test]
    fn gltf_morph_animation_group_children() {
        // A multi-primitive mesh is a Group; the weights animation creates one
        // track per primitive mesh (upstream collectMorphTargets).
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let morph: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let mut bin = Vec::new();
        push_f32_slice(&mut bin, &positions);
        let morph_start = bin.len();
        push_f32_slice(&mut bin, &morph);
        let times_start = bin.len();
        push_f32_slice(&mut bin, &[0.0, 1.0]);
        let weights_start = bin.len();
        push_f32_slice(&mut bin, &[0.0, 1.0]);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Morphy", "mesh": 0 }],
            "meshes": [{ "primitives": [
                { "attributes": { "POSITION": 0 }, "targets": [{ "POSITION": 1 }], "mode": 4 },
                { "attributes": { "POSITION": 0 }, "targets": [{ "POSITION": 1 }], "mode": 4 }
            ] }],
            "animations": [{
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "weights" } }],
                "samplers": [{ "input": 2, "output": 3, "interpolation": "LINEAR" }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": morph_start, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": times_start, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 0, "byteOffset": weights_start, "componentType": 5126, "count": 2, "type": "SCALAR" }
            ],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_skinned(json);
        assert_eq!(document.animations.len(), 1);
        let tracks = &document.animations[0].tracks;
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].name(), "mesh_0.morphTargetInfluences");
        assert_eq!(tracks[1].name(), "mesh_0_1.morphTargetInfluences");
        assert_eq!(tracks[0].values(), &[0.0, 1.0]);
    }

    // ------------------------------------------------------------------
    // Decoder hooks
    // ------------------------------------------------------------------

    #[test]
    fn gltf_draco_hook() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_draco_mesh_compression"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "extensions": {
                    "KHR_draco_mesh_compression": {
                        "bufferView": 0,
                        "attributes": { "POSITION": 0 }
                    }
                },
                "mode": 4
            }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();

        // With a decoder registered, the hook is invoked.
        let mut loader = GltfLoader::new();
        let _ = loader.set_draco_decoder(Some(DracoDecoder::new().with_decode_fn(|_, _| {
            let mut geometry = BufferGeometry::new();
            geometry.set_attribute(
                "position",
                Attribute::F32(BufferAttribute::new(vec![0.0; 9], 3)),
            );
            Ok(geometry)
        })));
        let document = loader.parse(&bytes).unwrap();
        assert_eq!(document.scenes.len(), 1);
    }

    #[test]
    fn gltf_draco_without_decoder() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_draco_mesh_compression"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "extensions": {
                    "KHR_draco_mesh_compression": {
                        "bufferView": 0,
                        "attributes": { "POSITION": 0 }
                    }
                },
                "mode": 4
            }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();

        // Removing the decoder (the default without the `draco` feature)
        // yields an actionable error instead of a silent failure.
        let mut loader = GltfLoader::new();
        let _ = loader.set_draco_decoder(None);
        let error = loader.parse(&bytes).unwrap_err();
        match error {
            LoaderError::UnsupportedFeature(message) => {
                assert!(message.contains("set_draco_decoder"), "{message}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
    }

    #[test]
    fn gltf_ktx2_hook() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let ktx2 = vec![
            0xABu8, 0x4B, 0x54, 0x58, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        ];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let image_start = bin.len();
        bin.extend_from_slice(&ktx2);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_texture_basisu"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
            "textures": [{ "source": 0 }],
            "images": [{ "bufferView": 1, "mimeType": "image/ktx2" }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": image_start, "byteLength": ktx2.len() }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        let error = GltfLoader::new().parse(&bytes).unwrap_err();
        assert!(matches!(error, LoaderError::UnsupportedFeature(_)));

        let mut loader = GltfLoader::new();
        let _ = loader.set_ktx2_decoder(Some(Ktx2Decoder::new().with_decode_fn(|_| {
            let mut texture = Texture::new();
            texture.source.data = TextureData::Data(vec![0u8; 16]);
            Ok(texture)
        })));
        let document = loader.parse(&bytes).unwrap();
        assert_eq!(document.textures.len(), 1);
    }

    #[test]
    fn gltf_meshopt_hook() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["EXT_meshopt_compression"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{
                "buffer": 0, "byteLength": 36,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": 0, "byteLength": 36,
                        "count": 3, "byteStride": 12, "mode": "ATTRIBUTES", "filter": "NONE"
                    }
                }
            }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();

        // A registered decoder overrides the built-in one.
        let mut loader = GltfLoader::new();
        let _ = loader.set_meshopt_decoder(Some(
            MeshoptDecoder::new().with_supported(true).with_decode_fn(
                |count, stride, _source, _mode, _filter| Ok(vec![0u8; count * stride]),
            ),
        ));
        let document = loader.parse(&bytes).unwrap();
        assert_eq!(document.scenes.len(), 1);
    }

    #[test]
    fn gltf_meshopt_opt_out() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["EXT_meshopt_compression"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{
                "buffer": 0, "byteLength": 36,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": 0, "byteLength": 36,
                        "count": 3, "byteStride": 12, "mode": "ATTRIBUTES", "filter": "NONE"
                    }
                }
            }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();

        // Removing the decoder (the default without the `meshopt` feature)
        // reports the unsupported extension.
        let mut loader = GltfLoader::new();
        let _ = loader.set_meshopt_decoder(None);
        let error = loader.parse(&bytes).unwrap_err();
        assert!(matches!(error, LoaderError::UnsupportedFeature(_)));
    }

    #[cfg(feature = "meshopt")]
    #[test]
    fn gltf_meshopt_builtin_rejects_garbage() {
        // The built-in decoder is installed by default; it must reject data
        // that is not a valid Meshopt stream instead of failing silently.
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["EXT_meshopt_compression"],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{
                "buffer": 0, "byteLength": 36,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": 0, "byteLength": 36,
                        "count": 3, "byteStride": 12, "mode": "ATTRIBUTES", "filter": "NONE"
                    }
                }
            }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        let error = GltfLoader::new().parse(&bytes).unwrap_err();
        assert!(matches!(error, LoaderError::InvalidData(_)));
    }

    // ------------------------------------------------------------------
    // Error paths
    // ------------------------------------------------------------------

    #[test]
    fn gltf_invalid_json() {
        let error = GltfLoader::new().parse(b"not json").unwrap_err();
        // The gltf crate rejects the document before the raw JSON is parsed.
        assert!(matches!(error, LoaderError::Gltf(_) | LoaderError::Json(_)));
    }

    #[test]
    fn gltf_unsupported_asset_version() {
        let json = serde_json::json!({ "asset": { "version": "1.0" } });
        let error = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap_err();
        assert!(matches!(error, LoaderError::InvalidData(_)));
    }

    #[test]
    fn gltf_missing_asset() {
        let json = serde_json::json!({});
        let error = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap_err();
        // The gltf crate requires the `asset` field during deserialization.
        assert!(matches!(
            error,
            LoaderError::Gltf(_) | LoaderError::InvalidData(_)
        ));
    }

    #[test]
    fn gltf_unknown_primitive_mode() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "mode": 99
            }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        // Unknown modes are treated as triangles (the upstream loader throws;
        // we degrade gracefully).
        assert_eq!(document.scenes.len(), 1);
    }

    // ------------------------------------------------------------------
    // Loader trait
    // ------------------------------------------------------------------

    #[test]
    fn loader_trait_parse() {
        let loader = GltfLoader::new();
        let (json, _) = triangle_json();
        let bytes = serde_json::to_vec(&json).unwrap();
        let document = Loader::parse(&loader, &bytes).unwrap();
        assert_eq!(document.scenes.len(), 1);
    }

    #[test]
    fn loader_trait_load_async() {
        let loader = GltfLoader::new();
        let future = loader.load_async("dummy");
        // The URL does not exist; we only check the type compiles.
        drop(future);
    }

    // ------------------------------------------------------------------
    // Free helpers
    // ------------------------------------------------------------------

    #[test]
    fn test_attribute_name() {
        assert_eq!(attribute_name("POSITION"), "position");
        assert_eq!(attribute_name("NORMAL"), "normal");
        assert_eq!(attribute_name("TANGENT"), "tangent");
        assert_eq!(attribute_name("TEXCOORD_0"), "uv");
        assert_eq!(attribute_name("TEXCOORD_1"), "uv1");
        assert_eq!(attribute_name("COLOR_0"), "color");
        assert_eq!(attribute_name("WEIGHTS_0"), "skinWeight");
        assert_eq!(attribute_name("JOINTS_0"), "skinIndex");
        assert_eq!(attribute_name("_CUSTOM"), "_custom");
    }

    #[test]
    fn test_path_property() {
        assert_eq!(path_property("scale"), "scale");
        assert_eq!(path_property("translation"), "position");
        assert_eq!(path_property("rotation"), "quaternion");
        assert_eq!(path_property("weights"), "morphTargetInfluences");
    }

    #[test]
    fn test_sanitize_node_name() {
        assert_eq!(sanitize_node_name("Cube.001"), "Cube001");
        assert_eq!(sanitize_node_name("a b"), "a_b");
        assert_eq!(sanitize_node_name("a/b:c[d]"), "abcd");
        assert_eq!(sanitize_node_name(""), "");
    }

    #[test]
    fn test_create_unique_name() {
        let mut used = HashMap::new();
        assert_eq!(create_unique_name("Cube", &mut used), "Cube");
        assert_eq!(create_unique_name("Cube", &mut used), "Cube_1");
        assert_eq!(create_unique_name("Cube", &mut used), "Cube_2");
        assert_eq!(create_unique_name("Sphere", &mut used), "Sphere");
    }

    #[test]
    fn test_type_multiplicity() {
        assert_eq!(type_multiplicity("SCALAR").unwrap(), 1);
        assert_eq!(type_multiplicity("VEC2").unwrap(), 2);
        assert_eq!(type_multiplicity("VEC3").unwrap(), 3);
        assert_eq!(type_multiplicity("VEC4").unwrap(), 4);
        assert_eq!(type_multiplicity("MAT2").unwrap(), 4);
        assert_eq!(type_multiplicity("MAT3").unwrap(), 9);
        assert_eq!(type_multiplicity("MAT4").unwrap(), 16);
        assert!(type_multiplicity("NOPE").is_err());
    }

    #[test]
    fn test_component_size() {
        assert_eq!(component_size(5120), 1);
        assert_eq!(component_size(5121), 1);
        assert_eq!(component_size(5122), 2);
        assert_eq!(component_size(5123), 2);
        assert_eq!(component_size(5125), 4);
        assert_eq!(component_size(5126), 4);
    }

    #[test]
    fn test_normalized_component_scale() {
        assert!((normalized_component_scale(5120).unwrap() - 1.0 / 127.0).abs() < 1e-9);
        assert!((normalized_component_scale(5121).unwrap() - 1.0 / 255.0).abs() < 1e-9);
        assert!((normalized_component_scale(5122).unwrap() - 1.0 / 32767.0).abs() < 1e-9);
        assert!((normalized_component_scale(5123).unwrap() - 1.0 / 65535.0).abs() < 1e-9);
        assert!(normalized_component_scale(5126).is_none());
    }

    #[test]
    fn test_extract_cubic_spline_vertices() {
        // 2 keyframes, value_size 3: [in0, vertex0, out0, in1, vertex1, out1]
        let values = vec![
            0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0,
            0.0,
        ];
        let vertices = extract_cubic_spline_vertices(&values, 3);
        assert_eq!(vertices, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_zero_attribute() {
        let attribute = zero_attribute(5126, 3, 4, false);
        match attribute {
            Attribute::F32(a) => {
                assert_eq!(a.array.len(), 12);
                assert!(a.array.iter().all(|&v| v == 0.0));
                assert_eq!(a.count(), 4);
            }
            other => panic!("expected F32, got {other:?}"),
        }
    }

    #[test]
    fn test_bytes_to_attribute_f32() {
        let bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let attribute = bytes_to_attribute(&bytes, 5126, 3, false);
        match attribute {
            Attribute::F32(a) => {
                assert_eq!(a.array, vec![1.0, 2.0, 3.0]);
                assert_eq!(a.count(), 1);
            }
            other => panic!("expected F32, got {other:?}"),
        }
    }

    #[test]
    fn test_bytes_to_attribute_u16() {
        let bytes: Vec<u8> = [1u16, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let attribute = bytes_to_attribute(&bytes, 5123, 1, false);
        match attribute {
            Attribute::U16(a) => {
                assert_eq!(a.array, vec![1, 2, 3]);
                assert_eq!(a.count(), 3);
            }
            other => panic!("expected U16, got {other:?}"),
        }
    }

    #[test]
    fn test_to_triangles_draw_mode_fan() {
        let mut geometry = BufferGeometry::new();
        geometry.set_index(IndexArray::from_vec(vec![0, 1, 2, 3]));
        to_triangles_draw_mode(&mut geometry, true).unwrap();
        let index = geometry.index().unwrap();
        assert_eq!(index.count(), 6);
        assert_eq!(index.get(0), 0);
        assert_eq!(index.get(1), 1);
        assert_eq!(index.get(2), 2);
        assert_eq!(index.get(3), 0);
        assert_eq!(index.get(4), 2);
        assert_eq!(index.get(5), 3);
    }

    #[test]
    fn test_to_triangles_draw_mode_strip() {
        let mut geometry = BufferGeometry::new();
        geometry.set_index(IndexArray::from_vec(vec![0, 1, 2, 3]));
        to_triangles_draw_mode(&mut geometry, false).unwrap();
        let index = geometry.index().unwrap();
        assert_eq!(index.count(), 6);
        assert_eq!(index.get(0), 0);
        assert_eq!(index.get(1), 1);
        assert_eq!(index.get(2), 2);
        assert_eq!(index.get(3), 3);
        assert_eq!(index.get(4), 2);
        assert_eq!(index.get(5), 1);
    }

    #[test]
    fn test_extract_glb_json() {
        let (json, bin) = triangle_json();
        let glb = glb_from(&json, &bin);
        let extracted = extract_glb_json(&glb).unwrap();
        let parsed: Value = serde_json::from_slice(&extracted).unwrap();
        assert_eq!(parsed["asset"]["version"], "2.0");
    }

    #[test]
    fn test_extract_glb_json_legacy() {
        let mut data = Vec::new();
        data.extend_from_slice(b"glTF");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&20u32.to_le_bytes());
        let error = extract_glb_json(&data).unwrap_err();
        assert!(matches!(error, LoaderError::InvalidData(_)));
    }

    #[test]
    fn test_parse_json_plain() {
        let value = parse_json(b"{\"a\":1}").unwrap();
        assert_eq!(value["a"], 1);
    }

    #[test]
    fn test_sampler_params_defaults() {
        let parser = {
            let (json, _) = triangle_json();
            let gltf =
                gltf::Gltf::from_slice_without_validation(&serde_json::to_vec(&json).unwrap())
                    .unwrap();
            let gltf::Gltf { document, blob } = gltf;
            let buffers = gltf::import_buffers(&document, None, blob).unwrap();
            let images = Vec::new();
            GltfParser {
                document,
                json,
                buffers,
                images,
                draco_decoder: None,
                ktx2_decoder: None,
                meshopt_decoder: None,
            }
        };
        let (mag, min, wrap_s, wrap_t) = parser.sampler_params(None).unwrap();
        assert_eq!(mag, TextureFilter::Linear);
        assert_eq!(min, TextureFilter::LinearMipmapLinear);
        assert_eq!(wrap_s, Wrapping::Repeat);
        assert_eq!(wrap_t, Wrapping::Repeat);
    }

    #[test]
    fn test_material_flags() {
        let mut parameters = MeshStandardMaterialParameters::default();
        apply_material_flags(
            &mut parameters,
            MaterialFlags {
                vertex_colors: true,
                flat_shading: true,
                derivative_tangents: true,
            },
        );
        assert!(parameters.vertex_colors);
        assert!(parameters.flat_shading);
        assert!((parameters.normal_scale.y - -1.0).abs() < 1e-6);
    }

    #[test]
    fn test_json_to_geo_value() {
        let value = serde_json::json!({ "a": 1, "b": [true, null, "x"] });
        let converted = json_to_geo_value(&value).unwrap();
        let GeoValue::Object(map) = converted else {
            panic!("expected object");
        };
        assert_eq!(map.get("a"), Some(&GeoValue::Number(1.0)));
        assert!(map.contains_key("b"));
    }

    #[test]
    fn test_create_mesh_object() {
        let mut world = World::new();
        let geometry = world.insert_geometry(BufferGeometry::new());
        let material = world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters::default(),
        ));
        let (object, mesh) = create_mesh_object(&mut world, geometry, material);
        assert_eq!(world.object(object).unwrap().kind, ObjectKind::Mesh(mesh));
        assert_eq!(world.mesh(mesh).unwrap().geometry, geometry);
    }

    #[test]
    fn test_clone_object_subtree() {
        let mut world = World::new();
        let geometry = world.insert_geometry(BufferGeometry::new());
        let material = world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters::default(),
        ));
        let (object, _) = create_mesh_object(&mut world, geometry, material);
        let child = world.insert_object(Object3D::with_name("child"));
        object3d::add(&mut world.objects, object, child);
        let clone = clone_object_subtree(&mut world, object);
        assert_ne!(clone, object);
        assert_eq!(world.object(clone).unwrap().children.len(), 1);
        let cloned_child = world.object(clone).unwrap().children[0];
        assert_eq!(world.object(cloned_child).unwrap().name, "child");
        assert!(matches!(
            world.object(clone).unwrap().kind,
            ObjectKind::Mesh(_)
        ));
    }

    #[test]
    fn test_gltf_document_default() {
        let document = GltfDocument::default();
        assert!(document.scenes.is_empty());
        assert_eq!(document.scene, 0);
        assert!(document.animations.is_empty());
        assert!(document.cameras.is_empty());
        assert!(document.textures.is_empty());
        assert_eq!(document.asset.version, "");
    }

    #[test]
    fn test_decoder_defaults() {
        let draco = DracoDecoder::new();
        assert!(draco.decode(&[], &BTreeMap::new()).is_err());
        let ktx2 = Ktx2Decoder::new();
        assert!(ktx2.decode(&[]).is_err());
        let meshopt = MeshoptDecoder::new();
        assert!(meshopt.decode(1, 1, &[], "ATTRIBUTES", "NONE").is_err());
        let meshopt = MeshoptDecoder::new().with_supported(true);
        assert!(meshopt.decode(1, 1, &[], "ATTRIBUTES", "NONE").is_err());
    }

    #[test]
    fn test_gltf_loader_builder() {
        let mut loader = GltfLoader::new();
        let _ = loader
            .set_path("a")
            .set_resource_path("b")
            .set_draco_decoder(Some(DracoDecoder::new()))
            .set_ktx2_decoder(Some(Ktx2Decoder::new()))
            .set_meshopt_decoder(Some(MeshoptDecoder::new()));
        assert_eq!(loader.path, PathBuf::from("a"));
        assert_eq!(loader.resource_path, PathBuf::from("b"));
        assert!(loader.draco_decoder.is_some());
        assert!(loader.ktx2_decoder.is_some());
        assert!(loader.meshopt_decoder.is_some());
    }

    #[test]
    fn test_gltf_loader_debug() {
        let loader = GltfLoader::new();
        let debug = format!("{loader:?}");
        assert!(debug.contains("GltfLoader"));
    }

    // ------------------------------------------------------------------
    // Additional edge cases
    // ------------------------------------------------------------------

    /// Serializes and parses a glTF JSON value.
    fn parse_value(json: Value) -> GltfDocument {
        GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap()
    }

    /// A minimal triangle JSON with a custom `nodes` / `meshes` / `materials`
    /// section, for extension tests.
    fn triangle_with(json: Value) -> Value {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let mut json = json;
        let object = json.as_object_mut().unwrap();
        object.insert("asset".into(), serde_json::json!({ "version": "2.0" }));
        object.insert("scenes".into(), serde_json::json!([{ "nodes": [0] }]));
        object.insert(
            "accessors".into(),
            serde_json::json!([{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }]),
        );
        object.insert(
            "bufferViews".into(),
            serde_json::json!([{ "buffer": 0, "byteLength": 36 }]),
        );
        object.insert(
            "buffers".into(),
            serde_json::json!([{
                "byteLength": 36,
                "uri": format!(
                    "data:application/octet-stream;base64,{}",
                    base64_encode(&bin)
                )
            }]),
        );
        json
    }

    #[test]
    fn gltf_interleaved_accessors() {
        // Two vertices, POSITION + NORMAL interleaved with byteStride 24.
        let data: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in data {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "mode": 4
            }] }],
            "accessors": [
                { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 2, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 0.0] },
                { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [{ "buffer": 0, "byteLength": 48, "byteStride": 24 }],
            "buffers": [{ "byteLength": 48, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        let position = match geometry.get_attribute("position").unwrap() {
            Attribute::F32(attribute) => attribute,
            other => panic!("expected F32, got {other:?}"),
        };
        assert_eq!(position.array, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let normal = match geometry.get_attribute("normal").unwrap() {
            Attribute::F32(attribute) => attribute,
            other => panic!("expected F32, got {other:?}"),
        };
        assert_eq!(normal.array, vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn gltf_sparse_accessor() {
        // Base POSITION accessor is all zeros; a sparse override sets vertex 1.
        let mut bin = Vec::new();
        bin.extend_from_slice(&[0u8; 36]); // base: 3 * VEC3 * f32
        bin.extend_from_slice(&1u16.to_le_bytes()); // sparse index: vertex 1
        for value in [1.0f32, 2.0, 3.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 2.0, 3.0],
                "sparse": {
                    "count": 1,
                    "indices": { "bufferView": 1, "componentType": 5123 },
                    "values": { "bufferView": 2 }
                }
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 2 },
                { "buffer": 0, "byteOffset": 38, "byteLength": 12 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        let position = match geometry.get_attribute("position").unwrap() {
            Attribute::F32(attribute) => attribute,
            other => panic!("expected F32, got {other:?}"),
        };
        assert_eq!(
            position.array,
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn gltf_normalized_accessor() {
        // COLOR_0 as normalized u8.
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        bin.extend_from_slice(&[255u8, 0, 0, 255]);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "COLOR_0": 1 },
                "mode": 4
            }] }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5121, "count": 1, "type": "VEC4", "normalized": true }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 4 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();
        let color = geometry.get_attribute("color").unwrap();
        assert!(color.normalized());
        assert_eq!(color.item_size(), 4);
    }

    #[test]
    fn gltf_texture_transform() {
        // Replace the placeholder image URI with a real PNG.
        let png = red_png();
        let image_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let mut json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorTexture": {
                        "index": 0,
                        "extensions": {
                            "KHR_texture_transform": {
                                "offset": [0.5, 0.25],
                                "rotation": 0.5,
                                "scale": [2.0, 3.0]
                            }
                        }
                    }
                }
            }],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "placeholder", "mimeType": "image/png" }]
        }));
        json["images"][0]["uri"] = Value::String(image_uri);
        let document = parse_value(json);
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshStandardMaterial>(mesh.material)
            .unwrap();
        let transformed = material
            .parameters
            .map
            .expect("baseColorTexture should be assigned");
        let texture = scene.world.texture::<Texture>(transformed).unwrap();
        assert!((texture.offset.x - 0.5).abs() < 1e-6);
        assert!((texture.offset.y - 0.25).abs() < 1e-6);
        assert!((texture.rotation - 0.5).abs() < 1e-6);
        assert!((texture.repeat.x - 2.0).abs() < 1e-6);
        assert!((texture.repeat.y - 3.0).abs() < 1e-6);
        assert!(!texture.matrix_auto_update);
        // glTF T * R * S order, stored column-major by `Matrix3::set`.
        let c = 0.5f32.cos();
        let s = 0.5f32.sin();
        assert!((texture.matrix.elements[0] - 2.0 * c).abs() < 1e-5);
        assert!((texture.matrix.elements[1] - -2.0 * s).abs() < 1e-5);
        assert!((texture.matrix.elements[3] - 3.0 * s).abs() < 1e-5);
        assert!((texture.matrix.elements[4] - 3.0 * c).abs() < 1e-5);
        assert!((texture.matrix.elements[6] - 0.5).abs() < 1e-6);
        assert!((texture.matrix.elements[7] - 0.25).abs() < 1e-6);
    }

    // ------------------------------------------------------------------
    // PBR extensions (KHR_materials_* / KHR_texture_transform)
    // ------------------------------------------------------------------

    /// Acceptance test `gltf_extensions`: clearcoat, sheen, transmission, ior,
    /// emissive-strength and texture-transform applied to one material.
    #[test]
    fn gltf_extensions() {
        let png = red_png();
        let image_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let mut json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "AllExtensions",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.5, 0.6, 0.7, 1.0],
                    "baseColorTexture": {
                        "index": 0,
                        "extensions": {
                            "KHR_texture_transform": {
                                "offset": [0.1, 0.2],
                                "rotation": 0.3,
                                "scale": [1.5, 2.5]
                            }
                        }
                    }
                },
                "emissiveFactor": [0.1, 0.2, 0.3],
                "extensions": {
                    "KHR_materials_clearcoat": {
                        "clearcoatFactor": 0.8,
                        "clearcoatRoughnessFactor": 0.2
                    },
                    "KHR_materials_sheen": {
                        "sheenColorFactor": [0.1, 0.2, 0.3],
                        "sheenRoughnessFactor": 0.4
                    },
                    "KHR_materials_transmission": { "transmissionFactor": 0.6 },
                    "KHR_materials_ior": { "ior": 1.8 },
                    "KHR_materials_emissive_strength": { "emissiveStrength": 3.0 }
                }
            }],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "placeholder", "mimeType": "image/png" }]
        }));
        json["images"][0]["uri"] = Value::String(image_uri);
        let document = parse_value(json);
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "AllExtensions");
        // base color
        assert!((material.parameters.color.r - 0.5).abs() < 1e-6);
        assert!((material.parameters.color.g - 0.6).abs() < 1e-6);
        assert!((material.parameters.color.b - 0.7).abs() < 1e-6);
        // clearcoat
        assert!((material.parameters.clearcoat - 0.8).abs() < 1e-6);
        assert!((material.parameters.clearcoat_roughness - 0.2).abs() < 1e-6);
        // sheen (extension present -> sheen 1.0)
        assert!((material.parameters.sheen - 1.0).abs() < 1e-6);
        assert!((material.parameters.sheen_color.r - 0.1).abs() < 1e-6);
        assert!((material.parameters.sheen_roughness - 0.4).abs() < 1e-6);
        // transmission
        assert!((material.parameters.transmission - 0.6).abs() < 1e-6);
        // ior
        assert!((material.parameters.ior - 1.8).abs() < 1e-6);
        // emissive strength
        assert!((material.parameters.emissive_intensity - 3.0).abs() < 1e-6);
        assert!((material.parameters.emissive.r - 0.1).abs() < 1e-6);
        // texture transform
        let map = material.parameters.map.expect("baseColorTexture");
        let texture = scene.world.texture::<Texture>(map).unwrap();
        assert!((texture.offset.x - 0.1).abs() < 1e-6);
        assert!((texture.offset.y - 0.2).abs() < 1e-6);
        assert!((texture.rotation - 0.3).abs() < 1e-6);
        assert!((texture.repeat.x - 1.5).abs() < 1e-6);
        assert!((texture.repeat.y - 2.5).abs() < 1e-6);
    }

    /// Legacy `KHR_materials_pbrSpecularGlossiness` mapped onto
    /// `MeshPhysicalMaterial`, with the texture handle preserved in `user_data`.
    #[test]
    fn gltf_extensions_specular_glossiness() {
        let png = red_png();
        let image_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let mut json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "SpecGloss",
                "doubleSided": true,
                "emissiveFactor": [0.1, 0.2, 0.3],
                "extensions": {
                    "KHR_materials_pbrSpecularGlossiness": {
                        "diffuseFactor": [0.2, 0.4, 0.6, 0.5],
                        "specularFactor": [0.9, 0.8, 0.7],
                        "glossinessFactor": 0.25,
                        "specularGlossinessTexture": { "index": 0 }
                    }
                }
            }],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "placeholder", "mimeType": "image/png" }]
        }));
        json["images"][0]["uri"] = Value::String(image_uri);
        let document = parse_value(json);
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "SpecGloss");
        assert_eq!(material.parameters.side, Side::Double);
        // diffuseFactor -> color / opacity
        assert!((material.parameters.color.r - 0.2).abs() < 1e-6);
        assert!((material.parameters.color.g - 0.4).abs() < 1e-6);
        assert!((material.parameters.color.b - 0.6).abs() < 1e-6);
        assert!((material.parameters.opacity - 0.5).abs() < 1e-6);
        // specularFactor -> specular_color
        assert!((material.parameters.specular_color.r - 0.9).abs() < 1e-6);
        assert!((material.parameters.specular_color.g - 0.8).abs() < 1e-6);
        assert!((material.parameters.specular_color.b - 0.7).abs() < 1e-6);
        assert!((material.parameters.specular_intensity - 1.0).abs() < 1e-6);
        // glossiness -> roughness = 1 - glossiness
        assert!((material.parameters.roughness - 0.75).abs() < 1e-6);
        // emissiveFactor
        assert!((material.parameters.emissive.r - 0.1).abs() < 1e-6);
        // no diffuseTexture -> map is None
        assert!(material.parameters.map.is_none());
        // user_data preserves the raw extension + the texture handle
        let user_data = &material.parameters.user_data;
        assert!(user_data
            .get(EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS)
            .is_some());
        let handle_json = user_data
            .get("specularGlossinessTexture")
            .expect("specularGlossinessTexture handle");
        let index = handle_json["index"].as_u64().unwrap() as u32;
        let generation = handle_json["generation"].as_u64().unwrap() as u32;
        let handle = TextureHandle::new(three_core::Handle::new(index, generation));
        assert_eq!(handle, document.textures[0]);
        let texture = scene.world.texture::<Texture>(handle).unwrap();
        assert!(texture.source.data.as_image().is_some());
    }

    /// Empty `KHR_materials_pbrSpecularGlossiness` extension: upstream defaults.
    #[test]
    fn gltf_extensions_specular_glossiness_defaults() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "name": "SGDefaults",
                "extensions": {
                    "KHR_materials_pbrSpecularGlossiness": {}
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "SGDefaults");
        assert!((material.parameters.color.r - 1.0).abs() < 1e-6);
        assert!((material.parameters.opacity - 1.0).abs() < 1e-6);
        assert!((material.parameters.specular_color.r - 1.0).abs() < 1e-6);
        assert!((material.parameters.specular_intensity - 1.0).abs() < 1e-6);
        // glossiness default 1.0 -> roughness 0.0
        assert!((material.parameters.roughness - 0.0).abs() < 1e-6);
        assert!(material.parameters.map.is_none());
        let user_data = &material.parameters.user_data;
        assert!(user_data
            .get(EXTENSION_KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS)
            .is_some());
        assert!(user_data.get("specularGlossinessTexture").is_none());
    }

    /// `KHR_materials_ior` with `ior: 0` -> 1000 (three.js #26167).
    #[test]
    fn gltf_extensions_ior_zero() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "extensions": {
                    "KHR_materials_ior": { "ior": 0.0 }
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert!((material.parameters.ior - 1000.0).abs() < 1e-6);
    }

    /// `KHR_materials_volume`: thickness, `attenuationDistance: 0` -> Infinity,
    /// attenuation colour.
    #[test]
    fn gltf_extensions_volume() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "extensions": {
                    "KHR_materials_volume": {
                        "thicknessFactor": 2.5,
                        "attenuationDistance": 0.0,
                        "attenuationColor": [0.4, 0.5, 0.6]
                    }
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert!((material.parameters.thickness - 2.5).abs() < 1e-6);
        // Upstream `attenuationDistance || Infinity`: 0 becomes Infinity.
        assert!(material.parameters.attenuation_distance.is_infinite());
        assert!((material.parameters.attenuation_color.r - 0.4).abs() < 1e-6);
        assert!((material.parameters.attenuation_color.g - 0.5).abs() < 1e-6);
        assert!((material.parameters.attenuation_color.b - 0.6).abs() < 1e-6);
    }

    /// `KHR_materials_anisotropy` uses the `anisotropyStrength` field.
    #[test]
    fn gltf_extensions_anisotropy() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "extensions": {
                    "KHR_materials_anisotropy": {
                        "anisotropyStrength": 0.7,
                        "anisotropyRotation": 0.5
                    }
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert!((material.parameters.anisotropy - 0.7).abs() < 1e-6);
        assert!((material.parameters.anisotropy_rotation - 0.5).abs() < 1e-6);
    }

    /// `EXT_materials_bump` uses the `bumpFactor` field and makes the material
    /// physical (upstream `getMaterialType`).
    #[test]
    fn gltf_extensions_bump() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "extensions": {
                    "EXT_materials_bump": { "bumpFactor": 0.3 }
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert!((material.parameters.bump_scale - 0.3).abs() < 1e-6);
    }

    /// Empty `KHR_materials_sheen` extension: upstream sets sheen 1,
    /// sheenRoughness 0 and black sheenColor unconditionally.
    #[test]
    fn gltf_extensions_sheen_defaults() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "extensions": {
                    "KHR_materials_sheen": {}
                }
            }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshPhysicalMaterial>(mesh.material)
            .unwrap();
        assert!((material.parameters.sheen - 1.0).abs() < 1e-6);
        assert!((material.parameters.sheen_roughness - 0.0).abs() < 1e-6);
        assert!((material.parameters.sheen_color.r - 0.0).abs() < 1e-6);
        assert!((material.parameters.sheen_color.g - 0.0).abs() < 1e-6);
        assert!((material.parameters.sheen_color.b - 0.0).abs() < 1e-6);
    }

    /// A no-op `KHR_texture_transform` returns the original texture handle
    /// (upstream `extendTexture`, three.js #21819).
    #[test]
    fn gltf_extensions_texture_transform_noop() {
        let png = red_png();
        let image_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let mut json = triangle_with(serde_json::json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0 },
                "material": 0,
                "mode": 4
            }] }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorTexture": {
                        "index": 0,
                        "extensions": { "KHR_texture_transform": {} }
                    }
                }
            }],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "placeholder", "mimeType": "image/png" }]
        }));
        json["images"][0]["uri"] = Value::String(image_uri);
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let material = scene
            .world
            .material::<MeshStandardMaterial>(mesh.material)
            .unwrap();
        let map = material.parameters.map.expect("baseColorTexture");
        assert_eq!(map, document.textures[0]);
    }

    #[test]
    fn gltf_lights_punctual() {
        let json = triangle_with(serde_json::json!({
            "extensionsUsed": ["KHR_lights_punctual"],
            "nodes": [
                { "name": "LightNode", "extensions": { "KHR_lights_punctual": { "light": 0 } } },
                { "mesh": 0 }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [
                        { "type": "point", "intensity": 2.0, "color": [1.0, 0.5, 0.25], "name": "PointLight" },
                        { "type": "directional", "intensity": 1.0, "name": "DirLight" }
                    ]
                }
            }
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let light_object = scene.object(root).children[0];
        assert_eq!(scene.object(light_object).name, "LightNode");
        match scene.object(light_object).kind {
            ObjectKind::Light(light_handle) => {
                let light = scene.world.light(light_handle).unwrap();
                assert_eq!(light.kind, LightKind::Point);
                assert!((light.intensity - 2.0).abs() < 1e-6);
                assert!((light.color.r - 1.0).abs() < 1e-6);
                assert!((light.color.g - 0.5).abs() < 1e-6);
                assert!((light.color.b - 0.25).abs() < 1e-6);
            }
            other => panic!("expected a light, got {other:?}"),
        }
    }

    #[test]
    fn gltf_multiple_scenes() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 1,
            "scenes": [{ "name": "First", "nodes": [0] }, { "name": "Second", "nodes": [1] }],
            "nodes": [{ "name": "A", "mesh": 0 }, { "name": "B", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        assert_eq!(document.scenes.len(), 2);
        assert_eq!(document.scene, 1);
        assert_eq!(
            document.scenes[0].object(document.scenes[0].root()).name,
            "First"
        );
        assert_eq!(
            document.scenes[1].object(document.scenes[1].root()).name,
            "Second"
        );
    }

    #[test]
    fn gltf_shared_mesh_instancing() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [{ "name": "Wheel", "mesh": 0 }, { "name": "Wheel", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let children = scene.object(root).children.clone();
        assert_eq!(children.len(), 2);
        // Shared meshes are instantiated: the two nodes are distinct objects.
        assert_ne!(children[0], children[1]);
        let mesh0 = match scene.object(children[0]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        let mesh1 = match scene.object(children[1]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        // The geometry resource is shared between the instances.
        assert_eq!(scene.mesh(mesh0).geometry, scene.mesh(mesh1).geometry);
    }

    #[test]
    fn gltf_line_and_point_materials() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 1 }],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0, "mode": 1 }] },
                { "primitives": [{ "attributes": { "POSITION": 0 }, "material": 1, "mode": 0 }] }
            ],
            "materials": [
                { "name": "LineMat", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.0, 0.0, 1.0] } },
                { "name": "PointMat", "pbrMetallicRoughness": { "baseColorFactor": [0.0, 1.0, 0.0, 1.0] } }
            ],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
            }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let children = scene.object(root).children.clone();
        let line_mesh = match scene.object(children[0]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        let line_material = scene.mesh(line_mesh).material;
        let line = scene
            .world
            .material::<LineBasicMaterial>(line_material)
            .unwrap();
        assert_eq!(line.name, "LineMat");
        let point_mesh = match scene.object(children[1]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        let point_material = scene.mesh(point_mesh).material;
        let point = scene
            .world
            .material::<PointsMaterial>(point_material)
            .unwrap();
        assert_eq!(point.name, "PointMat");
        assert!(!point.parameters.size_attenuation);
    }

    #[test]
    fn gltf_node_matrix_transform() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{
                "mesh": 0,
                "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0]
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let child = scene.object(root).children[0];
        assert_eq!(scene.object(child).position, Vector3::new(5.0, 6.0, 7.0));
    }

    #[test]
    fn gltf_morph_target_weights_animation() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let morph: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let morph_start = bin.len();
        for value in morph {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let times_start = bin.len();
        for value in [0.0f32, 1.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let weights_start = bin.len();
        for value in [0.0f32, 1.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "Morphy", "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "targets": [{ "POSITION": 1 }],
                    "mode": 4
                }]
            }],
            "animations": [{
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "weights" } }],
                "samplers": [{ "input": 2, "output": 3, "interpolation": "LINEAR" }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 0.0] },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": morph_start, "byteLength": 36 },
                { "buffer": 0, "byteOffset": times_start, "byteLength": 8 },
                { "buffer": 0, "byteOffset": weights_start, "byteLength": 8 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let document = parse_value(json);
        assert_eq!(document.animations.len(), 1);
        let track = &document.animations[0].tracks[0];
        assert!(track.name().ends_with(".morphTargetInfluences"));
        assert_eq!(track.values(), &[0.0, 1.0]);
    }

    #[test]
    fn gltf_load_from_file() {
        let (json, _) = triangle_json();
        let bytes = serde_json::to_vec(&json).unwrap();
        let dir = std::env::temp_dir().join("three_rs_gltf_loader_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("triangle.gltf");
        std::fs::write(&path, &bytes).unwrap();
        let document = GltfLoader::new().load(path.to_str().unwrap()).unwrap();
        assert_eq!(document.scenes.len(), 1);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn gltf_empty_scene() {
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "name": "Empty", "nodes": [] }],
            "nodes": []
        });
        let document = parse_value(json);
        assert_eq!(document.scenes.len(), 1);
        let scene = &document.scenes[0];
        assert!(scene.object(scene.root()).children.is_empty());
    }

    #[test]
    fn gltf_plain_object_node() {
        let json = triangle_with(serde_json::json!({
            "nodes": [{ "name": "Group", "children": [1] }, { "name": "Empty" }]
        }));
        let document = parse_value(json);
        let scene = &document.scenes[0];
        let root = scene.root();
        let group = scene.object(root).children[0];
        assert_eq!(scene.object(group).kind, ObjectKind::Other);
        let empty = scene.object(group).children[0];
        assert_eq!(scene.object(empty).kind, ObjectKind::Other);
        assert_eq!(scene.object(empty).name, "Empty");
    }

    #[test]
    fn gltf_skin_without_inverse_bind_matrices() {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        // Pad to the declared bufferView length (JOINTS_0 / WEIGHTS_0 are
        // zero-filled).
        bin.resize(96, 0);
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Bone0", "translation": [2.0, 0.0, 0.0] },
                { "name": "Skinned", "mesh": 0, "skin": 0 }
            ],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
                "mode": 4
            }] }],
            "skins": [{ "joints": [0] }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 0, "byteOffset": 36, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 3, "type": "VEC4" }
            ],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 96 }],
            "buffers": [{ "byteLength": 96, "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&bin)) }]
        });
        let mut document = parse_value(json);
        assert_eq!(document.skeletons.len(), 1);
        let (skeleton_handle, skeleton) = document.skeletons.iter().next().unwrap();
        assert_eq!(skeleton.bones.len(), 1);
        // Without inverseBindMatrices the skeleton computes the inverse from
        // the bone's world matrix (identity at load time, like upstream).
        assert_eq!(skeleton.bone_inverses.len(), 1);
        // After updating the world matrices, recomputing the inverses yields
        // the inverse of the bone's translation.
        document.scenes[0].update_matrix_world(true);
        let world = &document.scenes[0].world;
        document
            .skeletons
            .get_mut(skeleton_handle)
            .unwrap()
            .calculate_inverses(world);
        let inverse = document
            .skeletons
            .get(skeleton_handle)
            .unwrap()
            .bone_inverses[0];
        assert!((inverse.elements[12] - -2.0).abs() < 1e-5);
    }

    // ------------------------------------------------------------------
    // Acceptance: gltf_embedded / gltf_external (agent 31 — buffers)
    //
    // These tests pin the 1:1 behaviour of upstream `GLTFParser.loadBuffer`,
    // `loadBufferView` and `GLTFBinaryExtension`:
    //
    // * embedded buffers — `data:` URIs (base64 and percent-encoded) and the
    //   GLB `BIN` chunk (`bufferDef.uri === undefined && bufferIndex === 0`);
    // * external buffers — relative / `file://` / percent-encoded URIs
    //   resolved against the asset base path (`LoaderUtils.resolveURL`);
    // * the upstream `bufferDef.type !== 'arraybuffer'` rejection;
    // * `byteLength` validation and the `MissingBlob` / `Io` error paths.
    // ------------------------------------------------------------------

    use std::fmt::Write as _;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    /// A unique temporary directory that is removed on drop.
    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "three_rs_gltf_buffers_{}_{n}_{name}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.path).ok();
        }
    }

    /// Extends `bin` with little-endian `u16` values.
    ///
    /// (`push_f32` lives with the morph-target helpers above.)
    fn push_u16(bin: &mut Vec<u8>, values: &[u16]) {
        for value in values {
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// Percent-encodes every byte of `data` (RFC 2397 non-base64 data URI).
    fn percent_encode(data: &[u8]) -> String {
        let mut out = String::new();
        for byte in data {
            let _ = write!(out, "%{byte:02X}");
        }
        out
    }

    /// Builds a complete triangle asset with a single buffer.
    ///
    /// The buffer layout (all little-endian) exercises every buffer-reading
    /// path: multiple bufferViews, an accessor `byteOffset` inside a
    /// bufferView, an index accessor and a material factor.
    ///
    /// ```text
    ///   0..36    POSITION    3 x VEC3 f32   (bufferView 0)
    ///  36..40    padding                 (bufferView 1 starts here)
    ///  40..76    NORMAL     3 x VEC3 f32   (accessor byteOffset 4)
    ///  76..100   TEXCOORD_0 3 x VEC2 f32   (bufferView 2)
    /// 100..106   indices    3 x u16        (bufferView 3)
    /// ```
    ///
    /// The returned JSON has an empty buffer URI; the caller fills in
    /// `json["buffers"][0]["uri"]` (or removes it for GLB).
    fn triangle_asset_json() -> (Value, Vec<u8>) {
        let positions = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let normals = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        let indices = [0u16, 1, 2];

        let mut bin = Vec::new();
        push_f32_slice(&mut bin, &positions); // 0..36
        bin.extend_from_slice(&[0u8; 4]); // 36..40
        push_f32_slice(&mut bin, &normals); // 40..76
        push_f32_slice(&mut bin, &uvs); // 76..100
        push_u16(&mut bin, &indices); // 100..106

        let json = serde_json::json!({
            "asset": { "version": "2.0", "generator": "three-rs-agent-31" },
            "scene": 0,
            "scenes": [{ "name": "Scene", "nodes": [0] }],
            "nodes": [{ "name": "Triangle", "mesh": 0 }],
            "meshes": [{
                "name": "TriMesh",
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 3,
                    "material": 0,
                    "mode": 4
                }]
            }],
            "materials": [{
                "name": "Red",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.0, 0.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0
                }
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "byteOffset": 4, "componentType": 5126, "count": 3,
                  "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 40, "target": 34962 },
                { "buffer": 0, "byteOffset": 76, "byteLength": 24, "target": 34962 },
                { "buffer": 0, "byteOffset": 100, "byteLength": 6, "target": 34963 }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": "" }]
        });
        (json, bin)
    }

    /// Sets the single buffer URI to an embedded base64 `data:` URI.
    fn embed_buffer(json: &mut Value, bin: &[u8]) {
        json["buffers"][0]["uri"] = Value::String(format!(
            "data:application/octet-stream;base64,{}",
            base64_encode(bin)
        ));
    }

    /// Removes the buffer URI (GLB: the `BIN` chunk supplies the bytes).
    fn remove_buffer_uri(json: &mut Value) {
        json["buffers"][0]
            .as_object_mut()
            .unwrap()
            .remove("uri");
    }

    /// Extracts the flat `f32` values of a named attribute.
    fn f32_attribute_values(geometry: &BufferGeometry, name: &str) -> Vec<f32> {
        match geometry.get_attribute(name).unwrap() {
            Attribute::F32(attribute) => attribute.array.clone(),
            other => panic!("expected F32 attribute {name}, got {other:?}"),
        }
    }

    /// Extracts the index values of a geometry as `u32`.
    fn index_values(geometry: &BufferGeometry) -> Vec<u32> {
        let index = geometry.index().unwrap();
        (0..index.count()).map(|i| index.get(i)).collect()
    }

    /// Asserts the full triangle asset payload (positions / normals / uvs /
    /// indices / bounds / material) of [`triangle_asset_json`].
    fn assert_triangle_asset(document: &GltfDocument) {
        assert_eq!(document.scenes.len(), 1);
        assert_eq!(document.scene, 0);
        assert_eq!(document.asset.version, "2.0");
        assert_eq!(document.asset.generator, "three-rs-agent-31");

        let scene = &document.scenes[0];
        let (_, mesh_handle) = first_mesh(scene);
        let mesh = scene.mesh(mesh_handle);
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .unwrap();

        assert_eq!(
            f32_attribute_values(geometry, "position"),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            f32_attribute_values(geometry, "normal"),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            f32_attribute_values(geometry, "uv"),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(index_values(geometry), vec![0, 1, 2]);
        assert_eq!(geometry.get_attribute("position").unwrap().count(), 3);
        assert_eq!(geometry.get_attribute("normal").unwrap().item_size(), 3);

        let bbox = geometry.bounding_box.as_ref().unwrap();
        assert!((bbox.min.x - 0.0).abs() < 1e-6);
        assert!((bbox.max.x - 1.0).abs() < 1e-6);
        assert!((bbox.max.y - 1.0).abs() < 1e-6);
        let sphere = geometry.bounding_sphere.as_ref().unwrap();
        assert!((sphere.radius - 0.5f32.sqrt()).abs() < 1e-5);

        let material = scene
            .world
            .material::<MeshStandardMaterial>(mesh.material)
            .unwrap();
        assert_eq!(material.name, "Red");
        assert!((material.parameters.color.r - 1.0).abs() < 1e-6);
        assert!((material.parameters.color.g - 0.0).abs() < 1e-6);
        assert!((material.parameters.opacity - 1.0).abs() < 1e-6);
    }

    /// Acceptance `gltf_embedded`: a complete asset whose buffer is an
    /// embedded base64 `data:` URI.
    #[test]
    fn gltf_embedded() {
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// Embedded GLB: the `BIN` chunk supplies buffer 0 (no URI), 1:1 with
    /// upstream `bufferDef.uri === undefined && bufferIndex === 0`.
    #[test]
    fn gltf_embedded_glb() {
        let (mut json, bin) = triangle_asset_json();
        remove_buffer_uri(&mut json);
        let bytes = glb_from(&json, &bin);
        let document = GltfLoader::new().parse(&bytes).unwrap();
        assert_triangle_asset(&document);
    }

    /// A GLB may still reference an external buffer by URI; the `BIN` chunk is
    /// then ignored (upstream `loadBuffer` only uses the body when the URI is
    /// absent).
    #[test]
    fn gltf_embedded_glb_external_buffer() {
        let dir = TestTempDir::new("glb_external");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("model.bin".to_string());
        std::fs::write(dir.path().join("model.bin"), &bin).unwrap();
        let bytes = glb_from(&json, &[]);
        let document = GltfLoader::new()
            .parse_with_base(&bytes, dir.path())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// The whole asset as a base64 `data:` URI passed to `load` (upstream
    /// `GLTFLoader.load`: *"This can also be a data URI"*).
    #[test]
    fn gltf_embedded_data_uri_url() {
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        let bytes = serde_json::to_vec(&json).unwrap();
        let url = format!(
            "data:model/gltf+json;base64,{}",
            base64_encode(&bytes)
        );
        let document = GltfLoader::new().load(&url).unwrap();
        assert_triangle_asset(&document);
    }

    /// The whole asset as a percent-encoded (non-base64) `data:` URI.
    #[test]
    fn gltf_embedded_percent_encoded_asset_url() {
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        let bytes = serde_json::to_vec(&json).unwrap();
        let url = format!("data:model/gltf+json,{}", percent_encode(&bytes));
        let document = GltfLoader::new().load(&url).unwrap();
        assert_triangle_asset(&document);
    }

    /// Acceptance `gltf_external`: a `.gltf` file referencing an external
    /// `.bin` buffer, loaded through `GltfLoader::load`.
    #[test]
    fn gltf_external() {
        let dir = TestTempDir::new("external");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("model.bin".to_string());
        std::fs::write(dir.path().join("model.gltf"), serde_json::to_vec(&json).unwrap())
            .unwrap();
        std::fs::write(dir.path().join("model.bin"), &bin).unwrap();

        let url = dir
            .path()
            .join("model.gltf")
            .to_str()
            .unwrap()
            .to_string();
        let document = GltfLoader::new().load(&url).unwrap();
        assert_triangle_asset(&document);
    }

    /// External buffer resolved against an explicit base (`parse_with_base`).
    #[test]
    fn gltf_external_parse_with_base() {
        let dir = TestTempDir::new("parse_with_base");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("model.bin".to_string());
        std::fs::write(dir.path().join("model.bin"), &bin).unwrap();
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// External buffer resolved against `resource_path` when parsing a slice.
    #[test]
    fn gltf_external_resource_path() {
        let dir = TestTempDir::new("resource_path");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("model.bin".to_string());
        std::fs::write(dir.path().join("model.bin"), &bin).unwrap();
        let mut loader = GltfLoader::new();
        let _ = loader.set_resource_path(dir.path());
        let document = loader
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// External buffer resolved against `path` when loading by file name.
    #[test]
    fn gltf_external_set_path() {
        let dir = TestTempDir::new("set_path");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("model.bin".to_string());
        std::fs::write(dir.path().join("model.gltf"), serde_json::to_vec(&json).unwrap())
            .unwrap();
        std::fs::write(dir.path().join("model.bin"), &bin).unwrap();
        let mut loader = GltfLoader::new();
        let _ = loader.set_path(dir.path());
        let document = loader.load("model.gltf").unwrap();
        assert_triangle_asset(&document);
    }

    /// `file://` buffer URIs are stripped of the scheme and read from disk
    /// (upstream `FileLoader` / `LoaderUtils.resolveURL`).
    #[test]
    fn gltf_external_file_scheme() {
        let dir = TestTempDir::new("file_scheme");
        let (_, bin) = triangle_asset_json();
        let bin_path = dir.path().join("model.bin");
        std::fs::write(&bin_path, &bin).unwrap();
        let file_uri = format!(
            "file://{}",
            bin_path.to_str().unwrap().replace('\\', "/")
        );
        let (mut json, _) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String(file_uri);
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// Percent-encoded relative buffer URIs are decoded before the file is
    /// opened (the `gltf` crate decodes relative URIs with `urlencoding`).
    #[test]
    fn gltf_external_percent_encoded_uri() {
        let dir = TestTempDir::new("percent_uri");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("my%20model.bin".to_string());
        std::fs::write(dir.path().join("my model.bin"), &bin).unwrap();
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// Buffer URIs may point into a subdirectory of the base path.
    #[test]
    fn gltf_external_subdirectory() {
        let dir = TestTempDir::new("subdirectory");
        let (mut json, bin) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("sub/model.bin".to_string());
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub/model.bin"), &bin).unwrap();
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        assert_triangle_asset(&document);
    }

    /// Mixed buffers: buffer 0 embedded (`data:` URI), buffer 1 external.
    #[test]
    fn gltf_external_mixed_buffers() {
        let dir = TestTempDir::new("mixed");
        let positions_a = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let positions_b = [2.0f32, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 1.0, 0.0];
        let mut bin_a = Vec::new();
        push_f32_slice(&mut bin_a, &positions_a);
        let mut bin_b = Vec::new();
        push_f32_slice(&mut bin_b, &positions_b);
        std::fs::write(dir.path().join("b.bin"), &bin_b).unwrap();

        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Embedded", "mesh": 0 },
                { "name": "External", "mesh": 1 }
            ],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] },
                { "primitives": [{ "attributes": { "POSITION": 1 }, "mode": 4 }] }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [2.0, 0.0, 0.0], "max": [3.0, 1.0, 0.0] }
            ],
            "bufferViews": [
                { "buffer": 0, "byteLength": 36 },
                { "buffer": 1, "byteLength": 36 }
            ],
            "buffers": [
                { "byteLength": 36, "uri": format!(
                    "data:application/octet-stream;base64,{}",
                    base64_encode(&bin_a)
                ) },
                { "byteLength": 36, "uri": "b.bin" }
            ]
        });
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        let scene = &document.scenes[0];
        let root = scene.root();
        let children = scene.object(root).children.clone();
        assert_eq!(children.len(), 2);

        let mesh0 = match scene.object(children[0]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        let geometry0 = scene
            .world
            .geometry::<BufferGeometry>(scene.mesh(mesh0).geometry)
            .unwrap();
        assert_eq!(
            f32_attribute_values(geometry0, "position"),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );

        let mesh1 = match scene.object(children[1]).kind {
            ObjectKind::Mesh(mesh) => mesh,
            other => panic!("expected mesh, got {other:?}"),
        };
        let geometry1 = scene
            .world
            .geometry::<BufferGeometry>(scene.mesh(mesh1).geometry)
            .unwrap();
        assert_eq!(
            f32_attribute_values(geometry1, "position"),
            vec![2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 1.0, 0.0]
        );
    }

    /// A missing external buffer surfaces as [`LoaderError::Io`] (upstream
    /// rejects with `Failed to load buffer "..."`).
    #[test]
    fn gltf_external_missing_file() {
        let dir = TestTempDir::new("missing_file");
        let (mut json, _) = triangle_asset_json();
        json["buffers"][0]["uri"] = Value::String("missing.bin".to_string());
        let error = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap_err();
        assert!(matches!(error, LoaderError::Io(_)));
    }

    /// Upstream `loadBuffer` rejects buffers whose `type` is present and not
    /// `"arraybuffer"`.
    #[test]
    fn gltf_external_buffer_type() {
        // `type: "arraybuffer"` is accepted.
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        json["buffers"][0]["type"] = Value::String("arraybuffer".to_string());
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_triangle_asset(&document);

        // Any other type is rejected with the upstream message.
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        json["buffers"][0]["type"] = Value::String("invalid".to_string());
        let error = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap_err();
        assert!(matches!(error, LoaderError::InvalidData(_)));
        assert_eq!(
            error.to_string(),
            "invalid data: THREE.GLTFLoader: invalid buffer type is not supported."
        );
    }

    /// A GLB whose buffer 0 has no URI but whose `BIN` chunk is absent is
    /// rejected with [`LoaderError::MissingBlob`].
    #[test]
    fn gltf_external_missing_blob() {
        let (mut json, _) = triangle_asset_json();
        remove_buffer_uri(&mut json);
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total = 12 + 8 + json_bytes.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(BINARY_EXTENSION_HEADER_MAGIC);
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&BINARY_EXTENSION_CHUNK_TYPE_JSON.to_le_bytes());
        glb.extend_from_slice(&json_bytes);

        let error = GltfLoader::new().parse(&glb).unwrap_err();
        assert!(matches!(error, LoaderError::MissingBlob));
    }

    /// A buffer shorter than its declared `byteLength` is rejected with
    /// [`LoaderError::BufferLength`] (the `gltf` crate pads to 4-byte
    /// alignment before comparing).
    #[test]
    fn gltf_external_buffer_length() {
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        json["buffers"][0]["byteLength"] = Value::from(1000);
        let error = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap_err();
        assert!(matches!(
            error,
            LoaderError::BufferLength {
                buffer: 0,
                expected: 1000,
                ..
            }
        ));
    }

    /// An external image URI is read from disk and decoded.
    #[test]
    fn gltf_external_image() {
        let dir = TestTempDir::new("external_image");
        let png = red_png();
        std::fs::write(dir.path().join("texture.png"), &png).unwrap();
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] =
            serde_json::json!({ "index": 0 });
        json["textures"] = serde_json::json!([{ "source": 0 }]);
        json["images"] = serde_json::json!([
            { "uri": "texture.png", "mimeType": "image/png" }
        ]);
        let document = GltfLoader::new()
            .parse_with_base(&serde_json::to_vec(&json).unwrap(), dir.path())
            .unwrap();
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let texture = scene
            .world
            .texture::<Texture>(document.textures[0])
            .unwrap();
        assert_eq!(texture.name, "texture.png");
        let image = texture.source.data.as_image().unwrap();
        assert_eq!(image.width(), 2);
        assert_eq!(image.height(), 2);
    }

    /// Embedded image URIs: base64 and percent-encoded forms.
    #[test]
    fn gltf_embedded_image_uri() {
        let png = red_png();
        let (mut json, bin) = triangle_asset_json();
        embed_buffer(&mut json, &bin);
        json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] =
            serde_json::json!({ "index": 0 });
        json["textures"] = serde_json::json!([{ "source": 0 }]);

        // Base64 form.
        json["images"] = serde_json::json!([{
            "uri": format!("data:image/png;base64,{}", base64_encode(&png)),
            "mimeType": "image/png"
        }]);
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let texture = scene
            .world
            .texture::<Texture>(document.textures[0])
            .unwrap();
        assert_eq!(texture.source.data.as_image().unwrap().width(), 2);

        // Percent-encoded form.
        json["images"] = serde_json::json!([{
            "uri": format!("data:image/png,{}", percent_encode(&png)),
            "mimeType": "image/png"
        }]);
        let document = GltfLoader::new()
            .parse(&serde_json::to_vec(&json).unwrap())
            .unwrap();
        assert_eq!(document.textures.len(), 1);
        let scene = &document.scenes[0];
        let texture = scene
            .world
            .texture::<Texture>(document.textures[0])
            .unwrap();
        let image = texture.source.data.as_image().unwrap();
        assert_eq!(image.width(), 2);
        assert_eq!(image.height(), 2);
    }

    /// [`percent_decode_bytes`] keeps non-UTF-8 byte values intact.
    #[test]
    fn test_percent_decode_bytes() {
        assert_eq!(percent_decode_bytes("plain"), b"plain");
        assert_eq!(percent_decode_bytes("a%20b"), b"a b");
        assert_eq!(percent_decode_bytes("%00%FF%FE"), vec![0x00, 0xFF, 0xFE]);
        assert_eq!(percent_decode_bytes("%zz"), b"%zz");
        assert_eq!(percent_decode_bytes("%"), b"%");
        assert_eq!(percent_decode_bytes(""), Vec::<u8>::new());
    }

    /// [`validate_buffer_types`] accepts missing / `arraybuffer` types and
    /// rejects everything else with the upstream message.
    #[test]
    fn test_validate_buffer_types() {
        assert!(validate_buffer_types(&serde_json::json!({})).is_ok());
        assert!(validate_buffer_types(&serde_json::json!({ "buffers": [] })).is_ok());
        assert!(
            validate_buffer_types(&serde_json::json!({
                "buffers": [{ "byteLength": 0 }, { "byteLength": 0, "type": "arraybuffer" }]
            }))
            .is_ok()
        );
        let error = validate_buffer_types(&serde_json::json!({
            "buffers": [{ "byteLength": 0, "type": "element" }]
        }))
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid data: THREE.GLTFLoader: element buffer type is not supported."
        );
    }

    /// [`map_gltf_error`] preserves the dedicated buffer / I/O variants.
    #[test]
    fn test_map_gltf_error() {
        let buffer_length = map_gltf_error(gltf::Error::BufferLength {
            buffer: 3,
            expected: 100,
            actual: 4,
        });
        assert!(matches!(
            buffer_length,
            LoaderError::BufferLength {
                buffer: 3,
                expected: 100,
                actual: 4
            }
        ));
        assert!(matches!(
            map_gltf_error(gltf::Error::MissingBlob),
            LoaderError::MissingBlob
        ));
        assert!(matches!(
            map_gltf_error(gltf::Error::ExternalReferenceInSliceImport),
            LoaderError::ExternalReferenceInSliceImport
        ));
        let io = map_gltf_error(gltf::Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "nope",
        )));
        assert!(matches!(io, LoaderError::Io(_)));
        // Unknown errors stay inside `LoaderError::Gltf`.
        let other = map_gltf_error(gltf::Error::UnsupportedScheme);
        assert!(matches!(other, LoaderError::Gltf(_)));
    }
}
