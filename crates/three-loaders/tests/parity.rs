//! Integration / parity tests for `three-loaders`.
//!
//! These tests exercise the loaders end-to-end against the small fixtures in
//! `tests/fixtures/` plus generated PNG images, and pin the 1:1 behavioural
//! parity of the upstream Three.js r188 sources:
//!
//! | Upstream | Rust module |
//! | --- | --- |
//! | `src/loaders/TextureLoader.js` | [`texture_loader`] |
//! | `src/loaders/ImageLoader.js` | [`image_loader`] |
//! | `src/loaders/FileLoader.js` | [`file_loader`] |
//! | `src/loaders/Cache.js` | [`cache`] |
//! | `src/loaders/LoaderUtils.js` | [`loader::LoaderUtils`] |
//!
//! Every acceptance test from `.three-rs/TASKS/agent_47.json` is present:
//! `texture_loader_load_image`, `texture_loader_set_cross_origin`,
//! `image_loader_load`, `image_loader_set_path`, `file_loader_load_array_buffer`,
//! `file_loader_response_type`, `cache_add_get_remove_clear`,
//! `loader_utils_extract_url_base`, `loader_utils_resolve_url`,
//! `loaders_prelude`, `loaders_integration_obj`, `loaders_integration_gltf`.
//!
//! [`texture_loader`]: three_loaders::texture_loader
//! [`image_loader`]: three_loaders::image_loader
//! [`file_loader`]: three_loaders::file_loader
//! [`cache`]: three_loaders::cache
//! [`loader::LoaderUtils`]: three_loaders::LoaderUtils
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use three_loaders::FileLoader;
use three_loaders::GltfLoader;
use three_loaders::HttpCacheMode;
use three_loaders::ImageLoader;
use three_loaders::LoaderError;
use three_loaders::LoaderUtils;
use three_loaders::RequestPriority;
use three_loaders::ResponseType;
use three_loaders::TextureLoader;
use three_loaders::cache;
// The heavier format loaders are opt-in features (see the crate's `[features]`);
// the OBJ integration tests below only compile when `obj` is enabled.
#[cfg(feature = "obj")]
use three_loaders::ObjLoader;
#[cfg(feature = "obj")]
use three_loaders::ObjPrimitive;

/// Directory holding the integration-test fixtures.
fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

/// Path of a named fixture.
fn fixture(name: &str) -> PathBuf {
    fixtures_dir().join(name)
}

/// Path of a fixture as a UTF-8 `&str` (for loader `load` APIs).
fn fixture_url(name: &str) -> String {
    fixture(name)
        .to_str()
        .unwrap_or_else(|| panic!("fixture path is not UTF-8: {name}"))
        .to_string()
}

/// Serializes tests that touch the process-wide cache.
static GLOBAL_CACHE_LOCK: Mutex<()> = Mutex::new(());

/// Monotonic counter for unique temporary file names.
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Locks the global-cache test mutex.
fn lock_global_cache() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Creates a uniquely-named temporary file with `contents`.
fn temp_file(extension: &str, contents: &[u8]) -> PathBuf {
    let unique = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);

    let mut path = std::env::temp_dir();

    path.push(format!(
        "three-loaders-parity-{}-{unique}.{extension}",
        std::process::id()
    ));

    let mut file = std::fs::File::create(&path)
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", path.display()));

    file.write_all(contents)
        .unwrap_or_else(|error| panic!("failed to write {}: {error}", path.display()));

    path
}

/// Encodes a 4x4 RGBA PNG into bytes.
fn png_bytes() -> Vec<u8> {
    let mut buffer = Vec::new();

    let image = image::RgbaImage::from_fn(4, 4, |x, y| {
        image::Rgba([(x * 32) as u8, (y * 32) as u8, 128, 255])
    });

    image
        .write_to(
            &mut std::io::Cursor::new(&mut buffer),
            image::ImageFormat::Png,
        )
        .unwrap_or_else(|error| panic!("failed to encode PNG: {error}"));

    buffer
}

/// Creates a temporary PNG file and returns its path.
fn temp_png() -> PathBuf {
    temp_file("png", &png_bytes())
}

// ---------------------------------------------------------------------------
// Acceptance: texture_loader_load_image
// ---------------------------------------------------------------------------

#[test]
fn texture_loader_load_image() {
    let path = temp_png();

    let loader = TextureLoader::new();

    let texture = loader
        .load(path.to_str().unwrap_or_default())
        .unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("TextureLoader::load failed: {error}")
        });

    std::fs::remove_file(&path).ok();

    // Upstream `texture.image = image`.
    let three_materials::TextureData::Image(image) = &texture.source.data else {
        panic!("expected TextureData::Image");
    };

    assert_eq!(image.width(), 4);

    assert_eq!(image.height(), 4);

    assert_eq!(texture.width(), 4.0);

    assert_eq!(texture.height(), 4.0);

    // Upstream `texture.needsUpdate = true`.
    assert_eq!(texture.version, 1);

    assert!(texture.source.needs_update);

    assert_eq!(texture.source.version, 1);

    // The texture keeps the upstream `Texture` defaults.
    assert!(texture.flip_y);

    assert_eq!(
        texture.min_filter,
        three_materials::TextureFilter::LinearMipmapLinear
    );

    assert_eq!(texture.mag_filter, three_materials::TextureFilter::Linear);

    assert_eq!(texture.color_space, three_math::ColorSpace::NoColorSpace);
}

// ---------------------------------------------------------------------------
// Acceptance: texture_loader_set_cross_origin
// ---------------------------------------------------------------------------

#[test]
fn texture_loader_set_cross_origin() {
    let loader = TextureLoader::new();

    assert_eq!(loader.config.cross_origin, "anonymous");

    let mut loader = loader;

    let returned = loader
        .set_cross_origin("use-credentials")
        .set_path("textures/")
        .set_resource_path("maps/")
        .set_priority(RequestPriority::High)
        .set_cache(HttpCacheMode::NoStore);

    assert!(std::ptr::eq(returned, &raw const loader));

    assert_eq!(loader.config.cross_origin, "use-credentials");

    assert_eq!(loader.config.path, "textures/");

    assert_eq!(loader.config.resource_path, "maps/");

    assert_eq!(loader.config.priority, RequestPriority::High);

    assert_eq!(loader.config.cache, HttpCacheMode::NoStore);
}

// ---------------------------------------------------------------------------
// Acceptance: image_loader_load
// ---------------------------------------------------------------------------

#[test]
fn image_loader_load() {
    let path = temp_png();

    let loader = ImageLoader::new();

    let image = loader
        .load(path.to_str().unwrap_or_default())
        .unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("ImageLoader::load failed: {error}")
        });

    std::fs::remove_file(&path).ok();

    assert_eq!(image.width(), 4);

    assert_eq!(image.height(), 4);

    assert_eq!(image.color(), image::ColorType::Rgba8);
}

// ---------------------------------------------------------------------------
// Acceptance: image_loader_set_path
// ---------------------------------------------------------------------------

#[test]
fn image_loader_set_path() {
    let mut loader = ImageLoader::new();

    assert_eq!(loader.config.path, "");

    let returned = loader.set_path("assets/textures/");

    assert!(std::ptr::eq(returned, &raw const loader));

    assert_eq!(loader.config.path, "assets/textures/");

    // The path is prepended to the URL before resolution.
    let path = temp_png();

    let directory = path
        .parent()
        .unwrap_or(Path::new(""))
        .to_str()
        .unwrap_or_default()
        .to_string();

    let file_name = path
        .file_name()
        .unwrap_or_default()
        .to_str()
        .unwrap_or_default()
        .to_string();

    let mut loader = ImageLoader::new();

    loader.set_path(format!("{directory}/"));

    let image = loader.load(&file_name).unwrap_or_else(|error| {
        std::fs::remove_file(&path).ok();

        panic!("ImageLoader::load with path failed: {error}")
    });

    std::fs::remove_file(&path).ok();

    assert_eq!(image.width(), 4);
}

// ---------------------------------------------------------------------------
// Acceptance: file_loader_load_array_buffer
// ---------------------------------------------------------------------------

#[test]
fn file_loader_load_array_buffer() {
    let payload = [0u8, 1, 2, 3, 254, 255];

    let path = temp_file("bin", &payload);

    let loader = FileLoader::new();

    let data = loader
        .load(path.to_str().unwrap_or_default())
        .unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("FileLoader::load failed: {error}")
        });

    std::fs::remove_file(&path).ok();

    assert_eq!(data, payload);
}

// ---------------------------------------------------------------------------
// Acceptance: file_loader_response_type
// ---------------------------------------------------------------------------

#[test]
fn file_loader_response_type() {
    let mut loader = FileLoader::new();

    assert_eq!(loader.response_type, ResponseType::Text);

    assert_eq!(loader.response_type.as_str(), "");

    // Every upstream response type round-trips through the setter.
    for (response_type, text) in [
        (ResponseType::Text, ""),
        (ResponseType::ArrayBuffer, "arraybuffer"),
        (ResponseType::Blob, "blob"),
        (ResponseType::Document, "document"),
        (ResponseType::Json, "json"),
    ] {
        let returned = loader.set_response_type(response_type);

        assert!(std::ptr::eq(returned, &raw const loader));

        assert_eq!(loader.response_type, response_type);

        assert_eq!(response_type.as_str(), text);

        assert_eq!(text.parse::<ResponseType>().unwrap(), response_type);
    }

    // `json` response type parses the bytes.
    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Payload {
        name: String,
    }

    let path = temp_file("json", br#"{"name":"response"}"#);

    let url = path.to_str().unwrap_or_default().to_string();

    let payload: Payload = loader
        .set_response_type(ResponseType::Json)
        .load_json(&url)
        .unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("load_json failed: {error}")
        });

    std::fs::remove_file(&path).ok();

    assert_eq!(
        payload,
        Payload {
            name: "response".to_string()
        }
    );
}

// ---------------------------------------------------------------------------
// Acceptance: cache_add_get_remove_clear
// ---------------------------------------------------------------------------

#[test]
fn cache_add_get_remove_clear() {
    let mut cache = cache::Cache::new();

    assert!(!cache.enabled());

    assert_eq!(cache.max_entries(), cache::DEFAULT_MAX_ENTRIES);

    assert!(cache.is_empty());

    cache.set_enabled(true);

    assert!(cache.enabled());

    // add / get
    assert_eq!(cache.add("file:a.bin", vec![1, 2, 3]), None);

    assert_eq!(cache.get("file:a.bin"), Some(&[1, 2, 3][..]));

    assert_eq!(cache.get_owned("file:a.bin"), Some(vec![1, 2, 3]));

    assert!(cache.contains_key("file:a.bin"));

    assert_eq!(cache.len(), 1);

    // overwrite returns the previous value
    assert_eq!(cache.add("file:a.bin", vec![9]), Some(vec![1, 2, 3]));

    assert_eq!(cache.get("file:a.bin"), Some(&[9][..]));

    // remove
    assert_eq!(cache.remove("file:a.bin"), Some(vec![9]));

    assert_eq!(cache.remove("file:a.bin"), None);

    assert!(cache.is_empty());

    // clear
    cache.add("file:b.bin", vec![4]);

    cache.add("file:c.bin", vec![5]);

    cache.clear();

    assert!(cache.is_empty());

    assert_eq!(cache.keys().count(), 0);
}

/// Upstream `Cache.enabled = false` gates `add` / `get` but not `remove` / `clear`.
#[test]
fn cache_disabled_gates_add_and_get_only() {
    let mut cache = cache::Cache::new();

    assert_eq!(cache.add("file:a.bin", vec![1]), None);

    assert_eq!(cache.get("file:a.bin"), None);

    // `remove` / `clear` operate on the raw map (upstream parity): they are
    // not gated by `enabled`.
    cache.set_enabled(true);

    cache.add("file:a.bin", vec![1]);

    cache.set_enabled(false);

    assert_eq!(cache.get("file:a.bin"), None);

    assert_eq!(cache.remove("file:a.bin"), Some(vec![1]));

    assert!(cache.is_empty());
}

/// Upstream `isBlobURL`: blob URLs are never cached.
#[test]
fn cache_blob_urls_are_never_cached() {
    let mut cache = cache::Cache::new();

    cache.set_enabled(true);

    assert_eq!(
        cache.add("image:blob:http://example.com/a.png", vec![1]),
        None
    );

    assert!(cache.is_empty());

    cache.add("image:http://example.com/a.png", vec![2]);

    assert_eq!(cache.get("image:http://example.com/a.png"), Some(&[2][..]));
}

/// The contract's max-size bound evicts the oldest entry (FIFO).
#[test]
fn cache_max_entries_evicts_oldest() {
    let mut cache = cache::Cache::with_max_entries(2);

    cache.set_enabled(true);

    cache.add("file:a", vec![1]);

    cache.add("file:b", vec![2]);

    cache.add("file:c", vec![3]);

    assert_eq!(cache.get("file:a"), None);

    assert_eq!(cache.get("file:b"), Some(&[2][..]));

    assert_eq!(cache.get("file:c"), Some(&[3][..]));
}

/// The process-wide cache singleton round-trips.
#[test]
fn cache_global_singleton() {
    let _guard = lock_global_cache();

    let key = "file:three-loaders-parity-global.bin";

    cache::set_global_enabled(true);

    cache::global_clear();

    assert_eq!(cache::global_add(key, vec![7, 8]), None);

    assert_eq!(cache::global_get(key), Some(vec![7, 8]));

    assert_eq!(cache::global_remove(key), Some(vec![7, 8]));

    assert_eq!(cache::global_get(key), None);

    cache::set_global_enabled(false);

    cache::global_clear();
}

// ---------------------------------------------------------------------------
// Acceptance: loader_utils_extract_url_base
// ---------------------------------------------------------------------------

#[test]
fn loader_utils_extract_url_base() {
    // Hard-coded cases from upstream `LoaderUtils.extractUrlBase`.
    assert_eq!(
        LoaderUtils::extract_url_base("textures/land_ocean.jpg"),
        "textures/"
    );

    assert_eq!(LoaderUtils::extract_url_base("land_ocean.jpg"), "./");

    assert_eq!(LoaderUtils::extract_url_base("/land_ocean.jpg"), "/");

    assert_eq!(LoaderUtils::extract_url_base("a/b/c.png"), "a/b/");

    assert_eq!(
        LoaderUtils::extract_url_base("https://x.y/z/a.png"),
        "https://x.y/z/"
    );

    assert_eq!(LoaderUtils::extract_url_base("a/b/"), "a/b/");

    assert_eq!(LoaderUtils::extract_url_base(""), "./");

    // Backslashes are not separators (upstream uses '/').
    assert_eq!(LoaderUtils::extract_url_base(r"textures\a.png"), "./");
}

// ---------------------------------------------------------------------------
// Acceptance: loader_utils_resolve_url
// ---------------------------------------------------------------------------

#[test]
fn loader_utils_resolve_url() {
    // Invalid URL
    assert_eq!(LoaderUtils::resolve_url("", "textures/"), "");

    // Absolute URL http://, https://, //
    assert_eq!(
        LoaderUtils::resolve_url("http://example.com/a.png", "textures/"),
        "http://example.com/a.png"
    );

    assert_eq!(
        LoaderUtils::resolve_url("https://example.com/a.png", "textures/"),
        "https://example.com/a.png"
    );

    assert_eq!(
        LoaderUtils::resolve_url("//cdn.example.com/a.png", "textures/"),
        "//cdn.example.com/a.png"
    );

    // Data URI
    assert_eq!(
        LoaderUtils::resolve_url("data:image/png;base64,AA==", "textures/"),
        "data:image/png;base64,AA=="
    );

    // Blob URL
    assert_eq!(
        LoaderUtils::resolve_url("blob:http://example.com/uuid", "textures/"),
        "blob:http://example.com/uuid"
    );

    // Host Relative URL: path is truncated to scheme + host.
    assert_eq!(
        LoaderUtils::resolve_url("/a.png", "http://example.com/dir/"),
        "http://example.com/a.png"
    );

    assert_eq!(
        LoaderUtils::resolve_url("/a.png", "https://example.com:8080/dir/"),
        "https://example.com:8080/a.png"
    );

    // Relative URL
    assert_eq!(
        LoaderUtils::resolve_url("a.png", "textures/"),
        "textures/a.png"
    );

    assert_eq!(LoaderUtils::resolve_url("a.png", ""), "a.png");
}

// ---------------------------------------------------------------------------
// Acceptance: loaders_prelude
// ---------------------------------------------------------------------------

#[test]
fn loaders_prelude() {
    // Everything below is imported from `three_loaders::prelude::*`.
    use three_loaders::prelude::*;

    let file_loader = FileLoader::new();

    assert_eq!(file_loader.response_type, ResponseType::Text);

    assert_eq!(file_loader.mime_type, "");

    let image_loader = ImageLoader::new();

    assert_eq!(image_loader.config.cross_origin, "anonymous");

    let texture_loader = TextureLoader::new();

    assert_eq!(texture_loader.config.path, "");

    let mut cache = Cache::new();

    cache.set_enabled(true);

    cache.add("file:a.bin", vec![1, 2, 3]);

    assert_eq!(cache.get("file:a.bin"), Some(&[1, 2, 3][..]));

    assert_eq!(LoaderUtils::extract_url_base("a/b.png"), "a/");

    assert_eq!(
        LoaderUtils::resolve_url("a.png", "textures/"),
        "textures/a.png"
    );

    let config = LoaderConfig::new();

    assert_eq!(config.cross_origin, "anonymous");

    assert_eq!(config.priority, RequestPriority::Auto);

    assert_eq!(config.cache, HttpCacheMode::Default);

    let error: LoaderError = LoaderError::Parse("x".to_string());

    assert!(error.to_string().contains("parse error"));

    assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");

    assert_eq!(percent_decode("a%20b"), "a b");

    let mut headers = std::collections::HashMap::new();

    headers.insert("X-Test".to_string(), "1".to_string());

    let mut config = LoaderConfig::new();

    config.set_request_header(headers);

    assert_eq!(config.request_header.len(), 1);
}

// ---------------------------------------------------------------------------
// Acceptance: loaders_integration_obj
// ---------------------------------------------------------------------------

#[cfg(feature = "obj")]
#[test]
fn loaders_integration_obj() {
    let url = fixture_url("triangle.obj");

    let loader = ObjLoader::new();

    let document = loader
        .load(&url)
        .unwrap_or_else(|error| panic!("OBJ fixture failed to load: {error}"));

    // `mtllib` is recorded in file order.
    assert_eq!(
        document.material_libraries,
        vec!["triangle.mtl".to_string()]
    );

    // One `o Triangle` object with one `usemtl Red` material slot.
    assert_eq!(document.objects.len(), 1);

    let object = &document.objects[0];

    assert_eq!(object.name, "Triangle");

    assert_eq!(object.primitive, ObjPrimitive::Mesh);

    assert_eq!(object.materials.len(), 1);

    assert_eq!(object.materials[0].name, "Red");

    assert_eq!(object.materials[0].mtllib, "triangle.mtl");

    // The geometry is non-indexed: 3 positions / 3 uvs / 3 normals.
    let position = object
        .geometry
        .get_attribute("position")
        .expect("position attribute");

    assert_eq!(position.count(), 3);

    let normal = object
        .geometry
        .get_attribute("normal")
        .expect("normal attribute");

    assert_eq!(normal.count(), 3);

    let uv = object.geometry.get_attribute("uv").expect("uv attribute");

    assert_eq!(uv.count(), 3);

    // `to_scene` builds a scene graph with one mesh. (`World::meshes` is a
    // dense arena padded with default payloads, so count `ObjectKind::Mesh`
    // objects rather than reading `meshes.len()`.)
    let scene = document.to_scene();

    let mesh_count = scene
        .world
        .objects
        .iter()
        .filter(|(_, object)| matches!(object.kind, three_core::ObjectKind::Mesh(_)))
        .count();

    assert_eq!(mesh_count, 1);

    assert_eq!(scene.world.geometries.len(), 1);

    assert_eq!(scene.world.materials.len(), 1);
}

/// The OBJ fixture also parses from a raw byte slice (upstream `parse`).
#[cfg(feature = "obj")]
#[test]
fn loaders_integration_obj_parse_slice() {
    let data = std::fs::read(fixture("triangle.obj")).expect("fixture readable");

    let loader = ObjLoader::new();

    let document = loader
        .parse(&data)
        .unwrap_or_else(|error| panic!("OBJ parse failed: {error}"));

    assert_eq!(document.objects.len(), 1);

    // `g` groups and `o` objects both start a new object (upstream
    // `_object_pattern = /^[og]\s*(.+)?/`).
    let grouped = loader
        .parse(b"g GroupA\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        .unwrap_or_else(|error| panic!("OBJ group parse failed: {error}"));

    assert_eq!(grouped.objects.len(), 1);

    assert_eq!(grouped.objects[0].name, "GroupA");

    // Malformed input is a parse error, not a panic.
    let error = loader.parse(b"v not a number\nf 1 2 3\n").unwrap_err();

    assert!(matches!(error, three_loaders::ObjError::Parse(_)));
}

// ---------------------------------------------------------------------------
// Acceptance: loaders_integration_gltf
// ---------------------------------------------------------------------------

#[test]
fn loaders_integration_gltf() {
    let url = fixture_url("triangle.gltf");

    let loader = GltfLoader::new();

    let document = loader
        .load(&url)
        .unwrap_or_else(|error| panic!("glTF fixture failed to load: {error}"));

    // Asset metadata.
    assert_eq!(document.asset.version, "2.0");

    assert_eq!(document.asset.generator, "three-rs-test-fixture");

    // Default scene + one scene holding one mesh. (`World::meshes` is a dense
    // arena padded with default payloads, so count `ObjectKind::Mesh`
    // objects rather than reading `meshes.len()`.)
    assert_eq!(document.scene, 0);

    assert_eq!(document.scenes.len(), 1);

    let scene = &document.scenes[0];

    let mesh_count = scene
        .world
        .objects
        .iter()
        .filter(|(_, object)| matches!(object.kind, three_core::ObjectKind::Mesh(_)))
        .count();

    assert_eq!(mesh_count, 1);

    assert_eq!(scene.world.geometries.len(), 1);

    assert_eq!(scene.world.materials.len(), 1);

    // The perspective camera and the animation clip are parsed.
    assert_eq!(document.cameras.len(), 1);

    assert_eq!(document.animations.len(), 1);

    assert_eq!(document.animations[0].name, "Spin");

    // No textures in the fixture.
    assert!(document.textures.is_empty());
}

/// The glTF fixture also parses from a raw byte slice with an explicit base.
#[test]
fn loaders_integration_gltf_parse_slice() {
    let data = std::fs::read(fixture("triangle.gltf")).expect("fixture readable");

    let loader = GltfLoader::new();

    let document = loader
        .parse_with_base(&data, &fixtures_dir())
        .unwrap_or_else(|error| panic!("glTF parse failed: {error}"));

    assert_eq!(document.scenes.len(), 1);

    assert_eq!(document.scene, 0);
}

// ---------------------------------------------------------------------------
// Parity: upstream-behaviour pins
// ---------------------------------------------------------------------------

/// `parity_TextureLoader_load`: the returned texture is immediately usable
/// (upstream returns the `Texture` before the image finishes loading).
#[test]
fn parity_textureloader_load() {
    let path = temp_png();

    let loader = TextureLoader::new();

    let texture = loader
        .load(path.to_str().unwrap_or_default())
        .unwrap_or_else(|error| {
            std::fs::remove_file(&path).ok();

            panic!("load failed: {error}")
        });

    std::fs::remove_file(&path).ok();

    // Upstream `new Texture()` defaults are preserved.
    assert_eq!(texture.channel, 0);

    assert_eq!(texture.mapping, three_materials::TextureMapping::Uv);

    assert_eq!(texture.wrap_s, three_materials::Wrapping::ClampToEdge);

    assert_eq!(texture.wrap_t, three_materials::Wrapping::ClampToEdge);

    assert_eq!(texture.anisotropy, 1.0);

    assert!(texture.generate_mipmaps);

    assert_eq!(texture.unpack_alignment, 4);
}

/// `parity_ImageLoader_load`: data URIs are decoded without touching disk.
#[test]
fn parity_imageloader_data_uri() {
    let loader = ImageLoader::new();

    let bytes = png_bytes();

    let mut data_uri = String::from("data:image/png;base64,");

    data_uri.push_str(&base64_encode(&bytes));

    let image = loader
        .load(&data_uri)
        .unwrap_or_else(|error| panic!("data URI load failed: {error}"));

    assert_eq!(image.width(), 4);

    assert_eq!(image.height(), 4);
}

/// `parity_FileLoader_load`: `data:` URIs (percent + base64) and network URLs.
#[test]
fn parity_fileloader_data_uri() {
    let loader = FileLoader::new();

    assert_eq!(
        loader.load("data:text/plain,hello%20world%21").unwrap(),
        b"hello world!"
    );

    assert_eq!(
        loader
            .load("data:application/octet-stream;base64,aGVsbG8=")
            .unwrap(),
        b"hello"
    );

    assert!(matches!(
        loader.load("https://example.com/a.bin"),
        Err(LoaderError::UnsupportedFeature(_))
    ));
}

/// `parity_FileLoader_parse`: the response-type machinery.
#[test]
fn parity_fileloader_parse() {
    let loader = FileLoader::new();

    assert_eq!(loader.parse(&[1, 2, 3]).unwrap(), vec![1, 2, 3]);

    assert_eq!(loader.parse_text(b"hello").unwrap(), "hello");

    assert!(loader.parse_text(&[0xFF, 0xFE]).is_err());

    assert!(matches!(
        loader.parse_document(b"<html></html>"),
        Err(LoaderError::UnsupportedFeature(_))
    ));

    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Payload {
        value: u32,
    }

    let payload: Payload = loader.parse_json(br#"{"value":7}"#).unwrap();

    assert_eq!(payload, Payload { value: 7 });
}

/// `parity_FileLoader_abort`: aborting marks the next load.
#[test]
fn parity_fileloader_abort() {
    let mut loader = FileLoader::new();

    loader.abort();

    assert!(loader.is_aborted());

    assert!(matches!(
        loader.load("http://example.com/x"),
        Err(LoaderError::UnsupportedFeature(_))
    ));

    assert!(!loader.is_aborted());
}

/// `parity_Cache_add`: the global cache is disabled by default.
#[test]
fn parity_cache_disabled_by_default() {
    let _guard = lock_global_cache();

    cache::set_global_enabled(false);

    cache::global_clear();

    let path = temp_file("nocache", b"x");

    let url = path.to_str().unwrap_or_default().to_string();

    let loader = FileLoader::new();

    assert_eq!(loader.load(&url).unwrap(), b"x");

    assert_eq!(cache::global_get(&format!("file:{url}")), None);

    std::fs::remove_file(&path).ok();
}

/// `parity_FileLoader_cache`: a cached load does not touch the filesystem.
#[test]
fn parity_fileloader_cache() {
    let _guard = lock_global_cache();

    let path = temp_file("cache", b"cached-bytes");

    let url = path.to_str().unwrap_or_default().to_string();

    cache::set_global_enabled(true);

    cache::global_clear();

    let loader = FileLoader::new();

    assert_eq!(loader.load(&url).unwrap(), b"cached-bytes");

    // Remove the file: the second load must come from the cache.
    std::fs::remove_file(&path).ok();

    assert_eq!(loader.load(&url).unwrap(), b"cached-bytes");

    cache::set_global_enabled(false);

    cache::global_clear();
}

/// `parity_TextureLoader_cache`: the image cache key is `image:<url>`.
#[test]
fn parity_textureloader_cache() {
    let _guard = lock_global_cache();

    let path = temp_png();

    let url = path.to_str().unwrap_or_default().to_string();

    cache::set_global_enabled(true);

    cache::global_clear();

    let loader = TextureLoader::new();

    assert_eq!(loader.load(&url).unwrap().width(), 4.0);

    assert!(cache::global_get(&format!("image:{url}")).is_some());

    std::fs::remove_file(&path).ok();

    assert_eq!(loader.load(&url).unwrap().width(), 4.0);

    cache::set_global_enabled(false);

    cache::global_clear();
}

/// `parity_LoaderUtils_resolve_url`: the full upstream regex table.
#[test]
fn parity_loaderutils_resolve_url_table() {
    // (url, path, expected)
    let cases = [
        ("", "models/", ""),
        ("a.bin", "models/", "models/a.bin"),
        ("../a.bin", "models/", "models/../a.bin"),
        ("/a.bin", "models/", "models//a.bin"),
        ("//cdn/a.bin", "models/", "//cdn/a.bin"),
        ("http://x/a.bin", "models/", "http://x/a.bin"),
        ("https://x/a.bin", "models/", "https://x/a.bin"),
        ("HTTP://X/a.bin", "models/", "HTTP://X/a.bin"),
        (
            "data:image/png;base64,AA==",
            "models/",
            "data:image/png;base64,AA==",
        ),
        ("blob:http://x/y", "models/", "blob:http://x/y"),
        (
            "/tex.png",
            "https://cdn.example.com/assets/",
            "https://cdn.example.com/tex.png",
        ),
        (
            "/tex.png",
            "https://cdn.example.com",
            "https://cdn.example.com/tex.png",
        ),
        (
            "tex.png",
            "https://cdn.example.com/assets/",
            "https://cdn.example.com/assets/tex.png",
        ),
    ];

    for (url, path, expected) in cases {
        assert_eq!(
            LoaderUtils::resolve_url(url, path),
            expected,
            "url={url:?} path={path:?}"
        );
    }
}

/// `parity_LoaderUtils_extract_url_base`: the full upstream table.
#[test]
fn parity_loaderutils_extract_url_base_table() {
    let cases = [
        ("models/duck/duck.gltf", "models/duck/"),
        ("duck.gltf", "./"),
        ("", "./"),
        ("/", "/"),
        ("https://a/b/c.gltf", "https://a/b/"),
        ("a/b/", "a/b/"),
        ("a?b=c/d.png", "a?b=c/"),
    ];

    for (url, expected) in cases {
        assert_eq!(LoaderUtils::extract_url_base(url), expected, "url={url:?}");
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Standard base64 encoder (with padding), for building data URIs.
fn base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    let mut output = String::with_capacity(input.len().div_ceil(3) * 4);

    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);

        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));

        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));

        let triple = (b0 << 16) | (b1 << 8) | b2;

        output.push(ALPHABET[((triple >> 18) & 0x3F) as usize] as char);

        output.push(ALPHABET[((triple >> 12) & 0x3F) as usize] as char);

        if chunk.len() > 1 {
            output.push(ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            output.push('=');
        }

        if chunk.len() > 2 {
            output.push(ALPHABET[(triple & 0x3F) as usize] as char);
        } else {
            output.push('=');
        }
    }

    output
}
