//! glTF stress tests — real-world glTF 2.0 features, parsed with
//! [`GltfLoader::parse`] from procedurally-built JSON documents (embedded
//! base64 buffers) plus a GLB container.
//!
//! Coverage mirrors the features the browser demo's drag-and-drop viewer must
//! survive:
//!
//! | Test | Feature |
//! | --- | --- |
//! | `pbr_metallic_roughness_material` | `pbrMetallicRoughness` factors → `MeshStandardMaterial` |
//! | `embedded_texture_image` | embedded (bufferView) PNG → `TextureData::Image` |
//! | `skinning_joints_and_skins` | `skins` / `joints` / `JOINTS_0` / `WEIGHTS_0` → `Skeleton` |
//! | `morph_targets` | primitive `targets` + node `weights` → morph attributes |
//! | `glb_container` | binary glTF (GLB) chunked container |
//! | `malformed_bytes_return_err_not_panic` | garbage / truncated / non-glTF input → `Err`, never a panic |
//!
//! Every document is tiny and self-contained (no external files), so the suite
//! runs offline and deterministically.

use three_core::{ObjectHandle, ObjectKind, Scene};
use three_geometries::BufferGeometry;
use three_loaders::gltf_loader::{GltfDocument, GltfLoader};
use three_loaders::LoaderError;
use three_materials::{MeshStandardMaterial, Texture, TextureData};
use three_math::Matrix4;
use serde_json::{Value, json};

/// glTF `componentType` for 32-bit floats.
const GLTF_FLOAT: u32 = 5126;
/// glTF `componentType` for 32-bit unsigned integers.
const GLTF_UINT: u32 = 5125;
/// glTF bufferView target: vertex attributes.
const GLTF_ARRAY_BUFFER: u32 = 34_962;
/// glTF bufferView target: indices.
const GLTF_ELEMENT_BUFFER: u32 = 34_963;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Appends little-endian `f32` values to `bin`.
fn push_f32(bin: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        bin.extend_from_slice(&value.to_le_bytes());
    }
}

/// Base64-encodes `data` (standard alphabet, padded).
fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).map_or(0, |&value| u32::from(value));
        let b2 = chunk.get(2).map_or(0, |&value| u32::from(value));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

/// A `data:application/octet-stream;base64,…` URI for `bin`.
fn data_uri(bin: &[u8]) -> String {
    format!(
        "data:application/octet-stream;base64,{}",
        base64_encode(bin)
    )
}

/// Encodes a 4x4 RGBA PNG into bytes (embedded-texture fixture).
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

/// Parses a glTF JSON value.
fn parse_json(json: &Value) -> Result<GltfDocument, LoaderError> {
    GltfLoader::new()
        .parse(&serde_json::to_vec(json).unwrap_or_default())
}

/// A single-triangle POSITION buffer (3 vertices, non-indexed).
fn triangle_bin() -> Vec<u8> {
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut bin = Vec::new();
    push_f32(&mut bin, &positions);
    bin
}

/// POSITION accessor for [`triangle_bin`].
fn triangle_position_accessor() -> Value {
    json!({
        "bufferView": 0, "componentType": GLTF_FLOAT, "count": 3, "type": "VEC3",
        "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
    })
}

/// Collects every mesh handle in a scene subtree.
fn collect_meshes(scene: &Scene, handle: ObjectHandle, out: &mut Vec<three_core::MeshHandle>) {
    let object = scene.object(handle);
    if let ObjectKind::Mesh(mesh) = object.kind {
        out.push(mesh);
    }
    for &child in &object.children {
        collect_meshes(scene, child, out);
    }
}

/// Wraps a JSON document and a BIN payload into a GLB container.
fn glb_from(json: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(json).unwrap_or_default();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.to_vec();
    while bin_bytes.len() % 4 != 0 {
        bin_bytes.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin_bytes);
    out
}

// ---------------------------------------------------------------------------
// PBR metallic-roughness
// ---------------------------------------------------------------------------

/// `pbrMetallicRoughness` factors map onto a `MeshStandardMaterial`.
#[test]
fn pbr_metallic_roughness_material() {
    let bin = triangle_bin();
    let document = parse_json(&json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
        "scenes": [{ "name": "PbrScene", "nodes": [0] }],
        "nodes": [{ "name": "PbrTriangle", "mesh": 0 }],
        "meshes": [{ "name": "PbrTriangle", "primitives": [{
            "attributes": { "POSITION": 0 },
            "material": 0,
            "mode": 4
        }] }],
        "materials": [{
            "name": "CarPaint",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.6, 0.7, 1.0],
                "metallicFactor": 0.85,
                "roughnessFactor": 0.35
            }
        }],
        "accessors": [triangle_position_accessor()],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": GLTF_ARRAY_BUFFER }],
        "buffers": [{ "byteLength": 36, "uri": data_uri(&bin) }]
    }))
    .expect("PBR glTF should parse");

    assert_eq!(document.asset.version, "2.0");
    assert_eq!(document.scenes.len(), 1);
    let scene = &document.scenes[0];
    let mut meshes = Vec::new();
    collect_meshes(scene, scene.root(), &mut meshes);
    assert_eq!(meshes.len(), 1, "expected one mesh");

    let mesh = scene.mesh(meshes[0]);
    let material = scene
        .world
        .material::<MeshStandardMaterial>(mesh.material)
        .expect("PBR material should be a MeshStandardMaterial");
    assert_eq!(material.name, "CarPaint");
    assert!((material.parameters.color.r - 0.5).abs() < 1e-6);
    assert!((material.parameters.color.g - 0.6).abs() < 1e-6);
    assert!((material.parameters.color.b - 0.7).abs() < 1e-6);
    assert!((material.parameters.metalness - 0.85).abs() < 1e-6);
    assert!((material.parameters.roughness - 0.35).abs() < 1e-6);
    // No texture was referenced, so the map slot stays empty.
    assert!(material.parameters.map.is_none());
}

// ---------------------------------------------------------------------------
// Embedded textures
// ---------------------------------------------------------------------------

/// An embedded (bufferView) PNG decodes into a `TextureData::Image` and is
/// bound to the material's `map` slot.
#[test]
fn embedded_texture_image() {
    let png = png_bytes();
    let mut bin = triangle_bin();
    let png_start = bin.len();
    bin.extend_from_slice(&png);

    let document = parse_json(&json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0 },
            "material": 0,
            "mode": 4
        }] }],
        "materials": [{
            "name": "Textured",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 },
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9
            }
        }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "samplers": [{ "magFilter": 9728, "minFilter": 9987, "wrapS": 33071, "wrapT": 10497 }],
        "images": [{ "bufferView": 1, "mimeType": "image/png", "name": "checker" }],
        "accessors": [triangle_position_accessor()],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": GLTF_ARRAY_BUFFER },
            { "buffer": 0, "byteOffset": png_start, "byteLength": png.len() }
        ],
        "buffers": [{ "byteLength": bin.len(), "uri": data_uri(&bin) }]
    }))
    .expect("embedded-texture glTF should parse");

    assert_eq!(document.textures.len(), 1, "one texture should be loaded");
    let scene = &document.scenes[0];
    let texture = scene
        .world
        .texture::<Texture>(document.textures[0])
        .expect("texture handle should resolve");
    assert_eq!(texture.name, "checker");
    let TextureData::Image(image) = &texture.source.data else {
        panic!("expected an embedded image, got {:?}", texture.source.data);
    };
    assert_eq!(image.width(), 4);
    assert_eq!(image.height(), 4);

    // The material's map slot points at the same texture.
    let mut meshes = Vec::new();
    collect_meshes(scene, scene.root(), &mut meshes);
    let mesh = scene.mesh(meshes[0]);
    let material = scene
        .world
        .material::<MeshStandardMaterial>(mesh.material)
        .expect("material should resolve");
    assert_eq!(material.parameters.map, Some(document.textures[0]));
}

// ---------------------------------------------------------------------------
// Skinning (joints / skins)
// ---------------------------------------------------------------------------

/// A skinned mesh binds a `Skeleton` (joints + inverse bind matrices) and the
/// geometry carries `skinIndex` / `skinWeight` attributes.
#[test]
fn skinning_joints_and_skins() {
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let joints: [u8; 12] = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0];
    let weights: [f32; 12] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0,
    ];
    let mut bin = Vec::new();
    push_f32(&mut bin, &positions);
    bin.extend_from_slice(&joints);
    push_f32(&mut bin, &weights);
    // Two bones, each with a 4x4 identity inverse bind matrix.
    let ibm_start = bin.len();
    for _ in 0..2 {
        for i in 0..16 {
            let value = if i % 5 == 0 { 1.0f32 } else { 0.0 };
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }

    let document = parse_json(&json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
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
            { "bufferView": 0, "componentType": GLTF_FLOAT, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 0, "byteOffset": 36, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 0, "byteOffset": 48, "componentType": GLTF_FLOAT, "count": 3, "type": "VEC4" },
            { "bufferView": 1, "componentType": GLTF_FLOAT, "count": 2, "type": "MAT4" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 96 },
            { "buffer": 0, "byteOffset": ibm_start, "byteLength": 128 }
        ],
        "buffers": [{ "byteLength": bin.len(), "uri": data_uri(&bin) }]
    }))
    .expect("skinned glTF should parse");

    assert_eq!(document.skeletons.len(), 1, "one skeleton should be created");
    let scene = &document.scenes[0];
    let root = scene.root();
    // The armature node owns the two joint bones.
    let armature = scene.object(root).children[0];
    assert_eq!(scene.object(armature).children.len(), 2);
    let bone0 = scene.object(armature).children[0];
    assert_eq!(scene.object(bone0).kind, ObjectKind::Bone);

    // Find the skinned mesh.
    let mut meshes = Vec::new();
    collect_meshes(scene, root, &mut meshes);
    let skinned = meshes
        .iter()
        .copied()
        .find(|&mesh| scene.mesh(mesh).skeleton.is_some())
        .expect("a skinned mesh should be bound");
    let mesh = scene.mesh(skinned);
    let skeleton_handle = mesh.skeleton.expect("skinned mesh has a skeleton");
    let skeleton = document
        .skeletons
        .get(skeleton_handle)
        .expect("skeleton handle should resolve");
    assert_eq!(skeleton.bones.len(), 2);
    assert_eq!(skeleton.bone_inverses.len(), 2);
    // `mesh.bind(skeleton, identity)`.
    assert_eq!(mesh.bind_matrix, Matrix4::identity());
    assert_eq!(mesh.bind_matrix_inverse, Matrix4::identity());

    // The geometry carries the skinning attributes.
    let geometry = scene
        .world
        .geometry::<BufferGeometry>(mesh.geometry)
        .expect("geometry should resolve");
    assert!(geometry.has_attribute("skinIndex"));
    assert!(geometry.has_attribute("skinWeight"));
}

// ---------------------------------------------------------------------------
// Morph targets
// ---------------------------------------------------------------------------

/// Primitive `targets` + node `weights` produce relative morph attributes and
/// a named morph-target dictionary.
#[test]
fn morph_targets() {
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    // A relative morph delta: vertex 1 moves +1 on Y.
    let delta: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let mut bin = Vec::new();
    push_f32(&mut bin, &positions);
    let delta_start = bin.len();
    push_f32(&mut bin, &delta);

    let document = parse_json(&json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Morphy", "mesh": 0, "weights": [0.5] }],
        "meshes": [{
            "name": "MorphMesh",
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "targets": [{ "POSITION": 1 }],
                "mode": 4
            }],
            "weights": [0.25],
            "extras": { "targetNames": ["smile"] }
        }],
        "accessors": [
            { "bufferView": 0, "componentType": GLTF_FLOAT, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 0, "byteOffset": delta_start, "componentType": GLTF_FLOAT, "count": 3,
              "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 0.0] }
        ],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
        "buffers": [{ "byteLength": bin.len(), "uri": data_uri(&bin) }]
    }))
    .expect("morph-target glTF should parse");

    let scene = &document.scenes[0];
    let mut meshes = Vec::new();
    collect_meshes(scene, scene.root(), &mut meshes);
    let mesh = scene.mesh(meshes[0]);
    // Node-level weights override mesh-level weights.
    assert_eq!(mesh.morph_target_influences, vec![0.5]);
    assert_eq!(mesh.morph_target_dictionary.get("smile"), Some(&0));

    let geometry = scene
        .world
        .geometry::<BufferGeometry>(mesh.geometry)
        .expect("geometry should resolve");
    assert!(geometry.morph_targets_relative);
    let morphs = geometry
        .morph_attributes
        .get("position")
        .expect("position morph attribute");
    assert_eq!(morphs.len(), 1);
    match &morphs[0] {
        three_geometries::Attribute::F32(attribute) => {
            assert_eq!(attribute.array.len(), 9);
            assert!((attribute.array[4] - 1.0).abs() < 1e-6);
        }
        other => panic!("expected F32 morph attribute, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// GLB container
// ---------------------------------------------------------------------------

/// A binary glTF (GLB) container parses identically to JSON glTF.
#[test]
fn glb_container() {
    let bin = triangle_bin();
    let document_json = json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0 },
            "indices": 1,
            "mode": 4
        }] }],
        "accessors": [
            triangle_position_accessor(),
            { "bufferView": 1, "componentType": GLTF_UINT, "count": 3, "type": "SCALAR" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": GLTF_ARRAY_BUFFER },
            { "buffer": 0, "byteOffset": 36, "byteLength": 12, "target": GLTF_ELEMENT_BUFFER }
        ],
        "buffers": [{ "byteLength": 48 }]
    });
    // Append a 3-index buffer (0, 1, 2) after the positions.
    let mut bin_with_indices = bin.clone();
    for index in 0u32..3 {
        bin_with_indices.extend_from_slice(&index.to_le_bytes());
    }
    let bytes = glb_from(&document_json, &bin_with_indices);

    let document = GltfLoader::new()
        .parse(&bytes)
        .expect("GLB should parse");
    assert_eq!(document.scenes.len(), 1);
    assert_eq!(document.asset.version, "2.0");
    let scene = &document.scenes[0];
    let mut meshes = Vec::new();
    collect_meshes(scene, scene.root(), &mut meshes);
    assert_eq!(meshes.len(), 1);
    let geometry = scene
        .world
        .geometry::<BufferGeometry>(scene.mesh(meshes[0]).geometry)
        .expect("geometry should resolve");
    let index = geometry.index().expect("indexed GLB mesh");
    assert_eq!(index.count(), 3);
    assert_eq!(index.get(2), 2);
}

// ---------------------------------------------------------------------------
// Scene graph — MeshHandle <-> ObjectHandle index invariant
// ---------------------------------------------------------------------------

/// Every mesh object must land at the same dense index as its mesh payload so
/// `MeshHandle -> ObjectHandle` (and therefore `scene.add(mesh)` /
/// `scene.object(mesh.into())`) addresses the mesh object itself.
///
/// Regression test: the loader used to insert the object and the payload into
/// their separate arenas without padding the payload arena, so the conversion
/// returned an unrelated object (and its geometry) for every mesh.
#[test]
fn mesh_handle_object_handle_index_invariant() {
    // Three meshes with distinct POSITION counts, parented under a group so
    // the object arena contains non-mesh objects before the mesh objects.
    let mut bin = Vec::new();
    let mut accessors = Vec::new();
    let mut buffer_views = Vec::new();
    let mut meshes = Vec::new();
    let mut offset = 0usize;
    for (index, count) in [3usize, 4, 5].into_iter().enumerate() {
        let mut positions = Vec::new();
        for vertex in 0..count {
            positions.push(vertex as f32);
            positions.push(index as f32);
            positions.push(0.0);
        }
        push_f32(&mut bin, &positions);
        let byte_length = count * 3 * 4;
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": offset, "byteLength": byte_length, "target": GLTF_ARRAY_BUFFER
        }));
        accessors.push(json!({
            "bufferView": index, "componentType": GLTF_FLOAT, "count": count, "type": "VEC3",
            "min": [0.0, index as f32, 0.0], "max": [count as f32 - 1.0, index as f32, 0.0]
        }));
        meshes.push(json!({
            "name": format!("Mesh{index}"),
            "primitives": [{ "attributes": { "POSITION": index }, "mode": 4 }]
        }));
        offset += byte_length;
    }
    let document_json = json!({
        "asset": { "version": "2.0", "generator": "three-loaders-gltf-stress" },
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "Root", "children": [1, 2, 3] },
            { "name": "MeshA", "mesh": 0 },
            { "name": "MeshB", "mesh": 1 },
            { "name": "MeshC", "mesh": 2 }
        ],
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len(), "uri": data_uri(&bin) }]
    });

    let document = parse_json(&document_json).expect("glTF should parse");
    let scene = &document.scenes[0];
    let mut mesh_handles = Vec::new();
    collect_meshes(scene, scene.root(), &mut mesh_handles);
    assert_eq!(mesh_handles.len(), 3);
    for (index, mesh_handle) in mesh_handles.into_iter().enumerate() {
        let object: ObjectHandle = mesh_handle.into();
        assert_eq!(
            scene.object(object).kind,
            ObjectKind::Mesh(mesh_handle),
            "mesh {index}: MeshHandle -> ObjectHandle must address the mesh object"
        );
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(scene.mesh(mesh_handle).geometry)
            .expect("geometry should resolve");
        assert_eq!(
            geometry
                .get_attribute("position")
                .expect("position attribute")
                .count(),
            [3u32, 4, 5][index],
            "mesh {index}: geometry must not be swapped"
        );
    }
}

// ---------------------------------------------------------------------------
// Malformed input — graceful Err, never a panic
// ---------------------------------------------------------------------------

/// Garbage / truncated / non-glTF bytes return `Err` instead of panicking.
#[test]
fn malformed_bytes_return_err_not_panic() {
    let mut truncated_glb = b"glTF".to_vec();
    truncated_glb.extend_from_slice(&2u32.to_le_bytes());
    truncated_glb.extend_from_slice(&12u32.to_le_bytes());

    let mut bad_chunk_glb = b"glTF".to_vec();
    bad_chunk_glb.extend_from_slice(&2u32.to_le_bytes());
    bad_chunk_glb.extend_from_slice(&20u32.to_le_bytes());
    bad_chunk_glb.extend_from_slice(&8u32.to_le_bytes());
    bad_chunk_glb.extend_from_slice(b"NOPE");

    let cases: [(&str, Vec<u8>); 7] = [
        ("empty", Vec::new()),
        ("random ascii", b"this is definitely not a gltf file".to_vec()),
        ("invalid json", br#"{ not valid json"#.to_vec()),
        ("json but not gltf", br#"{"hello":"world"}"#.to_vec()),
        ("truncated glb magic", b"glTF".to_vec()),
        ("glb header no chunks", truncated_glb),
        ("glb bad chunk type", bad_chunk_glb),
    ];

    for (name, bytes) in cases {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            GltfLoader::new().parse(&bytes).is_err()
        }));
        assert!(outcome.is_ok(), "{name}: parse panicked");
        assert!(outcome.unwrap(), "{name}: expected Err, got Ok");
    }
}
