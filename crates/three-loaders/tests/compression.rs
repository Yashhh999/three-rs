//! glTF compression tests: `EXT_meshopt_compression` /
//! `KHR_meshopt_compression` (built-in `meshopt` feature) and
//! `KHR_draco_mesh_compression` (`draco` feature / actionable error).
//!
//! Every document is tiny and self-contained (embedded base64 buffers), so the
//! suite runs offline and deterministically. Meshopt fixtures are encoded
//! in-test with the `meshoptimizer` encoder; the Draco fixture is a
//! pre-encoded 4-vertex / 2-triangle bitstream ([`DRACO_TRIANGLE_DRC`]).

use three_core::{ObjectHandle, ObjectKind, Scene};
use three_geometries::{Attribute, BufferGeometry};
use three_loaders::gltf_loader::{GltfDocument, GltfLoader};
use three_loaders::LoaderError;
use serde_json::{Value, json};

/// glTF `componentType` for 32-bit floats.
const GLTF_FLOAT: u32 = 5126;
/// glTF `componentType` for 16-bit unsigned integers.
const GLTF_USHORT: u32 = 5123;

/// A 4-vertex / 2-triangle quad (two triangles sharing the diagonal).
const POSITIONS: [f32; 12] = [
    0.0, 0.0, 0.0, //
    1.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, //
    1.0, 1.0, 0.0, //
];
/// The quad's triangle list, matching [`POSITIONS`].
const INDICES: [u16; 6] = [0, 1, 2, 2, 1, 3];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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

/// A `data:application/octet-stream;base64,...` URI for `bin`.
fn data_uri(bin: &[u8]) -> String {
    format!(
        "data:application/octet-stream;base64,{}",
        base64_encode(bin)
    )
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

/// The geometry of the single mesh in the default scene.
fn scene_geometry(document: &GltfDocument) -> &BufferGeometry {
    let scene = &document.scenes[0];
    let mut meshes = Vec::new();
    collect_meshes(scene, scene.root(), &mut meshes);
    assert_eq!(meshes.len(), 1);
    scene
        .world
        .geometry::<BufferGeometry>(scene.mesh(meshes[0]).geometry)
        .expect("geometry should resolve")
}

/// Asserts the geometry is the [`POSITIONS`] / [`INDICES`] quad.
fn assert_quad_geometry(document: &GltfDocument) {
    let geometry = scene_geometry(document);
    let position = geometry
        .get_attribute("position")
        .expect("position attribute");
    assert_eq!(position.count(), 4);
    assert_eq!(position.item_size(), 3);
    for (vertex, expected) in POSITIONS.chunks_exact(3).enumerate() {
        for (component, &value) in expected.iter().enumerate() {
            assert!(
                (position.get_component(vertex as u32, component as u32) - value).abs() < 1e-6,
                "vertex {vertex} component {component}"
            );
        }
    }
    let index = geometry.index().expect("index");
    assert_eq!(
        index.to_vec(),
        INDICES.iter().map(|&value| u32::from(value)).collect::<Vec<_>>()
    );
}

/// Builds a glTF document whose POSITION and index buffer views are
/// Meshopt-compressed with `extension` (`EXT_meshopt_compression` or
/// `KHR_meshopt_compression`).
fn meshopt_document(extension: &str) -> Value {
    let vertex_count = POSITIONS.len() / 3;
    let vertex_stride = 12usize;
    let positions_bytes: Vec<u8> = POSITIONS
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    let vertex_bound =
        meshoptimizer::encode_vertex_buffer_bound(vertex_count, vertex_stride).unwrap();
    let mut vertex_buffer = vec![0u8; vertex_bound];
    let vertex_size = meshoptimizer::encode_vertex_buffer(
        &mut vertex_buffer,
        vertex_bound,
        &positions_bytes,
        vertex_count,
        vertex_stride,
    )
    .unwrap();
    vertex_buffer.truncate(vertex_size);

    let index_count = INDICES.len();
    let index_bound =
        meshoptimizer::encode_index_buffer_bound(index_count, vertex_count).unwrap();
    let mut index_buffer = vec![0u8; index_bound];
    let index_size = meshoptimizer::encode_index_buffer::<u16>(
        &mut index_buffer,
        index_bound,
        &INDICES,
        index_count,
    )
    .unwrap();
    index_buffer.truncate(index_size);

    let mut bin = Vec::new();
    bin.extend_from_slice(&vertex_buffer);
    let index_offset = bin.len();
    bin.extend_from_slice(&index_buffer);

    json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": [extension],
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0 },
            "indices": 1,
            "mode": 4
        }] }],
        "accessors": [
            { "bufferView": 0, "componentType": GLTF_FLOAT, "count": vertex_count, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": GLTF_USHORT, "count": index_count, "type": "SCALAR" }
        ],
        "bufferViews": [
            {
                "buffer": 0, "byteLength": positions_bytes.len(),
                "extensions": {
                    (extension): {
                        "buffer": 0, "byteOffset": 0, "byteLength": vertex_buffer.len(),
                        "count": vertex_count, "byteStride": vertex_stride,
                        "mode": "ATTRIBUTES", "filter": "NONE"
                    }
                }
            },
            {
                "buffer": 0, "byteLength": index_count * 2,
                "extensions": {
                    (extension): {
                        "buffer": 0, "byteOffset": index_offset, "byteLength": index_buffer.len(),
                        "count": index_count, "byteStride": 2,
                        "mode": "TRIANGLES", "filter": "NONE"
                    }
                }
            }
        ],
        "buffers": [{ "byteLength": bin.len(), "uri": data_uri(&bin) }]
    })
}

/// The Draco bitstream fixture: a 4-vertex / 2-triangle quad with Float32
/// POSITION, encoded by `draco-core` 2.8.0 with default options (no
/// quantization). Faces are `[0, 1, 2]` and `[2, 1, 3]`.
///
/// Draco's connectivity encoder assigns point IDs in traversal order, so the
/// decoded vertex order differs from the source; the tests below compare the
/// mesh order-independently.
const DRACO_TRIANGLE_DRC: &[u8] = &[
    0x44, 0x52, 0x41, 0x43, 0x4f, 0x02, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x04, 0x02, 0x00, 0x02,
    0x00, 0x00, 0x01, 0x1f, 0xff, 0x01, 0x11, 0x01, 0xff, 0x00, 0x00, 0x01, 0x00, 0x09, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00,
    0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// A vertex as an orderable key (the fixture values are exactly representable,
/// so bit patterns compare equal iff the floats do).
#[cfg(feature = "draco")]
type VertexKey = (u32, u32, u32);

/// The orderable key of a `[f32; 3]` vertex.
#[cfg(feature = "draco")]
fn vertex_key(vertex: [f32; 3]) -> VertexKey {
    (vertex[0].to_bits(), vertex[1].to_bits(), vertex[2].to_bits())
}

/// The canonical form of a triangle mesh: sorted vertices and sorted
/// triangles (each a sorted triple of vertices), independent of the point
/// order Draco chose.
#[cfg(feature = "draco")]
fn canonical_mesh(
    geometry: &BufferGeometry,
) -> (Vec<VertexKey>, Vec<(VertexKey, VertexKey, VertexKey)>) {
    let position = geometry
        .get_attribute("position")
        .expect("position attribute");
    let vertices: Vec<VertexKey> = (0..position.count())
        .map(|vertex| {
            vertex_key([
                position.get_component(vertex, 0),
                position.get_component(vertex, 1),
                position.get_component(vertex, 2),
            ])
        })
        .collect();
    let index = geometry.index().expect("index");
    let mut triangles: Vec<(VertexKey, VertexKey, VertexKey)> = index
        .to_vec()
        .chunks_exact(3)
        .map(|triangle| {
            let mut keys = [
                vertices[triangle[0] as usize],
                vertices[triangle[1] as usize],
                vertices[triangle[2] as usize],
            ];
            keys.sort();
            (keys[0], keys[1], keys[2])
        })
        .collect();
    triangles.sort();
    let mut sorted_vertices = vertices;
    sorted_vertices.sort();
    (sorted_vertices, triangles)
}

/// The source quad's canonical form.
#[cfg(feature = "draco")]
fn canonical_quad() -> (Vec<VertexKey>, Vec<(VertexKey, VertexKey, VertexKey)>) {
    let vertices: Vec<VertexKey> = POSITIONS
        .chunks_exact(3)
        .map(|vertex| vertex_key([vertex[0], vertex[1], vertex[2]]))
        .collect();
    let mut triangles: Vec<(VertexKey, VertexKey, VertexKey)> = INDICES
        .chunks_exact(3)
        .map(|triangle| {
            let mut keys = [
                vertices[triangle[0] as usize],
                vertices[triangle[1] as usize],
                vertices[triangle[2] as usize],
            ];
            keys.sort();
            (keys[0], keys[1], keys[2])
        })
        .collect();
    triangles.sort();
    let mut sorted_vertices = vertices;
    sorted_vertices.sort();
    (sorted_vertices, triangles)
}

/// Builds a glTF document with a `KHR_draco_mesh_compression` primitive.
///
/// The placeholder accessors carry no `bufferView`, matching the extension
/// spec: the geometry lives in the Draco bitstream.
fn draco_document(drc: &[u8]) -> Value {
    json!({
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
            "componentType": GLTF_FLOAT, "count": 4, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
        }],
        "bufferViews": [{ "buffer": 0, "byteLength": drc.len() }],
        "buffers": [{ "byteLength": drc.len(), "uri": data_uri(drc) }]
    })
}

// ---------------------------------------------------------------------------
// Meshopt
// ---------------------------------------------------------------------------

/// `EXT_meshopt_compression` buffer views decode automatically with the
/// built-in decoder (no setter call).
#[cfg(feature = "meshopt")]
#[test]
fn meshopt_ext_decodes_automatically() {
    let document = GltfLoader::new()
        .parse(
            &serde_json::to_vec(&meshopt_document("EXT_meshopt_compression")).unwrap(),
        )
        .expect("meshopt glTF should parse");
    assert_quad_geometry(&document);
}

/// `KHR_meshopt_compression` is the same extension under its Khronos name.
#[cfg(feature = "meshopt")]
#[test]
fn meshopt_khr_decodes_automatically() {
    let document = GltfLoader::new()
        .parse(
            &serde_json::to_vec(&meshopt_document("KHR_meshopt_compression")).unwrap(),
        )
        .expect("meshopt glTF should parse");
    assert_quad_geometry(&document);
}

/// A registered decoder overrides the built-in one.
#[cfg(feature = "meshopt")]
#[test]
fn meshopt_custom_decoder_overrides() {
    let bytes =
        serde_json::to_vec(&meshopt_document("EXT_meshopt_compression")).unwrap();
    let mut loader = GltfLoader::new();
    let _ = loader.set_meshopt_decoder(Some(
        three_loaders::gltf_loader::MeshoptDecoder::new().with_decode_fn(
            |count, stride, _source, _mode, _filter| Ok(vec![0u8; count * stride]),
        ),
    ));
    let document = loader.parse(&bytes).expect("meshopt glTF should parse");
    let geometry = scene_geometry(&document);
    let position = geometry
        .get_attribute("position")
        .expect("position attribute");
    assert!(position.as_bytes().iter().all(|&byte| byte == 0));
}

/// Removing the decoder reports the unsupported extension instead of failing
/// silently (the default when the `meshopt` feature is off).
#[test]
fn meshopt_opt_out_requires_decoder() {
    let bytes =
        serde_json::to_vec(&meshopt_document("EXT_meshopt_compression")).unwrap();
    let mut loader = GltfLoader::new();
    let _ = loader.set_meshopt_decoder(None);
    let error = loader.parse(&bytes).unwrap_err();
    assert!(matches!(error, LoaderError::UnsupportedFeature(_)));
}

/// The `OCTAHEDRAL` filter path: normals encoded with
/// `encode_filter_oct` + `encode_vertex_buffer` decode back to the original
/// unit vectors through the public [`three_loaders::gltf_loader::MeshoptDecoder`]
/// hook (the same `decode(count, stride, source, mode, filter)` call the
/// loader makes from `buffer_view_data`).
#[cfg(feature = "meshopt")]
#[test]
fn meshopt_octahedral_filter_decodes() {
    let normals: [f32; 16] = [
        0.0, 0.0, 1.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
    ];
    let count = 4usize;
    let stride = 4usize;

    let mut encoded = vec![0u8; count * stride];
    meshoptimizer::encode_filter_oct(&mut encoded, count, stride, 8, &normals).unwrap();
    let bound = meshoptimizer::encode_vertex_buffer_bound(count, stride).unwrap();
    let mut compressed = vec![0u8; bound];
    let size = meshoptimizer::encode_vertex_buffer(
        &mut compressed,
        bound,
        &encoded,
        count,
        stride,
    )
    .unwrap();
    compressed.truncate(size);

    let decoder = three_loaders::gltf_loader::MeshoptDecoder::new();
    let decoded = decoder
        .decode(count, stride, &compressed, "ATTRIBUTES", "OCTAHEDRAL")
        .expect("octahedral decode");
    assert_eq!(decoded.len(), count * stride);

    // The filter output is snorm8: each byte is the component scaled by 127.
    for (vertex, expected) in normals.chunks_exact(4).enumerate() {
        for (component, &value) in expected.iter().enumerate() {
            let byte = decoded[vertex * stride + component] as i8;
            let actual = f32::from(byte) / 127.0;
            assert!(
                (actual - value).abs() < 1e-2,
                "vertex {vertex} component {component}: {actual} != {value}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Draco
// ---------------------------------------------------------------------------

/// A Draco-compressed primitive without a decoder returns an actionable
/// `UnsupportedFeature` error naming the setter.
#[test]
fn draco_without_decoder_returns_actionable_error() {
    let bytes = serde_json::to_vec(&draco_document(DRACO_TRIANGLE_DRC)).unwrap();
    let mut loader = GltfLoader::new();
    let _ = loader.set_draco_decoder(None);
    let error = loader.parse(&bytes).unwrap_err();
    match error {
        LoaderError::UnsupportedFeature(message) => {
            assert!(
                message.contains("KHR_draco_mesh_compression"),
                "{message}"
            );
            assert!(message.contains("set_draco_decoder"), "{message}");
        }
        other => panic!("expected UnsupportedFeature, got {other:?}"),
    }
}

/// A registered Draco decoder receives the raw bitstream and the extension's
/// attribute map.
#[test]
fn draco_custom_decoder_hook() {
    let bytes = serde_json::to_vec(&draco_document(DRACO_TRIANGLE_DRC)).unwrap();
    let mut loader = GltfLoader::new();
    let _ = loader.set_draco_decoder(Some(
        three_loaders::gltf_loader::DracoDecoder::new().with_decode_fn(
            |data, attributes| {
                assert_eq!(data, DRACO_TRIANGLE_DRC);
                assert_eq!(attributes.get("POSITION"), Some(&0usize));
                let mut geometry = BufferGeometry::new();
                geometry.set_attribute(
                    "position",
                    Attribute::F32(three_geometries::BufferAttribute::new(
                        vec![0.0; 12],
                        3,
                    )),
                );
                Ok(geometry)
            },
        ),
    ));
    let document = loader.parse(&bytes).expect("draco glTF should parse");
    assert_eq!(document.scenes.len(), 1);
}

/// The built-in `draco-core` decoder decodes a compressed primitive
/// automatically (no setter call). Draco reorders points, so the mesh is
/// compared order-independently against the source quad.
#[cfg(feature = "draco")]
#[test]
fn draco_decodes_with_builtin_decoder() {
    let document = GltfLoader::new()
        .parse(&serde_json::to_vec(&draco_document(DRACO_TRIANGLE_DRC)).unwrap())
        .expect("draco glTF should parse");
    let geometry = scene_geometry(&document);
    assert_eq!(canonical_mesh(geometry), canonical_quad());
}
