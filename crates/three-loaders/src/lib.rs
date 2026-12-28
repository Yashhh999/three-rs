//! # three-loaders
//!
//! Asset loaders ported from `examples/jsm/loaders/*`.
//!
//! | Loader | Upstream | Notes |
//! | --- | --- | --- |
//! | `GltfLoader` | `GLTFLoader.js` | `gltf` crate; Draco / Meshopt / KTX2 hooks |
//! | `ObjLoader` | `OBJLoader.js` | hand-written, `v`/`vt`/`vn`/`f`/`g`/`o`/`usemtl` |
//! | `FbxLoader` | `FBXLoader.js` | binary FBX 7.1+ + ASCII |
//! | `StlLoader` | `STLLoader.js` | ASCII + binary |
//! | `PlyLoader` | `PLYLoader.js` | ASCII + binary little/big endian |
//! | `HdrLoader` | `HDRLoader.js` | Radiance RGBE |
//! | `ExrLoader` | `EXRLoader.js` | `exr` crate, half/float scanlines |
//! | `TextureLoader` | `TextureLoader.js` | image decoders |
//!
//! All loaders are asynchronous where the upstream is asynchronous and return
//! `Result<T, LoaderError>`; the loaded data is plain `three-rs` handles and
//! `Pod` buffers, ready for `queue.write_buffer`.

/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod cache;
pub mod exr_loader;
pub mod fbx_loader;
pub mod file_loader;
pub mod gltf_loader;
pub mod hdr_loader;
pub mod image_loader;
pub mod loader;
pub mod obj_loader;
pub mod ply_loader;
pub mod prelude;
pub mod stl_loader;
pub mod texture_loader;

#[allow(unused_imports)]
pub use cache::*;
#[allow(unused_imports)]
pub use exr_loader::*;
#[allow(unused_imports)]
pub use fbx_loader::*;
#[allow(unused_imports)]
pub use file_loader::*;
#[allow(unused_imports)]
pub use gltf_loader::*;
#[allow(unused_imports)]
pub use hdr_loader::*;
#[allow(unused_imports)]
pub use image_loader::*;
#[allow(unused_imports)]
pub use loader::*;
#[allow(unused_imports)]
pub use obj_loader::*;
#[allow(unused_imports)]
pub use ply_loader::*;
#[allow(unused_imports)]
pub use stl_loader::*;
#[allow(unused_imports)]
pub use texture_loader::*;
