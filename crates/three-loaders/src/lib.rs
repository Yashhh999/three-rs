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
#[cfg(feature = "exr")]
pub mod exr_loader;
#[cfg(feature = "fbx")]
pub mod fbx_loader;
pub mod file_loader;
pub mod gltf_loader;
#[cfg(feature = "hdr")]
pub mod hdr_loader;
pub mod image_loader;
pub mod loader;
#[cfg(feature = "obj")]
pub mod obj_loader;
#[cfg(feature = "ply")]
pub mod ply_loader;
pub mod prelude;
#[cfg(feature = "stl")]
pub mod stl_loader;
pub mod texture_loader;

#[allow(unused_imports)]
pub use cache::*;
#[cfg(feature = "exr")]
#[allow(unused_imports)]
pub use exr_loader::*;
#[cfg(feature = "fbx")]
#[allow(unused_imports)]
pub use fbx_loader::*;
#[allow(unused_imports)]
pub use file_loader::*;
#[allow(unused_imports)]
pub use gltf_loader::*;
#[cfg(feature = "hdr")]
#[allow(unused_imports)]
pub use hdr_loader::*;
#[allow(unused_imports)]
pub use image_loader::*;
#[allow(unused_imports)]
pub use loader::*;
#[cfg(feature = "obj")]
#[allow(unused_imports)]
pub use obj_loader::*;
#[cfg(feature = "ply")]
#[allow(unused_imports)]
pub use ply_loader::*;
#[cfg(feature = "stl")]
#[allow(unused_imports)]
pub use stl_loader::*;
#[allow(unused_imports)]
pub use texture_loader::*;
