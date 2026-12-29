//! # three-loaders prelude
//!
//! The ergonomic entry point for the [`three-loaders`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_loaders::prelude::*;`
//! instead of importing from each module individually. The re-exports are
//! glob-based so that new public items added to a module automatically appear
//! in the prelude without this file needing to be touched.
//!
//! ```rust
//! use three_loaders::prelude::*;
//!
//! let loader = FileLoader::new();
//! assert_eq!(loader.response_type, ResponseType::Text);
//!
//! assert_eq!(LoaderUtils::extract_url_base("textures/a.png"), "textures/");
//! assert_eq!(LoaderUtils::resolve_url("a.png", "textures/"), "textures/a.png");
//!
//! let mut cache = Cache::new();
//! cache.set_enabled(true);
//! cache.add("file:a.bin", vec![1, 2, 3]);
//! assert_eq!(cache.get("file:a.bin"), Some(&[1, 2, 3][..]));
//! ```
//!
//! ## Modules re-exported
//!
//! * [`cache`] — [`Cache`], the process-wide cache singleton and its
//!   free-function API.
//! * [`file_loader`] — [`FileLoader`], [`LoaderConfig`], [`RequestPriority`],
//!   [`HttpCacheMode`], [`ResponseType`].
//! * [`image_loader`] — [`ImageLoader`].
//! * [`texture_loader`] — [`TextureLoader`].
//! * [`loader`] — the [`Loader`] trait, [`LoaderError`], [`LoaderUtils`],
//!   [`Result`], [`base64_decode`], [`percent_decode`], [`read_file`],
//!   [`resolve_path`].
//! * [`obj_loader`], [`stl_loader`], [`ply_loader`], [`fbx_loader`],
//!   [`hdr_loader`], [`exr_loader`], [`gltf_loader`] — the format-specific
//!   loaders.
//!
//! # Image conversion
//!
//! The [`three-materials`] crate is the canonical home of the texture model:
//! [`ImageLoader`] decodes into [`three_materials::Image`] (a
//! [`image::DynamicImage`]) and [`TextureLoader`] wraps it in a
//! [`three_materials::Texture`]. The conversion helpers live in
//! `three_materials::prelude` (`texture_from_image`, `generate_mipmaps`, ...).
//!
//! [`three-materials`]: https://docs.rs/three-materials
//! [`image::DynamicImage`]: https://docs.rs/image/latest/image/enum.DynamicImage.html
// NOTE: `prelude` itself is intentionally NOT re-exported (that would be a
// self-referential glob). Every other public module is.
#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]
// A glob re-export of a module that currently exposes no public items (e.g. a
// loader module that has not landed yet) is an `unused_imports` warning. The
// prelude is *defined* as a glob re-export of every module, so silence it.
#![allow(
    unused_imports,
    reason = "glob re-exports of modules that may currently be empty"
)]
// Defensive: the prelude mirrors the crate root's glob structure. If two
// modules ever re-export the same name (e.g. `LoaderError` was briefly defined
// in both `file_loader.rs` and `loader.rs` before the orchestrator
// centralized it), the prelude must not add a warning on top of the crate
// root's.
#![allow(
    ambiguous_glob_reexports,
    reason = "the prelude mirrors lib.rs's glob structure; keep it warning-free if a duplicate name ever reappears"
)]

pub use crate::cache::*;
#[cfg(feature = "exr")]
pub use crate::exr_loader::*;
#[cfg(feature = "fbx")]
pub use crate::fbx_loader::*;
pub use crate::file_loader::*;
pub use crate::gltf_loader::*;
#[cfg(feature = "hdr")]
pub use crate::hdr_loader::*;
pub use crate::image_loader::*;
pub use crate::loader::*;
#[cfg(feature = "obj")]
pub use crate::obj_loader::*;
#[cfg(feature = "ply")]
pub use crate::ply_loader::*;
#[cfg(feature = "stl")]
pub use crate::stl_loader::*;
pub use crate::texture_loader::*;
