//! # three-cuda
//!
//! Optional NVIDIA CUDA compute accelerator for `three-rs`, gated behind the
//! Cargo feature `cuda`.
//!
//! When `cuda` is enabled, compute kernels (batched skinning, morph-target
//! blending, 100k-instance transforms, BVH refit) run on the GPU and mutate
//! `wgpu` storage buffers **in place** through zero-copy Vulkan-CUDA external
//! memory sharing (`VK_KHR_external_memory_fd` + `cudarc`), targeting
//! `sm_89` (Ada Lovelace / RTX 40-series).
//!
//! Without the feature, every public API degrades to a pure-Rust CPU fallback
//! (parallelised with `rayon`) so the crate compiles and tests pass on any
//! machine — including CI runners without an NVIDIA GPU.
//!
//! ```
//! use three_cuda::{CudaBackend, ComputeError};
//!
//! // Feature-gated: on a `cuda` build this is `CudaBackend::Cuda`, otherwise
//! // `CudaBackend::Cpu`.
//! let backend = CudaBackend::detect();
//! assert!(matches!(backend, CudaBackend::Cpu | CudaBackend::Cuda));
//! ```

/// Crate version, mirrored from `CARGO_PKG_VERSION`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod backend;
pub mod interop;
pub mod kernels;
pub mod prelude;

#[cfg(feature = "cuda")]
pub mod arena;

pub use backend::*;
pub use interop::*;
pub use kernels::*;
#[cfg(feature = "cuda")]
pub use arena::*;

/// Errors produced by the CUDA accelerator.
#[derive(Debug, thiserror::Error)]
pub enum ComputeError {
    /// The `cuda` feature was not compiled in.
    #[error("CUDA backend unavailable: rebuild with --features cuda")]
    FeatureDisabled,
    /// No NVIDIA adapter / CUDA driver was found.
    #[error("no CUDA-capable device: {0}")]
    NoDevice(String),
    /// Vulkan-CUDA external memory interop failed.
    #[error("Vulkan-CUDA interop error: {0}")]
    Interop(String),
    /// A kernel launch or copy failed.
    #[error("kernel error: {0}")]
    Kernel(String),
    /// A buffer was not created with the external-memory usage flags.
    #[error("buffer is not external-memory capable")]
    NotExternalMemory,
    /// The CUDA device does not support `sm_89`.
    #[error("device does not support sm_89 (Ada Lovelace)")]
    UnsupportedArch,
}

/// The result type used by every public CUDA API.
pub type ComputeResult<T> = Result<T, ComputeError>;
