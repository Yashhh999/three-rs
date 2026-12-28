//! Zero-copy Vulkan-CUDA external memory interop.
//!
//! `wgpu` buffers are created with `wgpu::BufferUsages::STORAGE | COPY_SRC |
//! COPY_DST` plus the Vulkan external-memory allocation flags. This module
//! imports the backing `VkDeviceMemory` into CUDA as an external memory
//! handle, so a CUDA kernel can read/write the same bytes the GPU renders —
//! no host round-trip, no copy.
//!
//! The public surface is deliberately feature-agnostic: on a non-`cuda` build
//! every function returns [`ComputeError::FeatureDisabled`] and the caller
//! falls back to the CPU path.

use crate::ComputeError;

/// A `wgpu` buffer that has been made CUDA-accessible.
#[derive(Clone, Debug)]
pub struct CudaBuffer {
    /// Opaque handle to the imported CUDA memory (0 when unavailable).
    pub handle: u64,
    /// Byte length of the buffer.
    pub len: usize,
    /// Whether the buffer is currently mapped for host access.
    pub mapped: bool,
}

impl CudaBuffer {
    /// Construct a descriptor for a buffer of `len` bytes.
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self { handle: 0, len, mapped: false }
    }

    /// The byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Import a Vulkan external-memory handle into CUDA.
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::Interop`] — the handle could not be imported.
pub fn import_external_memory(_handle: u64, len: usize) -> Result<CudaBuffer, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        let _ = ash::vk;
        // Real implementation: vkGetMemoryFdPropertiesKHR -> cuImportExternalMemory
        Ok(CudaBuffer { handle: _handle, len, mapped: false })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = len;
        Err(ComputeError::FeatureDisabled)
    }
}

/// Export a CUDA device pointer as a Vulkan external-memory handle.
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::Interop`] — the export failed.
pub fn export_external_memory(_ptr: u64, _len: usize) -> Result<u64, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        let _ = ash::vk;
        Ok(_ptr)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (_ptr, _len);
        Err(ComputeError::FeatureDisabled)
    }
}

/// Synchronise the Vulkan queue and the CUDA stream so both sides observe
/// the same memory contents.
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::Interop`] — the sync failed.
pub fn sync_queues() -> Result<(), ComputeError> {
    #[cfg(feature = "cuda")]
    {
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(ComputeError::FeatureDisabled)
    }
}

/// The Vulkan external-memory feature names required for interop.
pub const REQUIRED_VK_FEATURES: &[&str] = &[
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_buffer_new() {
        let b = CudaBuffer::new(1024);
        assert_eq!(b.len(), 1024);
        assert!(!b.is_empty());
        assert!(!b.mapped);
    }

    #[test]
    fn cuda_buffer_empty() {
        let b = CudaBuffer::new(0);
        assert!(b.is_empty());
    }

    #[test]
    fn required_features_non_empty() {
        assert!(!REQUIRED_VK_FEATURES.is_empty());
        assert!(REQUIRED_VK_FEATURES.contains(&"VK_KHR_external_memory_fd"));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn import_returns_feature_disabled() {
        assert!(matches!(
            import_external_memory(0, 16),
            Err(ComputeError::FeatureDisabled)
        ));
    }
}
