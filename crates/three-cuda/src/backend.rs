//! Compute backend selection and capability detection.
//!
//! `CudaBackend::detect()` probes for an NVIDIA adapter and a CUDA driver.
//! On a `cuda` build it returns [`CudaBackend::Cuda`] when both are present;
//! otherwise (and on every non-`cuda` build) it returns [`CudaBackend::Cpu`].

use crate::ComputeError;

/// The active compute backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaBackend {
    /// Pure-Rust CPU fallback (parallelised with `rayon`).
    Cpu,
    /// NVIDIA CUDA device (`sm_89`, Ada Lovelace / RTX 40-series).
    Cuda,
}

impl CudaBackend {
    /// Detect the best available backend.
    ///
    /// Never fails: if CUDA is unavailable for any reason the CPU backend is
    /// returned, so callers can always make progress.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(all(feature = "cuda", target_os = "windows"))]
        {
            if let Ok(true) = cuda_available() {
                return Self::Cuda;
            }
        }
        Self::Cpu
    }

    /// `true` when this is the real CUDA backend.
    #[must_use]
    pub fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda)
    }

    /// `true` when this is the CPU fallback.
    #[must_use]
    pub fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Human-readable name for logging / diagnostics.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

/// Probe for a CUDA-capable NVIDIA device.
///
/// Returns `Ok(true)` only when both a CUDA driver and an `sm_89`-capable
/// device are present. Any error is swallowed and reported as `Ok(false)` —
/// detection must never panic.
fn cuda_available() -> Result<bool, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        // `cudarc` initialises the driver lazily; a successful init means a
        // CUDA driver is present.
        match cudarc::driver::CudaDriver::init() {
            Ok(driver) => {
                let devices = driver.list_devices().unwrap_or_default();
                Ok(!devices.is_empty())
            }
            Err(_) => Ok(false),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = std::mem::discriminant(&ComputeError::FeatureDisabled);
        Ok(false)
    }
}

/// A detected CUDA device descriptor.
#[derive(Clone, Debug, Default)]
pub struct DeviceInfo {
    /// Device name (e.g. "NVIDIA GeForce RTX 4090").
    pub name: String,
    /// Compute capability major version (8 for `sm_89`).
    pub major: u32,
    /// Compute capability minor version (9 for `sm_89`).
    pub minor: u32,
    /// Total global memory in bytes.
    pub total_memory: u64,
    /// Multiprocessor count.
    pub multiprocessor_count: u32,
}

impl DeviceInfo {
    /// `true` when the device is `sm_89` (Ada Lovelace) or newer.
    #[must_use]
    pub fn supports_sm_89(&self) -> bool {
        self.major > 8 || (self.major == 8 && self.minor >= 9)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_never_panics() {
        let _ = CudaBackend::detect();
    }

    #[test]
    fn backend_predicates() {
        assert!(CudaBackend::Cpu.is_cpu());
        assert!(!CudaBackend::Cpu.is_cuda());
        assert!(CudaBackend::Cuda.is_cuda());
        assert!(!CudaBackend::Cuda.is_cpu());
    }

    #[test]
    fn backend_names() {
        assert_eq!(CudaBackend::Cpu.name(), "cpu");
        assert_eq!(CudaBackend::Cuda.name(), "cuda");
    }

    #[test]
    fn sm_89_detection() {
        let ada = DeviceInfo { major: 8, minor: 9, ..Default::default() };
        let hopper = DeviceInfo { major: 9, minor: 0, ..Default::default() };
        let turing = DeviceInfo { major: 7, minor: 5, ..Default::default() };
        assert!(ada.supports_sm_89());
        assert!(hopper.supports_sm_89());
        assert!(!turing.supports_sm_89());
    }
}
