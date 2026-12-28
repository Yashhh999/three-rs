//! Compute backend selection and capability detection.
//!
//! [`CudaBackend::detect()`] probes for an NVIDIA adapter and a CUDA driver.
//! On a `cuda` build it returns [`CudaBackend::Cuda`] when both are present;
//! otherwise (and on every non-`cuda` build) it returns [`CudaBackend::Cpu`].
//!
//! [`BackendContext`] bundles the detected device, its static capabilities and
//! (on a `cuda` build) an owned [`cudarc::driver::CudaContext`] + default
//! stream so callers can launch kernels without re-probing the device.

#[cfg(feature = "cuda")]
use crate::ComputeError;
use crate::ComputeResult;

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
        #[cfg(feature = "cuda")]
        {
            if cuda_available() {
                return Self::Cuda;
            }
        }
        Self::Cpu
    }

    /// `true` when this is the real CUDA backend.
    #[must_use]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda)
    }

    /// `true` when this is the CPU fallback.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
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
/// Returns `true` only when the CUDA driver initialises and reports at least
/// one device. Any error is swallowed and reported as `false` — detection must
/// never panic.
#[cfg(feature = "cuda")]
fn cuda_available() -> bool {
    cudarc::driver::CudaContext::device_count().is_ok_and(|count| count > 0)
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

    /// The compute capability as a `(major, minor)` pair.
    #[must_use]
    pub const fn compute_capability(&self) -> (u32, u32) {
        (self.major, self.minor)
    }

    /// `true` when the device is a disambiguated (non-default) descriptor.
    ///
    /// A default-constructed [`DeviceInfo`] has no name and no memory; this is
    /// the CPU-fallback placeholder.
    #[must_use]
    pub fn is_placeholder(&self) -> bool {
        self.name.is_empty() && self.total_memory == 0 && self.multiprocessor_count == 0
    }

    /// Probe a CUDA device by ordinal.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — the ordinal does not exist or the CUDA
    ///   driver is not installed.
    #[cfg(feature = "cuda")]
    pub fn probe(ordinal: usize) -> ComputeResult<Self> {
        let cuda = cudarc::driver::CudaContext::new(ordinal)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device {ordinal}: {err}")))?;
        Self::from_cuda_context(&cuda)
    }

    /// Build a [`DeviceInfo`] from an initialised CUDA context.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — a device-property query failed.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_context(ctx: &cudarc::driver::CudaContext) -> ComputeResult<Self> {
        let name = ctx
            .name()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device name: {err}")))?;
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA compute capability: {err}")))?;
        let total_memory = ctx
            .total_mem()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA total memory: {err}")))?;
        let multiprocessor_count = ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .map_err(|err| ComputeError::NoDevice(format!("CUDA SM count: {err}")))?;
        Ok(Self {
            name,
            major: major.max(0) as u32,
            minor: minor.max(0) as u32,
            total_memory: total_memory as u64,
            multiprocessor_count: multiprocessor_count.max(0) as u32,
        })
    }
}

/// Static and dynamic capabilities of a CUDA device.
///
/// All fields are plain data so the struct can be constructed, compared and
/// unit-tested without a GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaCapabilities {
    /// Compute capability `(major, minor)`.
    pub compute_capability: (u32, u32),
    /// Maximum threads per block.
    pub max_threads_per_block: u32,
    /// Maximum threads per multiprocessor.
    pub max_threads_per_multiprocessor: u32,
    /// Multiprocessor count.
    pub multiprocessor_count: u32,
    /// Maximum shared memory per block, in bytes.
    pub max_shared_memory_per_block: u64,
    /// Total global memory, in bytes.
    pub total_memory: u64,
    /// Currently free global memory, in bytes.
    pub free_memory: u64,
    /// Whether multiple kernels can run concurrently.
    pub concurrent_kernels: bool,
    /// Whether unified virtual addressing is supported.
    pub unified_addressing: bool,
    /// Whether CUDA IPC handles are supported (compute capability >= 2.0).
    pub ipc_supported: bool,
    /// Whether Vulkan-CUDA external-memory interop is supported (>= 6.0).
    pub external_memory_supported: bool,
    /// Whether the device is `sm_89` (Ada Lovelace) or newer.
    pub sm_89: bool,
}

impl CudaCapabilities {
    /// `true` when the device is `sm_89` (Ada Lovelace) or newer.
    #[must_use]
    pub const fn is_sm_89_or_newer(&self) -> bool {
        self.sm_89
    }

    /// The maximum number of threads a single grid can spawn.
    #[must_use]
    pub const fn max_grid_threads(&self) -> u64 {
        self.max_threads_per_multiprocessor as u64 * self.multiprocessor_count as u64
    }

    /// A sensible default block size for element-wise kernels.
    #[must_use]
    pub fn recommended_block_size(&self) -> u32 {
        let block = if self.max_threads_per_block == 0 {
            1
        } else {
            self.max_threads_per_block.min(256)
        };
        block.max(1)
    }

    /// The grid size needed to cover `elems` elements with the recommended
    /// block size.
    #[must_use]
    pub fn recommended_grid_size(&self, elems: u64) -> u64 {
        let block = self.recommended_block_size() as u64;
        if block == 0 || elems == 0 {
            return 0;
        }
        (elems + block - 1) / block
    }

    /// `true` when the device can launch kernels at all.
    #[must_use]
    pub const fn can_run_kernels(&self) -> bool {
        self.max_threads_per_block > 0 && self.multiprocessor_count > 0
    }

    /// `true` when zero-copy Vulkan-CUDA interop is usable on this device.
    #[must_use]
    pub const fn supports_zero_copy_interop(&self) -> bool {
        self.external_memory_supported && self.sm_89
    }

    /// Probe the capabilities of an initialised CUDA context.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — a device-property query failed.
    #[cfg(feature = "cuda")]
    pub fn probe(ctx: &cudarc::driver::CudaContext, device: &DeviceInfo) -> ComputeResult<Self> {
        use cudarc::driver::sys::CUdevice_attribute;
        let max_threads_per_block = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA max threads/block: {err}")))?;
        let max_threads_per_multiprocessor = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA max threads/SM: {err}")))?;
        let max_shared_memory_per_block = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .map_err(|err| {
                ComputeError::NoDevice(format!("CUDA max shared memory/block: {err}"))
            })?;
        let concurrent_kernels = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA concurrent kernels: {err}")))?;
        let unified_addressing = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA UVA: {err}")))?;
        let (free_memory, total_memory) = ctx
            .mem_get_info()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA memory info: {err}")))?;
        Ok(Self {
            compute_capability: device.compute_capability(),
            max_threads_per_block: max_threads_per_block.max(0) as u32,
            max_threads_per_multiprocessor: max_threads_per_multiprocessor.max(0) as u32,
            multiprocessor_count: device.multiprocessor_count,
            max_shared_memory_per_block: max_shared_memory_per_block.max(0) as u64,
            total_memory: total_memory as u64,
            free_memory: free_memory as u64,
            concurrent_kernels: concurrent_kernels > 0,
            unified_addressing: unified_addressing > 0,
            ipc_supported: device.major >= 2,
            external_memory_supported: device.major >= 6,
            sm_89: device.supports_sm_89(),
        })
    }
}

/// An owned compute backend: device info, capabilities and (on a `cuda` build)
/// a live CUDA context + stream.
///
/// Use [`BackendContext::detect`] for a never-failing probe that falls back to
/// the CPU backend, or [`BackendContext::new`] to require a real CUDA device.
pub struct BackendContext {
    #[cfg(feature = "cuda")]
    cuda: Option<std::sync::Arc<cudarc::driver::CudaContext>>,
    #[cfg(feature = "cuda")]
    stream: Option<std::sync::Arc<cudarc::driver::CudaStream>>,
    backend: CudaBackend,
    device: DeviceInfo,
    capabilities: CudaCapabilities,
}

impl BackendContext {
    /// Create a CUDA backend context for device `ordinal`.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — the ordinal does not exist or the CUDA
    ///   driver is not installed.
    #[cfg(feature = "cuda")]
    pub fn new(ordinal: usize) -> ComputeResult<Self> {
        let cuda = cudarc::driver::CudaContext::new(ordinal)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device {ordinal}: {err}")))?;
        let stream = cuda
            .new_stream()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA stream: {err}")))?;
        let device = DeviceInfo::from_cuda_context(&cuda)?;
        let capabilities = CudaCapabilities::probe(&cuda, &device)?;
        Ok(Self {
            cuda: Some(cuda),
            stream: Some(stream),
            backend: CudaBackend::Cuda,
            device,
            capabilities,
        })
    }

    /// Detect the best available backend, falling back to the CPU.
    ///
    /// Never fails: on a machine without an NVIDIA GPU this returns a
    /// [`CudaBackend::Cpu`] context with placeholder device info.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(feature = "cuda")]
        {
            if CudaBackend::detect().is_cuda() {
                if let Ok(ctx) = Self::new(0) {
                    return ctx;
                }
            }
        }
        Self {
            backend: CudaBackend::Cpu,
            device: DeviceInfo::default(),
            capabilities: CudaCapabilities::default(),
            #[cfg(feature = "cuda")]
            cuda: None,
            #[cfg(feature = "cuda")]
            stream: None,
        }
    }

    /// The detected backend.
    #[must_use]
    pub const fn backend(&self) -> CudaBackend {
        self.backend
    }

    /// The detected device.
    #[must_use]
    pub const fn device(&self) -> &DeviceInfo {
        &self.device
    }

    /// The device capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> &CudaCapabilities {
        &self.capabilities
    }

    /// `true` when this context owns a real CUDA device.
    #[must_use]
    pub const fn is_cuda(&self) -> bool {
        self.backend.is_cuda()
    }

    /// Synchronise the backend's stream (a no-op on the CPU backend).
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the CUDA synchronisation failed.
    pub fn synchronize(&self) -> ComputeResult<()> {
        #[cfg(feature = "cuda")]
        {
            if let Some(cuda) = &self.cuda {
                cuda.synchronize()
                    .map_err(|err| ComputeError::Kernel(format!("CUDA synchronise: {err}")))?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(())
        }
    }

    /// The CUDA context, when this is a CUDA backend.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn context(&self) -> Option<&std::sync::Arc<cudarc::driver::CudaContext>> {
        self.cuda.as_ref()
    }

    /// The default CUDA stream, when this is a CUDA backend.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn stream(&self) -> Option<&std::sync::Arc<cudarc::driver::CudaStream>> {
        self.stream.as_ref()
    }

    /// Create an independent CUDA stream.
    ///
    /// # Errors
    /// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off or the
    ///   backend is the CPU fallback.
    /// * [`ComputeError::Kernel`] — the stream could not be created.
    #[cfg(feature = "cuda")]
    pub fn create_stream(&self) -> ComputeResult<std::sync::Arc<cudarc::driver::CudaStream>> {
        let cuda = self.cuda.as_ref().ok_or(ComputeError::FeatureDisabled)?;
        cuda.new_stream()
            .map_err(|err| ComputeError::Kernel(format!("CUDA stream: {err}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_never_panics() {
        let _ = CudaBackend::detect();
        let _ = BackendContext::detect();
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
        let ada = DeviceInfo {
            major: 8,
            minor: 9,
            ..Default::default()
        };
        let hopper = DeviceInfo {
            major: 9,
            minor: 0,
            ..Default::default()
        };
        let turing = DeviceInfo {
            major: 7,
            minor: 5,
            ..Default::default()
        };
        let ampere = DeviceInfo {
            major: 8,
            minor: 6,
            ..Default::default()
        };
        assert!(ada.supports_sm_89());
        assert!(hopper.supports_sm_89());
        assert!(!turing.supports_sm_89());
        assert!(!ampere.supports_sm_89());
    }

    #[test]
    fn device_info_helpers() {
        let info = DeviceInfo {
            name: "RTX 4090".into(),
            major: 8,
            minor: 9,
            total_memory: 24 * 1024 * 1024 * 1024,
            multiprocessor_count: 128,
        };
        assert_eq!(info.compute_capability(), (8, 9));
        assert!(info.supports_sm_89());
        assert!(!info.is_placeholder());
        assert!(DeviceInfo::default().is_placeholder());
    }

    #[test]
    fn capabilities_helpers() {
        let caps = CudaCapabilities {
            compute_capability: (8, 9),
            max_threads_per_block: 1024,
            max_threads_per_multiprocessor: 1536,
            multiprocessor_count: 128,
            max_shared_memory_per_block: 100 * 1024,
            total_memory: 24 * 1024 * 1024 * 1024,
            free_memory: 20 * 1024 * 1024 * 1024,
            concurrent_kernels: true,
            unified_addressing: true,
            ipc_supported: true,
            external_memory_supported: true,
            sm_89: true,
        };
        assert!(caps.is_sm_89_or_newer());
        assert_eq!(caps.max_grid_threads(), 1536 * 128);
        assert_eq!(caps.recommended_block_size(), 256);
        assert_eq!(caps.recommended_grid_size(1000), 4);
        assert_eq!(caps.recommended_grid_size(0), 0);
        assert!(caps.can_run_kernels());
        assert!(caps.supports_zero_copy_interop());
    }

    #[test]
    fn capabilities_edge_cases() {
        let caps = CudaCapabilities::default();
        assert!(!caps.is_sm_89_or_newer());
        assert_eq!(caps.max_grid_threads(), 0);
        assert_eq!(caps.recommended_block_size(), 1);
        assert_eq!(caps.recommended_grid_size(10), 10);
        assert!(!caps.can_run_kernels());
        assert!(!caps.supports_zero_copy_interop());

        let no_threads = CudaCapabilities {
            max_threads_per_block: 0,
            ..Default::default()
        };
        assert_eq!(no_threads.recommended_block_size(), 1);
        assert!(!no_threads.can_run_kernels());

        let pascal = CudaCapabilities {
            compute_capability: (6, 1),
            external_memory_supported: true,
            sm_89: false,
            ..Default::default()
        };
        assert!(!pascal.supports_zero_copy_interop());
    }

    #[test]
    fn backend_context_detect_is_cpu_without_hardware() {
        let ctx = BackendContext::detect();
        assert_eq!(ctx.backend(), CudaBackend::detect());
        assert!(ctx.device().is_placeholder() == !ctx.is_cuda());
        assert!(ctx.synchronize().is_ok());
    }

    #[test]
    fn backend_context_capabilities_match_device() {
        let ctx = BackendContext::detect();
        if ctx.is_cuda() {
            assert!(ctx.device().total_memory > 0);
            assert!(ctx.capabilities().can_run_kernels());
        } else {
            assert_eq!(ctx.capabilities(), &CudaCapabilities::default());
        }
    }
}
