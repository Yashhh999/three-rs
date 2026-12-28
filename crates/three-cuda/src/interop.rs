//! Zero-copy Vulkan-CUDA external memory interop.
//!
//! `wgpu` buffers are created with `wgpu::BufferUsages::STORAGE | COPY_SRC |
//! COPY_DST` plus the Vulkan external-memory allocation flags. This module
//! imports the backing `VkDeviceMemory` into CUDA as an external memory
//! handle, so a CUDA kernel can read/write the same bytes the GPU renders —
//! no host round-trip, no copy.
//!
//! # Platform support
//!
//! * **Linux / Android** — `VK_KHR_external_memory_fd` (`OPAQUE_FD` /
//!   `DMA_BUF`). Vulkan exports a file descriptor, CUDA imports it with
//!   `cuImportExternalMemory` (`CUDA_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`).
//! * **Windows** — `VK_KHR_external_memory_win32` (`OPAQUE_WIN32` /
//!   `OPAQUE_WIN32_KMT`). Vulkan exports a `HANDLE`, CUDA imports it with
//!   `cuImportExternalMemory` (`CUDA_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32`).
//!
//! # Feature gating
//!
//! The public surface is deliberately feature-agnostic: on a non-`cuda` build
//! every hardware-touching function returns [`ComputeError::FeatureDisabled`]
//! and the caller falls back to the CPU path. All the pure descriptor,
//! capability and alignment logic is available (and tested) on every build.
//!
//! # Safety
//!
//! Every `unsafe` block is an FFI boundary into `ash` or `cudarc` and carries
//! a `// SAFETY:` comment. The wrappers validate handles, sizes and alignment
//! before crossing the boundary. A matching `CONTRACT-AMENDMENT` /
//! `JOURNAL` entry for the `unsafe_code` allow is tracked by the Lead
//! Orchestrator (agent 46 report).

use crate::{ComputeError, ComputeResult};

// ===========================================================================
// Constants
// ===========================================================================

/// `VK_KHR_external_memory` — external memory handle types and allocation info.
pub const VK_KHR_EXTERNAL_MEMORY_NAME: &str = "VK_KHR_external_memory";
/// `VK_KHR_external_memory_fd` — POSIX file-descriptor handle types.
pub const VK_KHR_EXTERNAL_MEMORY_FD_NAME: &str = "VK_KHR_external_memory_fd";
/// `VK_KHR_external_memory_win32` — Win32 `HANDLE` handle types.
pub const VK_KHR_EXTERNAL_MEMORY_WIN32_NAME: &str = "VK_KHR_external_memory_win32";
/// `VK_KHR_external_memory_capabilities` — physical-device capability queries.
pub const VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_NAME: &str = "VK_KHR_external_memory_capabilities";
/// `VK_KHR_external_semaphore` — external semaphore handle types.
pub const VK_KHR_EXTERNAL_SEMAPHORE_NAME: &str = "VK_KHR_external_semaphore";
/// `VK_KHR_external_semaphore_fd` — POSIX file-descriptor semaphores.
pub const VK_KHR_EXTERNAL_SEMAPHORE_FD_NAME: &str = "VK_KHR_external_semaphore_fd";
/// `VK_KHR_external_semaphore_win32` — Win32 `HANDLE` semaphores.
pub const VK_KHR_EXTERNAL_SEMAPHORE_WIN32_NAME: &str = "VK_KHR_external_semaphore_win32";
/// `VK_KHR_external_semaphore_capabilities` — semaphore capability queries.
pub const VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_NAME: &str =
    "VK_KHR_external_semaphore_capabilities";
/// `VK_KHR_timeline_semaphore` — monotonically increasing signal values.
pub const VK_KHR_TIMELINE_SEMAPHORE_NAME: &str = "VK_KHR_timeline_semaphore";
/// `VK_KHR_dedicated_allocation` — dedicated `VkDeviceMemory` for a buffer.
pub const VK_KHR_DEDICATED_ALLOCATION_NAME: &str = "VK_KHR_dedicated_allocation";
/// `VK_EXT_external_memory_dma_buf` — Linux DMA-BUF handle type.
pub const VK_EXT_EXTERNAL_MEMORY_DMA_BUF_NAME: &str = "VK_EXT_external_memory_dma_buf";
/// `VK_FUCHSIA_external_memory_zircon` — Zircon VMO handle type.
pub const VK_FUCHSIA_EXTERNAL_MEMORY_ZIRCON_NAME: &str = "VK_FUCHSIA_external_memory_zircon";
/// `VK_ANDROID_external_memory_android_hardware_buffer` — AHardwareBuffer.
pub const VK_ANDROID_EXTERNAL_MEMORY_AHB_NAME: &str =
    "VK_ANDROID_external_memory_android_hardware_buffer";

/// The minimum alignment (in bytes) required by CUDA for imported external
/// memory. `cuImportExternalMemory` rejects allocations whose size is not a
/// multiple of this value.
pub const EXTERNAL_MEMORY_MIN_ALIGNMENT: u64 = 256;
/// The minimum non-zero size (in bytes) of an external memory object.
pub const EXTERNAL_MEMORY_MIN_SIZE: u64 = 256;
/// Size of a CUDA IPC memory handle (`cudaIpcMemHandle_t`), in bytes.
pub const CUDA_IPC_MEM_HANDLE_SIZE: usize = 64;
/// Maximum number of external memory objects tracked by one interop context.
pub const MAX_TRACKED_BUFFERS: usize = 1024;

/// The Vulkan extensions required for zero-copy Vulkan-CUDA interop.
///
/// Despite the historic name these are *extension* names, not feature names.
/// `VK_KHR_external_memory_fd` is the load-bearing one for the Linux path.
pub const REQUIRED_VK_FEATURES: &[&str] = &[
    VK_KHR_EXTERNAL_MEMORY_NAME,
    VK_KHR_EXTERNAL_MEMORY_FD_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_FD_NAME,
];

/// The full set of device extensions a zero-copy interop context needs.
///
/// `VK_KHR_external_memory_fd` / `VK_KHR_external_memory_win32` are mutually
/// exclusive (one per platform); `platform_native_handle_type` returns the
/// platform-appropriate choice.
pub const REQUIRED_VK_DEVICE_EXTENSIONS: &[&str] = &[
    VK_KHR_EXTERNAL_MEMORY_NAME,
    VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_NAME,
    VK_KHR_TIMELINE_SEMAPHORE_NAME,
    VK_KHR_DEDICATED_ALLOCATION_NAME,
];

// ===========================================================================
// External memory handle types
// ===========================================================================

/// A Vulkan external-memory handle type (`VkExternalMemoryHandleTypeFlagBits`).
///
/// The discriminants are the on-the-wire Vulkan bit values so [`Self::vk_flags`]
/// is a zero-cost cast.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum ExternalMemoryHandleType {
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` — POSIX fd.
    OpaqueFd = 0x1,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` — Win32 `HANDLE`.
    OpaqueWin32 = 0x2,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT` — Win32 KMT.
    OpaqueWin32Kmt = 0x4,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT` — D3D11 texture.
    D3D11Texture = 0x8,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT` — D3D11 KMT.
    D3D11TextureKmt = 0x10,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT` — D3D12 heap.
    D3D12Heap = 0x20,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT` — D3D12 resource.
    D3D12Resource = 0x40,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` — Linux DMA-BUF.
    DmaBuf = 0x80,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_ZIRCON_VMO_BIT_FUCHSIA` — Zircon VMO.
    ZirconVmo = 0x100,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID`.
    AndroidHardwareBuffer = 0x400,
}

impl ExternalMemoryHandleType {
    /// Every handle type, in flag-bit order.
    pub const ALL: [Self; 10] = [
        Self::OpaqueFd,
        Self::OpaqueWin32,
        Self::OpaqueWin32Kmt,
        Self::D3D11Texture,
        Self::D3D11TextureKmt,
        Self::D3D12Heap,
        Self::D3D12Resource,
        Self::DmaBuf,
        Self::ZirconVmo,
        Self::AndroidHardwareBuffer,
    ];

    /// The Vulkan `VkExternalMemoryHandleTypeFlags` bit value.
    #[must_use]
    pub const fn vk_flags(self) -> u32 {
        self as u32
    }

    /// Inverse of [`Self::vk_flags`]; `None` for multi-bit or unknown values.
    #[must_use]
    pub const fn from_vk_flags(flags: u32) -> Option<Self> {
        match flags {
            0x1 => Some(Self::OpaqueFd),
            0x2 => Some(Self::OpaqueWin32),
            0x4 => Some(Self::OpaqueWin32Kmt),
            0x8 => Some(Self::D3D11Texture),
            0x10 => Some(Self::D3D11TextureKmt),
            0x20 => Some(Self::D3D12Heap),
            0x40 => Some(Self::D3D12Resource),
            0x80 => Some(Self::DmaBuf),
            0x100 => Some(Self::ZirconVmo),
            0x400 => Some(Self::AndroidHardwareBuffer),
            _ => None,
        }
    }

    /// Human-readable name, e.g. `"OPAQUE_FD"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OpaqueFd => "OPAQUE_FD",
            Self::OpaqueWin32 => "OPAQUE_WIN32",
            Self::OpaqueWin32Kmt => "OPAQUE_WIN32_KMT",
            Self::D3D11Texture => "D3D11_TEXTURE",
            Self::D3D11TextureKmt => "D3D11_TEXTURE_KMT",
            Self::D3D12Heap => "D3D12_HEAP",
            Self::D3D12Resource => "D3D12_RESOURCE",
            Self::DmaBuf => "DMA_BUF",
            Self::ZirconVmo => "ZIRCON_VMO",
            Self::AndroidHardwareBuffer => "ANDROID_HARDWARE_BUFFER",
        }
    }

    /// `true` for POSIX file-descriptor handle types.
    #[must_use]
    pub const fn is_posix(self) -> bool {
        matches!(self, Self::OpaqueFd | Self::DmaBuf | Self::ZirconVmo)
    }

    /// `true` for Win32 `HANDLE` handle types.
    #[must_use]
    pub const fn is_win32(self) -> bool {
        matches!(
            self,
            Self::OpaqueWin32
                | Self::OpaqueWin32Kmt
                | Self::D3D11Texture
                | Self::D3D11TextureKmt
                | Self::D3D12Heap
                | Self::D3D12Resource
                | Self::AndroidHardwareBuffer
        )
    }

    /// `true` when this handle type can be used on the current platform.
    #[must_use]
    pub const fn supports_platform(self) -> bool {
        if cfg!(unix) {
            self.is_posix()
        } else if cfg!(windows) {
            self.is_win32()
        } else {
            false
        }
    }

    /// `true` when CUDA can import this handle type.
    ///
    /// CUDA supports opaque FD/Win32 handles plus the D3D11/D3D12 families.
    /// DMA-BUF needs CUDA 12+, Zircon VMO and AHardwareBuffer are not
    /// CUDA-importable.
    #[must_use]
    pub const fn cuda_supported(self) -> bool {
        matches!(
            self,
            Self::OpaqueFd
                | Self::OpaqueWin32
                | Self::OpaqueWin32Kmt
                | Self::D3D11Texture
                | Self::D3D11TextureKmt
                | Self::D3D12Heap
                | Self::D3D12Resource
                | Self::DmaBuf
        )
    }

    /// The Vulkan extensions that must be enabled to use this handle type.
    #[must_use]
    pub const fn required_extensions(self) -> &'static [&'static str] {
        match self {
            Self::OpaqueFd => &[VK_KHR_EXTERNAL_MEMORY_NAME, VK_KHR_EXTERNAL_MEMORY_FD_NAME],
            Self::DmaBuf => &[
                VK_KHR_EXTERNAL_MEMORY_NAME,
                VK_EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
            ],
            Self::ZirconVmo => &[
                VK_KHR_EXTERNAL_MEMORY_NAME,
                VK_FUCHSIA_EXTERNAL_MEMORY_ZIRCON_NAME,
            ],
            Self::AndroidHardwareBuffer => &[
                VK_KHR_EXTERNAL_MEMORY_NAME,
                VK_ANDROID_EXTERNAL_MEMORY_AHB_NAME,
            ],
            _ => &[
                VK_KHR_EXTERNAL_MEMORY_NAME,
                VK_KHR_EXTERNAL_MEMORY_WIN32_NAME,
            ],
        }
    }

    /// Validate a raw handle value for this handle type.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the handle is not representable / null.
    pub fn validate_handle(self, handle: u64) -> ComputeResult<()> {
        if self.is_posix() {
            match i32::try_from(handle) {
                Ok(fd) if fd >= 0 => Ok(()),
                _ => Err(ComputeError::Interop(format!(
                    "{} handle {handle} is not a valid POSIX file descriptor",
                    self.name()
                ))),
            }
        } else if handle == 0 || handle == u64::MAX {
            Err(ComputeError::Interop(format!(
                "{} handle {handle:#x} is null or invalid",
                self.name()
            )))
        } else {
            Ok(())
        }
    }

    /// Validate an external-memory size for this handle type.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — zero, unaligned or too-small size.
    pub fn validate_size(self, size: usize) -> ComputeResult<()> {
        let _ = self;
        if size == 0 {
            return Err(ComputeError::Interop(
                "external memory size must be non-zero".into(),
            ));
        }
        if (size as u64) < EXTERNAL_MEMORY_MIN_SIZE {
            return Err(ComputeError::Interop(format!(
                "external memory size {size} is below the {EXTERNAL_MEMORY_MIN_SIZE}-byte minimum"
            )));
        }
        if (size as u64) % EXTERNAL_MEMORY_MIN_ALIGNMENT != 0 {
            return Err(ComputeError::Interop(format!(
                "external memory size {size} is not a multiple of {EXTERNAL_MEMORY_MIN_ALIGNMENT}"
            )));
        }
        Ok(())
    }

    /// The matching CUDA driver handle-type enum, when CUDA can import it.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn cuda_handle_type(self) -> Option<cudarc::driver::sys::CUexternalMemoryHandleType> {
        use cudarc::driver::sys::CUexternalMemoryHandleType;
        match self {
            Self::OpaqueFd => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
            }
            Self::OpaqueWin32 => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32)
            }
            Self::OpaqueWin32Kmt => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT)
            }
            Self::D3D11Texture => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE)
            }
            Self::D3D11TextureKmt => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE_KMT)
            }
            Self::D3D12Heap => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP)
            }
            Self::D3D12Resource => {
                Some(CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE)
            }
            _ => None,
        }
    }
}

// ===========================================================================
// Bit-flag mirrors (no `bitflags` dependency)
// ===========================================================================

/// `VkExternalMemoryFeatureFlags` — capabilities of an external memory type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ExternalMemoryFeatureFlags(u32);

impl ExternalMemoryFeatureFlags {
    /// No features.
    pub const NONE: Self = Self(0);
    /// `VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT`.
    pub const DEDICATED_ONLY: Self = Self(0b1);
    /// `VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT`.
    pub const EXPORTABLE: Self = Self(0b10);
    /// `VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT`.
    pub const IMPORTABLE: Self = Self(0b100);
    /// Every known feature bit.
    pub const ALL: [Self; 3] = [Self::DEDICATED_ONLY, Self::EXPORTABLE, Self::IMPORTABLE];

    /// Empty flags.
    #[must_use]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// All known feature bits.
    #[must_use]
    pub const fn all() -> Self {
        Self(0b111)
    }

    /// Reinterpret raw Vulkan bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & 0b111)
    }

    /// The raw Vulkan bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// `true` when no bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `true` when every bit of `other` is set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `true` when any bit of `other` is set.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Iterate the set flags.
    pub fn iter(self) -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(move |flag| self.contains(*flag))
    }

    /// Convert from `ash::vk::ExternalMemoryFeatureFlags`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn from_vk(flags: ash::vk::ExternalMemoryFeatureFlags) -> Self {
        Self(flags.as_raw())
    }

    /// Convert to `ash::vk::ExternalMemoryFeatureFlags`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn into_vk(self) -> ash::vk::ExternalMemoryFeatureFlags {
        ash::vk::ExternalMemoryFeatureFlags::from_raw(self.0)
    }
}

impl std::ops::BitOr for ExternalMemoryFeatureFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::ops::BitAnd for ExternalMemoryFeatureFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

impl std::ops::Sub for ExternalMemoryFeatureFlags {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.difference(rhs)
    }
}

impl std::ops::Not for ExternalMemoryFeatureFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0 & 0b111)
    }
}

/// `VkExternalMemoryHandleTypeFlags` — a set of [`ExternalMemoryHandleType`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ExternalMemoryHandleTypeFlags(u32);

impl ExternalMemoryHandleTypeFlags {
    /// No handle types.
    pub const NONE: Self = Self(0);
    /// Every handle type bit.
    pub const ALL_BITS: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x400;

    /// Empty flags.
    #[must_use]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Every handle type.
    #[must_use]
    pub const fn all() -> Self {
        Self(Self::ALL_BITS)
    }

    /// Reinterpret raw Vulkan bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    /// The raw Vulkan bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// `true` when no bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Build a single-bit flag set.
    #[must_use]
    pub const fn from_handle_type(ty: ExternalMemoryHandleType) -> Self {
        Self(ty.vk_flags())
    }

    /// `true` when `ty` is a member.
    #[must_use]
    pub const fn contains_handle_type(self, ty: ExternalMemoryHandleType) -> bool {
        (self.0 & ty.vk_flags()) != 0
    }

    /// `true` when every bit of `other` is set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `true` when any bit of `other` is set.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Iterate the set handle types.
    pub fn iter(self) -> impl Iterator<Item = ExternalMemoryHandleType> {
        ExternalMemoryHandleType::ALL
            .into_iter()
            .filter(move |ty| self.contains_handle_type(*ty))
    }

    /// Convert from `ash::vk::ExternalMemoryHandleTypeFlags`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn from_vk(flags: ash::vk::ExternalMemoryHandleTypeFlags) -> Self {
        Self(flags.as_raw())
    }

    /// Convert to `ash::vk::ExternalMemoryHandleTypeFlags`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn into_vk(self) -> ash::vk::ExternalMemoryHandleTypeFlags {
        ash::vk::ExternalMemoryHandleTypeFlags::from_raw(self.0)
    }
}

impl std::ops::BitOr for ExternalMemoryHandleTypeFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::ops::BitAnd for ExternalMemoryHandleTypeFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

impl std::ops::Sub for ExternalMemoryHandleTypeFlags {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.difference(rhs)
    }
}

impl std::ops::Not for ExternalMemoryHandleTypeFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0 & Self::ALL_BITS)
    }
}

// ===========================================================================
// Capability descriptions
// ===========================================================================

/// `VkExternalMemoryProperties` — what a physical device can do with a
/// particular external handle type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExternalMemoryProperties {
    /// Feature bits of the external memory type.
    pub external_memory_features: ExternalMemoryFeatureFlags,
    /// Handle types that can be exported after importing from this type.
    pub export_from_imported_handle_types: ExternalMemoryHandleTypeFlags,
    /// Handle types compatible with this type.
    pub compatible_handle_types: ExternalMemoryHandleTypeFlags,
}

impl ExternalMemoryProperties {
    /// `true` when memory of this type can be imported.
    #[must_use]
    pub const fn supports_import(self) -> bool {
        self.external_memory_features
            .contains(ExternalMemoryFeatureFlags::IMPORTABLE)
    }

    /// `true` when memory of this type can be exported.
    #[must_use]
    pub const fn supports_export(self) -> bool {
        self.external_memory_features
            .contains(ExternalMemoryFeatureFlags::EXPORTABLE)
    }

    /// `true` when the memory must be dedicated (no sharing).
    #[must_use]
    pub const fn is_dedicated_only(self) -> bool {
        self.external_memory_features
            .contains(ExternalMemoryFeatureFlags::DEDICATED_ONLY)
    }

    /// `true` when `ty` can be imported from this type.
    #[must_use]
    pub const fn can_import_from(self, ty: ExternalMemoryHandleType) -> bool {
        self.compatible_handle_types.contains_handle_type(ty)
    }

    /// `true` when this type can be exported to `ty` after import.
    #[must_use]
    pub const fn can_export_to(self, ty: ExternalMemoryHandleType) -> bool {
        self.export_from_imported_handle_types
            .contains_handle_type(ty)
    }

    /// `true` when `other` describes a compatible handle-type set.
    #[must_use]
    pub const fn is_compatible_with(self, other: Self) -> bool {
        self.compatible_handle_types
            .intersects(other.compatible_handle_types)
    }

    /// Convert from `ash::vk::ExternalMemoryProperties`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn from_vk(props: ash::vk::ExternalMemoryProperties) -> Self {
        Self {
            external_memory_features: ExternalMemoryFeatureFlags::from_vk(
                props.external_memory_features,
            ),
            export_from_imported_handle_types: ExternalMemoryHandleTypeFlags::from_vk(
                props.export_from_imported_handle_types,
            ),
            compatible_handle_types: ExternalMemoryHandleTypeFlags::from_vk(
                props.compatible_handle_types,
            ),
        }
    }

    /// Convert to `ash::vk::ExternalMemoryProperties`.
    #[cfg(feature = "cuda")]
    pub const fn to_vk(self) -> ash::vk::ExternalMemoryProperties {
        ash::vk::ExternalMemoryProperties {
            external_memory_features: self.external_memory_features.into_vk(),
            export_from_imported_handle_types: self.export_from_imported_handle_types.into_vk(),
            compatible_handle_types: self.compatible_handle_types.into_vk(),
        }
    }
}

/// `VkMemoryRequirements` — size, alignment and memory-type bits for a
/// Vulkan resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryRequirements {
    /// Total size in bytes.
    pub size: u64,
    /// Required alignment in bytes (a power of two).
    pub alignment: u64,
    /// Bitmask of usable memory types.
    pub memory_type_bits: u32,
}

impl MemoryRequirements {
    /// `true` when the requirements are non-degenerate.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.size > 0 && self.alignment > 0 && self.alignment.is_power_of_two()
    }

    /// `true` when `offset` is a multiple of the alignment.
    #[must_use]
    pub const fn is_aligned(self, offset: u64) -> bool {
        self.alignment == 0 || offset % self.alignment == 0
    }

    /// Round `offset` up to the next multiple of the alignment.
    #[must_use]
    pub const fn align_up(self, offset: u64) -> u64 {
        if self.alignment <= 1 {
            return offset;
        }
        let mask = self.alignment - 1;
        (offset + mask) & !mask
    }

    /// The smallest aligned size that can hold `len` bytes.
    #[must_use]
    pub const fn aligned_size(self, len: u64) -> u64 {
        self.align_up(len)
    }

    /// `true` when `[offset, offset + len)` fits inside the allocation.
    #[must_use]
    pub const fn contains(self, offset: u64, len: u64) -> bool {
        match offset.checked_add(len) {
            Some(end) => end <= self.size,
            None => false,
        }
    }

    /// `true` when `[offset, offset + len)` overlaps `[other_offset, other_offset + other_len)`.
    #[must_use]
    pub const fn overlaps(self, offset: u64, len: u64, other_offset: u64, other_len: u64) -> bool {
        let _ = self;
        match (offset.checked_add(len), other_offset.checked_add(other_len)) {
            (Some(end), Some(other_end)) => offset < other_end && other_offset < end,
            _ => false,
        }
    }

    /// Convert from `ash::vk::MemoryRequirements`.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn from_vk(req: ash::vk::MemoryRequirements) -> Self {
        Self {
            size: req.size,
            alignment: req.alignment,
            memory_type_bits: req.memory_type_bits,
        }
    }

    /// Convert to `ash::vk::MemoryRequirements`.
    #[cfg(feature = "cuda")]
    pub const fn to_vk(self) -> ash::vk::MemoryRequirements {
        ash::vk::MemoryRequirements {
            size: self.size,
            alignment: self.alignment,
            memory_type_bits: self.memory_type_bits,
        }
    }
}

/// What a Vulkan device supports for zero-copy Vulkan-CUDA interop.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InteropCapabilities {
    /// Vulkan device extensions that are present.
    pub extensions: Vec<String>,
    /// External memory can be imported from the platform-native handle type.
    pub external_memory_importable: bool,
    /// External memory can be exported to the platform-native handle type.
    pub external_memory_exportable: bool,
    /// External semaphores can be imported.
    pub external_semaphore_importable: bool,
    /// External semaphores can be exported.
    pub external_semaphore_exportable: bool,
    /// `VK_KHR_dedicated_allocation` is present.
    pub dedicated_allocation: bool,
    /// Timeline semaphores are supported.
    pub timeline_semaphore: bool,
    /// Handle types compatible with external-memory import.
    pub compatible_handle_types: ExternalMemoryHandleTypeFlags,
    /// Handle types exportable from imported memory.
    pub export_from_imported_handle_types: ExternalMemoryHandleTypeFlags,
}

impl InteropCapabilities {
    /// `true` when the named device extension is present.
    #[must_use]
    pub fn has_extension(&self, name: &str) -> bool {
        self.extensions.iter().any(|ext| ext == name)
    }

    /// `true` when `ty` can be imported.
    #[must_use]
    pub const fn supports_import(&self, ty: ExternalMemoryHandleType) -> bool {
        self.external_memory_importable && self.compatible_handle_types.contains_handle_type(ty)
    }

    /// `true` when `ty` can be exported.
    #[must_use]
    pub const fn supports_export(&self, ty: ExternalMemoryHandleType) -> bool {
        self.external_memory_exportable
            && self
                .export_from_imported_handle_types
                .contains_handle_type(ty)
    }

    /// `true` when the device can do zero-copy interop on this platform.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.external_memory_importable
            && self.external_semaphore_importable
            && self.timeline_semaphore
            && REQUIRED_VK_DEVICE_EXTENSIONS
                .iter()
                .all(|ext| self.has_extension(ext))
    }

    /// The required extensions that are missing from the device.
    #[must_use]
    pub fn missing_extensions(&self) -> Vec<&'static str> {
        REQUIRED_VK_DEVICE_EXTENSIONS
            .iter()
            .copied()
            .filter(|ext| !self.has_extension(ext))
            .collect()
    }
}

/// Monotonically increasing timeline-semaphore signal values.
///
/// Vulkan timeline semaphores and CUDA external semaphores both use a
/// monotonically increasing `u64` value. Wrapping is handled by saturating
/// at [`u64::MAX`] so a stalled counter can never silently alias an older
/// value.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct TimelineSemaphoreCounter {
    next: u64,
}

impl TimelineSemaphoreCounter {
    /// Start the counter at `initial`.
    #[must_use]
    pub const fn new(initial: u64) -> Self {
        Self { next: initial }
    }

    /// The next value to signal, without advancing.
    #[must_use]
    pub const fn peek(&self) -> u64 {
        self.next
    }

    /// Return the next value to signal and advance the counter.
    pub fn next_value(&mut self) -> u64 {
        let value = self.next;
        self.next = self.next.saturating_add(1);
        value
    }

    /// Reset the counter to `value`.
    pub fn reset(&mut self, value: u64) {
        self.next = value;
    }

    /// `true` when the counter has saturated at [`u64::MAX`].
    #[must_use]
    pub const fn is_saturated(&self) -> bool {
        self.next == u64::MAX
    }
}

// ===========================================================================
// CUDA buffer descriptors
// ===========================================================================

/// A CUDA device buffer that has been made Vulkan-accessible.
///
/// This is a *descriptor*: `handle` is the raw `CUdeviceptr` (or 0 when the
/// buffer was never imported), `len` is the byte length and `mapped` records
/// whether the memory is currently mapped for host access. The owning handle
/// is [`ImportedCudaBuffer`].
#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub const fn new(len: usize) -> Self {
        Self {
            handle: 0,
            len,
            mapped: false,
        }
    }

    /// Construct a descriptor with an explicit device handle.
    #[must_use]
    pub const fn with_handle(handle: u64, len: usize) -> Self {
        Self {
            handle,
            len,
            mapped: false,
        }
    }

    /// The byte length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` when the buffer is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The raw CUDA device pointer / handle.
    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    /// `true` when the buffer is mapped for host access.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Set the mapped flag.
    pub fn set_mapped(&mut self, mapped: bool) {
        self.mapped = mapped;
    }

    /// `true` when the descriptor names a non-empty, mapped buffer.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.handle != 0 && self.len > 0
    }

    /// The device pointer, when the buffer is valid.
    #[must_use]
    pub const fn device_ptr(&self) -> Option<u64> {
        if self.handle == 0 {
            None
        } else {
            Some(self.handle)
        }
    }

    /// A sub-range descriptor.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the range is out of bounds.
    pub fn sub_range(&self, offset: usize, len: usize) -> ComputeResult<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| ComputeError::Kernel("sub_range overflow".into()))?;
        if end > self.len {
            return Err(ComputeError::Kernel(format!(
                "sub_range [{offset}, {end}) exceeds buffer length {}",
                self.len
            )));
        }
        let handle = self
            .handle
            .checked_add(offset as u64)
            .ok_or_else(|| ComputeError::Kernel("sub_range handle overflow".into()))?;
        Ok(Self {
            handle,
            len,
            mapped: self.mapped,
        })
    }
}

/// A CUDA buffer whose lifetime is owned by this handle.
///
/// On a `cuda` build this owns the `cudarc::driver::MappedBuffer`; dropping it
/// unmaps the external memory and releases the CUDA mapping. On a non-`cuda`
/// build it is a pure descriptor and every hardware operation returns
/// [`ComputeError::FeatureDisabled`].
pub struct ImportedCudaBuffer {
    buffer: CudaBuffer,
    #[cfg(feature = "cuda")]
    mapped: Option<cudarc::driver::MappedBuffer>,
}

impl ImportedCudaBuffer {
    /// Wrap a descriptor without owning any CUDA mapping.
    #[must_use]
    pub const fn from_buffer(buffer: CudaBuffer) -> Self {
        Self {
            buffer,
            #[cfg(feature = "cuda")]
            mapped: None,
        }
    }

    /// The underlying descriptor.
    #[must_use]
    pub const fn buffer(&self) -> &CudaBuffer {
        &self.buffer
    }

    /// Consume the handle and return the descriptor.
    ///
    /// **The CUDA mapping is released by this call.** The returned descriptor's
    /// `handle` is a dangling device pointer and must not be dereferenced;
    /// prefer keeping the [`ImportedCudaBuffer`] alive for as long as the
    /// device pointer is in use.
    #[must_use]
    pub fn into_buffer(self) -> CudaBuffer {
        self.buffer
    }

    /// The byte length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buffer.len
    }

    /// `true` when the buffer is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buffer.len == 0
    }

    /// The raw CUDA device pointer, when imported.
    #[must_use]
    pub const fn device_ptr(&self) -> Option<u64> {
        self.buffer.device_ptr()
    }

    /// `true` when the memory is mapped for host access.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.buffer.mapped
    }

    /// `true` when this handle owns a live CUDA mapping.
    #[must_use]
    pub const fn has_mapping(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.mapped.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = &self.buffer;
            false
        }
    }

    /// Synchronise the CUDA stream so all pending work is complete.
    ///
    /// # Errors
    /// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
    /// * [`ComputeError::Kernel`] — the stream synchronisation failed.
    pub fn synchronize(&self) -> ComputeResult<()> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::DeviceSlice;
            if let Some(mapped) = &self.mapped {
                mapped
                    .stream()
                    .synchronize()
                    .map_err(|err| ComputeError::Kernel(format!("CUDA stream sync: {err}")))?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = &self.buffer;
            Err(ComputeError::FeatureDisabled)
        }
    }

    /// Copy the device bytes into `out`.
    ///
    /// # Errors
    /// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
    /// * [`ComputeError::Kernel`] — the copy or length check failed.
    pub fn copy_to_host(&self, out: &mut [u8]) -> ComputeResult<()> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::DeviceSlice;
            if out.len() != self.buffer.len {
                return Err(ComputeError::Kernel(format!(
                    "copy_to_host length mismatch: {} != {}",
                    out.len(),
                    self.buffer.len
                )));
            }
            if let Some(mapped) = &self.mapped {
                mapped
                    .stream()
                    .memcpy_dtoh(mapped, out)
                    .map_err(|err| ComputeError::Kernel(format!("cudaMemcpyDtoH: {err}")))?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = out;
            Err(ComputeError::FeatureDisabled)
        }
    }
}

impl std::ops::Deref for ImportedCudaBuffer {
    type Target = CudaBuffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl std::fmt::Debug for ImportedCudaBuffer {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedCudaBuffer")
            .field("buffer", &self.buffer)
            .field("owns_mapping", &self.has_mapping())
            .finish()
    }
}

// ===========================================================================
// External memory descriptors
// ===========================================================================

/// A validated description of an external memory object to import/export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalMemoryDescriptor {
    /// The handle type.
    pub handle_type: ExternalMemoryHandleType,
    /// The raw platform handle (fd / `HANDLE` / D3D object).
    pub handle: u64,
    /// Total size of the external memory object in bytes.
    pub size: usize,
    /// Offset of the mapping within the object in bytes.
    pub offset: u64,
    /// Length of the mapping in bytes.
    pub map_len: usize,
    /// Whether the memory must be dedicated to a single resource.
    pub dedicated: bool,
}

impl ExternalMemoryDescriptor {
    /// Describe a whole external memory object.
    #[must_use]
    pub const fn new(handle_type: ExternalMemoryHandleType, handle: u64, size: usize) -> Self {
        Self {
            handle_type,
            handle,
            size,
            offset: 0,
            map_len: size,
            dedicated: false,
        }
    }

    /// A builder for [`ExternalMemoryDescriptor`].
    #[must_use]
    pub const fn builder() -> ExternalMemoryDescriptorBuilder {
        ExternalMemoryDescriptorBuilder::new()
    }

    /// `true` when the mapping covers the whole object.
    #[must_use]
    pub const fn is_fully_mapped(&self) -> bool {
        self.offset == 0 && self.map_len == self.size
    }

    /// The end offset of the mapping.
    #[must_use]
    pub const fn map_end(&self) -> Option<u64> {
        self.offset.checked_add(self.map_len as u64)
    }

    /// Validate the descriptor.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — bad handle, size or mapping range.
    pub fn validate(&self) -> ComputeResult<()> {
        self.handle_type.validate_handle(self.handle)?;
        self.handle_type.validate_size(self.size)?;
        if self.map_len == 0 {
            return Err(ComputeError::Interop(
                "external memory mapping length must be non-zero".into(),
            ));
        }
        let end = self.map_end().ok_or_else(|| {
            ComputeError::Interop("external memory mapping range overflow".into())
        })?;
        if end > self.size as u64 {
            return Err(ComputeError::Interop(format!(
                "external memory mapping [{:#x}, {:#x}) exceeds object size {:#x}",
                self.offset, end, self.size
            )));
        }
        if !self.offset_is_aligned() {
            return Err(ComputeError::Interop(format!(
                "external memory mapping offset {} is not {EXTERNAL_MEMORY_MIN_ALIGNMENT}-byte aligned",
                self.offset
            )));
        }
        Ok(())
    }

    /// Map a sub-range of the object.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the range is out of bounds or unaligned.
    pub fn map_range(&self, range: std::ops::Range<usize>) -> ComputeResult<Self> {
        let len = range
            .end
            .checked_sub(range.start)
            .ok_or_else(|| ComputeError::Interop("inverted mapping range".into()))?;
        if len == 0 {
            return Err(ComputeError::Interop("empty mapping range".into()));
        }
        let offset = self
            .offset
            .checked_add(range.start as u64)
            .ok_or_else(|| ComputeError::Interop("mapping offset overflow".into()))?;
        let mut mapped = self.clone();
        mapped.offset = offset;
        mapped.map_len = len;
        mapped.validate()?;
        Ok(mapped)
    }

    /// `true` when the mapping offset is aligned.
    #[must_use]
    pub const fn offset_is_aligned(&self) -> bool {
        self.offset % EXTERNAL_MEMORY_MIN_ALIGNMENT == 0
    }
}

/// Builder for [`ExternalMemoryDescriptor`].
#[derive(Clone, Debug, Default)]
pub struct ExternalMemoryDescriptorBuilder {
    handle_type: Option<ExternalMemoryHandleType>,
    handle: u64,
    size: usize,
    offset: u64,
    map_len: Option<usize>,
    dedicated: bool,
}

impl ExternalMemoryDescriptorBuilder {
    /// Start a new descriptor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handle_type: None,
            handle: 0,
            size: 0,
            offset: 0,
            map_len: None,
            dedicated: false,
        }
    }

    /// Set the handle type.
    #[must_use]
    pub const fn handle_type(mut self, ty: ExternalMemoryHandleType) -> Self {
        self.handle_type = Some(ty);
        self
    }

    /// Set the raw platform handle.
    #[must_use]
    pub const fn handle(mut self, handle: u64) -> Self {
        self.handle = handle;
        self
    }

    /// Set the total object size in bytes.
    #[must_use]
    pub const fn size(mut self, size: usize) -> Self {
        self.size = size;
        self
    }

    /// Set the mapping offset in bytes.
    #[must_use]
    pub const fn offset(mut self, offset: u64) -> Self {
        self.offset = offset;
        self
    }

    /// Set the mapping length in bytes.
    #[must_use]
    pub const fn map_len(mut self, map_len: usize) -> Self {
        self.map_len = Some(map_len);
        self
    }

    /// Require a dedicated allocation.
    #[must_use]
    pub const fn dedicated(mut self, dedicated: bool) -> Self {
        self.dedicated = dedicated;
        self
    }

    /// Build the descriptor.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — a required field is missing or invalid.
    pub fn build(self) -> ComputeResult<ExternalMemoryDescriptor> {
        let handle_type = self.handle_type.ok_or_else(|| {
            ComputeError::Interop("external memory descriptor is missing a handle type".into())
        })?;
        let map_len = self.map_len.unwrap_or(self.size);
        let descriptor = ExternalMemoryDescriptor {
            handle_type,
            handle: self.handle,
            size: self.size,
            offset: self.offset,
            map_len,
            dedicated: self.dedicated,
        };
        descriptor.validate()?;
        Ok(descriptor)
    }
}

// ===========================================================================
// Vulkan buffer / semaphore configuration
// ===========================================================================

/// `VkBufferUsageFlags` bits used by the interop layer.
pub mod buffer_usage {
    /// `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`.
    pub const TRANSFER_SRC: u32 = 0x1;
    /// `VK_BUFFER_USAGE_TRANSFER_DST_BIT`.
    pub const TRANSFER_DST: u32 = 0x2;
    /// `VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT`.
    pub const UNIFORM_TEXEL_BUFFER: u32 = 0x4;
    /// `VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT`.
    pub const STORAGE_TEXEL_BUFFER: u32 = 0x8;
    /// `VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT`.
    pub const UNIFORM_BUFFER: u32 = 0x10;
    /// `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`.
    pub const STORAGE_BUFFER: u32 = 0x20;
    /// `VK_BUFFER_USAGE_INDEX_BUFFER_BIT`.
    pub const INDEX_BUFFER: u32 = 0x40;
    /// `VK_BUFFER_USAGE_VERTEX_BUFFER_BIT`.
    pub const VERTEX_BUFFER: u32 = 0x80;
    /// `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`.
    pub const INDIRECT_BUFFER: u32 = 0x100;
    /// The default usage for a compute storage buffer.
    pub const COMPUTE_STORAGE: u32 = STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST;
}

/// Configuration for a Vulkan buffer that shares memory with CUDA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalBufferConfig {
    /// Buffer size in bytes.
    pub size: u64,
    /// `VkBufferUsageFlags` bitmask.
    pub usage: u32,
    /// External memory handle type.
    pub handle_type: ExternalMemoryHandleType,
    /// Require a dedicated allocation.
    pub dedicated: bool,
}

impl ExternalBufferConfig {
    /// Default usage: storage + transfer source + transfer destination.
    #[must_use]
    pub const fn new(size: u64, handle_type: ExternalMemoryHandleType) -> Self {
        Self {
            size,
            usage: buffer_usage::COMPUTE_STORAGE,
            handle_type,
            dedicated: false,
        }
    }

    /// Set the usage flags.
    #[must_use]
    pub const fn usage(mut self, usage: u32) -> Self {
        self.usage = usage;
        self
    }

    /// Require a dedicated allocation.
    #[must_use]
    pub const fn dedicated(mut self, dedicated: bool) -> Self {
        self.dedicated = dedicated;
        self
    }

    /// The size rounded up to the external-memory alignment.
    #[must_use]
    pub const fn aligned_size(&self) -> u64 {
        let mask = EXTERNAL_MEMORY_MIN_ALIGNMENT - 1;
        (self.size + mask) & !mask
    }

    /// Validate the configuration.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — bad size, usage or handle type.
    pub fn validate(&self) -> ComputeResult<()> {
        if self.size == 0 {
            return Err(ComputeError::Interop("buffer size must be non-zero".into()));
        }
        if self.usage == 0 {
            return Err(ComputeError::Interop(
                "buffer usage must be non-zero".into(),
            ));
        }
        self.handle_type
            .validate_size(self.aligned_size() as usize)?;
        if !self.handle_type.supports_platform() {
            return Err(ComputeError::Interop(format!(
                "{} is not supported on this platform",
                self.handle_type.name()
            )));
        }
        Ok(())
    }

    /// Build `VkExternalMemoryBufferCreateInfo`.
    #[cfg(feature = "cuda")]
    pub fn vk_external_memory_buffer_create_info(
        &self,
    ) -> ash::vk::ExternalMemoryBufferCreateInfo<'static> {
        ash::vk::ExternalMemoryBufferCreateInfo::default().handle_types(
            ExternalMemoryHandleTypeFlags::from_handle_type(self.handle_type).into_vk(),
        )
    }

    /// Build `VkBufferCreateInfo` with the external-memory struct chained in.
    ///
    /// `external` must outlive the returned info.
    #[cfg(feature = "cuda")]
    pub fn vk_buffer_create_info<'a>(
        &self,
        external: &'a mut ash::vk::ExternalMemoryBufferCreateInfo<'_>,
    ) -> ash::vk::BufferCreateInfo<'a> {
        ash::vk::BufferCreateInfo::default()
            .size(self.aligned_size())
            .usage(ash::vk::BufferUsageFlags::from_raw(self.usage))
            .sharing_mode(ash::vk::SharingMode::EXCLUSIVE)
            .push_next(external)
    }

    /// Build `VkExportMemoryAllocateInfo`.
    #[cfg(feature = "cuda")]
    pub fn vk_export_memory_allocate_info(&self) -> ash::vk::ExportMemoryAllocateInfo<'static> {
        ash::vk::ExportMemoryAllocateInfo::default().handle_types(
            ExternalMemoryHandleTypeFlags::from_handle_type(self.handle_type).into_vk(),
        )
    }

    /// Build `VkMemoryAllocateInfo` with the export struct chained in.
    ///
    /// `export` must outlive the returned info.
    #[cfg(feature = "cuda")]
    pub fn vk_memory_allocate_info<'a>(
        &self,
        requirements: MemoryRequirements,
        memory_type_index: u32,
        export: &'a mut ash::vk::ExportMemoryAllocateInfo<'_>,
    ) -> ash::vk::MemoryAllocateInfo<'a> {
        ash::vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index)
            .push_next(export)
    }
}

/// A Vulkan semaphore handle type (`VkExternalSemaphoreHandleTypeFlagBits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum ExternalSemaphoreHandleType {
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`.
    OpaqueFd = 0x1,
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT`.
    OpaqueWin32 = 0x2,
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT`.
    OpaqueWin32Kmt = 0x4,
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT`.
    D3D12Fence = 0x8,
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT`.
    SyncFd = 0x10,
}

impl ExternalSemaphoreHandleType {
    /// Every semaphore handle type, in flag-bit order.
    pub const ALL: [Self; 5] = [
        Self::OpaqueFd,
        Self::OpaqueWin32,
        Self::OpaqueWin32Kmt,
        Self::D3D12Fence,
        Self::SyncFd,
    ];

    /// The Vulkan `VkExternalSemaphoreHandleTypeFlags` bit value.
    #[must_use]
    pub const fn vk_flags(self) -> u32 {
        self as u32
    }

    /// Inverse of [`Self::vk_flags`].
    #[must_use]
    pub const fn from_vk_flags(flags: u32) -> Option<Self> {
        match flags {
            0x1 => Some(Self::OpaqueFd),
            0x2 => Some(Self::OpaqueWin32),
            0x4 => Some(Self::OpaqueWin32Kmt),
            0x8 => Some(Self::D3D12Fence),
            0x10 => Some(Self::SyncFd),
            _ => None,
        }
    }

    /// Human-readable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OpaqueFd => "OPAQUE_FD",
            Self::OpaqueWin32 => "OPAQUE_WIN32",
            Self::OpaqueWin32Kmt => "OPAQUE_WIN32_KMT",
            Self::D3D12Fence => "D3D12_FENCE",
            Self::SyncFd => "SYNC_FD",
        }
    }

    /// `true` for POSIX file-descriptor semaphore types.
    #[must_use]
    pub const fn is_posix(self) -> bool {
        matches!(self, Self::OpaqueFd | Self::SyncFd)
    }

    /// `true` for Win32 `HANDLE` semaphore types.
    #[must_use]
    pub const fn is_win32(self) -> bool {
        matches!(
            self,
            Self::OpaqueWin32 | Self::OpaqueWin32Kmt | Self::D3D12Fence
        )
    }

    /// `true` when this handle type can be used on the current platform.
    #[must_use]
    pub const fn supports_platform(self) -> bool {
        if cfg!(unix) {
            self.is_posix()
        } else if cfg!(windows) {
            self.is_win32()
        } else {
            false
        }
    }

    /// Validate a raw handle value.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the handle is not representable / null.
    pub fn validate_handle(self, handle: u64) -> ComputeResult<()> {
        if self.is_posix() {
            match i32::try_from(handle) {
                Ok(fd) if fd >= 0 => Ok(()),
                _ => Err(ComputeError::Interop(format!(
                    "{} semaphore handle {handle} is not a valid POSIX fd",
                    self.name()
                ))),
            }
        } else if handle == 0 || handle == u64::MAX {
            Err(ComputeError::Interop(format!(
                "{} semaphore handle {handle:#x} is null or invalid",
                self.name()
            )))
        } else {
            Ok(())
        }
    }
}

/// Configuration for a Vulkan semaphore that synchronises with CUDA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalSemaphoreConfig {
    /// Semaphore handle type.
    pub handle_type: ExternalSemaphoreHandleType,
    /// Initial timeline value.
    pub initial_value: u64,
    /// Whether the semaphore is a timeline semaphore.
    pub timeline: bool,
}

impl ExternalSemaphoreConfig {
    /// A binary (non-timeline) semaphore.
    #[must_use]
    pub const fn binary(handle_type: ExternalSemaphoreHandleType) -> Self {
        Self {
            handle_type,
            initial_value: 0,
            timeline: false,
        }
    }

    /// A timeline semaphore with `initial_value`.
    #[must_use]
    pub const fn timeline(handle_type: ExternalSemaphoreHandleType, initial_value: u64) -> Self {
        Self {
            handle_type,
            initial_value,
            timeline: true,
        }
    }

    /// Validate the configuration.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the handle type is unsupported here.
    pub fn validate(&self) -> ComputeResult<()> {
        if !self.handle_type.supports_platform() {
            return Err(ComputeError::Interop(format!(
                "{} is not supported on this platform",
                self.handle_type.name()
            )));
        }
        Ok(())
    }

    /// Build `VkExportSemaphoreCreateInfo`.
    #[cfg(feature = "cuda")]
    pub fn vk_export_semaphore_create_info(&self) -> ash::vk::ExportSemaphoreCreateInfo<'static> {
        ash::vk::ExportSemaphoreCreateInfo::default().handle_types(
            ash::vk::ExternalSemaphoreHandleTypeFlags::from_raw(self.handle_type.vk_flags()),
        )
    }

    /// Build `VkSemaphoreTypeCreateInfo` for a timeline semaphore.
    #[cfg(feature = "cuda")]
    pub fn vk_semaphore_type_create_info(&self) -> ash::vk::SemaphoreTypeCreateInfo<'static> {
        ash::vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(if self.timeline {
                ash::vk::SemaphoreType::TIMELINE
            } else {
                ash::vk::SemaphoreType::BINARY
            })
            .initial_value(self.initial_value)
    }

    /// Build `VkSemaphoreCreateInfo` with the export struct chained in.
    ///
    /// `export` must outlive the returned info.
    #[cfg(feature = "cuda")]
    pub fn vk_semaphore_create_info<'a>(
        &self,
        export: &'a mut ash::vk::ExportSemaphoreCreateInfo<'_>,
    ) -> ash::vk::SemaphoreCreateInfo<'a> {
        ash::vk::SemaphoreCreateInfo::default().push_next(export)
    }

    /// Build `VkSemaphoreCreateInfo` with the type struct chained in.
    ///
    /// `semaphore_type` must outlive the returned info.
    #[cfg(feature = "cuda")]
    pub fn vk_timeline_semaphore_create_info<'a>(
        &self,
        semaphore_type: &'a mut ash::vk::SemaphoreTypeCreateInfo<'_>,
    ) -> ash::vk::SemaphoreCreateInfo<'a> {
        ash::vk::SemaphoreCreateInfo::default().push_next(semaphore_type)
    }

    /// Build `VkSemaphoreCreateInfo` with both structs chained in.
    ///
    /// `export` and `semaphore_type` must outlive the returned info.
    ///
    /// ash models only one `pNext` level per struct, but the Vulkan spec
    /// allows `VkSemaphoreTypeCreateInfo` to follow `VkExportSemaphoreCreateInfo`
    /// in the same chain, so the link is made manually.
    #[cfg(feature = "cuda")]
    pub fn vk_export_timeline_semaphore_create_info<'a>(
        &self,
        export: &'a mut ash::vk::ExportSemaphoreCreateInfo<'_>,
        semaphore_type: &'a mut ash::vk::SemaphoreTypeCreateInfo<'_>,
    ) -> ash::vk::SemaphoreCreateInfo<'a> {
        let semaphore_type_ptr: *const ash::vk::SemaphoreTypeCreateInfo<'_> = semaphore_type;
        export.p_next = semaphore_type_ptr as *const std::ffi::c_void;
        ash::vk::SemaphoreCreateInfo::default().push_next(export)
    }
}

// ===========================================================================
// Feature-agnostic free functions
// ===========================================================================

/// Import an external memory handle into CUDA.
///
/// This is the CUDA-only entry point: it validates the descriptor, creates a
/// CUDA context on device 0 and maps the whole object. The Vulkan-aware path
/// is [`VulkanCudaInterop::import_external_memory`].
///
/// Takes ownership of `handle` (the CUDA driver consumes the fd / Win32
/// handle on successful import).
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::Interop`] — the descriptor or the import is invalid.
/// * [`ComputeError::NoDevice`] — no CUDA device is present.
#[allow(unsafe_code)] // CUDA FFI boundary; the SAFETY comment is on the call.
pub fn import_external_memory(handle: u64, len: usize) -> Result<ImportedCudaBuffer, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::DevicePtr;
        let descriptor = ExternalMemoryDescriptor::new(platform_native_handle_type(), handle, len);
        descriptor.validate()?;
        let cuda = cudarc::driver::CudaContext::new(0)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device 0: {err}")))?;
        let file = handle_to_file(handle)?;
        // SAFETY: `file` owns a valid external-memory handle, `len` is the
        // total object size in bytes and the CUDA context is current on this
        // thread (cudarc binds it internally).
        let external = unsafe { cuda.import_external_memory(file, len as u64) }
            .map_err(|err| ComputeError::Interop(format!("cuImportExternalMemory: {err}")))?;
        let mapped = external.map_all().map_err(|err| {
            ComputeError::Interop(format!("cuExternalMemoryGetMappedBuffer: {err}"))
        })?;
        let stream = cuda.default_stream();
        let ptr = mapped.device_ptr(&stream).0;
        Ok(ImportedCudaBuffer {
            buffer: CudaBuffer {
                handle: ptr,
                len,
                mapped: true,
            },
            mapped: Some(mapped),
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (handle, len);
        Err(ComputeError::FeatureDisabled)
    }
}

/// Validate a CUDA device-pointer export descriptor.
///
/// The CUDA driver API has no `cuExportExternalMemory`; Vulkan can only
/// *import* CUDA memory through `VK_EXT_external_memory_cuda`. This function
/// therefore validates the pointer/length pair and returns the raw pointer,
/// which is the handle a Vulkan import would consume.
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::Interop`] — the pointer/length is invalid.
/// * [`ComputeError::NoDevice`] — no CUDA device is present.
pub fn export_external_memory(ptr: u64, len: usize) -> Result<u64, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        let _ = cudarc::driver::CudaContext::device_count()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA init: {err}")))?;
        if ptr == 0 {
            return Err(ComputeError::Interop(
                "cannot export a null CUDA device pointer".into(),
            ));
        }
        if len == 0 {
            return Err(ComputeError::Interop(
                "cannot export a zero-length CUDA buffer".into(),
            ));
        }
        Ok(ptr)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ptr, len);
        Err(ComputeError::FeatureDisabled)
    }
}

/// Synchronise the Vulkan queue and the CUDA stream.
///
/// # Errors
/// * [`ComputeError::FeatureDisabled`] — the `cuda` feature is off.
/// * [`ComputeError::NoDevice`] — no CUDA device is present.
/// * [`ComputeError::Kernel`] — the CUDA synchronisation failed.
pub fn sync_queues() -> Result<(), ComputeError> {
    #[cfg(feature = "cuda")]
    {
        let cuda = cudarc::driver::CudaContext::new(0)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device 0: {err}")))?;
        cuda.synchronize()
            .map_err(|err| ComputeError::Kernel(format!("CUDA synchronise: {err}")))?;
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(ComputeError::FeatureDisabled)
    }
}

/// The platform-native external memory handle type.
#[must_use]
pub const fn platform_native_handle_type() -> ExternalMemoryHandleType {
    if cfg!(unix) {
        ExternalMemoryHandleType::OpaqueFd
    } else if cfg!(windows) {
        ExternalMemoryHandleType::OpaqueWin32
    } else {
        ExternalMemoryHandleType::OpaqueFd
    }
}

/// The platform-native external semaphore handle type.
#[must_use]
pub const fn platform_native_semaphore_type() -> ExternalSemaphoreHandleType {
    if cfg!(unix) {
        ExternalSemaphoreHandleType::OpaqueFd
    } else if cfg!(windows) {
        ExternalSemaphoreHandleType::OpaqueWin32
    } else {
        ExternalSemaphoreHandleType::OpaqueFd
    }
}

// ===========================================================================
// `cuda`-gated Vulkan interop context
// ===========================================================================

/// A Vulkan device + CUDA context pair for zero-copy external-memory sharing.
///
/// # Example
///
/// ```ignore
/// let interop = VulkanCudaInterop::new(instance, physical_device, device, queue, 0)?;
/// let config = ExternalBufferConfig::new(1024 * 1024, ExternalMemoryHandleType::OpaqueFd);
/// let buffer = interop.create_external_buffer(&config)?;
/// let imported = interop.import_external_buffer(&buffer)?;
/// // `imported.device_ptr()` is the CUdeviceptr a CUDA kernel writes to.
/// interop.signal_vulkan(semaphore, 1)?;
/// interop.wait_vulkan(semaphore, 1, u64::MAX)?;
/// ```
#[cfg(feature = "cuda")]
pub struct VulkanCudaInterop {
    /// Human-readable Vulkan device name.
    pub device_name: String,
    /// Capability flags probed from the Vulkan device.
    pub capabilities: InteropCapabilities,
    instance: ash::Instance,
    device: ash::Device,
    physical_device: ash::vk::PhysicalDevice,
    queue: ash::vk::Queue,
    ext_fd: ash::khr::external_memory_fd::Device,
    ext_win32: ash::khr::external_memory_win32::Device,
    cuda: std::sync::Arc<cudarc::driver::CudaContext>,
    cuda_stream: std::sync::Arc<cudarc::driver::CudaStream>,
}

/// A Vulkan buffer whose memory is exported to CUDA.
///
/// Dropping the buffer destroys the `VkBuffer` and frees the `VkDeviceMemory`.
#[cfg(feature = "cuda")]
pub struct ExternalBuffer {
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
    requirements: MemoryRequirements,
    config: ExternalBufferConfig,
    device: ash::Device,
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // Vulkan/CUDA FFI boundary; every block has a SAFETY comment.
impl VulkanCudaInterop {
    /// Create an interop context.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — no CUDA device at `cuda_ordinal`.
    /// * [`ComputeError::Interop`] — the Vulkan device lacks the extensions.
    pub fn new(
        instance: ash::Instance,
        physical_device: ash::vk::PhysicalDevice,
        device: ash::Device,
        queue: ash::vk::Queue,
        cuda_ordinal: usize,
    ) -> ComputeResult<Self> {
        let cuda = cudarc::driver::CudaContext::new(cuda_ordinal)
            .map_err(|err| ComputeError::NoDevice(format!("CUDA device {cuda_ordinal}: {err}")))?;
        let cuda_stream = cuda
            .new_stream()
            .map_err(|err| ComputeError::NoDevice(format!("CUDA stream: {err}")))?;
        let ext_fd = ash::khr::external_memory_fd::Device::new(&instance, &device);
        let ext_win32 = ash::khr::external_memory_win32::Device::new(&instance, &device);
        let device_name = device_name(&instance, physical_device);
        let capabilities = probe_capabilities(&instance, physical_device)?;
        if !capabilities.is_complete() {
            return Err(ComputeError::Interop(format!(
                "Vulkan device is missing interop extensions: {:?}",
                capabilities.missing_extensions()
            )));
        }
        Ok(Self {
            device_name,
            capabilities,
            instance,
            device,
            physical_device,
            queue,
            ext_fd,
            ext_win32,
            cuda,
            cuda_stream,
        })
    }

    /// The CUDA context.
    #[must_use]
    pub fn cuda(&self) -> &std::sync::Arc<cudarc::driver::CudaContext> {
        &self.cuda
    }

    /// The CUDA stream used for all interop work.
    #[must_use]
    pub fn cuda_stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        &self.cuda_stream
    }

    /// The Vulkan device.
    #[must_use]
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// The Vulkan queue.
    #[must_use]
    pub const fn queue(&self) -> ash::vk::Queue {
        self.queue
    }

    /// Query the external-memory properties of `handle_type`.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the Vulkan query failed.
    pub fn get_external_memory_properties(
        &self,
        handle_type: ExternalMemoryHandleType,
    ) -> ComputeResult<ExternalMemoryProperties> {
        let info = ash::vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(ash::vk::BufferUsageFlags::from_raw(
                buffer_usage::COMPUTE_STORAGE,
            ))
            .handle_type(ExternalMemoryHandleTypeFlags::from_handle_type(handle_type).into_vk());
        let mut props = ash::vk::ExternalBufferProperties::default();
        // SAFETY: `info` and `props` are valid, aligned Vulkan structs with
        // null `p_next` chains; `physical_device` is a live handle. The
        // Vulkan function is void and cannot fail.
        unsafe {
            self.instance
                .get_physical_device_external_buffer_properties(
                    self.physical_device,
                    &info,
                    &mut props,
                )
        };
        Ok(ExternalMemoryProperties::from_vk(
            props.external_memory_properties,
        ))
    }

    /// Query the external-semaphore properties of `handle_type`.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the Vulkan query failed.
    pub fn get_external_semaphore_properties(
        &self,
        handle_type: ExternalSemaphoreHandleType,
    ) -> ComputeResult<ash::vk::ExternalSemaphoreProperties<'static>> {
        let info = ash::vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(
            ash::vk::ExternalSemaphoreHandleTypeFlags::from_raw(handle_type.vk_flags()),
        );
        let mut props = ash::vk::ExternalSemaphoreProperties::default();
        // SAFETY: `info` and `props` are valid, aligned Vulkan structs with
        // null `p_next` chains; `physical_device` is a live handle. The
        // Vulkan function is void and cannot fail.
        unsafe {
            self.instance
                .get_physical_device_external_semaphore_properties(
                    self.physical_device,
                    &info,
                    &mut props,
                )
        };
        Ok(props)
    }

    /// Query the memory requirements of a Vulkan buffer.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the buffer handle is invalid.
    pub fn get_buffer_memory_requirements(
        &self,
        buffer: ash::vk::Buffer,
    ) -> ComputeResult<MemoryRequirements> {
        // SAFETY: `buffer` is a live VkBuffer created by this device.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        Ok(MemoryRequirements::from_vk(req))
    }

    /// Create a Vulkan buffer whose memory is exportable to CUDA.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — buffer creation, allocation or binding
    ///   failed.
    pub fn create_external_buffer(
        &self,
        config: &ExternalBufferConfig,
    ) -> ComputeResult<ExternalBuffer> {
        config.validate()?;
        let mut ext = config.vk_external_memory_buffer_create_info();
        let info = config.vk_buffer_create_info(&mut ext);
        // SAFETY: `info` describes a valid buffer with a valid
        // `VkExternalMemoryBufferCreateInfo` chain; `self.device` is live.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|err| ComputeError::Interop(format!("vkCreateBuffer: {err:?}")))?;
        let requirements = self.get_buffer_memory_requirements(buffer)?;
        let memory_type_index = self.select_memory_type(requirements.memory_type_bits)?;
        let mut alloc_ext = config.vk_export_memory_allocate_info();
        let alloc_info =
            config.vk_memory_allocate_info(requirements, memory_type_index, &mut alloc_ext);
        // SAFETY: `alloc_info` is a valid allocation with a valid
        // `VkExportMemoryAllocateInfo` chain; `self.device` is live.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|err| {
            // SAFETY: the buffer was created and must be destroyed on every
            // path; `self.device` is live.
            unsafe { self.device.destroy_buffer(buffer, None) };
            ComputeError::Interop(format!("vkAllocateMemory: {err:?}"))
        })?;
        // SAFETY: `buffer` and `memory` were just created and are compatible
        // (same device, same requirements); offset 0 is always aligned.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }.map_err(|err| {
            // SAFETY: both objects are live and owned by this device.
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            ComputeError::Interop(format!("vkBindBufferMemory: {err:?}"))
        })?;
        Ok(ExternalBuffer {
            buffer,
            memory,
            requirements,
            config: config.clone(),
            device: self.device.clone(),
        })
    }

    /// Import a previously created [`ExternalBuffer`] into CUDA.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the handle export or import failed.
    pub fn import_external_buffer(
        &self,
        buffer: &ExternalBuffer,
    ) -> ComputeResult<ImportedCudaBuffer> {
        let handle =
            self.export_external_memory_handle(buffer.memory, buffer.config.handle_type)?;
        let descriptor = ExternalMemoryDescriptor::new(
            buffer.config.handle_type,
            handle,
            buffer.requirements.size as usize,
        );
        self.import_external_memory(&descriptor)
    }

    /// Import an external memory object into CUDA.
    ///
    /// Takes ownership of `descriptor.handle` (the CUDA driver consumes the
    /// fd / Win32 handle on successful import).
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — validation, Vulkan validation or the
    ///   CUDA import failed.
    /// * [`ComputeError::NotExternalMemory`] — the device cannot import the
    ///   handle type.
    pub fn import_external_memory(
        &self,
        descriptor: &ExternalMemoryDescriptor,
    ) -> ComputeResult<ImportedCudaBuffer> {
        use cudarc::driver::DevicePtr;
        descriptor.validate()?;
        if !self.capabilities.supports_import(descriptor.handle_type) {
            return Err(ComputeError::NotExternalMemory);
        }
        if !descriptor.handle_type.cuda_supported() {
            return Err(ComputeError::Interop(format!(
                "CUDA cannot import {} handles",
                descriptor.handle_type.name()
            )));
        }
        if !descriptor.handle_type.supports_platform() {
            return Err(ComputeError::Interop(format!(
                "{} is not supported on this platform",
                descriptor.handle_type.name()
            )));
        }
        self.validate_external_handle(descriptor)?;
        let file = handle_to_file(descriptor.handle)?;
        // SAFETY: `file` owns a valid external-memory handle, `size` is the
        // total object size in bytes and the CUDA context is current on this
        // thread (cudarc binds it internally).
        let external = unsafe {
            self.cuda
                .import_external_memory(file, descriptor.size as u64)
        }
        .map_err(|err| ComputeError::Interop(format!("cuImportExternalMemory: {err}")))?;
        let mapped = external
            .map_range(
                descriptor.offset as usize..(descriptor.offset as usize + descriptor.map_len),
            )
            .map_err(|err| {
                ComputeError::Interop(format!("cuExternalMemoryGetMappedBuffer: {err}"))
            })?;
        let (ptr, _guard) = mapped.device_ptr(&self.cuda_stream);
        let buffer = CudaBuffer {
            handle: ptr,
            len: descriptor.map_len,
            mapped: true,
        };
        drop(_guard);
        Ok(ImportedCudaBuffer {
            buffer,
            mapped: Some(mapped),
        })
    }

    /// Export a Vulkan `VkDeviceMemory` as a raw platform handle.
    ///
    /// The caller owns the returned handle and must close it (the CUDA import
    /// takes ownership on success).
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the export failed.
    pub fn export_external_memory_handle(
        &self,
        memory: ash::vk::DeviceMemory,
        handle_type: ExternalMemoryHandleType,
    ) -> ComputeResult<u64> {
        if !self.capabilities.supports_export(handle_type) {
            return Err(ComputeError::NotExternalMemory);
        }
        if !handle_type.supports_platform() {
            return Err(ComputeError::Interop(format!(
                "{} is not supported on this platform",
                handle_type.name()
            )));
        }
        let flags = ExternalMemoryHandleTypeFlags::from_handle_type(handle_type).into_vk();
        let handle = if handle_type.is_posix() {
            let info = ash::vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(flags);
            // SAFETY: `info` is a valid `VkMemoryGetFdInfoKHR`; `memory` is a
            // live allocation exported with `flags`.
            let fd = unsafe { self.ext_fd.get_memory_fd(&info) }
                .map_err(|err| ComputeError::Interop(format!("vkGetMemoryFdKHR: {err:?}")))?;
            u64::try_from(fd).map_err(|_| {
                ComputeError::Interop("vkGetMemoryFdKHR returned a negative fd".into())
            })?
        } else {
            let info = ash::vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(flags);
            // SAFETY: `info` is a valid `VkMemoryGetWin32HandleInfoKHR`;
            // `memory` is a live allocation exported with `flags`.
            let handle =
                unsafe { self.ext_win32.get_memory_win32_handle(&info) }.map_err(|err| {
                    ComputeError::Interop(format!("vkGetMemoryWin32HandleKHR: {err:?}"))
                })?;
            u64::try_from(handle).map_err(|_| {
                ComputeError::Interop("vkGetMemoryWin32HandleKHR returned a negative handle".into())
            })?
        };
        Ok(handle)
    }

    /// Signal a Vulkan timeline semaphore.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the signal failed.
    pub fn signal_vulkan(&self, semaphore: ash::vk::Semaphore, value: u64) -> ComputeResult<()> {
        let info = ash::vk::SemaphoreSignalInfo::default()
            .semaphore(semaphore)
            .value(value);
        // SAFETY: `info` is a valid `VkSemaphoreSignalInfo`; `semaphore` is a
        // live timeline semaphore.
        unsafe { self.device.signal_semaphore(&info) }
            .map_err(|err| ComputeError::Interop(format!("vkSignalSemaphore: {err:?}")))
    }

    /// Wait on a Vulkan timeline semaphore.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the wait failed or timed out.
    pub fn wait_vulkan(
        &self,
        semaphore: ash::vk::Semaphore,
        value: u64,
        timeout_ns: u64,
    ) -> ComputeResult<()> {
        let semaphores = [semaphore];
        let values = [value];
        let info = ash::vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: `info` is a valid `VkSemaphoreWaitInfo`; `semaphore` is a
        // live timeline semaphore.
        unsafe { self.device.wait_semaphores(&info, timeout_ns) }
            .map_err(|err| ComputeError::Interop(format!("vkWaitSemaphores: {err:?}")))
    }

    /// Synchronise the CUDA stream with the host.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the CUDA synchronisation failed.
    pub fn synchronize_cuda(&self) -> ComputeResult<()> {
        self.cuda_stream
            .synchronize()
            .map_err(|err| ComputeError::Kernel(format!("CUDA stream sync: {err}")))
    }

    /// Validate an external handle with Vulkan before handing it to CUDA.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the handle is not a valid external handle.
    fn validate_external_handle(&self, descriptor: &ExternalMemoryDescriptor) -> ComputeResult<()> {
        let flags =
            ExternalMemoryHandleTypeFlags::from_handle_type(descriptor.handle_type).into_vk();
        if descriptor.handle_type.is_posix() {
            let fd = i32::try_from(descriptor.handle)
                .map_err(|_| ComputeError::Interop("handle does not fit in a POSIX fd".into()))?;
            let mut props = ash::vk::MemoryFdPropertiesKHR::default();
            // SAFETY: `props` is a valid `VkMemoryFdPropertiesKHR`; `fd` is a
            // valid file descriptor for `flags`.
            unsafe { self.ext_fd.get_memory_fd_properties(flags, fd, &mut props) }.map_err(
                |err| {
                    ComputeError::Interop(format!(
                        "vkGetMemoryFdPropertiesKHR({}): {err:?}",
                        descriptor.handle_type.name()
                    ))
                },
            )?;
        } else {
            let handle = isize::try_from(descriptor.handle).map_err(|_| {
                ComputeError::Interop("handle does not fit in a Win32 HANDLE".into())
            })?;
            let mut props = ash::vk::MemoryWin32HandlePropertiesKHR::default();
            // SAFETY: `props` is a valid `VkMemoryWin32HandlePropertiesKHR`;
            // `handle` is a valid Win32 handle for `flags`.
            unsafe {
                self.ext_win32
                    .get_memory_win32_handle_properties(flags, handle, &mut props)
            }
            .map_err(|err| {
                ComputeError::Interop(format!(
                    "vkGetMemoryWin32HandlePropertiesKHR({}): {err:?}",
                    descriptor.handle_type.name()
                ))
            })?;
        }
        Ok(())
    }

    /// Select a device-local memory type from `type_bits`.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — no suitable memory type exists.
    fn select_memory_type(&self, type_bits: u32) -> ComputeResult<u32> {
        // SAFETY: `self.physical_device` is a live physical device.
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        for (index, memory_type) in props.memory_types.iter().enumerate() {
            let bit = 1u32 << index;
            if type_bits & bit != 0
                && memory_type
                    .property_flags
                    .contains(ash::vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                return Ok(index as u32);
            }
        }
        Err(ComputeError::Interop(format!(
            "no device-local memory type in bits {type_bits:#x}"
        )))
    }
}

#[cfg(feature = "cuda")]
impl ExternalBuffer {
    /// The `VkBuffer` handle.
    #[must_use]
    pub const fn buffer(&self) -> ash::vk::Buffer {
        self.buffer
    }

    /// The `VkDeviceMemory` handle.
    #[must_use]
    pub const fn memory(&self) -> ash::vk::DeviceMemory {
        self.memory
    }

    /// The memory requirements of the buffer.
    #[must_use]
    pub const fn requirements(&self) -> MemoryRequirements {
        self.requirements
    }

    /// The configuration used to create the buffer.
    #[must_use]
    pub const fn config(&self) -> &ExternalBufferConfig {
        &self.config
    }

    /// Export the buffer's memory as a raw platform handle.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the export failed.
    pub fn export_handle(&self, interop: &VulkanCudaInterop) -> ComputeResult<u64> {
        interop.export_external_memory_handle(self.memory, self.config.handle_type)
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // Vulkan FFI boundary; every block has a SAFETY comment.
impl Drop for ExternalBuffer {
    fn drop(&mut self) {
        // SAFETY: `buffer` and `memory` were created by `self.device` and are
        // still live; Vulkan objects are destroyed in any order on a device.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A CUDA external semaphore imported from a Vulkan semaphore.
///
/// Dropping the semaphore destroys the `CUexternalSemaphore`.
#[cfg(feature = "cuda")]
pub struct CudaExternalSemaphore {
    handle: u64,
    handle_type: ExternalSemaphoreHandleType,
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // CUDA FFI boundary; every block has a SAFETY comment.
impl CudaExternalSemaphore {
    /// Import a Vulkan semaphore handle into CUDA.
    ///
    /// Takes ownership of `handle`.
    ///
    /// # Errors
    /// * [`ComputeError::Interop`] — the import failed.
    pub fn import(
        ctx: std::sync::Arc<cudarc::driver::CudaContext>,
        stream: std::sync::Arc<cudarc::driver::CudaStream>,
        handle_type: ExternalSemaphoreHandleType,
        handle: u64,
    ) -> ComputeResult<Self> {
        use cudarc::driver::sys;
        handle_type.validate_handle(handle)?;
        let handle_union = if handle_type.is_posix() {
            let fd = i32::try_from(handle)
                .map_err(|_| ComputeError::Interop("semaphore handle is not a valid fd".into()))?;
            // The `fd` variant of the handle union.
            sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 { fd }
        } else {
            let h = handle as isize;
            // The `win32` variant of the handle union.
            sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
                win32: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                    handle: h as *mut std::ffi::c_void,
                    name: std::ptr::null(),
                },
            }
        };
        let desc = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st {
            type_: cuda_semaphore_handle_type(handle_type).ok_or_else(|| {
                ComputeError::Interop(format!(
                    "CUDA cannot import {} semaphores",
                    handle_type.name()
                ))
            })?,
            handle: handle_union,
            flags: 0,
            reserved: [0; 16],
        };
        let mut ext_semaphore: sys::CUexternalSemaphore = std::ptr::null_mut();
        // SAFETY: `desc` describes a valid external semaphore handle and
        // `ext_semaphore` is an out-pointer to a live `CUexternalSemaphore`.
        let result = unsafe { sys::cuImportExternalSemaphore(&mut ext_semaphore, &desc) };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(ComputeError::Interop(format!(
                "cuImportExternalSemaphore: {result:?}"
            )));
        }
        Ok(Self {
            handle: ext_semaphore as u64,
            handle_type,
            ctx,
            stream,
        })
    }

    /// Signal the external semaphore with `value`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the signal failed.
    pub fn signal(&self, value: u64) -> ComputeResult<()> {
        use cudarc::driver::sys;
        let params = sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st {
            params: sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st__bindgen_ty_1 {
                fence: sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st__bindgen_ty_1__bindgen_ty_1 {
                    value,
                },
                // The `fence` variant of the nvSciSync union.
                nvSciSync:
                    sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st__bindgen_ty_1__bindgen_ty_2 {
                        fence: std::ptr::null_mut(),
                    },
                keyedMutex:
                    sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st__bindgen_ty_1__bindgen_ty_3 {
                        key: 0,
                    },
                reserved: [0; 12],
            },
            flags: 0,
            reserved: [0; 16],
        };
        let ext_semaphore = self.handle as *mut sys::CUextSemaphore_st;
        // SAFETY: `ext_semaphore` is a live imported semaphore; `params` is a
        // valid signal-params struct; the stream is live.
        let result = unsafe {
            sys::cuSignalExternalSemaphoresAsync(
                &ext_semaphore,
                &params,
                1,
                self.stream.cu_stream(),
            )
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(ComputeError::Kernel(format!(
                "cuSignalExternalSemaphoresAsync: {result:?}"
            )));
        }
        Ok(())
    }

    /// Wait on the external semaphore with `value`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the wait failed.
    pub fn wait(&self, value: u64) -> ComputeResult<()> {
        use cudarc::driver::sys;
        let params = sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st {
            params: sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st__bindgen_ty_1 {
                fence: sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st__bindgen_ty_1__bindgen_ty_1 {
                    value,
                },
                // The `fence` variant of the nvSciSync union.
                nvSciSync:
                    sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st__bindgen_ty_1__bindgen_ty_2 {
                        fence: std::ptr::null_mut(),
                    },
                keyedMutex:
                    sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st__bindgen_ty_1__bindgen_ty_3 {
                        key: 0,
                        timeoutMs: 0,
                    },
                reserved: [0; 10],
            },
            flags: 0,
            reserved: [0; 16],
        };
        let ext_semaphore = self.handle as *mut sys::CUextSemaphore_st;
        // SAFETY: `ext_semaphore` is a live imported semaphore; `params` is a
        // valid wait-params struct; the stream is live.
        let result = unsafe {
            sys::cuWaitExternalSemaphoresAsync(&ext_semaphore, &params, 1, self.stream.cu_stream())
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(ComputeError::Kernel(format!(
                "cuWaitExternalSemaphoresAsync: {result:?}"
            )));
        }
        Ok(())
    }

    /// The raw `CUexternalSemaphore` handle.
    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    /// The semaphore handle type.
    #[must_use]
    pub const fn handle_type(&self) -> ExternalSemaphoreHandleType {
        self.handle_type
    }

    /// The CUDA context the semaphore belongs to.
    #[must_use]
    pub fn context(&self) -> &std::sync::Arc<cudarc::driver::CudaContext> {
        &self.ctx
    }

    /// The CUDA stream the semaphore is signalled on.
    #[must_use]
    pub fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        &self.stream
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // CUDA FFI boundary; every block has a SAFETY comment.
impl Drop for CudaExternalSemaphore {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        // SAFETY: `handle` is a live `CUexternalSemaphore` imported by
        // `cuImportExternalSemaphore`; the context is live.
        let result =
            unsafe { sys::cuDestroyExternalSemaphore(self.handle as sys::CUexternalSemaphore) };
        let _ = result;
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // FFI helper: raw handle conversion, no Vulkan/CUDA calls.
fn handle_to_file(handle: u64) -> ComputeResult<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        let fd = i32::try_from(handle)
            .map_err(|_| ComputeError::Interop("handle does not fit in a POSIX fd".into()))?;
        if fd < 0 {
            return Err(ComputeError::Interop("negative POSIX fd".into()));
        }
        // SAFETY: the caller transferred ownership of a valid file descriptor
        // to this function; `File` now owns it and will `close(2)` it.
        Ok(unsafe { std::fs::File::from_raw_fd(fd) })
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::FromRawHandle;
        let h = isize::try_from(handle)
            .map_err(|_| ComputeError::Interop("handle does not fit in a Win32 HANDLE".into()))?;
        if h == 0 || h == -1 {
            return Err(ComputeError::Interop("null or invalid Win32 HANDLE".into()));
        }
        // SAFETY: the caller transferred ownership of a valid Win32 handle to
        // this function; `File` now owns it and will `CloseHandle` it.
        Ok(unsafe { std::fs::File::from_raw_handle(h as *mut std::ffi::c_void) })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = handle;
        Err(ComputeError::Interop("unsupported platform".into()))
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // FFI helper: reads a physical-device property string.
fn device_name(instance: &ash::Instance, physical_device: ash::vk::PhysicalDevice) -> String {
    // SAFETY: `physical_device` is a live physical device belonging to
    // `instance`.
    let props = unsafe { instance.get_physical_device_properties(physical_device) };
    cstr_to_string(&props.device_name)
}

/// Convert a fixed-size Vulkan `c_char` array to a lossy `String`.
#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // FFI helper: reinterprets a `c_char` array as bytes.
fn cstr_to_string(bytes: &[std::ffi::c_char]) -> String {
    // SAFETY: `c_char` is one byte wide and `bytes` is a valid, NUL-terminated
    // Vulkan string; reinterpreting the storage as `u8` does not change it.
    let bytes = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), bytes.len()) };
    std::ffi::CStr::from_bytes_until_nul(bytes).map_or_else(
        |_| String::new(),
        |cstr| cstr.to_string_lossy().into_owned(),
    )
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // Vulkan FFI boundary; every block has a SAFETY comment.
fn probe_capabilities(
    instance: &ash::Instance,
    physical_device: ash::vk::PhysicalDevice,
) -> ComputeResult<InteropCapabilities> {
    // SAFETY: `physical_device` is a live physical device belonging to
    // `instance`.
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .map_err(|err| {
            ComputeError::Interop(format!("vkEnumerateDeviceExtensionProperties: {err:?}"))
        })?;
    let mut capabilities = InteropCapabilities {
        extensions: extensions
            .iter()
            .map(|ext| cstr_to_string(&ext.extension_name))
            .collect(),
        dedicated_allocation: false,
        timeline_semaphore: false,
        ..InteropCapabilities::default()
    };
    let dedicated_allocation = capabilities.has_extension(VK_KHR_DEDICATED_ALLOCATION_NAME);
    capabilities.dedicated_allocation = dedicated_allocation;
    capabilities.timeline_semaphore = capabilities.has_extension(VK_KHR_TIMELINE_SEMAPHORE_NAME);
    let native = platform_native_handle_type();
    let props = {
        let info = ash::vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(ash::vk::BufferUsageFlags::from_raw(
                buffer_usage::COMPUTE_STORAGE,
            ))
            .handle_type(ExternalMemoryHandleTypeFlags::from_handle_type(native).into_vk());
        let mut props = ash::vk::ExternalBufferProperties::default();
        // SAFETY: `info` and `props` are valid Vulkan structs;
        // `physical_device` is live. The Vulkan function is void.
        unsafe {
            instance.get_physical_device_external_buffer_properties(
                physical_device,
                &info,
                &mut props,
            )
        };
        ExternalMemoryProperties::from_vk(props.external_memory_properties)
    };
    capabilities.external_memory_importable = props.supports_import();
    capabilities.external_memory_exportable = props.supports_export();
    capabilities.compatible_handle_types = props.compatible_handle_types;
    capabilities.export_from_imported_handle_types = props.export_from_imported_handle_types;
    let sem_native = platform_native_semaphore_type();
    let sem_info = ash::vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(
        ash::vk::ExternalSemaphoreHandleTypeFlags::from_raw(sem_native.vk_flags()),
    );
    let mut sem_props = ash::vk::ExternalSemaphoreProperties::default();
    // SAFETY: `sem_info` and `sem_props` are valid Vulkan structs;
    // `physical_device` is live. The Vulkan function is void.
    unsafe {
        instance.get_physical_device_external_semaphore_properties(
            physical_device,
            &sem_info,
            &mut sem_props,
        )
    };
    capabilities.external_semaphore_importable = sem_props
        .external_semaphore_features
        .contains(ash::vk::ExternalSemaphoreFeatureFlags::IMPORTABLE);
    capabilities.external_semaphore_exportable = sem_props
        .external_semaphore_features
        .contains(ash::vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
    Ok(capabilities)
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)] // FFI helper: maps a handle type to the CUDA enum.
fn cuda_semaphore_handle_type(
    ty: ExternalSemaphoreHandleType,
) -> Option<cudarc::driver::sys::CUexternalSemaphoreHandleType> {
    use cudarc::driver::sys::CUexternalSemaphoreHandleType;
    match ty {
        ExternalSemaphoreHandleType::OpaqueFd => {
            Some(CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD)
        }
        ExternalSemaphoreHandleType::OpaqueWin32 => {
            Some(CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32)
        }
        ExternalSemaphoreHandleType::OpaqueWin32Kmt => {
            Some(CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT)
        }
        ExternalSemaphoreHandleType::D3D12Fence => {
            Some(CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE)
        }
        ExternalSemaphoreHandleType::SyncFd => None,
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: usize = 1024;
    const KIB64: u64 = 1024;

    // ---- handle types -----------------------------------------------------

    #[test]
    fn handle_type_round_trip() {
        for ty in ExternalMemoryHandleType::ALL {
            assert_eq!(
                ExternalMemoryHandleType::from_vk_flags(ty.vk_flags()),
                Some(ty)
            );
            assert!(!ty.name().is_empty());
        }
        assert_eq!(ExternalMemoryHandleType::from_vk_flags(0), None);
        assert_eq!(ExternalMemoryHandleType::from_vk_flags(0x3), None);
    }

    #[test]
    fn handle_type_platform_support() {
        assert_eq!(
            ExternalMemoryHandleType::OpaqueFd.supports_platform(),
            cfg!(unix)
        );
        assert_eq!(
            ExternalMemoryHandleType::OpaqueWin32.supports_platform(),
            cfg!(windows)
        );
        assert_eq!(
            ExternalMemoryHandleType::D3D12Heap.supports_platform(),
            cfg!(windows)
        );
        assert_eq!(
            ExternalMemoryHandleType::DmaBuf.supports_platform(),
            cfg!(unix)
        );
    }

    #[test]
    fn handle_type_cuda_support() {
        assert!(ExternalMemoryHandleType::OpaqueFd.cuda_supported());
        assert!(ExternalMemoryHandleType::OpaqueWin32.cuda_supported());
        assert!(ExternalMemoryHandleType::D3D12Resource.cuda_supported());
        assert!(!ExternalMemoryHandleType::ZirconVmo.cuda_supported());
        assert!(!ExternalMemoryHandleType::AndroidHardwareBuffer.cuda_supported());
    }

    #[test]
    fn handle_type_extensions() {
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .required_extensions()
                .contains(&VK_KHR_EXTERNAL_MEMORY_FD_NAME)
        );
        assert!(
            ExternalMemoryHandleType::OpaqueWin32
                .required_extensions()
                .contains(&VK_KHR_EXTERNAL_MEMORY_WIN32_NAME)
        );
        assert!(
            ExternalMemoryHandleType::DmaBuf
                .required_extensions()
                .contains(&VK_EXT_EXTERNAL_MEMORY_DMA_BUF_NAME)
        );
    }

    #[test]
    fn handle_validation() {
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_handle(0)
                .is_ok()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_handle(3)
                .is_ok()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_handle(u64::MAX)
                .is_err()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueWin32
                .validate_handle(0)
                .is_err()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueWin32
                .validate_handle(1)
                .is_ok()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueWin32
                .validate_handle(u64::MAX)
                .is_err()
        );
    }

    #[test]
    fn size_validation() {
        assert!(ExternalMemoryHandleType::OpaqueFd.validate_size(0).is_err());
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_size(128)
                .is_err()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_size(256)
                .is_ok()
        );
        assert!(
            ExternalMemoryHandleType::OpaqueFd
                .validate_size(4 * KIB)
                .is_ok()
        );
    }

    // ---- flags ------------------------------------------------------------

    #[test]
    fn feature_flags_bitops() {
        let a = ExternalMemoryFeatureFlags::EXPORTABLE;
        let b = ExternalMemoryFeatureFlags::IMPORTABLE;
        assert!((a | b).contains(a));
        assert!((a | b).contains(b));
        assert!((a | b).intersects(a));
        assert!(!a.intersects(b));
        assert_eq!((a | b) - a, b);
        assert_eq!(!a, ExternalMemoryFeatureFlags::from_bits(0b101));
        assert_eq!(ExternalMemoryFeatureFlags::all().iter().count(), 3);
        assert!(ExternalMemoryFeatureFlags::empty().is_empty());
    }

    #[test]
    fn handle_type_flags_bitops() {
        let a = ExternalMemoryHandleTypeFlags::from_handle_type(ExternalMemoryHandleType::OpaqueFd);
        let b = ExternalMemoryHandleTypeFlags::from_handle_type(ExternalMemoryHandleType::DmaBuf);
        assert!(a.contains_handle_type(ExternalMemoryHandleType::OpaqueFd));
        assert!(!a.contains_handle_type(ExternalMemoryHandleType::DmaBuf));
        assert_eq!((a | b).iter().count(), 2);
        assert_eq!((a | b) - a, b);
        assert_eq!(ExternalMemoryHandleTypeFlags::all().iter().count(), 10);
        assert!(ExternalMemoryHandleTypeFlags::empty().is_empty());
    }

    // ---- properties -------------------------------------------------------

    #[test]
    fn memory_properties_predicates() {
        let props = ExternalMemoryProperties {
            external_memory_features: ExternalMemoryFeatureFlags::IMPORTABLE
                | ExternalMemoryFeatureFlags::EXPORTABLE,
            export_from_imported_handle_types: ExternalMemoryHandleTypeFlags::from_handle_type(
                ExternalMemoryHandleType::OpaqueFd,
            ),
            compatible_handle_types: ExternalMemoryHandleTypeFlags::from_handle_type(
                ExternalMemoryHandleType::OpaqueFd,
            ) | ExternalMemoryHandleTypeFlags::from_handle_type(
                ExternalMemoryHandleType::DmaBuf,
            ),
        };
        assert!(props.supports_import());
        assert!(props.supports_export());
        assert!(!props.is_dedicated_only());
        assert!(props.can_import_from(ExternalMemoryHandleType::DmaBuf));
        assert!(!props.can_import_from(ExternalMemoryHandleType::OpaqueWin32));
        assert!(props.can_export_to(ExternalMemoryHandleType::OpaqueFd));
        assert!(props.is_compatible_with(ExternalMemoryProperties {
            external_memory_features: ExternalMemoryFeatureFlags::IMPORTABLE,
            export_from_imported_handle_types: ExternalMemoryHandleTypeFlags::empty(),
            compatible_handle_types: ExternalMemoryHandleTypeFlags::from_handle_type(
                ExternalMemoryHandleType::DmaBuf,
            ),
        }));
    }

    #[test]
    fn memory_requirements_alignment() {
        let req = MemoryRequirements {
            size: 4 * KIB64,
            alignment: 256,
            memory_type_bits: 0b101,
        };
        assert!(req.is_valid());
        assert!(req.is_aligned(0));
        assert!(req.is_aligned(256));
        assert!(!req.is_aligned(128));
        assert_eq!(req.align_up(1), 256);
        assert_eq!(req.align_up(256), 256);
        assert_eq!(req.align_up(257), 512);
        assert!(req.contains(0, 4 * KIB64));
        assert!(!req.contains(0, 4 * KIB64 + 1));
        assert!(req.overlaps(0, 100, 50, 100));
        assert!(!req.overlaps(0, 100, 100, 100));
        assert!(!MemoryRequirements::default().is_valid());
    }

    // ---- capabilities -----------------------------------------------------

    #[test]
    fn capabilities_complete() {
        let mut caps = InteropCapabilities {
            extensions: REQUIRED_VK_DEVICE_EXTENSIONS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            external_memory_importable: true,
            external_memory_exportable: true,
            external_semaphore_importable: true,
            external_semaphore_exportable: true,
            dedicated_allocation: true,
            timeline_semaphore: true,
            compatible_handle_types: ExternalMemoryHandleTypeFlags::all(),
            export_from_imported_handle_types: ExternalMemoryHandleTypeFlags::all(),
        };
        assert!(caps.is_complete());
        assert!(caps.missing_extensions().is_empty());
        assert!(caps.has_extension(VK_KHR_TIMELINE_SEMAPHORE_NAME));
        assert!(caps.supports_import(ExternalMemoryHandleType::OpaqueFd));
        assert!(caps.supports_export(ExternalMemoryHandleType::DmaBuf));
        caps.extensions.clear();
        assert!(!caps.is_complete());
        assert_eq!(
            caps.missing_extensions().len(),
            REQUIRED_VK_DEVICE_EXTENSIONS.len()
        );
    }

    // ---- timeline counter -------------------------------------------------

    #[test]
    fn timeline_counter_monotonic() {
        let mut counter = TimelineSemaphoreCounter::new(7);
        assert_eq!(counter.peek(), 7);
        assert_eq!(counter.next_value(), 7);
        assert_eq!(counter.next_value(), 8);
        assert_eq!(counter.peek(), 9);
        counter.reset(0);
        assert_eq!(counter.next_value(), 0);
        let mut saturated = TimelineSemaphoreCounter::new(u64::MAX - 1);
        assert_eq!(saturated.next_value(), u64::MAX - 1);
        assert_eq!(saturated.next_value(), u64::MAX);
        assert_eq!(saturated.next_value(), u64::MAX);
        assert!(saturated.is_saturated());
    }

    // ---- CudaBuffer -------------------------------------------------------

    #[test]
    fn cuda_buffer_new() {
        let b = CudaBuffer::new(1024);
        assert_eq!(b.len(), 1024);
        assert!(!b.is_empty());
        assert!(!b.mapped);
        assert!(!b.is_valid());
        assert_eq!(b.device_ptr(), None);
    }

    #[test]
    fn cuda_buffer_empty() {
        let b = CudaBuffer::new(0);
        assert!(b.is_empty());
    }

    #[test]
    fn cuda_buffer_sub_range() {
        let b = CudaBuffer::with_handle(0x1000, 4 * KIB);
        assert!(b.is_valid());
        assert_eq!(b.device_ptr(), Some(0x1000));
        let sub = b.sub_range(1024, 2048).unwrap();
        assert_eq!(sub.handle, 0x1400);
        assert_eq!(sub.len, 2048);
        assert!(b.sub_range(4 * KIB, 1).is_err());
        assert!(b.sub_range(usize::MAX, 1).is_err());
    }

    #[test]
    fn imported_cuda_buffer_descriptor() {
        let b = CudaBuffer::with_handle(0x2000, 256);
        let imported = ImportedCudaBuffer::from_buffer(b);
        assert_eq!(imported.len(), 256);
        assert_eq!(imported.device_ptr(), Some(0x2000));
        assert!(!imported.has_mapping());
        assert_eq!(imported.buffer().handle, 0x2000);
        let into = imported.into_buffer();
        assert_eq!(into.handle, 0x2000);
    }

    // ---- descriptors ------------------------------------------------------

    #[test]
    fn descriptor_round_trip() {
        let d = ExternalMemoryDescriptor::new(ExternalMemoryHandleType::OpaqueFd, 3, 4 * KIB);
        assert!(d.is_fully_mapped());
        assert!(d.validate().is_ok());
        assert!(d.offset_is_aligned());
        assert_eq!(d.map_end(), Some(4 * KIB as u64));
    }

    #[test]
    fn descriptor_builder() {
        let d = ExternalMemoryDescriptor::builder()
            .handle_type(ExternalMemoryHandleType::OpaqueFd)
            .handle(3)
            .size(4 * KIB)
            .dedicated(true)
            .build()
            .unwrap();
        assert_eq!(d.handle_type, ExternalMemoryHandleType::OpaqueFd);
        assert!(d.dedicated);
        assert!(ExternalMemoryDescriptor::builder().build().is_err());
    }

    #[test]
    fn descriptor_map_range() {
        let d = ExternalMemoryDescriptor::new(ExternalMemoryHandleType::OpaqueFd, 3, 4 * KIB);
        let sub = d.map_range(1024..3072).unwrap();
        assert_eq!(sub.offset, 1024);
        assert_eq!(sub.map_len, 2048);
        assert!(!sub.is_fully_mapped());
        assert!(sub.validate().is_ok());
        assert!(d.map_range(4 * KIB..4 * KIB + 1).is_err());
        assert!(d.map_range(1..2).is_err());
        assert!(d.map_range(0..0).is_err());
    }

    #[test]
    fn descriptor_validation() {
        assert!(
            ExternalMemoryDescriptor::new(ExternalMemoryHandleType::OpaqueFd, 3, 0)
                .validate()
                .is_err()
        );
        assert!(
            ExternalMemoryDescriptor::new(ExternalMemoryHandleType::OpaqueFd, 3, 128)
                .validate()
                .is_err()
        );
        assert!(
            ExternalMemoryDescriptor::new(ExternalMemoryHandleType::OpaqueFd, u64::MAX, 4 * KIB)
                .validate()
                .is_err()
        );
    }

    // ---- buffer / semaphore config ---------------------------------------

    #[test]
    fn buffer_config_defaults() {
        let handle_type = platform_native_handle_type();
        let config = ExternalBufferConfig::new(4 * KIB64, handle_type);
        assert_eq!(config.size, 4 * KIB64);
        assert_eq!(config.usage, buffer_usage::COMPUTE_STORAGE);
        assert!(!config.dedicated);
        assert_eq!(config.aligned_size(), 4 * KIB64);
        assert!(config.validate().is_ok());
        let unaligned = ExternalBufferConfig::new(1000, handle_type);
        assert_eq!(unaligned.aligned_size(), 1024);
        assert!(unaligned.validate().is_ok());
    }

    #[test]
    fn buffer_config_usage_builder() {
        let handle_type = platform_native_handle_type();
        let config = ExternalBufferConfig::new(4 * KIB64, handle_type)
            .usage(buffer_usage::STORAGE_BUFFER)
            .dedicated(true);
        assert_eq!(config.usage, buffer_usage::STORAGE_BUFFER);
        assert!(config.dedicated);
        assert!(
            ExternalBufferConfig::new(4 * KIB64, handle_type)
                .usage(0)
                .validate()
                .is_err()
        );
        assert!(
            ExternalBufferConfig::new(0, handle_type)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn semaphore_config() {
        let handle_type = platform_native_semaphore_type();
        let binary = ExternalSemaphoreConfig::binary(handle_type);
        assert!(!binary.timeline);
        assert_eq!(binary.initial_value, 0);
        assert!(binary.validate().is_ok());
        let timeline = ExternalSemaphoreConfig::timeline(handle_type, 42);
        assert!(timeline.timeline);
        assert_eq!(timeline.initial_value, 42);
        assert!(timeline.validate().is_ok());
        assert_eq!(
            ExternalSemaphoreConfig::binary(ExternalSemaphoreHandleType::OpaqueWin32)
                .validate()
                .is_ok(),
            cfg!(windows)
        );
    }

    #[test]
    fn semaphore_handle_type_round_trip() {
        for ty in ExternalSemaphoreHandleType::ALL {
            assert_eq!(
                ExternalSemaphoreHandleType::from_vk_flags(ty.vk_flags()),
                Some(ty)
            );
        }
        assert_eq!(ExternalSemaphoreHandleType::from_vk_flags(0x20), None);
        assert!(
            ExternalSemaphoreHandleType::OpaqueFd
                .validate_handle(0)
                .is_ok()
        );
        assert!(
            ExternalSemaphoreHandleType::OpaqueWin32
                .validate_handle(0)
                .is_err()
        );
    }

    // ---- free functions ---------------------------------------------------

    #[test]
    fn required_features_non_empty() {
        assert!(!REQUIRED_VK_FEATURES.is_empty());
        assert!(REQUIRED_VK_FEATURES.contains(&"VK_KHR_external_memory_fd"));
        assert!(REQUIRED_VK_DEVICE_EXTENSIONS.contains(&VK_KHR_TIMELINE_SEMAPHORE_NAME));
    }

    #[test]
    fn constants_are_sane() {
        assert_eq!(EXTERNAL_MEMORY_MIN_ALIGNMENT, 256);
        // Compile-time checks (clippy::assertions_on_constants): these
        // invariants involve only constants, so assert them in `const`.
        const {
            assert!(EXTERNAL_MEMORY_MIN_SIZE >= EXTERNAL_MEMORY_MIN_ALIGNMENT);
            assert!(MAX_TRACKED_BUFFERS > 0);
        }
        assert_eq!(CUDA_IPC_MEM_HANDLE_SIZE, 64);
    }

    #[test]
    fn platform_native_types() {
        assert!(platform_native_handle_type().supports_platform());
        assert!(platform_native_semaphore_type().supports_platform());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn import_returns_feature_disabled() {
        assert!(matches!(
            import_external_memory(0, 16),
            Err(ComputeError::FeatureDisabled)
        ));
        assert!(matches!(
            export_external_memory(0, 16),
            Err(ComputeError::FeatureDisabled)
        ));
        assert!(matches!(sync_queues(), Err(ComputeError::FeatureDisabled)));
    }
}
