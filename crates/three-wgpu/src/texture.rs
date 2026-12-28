//! `Texture` — a 1:1 Rust port of Three.js r188's renderer-side texture stack:
//!
//! * [`src/renderers/common/Textures.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Textures.js)
//! * [`src/renderers/common/SampledTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/SampledTexture.js)
//! * [`src/renderers/common/StorageTexture.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/StorageTexture.js)
//! * [`src/renderers/common/Sampler.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Sampler.js)
//! * [`src/renderers/webgpu/utils/WebGPUTextureUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgpu/utils/WebGPUTextureUtils.js)
//! * [`src/renderers/webgpu/utils/WebGPUTexturePassUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgpu/utils/WebGPUTexturePassUtils.js)
//!
//! # Layers
//!
//! | Rust | Upstream | Role |
//! | --- | --- | --- |
//! | [`TextureSize`] | `Textures.getSize` | width / height / depth of a texture |
//! | [`TextureKind`] | `isCubeTexture` / `isDataArrayTexture` / … | upload-path selector |
//! | [`texture_format`] | `getFormat` | Three.js format + type + color space → `wgpu::TextureFormat` |
//! | [`GpuTextureDescriptor`] | `GPUTextureDescriptor` | builder for [`GpuTexture`] |
//! | [`GpuTexture`] | `backend.createTexture` / `updateTexture` | GPU texture + view + upload helpers |
//! | [`MipmapGenerator`] | `WebGPUTexturePassUtils` | GPU mipmap blit (2D / 2D-array / cube) |
//! | [`Sampler`] | `Sampler` | sampler binding (name, texture, version, key) |
//! | [`SamplerCache`] | `WebGPUTextureUtils._samplerCache` | shared `wgpu::Sampler` pool |
//! | [`SampledTexture`] + variants | `SampledTexture` / `SampledArrayTexture` / `Sampled3DTexture` / `SampledCubeTexture` | sampled-texture bindings |
//! | [`StorageTexture`] | `StorageTexture` | compute-shader write target |
//! | [`Textures`] | `Textures` | renderer texture manager (create / update / destroy) |
//!
//! # Rust-specific notes
//!
//! * The CPU-side texture data model lives in `three-materials`
//!   ([`Texture`](three_materials::Texture), [`DataTexture`], [`CubeTexture`],
//!   [`Mipmap`], [`TextureData`]); this module consumes it and owns only the
//!   GPU side.
//! * Upstream `Textures` is a `DataMap` keyed by object identity. Rust keys the
//!   manager by [`Uuid`](three_core::Uuid) (`texture.uuid`), which is `Copy`,
//!   `Hash` and survives arena moves.
//! * Upstream `Sampler.update()` reads `this.texture.version` through the
//!   shared texture reference. Rust passes the texture explicitly
//!   ([`Sampler::update`]) — no `Rc<RefCell<T>>`, no `Arc<Mutex<T>>`.
//! * `copyExternalImageToTexture` (browser-only) is replaced by
//!   [`Queue::write_texture`](wgpu::Queue::write_texture) on tightly-packed
//!   RGBA8 bytes; `flip_y` / `premultiply_alpha` are applied on the CPU.
//!
//! ```
//! use three_wgpu::{GpuTextureDescriptor, TextureSize, texture_format};
//! use three_materials::{PixelFormat, PixelType};
//! use three_math::ColorSpace;
//!
//! let size = TextureSize::new(256, 128, 1);
//! assert_eq!(size.mip_size(1), TextureSize::new(128, 64, 1));
//!
//! let format = texture_format(PixelFormat::Rgba, PixelType::UnsignedByte, ColorSpace::Srgb).unwrap();
//! assert_eq!(format, wgpu::TextureFormat::Rgba8UnormSrgb);
//!
//! let descriptor = GpuTextureDescriptor::new(format, size).with_mipmaps(9);
//! assert_eq!(descriptor.mip_level_count, 9);
//! ```

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::ops::DerefMut;
use std::sync::atomic::{AtomicU64, Ordering};

use image::DynamicImage;
use three_core::Uuid;
use three_materials::{
    CubeTexture, DataTexture, Mipmap, PixelFormat, PixelType, Texture, TextureData, TextureFilter,
    Wrapping,
};
use three_math::ColorSpace;
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, Color, ColorTargetState,
    ColorWrites, CommandEncoderDescriptor, Extent3d, FragmentState, LoadOp, MultisampleState,
    Operations, Origin3d, PipelineCompilationOptions, PipelineLayoutDescriptor, PrimitiveState,
    PrimitiveTopology, RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor, ShaderStages, StoreOp,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureViewDescriptor, TextureViewDimension, VertexState,
};

use crate::buffer::{GpuBuffer, GpuBufferDescriptor};

/// Process-global sampled-texture id counter (upstream `let _id = 0`).
static NEXT_SAMPLED_TEXTURE_ID: AtomicU64 = AtomicU64::new(0);

/// Returns the next sampled-texture id (upstream `_id ++`).
fn next_sampled_texture_id() -> u64 {
    NEXT_SAMPLED_TEXTURE_ID.fetch_add(1, Ordering::Relaxed)
}

/// The `(width, height, depth)` dimensions of a texture.
///
/// Rust equivalent of the upstream `Vector3` returned by `Textures.getSize`.
/// All components are `u32` texels (the upstream `Vector3` is `f32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureSize {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth in texels (array layers for 2D arrays, 6 for cube textures).
    pub depth: u32,
}

impl TextureSize {
    /// Creates a size from `(width, height, depth)`.
    #[must_use]
    pub const fn new(width: u32, height: u32, depth: u32) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    /// A 1×1×1 size (upstream's fallback when no image is available).
    #[must_use]
    pub const fn one() -> Self {
        Self::new(1, 1, 1)
    }

    /// Computes the size of a [`Texture`] (upstream `Textures.getSize`).
    ///
    /// * [`TextureData::Image`] → `(image.width, image.height, 1)`
    /// * every other variant → `(1, 1, 1)` (upstream `image.width || 1`)
    ///
    /// A bare [`Texture`] with [`TextureData::Data`] has no intrinsic
    /// dimensions (the wrapper object upstream reads `width` / `height` from
    /// is not modelled); use [`TextureSize::from_data_texture`] for data
    /// textures and [`TextureSize::from_cube_texture`] for cube textures.
    #[must_use]
    pub fn from_texture(texture: &Texture) -> Self {
        match texture.image() {
            TextureData::Image(image) => Self::new(image.width(), image.height(), 1),
            _ => Self::one(),
        }
    }

    /// Computes the size of a [`DataTexture`].
    #[must_use]
    pub fn from_data_texture(texture: &DataTexture) -> Self {
        Self::new(texture.width, texture.height, 1)
    }

    /// Computes the size of a [`CubeTexture`]: the first face's dimensions and
    /// depth 6 (upstream `isCubeTexture ? 6 : 1`). An empty cube texture is
    /// `(1, 1, 6)`.
    #[must_use]
    pub fn from_cube_texture(texture: &CubeTexture) -> Self {
        match texture.images.first() {
            Some(image) => Self::new(image.width(), image.height(), 6),
            None => Self::new(1, 1, 6),
        }
    }

    /// The size of the mip level at `level` (`max(1, dimension >> level)`).
    #[must_use]
    pub fn mip_size(&self, level: u32) -> Self {
        Self::new(
            shift_max(self.width, level),
            shift_max(self.height, level),
            shift_max(self.depth, level),
        )
    }

    /// Converts to a `three_math::Vector3` (upstream `getSize` return type).
    #[must_use]
    pub fn to_vector3(&self) -> three_math::Vector3 {
        three_math::Vector3::new(self.width as f32, self.height as f32, self.depth as f32)
    }

    /// Converts to a [`wgpu::Extent3d`].
    #[must_use]
    pub const fn to_extent3d(&self) -> Extent3d {
        Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth,
        }
    }
}

/// Selects the GPU upload path for a texture.
///
/// Upstream distinguishes textures with `isCubeTexture`, `isDataArrayTexture`,
/// `isData3DTexture`, `isDepthTexture`, `isStorageTexture` and
/// `isCompressedTexture` flags. `three-materials` models cube / data textures
/// as separate wrapper structs, so the kind is inferred from the flags that
/// do exist plus the caller's explicit choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureKind {
    /// A regular 2D texture (default).
    #[default]
    Texture2D,
    /// A 2D array texture.
    Texture2DArray,
    /// A 3D texture.
    Texture3D,
    /// A cube texture (6 faces).
    Cube,
    /// A depth texture (2D or array).
    Depth,
    /// A storage texture (compute-shader write target).
    Storage,
}

impl TextureKind {
    /// Infers the kind from a [`Texture`]'s flags.
    ///
    /// `is_array_texture` → [`TextureKind::Texture2DArray`]; a depth /
    /// depth-stencil [`PixelFormat`] → [`TextureKind::Depth`]; everything else
    /// → [`TextureKind::Texture2D`]. Cube and storage textures are chosen
    /// explicitly by the caller (they are separate wrapper structs / usages).
    #[must_use]
    pub fn from_texture(texture: &Texture) -> Self {
        if texture.is_array_texture {
            TextureKind::Texture2DArray
        } else if matches!(
            texture.format,
            PixelFormat::Depth | PixelFormat::DepthStencil
        ) {
            TextureKind::Depth
        } else {
            TextureKind::Texture2D
        }
    }

    /// The [`wgpu::TextureDimension`] of this kind.
    #[must_use]
    pub const fn dimension(self) -> TextureDimension {
        match self {
            TextureKind::Texture3D => TextureDimension::D3,
            _ => TextureDimension::D2,
        }
    }

    /// The [`wgpu::TextureViewDimension`] of this kind.
    #[must_use]
    pub const fn view_dimension(self) -> TextureViewDimension {
        match self {
            TextureKind::Texture3D => TextureViewDimension::D3,
            TextureKind::Texture2DArray => TextureViewDimension::D2Array,
            TextureKind::Cube => TextureViewDimension::Cube,
            _ => TextureViewDimension::D2,
        }
    }

    /// Whether this kind is a cube texture.
    #[must_use]
    pub const fn is_cube(self) -> bool {
        matches!(self, TextureKind::Cube)
    }

    /// Whether this kind is a depth texture.
    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(self, TextureKind::Depth)
    }
}

/// Returns `true` when the color space uses an sRGB transfer function
/// (upstream `ColorManagement.getTransfer(colorSpace) === SRGBTransfer`).
///
/// [`ColorSpace::NoColorSpace`] returns `LinearTransfer` upstream, so it is
/// `false` here.
#[must_use]
pub const fn is_srgb_transfer(color_space: ColorSpace) -> bool {
    matches!(color_space, ColorSpace::Srgb)
}

/// Maps a Three.js pixel format + type + color space to a [`wgpu::TextureFormat`]
/// (upstream `getFormat`, non-compressed branch).
///
/// `normalized` selects the `texture-formats-tier1` variants (e.g.
/// `R16Unorm` instead of `R16Uint`) and `tier1` must be `true` when the device
/// supports the `texture-formats-tier1` feature.
///
/// # Errors
///
/// Returns [`TextureError::UnsupportedFormat`] for format / type combinations
/// that WebGPU cannot represent (upstream `error('Unsupported texture format')`).
#[allow(clippy::too_many_arguments)]
pub fn texture_format_with(
    format: PixelFormat,
    type_: PixelType,
    color_space: ColorSpace,
    normalized: bool,
    tier1: bool,
) -> Result<TextureFormat, TextureError> {
    let srgb = is_srgb_transfer(color_space);
    let _ = normalized;
    match format {
        PixelFormat::Rgba => match type_ {
            PixelType::Byte => Ok(TextureFormat::Rgba8Snorm),
            PixelType::Short => Ok(if tier1 {
                TextureFormat::Rgba16Snorm
            } else {
                TextureFormat::Rgba16Sint
            }),
            PixelType::UnsignedShort => Ok(if tier1 {
                TextureFormat::Rgba16Unorm
            } else {
                TextureFormat::Rgba16Uint
            }),
            PixelType::UnsignedInt => Ok(TextureFormat::Rgba32Uint),
            PixelType::Int => Ok(TextureFormat::Rgba32Sint),
            PixelType::UnsignedByte => Ok(if srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            }),
            PixelType::HalfFloat => Ok(TextureFormat::Rgba16Float),
            PixelType::Float => Ok(TextureFormat::Rgba32Float),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::Rgb => match type_ {
            PixelType::UnsignedInt5999 => Ok(TextureFormat::Rgb9e5Ufloat),
            PixelType::UnsignedInt101111 => Ok(TextureFormat::Rg11b10Ufloat),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::Red => match type_ {
            PixelType::Byte => Ok(TextureFormat::R8Snorm),
            PixelType::Short => Ok(if tier1 {
                TextureFormat::R16Snorm
            } else {
                TextureFormat::R16Sint
            }),
            PixelType::UnsignedShort => Ok(if tier1 {
                TextureFormat::R16Unorm
            } else {
                TextureFormat::R16Uint
            }),
            PixelType::UnsignedInt => Ok(TextureFormat::R32Uint),
            PixelType::Int => Ok(TextureFormat::R32Sint),
            PixelType::UnsignedByte => Ok(TextureFormat::R8Unorm),
            PixelType::HalfFloat => Ok(TextureFormat::R16Float),
            PixelType::Float => Ok(TextureFormat::R32Float),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::Rg => match type_ {
            PixelType::Byte => Ok(TextureFormat::Rg8Snorm),
            PixelType::Short => Ok(if tier1 {
                TextureFormat::Rg16Snorm
            } else {
                TextureFormat::Rg16Sint
            }),
            PixelType::UnsignedShort => Ok(if tier1 {
                TextureFormat::Rg16Unorm
            } else {
                TextureFormat::Rg16Uint
            }),
            PixelType::UnsignedInt => Ok(TextureFormat::Rg32Uint),
            PixelType::Int => Ok(TextureFormat::Rg32Sint),
            PixelType::UnsignedByte => Ok(TextureFormat::Rg8Unorm),
            PixelType::HalfFloat => Ok(TextureFormat::Rg16Float),
            PixelType::Float => Ok(TextureFormat::Rg32Float),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::Depth => match type_ {
            PixelType::UnsignedShort => Ok(TextureFormat::Depth16Unorm),
            PixelType::UnsignedInt => Ok(TextureFormat::Depth24Plus),
            PixelType::Float => Ok(TextureFormat::Depth32Float),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::DepthStencil => match type_ {
            PixelType::UnsignedInt248 => Ok(TextureFormat::Depth24PlusStencil8),
            PixelType::Float => Ok(TextureFormat::Depth32FloatStencil8),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::RedInteger => match type_ {
            PixelType::Int => Ok(TextureFormat::R32Sint),
            PixelType::UnsignedInt => Ok(TextureFormat::R32Uint),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::RgInteger => match type_ {
            PixelType::Int => Ok(TextureFormat::Rg32Sint),
            PixelType::UnsignedInt => Ok(TextureFormat::Rg32Uint),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        PixelFormat::RgbaInteger => match type_ {
            PixelType::Int => Ok(TextureFormat::Rgba32Sint),
            PixelType::UnsignedInt => Ok(TextureFormat::Rgba32Uint),
            _ => Err(TextureError::UnsupportedType(format, type_)),
        },
        // Upstream has no AlphaFormat / RgbIntegerFormat mapping (falls through
        // to `error('Unsupported texture format')`).
        PixelFormat::Alpha | PixelFormat::RgbInteger => {
            Err(TextureError::UnsupportedType(format, type_))
        }
    }
}

/// Maps a Three.js pixel format + type + color space to a [`wgpu::TextureFormat`]
/// with `normalized = false` and `tier1 = false` (the common case).
///
/// # Errors
///
/// See [`texture_format_with`].
pub fn texture_format(
    format: PixelFormat,
    type_: PixelType,
    color_space: ColorSpace,
) -> Result<TextureFormat, TextureError> {
    texture_format_with(format, type_, color_space, false, false)
}

/// Returns the bytes-per-texel of a [`wgpu::TextureFormat`]
/// (upstream `WebGPUTextureUtils._getBytesPerTexel`).
///
/// Returns `None` for compressed / block formats, which have no per-texel
/// byte count.
#[must_use]
pub fn bytes_per_texel(format: TextureFormat) -> Option<u32> {
    // 8-bit formats
    if matches!(
        format,
        TextureFormat::R8Unorm
            | TextureFormat::R8Snorm
            | TextureFormat::R8Uint
            | TextureFormat::R8Sint
    ) {
        return Some(1);
    }
    // 16-bit formats
    if matches!(
        format,
        TextureFormat::R16Uint
            | TextureFormat::R16Sint
            | TextureFormat::R16Float
            | TextureFormat::Rg8Unorm
            | TextureFormat::Rg8Snorm
            | TextureFormat::Rg8Uint
            | TextureFormat::Rg8Sint
            | TextureFormat::R16Unorm
            | TextureFormat::R16Snorm
    ) {
        return Some(2);
    }
    // 32-bit formats
    if matches!(
        format,
        TextureFormat::R32Uint
            | TextureFormat::R32Sint
            | TextureFormat::R32Float
            | TextureFormat::Rg16Uint
            | TextureFormat::Rg16Sint
            | TextureFormat::Rg16Float
            | TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rg16Unorm
            | TextureFormat::Rg16Snorm
            | TextureFormat::Rgb9e5Ufloat
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Rg11b10Ufloat
            | TextureFormat::Depth32Float
            | TextureFormat::Depth24Plus
            | TextureFormat::Depth24PlusStencil8
            | TextureFormat::Depth32FloatStencil8
    ) {
        return Some(4);
    }
    // 64-bit formats
    if matches!(
        format,
        TextureFormat::Rg32Uint
            | TextureFormat::Rg32Sint
            | TextureFormat::Rg32Float
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba16Unorm
            | TextureFormat::Rgba16Snorm
    ) {
        return Some(8);
    }
    // 128-bit formats
    if matches!(
        format,
        TextureFormat::Rgba32Uint | TextureFormat::Rgba32Sint | TextureFormat::Rgba32Float
    ) {
        return Some(16);
    }
    None
}

/// The [`wgpu::TextureSampleType`] matching a color [`wgpu::TextureFormat`].
///
/// Used by the mipmap generator's bind-group layouts. Depth formats map to
/// [`TextureSampleType::Depth`], integer formats to `Uint` / `Sint`, and every
/// other (unorm / snorm / float) format to `Float { filterable: true }`.
#[must_use]
pub fn format_sample_type(format: TextureFormat) -> TextureSampleType {
    match format {
        TextureFormat::R8Uint
        | TextureFormat::Rg8Uint
        | TextureFormat::Rgba8Uint
        | TextureFormat::R16Uint
        | TextureFormat::Rg16Uint
        | TextureFormat::Rgba16Uint
        | TextureFormat::R32Uint
        | TextureFormat::Rg32Uint
        | TextureFormat::Rgba32Uint => TextureSampleType::Uint,
        TextureFormat::R8Sint
        | TextureFormat::Rg8Sint
        | TextureFormat::Rgba8Sint
        | TextureFormat::R16Sint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rgba16Sint
        | TextureFormat::R32Sint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rgba32Sint => TextureSampleType::Sint,
        TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth32Float
        | TextureFormat::Depth24PlusStencil8
        | TextureFormat::Depth32FloatStencil8 => TextureSampleType::Depth,
        _ => TextureSampleType::Float { filterable: true },
    }
}

/// The [`wgpu::SamplerBindingType`] matching a [`wgpu::TextureSampleType`].
#[must_use]
pub const fn sampler_binding_type(sample_type: TextureSampleType) -> SamplerBindingType {
    match sample_type {
        TextureSampleType::Float { filterable } => {
            if filterable {
                SamplerBindingType::Filtering
            } else {
                SamplerBindingType::NonFiltering
            }
        }
        TextureSampleType::Uint | TextureSampleType::Sint | TextureSampleType::Depth => {
            SamplerBindingType::NonFiltering
        }
    }
}

/// Builder for [`GpuTexture`] (upstream `GPUTextureDescriptor`).
///
/// ```
/// use three_wgpu::{GpuTextureDescriptor, TextureSize};
/// use wgpu::{TextureFormat, TextureUsages};
///
/// let descriptor = GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(256, 256, 1))
///     .with_label("albedo")
///     .with_mipmaps(9)
///     .with_usage(TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT);
/// assert_eq!(descriptor.mip_level_count, 9);
/// assert_eq!(descriptor.label, "albedo");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuTextureDescriptor {
    /// Debug label (upstream `GPUTextureDescriptor.label`).
    pub label: String,
    /// Texture dimensions (upstream `GPUTextureDescriptor.size`).
    pub size: TextureSize,
    /// Mipmap level count (upstream `GPUTextureDescriptor.mipLevelCount`).
    pub mip_level_count: u32,
    /// Sample count (upstream `GPUTextureDescriptor.sampleCount`).
    pub sample_count: u32,
    /// Texture dimension (upstream `GPUTextureDescriptor.dimension`).
    pub dimension: TextureDimension,
    /// Texture format (upstream `GPUTextureDescriptor.format`).
    pub format: TextureFormat,
    /// Allowed usages (upstream `GPUTextureDescriptor.usage`).
    pub usage: TextureUsages,
    /// Additional view formats (upstream `GPUTextureDescriptor.viewFormats`).
    pub view_formats: Vec<TextureFormat>,
    /// Forced binding view dimension (upstream
    /// `GPUTextureDescriptor.textureBindingViewDimension`).
    pub texture_binding_view_dimension: Option<TextureViewDimension>,
}

impl GpuTextureDescriptor {
    /// Creates a descriptor with the upstream default usage
    /// (`TEXTURE_BINDING | COPY_DST | COPY_SRC`), 1 mip level, 1 sample and
    /// [`TextureDimension::D2`].
    #[must_use]
    pub fn new(format: TextureFormat, size: TextureSize) -> Self {
        Self {
            label: String::new(),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
        }
    }

    /// Sets the debug label (builder).
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Sets the mipmap level count (builder).
    #[must_use]
    pub fn with_mipmaps(mut self, mip_level_count: u32) -> Self {
        self.mip_level_count = mip_level_count.max(1);
        self
    }

    /// Sets the sample count (builder).
    #[must_use]
    pub fn with_samples(mut self, sample_count: u32) -> Self {
        self.sample_count = sample_count.max(1);
        self
    }

    /// Sets the texture dimension (builder).
    #[must_use]
    pub fn with_dimension(mut self, dimension: TextureDimension) -> Self {
        self.dimension = dimension;
        self
    }

    /// Sets the usage flags (builder).
    #[must_use]
    pub fn with_usage(mut self, usage: TextureUsages) -> Self {
        self.usage = usage;
        self
    }

    /// Sets the additional view formats (builder).
    #[must_use]
    pub fn with_view_formats(mut self, view_formats: Vec<TextureFormat>) -> Self {
        self.view_formats = view_formats;
        self
    }

    /// Forces the binding view dimension (builder).
    #[must_use]
    pub fn with_binding_view_dimension(mut self, dimension: TextureViewDimension) -> Self {
        self.texture_binding_view_dimension = Some(dimension);
        self
    }

    /// Converts the descriptor into a [`wgpu::TextureDescriptor`].
    #[must_use]
    pub fn to_wgpu(&self) -> wgpu::TextureDescriptor<'_> {
        wgpu::TextureDescriptor {
            label: Some(&self.label),
            size: self.size.to_extent3d(),
            mip_level_count: self.mip_level_count,
            sample_count: self.sample_count,
            dimension: self.dimension,
            format: self.format,
            usage: self.usage,
            view_formats: &self.view_formats,
            texture_binding_view_dimension: self.texture_binding_view_dimension,
        }
    }
}

/// A GPU texture plus its default view (upstream `backend.createTexture`).
///
/// Wraps a [`wgpu::Texture`] and caches the metadata the renderer needs:
/// dimensions, format, mip levels, sample count, view dimension and the
/// version / generation counters used by the [`Textures`] manager.
///
/// ```no_run
/// # use three_wgpu::{GpuTexture, GpuTextureDescriptor, TextureSize};
/// # use wgpu::TextureFormat;
/// # fn example(device: &wgpu::Device) {
/// let texture = GpuTexture::new(
///     device,
///     &GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(256, 256, 1))
///         .with_label("albedo"),
/// );
/// assert_eq!(texture.width(), 256);
/// assert_eq!(texture.mip_level_count, 1);
/// # }
/// ```
#[derive(Clone)]
pub struct GpuTexture {
    /// The underlying wgpu texture.
    pub texture: wgpu::Texture,
    /// The default texture view (`create_view` with default descriptor).
    pub view: wgpu::TextureView,
    /// The texture format.
    pub format: TextureFormat,
    /// The texture dimensions.
    pub size: TextureSize,
    /// The mipmap level count.
    pub mip_level_count: u32,
    /// The sample count (1 = not multisampled).
    pub sample_count: u32,
    /// The texture dimension (D2 / D3).
    pub dimension: TextureDimension,
    /// The view dimension used for bindings (D2 / D2Array / D3 / Cube).
    pub view_dimension: TextureViewDimension,
    /// The allowed usages.
    pub usage: TextureUsages,
    /// The generation counter (upstream `textureData.generation`).
    pub generation: u32,
    /// The texture version this GPU texture was created for
    /// (upstream `textureData.version`).
    pub version: u32,
    /// Whether this is a shared default (placeholder) texture
    /// (upstream `textureData.isDefaultTexture`).
    pub is_default: bool,
}

impl GpuTexture {
    /// Creates a GPU texture from `descriptor` and its default view.
    #[must_use]
    pub fn new(device: &wgpu::Device, descriptor: &GpuTextureDescriptor) -> Self {
        let texture = device.create_texture(&descriptor.to_wgpu());
        let view = texture.create_view(&TextureViewDescriptor::default());
        let view_dimension = descriptor.texture_binding_view_dimension.unwrap_or(
            match (descriptor.dimension, descriptor.size.depth) {
                (TextureDimension::D3, _) => TextureViewDimension::D3,
                (_, depth) if depth > 1 => TextureViewDimension::D2Array,
                _ => TextureViewDimension::D2,
            },
        );
        Self {
            view_dimension,
            format: descriptor.format,
            size: descriptor.size,
            mip_level_count: descriptor.mip_level_count,
            sample_count: descriptor.sample_count,
            dimension: descriptor.dimension,
            usage: descriptor.usage,
            generation: 0,
            version: 0,
            is_default: false,
            texture,
            view,
        }
    }

    /// Wraps an existing [`wgpu::Texture`] (e.g. a surface / swapchain texture)
    /// with a default view and a debug `label`.
    ///
    /// The view dimension is inferred from the texture's dimension and array
    /// layer count (D3 → D3, depth > 1 → D2Array, else D2). Cube textures must
    /// use [`GpuTexture::with_view_dimension`] afterwards.
    #[must_use]
    pub fn from_wgpu(texture: wgpu::Texture, label: &str) -> Self {
        let format = texture.format();
        let width = texture.width();
        let height = texture.height();
        let depth = texture.depth_or_array_layers();
        let dimension = texture.dimension();
        let usage = texture.usage();
        let view = texture.create_view(&TextureViewDescriptor::default());
        let view_dimension = match (dimension, depth) {
            (TextureDimension::D3, _) => TextureViewDimension::D3,
            (_, d) if d > 1 => TextureViewDimension::D2Array,
            _ => TextureViewDimension::D2,
        };
        let _ = label;
        Self {
            texture,
            view,
            format,
            size: TextureSize::new(width, height, depth),
            mip_level_count: 1,
            sample_count: 1,
            dimension,
            view_dimension,
            usage,
            generation: 0,
            version: 0,
            is_default: false,
        }
    }

    /// Returns a view of this texture with the given descriptor.
    #[must_use]
    pub fn create_view(&self, descriptor: &TextureViewDescriptor<'_>) -> wgpu::TextureView {
        self.texture.create_view(descriptor)
    }

    /// Returns a view of the whole texture (the cached default view).
    #[must_use]
    pub fn default_view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The texture width in texels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.size.width
    }

    /// The texture height in texels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.size.height
    }

    /// The texture depth / array layer count.
    #[must_use]
    pub const fn depth_or_array_layers(&self) -> u32 {
        self.size.depth
    }

    /// Resizes the texture to `size`, preserving no contents (upstream
    /// `destroyTexture` + `createTexture`).
    ///
    /// # Errors
    ///
    /// Returns [`TextureError::Resize`] when the new texture cannot be created.
    pub fn resize(&mut self, device: &wgpu::Device, size: TextureSize) -> Result<(), TextureError> {
        if size == self.size && self.mip_level_count > 0 {
            return Ok(());
        }
        let descriptor = GpuTextureDescriptor {
            label: String::new(),
            size,
            mip_level_count: self.mip_level_count,
            sample_count: self.sample_count,
            dimension: self.dimension,
            format: self.format,
            usage: self.usage,
            view_formats: Vec::new(),
            texture_binding_view_dimension: Some(self.view_dimension),
        };
        let texture = device.create_texture(&descriptor.to_wgpu());
        let view = texture.create_view(&TextureViewDescriptor::default());
        self.texture.destroy();
        self.texture = texture;
        self.view = view;
        self.size = size;
        Ok(())
    }

    /// Destroys the GPU texture (upstream `texture.destroy`).
    pub fn destroy(&self) {
        self.texture.destroy();
    }

    /// Returns a [`TexelCopyTextureInfo`] representing the whole texture.
    #[must_use]
    pub fn as_image_copy(&self) -> TexelCopyTextureInfo<'_> {
        TexelCopyTextureInfo {
            texture: &self.texture,
            mip_level: 0,
            origin: Origin3d::default(),
            aspect: TextureAspect::All,
        }
    }

    /// Writes raw `data` into the texture (upstream `queue.writeTexture`).
    ///
    /// `data_layout` describes the row / image stride of `data`; `size` is the
    /// region in texels; `mip_level` and `origin_z` select the subresource.
    ///
    /// # Errors
    ///
    /// Returns [`TextureError::DataLengthMismatch`] when `data` is shorter than
    /// the region requires (uncompressed formats only).
    pub fn write_texture(
        &self,
        queue: &wgpu::Queue,
        data: &[u8],
        data_layout: TexelCopyBufferLayout,
        size: Extent3d,
        mip_level: u32,
        origin_z: u32,
    ) -> Result<(), TextureError> {
        if let Some(bytes_per_texel) = bytes_per_texel(self.format) {
            let bytes_per_row = data_layout
                .bytes_per_row
                .unwrap_or_else(|| size.width.saturating_mul(bytes_per_texel));
            let expected = bytes_per_row
                .saturating_mul(size.height.saturating_sub(1))
                .saturating_add(size.width.saturating_mul(bytes_per_texel));
            if data.len() < expected as usize {
                return Err(TextureError::DataLengthMismatch {
                    actual: data.len(),
                    expected: expected as usize,
                });
            }
        }
        let destination = TexelCopyTextureInfo {
            texture: &self.texture,
            mip_level,
            origin: Origin3d {
                x: 0,
                y: 0,
                z: origin_z,
            },
            aspect: TextureAspect::All,
        };
        queue.write_texture(destination, data, data_layout, size);
        Ok(())
    }

    /// Writes tightly-packed RGBA8 `data` (upstream `_copyBufferToTexture`
    /// for 8-bit RGBA data textures).
    ///
    /// `flip_y` flips the rows vertically (upstream `_flipY`); `mip_level` and
    /// `origin_z` select the subresource (cube face / array layer).
    ///
    /// # Errors
    ///
    /// Returns [`TextureError::DataLengthMismatch`] when `data` is shorter than
    /// `width * height * 4`.
    pub fn write_rgba8(
        &self,
        queue: &wgpu::Queue,
        data: &[u8],
        width: u32,
        height: u32,
        flip_y: bool,
        mip_level: u32,
        origin_z: u32,
    ) -> Result<(), TextureError> {
        let expected = width.saturating_mul(height).saturating_mul(4) as usize;
        if data.len() < expected {
            return Err(TextureError::DataLengthMismatch {
                actual: data.len(),
                expected,
            });
        }
        let bytes = if flip_y {
            flip_rows_rgba8(data, width, height)
        } else {
            data.to_vec()
        };
        let layout = TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width.saturating_mul(4)),
            rows_per_image: None,
        };
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        self.write_texture(queue, &bytes, layout, size, mip_level, origin_z)
    }

    /// Writes a decoded [`DynamicImage`] to the texture
    /// (upstream `_copyImageToTexture`).
    ///
    /// The image is converted to RGBA8 on the CPU; `flip_y` flips the rows and
    /// `premultiply_alpha` multiplies RGB by alpha (upstream
    /// `copyExternalImageToTexture`'s `premultipliedAlpha`).
    ///
    /// Only 8-bit RGBA / BGRA texture formats are supported
    /// ([`TextureFormat::Rgba8Unorm`], `Rgba8UnormSrgb`, `Rgba8Snorm`,
    /// `Rgba8Uint`, `Rgba8Sint`, `Bgra8Unorm`, `Bgra8UnormSrgb`).
    ///
    /// # Errors
    ///
    /// * [`TextureError::UnsupportedFormat`] for non-8-bit-RGBA formats.
    /// * [`TextureError::DataLengthMismatch`] when the converted bytes do not
    ///   fit the region.
    pub fn write_dynamic_image(
        &self,
        queue: &wgpu::Queue,
        image: &DynamicImage,
        flip_y: bool,
        premultiply_alpha: bool,
        mip_level: u32,
        origin_z: u32,
    ) -> Result<(), TextureError> {
        if !is_rgba8_format(self.format) {
            return Err(TextureError::UnsupportedFormat(self.format));
        }
        let width = image.width();
        let height = image.height();
        let mut bytes = image.to_rgba8().into_raw();
        if premultiply_alpha {
            premultiply_rgba8(&mut bytes);
        }
        if flip_y {
            bytes = flip_rows_rgba8(&bytes, width, height);
        }
        if matches!(
            self.format,
            TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb
        ) {
            swap_r_b(&mut bytes);
        }
        self.write_rgba8(queue, &bytes, width, height, false, mip_level, origin_z)
    }

    /// Writes user-supplied [`Mipmap`] levels (upstream `_copyBufferToTexture`
    /// for each mipmap).
    ///
    /// Each mipmap's raw bytes are uploaded at its own mip level with
    /// `bytes_per_row = width * bytes_per_texel`.
    ///
    /// # Errors
    ///
    /// * [`TextureError::UnsupportedFormat`] for compressed formats.
    /// * [`TextureError::DataLengthMismatch`] when a mipmap's data is too short.
    pub fn write_mipmaps(
        &self,
        queue: &wgpu::Queue,
        mipmaps: &[Mipmap],
        flip_y: bool,
    ) -> Result<(), TextureError> {
        let bytes_per_texel =
            bytes_per_texel(self.format).ok_or(TextureError::UnsupportedFormat(self.format))?;
        for (level, mipmap) in mipmaps.iter().enumerate() {
            let level = u32::try_from(level).unwrap_or(u32::MAX);
            let bytes_per_row = mipmap.width.saturating_mul(bytes_per_texel);
            let expected = bytes_per_row
                .saturating_mul(mipmap.height.saturating_sub(1))
                .saturating_add(mipmap.width.saturating_mul(bytes_per_texel))
                as usize;
            if mipmap.data.len() < expected {
                return Err(TextureError::DataLengthMismatch {
                    actual: mipmap.data.len(),
                    expected,
                });
            }
            let data = if flip_y {
                flip_rows(&mipmap.data, mipmap.width, mipmap.height, bytes_per_texel)
            } else {
                mipmap.data.clone()
            };
            let layout = TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            };
            let size = Extent3d {
                width: mipmap.width,
                height: mipmap.height,
                depth_or_array_layers: 1,
            };
            self.write_texture(queue, &data, layout, size, level, 0)?;
        }
        Ok(())
    }

    /// Writes the six faces of a cube texture
    /// (upstream `_copyCubeMapToTexture`).
    ///
    /// Faces are ordered `+X, -X, +Y, -Y, +Z, -Z`. When `flip_y` is set the
    /// face order is remapped through the upstream `_flipMap = [0, 1, 3, 2, 4, 5]`
    /// and each face's rows are flipped.
    ///
    /// # Errors
    ///
    /// See [`GpuTexture::write_dynamic_image`].
    pub fn write_cube_faces(
        &self,
        queue: &wgpu::Queue,
        images: &[DynamicImage],
        flip_y: bool,
        premultiply_alpha: bool,
    ) -> Result<(), TextureError> {
        const FLIP_MAP: [usize; 6] = [0, 1, 3, 2, 4, 5];
        for (face, image) in images.iter().take(6).enumerate() {
            let face_index = if flip_y { FLIP_MAP[face] } else { face };
            self.write_dynamic_image(
                queue,
                image,
                flip_y,
                premultiply_alpha,
                0,
                u32::try_from(face_index).unwrap_or(0),
            )?;
        }
        Ok(())
    }

    /// Generates the mipmap chain on the GPU (upstream
    /// `WebGPUTexturePassUtils.generateMipmaps`).
    ///
    /// Requires `mip_level_count > 1` and a color (non-depth) format. Uses
    /// `generator`'s cached blit pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`TextureError::Mipmap`] when the texture has no mip levels, is
    /// a depth texture, or the blit pass fails.
    pub fn generate_mipmaps(
        &self,
        generator: &mut MipmapGenerator,
        queue: &wgpu::Queue,
    ) -> Result<(), TextureError> {
        generator.generate_mipmaps(queue, self)
    }

    /// Reads the whole texture back to tightly-packed CPU bytes
    /// (upstream `WebGPUTextureUtils.copyTextureToBuffer`).
    ///
    /// The row padding required by `copy_texture_to_buffer` (256-byte rows) is
    /// stripped from the result.
    ///
    /// # Errors
    ///
    /// * [`TextureError::UnsupportedFormat`] for compressed formats.
    /// * [`TextureError::Readback`] when the readback buffer cannot be mapped.
    pub fn read_bytes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, TextureError> {
        let bytes_per_texel =
            bytes_per_texel(self.format).ok_or(TextureError::UnsupportedFormat(self.format))?;
        let width = self.size.width;
        let height = self.size.height;
        let unpadded_bytes_per_row = width.saturating_mul(bytes_per_texel);
        let bytes_per_row = unpadded_bytes_per_row.div_ceil(256) * 256;
        let readback_size = bytes_per_row.saturating_mul(height);
        let readback = GpuBuffer::new(
            device,
            &GpuBufferDescriptor::new(
                u64::from(readback_size),
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .with_label("texture-readback"),
        );
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("three-wgpu-texture-readback"),
        });
        encoder.copy_texture_to_buffer(
            self.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback.buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let padded = readback
            .read_bytes(device, queue)
            .map_err(|error| TextureError::Readback(error.to_string()))?;
        readback.buffer.destroy();
        // Strip the row padding.
        let mut data = Vec::with_capacity(unpadded_bytes_per_row as usize * height as usize);
        for row in 0..height as usize {
            let offset = row * bytes_per_row as usize;
            let end = offset + unpadded_bytes_per_row as usize;
            if end <= padded.len() {
                data.extend_from_slice(&padded[offset..end]);
            }
        }
        Ok(data)
    }
}

/// Returns `value >> level`, clamped to a minimum of 1 (const-friendly `max`).
const fn shift_max(value: u32, level: u32) -> u32 {
    let shifted = value >> level;
    if shifted == 0 { 1 } else { shifted }
}

/// Returns `true` for 8-bit RGBA / BGRA color formats.
#[must_use]
pub const fn is_rgba8_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
    )
}

/// Flips the rows of a tightly-packed RGBA8 image vertically.
#[must_use]
pub fn flip_rows_rgba8(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    flip_rows(data, width, height, 4)
}

/// Flips the rows of a tightly-packed image vertically.
///
/// `bytes_per_texel` is the stride of one texel (4 for RGBA8).
#[must_use]
pub fn flip_rows(data: &[u8], width: u32, height: u32, bytes_per_texel: u32) -> Vec<u8> {
    let row_bytes = width.saturating_mul(bytes_per_texel) as usize;
    let mut out = vec![0u8; data.len()];
    for row in 0..height as usize {
        let src = row * row_bytes;
        let dst = (height as usize - 1 - row) * row_bytes;
        let end = (src + row_bytes).min(data.len());
        if src < data.len() && dst + (end - src) <= out.len() {
            out[dst..dst + (end - src)].copy_from_slice(&data[src..end]);
        }
    }
    out
}

/// Multiplies the RGB channels of tightly-packed RGBA8 data by alpha
/// (upstream `premultipliedAlpha`).
pub fn premultiply_rgba8(data: &mut [u8]) {
    for texel in data.chunks_exact_mut(4) {
        let alpha = texel[3];
        if alpha != 255 {
            texel[0] = (u16::from(texel[0]) * u16::from(alpha) / 255) as u8;
            texel[1] = (u16::from(texel[1]) * u16::from(alpha) / 255) as u8;
            texel[2] = (u16::from(texel[2]) * u16::from(alpha) / 255) as u8;
        }
    }
}

/// Swaps the R and B channels of tightly-packed RGBA8 data (BGRA ↔ RGBA).
pub fn swap_r_b(data: &mut [u8]) {
    for texel in data.chunks_exact_mut(4) {
        texel.swap(0, 2);
    }
}

/// Returns the number of mipmap levels for a texture
/// (upstream `Textures.getMipLevels`).
///
/// * user-supplied mipmaps → their count
/// * no mipmaps → `floor(log2(max(width, height))) + 1`
///
/// ```
/// use three_wgpu::get_mip_levels;
/// assert_eq!(get_mip_levels(&[], 256, 256), 9);
/// assert_eq!(get_mip_levels(&[], 1, 1), 1);
/// assert_eq!(get_mip_levels(&[], 100, 50), 7);
/// ```
#[must_use]
pub fn get_mip_levels(mipmaps: &[Mipmap], width: u32, height: u32) -> u32 {
    if !mipmaps.is_empty() {
        return u32::try_from(mipmaps.len()).unwrap_or(u32::MAX);
    }
    let max_dimension = width.max(height).max(1);
    // Upstream: Math.floor(Math.log2(Math.max(width, height))) + 1
    f64::from(max_dimension).log2().floor() as u32 + 1
}

/// Returns `true` when the texture requires mipmaps
/// (upstream `Textures.needsMipmaps`): `generate_mipmaps` is set or user
/// mipmaps are present.
#[must_use]
pub fn needs_mipmaps(texture: &Texture) -> bool {
    texture.generate_mipmaps || !texture.mipmaps.is_empty()
}

/// The sampler key string (upstream `WebGPUTextureUtils.updateSampler`).
///
/// ```text
/// minFilter + '-' + magFilter + '-' + wrapS + '-' + wrapT + '-' + anisotropy + '-' + depth
/// ```
///
/// Upstream also appends `wrapR` (always `'0'` in Three.js) and the comparison
/// function (only for depth textures with a compare function, which
/// `three-materials` does not model).
#[must_use]
pub fn sampler_key(texture: &Texture) -> String {
    format!(
        "{}-{}-{}-{}-{}-{}",
        texture.min_filter.as_u32(),
        texture.mag_filter.as_u32(),
        texture.wrap_s.as_u32(),
        texture.wrap_t.as_u32(),
        texture.anisotropy,
        u8::from(matches!(
            texture.format,
            PixelFormat::Depth | PixelFormat::DepthStencil
        )),
    )
}

/// Converts a Three.js wrapping mode to a [`wgpu::AddressMode`]
/// (upstream `_convertAddressMode`).
#[must_use]
pub const fn address_mode(wrapping: Wrapping) -> wgpu::AddressMode {
    match wrapping {
        Wrapping::Repeat => wgpu::AddressMode::Repeat,
        Wrapping::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        Wrapping::ClampToEdge => wgpu::AddressMode::ClampToEdge,
    }
}

/// Converts a Three.js filter to a [`wgpu::FilterMode`]
/// (upstream `_convertFilterMode`).
///
/// `Nearest`, `NearestMipmapNearest` and `NearestMipmapLinear` map to
/// `Nearest`; everything else maps to `Linear`.
#[must_use]
pub const fn filter_mode(filter: TextureFilter) -> wgpu::FilterMode {
    match filter {
        TextureFilter::Nearest
        | TextureFilter::NearestMipmapNearest
        | TextureFilter::NearestMipmapLinear => wgpu::FilterMode::Nearest,
        TextureFilter::Linear
        | TextureFilter::LinearMipmapNearest
        | TextureFilter::LinearMipmapLinear => wgpu::FilterMode::Linear,
    }
}

/// Converts a Three.js minification filter to a [`wgpu::MipmapFilterMode`]
/// (upstream `_convertMipmapFilterMode`).
///
/// `NearestMipmapLinear` and `LinearMipmapLinear` map to `Linear`; everything
/// else maps to `Nearest`.
#[must_use]
pub const fn mipmap_filter_mode(filter: TextureFilter) -> wgpu::MipmapFilterMode {
    match filter {
        TextureFilter::NearestMipmapLinear | TextureFilter::LinearMipmapLinear => {
            wgpu::MipmapFilterMode::Linear
        }
        _ => wgpu::MipmapFilterMode::Nearest,
    }
}

/// Builds a [`wgpu::SamplerDescriptor`] from a [`Texture`]
/// (upstream `WebGPUTextureUtils.updateSampler`).
///
/// * address modes from `wrap_s` / `wrap_t`
/// * mag / min / mipmap filters from `mag_filter` / `min_filter`
/// * depth textures without a compare function force `Nearest`
/// * `anisotropy_clamp` is set only when every filter is `Linear`
///
/// The label is the texture name.
#[must_use]
pub fn sampler_descriptor(texture: &Texture) -> SamplerDescriptor<'_> {
    let mut descriptor = SamplerDescriptor {
        label: Some(&texture.name),
        address_mode_u: address_mode(texture.wrap_s),
        address_mode_v: address_mode(texture.wrap_t),
        address_mode_w: address_mode(texture.wrap_t),
        mag_filter: filter_mode(texture.mag_filter),
        min_filter: filter_mode(texture.min_filter),
        mipmap_filter: mipmap_filter_mode(texture.min_filter),
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    };
    let is_depth = matches!(
        texture.format,
        PixelFormat::Depth | PixelFormat::DepthStencil
    );
    if is_depth {
        descriptor.mag_filter = wgpu::FilterMode::Nearest;
        descriptor.min_filter = wgpu::FilterMode::Nearest;
        descriptor.mipmap_filter = wgpu::MipmapFilterMode::Nearest;
    }
    if descriptor.mag_filter == wgpu::FilterMode::Linear
        && descriptor.min_filter == wgpu::FilterMode::Linear
        && descriptor.mipmap_filter == wgpu::MipmapFilterMode::Linear
    {
        descriptor.anisotropy_clamp =
            u16::try_from(texture.anisotropy.max(1.0) as u32).unwrap_or(u16::MAX);
    }
    descriptor
}

/// Creates a [`wgpu::Sampler`] from a [`Texture`].
#[must_use]
pub fn create_sampler(device: &wgpu::Device, texture: &Texture) -> wgpu::Sampler {
    device.create_sampler(&sampler_descriptor(texture))
}

/// A sampler binding (upstream `Sampler`).
///
/// Holds the texture identity ([`Uuid`]), the version / generation counters and
/// the sampler key. The GPU sampler itself is pooled in [`SamplerCache`] /
/// [`Textures`].
///
/// ```
/// use three_core::Uuid;
/// use three_wgpu::Sampler;
///
/// let mut sampler = Sampler::new("albedo");
/// assert_eq!(sampler.version(), -1);
/// sampler.set_texture(Some(Uuid::NIL));
/// assert_eq!(sampler.texture(), Some(Uuid::NIL));
/// sampler.reset();
/// assert_eq!(sampler.version(), -1);
/// ```
pub struct Sampler {
    name: String,
    visibility: ShaderStages,
    texture: Option<Uuid>,
    version: i64,
    generation: Option<u32>,
    key: String,
}

impl Sampler {
    /// Creates a sampler binding named `name` with no texture
    /// (upstream `new Sampler(name, null)`).
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            visibility: ShaderStages::empty(),
            texture: None,
            version: -1,
            generation: None,
            key: String::new(),
        }
    }

    /// Creates a sampler binding named `name` referring to `texture`.
    #[must_use]
    pub fn with_texture(name: &str, texture: Uuid) -> Self {
        let mut sampler = Self::new(name);
        sampler.texture = Some(texture);
        sampler
    }

    /// The binding's name (upstream `Binding.name`).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The shader stages this binding is visible in.
    #[must_use]
    pub const fn visibility(&self) -> ShaderStages {
        self.visibility
    }

    /// Adds `visibility` to the binding's stage mask (upstream `setVisibility`).
    pub fn set_visibility(&mut self, visibility: ShaderStages) {
        self.visibility |= visibility;
    }

    /// The texture this binding refers to (upstream `Sampler.texture`).
    #[must_use]
    pub const fn texture(&self) -> Option<Uuid> {
        self.texture
    }

    /// Sets the texture, resetting the version / generation when it changes
    /// (upstream `set texture`).
    pub fn set_texture(&mut self, texture: Option<Uuid>) {
        if self.texture == Some(texture.unwrap_or(Uuid::NIL)) && texture.is_some() {
            return;
        }
        if self.texture.is_none() && texture.is_none() {
            return;
        }
        self.texture = texture;
        self.reset();
    }

    /// The binding's version (upstream `version`, `-1` until first update).
    #[must_use]
    pub const fn version(&self) -> i64 {
        self.version
    }

    /// The binding's generation qualifier (upstream `generation`).
    #[must_use]
    pub const fn generation(&self) -> Option<u32> {
        self.generation
    }

    /// The binding's sampler key (upstream `samplerKey`).
    #[must_use]
    pub fn sampler_key(&self) -> &str {
        &self.key
    }

    /// Updates the binding from `texture`.
    ///
    /// Returns `true` when the texture version changed and the binding must be
    /// re-uploaded (upstream `Sampler.update`).
    #[must_use]
    pub fn update(&mut self, texture: &Texture) -> bool {
        if self.version != i64::from(texture.version) {
            self.version = i64::from(texture.version);
            return true;
        }
        false
    }

    /// Resets the version and generation (upstream `Sampler.reset`).
    pub fn reset(&mut self) {
        self.generation = None;
        self.version = -1;
    }

    /// Releases the texture reference (upstream `Sampler.release`).
    pub fn release(&mut self) {
        self.texture = None;
    }

    /// Sets the sampler key (called by [`Textures::update_sampler`]).
    pub fn set_sampler_key(&mut self, key: &str) {
        self.key = key.to_string();
    }

    /// Type-testing flag (upstream `isSampler`). Always `true`.
    #[must_use]
    pub const fn is_sampler(&self) -> bool {
        true
    }
}

impl std::fmt::Debug for Sampler {
    /// Formats the sampler binding.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampler")
            .field("name", &self.name)
            .field("texture", &self.texture)
            .field("version", &self.version)
            .field("generation", &self.generation)
            .field("visibility", &self.visibility)
            .field("sampler_key", &self.key)
            .finish()
    }
}

/// A sampled-texture binding (upstream `SampledTexture`).
///
/// Wraps a [`Sampler`] with the sampled-texture identity (`id`), the storage
/// flag (`store`) and the storage mip level (`mip_level`).
pub struct SampledTexture {
    sampler: Sampler,
    id: u64,
    store: bool,
    mip_level: u32,
}

impl SampledTexture {
    /// Creates a sampled-texture binding named `name` (upstream
    /// `new SampledTexture(name, null)`).
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            sampler: Sampler::new(name),
            id: next_sampled_texture_id(),
            store: false,
            mip_level: 0,
        }
    }

    /// Creates a sampled-texture binding named `name` referring to `texture`.
    #[must_use]
    pub fn with_texture(name: &str, texture: Uuid) -> Self {
        Self {
            sampler: Sampler::with_texture(name, texture),
            id: next_sampled_texture_id(),
            store: false,
            mip_level: 0,
        }
    }

    /// This identifier (upstream `id`).
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Whether the texture is a storage texture (upstream `store`).
    #[must_use]
    pub const fn store(&self) -> bool {
        self.store
    }

    /// Sets the storage flag (upstream `store`).
    pub fn set_store(&mut self, store: bool) {
        self.store = store;
    }

    /// The mip level to bind for storage textures (upstream `mipLevel`).
    #[must_use]
    pub const fn mip_level(&self) -> u32 {
        self.mip_level
    }

    /// Sets the storage mip level (upstream `mipLevel`).
    pub fn set_mip_level(&mut self, mip_level: u32) {
        self.mip_level = mip_level;
    }

    /// Type-testing flag (upstream `isSampledTexture`). Always `true`.
    #[must_use]
    pub const fn is_sampled_texture(&self) -> bool {
        true
    }

    /// The inner sampler binding.
    #[must_use]
    pub const fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    /// The inner sampler binding (mutable).
    #[must_use]
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }
}

impl Deref for SampledTexture {
    type Target = Sampler;

    fn deref(&self) -> &Self::Target {
        &self.sampler
    }
}

impl DerefMut for SampledTexture {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.sampler
    }
}

impl std::fmt::Debug for SampledTexture {
    /// Formats the sampled-texture binding.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampledTexture")
            .field("id", &self.id)
            .field("store", &self.store)
            .field("mip_level", &self.mip_level)
            .field("sampler", &self.sampler)
            .finish()
    }
}

/// A sampled array-texture binding (upstream `SampledArrayTexture`).
#[derive(Debug)]
pub struct SampledArrayTexture {
    inner: SampledTexture,
}

impl SampledArrayTexture {
    /// Creates a sampled array-texture binding named `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            inner: SampledTexture::new(name),
        }
    }

    /// Creates a sampled array-texture binding named `name` referring to
    /// `texture`.
    #[must_use]
    pub fn with_texture(name: &str, texture: Uuid) -> Self {
        Self {
            inner: SampledTexture::with_texture(name, texture),
        }
    }

    /// Type-testing flag (upstream `isSampledArrayTexture`). Always `true`.
    #[must_use]
    pub const fn is_sampled_array_texture(&self) -> bool {
        true
    }
}

impl Deref for SampledArrayTexture {
    type Target = SampledTexture;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for SampledArrayTexture {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// A sampled 3D-texture binding (upstream `Sampled3DTexture`).
#[derive(Debug)]
pub struct Sampled3DTexture {
    inner: SampledTexture,
}

impl Sampled3DTexture {
    /// Creates a sampled 3D-texture binding named `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            inner: SampledTexture::new(name),
        }
    }

    /// Creates a sampled 3D-texture binding named `name` referring to
    /// `texture`.
    #[must_use]
    pub fn with_texture(name: &str, texture: Uuid) -> Self {
        Self {
            inner: SampledTexture::with_texture(name, texture),
        }
    }

    /// Type-testing flag (upstream `isSampled3DTexture`). Always `true`.
    #[must_use]
    pub const fn is_sampled_3d_texture(&self) -> bool {
        true
    }
}

impl Deref for Sampled3DTexture {
    type Target = SampledTexture;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for Sampled3DTexture {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// A sampled cube-texture binding (upstream `SampledCubeTexture`).
#[derive(Debug)]
pub struct SampledCubeTexture {
    inner: SampledTexture,
}

impl SampledCubeTexture {
    /// Creates a sampled cube-texture binding named `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            inner: SampledTexture::new(name),
        }
    }

    /// Creates a sampled cube-texture binding named `name` referring to
    /// `texture`.
    #[must_use]
    pub fn with_texture(name: &str, texture: Uuid) -> Self {
        Self {
            inner: SampledTexture::with_texture(name, texture),
        }
    }

    /// Type-testing flag (upstream `isSampledCubeTexture`). Always `true`.
    #[must_use]
    pub const fn is_sampled_cube_texture(&self) -> bool {
        true
    }
}

impl Deref for SampledCubeTexture {
    type Target = SampledTexture;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for SampledCubeTexture {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// A storage texture (upstream `StorageTexture`).
///
/// A compute-shader write target. The inner [`Texture`] is pre-configured with
/// the upstream defaults: `mag_filter = min_filter = Linear`.
///
/// ```
/// use three_wgpu::StorageTexture;
/// use three_materials::TextureFilter;
///
/// let mut texture = StorageTexture::new(256, 256);
/// assert_eq!(texture.width, 256);
/// assert_eq!(texture.height, 256);
/// assert_eq!(texture.texture().mag_filter, TextureFilter::Linear);
/// assert!(texture.is_storage_texture());
/// texture.set_size(512, 512);
/// assert_eq!(texture.width, 512);
/// ```
pub struct StorageTexture {
    /// The texture width in pixels (upstream `image.width`).
    pub width: u32,
    /// The texture height in pixels (upstream `image.height`).
    pub height: u32,
    /// The base texture holding every sampling parameter.
    pub texture: Texture,
}

impl StorageTexture {
    /// Creates a storage texture of `width × height` pixels
    /// (upstream `new StorageTexture(width, height)`).
    ///
    /// Defaults: `mag_filter = min_filter = Linear`, `generate_mipmaps = false`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let mut texture = Texture::new();
        texture.mag_filter = TextureFilter::Linear;
        texture.min_filter = TextureFilter::Linear;
        texture.generate_mipmaps = false;
        Self {
            width,
            height,
            texture,
        }
    }

    /// Returns the inner base [`Texture`].
    #[must_use]
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Returns an exclusive reference to the inner base [`Texture`].
    #[must_use]
    pub fn texture_mut(&mut self) -> &mut Texture {
        &mut self.texture
    }

    /// Sets the size, disposing the texture when it changes (upstream
    /// `StorageTexture.setSize`).
    pub fn set_size(&mut self, width: u32, height: u32) {
        if self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.texture.dispose();
        }
    }

    /// Type-testing flag (upstream `isStorageTexture`). Always `true`.
    #[must_use]
    pub const fn is_storage_texture(&self) -> bool {
        true
    }
}

impl std::fmt::Debug for StorageTexture {
    /// Formats the storage texture.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageTexture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("texture", &self.texture)
            .finish()
    }
}

/// A pool of shared [`wgpu::Sampler`] objects keyed by [`sampler_key`]
/// (upstream `WebGPUTextureUtils._samplerCache`).
///
/// WebGPU samplers are immutable and shareable: every texture with identical
/// sampling parameters reuses the same GPU sampler.
pub struct SamplerCache {
    samplers: HashMap<String, wgpu::Sampler>,
}

impl SamplerCache {
    /// Creates an empty sampler cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            samplers: HashMap::new(),
        }
    }

    /// Returns the shared sampler for `key`, creating it from `texture` when
    /// absent.
    #[must_use]
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        key: &str,
        texture: &Texture,
    ) -> wgpu::Sampler {
        self.samplers
            .entry(key.to_string())
            .or_insert_with(|| create_sampler(device, texture))
            .clone()
    }

    /// Returns the sampler for `key`, or `None` when it has not been created.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&wgpu::Sampler> {
        self.samplers.get(key)
    }

    /// The number of cached samplers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samplers.len()
    }

    /// Whether the cache holds no samplers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samplers.is_empty()
    }

    /// Removes every cached sampler.
    pub fn clear(&mut self) {
        self.samplers.clear();
    }
}

impl Default for SamplerCache {
    /// Returns [`SamplerCache::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SamplerCache {
    /// Formats the sampler cache without the wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SamplerCache")
            .field("samplers", &self.samplers.len())
            .finish()
    }
}

/// The renderer's texture manager (upstream `Textures`).
///
/// Owns the `Uuid → GpuTexture` map, the shared [`SamplerCache`] and the
/// per-format default (placeholder) textures. Mirrors upstream
/// `Textures.updateTexture` / `updateSampler` / `_destroyTexture`.
pub struct Textures {
    entries: HashMap<Uuid, GpuTexture>,
    sampler_cache: SamplerCache,
    defaults: HashMap<TextureFormat, GpuTexture>,
    cube_defaults: HashMap<TextureFormat, GpuTexture>,
}

impl Textures {
    /// Creates an empty texture manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            sampler_cache: SamplerCache::new(),
            defaults: HashMap::new(),
            cube_defaults: HashMap::new(),
        }
    }

    /// Returns the GPU texture for `uuid`, or `None` when it has not been
    /// created yet.
    #[must_use]
    pub fn get(&self, uuid: Uuid) -> Option<&GpuTexture> {
        self.entries.get(&uuid)
    }

    /// Returns an exclusive reference to the GPU texture for `uuid`.
    #[must_use]
    pub fn get_mut(&mut self, uuid: Uuid) -> Option<&mut GpuTexture> {
        self.entries.get_mut(&uuid)
    }

    /// Whether a GPU texture exists for `uuid`.
    #[must_use]
    pub fn contains(&self, uuid: Uuid) -> bool {
        self.entries.contains_key(&uuid)
    }

    /// The number of managed GPU textures.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no GPU textures are managed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Creates or updates the GPU texture for an image-backed [`Texture`]
    /// (upstream `Textures.updateTexture`).
    ///
    /// Returns the texture generation (equal to `texture.version` after a
    /// successful update). When the GPU texture is already up to date, returns
    /// the cached generation without touching the GPU.
    ///
    /// # Errors
    ///
    /// See [`GpuTexture::write_dynamic_image`] / [`GpuTexture::write_mipmaps`].
    pub fn update_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &Texture,
        kind: TextureKind,
    ) -> Result<u32, TextureError> {
        let uuid = texture.uuid;
        if let Some(existing) = self.entries.get(&uuid) {
            if existing.version == texture.version && !existing.is_default {
                return Ok(existing.generation);
            }
        }
        let size = TextureSize::from_texture(texture);
        let mut gpu = build_gpu_texture(device, texture, size, kind)?;
        if !texture.mipmaps.is_empty() {
            gpu.write_mipmaps(queue, &texture.mipmaps, texture.flip_y)?;
        } else if let TextureData::Image(image) = texture.image() {
            gpu.write_dynamic_image(
                queue,
                image,
                texture.flip_y,
                texture.premultiply_alpha,
                0,
                0,
            )?;
        }
        gpu.version = texture.version;
        gpu.generation = texture.version;
        self.entries.insert(uuid, gpu);
        Ok(texture.version)
    }

    /// Creates or updates the GPU texture for a [`DataTexture`]
    /// (upstream `Textures.updateTexture` for data textures).
    ///
    /// # Errors
    ///
    /// See [`GpuTexture::write_texture`] / [`GpuTexture::write_mipmaps`].
    pub fn update_data_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data_texture: &DataTexture,
    ) -> Result<u32, TextureError> {
        let texture = &data_texture.texture;
        let uuid = texture.uuid;
        if let Some(existing) = self.entries.get(&uuid) {
            if existing.version == texture.version && !existing.is_default {
                return Ok(existing.generation);
            }
        }
        let size = TextureSize::from_data_texture(data_texture);
        let kind = TextureKind::from_texture(texture);
        let mut gpu = build_gpu_texture(device, texture, size, kind)?;
        if texture.mipmaps.is_empty() {
            let bytes_per_texel =
                bytes_per_texel(gpu.format).ok_or(TextureError::UnsupportedFormat(gpu.format))?;
            let bytes_per_row = data_texture.width.saturating_mul(bytes_per_texel);
            let extent = Extent3d {
                width: data_texture.width,
                height: data_texture.height,
                depth_or_array_layers: 1,
            };
            gpu.write_texture(
                queue,
                &data_texture.data,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
                extent,
                0,
                0,
            )?;
        } else {
            gpu.write_mipmaps(queue, &texture.mipmaps, texture.flip_y)?;
        }
        gpu.version = texture.version;
        gpu.generation = texture.version;
        self.entries.insert(uuid, gpu);
        Ok(texture.version)
    }

    /// Creates or updates the GPU texture for a [`CubeTexture`]
    /// (upstream `Textures.updateTexture` for cube textures).
    ///
    /// Writes the six base faces. When the cube texture carries user mipmaps
    /// the level count is raised by one (upstream parity), but the mipmap
    /// *data* is not uploaded: `three-materials` models mipmaps as
    /// `{ width, height, data }`, which cannot represent the per-face mipmap
    /// shape upstream uses for cube textures.
    ///
    /// # Errors
    ///
    /// See [`GpuTexture::write_cube_faces`].
    pub fn update_cube_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cube_texture: &CubeTexture,
    ) -> Result<u32, TextureError> {
        let texture = &cube_texture.texture;
        let uuid = texture.uuid;
        if let Some(existing) = self.entries.get(&uuid) {
            if existing.version == texture.version && !existing.is_default {
                return Ok(existing.generation);
            }
        }
        let size = TextureSize::from_cube_texture(cube_texture);
        let mut gpu = build_gpu_texture(device, texture, size, TextureKind::Cube)?;
        gpu.write_cube_faces(
            queue,
            &cube_texture.images,
            texture.flip_y,
            texture.premultiply_alpha,
        )?;
        gpu.version = texture.version;
        gpu.generation = texture.version;
        self.entries.insert(uuid, gpu);
        Ok(texture.version)
    }

    /// Creates a depth texture of `size` with the given format
    /// (upstream `WebGPUTextureUtils.getDepthBuffer`).
    ///
    /// The texture is created with `TEXTURE_BINDING | COPY_DST | COPY_SRC |
    /// RENDER_ATTACHMENT` usage and 1 mip level.
    #[must_use]
    pub fn create_depth_texture(
        &self,
        device: &wgpu::Device,
        size: TextureSize,
        format: TextureFormat,
        sample_count: u32,
        label: &str,
    ) -> GpuTexture {
        let descriptor = GpuTextureDescriptor::new(format, size)
            .with_label(label)
            .with_samples(sample_count)
            .with_usage(
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC
                    | TextureUsages::RENDER_ATTACHMENT,
            );
        GpuTexture::new(device, &descriptor)
    }

    /// Returns the shared 1×1 default texture for `format`
    /// (upstream `WebGPUTextureUtils._getDefaultTextureGPU`).
    ///
    /// Default textures are created once per format and cloned (the underlying
    /// GPU texture is shared).
    #[must_use]
    pub fn default_texture(&mut self, device: &wgpu::Device, format: TextureFormat) -> GpuTexture {
        self.defaults
            .entry(format)
            .or_insert_with(|| {
                let descriptor = GpuTextureDescriptor::new(format, TextureSize::one())
                    .with_label("default-texture");
                let mut texture = GpuTexture::new(device, &descriptor);
                texture.is_default = true;
                texture
            })
            .clone()
    }

    /// Returns the shared 1×1 default cube texture for `format`
    /// (upstream `WebGPUTextureUtils._getDefaultCubeTextureGPU`).
    #[must_use]
    pub fn default_cube_texture(
        &mut self,
        device: &wgpu::Device,
        format: TextureFormat,
    ) -> GpuTexture {
        self.cube_defaults
            .entry(format)
            .or_insert_with(|| {
                let descriptor = GpuTextureDescriptor::new(format, TextureSize::new(1, 1, 6))
                    .with_label("default-cube-texture")
                    .with_binding_view_dimension(TextureViewDimension::Cube);
                let mut texture = GpuTexture::new(device, &descriptor);
                texture.is_default = true;
                texture
            })
            .clone()
    }

    /// Updates the sampler binding for `texture` and returns the sampler key
    /// plus the shared GPU sampler (upstream `Textures.updateSampler`).
    ///
    /// Sets `sampler.sampler_key` and `sampler.generation` as a side effect.
    #[must_use]
    pub fn update_sampler(
        &mut self,
        device: &wgpu::Device,
        sampler: &mut Sampler,
        texture: &Texture,
    ) -> (String, wgpu::Sampler) {
        let key = sampler_key(texture);
        let gpu_sampler = self.sampler_cache.get_or_create(device, &key, texture);
        sampler.set_sampler_key(&key);
        sampler.generation = Some(texture.version);
        (key, gpu_sampler)
    }

    /// The shared sampler cache.
    #[must_use]
    pub fn sampler_cache(&self) -> &SamplerCache {
        &self.sampler_cache
    }

    /// Destroys every managed GPU texture and clears the caches
    /// (upstream `Textures.dispose`).
    pub fn dispose(&mut self) {
        for texture in self.entries.values() {
            if !texture.is_default {
                texture.destroy();
            }
        }
        self.entries.clear();
        self.defaults.clear();
        self.cube_defaults.clear();
        self.sampler_cache.clear();
    }

    /// Removes every managed GPU texture without destroying the GPU resources
    /// (the caller owns their lifetime).
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl Default for Textures {
    /// Returns [`Textures::new`].
    fn default() -> Self {
        Self::new()
    }
}

#[allow(
    clippy::missing_fields_in_debug,
    reason = "wgpu handles are opaque; the counts are the useful ones"
)]
impl std::fmt::Debug for Textures {
    /// Formats the texture manager without the GPU handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Textures")
            .field("textures", &self.entries.len())
            .field("sampler_cache", &self.sampler_cache)
            .field("default_textures", &self.defaults.len())
            .finish()
    }
}

/// Builds a [`GpuTexture`] for `texture` with the given size and kind,
/// applying the upstream usage flags.
fn build_gpu_texture(
    device: &wgpu::Device,
    texture: &Texture,
    size: TextureSize,
    kind: TextureKind,
) -> Result<GpuTexture, TextureError> {
    let format = texture_format_with(
        texture.format,
        texture.type_,
        texture.color_space,
        texture.normalized,
        false,
    )?;
    let needs_mipmaps = needs_mipmaps(texture);
    let mut levels = if needs_mipmaps {
        get_mip_levels(&texture.mipmaps, size.width, size.height)
    } else {
        1
    };
    // Upstream: uncompressed cube textures use their mipmap array only for
    // mips (no base level), so the level count is one higher.
    if kind == TextureKind::Cube && !texture.mipmaps.is_empty() {
        levels = levels.saturating_add(1);
    }
    let mut usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC;
    if kind == TextureKind::Storage {
        usage |= TextureUsages::STORAGE_BINDING;
    }
    if !kind.is_depth() {
        usage |= TextureUsages::RENDER_ATTACHMENT;
    }
    let descriptor = GpuTextureDescriptor::new(format, size)
        .with_label(texture.name.clone())
        .with_mipmaps(levels)
        .with_dimension(kind.dimension())
        .with_usage(usage)
        .with_binding_view_dimension(kind.view_dimension());
    Ok(GpuTexture::new(device, &descriptor))
}

/// The kind of texture a [`MipmapGenerator`] blits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MipmapKind {
    /// A `texture_2d<f32>`.
    Texture2D,
    /// A `texture_2d_array<f32>`.
    Texture2DArray,
    /// A `texture_cube<f32>`.
    Cube,
}

/// The WGSL vertex stage shared by every mipmap blit shader
/// (upstream `WebGPUTexturePassUtils` `mainVS`).
const MIPMAP_VERTEX: &str = r"
struct Varys {
    @builtin(position) position: vec4<f32>,
    @location(0) v_tex: vec2<f32>,
    @location(1) @interpolate(flat, either) v_layer: u32,
};

@group(0) @binding(2) var<uniform> flip_y: u32;

@vertex
fn main_vs(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> Varys {
    var varys: Varys;
    let pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(-1.0, 3.0),
        vec2<f32>(3.0, -1.0),
    );
    let p = pos[vertex_index];
    let mult = select(vec2<f32>(0.5, -0.5), vec2<f32>(0.5, 0.5), flip_y != 0u);
    varys.v_tex = p * mult + vec2<f32>(0.5);
    varys.position = vec4<f32>(p, 0.0, 1.0);
    varys.v_layer = instance_index;
    return varys;
}

@group(0) @binding(0) var img_sampler: sampler;
";

/// Builds a complete mipmap blit shader from the shared vertex stage, a
/// texture declaration and a fragment body.
fn mipmap_source(texture_decl: &str, fragment_body: &str) -> String {
    format!("{MIPMAP_VERTEX}\n{texture_decl}\n{fragment_body}")
}

/// The 2D mipmap blit shader.
fn mipmap_source_2d() -> String {
    mipmap_source(
        "@group(0) @binding(1) var img: texture_2d<f32>;",
        r"
@fragment
fn main_frag(varys: Varys) -> @location(0) vec4<f32> {
    return textureSample(img, img_sampler, varys.v_tex);
}
",
    )
}

/// The 2D-array mipmap blit shader.
fn mipmap_source_2d_array() -> String {
    mipmap_source(
        "@group(0) @binding(1) var img: texture_2d_array<f32>;",
        r"
@fragment
fn main_frag(varys: Varys) -> @location(0) vec4<f32> {
    return textureSample(img, img_sampler, varys.v_tex, varys.v_layer);
}
",
    )
}

/// The cube mipmap blit shader (upstream `faceMat`).
fn mipmap_source_cube() -> String {
    mipmap_source(
        "@group(0) @binding(1) var img: texture_cube<f32>;",
        r"
const face_mat = array<mat3x3<f32>, 6>(
    mat3x3<f32>(0.0, 0.0, -2.0, 0.0, -2.0, 0.0, 1.0, 1.0, 1.0),
    mat3x3<f32>(0.0, 0.0, 2.0, 0.0, -2.0, 0.0, -1.0, 1.0, -1.0),
    mat3x3<f32>(2.0, 0.0, 0.0, 0.0, 0.0, 2.0, -1.0, 1.0, -1.0),
    mat3x3<f32>(2.0, 0.0, 0.0, 0.0, 0.0, -2.0, -1.0, -1.0, 1.0),
    mat3x3<f32>(2.0, 0.0, 0.0, 0.0, -2.0, 0.0, -1.0, 1.0, 1.0),
    mat3x3<f32>(-2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 1.0, 1.0, -1.0),
);

@fragment
fn main_frag(varys: Varys) -> @location(0) vec4<f32> {
    return textureSample(img, img_sampler, face_mat[varys.v_layer] * vec3<f32>(fract(varys.v_tex), 1.0));
}
",
    )
}

/// Generates mipmap chains on the GPU with a cached blit pipeline
/// (upstream `WebGPUTexturePassUtils`).
///
/// One render pipeline per `(format, MipmapKind)` is cached; each mip level is
/// produced by a fullscreen-triangle blit that samples the previous level with
/// a linear sampler (a 2×2 box filter).
pub struct MipmapGenerator {
    device: wgpu::Device,
    sampler: wgpu::Sampler,
    flip_uniform: GpuBuffer,
    no_flip_uniform: GpuBuffer,
    layout_2d: BindGroupLayout,
    layout_2d_array: BindGroupLayout,
    layout_cube: BindGroupLayout,
    shader_2d: wgpu::ShaderModule,
    shader_2d_array: wgpu::ShaderModule,
    shader_cube: wgpu::ShaderModule,
    pipelines: HashMap<(TextureFormat, MipmapKind), wgpu::RenderPipeline>,
}

impl MipmapGenerator {
    /// Creates a mipmap generator owning `device`.
    ///
    /// Compiles the three blit shaders and creates the shared linear sampler,
    /// the flip / no-flip uniform buffers and the three bind-group layouts.
    #[must_use]
    pub fn new(device: wgpu::Device, queue: &wgpu::Queue) -> Self {
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("mipmap"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let flip_uniform = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                4,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
            .with_label("mipmap-flip"),
        );
        flip_uniform.write_pod(queue, 0, &1u32);
        let no_flip_uniform = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                4,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
            .with_label("mipmap-no-flip"),
        );
        no_flip_uniform.write_pod(queue, 0, &0u32);
        let shader_2d = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("mipmap-2d"),
            source: wgpu::ShaderSource::Wgsl(mipmap_source_2d().into()),
        });
        let shader_2d_array = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("mipmap-2d-array"),
            source: wgpu::ShaderSource::Wgsl(mipmap_source_2d_array().into()),
        });
        let shader_cube = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("mipmap-cube"),
            source: wgpu::ShaderSource::Wgsl(mipmap_source_cube().into()),
        });
        let layout_2d = mipmap_bind_group_layout(&device, TextureViewDimension::D2, "mipmap-2d");
        let layout_2d_array =
            mipmap_bind_group_layout(&device, TextureViewDimension::D2Array, "mipmap-2d-array");
        let layout_cube =
            mipmap_bind_group_layout(&device, TextureViewDimension::Cube, "mipmap-cube");
        Self {
            device,
            sampler,
            flip_uniform,
            no_flip_uniform,
            layout_2d,
            layout_2d_array,
            layout_cube,
            shader_2d,
            shader_2d_array,
            shader_cube,
            pipelines: HashMap::new(),
        }
    }

    /// The device owned by the generator.
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The number of cached blit pipelines.
    #[must_use]
    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Generates the mipmap chain of `texture` (upstream
    /// `WebGPUTexturePassUtils.generateMipmaps`).
    ///
    /// # Errors
    ///
    /// Returns [`TextureError::Mipmap`] when the texture has no mip levels, is
    /// a depth texture, or the format is not a color format.
    pub fn generate_mipmaps(
        &mut self,
        queue: &wgpu::Queue,
        texture: &GpuTexture,
    ) -> Result<(), TextureError> {
        if texture.mip_level_count <= 1 {
            return Err(TextureError::Mipmap(
                "texture has no mip levels to generate".to_string(),
            ));
        }
        if format_sample_type(texture.format) == TextureSampleType::Depth {
            return Err(TextureError::Mipmap(
                "depth textures do not support mipmap generation".to_string(),
            ));
        }
        let kind = match texture.view_dimension {
            TextureViewDimension::Cube | TextureViewDimension::CubeArray => MipmapKind::Cube,
            TextureViewDimension::D2Array => MipmapKind::Texture2DArray,
            _ => MipmapKind::Texture2D,
        };
        let pipeline = self.get_or_create_pipeline(texture.format, kind);
        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let layers = match kind {
            MipmapKind::Texture2D => 1,
            MipmapKind::Texture2DArray => texture.size.depth,
            MipmapKind::Cube => 6,
        };
        let uniform = if texture.version == 0 {
            &self.no_flip_uniform
        } else {
            &self.flip_uniform
        };
        for level in 1..texture.mip_level_count {
            let source_view = texture.texture.create_view(&TextureViewDescriptor {
                label: Some("mipmap-source"),
                dimension: Some(texture.view_dimension),
                base_mip_level: level - 1,
                mip_level_count: Some(1),
                ..TextureViewDescriptor::default()
            });
            let dest_view = texture.texture.create_view(&TextureViewDescriptor {
                label: Some("mipmap-dest"),
                dimension: Some(texture.view_dimension),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..TextureViewDescriptor::default()
            });
            let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("mipmap"),
                layout: &bind_group_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Sampler(&self.sampler),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&source_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer(uniform.as_binding()),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("mipmap"),
                });
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("mipmap"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &dest_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::TRANSPARENT),
                            store: StoreOp::Store,
                        },
                    })],
                    ..RenderPassDescriptor::default()
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..layers);
            }
            queue.submit(Some(encoder.finish()));
        }
        Ok(())
    }

    /// Returns the cached blit pipeline for `(format, kind)`, creating it on
    /// first use.
    fn get_or_create_pipeline(
        &mut self,
        format: TextureFormat,
        kind: MipmapKind,
    ) -> wgpu::RenderPipeline {
        if let Some(pipeline) = self.pipelines.get(&(format, kind)) {
            return pipeline.clone();
        }
        let pipeline = self.create_pipeline(format, kind);
        self.pipelines.insert((format, kind), pipeline.clone());
        pipeline
    }

    /// Creates the blit pipeline for `(format, kind)`.
    fn create_pipeline(&self, format: TextureFormat, kind: MipmapKind) -> wgpu::RenderPipeline {
        let (layout, shader) = match kind {
            MipmapKind::Texture2D => (&self.layout_2d, &self.shader_2d),
            MipmapKind::Texture2DArray => (&self.layout_2d_array, &self.shader_2d_array),
            MipmapKind::Cube => (&self.layout_cube, &self.shader_cube),
        };
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("mipmap"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("mipmap"),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: shader,
                    entry_point: Some("main_vs"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..PrimitiveState::default()
                },
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: Some(FragmentState {
                    module: shader,
                    entry_point: Some("main_frag"),
                    compilation_options: PipelineCompilationOptions::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}

/// Creates a mipmap blit bind-group layout for `view_dimension`.
fn mipmap_bind_group_layout(
    device: &wgpu::Device,
    view_dimension: TextureViewDimension,
    label: &str,
) -> BindGroupLayout {
    let sample_type = TextureSampleType::Float { filterable: true };
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type,
                    view_dimension,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(4),
                },
                count: None,
            },
        ],
    })
}

/// Errors produced by the texture helpers.
#[derive(Debug, thiserror::Error)]
pub enum TextureError {
    /// The format / type combination has no WebGPU representation.
    #[error("unsupported texture type: format {0:?}, type {1:?}")]
    UnsupportedType(PixelFormat, PixelType),
    /// The texture format is not supported for this operation.
    #[error("unsupported texture format: {0:?}")]
    UnsupportedFormat(TextureFormat),
    /// Canvas / video textures cannot be uploaded natively.
    #[error("canvas and video textures are not uploadable")]
    UnsupportedData,
    /// The uploaded data is shorter than the region requires.
    #[error("texture data length {actual} does not match the expected {expected} bytes")]
    DataLengthMismatch {
        /// The actual byte length.
        actual: usize,
        /// The expected byte length.
        expected: usize,
    },
    /// The texture could not be resized.
    #[error("texture resize failed: {0}")]
    Resize(String),
    /// The texture readback failed.
    #[error("texture readback failed: {0}")]
    Readback(String),
    /// Mipmap generation failed.
    #[error("mipmap generation failed: {0}")]
    Mipmap(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::test_utils::test_device;
    use three_materials::TextureMapping;

    fn rgba(width: u32, height: u32) -> DynamicImage {
        DynamicImage::new_rgba8(width, height)
    }

    #[test]
    fn texture_size_parity() {
        let texture = Texture::with_image(rgba(64, 32));
        let size = TextureSize::from_texture(&texture);
        assert_eq!(size, TextureSize::new(64, 32, 1));
        assert_eq!(size.to_vector3(), three_math::Vector3::new(64.0, 32.0, 1.0));
        assert_eq!(
            size.to_extent3d(),
            Extent3d {
                width: 64,
                height: 32,
                depth_or_array_layers: 1
            }
        );
        // No image -> 1x1x1 (upstream `image.width || 1`).
        assert_eq!(
            TextureSize::from_texture(&Texture::new()),
            TextureSize::one()
        );
        assert_eq!(
            TextureSize::from_texture(&Texture::with_data(TextureData::Data(vec![0u8; 4]))),
            TextureSize::one()
        );
        // Data textures carry their dimensions on the wrapper.
        let data_texture = DataTexture::new(vec![0u8; 16], 4, 4);
        assert_eq!(
            TextureSize::from_data_texture(&data_texture),
            TextureSize::new(4, 4, 1)
        );
        // Cube textures have depth 6.
        let faces: Vec<DynamicImage> = (0..6).map(|_| rgba(8, 8)).collect();
        let cube = CubeTexture::with_images(faces);
        assert_eq!(
            TextureSize::from_cube_texture(&cube),
            TextureSize::new(8, 8, 6)
        );
        let empty_cube = CubeTexture::new();
        assert_eq!(
            TextureSize::from_cube_texture(&empty_cube),
            TextureSize::new(1, 1, 6)
        );
    }

    #[test]
    fn texture_size_mip_size() {
        let size = TextureSize::new(256, 128, 8);
        assert_eq!(size.mip_size(0), size);
        assert_eq!(size.mip_size(1), TextureSize::new(128, 64, 4));
        assert_eq!(size.mip_size(8), TextureSize::new(1, 1, 1));
        assert_eq!(size.mip_size(9), TextureSize::new(1, 1, 1));
        assert_eq!(TextureSize::one().mip_size(4), TextureSize::one());
    }

    #[test]
    fn texture_from_texture() {
        // Acceptance test: texture_from_texture
        let mut texture = Texture::with_image(rgba(128, 64));
        texture.name = "albedo".to_string();
        texture.mark_needs_update();
        assert_eq!(
            TextureSize::from_texture(&texture),
            TextureSize::new(128, 64, 1)
        );
        assert_eq!(texture.image().as_image().unwrap().width(), 128);
        assert_eq!(texture.version, 1);
        // Cloning keeps the image.
        let cloned = texture.clone();
        assert_eq!(
            TextureSize::from_texture(&cloned),
            TextureSize::new(128, 64, 1)
        );
        // A texture without an image falls back to 1x1x1.
        let empty = Texture::new();
        assert_eq!(TextureSize::from_texture(&empty), TextureSize::one());
    }

    #[test]
    fn texture_kind_inference() {
        let texture = Texture::new();
        assert_eq!(TextureKind::from_texture(&texture), TextureKind::Texture2D);
        assert_eq!(
            TextureKind::from_texture(&texture).dimension(),
            TextureDimension::D2
        );
        assert_eq!(
            TextureKind::from_texture(&texture).view_dimension(),
            TextureViewDimension::D2
        );
        let mut array = Texture::new();
        array.is_array_texture = true;
        assert_eq!(
            TextureKind::from_texture(&array),
            TextureKind::Texture2DArray
        );
        assert_eq!(
            TextureKind::from_texture(&array).view_dimension(),
            TextureViewDimension::D2Array
        );
        let mut depth = Texture::new();
        depth.format = PixelFormat::Depth;
        assert_eq!(TextureKind::from_texture(&depth), TextureKind::Depth);
        assert!(TextureKind::Cube.is_cube());
        assert!(TextureKind::Depth.is_depth());
        assert_eq!(TextureKind::Texture3D.dimension(), TextureDimension::D3);
        assert_eq!(
            TextureKind::Texture3D.view_dimension(),
            TextureViewDimension::D3
        );
    }

    #[test]
    fn texture_format_mapping() {
        use three_materials::PixelFormat::*;
        use three_materials::PixelType::*;
        let srgb = ColorSpace::Srgb;
        let linear = ColorSpace::LinearSrgb;
        assert_eq!(
            texture_format(Rgba, UnsignedByte, srgb).unwrap(),
            TextureFormat::Rgba8UnormSrgb
        );
        assert_eq!(
            texture_format(Rgba, UnsignedByte, linear).unwrap(),
            TextureFormat::Rgba8Unorm
        );
        assert_eq!(
            texture_format(Rgba, Float, linear).unwrap(),
            TextureFormat::Rgba32Float
        );
        assert_eq!(
            texture_format(Rgba, HalfFloat, linear).unwrap(),
            TextureFormat::Rgba16Float
        );
        assert_eq!(
            texture_format(Rgba, Byte, linear).unwrap(),
            TextureFormat::Rgba8Snorm
        );
        assert_eq!(
            texture_format(Rgba, Int, linear).unwrap(),
            TextureFormat::Rgba32Sint
        );
        assert_eq!(
            texture_format(Rgba, UnsignedInt, linear).unwrap(),
            TextureFormat::Rgba32Uint
        );
        assert_eq!(
            texture_format(Rgba, UnsignedShort, linear).unwrap(),
            TextureFormat::Rgba16Uint
        );
        assert_eq!(
            texture_format_with(Rgba, UnsignedShort, linear, true, true).unwrap(),
            TextureFormat::Rgba16Unorm
        );
        assert_eq!(
            texture_format(Rgba, Short, linear).unwrap(),
            TextureFormat::Rgba16Sint
        );
        assert_eq!(
            texture_format_with(Rgba, Short, linear, true, true).unwrap(),
            TextureFormat::Rgba16Snorm
        );
        assert_eq!(
            texture_format(Red, UnsignedByte, linear).unwrap(),
            TextureFormat::R8Unorm
        );
        assert_eq!(
            texture_format(Red, Float, linear).unwrap(),
            TextureFormat::R32Float
        );
        assert_eq!(
            texture_format(Rg, UnsignedByte, linear).unwrap(),
            TextureFormat::Rg8Unorm
        );
        assert_eq!(
            texture_format(Rg, Float, linear).unwrap(),
            TextureFormat::Rg32Float
        );
        assert_eq!(
            texture_format(Rgb, UnsignedInt5999, linear).unwrap(),
            TextureFormat::Rgb9e5Ufloat
        );
        assert_eq!(
            texture_format(Rgb, UnsignedInt101111, linear).unwrap(),
            TextureFormat::Rg11b10Ufloat
        );
        assert_eq!(
            texture_format(Depth, UnsignedShort, linear).unwrap(),
            TextureFormat::Depth16Unorm
        );
        assert_eq!(
            texture_format(Depth, UnsignedInt, linear).unwrap(),
            TextureFormat::Depth24Plus
        );
        assert_eq!(
            texture_format(Depth, Float, linear).unwrap(),
            TextureFormat::Depth32Float
        );
        assert_eq!(
            texture_format(DepthStencil, UnsignedInt248, linear).unwrap(),
            TextureFormat::Depth24PlusStencil8
        );
        assert_eq!(
            texture_format(DepthStencil, Float, linear).unwrap(),
            TextureFormat::Depth32FloatStencil8
        );
        assert_eq!(
            texture_format(RedInteger, Int, linear).unwrap(),
            TextureFormat::R32Sint
        );
        assert_eq!(
            texture_format(RedInteger, UnsignedInt, linear).unwrap(),
            TextureFormat::R32Uint
        );
        assert_eq!(
            texture_format(RgInteger, Int, linear).unwrap(),
            TextureFormat::Rg32Sint
        );
        assert_eq!(
            texture_format(RgbaInteger, UnsignedInt, linear).unwrap(),
            TextureFormat::Rgba32Uint
        );
        // Unsupported combinations.
        assert!(texture_format(Alpha, UnsignedByte, linear).is_err());
        assert!(texture_format(Rgba, UnsignedShort4444, linear).is_err());
        assert!(texture_format(Rgb, UnsignedByte, linear).is_err());
    }

    #[test]
    fn bytes_per_texel_parity() {
        assert_eq!(bytes_per_texel(TextureFormat::R8Unorm), Some(1));
        assert_eq!(bytes_per_texel(TextureFormat::R16Float), Some(2));
        assert_eq!(bytes_per_texel(TextureFormat::Rgba8Unorm), Some(4));
        assert_eq!(bytes_per_texel(TextureFormat::Depth24Plus), Some(4));
        assert_eq!(bytes_per_texel(TextureFormat::Rgba16Float), Some(8));
        assert_eq!(bytes_per_texel(TextureFormat::Rgba32Float), Some(16));
        assert_eq!(bytes_per_texel(TextureFormat::Bgra8Unorm), Some(4));
        assert_eq!(bytes_per_texel(TextureFormat::Rgb9e5Ufloat), Some(4));
        assert_eq!(bytes_per_texel(TextureFormat::Bc1RgbaUnorm), None);
    }

    #[test]
    fn format_sample_type_parity() {
        assert_eq!(
            format_sample_type(TextureFormat::Rgba8Unorm),
            TextureSampleType::Float { filterable: true }
        );
        assert_eq!(
            format_sample_type(TextureFormat::Rgba8Uint),
            TextureSampleType::Uint
        );
        assert_eq!(
            format_sample_type(TextureFormat::Rgba32Sint),
            TextureSampleType::Sint
        );
        assert_eq!(
            format_sample_type(TextureFormat::Depth24Plus),
            TextureSampleType::Depth
        );
        assert_eq!(
            sampler_binding_type(TextureSampleType::Float { filterable: true }),
            SamplerBindingType::Filtering
        );
        assert_eq!(
            sampler_binding_type(TextureSampleType::Float { filterable: false }),
            SamplerBindingType::NonFiltering
        );
        assert_eq!(
            sampler_binding_type(TextureSampleType::Uint),
            SamplerBindingType::NonFiltering
        );
    }

    #[test]
    fn gpu_texture_descriptor_builder() {
        let descriptor =
            GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(256, 256, 1))
                .with_label("albedo")
                .with_mipmaps(9)
                .with_samples(4)
                .with_dimension(TextureDimension::D2)
                .with_usage(TextureUsages::TEXTURE_BINDING)
                .with_view_formats(vec![TextureFormat::Rgba8UnormSrgb])
                .with_binding_view_dimension(TextureViewDimension::D2);
        assert_eq!(descriptor.label, "albedo");
        assert_eq!(descriptor.mip_level_count, 9);
        assert_eq!(descriptor.sample_count, 4);
        assert_eq!(descriptor.usage, TextureUsages::TEXTURE_BINDING);
        assert_eq!(descriptor.view_formats, vec![TextureFormat::Rgba8UnormSrgb]);
        assert_eq!(
            descriptor.texture_binding_view_dimension,
            Some(TextureViewDimension::D2)
        );
        let wgpu_descriptor = descriptor.to_wgpu();
        assert_eq!(wgpu_descriptor.size.width, 256);
        assert_eq!(wgpu_descriptor.mip_level_count, 9);
        assert_eq!(wgpu_descriptor.label, Some("albedo"));
        // Defaults.
        let default = GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::one());
        assert_eq!(default.mip_level_count, 1);
        assert_eq!(default.sample_count, 1);
        assert_eq!(default.dimension, TextureDimension::D2);
        assert!(default.usage.contains(TextureUsages::TEXTURE_BINDING));
    }

    #[test]
    fn get_mip_levels_parity() {
        assert_eq!(get_mip_levels(&[], 256, 256), 9);
        assert_eq!(get_mip_levels(&[], 1, 1), 1);
        assert_eq!(get_mip_levels(&[], 100, 50), 7);
        assert_eq!(get_mip_levels(&[], 0, 0), 1);
        assert_eq!(get_mip_levels(&[], 512, 1), 10);
        let mipmaps = vec![
            Mipmap {
                width: 2,
                height: 2,
                data: vec![0u8; 16],
            },
            Mipmap {
                width: 1,
                height: 1,
                data: vec![0u8; 4],
            },
        ];
        assert_eq!(get_mip_levels(&mipmaps, 256, 256), 2);
    }

    #[test]
    fn needs_mipmaps_parity() {
        let mut texture = Texture::new();
        assert!(texture.generate_mipmaps);
        assert!(needs_mipmaps(&texture));
        texture.generate_mipmaps = false;
        assert!(!needs_mipmaps(&texture));
        texture.mipmaps.push(Mipmap {
            width: 1,
            height: 1,
            data: vec![0u8; 4],
        });
        assert!(needs_mipmaps(&texture));
    }

    #[test]
    fn sampler_key_parity() {
        let mut texture = Texture::new();
        texture.name = "albedo".to_string();
        let key = sampler_key(&texture);
        assert_eq!(
            key,
            format!(
                "{}-{}-{}-{}-{}-0",
                TextureFilter::LinearMipmapLinear.as_u32(),
                TextureFilter::Linear.as_u32(),
                Wrapping::ClampToEdge.as_u32(),
                Wrapping::ClampToEdge.as_u32(),
                1.0f32,
            )
        );
        let mut depth = Texture::new();
        depth.format = PixelFormat::Depth;
        assert!(sampler_key(&depth).ends_with("-1"));
    }

    #[test]
    fn sampler_descriptor_conversion() {
        let mut texture = Texture::new();
        texture.name = "albedo".to_string();
        texture.wrap_s = Wrapping::Repeat;
        texture.wrap_t = Wrapping::MirroredRepeat;
        texture.min_filter = TextureFilter::LinearMipmapLinear;
        texture.mag_filter = TextureFilter::Linear;
        texture.anisotropy = 8.0;
        let descriptor = sampler_descriptor(&texture);
        assert_eq!(descriptor.label, Some("albedo"));
        assert_eq!(descriptor.address_mode_u, wgpu::AddressMode::Repeat);
        assert_eq!(descriptor.address_mode_v, wgpu::AddressMode::MirrorRepeat);
        assert_eq!(descriptor.address_mode_w, wgpu::AddressMode::MirrorRepeat);
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.min_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.mipmap_filter, wgpu::MipmapFilterMode::Linear);
        assert_eq!(descriptor.anisotropy_clamp, 8);
        assert_eq!(descriptor.compare, None);
        // Nearest filters.
        let mut nearest = Texture::new();
        nearest.min_filter = TextureFilter::Nearest;
        nearest.mag_filter = TextureFilter::NearestMipmapNearest;
        let descriptor = sampler_descriptor(&nearest);
        assert_eq!(descriptor.min_filter, wgpu::FilterMode::Nearest);
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Nearest);
        assert_eq!(descriptor.mipmap_filter, wgpu::MipmapFilterMode::Nearest);
        assert_eq!(descriptor.anisotropy_clamp, 1);
        // Depth textures force nearest.
        let mut depth = Texture::new();
        depth.format = PixelFormat::Depth;
        depth.min_filter = TextureFilter::Linear;
        depth.mag_filter = TextureFilter::Linear;
        let descriptor = sampler_descriptor(&depth);
        assert_eq!(descriptor.min_filter, wgpu::FilterMode::Nearest);
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Nearest);
    }

    #[test]
    fn address_mode_and_filter_conversion() {
        assert_eq!(address_mode(Wrapping::Repeat), wgpu::AddressMode::Repeat);
        assert_eq!(
            address_mode(Wrapping::ClampToEdge),
            wgpu::AddressMode::ClampToEdge
        );
        assert_eq!(
            address_mode(Wrapping::MirroredRepeat),
            wgpu::AddressMode::MirrorRepeat
        );
        assert_eq!(
            filter_mode(TextureFilter::Nearest),
            wgpu::FilterMode::Nearest
        );
        assert_eq!(
            filter_mode(TextureFilter::NearestMipmapNearest),
            wgpu::FilterMode::Nearest
        );
        assert_eq!(
            filter_mode(TextureFilter::NearestMipmapLinear),
            wgpu::FilterMode::Nearest
        );
        assert_eq!(filter_mode(TextureFilter::Linear), wgpu::FilterMode::Linear);
        assert_eq!(
            filter_mode(TextureFilter::LinearMipmapNearest),
            wgpu::FilterMode::Linear
        );
        assert_eq!(
            filter_mode(TextureFilter::LinearMipmapLinear),
            wgpu::FilterMode::Linear
        );
        assert_eq!(
            mipmap_filter_mode(TextureFilter::NearestMipmapLinear),
            wgpu::MipmapFilterMode::Linear
        );
        assert_eq!(
            mipmap_filter_mode(TextureFilter::LinearMipmapLinear),
            wgpu::MipmapFilterMode::Linear
        );
        assert_eq!(
            mipmap_filter_mode(TextureFilter::Linear),
            wgpu::MipmapFilterMode::Nearest
        );
        assert_eq!(
            mipmap_filter_mode(TextureFilter::Nearest),
            wgpu::MipmapFilterMode::Nearest
        );
    }

    #[test]
    fn sampler_default() {
        // Acceptance test: sampler_default
        let sampler = Sampler::new("albedo");
        assert_eq!(sampler.name(), "albedo");
        assert_eq!(sampler.texture(), None);
        assert_eq!(sampler.version(), -1);
        assert_eq!(sampler.generation(), None);
        assert_eq!(sampler.sampler_key(), "");
        assert!(sampler.is_sampler());
        assert_eq!(sampler.visibility(), ShaderStages::empty());
        // set_texture resets the version.
        let mut sampler = Sampler::new("albedo");
        let uuid = Uuid::generate();
        sampler.set_texture(Some(uuid));
        assert_eq!(sampler.texture(), Some(uuid));
        assert_eq!(sampler.version(), -1);
        // update() returns true only when the version changes.
        let mut texture = Texture::with_image(rgba(4, 4));
        texture.mark_needs_update();
        assert!(sampler.update(&texture));
        assert_eq!(sampler.version(), 1);
        assert!(!sampler.update(&texture));
        // set_visibility accumulates.
        sampler.set_visibility(ShaderStages::FRAGMENT);
        sampler.set_visibility(ShaderStages::VERTEX);
        assert_eq!(
            sampler.visibility(),
            ShaderStages::FRAGMENT | ShaderStages::VERTEX
        );
        // reset / release.
        sampler.reset();
        assert_eq!(sampler.version(), -1);
        sampler.release();
        assert_eq!(sampler.texture(), None);
        // with_texture constructor.
        let sampler = Sampler::with_texture("normal", uuid);
        assert_eq!(sampler.texture(), Some(uuid));
    }

    #[test]
    fn sampled_texture_bindings() {
        let uuid = Uuid::generate();
        let mut sampled = SampledTexture::with_texture("base", uuid);
        assert_eq!(sampled.id(), sampled.id());
        assert_eq!(sampled.texture(), Some(uuid));
        assert!(!sampled.store());
        assert_eq!(sampled.mip_level(), 0);
        assert!(sampled.is_sampled_texture());
        assert!(sampled.is_sampler());
        sampled.set_store(true);
        sampled.set_mip_level(3);
        assert!(sampled.store());
        assert_eq!(sampled.mip_level(), 3);
        sampled.set_visibility(ShaderStages::FRAGMENT);
        assert_eq!(sampled.visibility(), ShaderStages::FRAGMENT);
        // Deref to Sampler.
        sampled.reset();
        assert_eq!(sampled.version(), -1);
        // The four binding kinds.
        let array = SampledArrayTexture::with_texture("array", uuid);
        assert!(array.is_sampled_array_texture());
        assert!(array.is_sampled_texture());
        assert_eq!(array.texture(), Some(uuid));
        let volume = Sampled3DTexture::with_texture("volume", uuid);
        assert!(volume.is_sampled_3d_texture());
        assert!(volume.is_sampled_texture());
        let cube = SampledCubeTexture::with_texture("cube", uuid);
        assert!(cube.is_sampled_cube_texture());
        assert!(cube.is_sampled_texture());
        // Ids are unique.
        let a = SampledTexture::new("a");
        let b = SampledTexture::new("b");
        assert_ne!(a.id(), b.id());
    }

    #[test]
    fn storage_texture_defaults() {
        let mut texture = StorageTexture::new(256, 256);
        assert_eq!(texture.width, 256);
        assert_eq!(texture.height, 256);
        assert_eq!(texture.texture.mag_filter, TextureFilter::Linear);
        assert_eq!(texture.texture.min_filter, TextureFilter::Linear);
        assert!(!texture.texture.generate_mipmaps);
        assert!(texture.is_storage_texture());
        // set_size disposes (bumps nothing but calls dispose) only on change.
        texture.set_size(256, 256);
        assert_eq!(texture.width, 256);
        texture.set_size(512, 512);
        assert_eq!(texture.width, 512);
        assert_eq!(texture.height, 512);
        // Default constructor (upstream `new StorageTexture()` = 1x1).
        let default = StorageTexture::new(1, 1);
        assert_eq!(default.width, 1);
        assert_eq!(default.height, 1);
    }

    #[test]
    fn sampler_cache_sharing() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("sampler_cache_sharing: no wgpu adapter available, skipping");
            return;
        };
        let mut cache = SamplerCache::new();
        assert_eq!(cache.len(), 0);
        let mut a = Texture::new();
        a.wrap_s = Wrapping::Repeat;
        let mut b = Texture::new();
        b.wrap_s = Wrapping::Repeat;
        b.name = "b".to_string();
        let key_a = sampler_key(&a);
        let key_b = sampler_key(&b);
        assert_eq!(key_a, key_b);
        let sampler_a = cache.get_or_create(&device, &key_a, &a);
        let sampler_b = cache.get_or_create(&device, &key_b, &b);
        assert_eq!(cache.len(), 1);
        // The same GPU sampler is returned for identical parameters.
        let _ = (sampler_a, sampler_b);
        assert!(cache.get(&key_a).is_some());
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn texture_upload_image() {
        // Acceptance test: texture_upload_image
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_upload_image: no wgpu adapter available, skipping");
            return;
        };
        let mut image = rgba(4, 4);
        // Paint a known pattern: red 2x2 top-left, green elsewhere.
        {
            let rgba8 = image.to_rgba8();
            let mut data = rgba8.into_raw();
            for y in 0..4 {
                for x in 0..4 {
                    let offset = ((y * 4 + x) * 4) as usize;
                    if x < 2 && y < 2 {
                        data[offset..offset + 4].copy_from_slice(&[255, 0, 0, 255]);
                    } else {
                        data[offset..offset + 4].copy_from_slice(&[0, 255, 0, 255]);
                    }
                }
            }
            image = DynamicImage::ImageRgba8(image::ImageBuffer::from_raw(4, 4, data).unwrap());
        }
        let mut texture = Texture::with_image(image);
        texture.flip_y = false;
        texture.generate_mipmaps = false;
        texture.mark_needs_update();
        let mut textures = Textures::new();
        let generation = textures
            .update_texture(&device, &queue, &texture, TextureKind::Texture2D)
            .unwrap();
        assert_eq!(generation, texture.version);
        let gpu = textures.get(texture.uuid).unwrap();
        assert_eq!(gpu.width(), 4);
        assert_eq!(gpu.height(), 4);
        assert_eq!(gpu.format, TextureFormat::Rgba8Unorm);
        // Read back and verify the pixel pattern.
        let bytes = gpu.read_bytes(&device, &queue).unwrap();
        assert_eq!(bytes.len(), 4 * 4 * 4);
        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let offset = ((y * 4 + x) * 4) as usize;
            [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]
        };
        assert_eq!(pixel(0, 0), [255, 0, 0, 255]);
        assert_eq!(pixel(3, 3), [0, 255, 0, 255]);
        // Second update with the same version is a no-op.
        let generation2 = textures
            .update_texture(&device, &queue, &texture, TextureKind::Texture2D)
            .unwrap();
        assert_eq!(generation2, generation);
        textures.dispose();
        assert_eq!(textures.len(), 0);
    }

    #[test]
    fn texture_upload_image_flip_y() {
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_upload_image_flip_y: no wgpu adapter available, skipping");
            return;
        };
        // Top row red, bottom row blue.
        let mut data = vec![0u8; 4 * 4 * 4];
        for x in 0..4 {
            let top = (x * 4) as usize;
            data[top..top + 4].copy_from_slice(&[255, 0, 0, 255]);
            let bottom = ((3 * 4 + x) * 4) as usize;
            data[bottom..bottom + 4].copy_from_slice(&[0, 0, 255, 255]);
        }
        let image = DynamicImage::ImageRgba8(image::ImageBuffer::from_raw(4, 4, data).unwrap());
        let mut texture = Texture::with_image(image);
        texture.flip_y = true;
        texture.generate_mipmaps = false;
        texture.mark_needs_update();
        let mut textures = Textures::new();
        textures
            .update_texture(&device, &queue, &texture, TextureKind::Texture2D)
            .unwrap();
        let gpu = textures.get(texture.uuid).unwrap();
        let bytes = gpu.read_bytes(&device, &queue).unwrap();
        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let offset = ((y * 4 + x) * 4) as usize;
            [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]
        };
        // flip_y=true inverts the rows.
        assert_eq!(pixel(0, 0), [0, 0, 255, 255]);
        assert_eq!(pixel(0, 3), [255, 0, 0, 255]);
    }

    #[test]
    fn texture_mipmaps() {
        // Acceptance test: texture_mipmaps
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_mipmaps: no wgpu adapter available, skipping");
            return;
        };
        // Upstream: for non-cube textures the mipmap array *includes* the
        // base level, so mipmaps[0] is written at level 0.
        let mut texture = Texture::with_image(rgba(4, 4));
        texture.generate_mipmaps = false;
        texture.flip_y = false;
        texture.mipmaps = vec![
            Mipmap {
                width: 4,
                height: 4,
                data: vec![1u8; 64],
            },
            Mipmap {
                width: 2,
                height: 2,
                data: vec![2u8; 16],
            },
        ];
        texture.mark_needs_update();
        let mut textures = Textures::new();
        textures
            .update_texture(&device, &queue, &texture, TextureKind::Texture2D)
            .unwrap();
        let gpu = textures.get(texture.uuid).unwrap();
        // 2 user mipmaps (the array includes the base level) = 2 levels.
        assert_eq!(gpu.mip_level_count, 2);
        let bytes = gpu.read_bytes(&device, &queue).unwrap();
        assert_eq!(bytes.len(), 4 * 4 * 4);
        assert!(bytes.iter().all(|byte| *byte == 1));
    }

    #[test]
    fn texture_cube() {
        // Acceptance test: texture_cube
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_cube: no wgpu adapter available, skipping");
            return;
        };
        let faces: Vec<DynamicImage> = (0..6)
            .map(|index| {
                let mut data = vec![0u8; 2 * 2 * 4];
                for texel in data.chunks_exact_mut(4) {
                    texel.copy_from_slice(&[index * 40, 0, 0, 255]);
                }
                DynamicImage::ImageRgba8(image::ImageBuffer::from_raw(2, 2, data).unwrap())
            })
            .collect();
        let mut cube = CubeTexture::with_images(faces);
        cube.texture.generate_mipmaps = false;
        cube.texture.mark_needs_update();
        let mut textures = Textures::new();
        textures
            .update_cube_texture(&device, &queue, &cube)
            .unwrap();
        let gpu = textures.get(cube.texture.uuid).unwrap();
        assert_eq!(gpu.width(), 2);
        assert_eq!(gpu.height(), 2);
        assert_eq!(gpu.depth_or_array_layers(), 6);
        assert_eq!(gpu.view_dimension, TextureViewDimension::Cube);
        assert_eq!(gpu.mip_level_count, 1);
        textures.dispose();
    }

    #[test]
    fn texture_depth() {
        // Acceptance test: texture_depth
        let Some((device, _queue)) = test_device() else {
            eprintln!("texture_depth: no wgpu adapter available, skipping");
            return;
        };
        let mut textures = Textures::new();
        let depth = textures.create_depth_texture(
            &device,
            TextureSize::new(256, 256, 1),
            TextureFormat::Depth24Plus,
            1,
            "depth",
        );
        assert_eq!(depth.format, TextureFormat::Depth24Plus);
        assert_eq!(depth.width(), 256);
        assert!(depth.usage.contains(TextureUsages::RENDER_ATTACHMENT));
        // Depth format mapping.
        let mut depth_texture = Texture::new();
        depth_texture.format = PixelFormat::Depth;
        depth_texture.type_ = PixelType::UnsignedInt;
        assert_eq!(
            TextureKind::from_texture(&depth_texture),
            TextureKind::Depth
        );
        let format = texture_format(
            PixelFormat::Depth,
            PixelType::UnsignedInt,
            ColorSpace::NoColorSpace,
        )
        .unwrap();
        assert_eq!(format, TextureFormat::Depth24Plus);
        textures.dispose();
    }

    #[test]
    fn texture_data_texture_upload() {
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_data_texture_upload: no wgpu adapter available, skipping");
            return;
        };
        let data: Vec<u8> = (0..16u8).collect();
        let mut data_texture = DataTexture::new(data.clone(), 2, 2);
        data_texture.mark_needs_update();
        let mut textures = Textures::new();
        textures
            .update_data_texture(&device, &queue, &data_texture)
            .unwrap();
        let gpu = textures.get(data_texture.texture.uuid).unwrap();
        assert_eq!(gpu.width(), 2);
        assert_eq!(gpu.height(), 2);
        let bytes = gpu.read_bytes(&device, &queue).unwrap();
        assert_eq!(&bytes[..16], &data[..]);
    }

    #[test]
    fn texture_default_textures() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("texture_default_textures: no wgpu adapter available, skipping");
            return;
        };
        let mut textures = Textures::new();
        let default = textures.default_texture(&device, TextureFormat::Rgba8Unorm);
        assert!(default.is_default);
        assert_eq!(default.width(), 1);
        assert_eq!(default.height(), 1);
        // The same GPU texture is shared.
        let default2 = textures.default_texture(&device, TextureFormat::Rgba8Unorm);
        assert_eq!(default.texture.size(), default2.texture.size());
        let cube = textures.default_cube_texture(&device, TextureFormat::Rgba8Unorm);
        assert!(cube.is_default);
        assert_eq!(cube.depth_or_array_layers(), 6);
        assert_eq!(cube.view_dimension, TextureViewDimension::Cube);
    }

    #[test]
    fn texture_update_sampler() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("texture_update_sampler: no wgpu adapter available, skipping");
            return;
        };
        let mut textures = Textures::new();
        let mut sampler = Sampler::new("albedo");
        let texture = Texture::with_image(rgba(4, 4));
        let (key, gpu_sampler) = textures.update_sampler(&device, &mut sampler, &texture);
        assert_eq!(key, sampler_key(&texture));
        assert_eq!(sampler.sampler_key(), key);
        assert_eq!(sampler.generation(), Some(texture.version));
        // The GPU sampler is cached and shared.
        let mut sampler2 = Sampler::new("albedo2");
        let (key2, gpu_sampler2) = textures.update_sampler(&device, &mut sampler2, &texture);
        assert_eq!(key2, key);
        let _ = (gpu_sampler, gpu_sampler2);
        assert_eq!(textures.sampler_cache().len(), 1);
    }

    #[test]
    fn texture_write_rgba8_flip_and_premultiply() {
        // Pure CPU helpers (no GPU required).
        let data = vec![
            255u8, 0, 0, 255, // row 0: red
            0, 0, 255, 255, // row 1: blue
        ];
        let flipped = flip_rows_rgba8(&data, 1, 2);
        assert_eq!(&flipped[..4], &[0, 0, 255, 255]);
        assert_eq!(&flipped[4..8], &[255, 0, 0, 255]);
        let mut premultiplied = vec![128u8, 64, 32, 128];
        premultiply_rgba8(&mut premultiplied);
        assert_eq!(premultiplied[0], 64);
        assert_eq!(premultiplied[1], 32);
        assert_eq!(premultiplied[2], 16);
        assert_eq!(premultiplied[3], 128);
        let mut bgra = vec![1u8, 2, 3, 4];
        swap_r_b(&mut bgra);
        assert_eq!(bgra, vec![3u8, 2, 1, 4]);
        // flip_rows with a 2-texel stride.
        let data = vec![1u8, 2, 3u8, 4];
        let flipped = flip_rows(&data, 1, 2, 2);
        assert_eq!(flipped, vec![3u8, 4, 1, 2]);
    }

    #[test]
    fn texture_write_texture_length_validation() {
        let Some((device, queue)) = test_device() else {
            eprintln!(
                "texture_write_texture_length_validation: no wgpu adapter available, skipping"
            );
            return;
        };
        let texture = GpuTexture::new(
            &device,
            &GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(4, 4, 1)),
        );
        // Too-short data is rejected.
        let result = texture.write_texture(
            &queue,
            &[0u8; 4],
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: None,
            },
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            0,
            0,
        );
        assert!(matches!(
            result,
            Err(TextureError::DataLengthMismatch { .. })
        ));
        // write_rgba8 validates too.
        let result = texture.write_rgba8(&queue, &[0u8; 4], 4, 4, false, 0, 0);
        assert!(matches!(
            result,
            Err(TextureError::DataLengthMismatch { .. })
        ));
    }

    #[test]
    fn texture_generate_mipmaps() {
        let Some((device, queue)) = test_device() else {
            eprintln!("texture_generate_mipmaps: no wgpu adapter available, skipping");
            return;
        };
        let descriptor =
            GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(4, 4, 1))
                .with_mipmaps(3)
                .with_usage(
                    TextureUsages::TEXTURE_BINDING
                        | TextureUsages::COPY_DST
                        | TextureUsages::COPY_SRC
                        | TextureUsages::RENDER_ATTACHMENT,
                )
                .with_label("mipmap-test");
        let texture = GpuTexture::new(&device, &descriptor);
        let mut generator = MipmapGenerator::new(device.clone(), &queue);
        generator.generate_mipmaps(&queue, &texture).unwrap();
        assert_eq!(generator.pipeline_count(), 1);
        // No mip levels -> error.
        let single = GpuTexture::new(
            &device,
            &GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::new(4, 4, 1)),
        );
        assert!(generator.generate_mipmaps(&queue, &single).is_err());
        // Depth -> error.
        let depth = GpuTexture::new(
            &device,
            &GpuTextureDescriptor::new(TextureFormat::Depth24Plus, TextureSize::new(4, 4, 1))
                .with_mipmaps(3),
        );
        assert!(generator.generate_mipmaps(&queue, &depth).is_err());
    }

    #[test]
    fn texture_mipmap_wgsl_validates() {
        // Every WGSL string must parse + validate with naga (contract §0.4).
        // CONTRACTS.md §9.4 spells the constructor as `Validator::new(ValidatorFlags::all())`;
        // naga 31 renamed the flag type to `ValidationFlags` and added a
        // `Capabilities` argument (see three-tsl/src/validate.rs).
        let sources = [
            mipmap_source_2d(),
            mipmap_source_2d_array(),
            mipmap_source_cube(),
        ];
        for source in sources {
            let module = naga::front::wgsl::parse_str(&source).expect("mipmap WGSL must parse");
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .expect("mipmap WGSL must validate");
        }
    }

    #[test]
    fn texture_mapping_cube_detection() {
        // CubeTexture sets mapping = CubeReflection and flip_y = false.
        let cube = CubeTexture::new();
        assert_eq!(cube.texture.mapping, TextureMapping::CubeReflection);
        assert!(!cube.texture.flip_y);
        let texture = Texture::new();
        assert_eq!(texture.mapping, TextureMapping::Uv);
        assert!(texture.flip_y);
    }
}
