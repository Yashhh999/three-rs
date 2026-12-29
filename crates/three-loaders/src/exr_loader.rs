//! OpenEXR (`.exr`) loader — 1:1 port of `examples/jsm/loaders/EXRLoader.js`,
//! backed by the [`exr`] crate.
//!
//! The upstream JavaScript contains a complete hand-written OpenEXR decoder
//! (RAW / RLE / ZIP / PIZ / PXR24 / B44 / B44A / DWA compression, Huffman +
//! wavelet decoding, …). This port delegates all of that to the `exr` crate
//! and re-implements only the **output-shaping** logic, which is where the
//! observable behaviour lives:
//!
//! * channel recognition (`R`/`G`/`B`/`A`, luma `Y`, luminance/chroma
//!   `Y`/`RY`/`BY`) and the `RGBA` / `RG` / `Red` output formats;
//! * the Rec.709 luminance/chroma → RGB conversion
//!   (`R = (1+RY)·Y`, `B = (1+BY)·Y`, `G = (Y − 0.2126R − 0.0722B)/0.7152`);
//! * vertical flipping (`flipY: false`, rows are written bottom-up);
//! * alpha filling (`1.0` / half-float `0x3C00`) and luma expansion;
//! * `HalfFloatType` (raw `u16` bit patterns) vs `FloatType` output;
//! * multi-part file selection via [`ExrLoader::part`].
//!
//! Three deliberate deviations from the JS, all documented here:
//!
//! * mixed pixel types within one file are converted **per channel** (the JS
//!   picks a single getter from the last recognised channel and misreads the
//!   others);
//! * deep data is rejected by `exr` (`no_deep_data()`), whereas the JS has a
//!   deep-scanline compositor;
//! * chroma-subsampled channels (`xSampling` / `ySampling` > 1) are not
//!   reconstructed: the `exr` crate 1.74 reads every channel at full
//!   resolution (its own `FIXME what about sub sampling??`), and the JS only
//!   replicates subsampled pixels for B44/B44A. Files that rely on chroma
//!   subsampling should be upsampled before decoding.
//!
//! ```
//! use three_loaders::exr_loader::{ExrDataType, ExrLoader};
//!
//! let loader = ExrLoader::new().set_data_type(ExrDataType::Float);
//! // let doc = loader.parse(&bytes)?;
//! assert_eq!(loader.output_format, three_loaders::exr_loader::ExrOutputFormat::Rgba);
//! ```

use std::collections::HashSet;
use std::io::Cursor;
// (`Path` is only used by the test module, which imports it itself.)

use exr::image::read::image::ReadLayers;
use exr::image::read::layers::ReadChannels;
use exr::image::read::read;
use exr::image::{Blocks, FlatImage, FlatSamples};
use exr::meta::attribute::{Compression, IntegerBounds, LineOrder, SampleType};
use thiserror::Error;
use three_math::{from_half_float, to_half_float};

use crate::loader::Loader;

/// Error type for [`ExrLoader`].
///
/// Mirrors the upstream `THREE.EXRLoader: …` messages plus the `exr` crate's
/// decode errors and IO errors.
#[derive(Debug, Error)]
pub enum ExrError {
    /// Decode error from the `exr` crate (bad magic, corrupt block, …).
    #[error("THREE.EXRLoader: exr error: {0}")]
    Exr(#[from] exr::error::Error),
    /// Upstream `THREE.EXRLoader: …` parse / unsupported-feature error.
    #[error("THREE.EXRLoader: {0}")]
    Parse(String),
    /// File system error while reading a URL.
    #[error("THREE.EXRLoader: io error: {0}")]
    Io(#[from] std::io::Error),
}

/// The texture type produced by [`ExrLoader`], mirroring the upstream
/// `HalfFloatType` / `FloatType` enum.
///
/// The default is [`ExrDataType::HalfFloat`] (upstream `this.type = HalfFloatType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrDataType {
    /// 16-bit half-float pixels, stored as raw `u16` bit patterns.
    #[default]
    HalfFloat,
    /// 32-bit float pixels.
    Float,
}

impl ExrDataType {
    /// Returns the upstream constant name (`"HalfFloatType"` / `"FloatType"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HalfFloat => "HalfFloatType",
            Self::Float => "FloatType",
        }
    }
}

/// The output pixel format, mirroring the upstream `RGBAFormat` / `RGFormat` /
/// `RedFormat` enum.
///
/// The default is [`ExrOutputFormat::Rgba`] (upstream `this.outputFormat = RGBAFormat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrOutputFormat {
    /// Four components (`RGBAFormat`).
    #[default]
    Rgba,
    /// Two components (`RGFormat`).
    Rg,
    /// One component (`RedFormat`).
    Red,
}

impl ExrOutputFormat {
    /// Returns the upstream constant name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rgba => "RGBAFormat",
            Self::Rg => "RGFormat",
            Self::Red => "RedFormat",
        }
    }
}

/// The pixel sample type of an OpenEXR channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExrSampleType {
    /// 32-bit unsigned integer (`UINT`).
    U32,
    /// 16-bit half float (`HALF`).
    F16,
    /// 32-bit float (`FLOAT`).
    F32,
}

impl ExrSampleType {
    /// Converts an `exr` crate sample type.
    #[must_use]
    pub fn from_exr(sample_type: SampleType) -> Self {
        match sample_type {
            SampleType::U32 => Self::U32,
            SampleType::F16 => Self::F16,
            SampleType::F32 => Self::F32,
        }
    }

    /// Returns the upstream numeric `pixelType` (`0`, `1` or `2`).
    #[must_use]
    pub fn as_pixel_type(self) -> i32 {
        match self {
            Self::U32 => 0,
            Self::F16 => 1,
            Self::F32 => 2,
        }
    }
}

/// OpenEXR compression method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrCompression {
    /// No compression.
    #[default]
    Uncompressed,
    /// Run-length encoding.
    Rle,
    /// ZIP, one scanline per block.
    Zip1,
    /// ZIP, 16 scanlines per block.
    Zip16,
    /// PIZ wavelet + Huffman.
    Piz,
    /// PXR24 (24-bit float).
    Pxr24,
    /// B44 block compression.
    B44,
    /// B44A block compression.
    B44a,
    /// DWA lossy, 32 scanlines.
    Dwaa,
    /// DWA lossy, 256 scanlines.
    Dwab,
    /// HTJ2K, 32 scanlines (unsupported by `exr`).
    Htj2k32,
    /// HTJ2K, 256 scanlines (unsupported by `exr`).
    Htj2k256,
}

impl ExrCompression {
    /// Converts an `exr` crate compression method.
    #[must_use]
    pub fn from_exr(compression: Compression) -> Self {
        match compression {
            Compression::Uncompressed => Self::Uncompressed,
            Compression::RLE => Self::Rle,
            Compression::ZIP1 => Self::Zip1,
            Compression::ZIP16 => Self::Zip16,
            Compression::PIZ => Self::Piz,
            Compression::PXR24 => Self::Pxr24,
            Compression::B44 => Self::B44,
            Compression::B44A => Self::B44a,
            Compression::DWAA(_) => Self::Dwaa,
            Compression::DWAB(_) => Self::Dwab,
            Compression::HTJ2K32 => Self::Htj2k32,
            Compression::HTJ2K256 => Self::Htj2k256,
        }
    }

    /// Returns the upstream compression name (`"NO_COMPRESSION"`, …).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uncompressed => "NO_COMPRESSION",
            Self::Rle => "RLE_COMPRESSION",
            Self::Zip1 => "ZIPS_COMPRESSION",
            Self::Zip16 => "ZIP_COMPRESSION",
            Self::Piz => "PIZ_COMPRESSION",
            Self::Pxr24 => "PXR24_COMPRESSION",
            Self::B44 => "B44_COMPRESSION",
            Self::B44a => "B44A_COMPRESSION",
            Self::Dwaa => "DWAA_COMPRESSION",
            Self::Dwab => "DWAB_COMPRESSION",
            Self::Htj2k32 => "HTJ2K32_COMPRESSION",
            Self::Htj2k256 => "HTJ2K256_COMPRESSION",
        }
    }
}

/// OpenEXR line order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrLineOrder {
    /// Increasing Y (upstream `INCREASING_Y`).
    #[default]
    Increasing,
    /// Decreasing Y (upstream `DECREASING_Y`).
    Decreasing,
    /// Random (upstream `RANDOM_Y`).
    Unspecified,
}

impl ExrLineOrder {
    /// Converts an `exr` crate line order.
    #[must_use]
    pub fn from_exr(line_order: LineOrder) -> Self {
        match line_order {
            LineOrder::Increasing => Self::Increasing,
            LineOrder::Decreasing => Self::Decreasing,
            LineOrder::Unspecified => Self::Unspecified,
        }
    }

    /// Returns the upstream line-order name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Increasing => "INCREASING_Y",
            Self::Decreasing => "DECREASING_Y",
            Self::Unspecified => "RANDOM_Y",
        }
    }
}

/// How the pixels of a layer are split into blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrBlocks {
    /// Scanline blocks (the number of lines depends on the compression).
    #[default]
    ScanLines,
    /// Tile blocks of the given `(width, height)` size.
    Tiles {
        /// Tile size in pixels.
        tile_size: (usize, usize),
    },
}

impl ExrBlocks {
    /// Converts an `exr` crate block description.
    #[must_use]
    pub fn from_exr(blocks: Blocks) -> Self {
        match blocks {
            Blocks::ScanLines => Self::ScanLines,
            Blocks::Tiles(tile_size) => Self::Tiles {
                tile_size: (tile_size.0, tile_size.1),
            },
        }
    }

    /// Returns `true` for tiled images.
    #[must_use]
    pub fn is_tiled(self) -> bool {
        matches!(self, Self::Tiles { .. })
    }
}

/// A single OpenEXR channel descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExrChannelInfo {
    /// Channel name (`"R"`, `"G"`, `"B"`, `"A"`, `"Y"`, …).
    pub name: String,
    /// Sample type.
    pub sample_type: ExrSampleType,
    /// `(x_sampling, y_sampling)` — chroma subsampling factors.
    pub sampling: (usize, usize),
    /// Whether the channel is quantized linearly (pLinear).
    pub quantize_linearly: bool,
}

/// Header metadata of the decoded part.
#[derive(Debug, Clone, Default)]
pub struct ExrHeaderInfo {
    /// All channels of the part, in file (alphabetical) order.
    pub channels: Vec<ExrChannelInfo>,
    /// Compression method.
    pub compression: ExrCompression,
    /// Line order.
    pub line_order: ExrLineOrder,
    /// Scanline or tile layout.
    pub blocks: ExrBlocks,
    /// `(x_min, y_min, x_max, y_max)` of the data window (upstream
    /// `dataWindow`). This is the layer's pixel rectangle and may differ from
    /// [`ExrHeaderInfo::display_window`] and from the origin.
    pub data_window: (i32, i32, i32, i32),
    /// `(x_min, y_min, x_max, y_max)` of the display window (upstream
    /// `displayWindow`), the global clipping rectangle.
    pub display_window: (i32, i32, i32, i32),
    /// Layer name, if the file has one.
    pub layer_name: Option<String>,
    /// Pixel aspect ratio (default `1.0`).
    pub pixel_aspect: f32,
}

/// An OpenEXR loader. 1:1 port of `EXRLoader`.
///
/// ```
/// use three_loaders::exr_loader::ExrLoader;
/// let loader = ExrLoader::new();
/// assert_eq!(loader.part, 0);
/// ```
#[derive(Debug, Clone)]
pub struct ExrLoader {
    /// The texture type (upstream `this.type`, default `HalfFloatType`).
    pub data_type: ExrDataType,
    /// The output pixel format (upstream `this.outputFormat`, default `RGBAFormat`).
    pub output_format: ExrOutputFormat,
    /// For multi-part files, the index of the part to load (upstream `this.part`).
    pub part: usize,
}

impl ExrLoader {
    /// Creates a loader with the upstream defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            data_type: ExrDataType::HalfFloat,
            output_format: ExrOutputFormat::Rgba,
            part: 0,
        }
    }

    /// Sets the texture type (upstream `setDataType`).
    #[must_use]
    pub fn set_data_type(mut self, data_type: ExrDataType) -> Self {
        self.data_type = data_type;
        self
    }

    /// Sets the output pixel format (upstream `setOutputFormat`).
    #[must_use]
    pub fn set_output_format(mut self, output_format: ExrOutputFormat) -> Self {
        self.output_format = output_format;
        self
    }

    /// Sets the part index for multi-part files (upstream `setPart`).
    #[must_use]
    pub fn set_part(mut self, part: usize) -> Self {
        self.part = part;
        self
    }

    /// Parses an OpenEXR buffer (upstream `parse(buffer)`).
    ///
    /// # Errors
    /// Returns [`ExrError`] when the file is corrupt, uses deep data, has
    /// unsupported channels, or the output format is invalid for the input.
    pub fn parse(&self, buffer: &[u8]) -> Result<ExrDocument, ExrError> {
        let image: FlatImage = read()
            .no_deep_data()
            .largest_resolution_level()
            .all_channels()
            .all_layers()
            .all_attributes()
            .from_buffered(Cursor::new(buffer))?;

        let layers = &image.layer_data;
        if layers.is_empty() {
            return Err(ExrError::Parse("no layers found in EXR file.".to_string()));
        }

        // Upstream: `partIndex = Math.max(0, Math.min(this.part, headers.length - 1))`.
        let part_index = self.part.min(layers.len() - 1);
        let layer = &layers[part_index];

        let width = layer.size.0;
        let height = layer.size.1;
        if width == 0 || height == 0 {
            return Err(ExrError::Parse(
                "EXR layer has zero resolution.".to_string(),
            ));
        }

        let display_window = image.attributes.display_window;
        let pixel_aspect = image.attributes.pixel_aspect;
        self.decode_layer(layer, width, height, display_window, pixel_aspect)
    }

    /// Loads and parses an OpenEXR file from `url` (upstream `load`).
    ///
    /// # Errors
    /// Returns [`ExrError::Io`] when the file cannot be read, or a parse error.
    pub fn load(&self, url: &str) -> Result<ExrDocument, ExrError> {
        let buffer = crate::loader::read_url_bytes(url)?;
        self.parse(&buffer)
    }

    /// Asynchronously loads and parses an OpenEXR file from `url`.
    pub fn load_async(&self, url: &str) -> impl Future<Output = Result<ExrDocument, ExrError>> {
        std::future::ready(self.load(url))
    }

    /// Decodes one layer into the upstream output layout.
    fn decode_layer(
        &self,
        layer: &exr::image::Layer<exr::image::AnyChannels<FlatSamples>>,
        width: usize,
        height: usize,
        display_window: IntegerBounds,
        pixel_aspect: f32,
    ) -> Result<ExrDocument, ExrError> {
        // --- channel recognition (upstream setupDecoder) -------------------
        let mut recognized: HashSet<String> = HashSet::new();
        let mut last_sample_type = None;
        for channel in &layer.channel_data.list {
            let name = channel.name.to_string();
            if matches!(name.as_str(), "BY" | "RY" | "Y" | "R" | "G" | "B" | "A") {
                recognized.insert(name);
                last_sample_type = Some(samples_sample_type(&channel.sample_data));
            }
        }
        let has = |name: &str| recognized.contains(name);

        let (input_channels, y_cb_cr) = if has("Y") && has("RY") && has("BY") {
            (4usize, true)
        } else if has("R") && has("G") && has("B") {
            (4, false)
        } else if has("Y") {
            (1, false)
        } else {
            return Err(ExrError::Parse(
                "file contains unsupported data channels.".to_string(),
            ));
        };

        let sample_type = last_sample_type
            .ok_or_else(|| ExrError::Parse("unsupported pixelType 0".to_string()))?;
        if sample_type == SampleType::U32 {
            return Err(ExrError::Parse(format!(
                "unsupported pixelType 0 for {}.",
                ExrCompression::from_exr(layer.encoding.compression).as_str()
            )));
        }

        // --- output format configuration ----------------------------------
        let mut fill_alpha = false;
        let mut should_expand = false;
        let mut output_channels: usize;
        let mut decode_channels: Vec<(&'static str, usize)>;
        let mut format = self.output_format;
        match (input_channels, self.output_format) {
            (4, ExrOutputFormat::Rgba) => {
                fill_alpha = !has("A");
                output_channels = 4;
                decode_channels = vec![("R", 0), ("G", 1), ("B", 2), ("A", 3)];
            }
            (4, ExrOutputFormat::Rg) => {
                output_channels = 2;
                decode_channels = vec![("R", 0), ("G", 1)];
            }
            (4, ExrOutputFormat::Red) => {
                output_channels = 1;
                decode_channels = vec![("R", 0)];
            }
            (1, ExrOutputFormat::Rgba) => {
                fill_alpha = true;
                output_channels = 4;
                should_expand = true;
                decode_channels = vec![("Y", 0)];
            }
            (1, ExrOutputFormat::Rg) => {
                output_channels = 2;
                should_expand = true;
                decode_channels = vec![("Y", 0)];
            }
            (1, ExrOutputFormat::Red) => {
                output_channels = 1;
                decode_channels = vec![("Y", 0)];
            }
            _ => {
                return Err(ExrError::Parse(
                    "invalid output format for specified file.".to_string(),
                ));
            }
        }

        // Luminance/chroma images always decode to RGBA.
        if y_cb_cr {
            format = ExrOutputFormat::Rgba;
            output_channels = 4;
            decode_channels = vec![("Y", 0), ("RY", 1), ("BY", 2)];
            fill_alpha = true;
        }

        // --- allocate output ----------------------------------------------
        let size = width * height * output_channels;
        let mut data = match self.data_type {
            ExrDataType::Float => ExrData::Float(vec![0.0f32; size]),
            ExrDataType::HalfFloat => ExrData::Half(vec![0u16; size]),
        };
        if fill_alpha {
            match &mut data {
                ExrData::Float(buffer) => buffer.fill(1.0),
                ExrData::Half(buffer) => buffer.fill(0x3C00),
            }
        }

        // --- fill (rows are written bottom-up, upstream flipY: false) ------
        match &mut data {
            ExrData::Float(out) => {
                fill_f32(out, layer, width, height, output_channels, &decode_channels);
            }
            ExrData::Half(out) => {
                fill_u16(out, layer, width, height, output_channels, &decode_channels);
            }
        }

        // --- luma expansion (upstream shouldExpand) ------------------------
        if should_expand {
            match &mut data {
                ExrData::Float(buffer) => {
                    if format == ExrOutputFormat::Rgba {
                        // Upstream: `byteArray[i + 2] = (byteArray[i + 1] = byteArray[i])`.
                        for i in (0..buffer.len()).step_by(4) {
                            buffer[i + 1] = buffer[i];
                            buffer[i + 2] = buffer[i + 1];
                        }
                    } else if format == ExrOutputFormat::Rg {
                        for i in (0..buffer.len()).step_by(2) {
                            buffer[i + 1] = buffer[i];
                        }
                    }
                }
                ExrData::Half(buffer) => {
                    if format == ExrOutputFormat::Rgba {
                        for i in (0..buffer.len()).step_by(4) {
                            buffer[i + 1] = buffer[i];
                            buffer[i + 2] = buffer[i + 1];
                        }
                    } else if format == ExrOutputFormat::Rg {
                        for i in (0..buffer.len()).step_by(2) {
                            buffer[i + 1] = buffer[i];
                        }
                    }
                }
            }
        }

        // --- luminance/chroma -> RGB (Rec.709) -----------------------------
        if y_cb_cr {
            let n_pixels = width * height;
            match &mut data {
                ExrData::Float(buffer) => {
                    for i in 0..n_pixels {
                        let base = i * 4;
                        let y = buffer[base];
                        let ry = buffer[base + 1];
                        let by = buffer[base + 2];
                        let r = (1.0 + ry) * y;
                        let b = (1.0 + by) * y;
                        buffer[base] = r.max(0.0);
                        buffer[base + 1] = ((y - r * 0.2126 - b * 0.0722) / 0.7152).max(0.0);
                        buffer[base + 2] = b.max(0.0);
                    }
                }
                ExrData::Half(buffer) => {
                    for i in 0..n_pixels {
                        let base = i * 4;
                        let y = from_half_float(buffer[base]);
                        let ry = from_half_float(buffer[base + 1]);
                        let by = from_half_float(buffer[base + 2]);
                        let r = (1.0 + ry) * y;
                        let b = (1.0 + by) * y;
                        buffer[base] = to_half_float(r.max(0.0));
                        buffer[base + 1] =
                            to_half_float(((y - r * 0.2126 - b * 0.0722) / 0.7152).max(0.0));
                        buffer[base + 2] = to_half_float(b.max(0.0));
                    }
                }
            }
        }

        // --- header metadata ----------------------------------------------
        // Upstream `EXRHeader.dataWindow` is the layer's data window, which can
        // differ from the display window and from the origin. The `exr` crate
        // exposes it as `layer_position` + `size` (see `Header::data_window`).
        let data_window = bounds_to_tuple(IntegerBounds::new(
            layer.attributes.layer_position,
            layer.size,
        ));
        let display_window = bounds_to_tuple(display_window);

        let channels = layer
            .channel_data
            .list
            .iter()
            .map(|channel| ExrChannelInfo {
                name: channel.name.to_string(),
                sample_type: ExrSampleType::from_exr(samples_sample_type(&channel.sample_data)),
                sampling: (channel.sampling.0, channel.sampling.1),
                quantize_linearly: channel.quantize_linearly,
            })
            .collect();

        let header = ExrHeaderInfo {
            channels,
            compression: ExrCompression::from_exr(layer.encoding.compression),
            line_order: ExrLineOrder::from_exr(layer.encoding.line_order),
            blocks: ExrBlocks::from_exr(layer.encoding.blocks),
            data_window,
            display_window,
            layer_name: layer
                .attributes
                .layer_name
                .as_ref()
                .map(ToString::to_string),
            pixel_aspect,
        };

        Ok(ExrDocument {
            width: u32::try_from(width).unwrap_or(u32::MAX),
            height: u32::try_from(height).unwrap_or(u32::MAX),
            data,
            format,
            header,
        })
    }
}

impl Default for ExrLoader {
    /// Returns [`ExrLoader::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Loader<ExrDocument> for ExrLoader {
    /// The error type returned by every method.
    type Error = ExrError;

    /// Constructs a new EXR loader.
    fn new() -> Self {
        Self::default()
    }

    /// Loads and parses an OpenEXR file from `url`.
    fn load(&self, url: &str) -> Result<ExrDocument, Self::Error> {
        ExrLoader::load(self, url)
    }

    /// Asynchronously loads and parses an OpenEXR file from `url`.
    fn load_async(&self, url: &str) -> impl Future<Output = Result<ExrDocument, Self::Error>> {
        ExrLoader::load_async(self, url)
    }

    /// Parses OpenEXR `data` into an [`ExrDocument`].
    fn parse(&self, data: &[u8]) -> Result<ExrDocument, Self::Error> {
        ExrLoader::parse(self, data)
    }
}

/// Converts an [`IntegerBounds`] to the upstream `(xMin, yMin, xMax, yMax)`
/// tuple, whose maximum is inclusive (unlike `IntegerBounds::size`).
fn bounds_to_tuple(bounds: IntegerBounds) -> (i32, i32, i32, i32) {
    let x_min = bounds.position.0;
    let y_min = bounds.position.1;
    let x_max = x_min + i32::try_from(bounds.size.0).unwrap_or(i32::MAX) - 1;
    let y_max = y_min + i32::try_from(bounds.size.1).unwrap_or(i32::MAX) - 1;
    (x_min, y_min, x_max, y_max)
}

/// Returns the sample type encoded in a `FlatSamples` vector.
fn samples_sample_type(samples: &FlatSamples) -> SampleType {
    match samples {
        FlatSamples::F16(_) => SampleType::F16,
        FlatSamples::F32(_) => SampleType::F32,
        FlatSamples::U32(_) => SampleType::U32,
    }
}

/// Fills a `f32` output buffer from one layer's channels.
fn fill_f32(
    out: &mut [f32],
    layer: &exr::image::Layer<exr::image::AnyChannels<FlatSamples>>,
    width: usize,
    height: usize,
    output_channels: usize,
    decode_channels: &[(&'static str, usize)],
) {
    for channel in &layer.channel_data.list {
        let name = channel.name.to_string();
        let Some(&(_, c_off)) = decode_channels.iter().find(|(n, _)| *n == name) else {
            continue;
        };
        match &channel.sample_data {
            FlatSamples::F16(samples) => {
                for y in 0..height {
                    let out_line = (height - 1 - y) * width * output_channels;
                    for x in 0..width {
                        out[out_line + x * output_channels + c_off] =
                            samples[y * width + x].to_f32();
                    }
                }
            }
            FlatSamples::F32(samples) => {
                for y in 0..height {
                    let out_line = (height - 1 - y) * width * output_channels;
                    for x in 0..width {
                        out[out_line + x * output_channels + c_off] = samples[y * width + x];
                    }
                }
            }
            FlatSamples::U32(_) => {}
        }
    }
}

/// Fills a `u16` (half-float bit pattern) output buffer from one layer's channels.
fn fill_u16(
    out: &mut [u16],
    layer: &exr::image::Layer<exr::image::AnyChannels<FlatSamples>>,
    width: usize,
    height: usize,
    output_channels: usize,
    decode_channels: &[(&'static str, usize)],
) {
    for channel in &layer.channel_data.list {
        let name = channel.name.to_string();
        let Some(&(_, c_off)) = decode_channels.iter().find(|(n, _)| *n == name) else {
            continue;
        };
        match &channel.sample_data {
            FlatSamples::F16(samples) => {
                for y in 0..height {
                    let out_line = (height - 1 - y) * width * output_channels;
                    for x in 0..width {
                        out[out_line + x * output_channels + c_off] =
                            samples[y * width + x].to_bits();
                    }
                }
            }
            FlatSamples::F32(samples) => {
                for y in 0..height {
                    let out_line = (height - 1 - y) * width * output_channels;
                    for x in 0..width {
                        out[out_line + x * output_channels + c_off] =
                            to_half_float(samples[y * width + x]);
                    }
                }
            }
            FlatSamples::U32(_) => {}
        }
    }
}

/// The result of [`ExrLoader::parse`].
///
/// Mirrors the upstream `DataTextureLoader~TexData` return value:
/// `width`, `height`, `data`, `format`, `colorSpace = LinearSRGBColorSpace`,
/// `type`, `minFilter = magFilter = LinearFilter`, `generateMipmaps = false`,
/// `flipY = false`.
#[derive(Debug, Clone)]
pub struct ExrDocument {
    /// Image width in pixels (upstream `width`).
    pub width: u32,
    /// Image height in pixels (upstream `height`).
    pub height: u32,
    /// Decoded pixel data (upstream `data`).
    pub data: ExrData,
    /// The output pixel format (upstream `format`).
    pub format: ExrOutputFormat,
    /// Header metadata of the decoded part (upstream `header`).
    pub header: ExrHeaderInfo,
}

impl ExrDocument {
    /// Returns the number of pixels (`data.len() / output_channels`).
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        self.data.len() / self.channel_count()
    }

    /// Returns the number of output channels for [`ExrDocument::format`].
    #[must_use]
    pub fn channel_count(&self) -> usize {
        match self.format {
            ExrOutputFormat::Rgba => 4,
            ExrOutputFormat::Rg => 2,
            ExrOutputFormat::Red => 1,
        }
    }

    /// Returns the pixel data as `f32`, converting half-float data when
    /// necessary (upstream `DataUtils.fromHalfFloat`).
    #[must_use]
    pub fn to_rgba_f32(&self) -> Vec<f32> {
        match &self.data {
            ExrData::Float(data) => data.clone(),
            ExrData::Half(data) => data.iter().map(|&h| from_half_float(h)).collect(),
        }
    }

    /// Returns the texture color space: always
    /// [`three_math::ColorSpace::LinearSrgb`] (upstream `LinearSRGBColorSpace`).
    #[must_use]
    pub fn color_space(&self) -> three_math::ColorSpace {
        three_math::ColorSpace::LinearSrgb
    }

    /// Returns the texture flip flag: always `false` (upstream `flipY: false`).
    #[must_use]
    pub fn flip_y(&self) -> bool {
        false
    }

    /// Returns whether mipmaps should be generated: always `false`
    /// (upstream `generateMipmaps: false`).
    #[must_use]
    pub fn generate_mipmaps(&self) -> bool {
        false
    }

    /// Returns the pixel type of the decoded data (upstream `type`).
    #[must_use]
    pub fn data_type(&self) -> ExrDataType {
        match &self.data {
            ExrData::Float(_) => ExrDataType::Float,
            ExrData::Half(_) => ExrDataType::HalfFloat,
        }
    }

    /// Returns the texture minification filter: always
    /// [`three_materials::TextureFilter::Linear`] (upstream `LinearFilter`).
    #[must_use]
    pub fn min_filter(&self) -> three_materials::TextureFilter {
        three_materials::TextureFilter::Linear
    }

    /// Returns the texture magnification filter: always
    /// [`three_materials::TextureFilter::Linear`] (upstream `LinearFilter`).
    #[must_use]
    pub fn mag_filter(&self) -> three_materials::TextureFilter {
        three_materials::TextureFilter::Linear
    }
}

/// Decoded OpenEXR pixel data.
#[derive(Debug, Clone, PartialEq)]
pub enum ExrData {
    /// 32-bit float pixels.
    Float(Vec<f32>),
    /// 16-bit half-float pixels, raw bit patterns.
    Half(Vec<u16>),
}

impl ExrData {
    /// Returns the number of elements (4 per pixel for RGBA).
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Float(data) => data.len(),
            Self::Half(data) => data.len(),
        }
    }

    /// Returns `true` when there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the data as `f32` slice, or `None` for half-float data.
    #[must_use]
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::Float(data) => Some(data),
            Self::Half(_) => None,
        }
    }

    /// Returns the data as raw half-float bits, or `None` for float data.
    #[must_use]
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::Half(data) => Some(data),
            Self::Float(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::*;
    // Rust 1.100 introduces an unstable primitive `f16` that shadows the
    // `half::f16` re-exported by `exr::prelude`; alias it explicitly.
    use exr::prelude::f16 as HalfF16;
    use std::path::{Path, PathBuf};

    fn temp_dir() -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("three_rs_exr_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read_exr(path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap()
    }

    fn assert_approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "expected {b}, got {a}");
    }

    /// Looser comparison for lossy compressions (PXR24 truncates `f32` to 24
    /// bits, so the last few ulps differ).
    fn assert_approx_eps(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() < eps, "expected {b}, got {a}");
    }

    fn cleanup(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_exr_loader_defaults() {
        let loader = ExrLoader::new();
        assert_eq!(loader.data_type, ExrDataType::HalfFloat);
        assert_eq!(loader.output_format, ExrOutputFormat::Rgba);
        assert_eq!(loader.part, 0);
        assert_eq!(ExrLoader::default().data_type, ExrDataType::HalfFloat);
        assert_eq!(ExrDataType::HalfFloat.as_str(), "HalfFloatType");
        assert_eq!(ExrDataType::Float.as_str(), "FloatType");
        assert_eq!(ExrOutputFormat::Rgba.as_str(), "RGBAFormat");
        assert_eq!(ExrOutputFormat::Rg.as_str(), "RGFormat");
        assert_eq!(ExrOutputFormat::Red.as_str(), "RedFormat");
        assert_eq!(ExrSampleType::U32.as_pixel_type(), 0);
        assert_eq!(ExrSampleType::F16.as_pixel_type(), 1);
        assert_eq!(ExrSampleType::F32.as_pixel_type(), 2);
        assert_eq!(ExrCompression::Uncompressed.as_str(), "NO_COMPRESSION");
        assert_eq!(ExrCompression::Zip16.as_str(), "ZIP_COMPRESSION");
        assert_eq!(ExrCompression::Piz.as_str(), "PIZ_COMPRESSION");
        assert_eq!(ExrCompression::Dwab.as_str(), "DWAB_COMPRESSION");
        assert_eq!(ExrLineOrder::Increasing.as_str(), "INCREASING_Y");
        assert_eq!(ExrLineOrder::Decreasing.as_str(), "DECREASING_Y");
        assert_eq!(ExrLineOrder::Unspecified.as_str(), "RANDOM_Y");
        assert!(!ExrBlocks::ScanLines.is_tiled());
        assert!(
            ExrBlocks::Tiles {
                tile_size: (64, 64)
            }
            .is_tiled()
        );
        let loader = loader
            .set_data_type(ExrDataType::Float)
            .set_output_format(ExrOutputFormat::Rg)
            .set_part(2);
        assert_eq!(loader.data_type, ExrDataType::Float);
        assert_eq!(loader.output_format, ExrOutputFormat::Rg);
        assert_eq!(loader.part, 2);
    }

    #[test]
    fn test_exr_enum_conversions() {
        assert_eq!(ExrSampleType::from_exr(SampleType::U32), ExrSampleType::U32);
        assert_eq!(ExrSampleType::from_exr(SampleType::F16), ExrSampleType::F16);
        assert_eq!(ExrSampleType::from_exr(SampleType::F32), ExrSampleType::F32);
        assert_eq!(
            ExrCompression::from_exr(Compression::Uncompressed),
            ExrCompression::Uncompressed
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::RLE),
            ExrCompression::Rle
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::ZIP1),
            ExrCompression::Zip1
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::ZIP16),
            ExrCompression::Zip16
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::PIZ),
            ExrCompression::Piz
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::PXR24),
            ExrCompression::Pxr24
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::B44),
            ExrCompression::B44
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::B44A),
            ExrCompression::B44a
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::DWAA(None)),
            ExrCompression::Dwaa
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::DWAB(None)),
            ExrCompression::Dwab
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::HTJ2K32),
            ExrCompression::Htj2k32
        );
        assert_eq!(
            ExrCompression::from_exr(Compression::HTJ2K256),
            ExrCompression::Htj2k256
        );
        assert_eq!(
            ExrLineOrder::from_exr(LineOrder::Increasing),
            ExrLineOrder::Increasing
        );
        assert_eq!(
            ExrLineOrder::from_exr(LineOrder::Decreasing),
            ExrLineOrder::Decreasing
        );
        assert_eq!(
            ExrLineOrder::from_exr(LineOrder::Unspecified),
            ExrLineOrder::Unspecified
        );
        assert_eq!(ExrBlocks::from_exr(Blocks::ScanLines), ExrBlocks::ScanLines);
        assert_eq!(
            ExrBlocks::from_exr(Blocks::Tiles(Vec2(32, 16))),
            ExrBlocks::Tiles {
                tile_size: (32, 16)
            }
        );
    }

    #[test]
    fn test_exr_scanline_parse() {
        let dir = temp_dir();
        let path = dir.join("rgba.exr");
        write_rgba_file(&path, 2, 2, |x, y| {
            let r = if x == 0 { 1.0 } else { 0.5 };
            let g = if y == 0 { 0.25 } else { 0.0 };
            (r, g, 0.125, 1.0)
        })
        .unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.width, 2);
        assert_eq!(doc.height, 2);
        assert_eq!(doc.format, ExrOutputFormat::Rgba);
        assert_eq!(doc.channel_count(), 4);
        assert_eq!(doc.pixel_count(), 4);
        assert_eq!(doc.header.channels.len(), 4);
        // `write_rgba_file` uses `Encoding::default()` == `FAST_LOSSLESS`
        // (RLE compression, 64x64 tiles).
        assert_eq!(doc.header.compression, ExrCompression::Rle);
        assert_eq!(
            doc.header.blocks,
            ExrBlocks::Tiles {
                tile_size: (64, 64)
            }
        );
        assert_eq!(doc.header.data_window, (0, 0, 1, 1));
        assert!(!doc.flip_y());
        assert!(!doc.generate_mipmaps());
        assert_eq!(doc.color_space(), three_math::ColorSpace::LinearSrgb);

        let rgba = doc.to_rgba_f32();
        // Output row 0 == source row 1 (vertical flip).
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.0);
        assert_approx(rgba[2], 0.125);
        assert_approx(rgba[3], 1.0);
        // Output row 1 == source row 0.
        assert_approx(rgba[8], 1.0);
        assert_approx(rgba[9], 0.25);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_half_float() {
        let dir = temp_dir();
        let path = dir.join("half.exr");
        write_rgba_file(&path, 1, 1, |_, _| (1.0f32, 0.5f32, 0.25f32, 1.0f32)).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new().parse(&bytes).unwrap();
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half.len(), 4);
        assert_eq!(half[0], to_half_float(1.0));
        assert_eq!(half[1], to_half_float(0.5));
        assert_eq!(half[2], to_half_float(0.25));
        assert_eq!(half[3], to_half_float(1.0));
        assert_eq!(doc.to_rgba_f32()[0], 1.0);
        assert_eq!(doc.to_rgba_f32()[2], 0.25);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_vertical_flip() {
        let dir = temp_dir();
        let path = dir.join("flip.exr");
        write_rgba_file(&path, 1, 2, |_, y| {
            if y == 0 {
                (1.0, 0.0, 0.0, 1.0)
            } else {
                (0.0, 0.0, 1.0, 1.0)
            }
        })
        .unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_approx(rgba[0], 0.0);
        assert_approx(rgba[2], 1.0);
        assert_approx(rgba[4], 1.0);
        assert_approx(rgba[6], 0.0);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_alpha_fill() {
        let dir = temp_dir();
        let path = dir.join("rgb.exr");
        write_rgb_file(&path, 1, 1, |_, _| (0.5f32, 0.25f32, 0.125f32)).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        assert_eq!(rgba.len(), 4);
        assert_approx(rgba[0], 0.5);
        assert_approx(rgba[1], 0.25);
        assert_approx(rgba[2], 0.125);
        assert_approx(rgba[3], 1.0);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_output_formats() {
        let dir = temp_dir();
        let path = dir.join("fmt.exr");
        write_rgba_file(&path, 1, 1, |_, _| (1.0f32, 0.5f32, 0.25f32, 1.0f32)).unwrap();
        let bytes = read_exr(&path);

        let doc = ExrLoader::new()
            .set_output_format(ExrOutputFormat::Rg)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.channel_count(), 2);
        assert_eq!(doc.format, ExrOutputFormat::Rg);
        let rg = doc.to_rgba_f32();
        assert_eq!(rg.len(), 2);
        assert_approx(rg[0], 1.0);
        assert_approx(rg[1], 0.5);

        let doc = ExrLoader::new()
            .set_output_format(ExrOutputFormat::Red)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.channel_count(), 1);
        assert_eq!(doc.format, ExrOutputFormat::Red);
        let red = doc.to_rgba_f32();
        assert_eq!(red.len(), 1);
        assert_approx(red[0], 1.0);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_luma_expand() {
        let dir = temp_dir();
        let path = dir.join("luma.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<f32>("Y")
            .with_pixel_fn(|_pos| (0.5f32,));
        let image = Image::from_channels((2, 2), pixels);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.channel_count(), 4);
        assert_eq!(doc.header.channels.len(), 1);
        let rgba = doc.to_rgba_f32();
        for i in 0..4 {
            assert_approx(rgba[i * 4], 0.5);
            assert_approx(rgba[i * 4 + 1], 0.5);
            assert_approx(rgba[i * 4 + 2], 0.5);
            assert_approx(rgba[i * 4 + 3], 1.0);
        }
        cleanup(&dir);
    }

    #[test]
    fn test_exr_luma_rg_format() {
        let dir = temp_dir();
        let path = dir.join("luma_rg.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<f32>("Y")
            .with_pixel_fn(|_pos| (0.25f32,));
        let image = Image::from_channels((1, 1), pixels);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_output_format(ExrOutputFormat::Rg)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.channel_count(), 2);
        let rg = doc.to_rgba_f32();
        assert_approx(rg[0], 0.25);
        assert_approx(rg[1], 0.25);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_ycbcr() {
        let dir = temp_dir();
        let path = dir.join("ycbcr.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<f32>("Y")
            .with_channel::<f32>("RY")
            .with_channel::<f32>("BY")
            .with_pixel_fn(|_pos| (0.5f32, 0.0f32, 0.0f32));
        let image = Image::from_channels((1, 1), pixels);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.channel_count(), 4);
        let rgba = doc.to_rgba_f32();
        // R = (1+0)*0.5 = 0.5, B = 0.5, G = (0.5 - 0.5*0.2126 - 0.5*0.0722)/0.7152 = 0.5
        assert_approx(rgba[0], 0.5);
        assert_approx(rgba[1], 0.5);
        assert_approx(rgba[2], 0.5);
        assert_approx(rgba[3], 1.0);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_ycbcr_chroma() {
        let dir = temp_dir();
        let path = dir.join("ycbcr2.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<f32>("Y")
            .with_channel::<f32>("RY")
            .with_channel::<f32>("BY")
            .with_pixel_fn(|_pos| (0.5f32, 0.5f32, -0.5f32));
        let image = Image::from_channels((1, 1), pixels);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        let rgba = doc.to_rgba_f32();
        let r = 0.75;
        let b = 0.25;
        let g = (0.5 - r * 0.2126 - b * 0.0722) / 0.7152;
        assert_approx(rgba[0], r);
        assert_approx(rgba[1], g);
        assert_approx(rgba[2], b);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_tile_parse() {
        let dir = temp_dir();
        let path = dir.join("tiled.exr");
        let layer = Layer::new(
            Vec2(2, 2),
            LayerAttributes::named("tiled"),
            Encoding {
                compression: Compression::Uncompressed,
                blocks: Blocks::Tiles(Vec2(64, 64)),
                line_order: LineOrder::Increasing,
            },
            SpecificChannels::rgba(|_pos| (1.0f32, 0.5f32, 0.25f32, 1.0f32)),
        );
        let attributes = ImageAttributes::new(IntegerBounds::from_dimensions(Vec2(2, 2)));
        let image = Image::empty(attributes).with_layer(layer);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.width, 2);
        assert_eq!(doc.height, 2);
        assert!(doc.header.blocks.is_tiled());
        assert_eq!(
            doc.header.blocks,
            ExrBlocks::Tiles {
                tile_size: (64, 64)
            }
        );
        assert_eq!(doc.header.layer_name.as_deref(), Some("tiled"));
        let rgba = doc.to_rgba_f32();
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.5);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_compression() {
        let dir = temp_dir();
        for (name, compression) in [
            ("zip16", Compression::ZIP16),
            ("zip1", Compression::ZIP1),
            ("rle", Compression::RLE),
            ("piz", Compression::PIZ),
            ("pxr24", Compression::PXR24),
        ] {
            let path = dir.join(format!("{name}.exr"));
            let pixels = SpecificChannels::build()
                .with_channel::<f32>("R")
                .with_channel::<f32>("G")
                .with_channel::<f32>("B")
                .with_pixel_fn(|pos| {
                    (
                        0.5f32 + pos.0 as f32 * 0.1,
                        0.25f32 + pos.1 as f32 * 0.1,
                        0.125f32,
                    )
                });
            let image = Image::from_encoded_channels(
                (4, 4),
                Encoding {
                    compression,
                    blocks: Blocks::ScanLines,
                    line_order: LineOrder::Increasing,
                },
                pixels,
            );
            image.write().to_file(&path).unwrap();
            let bytes = read_exr(&path);
            let doc = ExrLoader::new()
                .set_data_type(ExrDataType::Float)
                .parse(&bytes)
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(doc.width, 4);
            assert_eq!(doc.height, 4);
            let rgba = doc.to_rgba_f32();
            // Output row 0 == source row 3 (vertical flip). PXR24 is lossy
            // for `f32`, so use a looser tolerance.
            assert_approx_eps(rgba[0], 0.5, 1e-3);
            assert_approx_eps(rgba[1], 0.55, 1e-3);
            assert_approx_eps(rgba[2], 0.125, 1e-3);
        }
        cleanup(&dir);
    }

    #[test]
    fn test_exr_multi_layer() {
        let dir = temp_dir();
        let path = dir.join("layers.exr");
        let layer1 = Layer::new(
            Vec2(2, 2),
            LayerAttributes::named("one"),
            Encoding::FAST_LOSSLESS,
            SpecificChannels::rgba(|_pos| (1.0f32, 0.0f32, 0.0f32, 1.0f32)),
        );
        let layer2 = Layer::new(
            Vec2(2, 2),
            LayerAttributes::named("two"),
            Encoding::FAST_LOSSLESS,
            SpecificChannels::rgba(|_pos| (0.0f32, 1.0f32, 0.0f32, 1.0f32)),
        );
        let attributes = ImageAttributes::new(IntegerBounds::from_dimensions(Vec2(2, 2)));
        let image = Image::empty(attributes)
            .with_layer(layer1)
            .with_layer(layer2);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);

        let doc0 = ExrLoader::new()
            .set_part(0)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc0.header.layer_name.as_deref(), Some("one"));
        assert_approx(doc0.to_rgba_f32()[0], 1.0);
        assert_approx(doc0.to_rgba_f32()[1], 0.0);

        let doc1 = ExrLoader::new()
            .set_part(1)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc1.header.layer_name.as_deref(), Some("two"));
        assert_approx(doc1.to_rgba_f32()[0], 0.0);
        assert_approx(doc1.to_rgba_f32()[1], 1.0);

        // Out-of-range part index clamps to the last layer.
        let doc2 = ExrLoader::new()
            .set_part(99)
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_approx(doc2.to_rgba_f32()[1], 1.0);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_errors() {
        let err = ExrLoader::new().parse(&[]).unwrap_err();
        assert!(matches!(err, ExrError::Exr(_)));
        let err = ExrLoader::new().parse(b"not an exr file").unwrap_err();
        assert!(matches!(err, ExrError::Exr(_)));
        assert!(err.to_string().contains("THREE.EXRLoader"));
    }

    #[test]
    fn test_exr_load_from_file() {
        let dir = temp_dir();
        let path = dir.join("load.exr");
        write_rgba_file(&path, 1, 1, |_, _| (1.0f32, 0.5f32, 0.25f32, 1.0f32)).unwrap();
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .load(path.to_str().unwrap())
            .unwrap();
        assert_eq!(doc.width, 1);
        assert_approx(doc.to_rgba_f32()[0], 1.0);
        let err = ExrLoader::new()
            .load("C:\\definitely\\not\\here.exr")
            .unwrap_err();
        assert!(matches!(err, ExrError::Io(_)));
        cleanup(&dir);
    }

    #[test]
    fn test_exr_data_accessors() {
        let data = ExrData::Float(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(data.len(), 4);
        assert!(!data.is_empty());
        assert_eq!(data.as_f32(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(data.as_u16(), None);

        let data = ExrData::Half(vec![0x3c00]);
        assert_eq!(data.len(), 1);
        assert_eq!(data.as_f32(), None);
        assert_eq!(data.as_u16(), Some(&[0x3c00][..]));

        let empty = ExrData::Float(Vec::new());
        assert!(empty.is_empty());

        let doc = ExrDocument {
            width: 1,
            height: 1,
            data: ExrData::Float(vec![1.0, 2.0, 3.0, 4.0]),
            format: ExrOutputFormat::Rgba,
            header: ExrHeaderInfo::default(),
        };
        assert_eq!(doc.pixel_count(), 1);
        assert_eq!(doc.channel_count(), 4);
        assert_eq!(doc.to_rgba_f32(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(doc.data_type(), ExrDataType::Float);
        assert_eq!(doc.min_filter(), three_materials::TextureFilter::Linear);
        assert_eq!(doc.mag_filter(), three_materials::TextureFilter::Linear);

        let doc = ExrDocument {
            width: 1,
            height: 1,
            data: ExrData::Half(vec![0x3c00]),
            format: ExrOutputFormat::Rgba,
            header: ExrHeaderInfo::default(),
        };
        assert_eq!(doc.data_type(), ExrDataType::HalfFloat);
    }

    #[test]
    fn test_exr_header_info_default() {
        let info = ExrHeaderInfo::default();
        assert_eq!(info.channels.len(), 0);
        assert_eq!(info.compression, ExrCompression::Uncompressed);
        assert_eq!(info.line_order, ExrLineOrder::Increasing);
        assert_eq!(info.display_window, (0, 0, 0, 0));
        assert_eq!(info.blocks, ExrBlocks::ScanLines);
        assert_eq!(info.data_window, (0, 0, 0, 0));
        assert_eq!(info.layer_name, None);
        assert_eq!(info.pixel_aspect, 0.0);
    }

    #[test]
    fn test_exr_data_window_offset() {
        let dir = temp_dir();
        let path = dir.join("offset.exr");
        // Data window (10, 20)-(11, 21) inside display window (5, 7)-(14, 24).
        let layer = Layer::new(
            Vec2(2, 2),
            LayerAttributes::named("offset").with_position(Vec2(10, 20)),
            Encoding::FAST_LOSSLESS,
            SpecificChannels::rgba(|_pos| (1.0f32, 0.5f32, 0.25f32, 1.0f32)),
        );
        let attributes = ImageAttributes::new(IntegerBounds::new(Vec2(5, 7), Vec2(10, 18)));
        let image = Image::empty(attributes).with_layer(layer);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.width, 2);
        assert_eq!(doc.height, 2);
        // Upstream `dataWindow` is the layer rectangle, not the display window.
        assert_eq!(doc.header.data_window, (10, 20, 11, 21));
        assert_eq!(doc.header.display_window, (5, 7, 14, 24));
        let rgba = doc.to_rgba_f32();
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.5);
        assert_approx(rgba[2], 0.25);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_half_float_from_f32() {
        let dir = temp_dir();
        let path = dir.join("f32_to_half.exr");
        write_rgba_file(&path, 1, 1, |_, _| (1.0f32, 0.5f32, 0.25f32, 1.0f32)).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new().parse(&bytes).unwrap();
        assert_eq!(doc.data_type(), ExrDataType::HalfFloat);
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half[0], to_half_float(1.0));
        assert_eq!(half[1], to_half_float(0.5));
        assert_eq!(half[2], to_half_float(0.25));
        assert_eq!(half[3], to_half_float(1.0));
        cleanup(&dir);
    }

    #[test]
    fn test_exr_float_from_f16() {
        let dir = temp_dir();
        let path = dir.join("f16_to_float.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<HalfF16>("R")
            .with_channel::<HalfF16>("G")
            .with_channel::<HalfF16>("B")
            .with_pixel_fn(|_pos| {
                (HalfF16::from_f32(1.0), HalfF16::from_f32(0.5), HalfF16::from_f32(0.25))
            });
        let image = Image::from_channels((1, 1), pixels);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new()
            .set_data_type(ExrDataType::Float)
            .parse(&bytes)
            .unwrap();
        assert_eq!(doc.data_type(), ExrDataType::Float);
        let rgba = doc.to_rgba_f32();
        assert_approx(rgba[0], 1.0);
        assert_approx(rgba[1], 0.5);
        assert_approx(rgba[2], 0.25);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_scanline_half_float() {
        let dir = temp_dir();
        let path = dir.join("scanline_half.exr");
        let pixels = SpecificChannels::build()
            .with_channel::<HalfF16>("R")
            .with_channel::<HalfF16>("G")
            .with_channel::<HalfF16>("B")
            .with_channel::<HalfF16>("A")
            .with_pixel_fn(|pos| {
                (
                    HalfF16::from_f32(0.5 + pos.0 as f32 * 0.1),
                    HalfF16::from_f32(0.25 + pos.1 as f32 * 0.1),
                    HalfF16::from_f32(0.125),
                    HalfF16::from_f32(1.0),
                )
            });
        let image = Image::from_encoded_channels(
            (4, 4),
            Encoding {
                compression: Compression::ZIP16,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            pixels,
        );
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new().parse(&bytes).unwrap();
        assert_eq!(doc.header.blocks, ExrBlocks::ScanLines);
        assert_eq!(doc.header.compression, ExrCompression::Zip16);
        assert_eq!(doc.data_type(), ExrDataType::HalfFloat);
        let rgba = doc.to_rgba_f32();
        // Output row 0 == source row 3 (vertical flip). f16 has ~1e-3
        // precision, so use the loose comparison.
        assert_approx_eps(rgba[0], 0.5, 1e-3);
        assert_approx_eps(rgba[1], 0.55, 1e-3);
        assert_approx_eps(rgba[2], 0.125, 1e-3);
        assert_approx_eps(rgba[3], 1.0, 1e-3);
        cleanup(&dir);
    }

    #[test]
    fn test_exr_tile_half_float() {
        let dir = temp_dir();
        let path = dir.join("tile_half.exr");
        let layer = Layer::new(
            Vec2(2, 2),
            LayerAttributes::named("tile_half"),
            Encoding {
                compression: Compression::Uncompressed,
                blocks: Blocks::Tiles(Vec2(64, 64)),
                line_order: LineOrder::Increasing,
            },
            SpecificChannels::rgba(|_pos| {
                (
                    HalfF16::from_f32(1.0),
                    HalfF16::from_f32(0.5),
                    HalfF16::from_f32(0.25),
                    HalfF16::from_f32(1.0),
                )
            }),
        );
        let attributes = ImageAttributes::new(IntegerBounds::from_dimensions(Vec2(2, 2)));
        let image = Image::empty(attributes).with_layer(layer);
        image.write().to_file(&path).unwrap();
        let bytes = read_exr(&path);
        let doc = ExrLoader::new().parse(&bytes).unwrap();
        assert!(doc.header.blocks.is_tiled());
        assert_eq!(doc.data_type(), ExrDataType::HalfFloat);
        let half = doc.data.as_u16().unwrap();
        assert_eq!(half[0], 0x3c00); // 1.0
        assert_eq!(half[1], 0x3800); // 0.5
        assert_eq!(half[2], 0x3400); // 0.25
        assert_eq!(half[3], 0x3c00); // 1.0
        cleanup(&dir);
    }
}
