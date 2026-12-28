//! Shader modules: programmable stages, WGSL sources, naga validation and a
//! source-hash-keyed module cache.
//!
//! This module is a 1:1 Rust port of Three.js r188
//! [`ProgrammableStage.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/ProgrammableStage.js)
//! plus the shader-module half of
//! [`WebGPUBackend.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgpu/WebGPUBackend.js)
//! (`createProgram` / `destroyProgram`).
//!
//! ```text
//!   WGSL source ──► naga::front::wgsl::parse_str
//!                ──► naga::valid::Validator (all flags, all capabilities)
//!                ──► wgpu::Device::create_shader_module
//!                ──► ShaderCache (keyed by cyrb53 source hash)
//! ```
//!
//! Every WGSL string that leaves this module has been parsed *and* validated by
//! [`naga`] before the `wgpu::ShaderModule` is created. `wgpu`'s own
//! compilation is asynchronous, so naga is the only synchronous gate — this is
//! what makes shader bugs catchable in unit tests without a GPU.
//!
//! # Caching
//!
//! [`ShaderCache`] keys modules by a 64-bit [cyrb53] hash of the WGSL source
//! (the same hash Three.js uses for bind-group layout keys, see
//! `NodeUtils.hashString`). Identical sources therefore share one GPU module,
//! and the hash is stable across processes.
//!
//! [cyrb53]: https://github.com/bryc/code/blob/master/jshash/experimental/cyrb53.js
//!
//! # Upstream parity
//!
//! | Rust | Upstream | Notes |
//! | --- | --- | --- |
//! | [`Shader`] | `ProgrammableStage` | `id`, `code`, `stage`, `name`, `usedTimes` |
//! | [`ShaderStage`] | `ProgrammableStage.stage` | `'vertex' \| 'fragment' \| 'compute'` |
//! | [`ShaderSource`] | `GPUShaderModuleDescriptor.code` + `entryPoint` | WGSL text |
//! | [`ShaderModule`] | `programGPU.module` | `wgpu::ShaderModule` + metadata |
//! | [`ShaderCache`] | `Map<ProgrammableStage, programGPU>` | keyed by source hash |
//! | [`hash_string`] | `NodeUtils.hashString` | cyrb53, seed 0 |

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use thiserror::Error;
use wgpu::{Device, ShaderModule as WgpuShaderModule};

/// The default WGSL entry point name (upstream `entryPoint: 'main'`).
pub const DEFAULT_ENTRY_POINT: &str = "main";

/// Monotonic counter for [`Shader::id`] (upstream `let _id = 0`).
static NEXT_SHADER_ID: AtomicU64 = AtomicU64::new(0);

/// cyrb53 string hash — a 1:1 port of Three.js `NodeUtils.hashString`.
///
/// cyrb53 is a fast 64-bit string hash with decent collision resistance, used
/// by Three.js for bind-group layout keys (`WebGPUBindingUtils`), shared bind
/// group keys (`Bindings.getSharedBindGroup`) and node ids. The algorithm is
/// public domain (c) 2018 bryc.
///
/// The implementation is byte-for-byte identical to the JavaScript original:
/// it consumes **UTF-16 code units** (like `String.prototype.charCodeAt`), not
/// Unicode scalar values, so non-BMP characters hash the same way they do in
/// the browser.
///
/// ```
/// use three_wgpu::hash_string;
/// // Vectors produced by the reference cyrb53 implementation.
/// assert_eq!(hash_string(""), 3_338_908_027_751_811);
/// assert_eq!(hash_string("hello"), 4_625_896_200_565_286);
/// assert_eq!(hash_string("vertex"), 2_665_492_294_541_541);
/// ```
#[must_use]
pub fn hash_string(value: &str) -> u64 {
    let mut hasher = Cyrb53::new(0);
    hasher.write_str(value);
    hasher.finish()
}

/// Incremental cyrb53 state.
///
/// Splitting the hash into `write_str` + `finish` lets [`ShaderSource::hash`]
/// feed the WGSL source and the entry point name without allocating a
/// concatenated temporary.
#[derive(Clone, Copy, Debug)]
struct Cyrb53 {
    /// First 32-bit accumulator (upstream `h1`).
    h1: u32,
    /// Second 32-bit accumulator (upstream `h2`).
    h2: u32,
}

impl Cyrb53 {
    /// Seeds the state (upstream `cyrb53(value, seed = 0)`).
    const fn new(seed: u32) -> Self {
        Self {
            h1: 0xdeadbeef ^ seed,
            h2: 0x41c6ce57 ^ seed,
        }
    }

    /// Feeds `text` into the state, one UTF-16 code unit at a time
    /// (upstream `value.charCodeAt(i)`).
    fn write_str(&mut self, text: &str) {
        for unit in text.encode_utf16() {
            self.h1 = (self.h1 ^ u32::from(unit)).wrapping_mul(2654435761);
            self.h2 = (self.h2 ^ u32::from(unit)).wrapping_mul(1597334677);
        }
    }

    /// Finalizes the hash (upstream `4294967296 * (2097151 & h2) + (h1 >>> 0)`).
    const fn finish(self) -> u64 {
        let mut h1 = (self.h1 ^ (self.h1 >> 16)).wrapping_mul(2246822507);
        h1 ^= (self.h2 ^ (self.h2 >> 13)).wrapping_mul(3266489909);
        let mut h2 = (self.h2 ^ (self.h2 >> 16)).wrapping_mul(2246822507);
        h2 ^= (h1 ^ (h1 >> 13)).wrapping_mul(3266489909);
        // `as` casts (not `u64::from`) so the function stays `const`.
        (2097151 & h2) as u64 * 4294967296 + h1 as u64
    }
}

/// A programmable pipeline stage (upstream `ProgrammableStage.stage`).
///
/// Upstream models the stage as the string `'vertex' | 'fragment' | 'compute'`.
/// Rust uses an enum; [`ShaderStage::as_str`] returns the exact upstream string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShaderStage {
    /// `@vertex` — runs once per vertex.
    Vertex,
    /// `@fragment` — runs once per fragment.
    Fragment,
    /// `@compute` — runs in a compute dispatch.
    Compute,
}

impl ShaderStage {
    /// Returns the upstream stage string (`"vertex"`, `"fragment"`, `"compute"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }

    /// Returns the `wgpu::ShaderStages` visibility mask for this stage.
    #[must_use]
    pub const fn visibility(self) -> wgpu::ShaderStages {
        match self {
            Self::Vertex => wgpu::ShaderStages::VERTEX,
            Self::Fragment => wgpu::ShaderStages::FRAGMENT,
            Self::Compute => wgpu::ShaderStages::COMPUTE,
        }
    }

    /// Maps a [`naga::ShaderStage`] to a [`ShaderStage`].
    ///
    /// Returns `None` for stages three-rs does not support (mesh, task and the
    /// ray-tracing stages).
    #[must_use]
    pub const fn from_naga(stage: naga::ShaderStage) -> Option<Self> {
        match stage {
            naga::ShaderStage::Vertex => Some(Self::Vertex),
            naga::ShaderStage::Fragment => Some(Self::Fragment),
            naga::ShaderStage::Compute => Some(Self::Compute),
            _ => None,
        }
    }

    /// Returns the [`naga::ShaderStage`] for this stage.
    #[must_use]
    pub const fn to_naga(self) -> naga::ShaderStage {
        match self {
            Self::Vertex => naga::ShaderStage::Vertex,
            Self::Fragment => naga::ShaderStage::Fragment,
            Self::Compute => naga::ShaderStage::Compute,
        }
    }
}

impl fmt::Display for ShaderStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The source of a shader module: WGSL text plus the entry point name.
///
/// This is the three-rs analogue of the WebGPU `GPUShaderModuleDescriptor`
/// (`code` + `entryPoint`) and of upstream `ProgrammableStage.code`. The
/// entry point defaults to [`DEFAULT_ENTRY_POINT`] (`"main"`), matching
/// `WebGPUBackend.createProgram` which always uses `entryPoint: 'main'`.
///
/// ```
/// use three_wgpu::ShaderSource;
///
/// let source = ShaderSource::wgsl(
///     "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
/// );
/// assert_eq!(source.entry_point, "main");
/// assert!(!source.is_empty());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderSource {
    /// The WGSL source text.
    pub wgsl: String,
    /// The entry point function name (default [`DEFAULT_ENTRY_POINT`]).
    pub entry_point: String,
}

impl Hash for ShaderSource {
    /// Hashes with [`ShaderSource::hash`] (cyrb53) so `Hash` and the cache key
    /// agree. `PartialEq` compares both fields, so equal sources hash equal.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash());
    }
}

impl Default for ShaderSource {
    fn default() -> Self {
        Self {
            wgsl: String::new(),
            entry_point: DEFAULT_ENTRY_POINT.to_owned(),
        }
    }
}

impl ShaderSource {
    /// Creates a source with the default entry point ([`DEFAULT_ENTRY_POINT`]).
    #[must_use]
    pub fn wgsl(wgsl: impl Into<String>) -> Self {
        Self {
            wgsl: wgsl.into(),
            entry_point: DEFAULT_ENTRY_POINT.to_owned(),
        }
    }

    /// Creates a source with an explicit entry point name.
    #[must_use]
    pub fn with_entry_point(wgsl: impl Into<String>, entry_point: impl Into<String>) -> Self {
        Self {
            wgsl: wgsl.into(),
            entry_point: entry_point.into(),
        }
    }

    /// Returns `true` when the WGSL text is empty or whitespace-only.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.wgsl.trim().is_empty()
    }

    /// Returns the 64-bit cyrb53 hash of the WGSL source *and* entry point.
    ///
    /// This is the cache key used by [`ShaderCache`]. The entry point is part
    /// of the key because two entry points in one module are distinct
    /// programmable stages upstream.
    #[must_use]
    pub fn hash(&self) -> u64 {
        let mut hasher = Cyrb53::new(0);
        hasher.write_str(&self.wgsl);
        // `\0` cannot appear in WGSL source, so the (source, entry point)
        // pairing is unambiguous without allocating a concatenation.
        hasher.write_str("\0");
        hasher.write_str(&self.entry_point);
        hasher.finish()
    }

    /// Parses and validates the WGSL with naga.
    ///
    /// Runs [`naga::front::wgsl::parse_str`] followed by
    /// [`naga::valid::Validator`] with every [`ValidationFlags`] and every
    /// [`Capabilities`] flag set (the naga 31 equivalent of the frozen
    /// `ValidatorFlags::all()` requirement in CONTRACTS.md §9.4).
    ///
    /// # Errors
    ///
    /// * [`ShaderError::EmptySource`] when the WGSL text is empty.
    /// * [`ShaderError::Parse`] when naga cannot parse the source.
    /// * [`ShaderError::Validation`] when naga rejects the module.
    /// * [`ShaderError::EntryPointStage`] when the entry point is missing or
    ///   belongs to an unsupported stage.
    pub fn validate(&self) -> Result<ValidatedShader, ShaderError> {
        validate_wgsl_source(self)
    }
}

/// The result of parsing and validating a [`ShaderSource`] with naga.
///
/// Owns the parsed [`naga::Module`] and naga's [`ModuleInfo`] so callers can
/// inspect entry points, workgroup sizes and type information without
/// re-parsing.
#[derive(Clone, Debug)]
pub struct ValidatedShader {
    /// The parsed naga module.
    pub module: naga::Module,
    /// Naga's analysis info (entry points, type flags, ...).
    pub info: ModuleInfo,
    /// The entry point name that was found.
    pub entry_point: String,
    /// The stage of the entry point.
    pub stage: ShaderStage,
    /// The source hash (see [`ShaderSource::hash`]).
    pub source_hash: u64,
}

impl ValidatedShader {
    /// Returns the number of entry points in the module.
    #[must_use]
    pub fn entry_point_count(&self) -> usize {
        self.module.entry_points.len()
    }

    /// Iterates over the entry point names.
    pub fn entry_point_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.module.entry_points.iter().map(|ep| ep.name.as_str())
    }

    /// Returns `true` when the module has an entry point with `name` and
    /// `stage`.
    #[must_use]
    pub fn has_entry_point(&self, name: &str, stage: ShaderStage) -> bool {
        self.module
            .entry_points
            .iter()
            .any(|ep| ep.name == name && ShaderStage::from_naga(ep.stage) == Some(stage))
    }

    /// Returns the workgroup size of the entry point (`[0, 0, 0]` for
    /// non-compute stages).
    #[must_use]
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.module
            .entry_points
            .iter()
            .find(|ep| ep.name == self.entry_point)
            .map_or([0, 0, 0], |ep| ep.workgroup_size)
    }
}

/// A programmable stage (1:1 port of `ProgrammableStage.js`).
///
/// Upstream fields map directly:
///
/// | Rust | Upstream |
/// | --- | --- |
/// | [`Shader::id`] | `ProgrammableStage.id` (`_id ++`) |
/// | [`Shader::code`] | `ProgrammableStage.code` |
/// | [`Shader::stage`] | `ProgrammableStage.stage` |
/// | [`Shader::name`] | `ProgrammableStage.name` |
/// | [`Shader::used_times`] | `ProgrammableStage.usedTimes` |
#[derive(Clone, Debug)]
pub struct Shader {
    /// Monotonic stage id (upstream `_id ++`).
    pub id: u64,
    /// The shader code (WGSL).
    pub code: String,
    /// The stage type.
    pub stage: ShaderStage,
    /// The name, used for debugging.
    pub name: String,
    /// How often the stage is currently in use (upstream `usedTimes`).
    pub used_times: u32,
}

impl Shader {
    /// Creates a new programmable stage with a fresh monotonic id.
    #[must_use]
    pub fn new(code: impl Into<String>, stage: ShaderStage, name: impl Into<String>) -> Self {
        let id = NEXT_SHADER_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            code: code.into(),
            stage,
            name: name.into(),
            used_times: 0,
        }
    }

    /// Returns the [`ShaderSource`] for this stage (entry point `"main"`).
    #[must_use]
    pub fn source(&self) -> ShaderSource {
        ShaderSource::wgsl(self.code.clone())
    }

    /// Returns the debug label used for the GPU shader module.
    ///
    /// Upstream `WebGPUBackend.createProgram`:
    /// `program.stage + (program.name !== '' ? '_' + program.name : '')`.
    #[must_use]
    pub fn label(&self) -> String {
        shader_label(self.stage, &self.name)
    }

    /// Parses and validates this stage's code, checking that the entry point
    /// belongs to [`Shader::stage`].
    ///
    /// # Errors
    ///
    /// See [`ShaderSource::validate`] plus [`ShaderError::EntryPointStage`]
    /// when the entry point stage does not match.
    pub fn validate(&self) -> Result<ValidatedShader, ShaderError> {
        let source = self.source();
        let validated = source.validate()?;
        if validated.stage != self.stage {
            return Err(ShaderError::EntryPointStage {
                entry_point: source.entry_point,
                expected: self.stage.as_str(),
                found: validated.stage.as_str().to_owned(),
            });
        }
        Ok(validated)
    }

    /// Validates and compiles this stage into a [`ShaderModule`].
    ///
    /// # Errors
    ///
    /// See [`Shader::validate`].
    pub fn compile(&self, device: &Device) -> Result<ShaderModule, ShaderError> {
        let source = self.source();
        compile_source(device, &source, self.stage, &self.name)
    }

    /// Increments [`Shader::used_times`] and returns the new value.
    pub fn inc_used_times(&mut self) -> u32 {
        self.used_times = self.used_times.saturating_add(1);
        self.used_times
    }

    /// Decrements [`Shader::used_times`] (saturating at zero) and returns the
    /// new value.
    pub fn dec_used_times(&mut self) -> u32 {
        self.used_times = self.used_times.saturating_sub(1);
        self.used_times
    }

    /// Returns `true` when the stage is currently in use.
    #[must_use]
    pub const fn is_used(&self) -> bool {
        self.used_times > 0
    }

    /// Returns `true` when the shader code is empty or whitespace-only.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.code.trim().is_empty()
    }
}

/// A compiled shader module, cached by source hash.
///
/// Wraps [`wgpu::ShaderModule`] with the metadata the renderer needs: the
/// source hash (cache key), the debug label, the entry point name, the stage
/// and the upstream `usedTimes` reference count.
#[derive(Clone, Debug)]
pub struct ShaderModule {
    /// 64-bit cyrb53 hash of the WGSL source (the cache key).
    pub source_hash: u64,
    /// Debug label, `"{stage}_{name}"` (upstream `WebGPUBackend.createProgram`).
    pub label: String,
    /// The entry point name.
    pub entry_point: String,
    /// The stage this module was compiled for.
    pub stage: ShaderStage,
    /// The wgpu shader module handle.
    pub module: WgpuShaderModule,
    /// How often the module is currently in use (upstream `usedTimes`).
    pub used_times: u32,
}

impl ShaderModule {
    /// Increments [`ShaderModule::used_times`] and returns the new value.
    pub fn inc_used_times(&mut self) -> u32 {
        self.used_times = self.used_times.saturating_add(1);
        self.used_times
    }

    /// Decrements [`ShaderModule::used_times`] (saturating at zero) and
    /// returns the new value.
    pub fn dec_used_times(&mut self) -> u32 {
        self.used_times = self.used_times.saturating_sub(1);
        self.used_times
    }

    /// Returns `true` when the module is currently in use.
    #[must_use]
    pub const fn is_used(&self) -> bool {
        self.used_times > 0
    }

    /// Returns the `wgpu::VertexState` for this module.
    #[must_use]
    pub fn vertex_state<'a>(
        &'a self,
        buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    ) -> wgpu::VertexState<'a> {
        wgpu::VertexState {
            module: &self.module,
            entry_point: Some(self.entry_point.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        }
    }

    /// Returns the `wgpu::FragmentState` for this module.
    #[must_use]
    pub fn fragment_state<'a>(
        &'a self,
        targets: &'a [Option<wgpu::ColorTargetState>],
    ) -> wgpu::FragmentState<'a> {
        wgpu::FragmentState {
            module: &self.module,
            entry_point: Some(self.entry_point.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets,
        }
    }

    /// Returns the `wgpu::ComputePipelineDescriptor` for this module.
    #[must_use]
    pub fn compute_pipeline_descriptor<'a>(
        &'a self,
        layout: Option<&'a wgpu::PipelineLayout>,
    ) -> wgpu::ComputePipelineDescriptor<'a> {
        wgpu::ComputePipelineDescriptor {
            label: Some(self.label.as_str()),
            layout,
            module: &self.module,
            entry_point: Some(self.entry_point.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        }
    }
}

/// A cache of compiled shader modules keyed by source hash.
///
/// Shader modules are immutable once compiled, so a single module can be
/// shared by every material that emits the same WGSL. The cache is the Rust
/// analogue of upstream's `Map<ProgrammableStage, programGPU>`.
///
/// ```text
/// get_or_create(source)
///    │
///    ├─ hash = cyrb53(source.wgsl + '\0' + source.entry_point)
///    ├─ hit  → return the existing module (no GPU work)
///    └─ miss → naga parse + validate → device.create_shader_module → insert
/// ```
#[derive(Debug, Default)]
pub struct ShaderCache {
    modules: HashMap<u64, ShaderModule>,
    hits: u64,
    misses: u64,
}

impl ShaderCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cache key for `source` (see [`ShaderSource::hash`]).
    #[must_use]
    pub fn hash_source(source: &ShaderSource) -> u64 {
        source.hash()
    }

    /// Returns the module for `hash`, or `None`.
    #[must_use]
    pub fn get(&self, hash: u64) -> Option<&ShaderModule> {
        self.modules.get(&hash)
    }

    /// Returns the module for `source`, or `None`.
    #[must_use]
    pub fn get_by_source(&self, source: &ShaderSource) -> Option<&ShaderModule> {
        self.modules.get(&source.hash())
    }

    /// Returns `true` when a module with `hash` is cached.
    #[must_use]
    pub fn contains(&self, hash: u64) -> bool {
        self.modules.contains_key(&hash)
    }

    /// Returns the number of cached modules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns `true` when the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns the number of cache hits.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the number of cache misses (modules actually compiled).
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Resets the hit/miss counters.
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
    }

    /// Iterates over `(source_hash, module)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&u64, &ShaderModule)> + '_ {
        self.modules.iter()
    }

    /// Removes and returns the module for `hash`.
    pub fn remove(&mut self, hash: u64) -> Option<ShaderModule> {
        self.modules.remove(&hash)
    }

    /// Drops every cached module.
    pub fn clear(&mut self) {
        self.modules.clear();
    }

    /// Compiles `source` without touching the cache.
    ///
    /// # Errors
    ///
    /// See [`ShaderSource::validate`].
    pub fn compile(
        device: &Device,
        source: &ShaderSource,
        stage: ShaderStage,
        name: &str,
    ) -> Result<ShaderModule, ShaderError> {
        compile_source(device, source, stage, name)
    }

    /// Returns the cached module for `source`, compiling and inserting it on
    /// a miss.
    ///
    /// The WGSL is validated with naga **before** `wgpu::Device::create_shader_module`
    /// is called, so invalid shaders are rejected synchronously.
    ///
    /// # Errors
    ///
    /// See [`ShaderSource::validate`].
    pub fn get_or_create(
        &mut self,
        device: &Device,
        source: &ShaderSource,
        stage: ShaderStage,
        name: &str,
    ) -> Result<&ShaderModule, ShaderError> {
        let hash = source.hash();
        match self.modules.entry(hash) {
            Entry::Occupied(entry) => {
                self.hits = self.hits.saturating_add(1);
                Ok(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                self.misses = self.misses.saturating_add(1);
                let module = compile_source(device, source, stage, name)?;
                Ok(entry.insert(module))
            }
        }
    }
}

/// Errors produced while parsing, validating or compiling a shader.
#[derive(Debug, Error)]
pub enum ShaderError {
    /// The WGSL source is empty or whitespace-only.
    #[error("shader source is empty")]
    EmptySource,
    /// naga could not parse the WGSL (syntax error).
    #[error("shader parse error: {0}")]
    Parse(String),
    /// naga rejected the WGSL (semantic error).
    #[error("shader validation error: {0}")]
    Validation(String),
    /// The entry point is missing or belongs to a different stage.
    #[error("shader entry point '{entry_point}' does not match stage {expected} (found {found})")]
    EntryPointStage {
        /// The requested entry point name.
        entry_point: String,
        /// The expected stage (`"vertex"`, `"fragment"`, `"compute"` or
        /// `"any"`).
        expected: &'static str,
        /// The stage actually found (`"missing"` when absent).
        found: String,
    },
}

/// Builds the GPU debug label for a stage (upstream `createProgram`).
fn shader_label(stage: ShaderStage, name: &str) -> String {
    if name.is_empty() {
        stage.as_str().to_owned()
    } else {
        format!("{}_{}", stage.as_str(), name)
    }
}

/// Parses and validates `source` with naga, returning the parsed module.
fn validate_wgsl_source(source: &ShaderSource) -> Result<ValidatedShader, ShaderError> {
    if source.is_empty() {
        return Err(ShaderError::EmptySource);
    }

    let module = naga::front::wgsl::parse_str(&source.wgsl)
        .map_err(|error| ShaderError::Parse(error.to_string()))?;

    // CONTRACTS.md §9.4: every WGSL string must pass
    // `naga::valid::Validator::new(ValidatorFlags::all())`. naga 31 renamed
    // the flags to `ValidationFlags` and added a `Capabilities` argument;
    // `all()` / `all()` is the exact equivalent.
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&module)
        .map_err(|error| ShaderError::Validation(error.to_string()))?;

    let entry_point = module
        .entry_points
        .iter()
        .find(|ep| ep.name == source.entry_point)
        .ok_or_else(|| ShaderError::EntryPointStage {
            entry_point: source.entry_point.clone(),
            expected: "any",
            found: "missing".to_owned(),
        })?;

    let stage =
        ShaderStage::from_naga(entry_point.stage).ok_or_else(|| ShaderError::EntryPointStage {
            entry_point: source.entry_point.clone(),
            expected: "vertex, fragment or compute",
            found: format!("{:?}", entry_point.stage),
        })?;

    Ok(ValidatedShader {
        source_hash: source.hash(),
        entry_point: source.entry_point.clone(),
        stage,
        module,
        info,
    })
}

/// Validates `source` and creates the `wgpu::ShaderModule`.
fn compile_source(
    device: &Device,
    source: &ShaderSource,
    stage: ShaderStage,
    name: &str,
) -> Result<ShaderModule, ShaderError> {
    let validated = source.validate()?;
    if validated.stage != stage {
        return Err(ShaderError::EntryPointStage {
            entry_point: source.entry_point.clone(),
            expected: stage.as_str(),
            found: validated.stage.as_str().to_owned(),
        });
    }

    let label = shader_label(stage, name);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label.as_str()),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source.wgsl.as_str())),
    });

    Ok(ShaderModule {
        source_hash: validated.source_hash,
        label,
        entry_point: source.entry_point.clone(),
        stage,
        module,
        used_times: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------------
    // Minimal WGSL fixtures
    // ------------------------------------------------------------------

    const VERTEX: &str = r"
@vertex
fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
";

    const FRAGMENT: &str = r"
@fragment
fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
";

    const COMPUTE: &str = r"
@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
}
";

    /// Parses but fails semantic validation: two globals claim the same
    /// `@binding(0) @group(0)` slot (naga's `BINDINGS` validation flag).
    const SEMANTIC_ERROR: &str = r"
@binding(0) @group(0) var<uniform> a: f32;
@binding(0) @group(0) var<uniform> b: f32;
@vertex
fn main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(a, b, 0.0, 1.0);
}
";

    // ------------------------------------------------------------------
    // cyrb53
    // ------------------------------------------------------------------

    #[test]
    fn hash_string_matches_cyrb53_reference_vectors() {
        // Vectors produced by the reference cyrb53 implementation (seed 0).
        assert_eq!(hash_string(""), 3_338_908_027_751_811);
        assert_eq!(hash_string("hello"), 4_625_896_200_565_286);
        assert_eq!(hash_string("vertex"), 2_665_492_294_541_541);
        assert_eq!(hash_string("fragment"), 8_400_495_440_433_403);
        assert_eq!(hash_string("compute"), 1_406_176_001_951_416);
        assert_eq!(hash_string("main"), 5_117_801_401_981_229);
        assert_eq!(hash_string("camera"), 6_607_214_149_342_953);
        assert_eq!(hash_string("base_color"), 7_772_218_542_285_216);
    }

    #[test]
    fn hash_string_consumes_utf16_code_units() {
        // `charCodeAt` operates on UTF-16 code units; the surrogate pair of
        // U+1F30D must hash as two units, exactly like the JS original.
        assert_eq!(hash_string("h\u{00e9}llo"), 8_324_986_152_520_796);
        assert_eq!(hash_string("h\u{1f30d}"), 7_369_254_361_852_025);
        assert_eq!(hash_string("a\u{1f30d}b"), 875_919_556_808_184);
    }

    #[test]
    fn hash_string_is_stable_and_distinguishes_input() {
        assert_eq!(hash_string("abc"), hash_string("abc"));
        assert_ne!(hash_string("abc"), hash_string("abd"));
        assert_ne!(hash_string("abc"), hash_string("abcd"));
    }

    // ------------------------------------------------------------------
    // ShaderStage
    // ------------------------------------------------------------------

    #[test]
    fn shader_stage_as_str_matches_upstream() {
        assert_eq!(ShaderStage::Vertex.as_str(), "vertex");
        assert_eq!(ShaderStage::Fragment.as_str(), "fragment");
        assert_eq!(ShaderStage::Compute.as_str(), "compute");
        assert_eq!(ShaderStage::Vertex.to_string(), "vertex");
    }

    #[test]
    fn shader_stage_visibility() {
        assert_eq!(ShaderStage::Vertex.visibility(), wgpu::ShaderStages::VERTEX);
        assert_eq!(
            ShaderStage::Fragment.visibility(),
            wgpu::ShaderStages::FRAGMENT
        );
        assert_eq!(
            ShaderStage::Compute.visibility(),
            wgpu::ShaderStages::COMPUTE
        );
    }

    #[test]
    fn shader_stage_naga_roundtrip() {
        for stage in [
            ShaderStage::Vertex,
            ShaderStage::Fragment,
            ShaderStage::Compute,
        ] {
            assert_eq!(ShaderStage::from_naga(stage.to_naga()), Some(stage));
        }
        assert_eq!(ShaderStage::from_naga(naga::ShaderStage::Mesh), None);
        assert_eq!(ShaderStage::from_naga(naga::ShaderStage::Task), None);
        assert_eq!(
            ShaderStage::from_naga(naga::ShaderStage::RayGeneration),
            None
        );
    }

    // ------------------------------------------------------------------
    // ShaderSource
    // ------------------------------------------------------------------

    #[test]
    fn shader_source_constructors() {
        let default = ShaderSource::wgsl("source");
        assert_eq!(default.wgsl, "source");
        assert_eq!(default.entry_point, DEFAULT_ENTRY_POINT);

        let named = ShaderSource::with_entry_point("source", "entry");
        assert_eq!(named.entry_point, "entry");

        let from_string = ShaderSource::wgsl(String::from("owned"));
        assert_eq!(from_string.wgsl, "owned");

        let defaulted = ShaderSource::default();
        assert!(defaulted.is_empty());
        assert_eq!(defaulted.entry_point, DEFAULT_ENTRY_POINT);
    }

    #[test]
    fn shader_source_is_empty() {
        assert!(ShaderSource::wgsl("").is_empty());
        assert!(ShaderSource::wgsl("   \n\t  ").is_empty());
        assert!(!ShaderSource::wgsl("fn main() {}").is_empty());
    }

    #[test]
    fn shader_source_hash_is_deterministic() {
        let a = ShaderSource::wgsl(VERTEX);
        let b = ShaderSource::wgsl(VERTEX);
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.hash(), ShaderCache::hash_source(&a));
    }

    #[test]
    fn shader_source_hash_includes_entry_point() {
        let a = ShaderSource::with_entry_point(VERTEX, "main");
        let b = ShaderSource::with_entry_point(VERTEX, "other");
        assert_ne!(a.hash(), b.hash());
    }

    #[test]
    fn shader_source_hash_differs_for_different_source() {
        assert_ne!(
            ShaderSource::wgsl(VERTEX).hash(),
            ShaderSource::wgsl(FRAGMENT).hash()
        );
    }

    #[test]
    fn shader_source_validate_vertex_fragment_compute() {
        let vertex = ShaderSource::wgsl(VERTEX)
            .validate()
            .expect("vertex must validate");
        assert_eq!(vertex.stage, ShaderStage::Vertex);
        assert_eq!(vertex.entry_point, "main");
        assert_eq!(vertex.entry_point_count(), 1);
        assert_eq!(vertex.entry_point_names().next(), Some("main"));
        assert!(vertex.has_entry_point("main", ShaderStage::Vertex));
        assert!(!vertex.has_entry_point("main", ShaderStage::Fragment));
        assert_eq!(vertex.source_hash, ShaderSource::wgsl(VERTEX).hash());

        let fragment = ShaderSource::wgsl(FRAGMENT)
            .validate()
            .expect("fragment must validate");
        assert_eq!(fragment.stage, ShaderStage::Fragment);

        let compute = ShaderSource::wgsl(COMPUTE)
            .validate()
            .expect("compute must validate");
        assert_eq!(compute.stage, ShaderStage::Compute);
        assert_eq!(compute.workgroup_size(), [8, 4, 1]);
    }

    #[test]
    fn shader_source_validate_rejects_syntax_error() {
        let error = ShaderSource::wgsl("this is not wgsl")
            .validate()
            .expect_err("must fail to parse");
        assert!(matches!(error, ShaderError::Parse(_)));
        assert!(error.to_string().contains("parse"));
    }

    #[test]
    fn shader_source_validate_rejects_semantic_error() {
        let error = ShaderSource::wgsl(SEMANTIC_ERROR)
            .validate()
            .expect_err("must fail validation");
        assert!(matches!(error, ShaderError::Validation(_)));
        assert!(error.to_string().contains("validation"));
    }

    #[test]
    fn shader_source_validate_rejects_empty_source() {
        let error = ShaderSource::wgsl("")
            .validate()
            .expect_err("empty source must fail");
        assert!(matches!(error, ShaderError::EmptySource));

        let whitespace = ShaderSource::wgsl("  \n\t ");
        assert!(matches!(
            whitespace.validate(),
            Err(ShaderError::EmptySource)
        ));
    }

    #[test]
    fn shader_source_validate_rejects_missing_entry_point() {
        let source = ShaderSource::with_entry_point(VERTEX, "does_not_exist");
        let error = source
            .validate()
            .expect_err("missing entry point must fail");
        assert!(matches!(
            error,
            ShaderError::EntryPointStage {
                ref found, ..
            } if found == "missing"
        ));
    }

    #[test]
    fn validated_shader_metadata() {
        let validated = ShaderSource::wgsl(VERTEX).validate().expect("validate");
        assert_eq!(validated.entry_point_count(), 1);
        assert_eq!(
            validated.entry_point_names().collect::<Vec<_>>(),
            vec!["main"]
        );
        assert_eq!(validated.workgroup_size(), [0, 0, 0]);
        // Cloning is supported (naga Module + ModuleInfo are Clone).
        let cloned = validated.clone();
        assert_eq!(cloned.source_hash, validated.source_hash);
    }

    // ------------------------------------------------------------------
    // Shader (ProgrammableStage)
    // ------------------------------------------------------------------

    #[test]
    fn shader_new_fields_match_upstream() {
        let shader = Shader::new(VERTEX, ShaderStage::Vertex, "myShader");
        assert_eq!(shader.code, VERTEX);
        assert_eq!(shader.stage, ShaderStage::Vertex);
        assert_eq!(shader.name, "myShader");
        assert_eq!(shader.used_times, 0);
        assert!(!shader.is_used());
        assert!(!shader.is_empty());
    }

    #[test]
    fn shader_id_is_monotonic() {
        let a = Shader::new(VERTEX, ShaderStage::Vertex, "a");
        let b = Shader::new(VERTEX, ShaderStage::Vertex, "b");
        assert!(b.id > a.id);
    }

    #[test]
    fn shader_label_matches_create_program() {
        // Upstream: stage + (name !== '' ? '_' + name : '')
        let unnamed = Shader::new(VERTEX, ShaderStage::Vertex, "");
        assert_eq!(unnamed.label(), "vertex");

        let named = Shader::new(VERTEX, ShaderStage::Fragment, "myShader");
        assert_eq!(named.label(), "fragment_myShader");

        let compute = Shader::new(COMPUTE, ShaderStage::Compute, "dispatch");
        assert_eq!(compute.label(), "compute_dispatch");
    }

    #[test]
    fn shader_source_and_validate() {
        let shader = Shader::new(VERTEX, ShaderStage::Vertex, "");
        let source = shader.source();
        assert_eq!(source.wgsl, VERTEX);
        assert_eq!(source.entry_point, "main");

        let validated = shader.validate().expect("vertex stage must validate");
        assert_eq!(validated.stage, ShaderStage::Vertex);
    }

    #[test]
    fn shader_validate_rejects_stage_mismatch() {
        let shader = Shader::new(VERTEX, ShaderStage::Fragment, "");
        let error = shader.validate().expect_err("stage mismatch must fail");
        assert!(matches!(
            error,
            ShaderError::EntryPointStage { expected, found, .. }
                if expected == "fragment" && found == "vertex"
        ));
    }

    #[test]
    fn shader_used_times_saturates() {
        let mut shader = Shader::new(VERTEX, ShaderStage::Vertex, "");
        assert_eq!(shader.inc_used_times(), 1);
        assert_eq!(shader.inc_used_times(), 2);
        assert!(shader.is_used());
        assert_eq!(shader.dec_used_times(), 1);
        assert_eq!(shader.dec_used_times(), 0);
        assert_eq!(shader.dec_used_times(), 0);
        assert!(!shader.is_used());
    }

    // ------------------------------------------------------------------
    // ShaderCache — device-independent parts
    // ------------------------------------------------------------------

    #[test]
    fn shader_cache_empty() {
        let cache = ShaderCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert!(!cache.contains(0));
        assert!(cache.get(0).is_none());
        assert!(cache.iter().next().is_none());
    }

    #[test]
    fn shader_cache_remove_and_clear_are_noops_when_empty() {
        let mut cache = ShaderCache::new();
        assert!(cache.remove(123).is_none());
        cache.clear();
        assert!(cache.is_empty());
        cache.reset_stats();
        assert_eq!(cache.hits(), 0);
    }

    // ------------------------------------------------------------------
    // ShaderCache — device-dependent parts
    // ------------------------------------------------------------------

    /// Creates a headless wgpu device for the device-dependent tests.
    ///
    /// Returns `None` when no adapter is available (CI without a GPU or
    /// software rasterizer). Tests that need a device skip themselves in that
    /// case — the naga-validation tests above never touch the GPU.
    fn headless_device() -> Option<Device> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("three-wgpu shader test"),
                ..Default::default()
            }))
            .ok()?;
        Some(device)
    }

    #[test]
    fn shader_module_from_wgsl() {
        let Some(device) = headless_device() else {
            eprintln!("shader_module_from_wgsl: no wgpu adapter, skipping");
            return;
        };

        let source = ShaderSource::wgsl(VERTEX);
        let module = ShaderCache::compile(&device, &source, ShaderStage::Vertex, "test")
            .expect("compile must succeed");

        assert_eq!(module.source_hash, source.hash());
        assert_eq!(module.label, "vertex_test");
        assert_eq!(module.entry_point, "main");
        assert_eq!(module.stage, ShaderStage::Vertex);
        assert_eq!(module.used_times, 0);
        assert!(!module.is_used());
    }

    #[test]
    fn shader_module_validate() {
        let Some(device) = headless_device() else {
            eprintln!("shader_module_validate: no wgpu adapter, skipping");
            return;
        };

        // A valid source compiles into a module whose stage matches.
        let source = ShaderSource::wgsl(VERTEX);
        let module = ShaderCache::compile(&device, &source, ShaderStage::Vertex, "test")
            .expect("vertex module must compile");
        assert_eq!(module.stage, ShaderStage::Vertex);
        assert!(source.validate().is_ok());

        // The same source under the wrong stage is rejected synchronously.
        let error = ShaderCache::compile(&device, &source, ShaderStage::Fragment, "test")
            .expect_err("fragment stage must reject a vertex entry point");
        assert!(matches!(error, ShaderError::EntryPointStage { .. }));
    }

    #[test]
    fn shader_module_cache() {
        let Some(device) = headless_device() else {
            eprintln!("shader_module_cache: no wgpu adapter, skipping");
            return;
        };

        let mut cache = ShaderCache::new();
        let source = ShaderSource::wgsl(VERTEX);

        let first = cache
            .get_or_create(&device, &source, ShaderStage::Vertex, "test")
            .expect("first compile");
        let first_hash = first.source_hash;
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        // Second lookup with the same source is a hit and returns the same
        // module (same hash, same label).
        let second = cache
            .get_or_create(&device, &source, ShaderStage::Vertex, "test")
            .expect("second lookup");
        assert_eq!(second.source_hash, first_hash);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        // A different source compiles a new module.
        let other = ShaderSource::wgsl(FRAGMENT);
        cache
            .get_or_create(&device, &other, ShaderStage::Fragment, "other")
            .expect("other compile");
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.misses(), 2);

        // Lookup by hash and by source.
        assert!(cache.get(first_hash).is_some());
        assert!(cache.get_by_source(&source).is_some());
        assert!(cache.contains(first_hash));
        assert!(!cache.contains(0));
    }

    #[test]
    fn shader_cache_clear_drops_modules() {
        let Some(device) = headless_device() else {
            eprintln!("shader_cache_clear_drops_modules: no wgpu adapter, skipping");
            return;
        };

        let mut cache = ShaderCache::new();
        let source = ShaderSource::wgsl(VERTEX);
        let hash = cache
            .get_or_create(&device, &source, ShaderStage::Vertex, "test")
            .expect("compile")
            .source_hash;
        assert_eq!(cache.len(), 1);

        let removed = cache.remove(hash).expect("remove");
        assert_eq!(removed.source_hash, hash);
        assert!(cache.is_empty());

        // Re-inserting after removal is a miss again.
        cache
            .get_or_create(&device, &source, ShaderStage::Vertex, "test")
            .expect("recompile");
        assert_eq!(cache.misses(), 2);

        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn shader_module_programmable_states() {
        let Some(device) = headless_device() else {
            eprintln!("shader_module_programmable_states: no wgpu adapter, skipping");
            return;
        };

        let source = ShaderSource::wgsl(VERTEX);
        let module =
            ShaderCache::compile(&device, &source, ShaderStage::Vertex, "test").expect("compile");

        let vertex = module.vertex_state(&[]);
        assert!(vertex.entry_point.is_some());
        assert_eq!(vertex.entry_point, Some("main"));

        let fragment_source = ShaderSource::wgsl(FRAGMENT);
        let fragment = ShaderCache::compile(&device, &fragment_source, ShaderStage::Fragment, "f")
            .expect("compile fragment");
        let state = fragment.fragment_state(&[]);
        assert_eq!(state.entry_point, Some("main"));

        let compute_source = ShaderSource::wgsl(COMPUTE);
        let compute = ShaderCache::compile(&device, &compute_source, ShaderStage::Compute, "c")
            .expect("compile compute");
        let descriptor = compute.compute_pipeline_descriptor(None);
        assert_eq!(descriptor.entry_point, Some("main"));
        assert!(descriptor.layout.is_none());
    }

    #[test]
    fn shader_used_times_on_module() {
        let Some(device) = headless_device() else {
            eprintln!("shader_used_times_on_module: no wgpu adapter, skipping");
            return;
        };

        let source = ShaderSource::wgsl(VERTEX);
        let mut module =
            ShaderCache::compile(&device, &source, ShaderStage::Vertex, "test").expect("compile");
        assert_eq!(module.inc_used_times(), 1);
        assert_eq!(module.inc_used_times(), 2);
        assert!(module.is_used());
        assert_eq!(module.dec_used_times(), 1);
        assert_eq!(module.dec_used_times(), 0);
        assert_eq!(module.dec_used_times(), 0);
        assert!(!module.is_used());
    }
}
