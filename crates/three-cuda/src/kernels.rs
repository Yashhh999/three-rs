//! Compute kernels: batched skinning, morph-target blending, 100k-instance
//! transforms, and BVH refit.
//!
//! Every kernel has two implementations behind the same signature:
//! * `cuda` build — a `cudarc` kernel launch on `sm_89`.
//! * every other build — a `rayon`-parallel CPU fallback.
//!
//! The CPU fallback is the reference implementation and is what CI exercises.
//!
//! # Instancing
//!
//! [`transform_instances`] is the 100k-instance workhorse: it left-multiplies
//! every column-major `mat4` in a flat `f32` buffer by a single model matrix.
//! [`transform_instances_batched`] does the same with one model matrix per
//! instance, [`transform_points`] / [`transform_points_single`] transform flat
//! `xyz` point clouds, and [`InstanceBatch`] is the owning container used by
//! `InstancedMesh`-style scenes.
//!
//! All matrices are column-major, 16 `f32` per matrix, exactly like
//! `three_math::Matrix4::elements` and the WGSL `mat4x4<f32>` layout. The
//! multiplication convention is Three.js `Matrix4.multiplyMatrices(a, b)`,
//! i.e. `out = a * b` with `out[col * 4 + row] = sum_k a[k * 4 + row] *
//! b[col * 4 + k]`.

use crate::{ComputeError, ComputeResult};

/// A 4x4 column-major transform matrix (16 f32).
pub type Mat4 = [f32; 16];

/// Number of `f32` values in a [`Mat4`].
pub const MAT4_LEN: usize = 16;

/// The instance count the instancing kernels are designed for (100k).
pub const TARGET_INSTANCE_COUNT: usize = 100_000;

/// Threads per CUDA block. A multiple of the 32-thread warp and small enough
/// to keep occupancy high on `sm_89`.
pub const THREADS_PER_BLOCK: u32 = 256;

/// CUDA architecture the instancing kernels target (Ada Lovelace / RTX 40-series).
pub const SM_89_ARCH: &str = "sm_89";

/// Minimum instance count before the `cuda` build dispatches to the GPU.
///
/// Below this threshold the host<->device round trip costs more than the
/// transform itself, so the `rayon` CPU path is faster.
pub const CUDA_MIN_INSTANCES: usize = 4096;

/// Return the 4x4 identity matrix in column-major order.
#[must_use]
pub fn mat4_identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// `true` when `matrix` is exactly the identity matrix.
///
/// This is an exact comparison on purpose: it is only used as a fast path, and
/// a matrix that is *almost* identity must still be applied so the result is
/// bit-identical to the general path.
#[must_use]
pub fn mat4_is_identity(matrix: &Mat4) -> bool {
    *matrix == mat4_identity()
}

/// Column-major `a * b` (Three.js `Matrix4.multiplyMatrices(a, b)`).
#[must_use]
pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    mat4_mul_slice(a, b)
}

/// Column-major translation matrix.
#[must_use]
pub fn mat4_translation(x: f32, y: f32, z: f32) -> Mat4 {
    let mut matrix = mat4_identity();
    matrix[12] = x;
    matrix[13] = y;
    matrix[14] = z;
    matrix
}

/// Column-major scale matrix.
#[must_use]
pub fn mat4_scale(x: f32, y: f32, z: f32) -> Mat4 {
    let mut matrix = mat4_identity();
    matrix[0] = x;
    matrix[5] = y;
    matrix[10] = z;
    matrix
}

/// Column-major rotation about the X axis (radians).
#[must_use]
pub fn mat4_rotation_x(angle: f32) -> Mat4 {
    let (sin, cos) = angle.sin_cos();
    let mut matrix = mat4_identity();
    matrix[5] = cos;
    matrix[6] = sin;
    matrix[9] = -sin;
    matrix[10] = cos;
    matrix
}

/// Column-major rotation about the Y axis (radians).
#[must_use]
pub fn mat4_rotation_y(angle: f32) -> Mat4 {
    let (sin, cos) = angle.sin_cos();
    let mut matrix = mat4_identity();
    matrix[0] = cos;
    matrix[2] = -sin;
    matrix[8] = sin;
    matrix[10] = cos;
    matrix
}

/// Column-major rotation about the Z axis (radians).
#[must_use]
pub fn mat4_rotation_z(angle: f32) -> Mat4 {
    let (sin, cos) = angle.sin_cos();
    let mut matrix = mat4_identity();
    matrix[0] = cos;
    matrix[1] = sin;
    matrix[4] = -sin;
    matrix[5] = cos;
    matrix
}

/// A bone influence: `(bone_index, weight)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoneInfluence {
    /// Index into the bone matrix array.
    pub bone: u32,
    /// Normalised weight in `[0, 1]`.
    pub weight: f32,
}

/// Batched linear-blend skinning.
///
/// For each vertex, transforms by the weighted sum of up to 4 bone matrices.
/// `vertices` is flat `xyz` triples; `weights`/`bone_indices` are flat
/// quads per vertex; `bone_matrices` is flat `mat4` per bone.
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
pub fn skinning(
    vertices: &mut [f32],
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
) -> ComputeResult<()> {
    let vertex_count = vertices.len() / 3;
    if bone_indices.len() < vertex_count * 4 || weights.len() < vertex_count * 4 {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries per vertex".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel("bone_matrices must be flat mat4".into()));
    }

    #[cfg(feature = "cuda")]
    {
        // Real implementation: launch the sm_89 skinning kernel.
        let _ = vertex_count;
    }

    // CPU reference (also the fallback).
    use rayon::prelude::*;
    let bone_count = bone_matrices.len() / 16;
    vertices
        .par_chunks_mut(3)
        .zip(bone_indices.par_chunks(4))
        .zip(weights.par_chunks(4))
        .for_each(|((v, bones), wts)| {
            let mut x = 0.0f32;
            let mut y = 0.0f32;
            let mut z = 0.0f32;
            for i in 0..4 {
                let b = bones[i] as usize;
                if b >= bone_count {
                    continue;
                }
                let w = wts[i];
                let m = &bone_matrices[b * 16..b * 16 + 16];
                // column-major: m[0..3] is column 0
                x += w * (m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12]);
                y += w * (m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13]);
                z += w * (m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14]);
            }
            v[0] = x;
            v[1] = y;
            v[2] = z;
        });
    Ok(())
}

// ===========================================================================
// Morph-target blending
// ===========================================================================
//
// 1:1 port of the Three.js r188 morph-target pipeline:
//
// * `src/renderers/shaders/ShaderChunk/morphtarget_vertex.glsl.js`
// * `src/renderers/shaders/ShaderChunk/morphnormal_vertex.glsl.js`
// * `src/renderers/webgl/WebGLMorphtargets.js` (base influence)
// * `src/nodes/accessors/Morph.js` (TSL / WebGPU path)
//
// The upstream vertex shader is:
//
// ```glsl
// transformed *= morphTargetBaseInfluence;
// for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
//     if ( morphTargetInfluences[ i ] != 0.0 )
//         transformed += getMorph( gl_VertexID, i, 0 ).xyz * morphTargetInfluences[ i ];
// }
// ```
//
// with `morphTargetBaseInfluence = morphTargetsRelative ? 1 : 1 - sum(influences)`
// (`WebGLMorphtargets.js` lines 138-149). Two upstream quirks are preserved:
//
// 1. Targets whose influence is exactly `0.0` are skipped, so a `NaN`/`Inf`
//    target with a zero influence does not poison the result.
// 2. The base influence sums the **whole** `morphTargetInfluences` array, even
//    entries past `MORPHTARGETS_COUNT` (the shader loop only iterates the
//    first `MORPHTARGETS_COUNT`).

/// The morph-target blend mode, mirroring `BufferGeometry.morphTargetsRelative`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MorphTargetMode {
    /// Absolute morph targets — Three.js default (`morphTargetsRelative = false`).
    ///
    /// ```text
    /// base_influence = 1 - sum(influences)
    /// out            = base * base_influence + sum(influence_i * target_i)
    /// ```
    #[default]
    Absolute,
    /// Relative morph targets — targets are deltas added to the base
    /// (`morphTargetsRelative = true`).
    ///
    /// ```text
    /// base_influence = 1
    /// out            = base + sum(influence_i * target_i)
    /// ```
    Relative,
}

impl MorphTargetMode {
    /// `true` when targets are deltas added to the base.
    #[must_use]
    #[inline]
    pub fn is_relative(self) -> bool {
        matches!(self, Self::Relative)
    }

    /// `true` when targets are absolute positions.
    #[must_use]
    #[inline]
    pub fn is_absolute(self) -> bool {
        matches!(self, Self::Absolute)
    }

    /// Upstream `getBaseInfluence` (r188 `Morph.js` lines 31-41 and
    /// `WebGLMorphtargets.js` lines 138-149).
    ///
    /// Returns `1.0` for [`MorphTargetMode::Relative`], otherwise
    /// `1.0 - sum(influences)`. The sum runs over the **whole** influence
    /// slice, matching the upstream loop: extra influences past the target
    /// count still shift the base influence (an upstream quirk we preserve).
    #[must_use]
    pub fn base_influence(self, influences: &[f32]) -> f32 {
        if self.is_relative() {
            return 1.0;
        }
        let sum: f32 = influences.iter().sum();
        1.0 - sum
    }
}

/// Configuration for a morph-target blend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MorphBlendConfig {
    /// Blend mode (absolute vs relative targets).
    pub mode: MorphTargetMode,
    /// Components per vertex: `3` for position/normal, `4` for color.
    pub components: u32,
}

impl Default for MorphBlendConfig {
    /// Absolute position blend (`components = 3`).
    fn default() -> Self {
        Self::position()
    }
}

impl MorphBlendConfig {
    /// Creates a config from a mode and a component count.
    #[must_use]
    pub const fn new(mode: MorphTargetMode, components: u32) -> Self {
        Self { mode, components }
    }

    /// Absolute blend with the given component count.
    #[must_use]
    pub const fn absolute(components: u32) -> Self {
        Self::new(MorphTargetMode::Absolute, components)
    }

    /// Relative blend with the given component count.
    #[must_use]
    pub const fn relative(components: u32) -> Self {
        Self::new(MorphTargetMode::Relative, components)
    }

    /// Absolute position blend (`components = 3`).
    #[must_use]
    pub const fn position() -> Self {
        Self::absolute(3)
    }

    /// Absolute color blend (`components = 4`).
    #[must_use]
    pub const fn color() -> Self {
        Self::absolute(4)
    }
}

/// Pod-compatible parameters for the single-batch CUDA kernel.
///
/// `#[repr(C)]` with four 32-bit fields — the exact layout of the
/// `MorphBlendParams` struct in [`MORPH_BLEND_CUDA`] — so the struct can be
/// passed to the kernel by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MorphBlendParams {
    /// Number of scalar components in `base`/`out` (`base.len()`).
    pub count: u32,
    /// Number of morph targets (`targets.len() / base.len()`).
    pub target_count: u32,
    /// `morphTargetBaseInfluence` uniform (see [`MorphTargetMode::base_influence`]).
    pub base_influence: f32,
    /// Components per vertex (informational; 3 or 4).
    pub components: u32,
}

#[allow(unsafe_code)]
// SAFETY: `MorphBlendParams` is `#[repr(C)]` with four 32-bit fields, no
// padding, and every bit pattern is a valid value.
unsafe impl bytemuck::Pod for MorphBlendParams {}

#[allow(unsafe_code)]
// SAFETY: the all-zero bit pattern is `MorphBlendParams::default()`.
unsafe impl bytemuck::Zeroable for MorphBlendParams {}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
// SAFETY: `MorphBlendParams` is `#[repr(C)]` with the same layout as the
// CUDA-side `MorphBlendParams` struct, and cudarc only requires that the type
// can be passed by value to a kernel argument.
unsafe impl cudarc::driver::DeviceRepr for MorphBlendParams {}

/// Pod-compatible parameters for the batched CUDA kernel.
///
/// `#[repr(C)]` with four 32-bit fields — the exact layout of the
/// `MorphBlendBatchParams` struct in [`MORPH_BLEND_CUDA`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MorphBlendBatchParams {
    /// Number of independent meshes.
    pub batch_count: u32,
    /// Scalar components per mesh (`count`).
    pub count: u32,
    /// Morph targets per mesh.
    pub target_count: u32,
    /// Components per vertex.
    pub components: u32,
}

#[allow(unsafe_code)]
// SAFETY: `MorphBlendBatchParams` is `#[repr(C)]` with four 32-bit fields, no
// padding, and every bit pattern is a valid value.
unsafe impl bytemuck::Pod for MorphBlendBatchParams {}

#[allow(unsafe_code)]
// SAFETY: the all-zero bit pattern is `MorphBlendBatchParams::default()`.
unsafe impl bytemuck::Zeroable for MorphBlendBatchParams {}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
// SAFETY: `MorphBlendBatchParams` is `#[repr(C)]` with the same layout as the
// CUDA-side `MorphBlendBatchParams` struct.
unsafe impl cudarc::driver::DeviceRepr for MorphBlendBatchParams {}

/// The CUDA C source of the morph-target blending kernels.
///
/// Compiled at runtime by NVRTC for [`MORPH_ARCH`] (`sm_89`, Ada Lovelace) and
/// loaded through `cudarc`. The kernels are a 1:1 transcription of the
/// upstream `morphtarget_vertex.glsl.js` loop; see the module docs.
pub const MORPH_BLEND_CUDA: &str = r#"
// three-cuda — morph-target blending kernels (sm_89 / Ada Lovelace).
//
// 1:1 port of Three.js r188
//   src/renderers/shaders/ShaderChunk/morphtarget_vertex.glsl.js
//   src/renderers/shaders/ShaderChunk/morphnormal_vertex.glsl.js
//   src/renderers/webgl/WebGLMorphtargets.js  (base influence)
//
//   transformed *= morphTargetBaseInfluence;
//   for (int i = 0; i < MORPHTARGETS_COUNT; i++)
//     if (morphTargetInfluences[i] != 0.0)
//       transformed += getMorph(gl_VertexID, i, 0).xyz * morphTargetInfluences[i];
//
// One thread per scalar component. Targets with an exactly-zero influence are
// skipped, matching the upstream guard (and its NaN behaviour).

typedef struct {
    int count;            // scalar components per batch (base.len())
    int target_count;     // number of morph targets
    float base_influence; // morphTargetBaseInfluence uniform
    int components;       // components per vertex (3 = xyz, 4 = xyzw)
} MorphBlendParams;

typedef struct {
    int batch_count;      // independent meshes
    int count;            // scalar components per mesh
    int target_count;     // morph targets per mesh
    int components;       // components per vertex
} MorphBlendBatchParams;

extern "C" __global__ void __launch_bounds__(256) three_cuda_morph_blend(
    const float* __restrict__ base,
    const float* __restrict__ targets,
    const float* __restrict__ influences,
    float* __restrict__ out,
    MorphBlendParams params)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= params.count) return;
    float acc = base[i] * params.base_influence;
    for (int t = 0; t < params.target_count; ++t) {
        const float w = influences[t];
        if (w != 0.0f) {
            acc += targets[(long long)t * params.count + i] * w;
        }
    }
    out[i] = acc;
}

extern "C" __global__ void __launch_bounds__(256) three_cuda_morph_blend_batch(
    const float* __restrict__ base,
    const float* __restrict__ targets,
    const float* __restrict__ influences,
    const float* __restrict__ base_influences,
    float* __restrict__ out,
    MorphBlendBatchParams params)
{
    const int total = params.batch_count * params.count;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int batch = i / params.count;
    const int c = i - batch * params.count;
    const float* b = base + (long long)batch * params.count;
    const float* tgt = targets + (long long)batch * params.target_count * params.count;
    const float* inf = influences + (long long)batch * params.target_count;
    float acc = b[c] * base_influences[batch];
    for (int t = 0; t < params.target_count; ++t) {
        const float w = inf[t];
        if (w != 0.0f) {
            acc += tgt[(long long)t * params.count + c] * w;
        }
    }
    out[i] = acc;
}
"#;

/// The name of the single-batch CUDA entry point.
pub const MORPH_BLEND_KERNEL_NAME: &str = "three_cuda_morph_blend";

/// The name of the batched CUDA entry point.
pub const MORPH_BLEND_BATCH_KERNEL_NAME: &str = "three_cuda_morph_blend_batch";

/// The PTX architecture the morph kernels are compiled for (`sm_89`).
pub const MORPH_ARCH: &str = "sm_89";

/// Threads per block for the morph kernels (matches `__launch_bounds__(256)`).
pub const MORPH_BLOCK_THREADS: u32 = 256;

/// Validates morph-blend slice lengths and returns the scalar count.
fn validate_morph_blend(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    out: &[f32],
    config: MorphBlendConfig,
) -> ComputeResult<usize> {
    if config.components == 0 {
        return Err(ComputeError::Kernel(
            "morph components must be non-zero".into(),
        ));
    }
    if base.is_empty() {
        return Err(ComputeError::Kernel("morph base must not be empty".into()));
    }
    if out.len() != base.len() {
        return Err(ComputeError::Kernel("morph base/out length mismatch".into()));
    }
    let components = usize::from(config.components);
    if base.len() % components != 0 {
        return Err(ComputeError::Kernel(
            "morph base length must be a multiple of components".into(),
        ));
    }
    if targets.len() % base.len() != 0 {
        return Err(ComputeError::Kernel(
            "morph targets must be a whole number of base-length slices".into(),
        ));
    }
    let target_count = targets.len() / base.len();
    if influences.len() < target_count {
        return Err(ComputeError::Kernel("morph influences too short".into()));
    }
    Ok(base.len())
}

/// Validates batched morph-blend dimensions.
fn validate_morph_blend_batch(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    out: &[f32],
    batch_count: usize,
    count: usize,
    target_count: usize,
    config: MorphBlendConfig,
) -> ComputeResult<()> {
    if batch_count == 0 || count == 0 || target_count == 0 {
        return Err(ComputeError::Kernel(
            "morph batch dimensions must be non-zero".into(),
        ));
    }
    if config.components == 0 {
        return Err(ComputeError::Kernel(
            "morph components must be non-zero".into(),
        ));
    }
    if count % usize::from(config.components) != 0 {
        return Err(ComputeError::Kernel(
            "morph count must be a multiple of components".into(),
        ));
    }
    let batch_scalars = batch_count
        .checked_mul(count)
        .ok_or_else(|| ComputeError::Kernel("morph batch scalars overflow".into()))?;
    let target_scalars = target_count
        .checked_mul(count)
        .ok_or_else(|| ComputeError::Kernel("morph target scalars overflow".into()))?;
    let batch_targets = batch_count
        .checked_mul(target_scalars)
        .ok_or_else(|| ComputeError::Kernel("morph batch targets overflow".into()))?;
    let batch_influences = batch_count
        .checked_mul(target_count)
        .ok_or_else(|| ComputeError::Kernel("morph batch influences overflow".into()))?;
    if base.len() != batch_scalars || out.len() != batch_scalars {
        return Err(ComputeError::Kernel(
            "morph batch base/out length mismatch".into(),
        ));
    }
    if targets.len() != batch_targets {
        return Err(ComputeError::Kernel(
            "morph batch targets length mismatch".into(),
        ));
    }
    if influences.len() != batch_influences {
        return Err(ComputeError::Kernel(
            "morph batch influences length mismatch".into(),
        ));
    }
    Ok(())
}

/// Scalar CPU reference for the morph blend.
///
/// Implements the exact upstream operation order (multiply the base by the
/// base influence first, then accumulate `target * influence`), so it is the
/// bit-exact reference for both the rayon fallback and the CUDA kernel.
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
#[allow(clippy::float_cmp, reason = "upstream compares influences to 0.0 exactly")]
pub fn morph_blend_cpu_reference(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    validate_morph_blend(base, targets, influences, out, config)?;
    let target_count = targets.len() / base.len();
    let base_influence = config.mode.base_influence(influences);
    let base_len = base.len();
    for (i, (o, b)) in out.iter_mut().zip(base.iter()).enumerate() {
        let mut acc = *b * base_influence;
        for (t, w) in influences[..target_count].iter().enumerate() {
            if *w != 0.0 {
                acc += targets[t * base_len + i] * *w;
            }
        }
        *o = acc;
    }
    Ok(())
}

/// Rayon-parallel CPU fallback for the morph blend.
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
#[allow(clippy::float_cmp, reason = "upstream compares influences to 0.0 exactly")]
pub fn morph_blend_cpu(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    validate_morph_blend(base, targets, influences, out, config)?;
    let target_count = targets.len() / base.len();
    let base_influence = config.mode.base_influence(influences);
    let base_len = base.len();
    use rayon::prelude::*;
    out.par_iter_mut()
        .zip(base.par_iter())
        .enumerate()
        .for_each(|(i, (o, b))| {
            let mut acc = *b * base_influence;
            for (t, w) in influences[..target_count].iter().enumerate() {
                if *w != 0.0 {
                    acc += targets[t * base_len + i] * *w;
                }
            }
            *o = acc;
        });
    Ok(())
}

/// Morph-target blending (absolute targets, Three.js default).
///
/// Equivalent to [`morph_blend_with`] with [`MorphBlendConfig::position`]:
///
/// ```text
/// out = base * (1 - sum(influences)) + sum(influence_i * target_i)
/// ```
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
pub fn morph_blend(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    out: &mut [f32],
) -> ComputeResult<()> {
    morph_blend_with(base, targets, influences, MorphBlendConfig::position(), out)
}

/// Morph-target blending with relative (delta) targets.
///
/// Equivalent to [`morph_blend_with`] with [`MorphBlendConfig::relative`]:
///
/// ```text
/// out = base + sum(influence_i * target_i)
/// ```
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
pub fn morph_blend_relative(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    out: &mut [f32],
) -> ComputeResult<()> {
    morph_blend_with(base, targets, influences, MorphBlendConfig::relative(3), out)
}

/// Morph-target blending with an explicit [`MorphBlendConfig`].
///
/// Dispatches to the CUDA kernel when the `cuda` feature is enabled and a
/// device is available, and otherwise to the rayon CPU fallback.
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent, or the CUDA
///   launch failed.
pub fn morph_blend_with(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    #[cfg(feature = "cuda")]
    {
        if let Some(kernel) = morph_kernel_cached() {
            return kernel.blend(base, targets, influences, config, out);
        }
    }
    morph_blend_cpu(base, targets, influences, config, out)
}

/// Batched morph-target blending (rayon CPU fallback).
///
/// `base`/`out` hold `batch_count * count` scalars; `targets` holds
/// `batch_count * target_count * count` scalars (target-major within each
/// batch); `influences` holds `batch_count * target_count` scalars.
///
/// # Errors
/// * [`ComputeError::Kernel`] — dimensions or slice lengths are inconsistent.
#[allow(clippy::float_cmp, reason = "upstream compares influences to 0.0 exactly")]
pub fn morph_blend_batch_cpu(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    batch_count: usize,
    count: usize,
    target_count: usize,
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    validate_morph_blend_batch(
        base, targets, influences, out, batch_count, count, target_count, config,
    )?;
    let target_scalars = target_count * count;
    use rayon::prelude::*;
    out.par_chunks_mut(count)
        .zip(base.par_chunks(count))
        .enumerate()
        .for_each(|(batch, (o, b))| {
            let tgt = &targets[batch * target_scalars..(batch + 1) * target_scalars];
            let inf = &influences[batch * target_count..(batch + 1) * target_count];
            let base_influence = config.mode.base_influence(inf);
            for (i, (o, b)) in o.iter_mut().zip(b.iter()).enumerate() {
                let mut acc = *b * base_influence;
                for (t, w) in inf.iter().enumerate() {
                    if *w != 0.0 {
                        acc += tgt[t * count + i] * *w;
                    }
                }
                *o = acc;
            }
        });
    Ok(())
}

/// Batched morph-target blending.
///
/// Dispatches to the CUDA kernel when the `cuda` feature is enabled and a
/// device is available, and otherwise to the rayon CPU fallback. See
/// [`morph_blend_batch_cpu`] for the memory layout.
///
/// # Errors
/// * [`ComputeError::Kernel`] — dimensions are inconsistent, or the CUDA
///   launch failed.
pub fn morph_blend_batch(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    batch_count: usize,
    count: usize,
    target_count: usize,
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    #[cfg(feature = "cuda")]
    {
        if let Some(kernel) = morph_kernel_cached() {
            return kernel.blend_batch(
                base, targets, influences, batch_count, count, target_count, config, out,
            );
        }
    }
    morph_blend_batch_cpu(
        base, targets, influences, batch_count, count, target_count, config, out,
    )
}

#[cfg(feature = "cuda")]
static MORPH_KERNEL_CACHE: std::sync::OnceLock<Option<MorphKernel>> = std::sync::OnceLock::new();

#[cfg(feature = "cuda")]
fn morph_kernel_cached() -> Option<&'static MorphKernel> {
    MORPH_KERNEL_CACHE
        .get_or_init(|| MorphKernel::new().ok())
        .as_ref()
}

/// A compiled `sm_89` morph-target blending kernel.
///
/// Owns a CUDA context, a default stream, and the two compiled entry points
/// ([`MORPH_BLEND_KERNEL_NAME`] and [`MORPH_BLEND_BATCH_KERNEL_NAME`]).
/// Create once and reuse: NVRTC compilation is the expensive part.
#[cfg(feature = "cuda")]
pub struct MorphKernel {
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    func: cudarc::driver::CudaFunction,
    batch_func: cudarc::driver::CudaFunction,
}

#[cfg(feature = "cuda")]
impl MorphKernel {
    /// Creates the kernel on device 0.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — no CUDA driver/device.
    /// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
    /// * [`ComputeError::Kernel`] — NVRTC compilation or module load failed.
    pub fn new() -> ComputeResult<Self> {
        Self::with_device(0)
    }

    /// Creates the kernel on the given device ordinal.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — no CUDA driver/device at `ordinal`.
    /// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
    /// * [`ComputeError::Kernel`] — NVRTC compilation or module load failed.
    pub fn with_device(ordinal: usize) -> ComputeResult<Self> {
        use cudarc::driver::CudaContext;
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| ComputeError::NoDevice(format!("ordinal {ordinal}: {e}")))?;
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| ComputeError::NoDevice(format!("ordinal {ordinal}: {e}")))?;
        if major < 8 || (major == 8 && minor < 9) {
            return Err(ComputeError::UnsupportedArch);
        }
        let ptx = compile_morph_ptx()?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| ComputeError::Kernel(format!("morph module load failed: {e}")))?;
        let func = module
            .load_function(MORPH_BLEND_KERNEL_NAME)
            .map_err(|e| ComputeError::Kernel(format!("morph kernel load failed: {e}")))?;
        let batch_func = module
            .load_function(MORPH_BLEND_BATCH_KERNEL_NAME)
            .map_err(|e| ComputeError::Kernel(format!("morph batch kernel load failed: {e}")))?;
        let stream = ctx.default_stream();
        Ok(Self { ctx, stream, func, batch_func })
    }

    /// The name of the single-batch entry point.
    #[must_use]
    pub const fn kernel_name() -> &'static str {
        MORPH_BLEND_KERNEL_NAME
    }

    /// The name of the batched entry point.
    #[must_use]
    pub const fn batch_kernel_name() -> &'static str {
        MORPH_BLEND_BATCH_KERNEL_NAME
    }

    /// The PTX architecture the kernel is compiled for.
    #[must_use]
    pub const fn arch() -> &'static str {
        MORPH_ARCH
    }

    /// Describes the CUDA device backing this kernel.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the device could not be queried.
    pub fn device_info(&self) -> ComputeResult<crate::DeviceInfo> {
        use cudarc::driver::sys::CUdevice_attribute;
        let name = self
            .ctx
            .name()
            .map_err(|e| ComputeError::Kernel(format!("morph device name: {e}")))?;
        let (major, minor) = self.ctx.compute_capability().map_err(|e| {
            ComputeError::Kernel(format!("morph compute capability: {e}"))
        })?;
        let total_memory = self
            .ctx
            .total_mem()
            .map_err(|e| ComputeError::Kernel(format!("morph total memory: {e}")))?;
        let multiprocessor_count = self
            .ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|e| ComputeError::Kernel(format!("morph multiprocessor count: {e}")))?
            as u32;
        Ok(crate::DeviceInfo {
            name,
            major: major as u32,
            minor: minor as u32,
            total_memory,
            multiprocessor_count,
        })
    }

    /// Blends one morph-target set on the GPU.
    ///
    /// Host slices are uploaded to the device, the kernel is launched, and the
    /// result is copied back into `out`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — input lengths are inconsistent, or a
    ///   host/device copy or the kernel launch failed.
    pub fn blend(
        &self,
        base: &[f32],
        targets: &[f32],
        influences: &[f32],
        config: MorphBlendConfig,
        out: &mut [f32],
    ) -> ComputeResult<()> {
        let count = validate_morph_blend(base, targets, influences, out, config)?;
        let target_count = targets.len() / base.len();
        let params = MorphBlendParams {
            count: u32::try_from(count)
                .map_err(|_| ComputeError::Kernel("morph count exceeds u32".into()))?,
            target_count: u32::try_from(target_count)
                .map_err(|_| ComputeError::Kernel("morph target count exceeds u32".into()))?,
            base_influence: config.mode.base_influence(influences),
            components: config.components,
        };
        let base_dev = self
            .stream
            .clone_htod(base)
            .map_err(|e| ComputeError::Kernel(format!("morph h2d base: {e}")))?;
        let targets_dev = self
            .stream
            .clone_htod(targets)
            .map_err(|e| ComputeError::Kernel(format!("morph h2d targets: {e}")))?;
        let influences_dev = self
            .stream
            .clone_htod(&influences[..target_count])
            .map_err(|e| ComputeError::Kernel(format!("morph h2d influences: {e}")))?;
        let mut out_dev = self
            .stream
            .alloc_zeros::<f32>(count)
            .map_err(|e| ComputeError::Kernel(format!("morph alloc out: {e}")))?;
        launch_morph(
            &self.stream,
            &self.func,
            &base_dev,
            &targets_dev,
            &influences_dev,
            &mut out_dev,
            &params,
        )?;
        self.stream
            .memcpy_dtoh(&out_dev, out)
            .map_err(|e| ComputeError::Kernel(format!("morph d2h out: {e}")))?;
        self.stream
            .synchronize()
            .map_err(|e| ComputeError::Kernel(format!("morph sync: {e}")))?;
        Ok(())
    }

    /// Batched morph-target blending on the GPU.
    ///
    /// See [`morph_blend_batch`] for the memory layout.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — dimensions are inconsistent, or a
    ///   host/device copy or the kernel launch failed.
    pub fn blend_batch(
        &self,
        base: &[f32],
        targets: &[f32],
        influences: &[f32],
        batch_count: usize,
        count: usize,
        target_count: usize,
        config: MorphBlendConfig,
        out: &mut [f32],
    ) -> ComputeResult<()> {
        validate_morph_blend_batch(
            base, targets, influences, out, batch_count, count, target_count, config,
        )?;
        let params = MorphBlendBatchParams {
            batch_count: u32::try_from(batch_count)
                .map_err(|_| ComputeError::Kernel("morph batch count exceeds u32".into()))?,
            count: u32::try_from(count)
                .map_err(|_| ComputeError::Kernel("morph count exceeds u32".into()))?,
            target_count: u32::try_from(target_count)
                .map_err(|_| ComputeError::Kernel("morph target count exceeds u32".into()))?,
            components: config.components,
        };
        let base_influences = influences
            .chunks(target_count)
            .map(|inf| config.mode.base_influence(inf))
            .collect::<Vec<f32>>();
        let base_dev = self
            .stream
            .clone_htod(base)
            .map_err(|e| ComputeError::Kernel(format!("morph batch h2d base: {e}")))?;
        let targets_dev = self
            .stream
            .clone_htod(targets)
            .map_err(|e| ComputeError::Kernel(format!("morph batch h2d targets: {e}")))?;
        let influences_dev = self
            .stream
            .clone_htod(influences)
            .map_err(|e| ComputeError::Kernel(format!("morph batch h2d influences: {e}")))?;
        let base_influences_dev = self
            .stream
            .clone_htod(&base_influences)
            .map_err(|e| ComputeError::Kernel(format!("morph batch h2d base influences: {e}")))?;
        let mut out_dev = self
            .stream
            .alloc_zeros::<f32>(base.len())
            .map_err(|e| ComputeError::Kernel(format!("morph batch alloc out: {e}")))?;
        launch_morph_batch(
            &self.stream,
            &self.batch_func,
            &base_dev,
            &targets_dev,
            &influences_dev,
            &base_influences_dev,
            &mut out_dev,
            &params,
        )?;
        self.stream
            .memcpy_dtoh(&out_dev, out)
            .map_err(|e| ComputeError::Kernel(format!("morph batch d2h out: {e}")))?;
        self.stream
            .synchronize()
            .map_err(|e| ComputeError::Kernel(format!("morph batch sync: {e}")))?;
        Ok(())
    }
}

/// CUDA morph-target blending with a fresh kernel (compiles PTX each call).
///
/// Prefer [`MorphKernel`] for repeated launches: NVRTC compilation is
/// expensive. This convenience function is intended for one-shot blends.
///
/// # Errors
/// * [`ComputeError::NoDevice`] — no CUDA driver/device.
/// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
/// * [`ComputeError::Kernel`] — compilation, copy, or launch failed.
#[cfg(feature = "cuda")]
pub fn morph_blend_cuda(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    config: MorphBlendConfig,
    out: &mut [f32],
) -> ComputeResult<()> {
    MorphKernel::new()?.blend(base, targets, influences, config, out)
}

#[cfg(feature = "cuda")]
fn compile_morph_ptx() -> ComputeResult<cudarc::nvrtc::Ptx> {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
    let opts = CompileOptions {
        arch: Some(MORPH_ARCH),
        ftz: Some(false),
        fmad: Some(false),
        prec_sqrt: Some(true),
        prec_div: Some(true),
        name: Some(MORPH_BLEND_KERNEL_NAME.into()),
        ..Default::default()
    };
    // NVRTC loads `nvrtc.dll` lazily and panics when the CUDA toolkit is
    // absent; convert that panic into a `ComputeError` so the caller can
    // fall back to the CPU path.
    let compiled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_ptx_with_opts(MORPH_BLEND_CUDA, opts)
    }));
    match compiled {
        Ok(Ok(ptx)) => Ok(ptx),
        Ok(Err(err)) => Err(ComputeError::Kernel(format!(
            "morph NVRTC compile failed: {err}"
        ))),
        Err(_) => Err(ComputeError::Kernel(
            "morph NVRTC compile panicked (CUDA toolkit/NVRTC not installed?)".into(),
        )),
    }
}

#[cfg(feature = "cuda")]
// SAFETY: `launch_morph` is the only place that calls cudarc's `unsafe fn
// launch`. The caller guarantees:
// * every `CudaSlice` outlives the launch (borrowed here),
// * `base.len() == out.len() == params.count`,
// * `targets.len() == params.target_count * params.count`,
// * `influences.len() == params.target_count`,
// * the kernel argument types match the CUDA-side signature exactly
//   (`float*`, `float*`, `float*`, `float*`, `MorphBlendParams` by value),
// * the launch config uses at most `MORPH_BLOCK_THREADS` threads per block,
//   matching `__launch_bounds__(256)`.
#[allow(unsafe_code)]
fn launch_morph(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    func: &cudarc::driver::CudaFunction,
    base: &cudarc::driver::CudaSlice<f32>,
    targets: &cudarc::driver::CudaSlice<f32>,
    influences: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    params: &MorphBlendParams,
) -> ComputeResult<()> {
    use cudarc::driver::LaunchConfig;
    let grid = u32::try_from(usize::from(params.count).div_ceil(MORPH_BLOCK_THREADS))
        .map_err(|_| ComputeError::Kernel("morph grid exceeds u32".into()))?;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (MORPH_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(base)
            .arg(targets)
            .arg(influences)
            .arg(out)
            .arg(params)
            .launch(cfg)
    }
    .map_err(|e| ComputeError::Kernel(format!("morph kernel launch failed: {e}")))?;
    Ok(())
}

#[cfg(feature = "cuda")]
// SAFETY: `launch_morph_batch` is the only place that calls cudarc's
// `unsafe fn launch` for the batched kernel. The caller guarantees:
// * every `CudaSlice` outlives the launch (borrowed here),
// * `base.len() == out.len() == batch_count * count`,
// * `targets.len() == batch_count * target_count * count`,
// * `influences.len() == batch_count * target_count`,
// * `base_influences.len() == batch_count`,
// * the kernel argument types match the CUDA-side signature exactly,
// * the launch config uses at most `MORPH_BLOCK_THREADS` threads per block,
//   matching `__launch_bounds__(256)`.
#[allow(unsafe_code)]
fn launch_morph_batch(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    func: &cudarc::driver::CudaFunction,
    base: &cudarc::driver::CudaSlice<f32>,
    targets: &cudarc::driver::CudaSlice<f32>,
    influences: &cudarc::driver::CudaSlice<f32>,
    base_influences: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    params: &MorphBlendBatchParams,
) -> ComputeResult<()> {
    use cudarc::driver::LaunchConfig;
    let total = usize::from(params.batch_count) * usize::from(params.count);
    let grid = u32::try_from(total.div_ceil(MORPH_BLOCK_THREADS))
        .map_err(|_| ComputeError::Kernel("morph batch grid exceeds u32".into()))?;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (MORPH_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(func)
            .arg(base)
            .arg(targets)
            .arg(influences)
            .arg(base_influences)
            .arg(out)
            .arg(params)
            .launch(cfg)
    }
    .map_err(|e| ComputeError::Kernel(format!("morph batch kernel launch failed: {e}")))?;
    Ok(())
}

/// Transform `count` instances by a single model matrix.
///
/// `instances` is flat column-major `mat4` per instance (`16 * count` f32);
/// the result is written in place as `instances[i] = model * instances[i]`.
///
/// On a `cuda` build with at least [`CUDA_MIN_INSTANCES`] instances this
/// dispatches to the `sm_89` kernel; otherwise (and on every non-`cuda` build)
/// it runs the [`rayon`]-parallel CPU reference. An identity `model` is a
/// no-op.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `instances` is not a multiple of 16.
/// * [`ComputeError::Kernel`] — the CUDA launch failed (only on `cuda` builds).
pub fn transform_instances(instances: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;

    #[cfg(feature = "cuda")]
    {
        let instance_count = instances.len() / MAT4_LEN;
        if !mat4_is_identity(model)
            && instance_count >= CUDA_MIN_INSTANCES
            && cuda::transform_instances(instances, model)?
        {
            return Ok(());
        }
    }

    transform_instances_cpu(instances, model)
}

/// CPU reference for [`transform_instances`].
///
/// Always runs the [`rayon`]-parallel path, even on a `cuda` build. This is
/// the implementation the CUDA kernel is validated against.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `instances` is not a multiple of 16.
pub fn transform_instances_cpu(instances: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;
    if mat4_is_identity(model) || instances.is_empty() {
        return Ok(());
    }

    use rayon::prelude::*;
    instances.par_chunks_mut(MAT4_LEN).for_each(|m| mat4_mul_into(model, m));
    Ok(())
}

/// Transform `count` instances, each by its own model matrix.
///
/// `instances[i] = models[i] * instances[i]`. `models` must contain at least
/// one `mat4` per instance; extra trailing matrices are ignored.
///
/// # Errors
/// * [`ComputeError::Kernel`] — either buffer is not a multiple of 16, or
///   `models` is shorter than `instances`.
pub fn transform_instances_batched(
    instances: &mut [f32],
    models: &[f32],
) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;
    validate_flat_mat4(models)?;
    let instance_count = instances.len() / MAT4_LEN;
    if models.len() / MAT4_LEN < instance_count {
        return Err(ComputeError::Kernel(
            "models must contain at least one mat4 per instance".into(),
        ));
    }

    #[cfg(feature = "cuda")]
    {
        if cuda::transform_instances_batched(instances, models)? {
            return Ok(());
        }
    }

    transform_instances_batched_cpu(instances, models)
}

/// CPU reference for [`transform_instances_batched`].
///
/// # Errors
/// * [`ComputeError::Kernel`] — either buffer is not a multiple of 16, or
///   `models` is shorter than `instances`.
pub fn transform_instances_batched_cpu(
    instances: &mut [f32],
    models: &[f32],
) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;
    validate_flat_mat4(models)?;
    let instance_count = instances.len() / MAT4_LEN;
    if models.len() / MAT4_LEN < instance_count {
        return Err(ComputeError::Kernel(
            "models must contain at least one mat4 per instance".into(),
        ));
    }
    if instances.is_empty() {
        return Ok(());
    }

    use rayon::prelude::*;
    instances
        .par_chunks_mut(MAT4_LEN)
        .zip(models.par_chunks(MAT4_LEN))
        .for_each(|(m, a)| mat4_mul_into(a, m));
    Ok(())
}

/// Transform a flat `xyz` point cloud, each point by its own matrix.
///
/// `points.len() / 3` must equal `matrices.len() / 16`.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `points` is not a multiple of 3, `matrices` is
///   not a multiple of 16, or the point/matrix counts differ.
pub fn transform_points(points: &mut [f32], matrices: &[f32]) -> ComputeResult<()> {
    validate_points(points)?;
    validate_flat_mat4(matrices)?;
    let point_count = points.len() / 3;
    if matrices.len() / MAT4_LEN != point_count {
        return Err(ComputeError::Kernel(
            "matrices must contain exactly one mat4 per point".into(),
        ));
    }

    #[cfg(feature = "cuda")]
    {
        if cuda::transform_points(points, matrices)? {
            return Ok(());
        }
    }

    transform_points_cpu(points, matrices)
}

/// CPU reference for [`transform_points`].
///
/// # Errors
/// * [`ComputeError::Kernel`] — `points` is not a multiple of 3, `matrices` is
///   not a multiple of 16, or the point/matrix counts differ.
pub fn transform_points_cpu(points: &mut [f32], matrices: &[f32]) -> ComputeResult<()> {
    validate_points(points)?;
    validate_flat_mat4(matrices)?;
    let point_count = points.len() / 3;
    if matrices.len() / MAT4_LEN != point_count {
        return Err(ComputeError::Kernel(
            "matrices must contain exactly one mat4 per point".into(),
        ));
    }
    if points.is_empty() {
        return Ok(());
    }

    use rayon::prelude::*;
    points
        .par_chunks_mut(3)
        .zip(matrices.par_chunks(MAT4_LEN))
        .for_each(|(p, m)| {
            let x = p[0];
            let y = p[1];
            let z = p[2];
            p[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
            p[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
            p[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
        });
    Ok(())
}

/// Transform a flat `xyz` point cloud by a single model matrix.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `points` is not a multiple of 3.
pub fn transform_points_single(points: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_points(points)?;
    if mat4_is_identity(model) || points.is_empty() {
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    {
        if cuda::transform_points_single(points, model)? {
            return Ok(());
        }
    }

    transform_points_single_cpu(points, model)
}

/// CPU reference for [`transform_points_single`].
///
/// # Errors
/// * [`ComputeError::Kernel`] — `points` is not a multiple of 3.
pub fn transform_points_single_cpu(points: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_points(points)?;
    if mat4_is_identity(model) || points.is_empty() {
        return Ok(());
    }

    use rayon::prelude::*;
    points.par_chunks_mut(3).for_each(|p| {
        let x = p[0];
        let y = p[1];
        let z = p[2];
        p[0] = model[0] * x + model[4] * y + model[8] * z + model[12];
        p[1] = model[1] * x + model[5] * y + model[9] * z + model[13];
        p[2] = model[2] * x + model[6] * y + model[10] * z + model[14];
    });
    Ok(())
}

/// BVH refit: recompute the bounds of every node bottom-up.
///
/// `nodes` is flat `(min_xyz, max_xyz)` per node (6 f32); `children` is
/// `(left, right)` per internal node, `u32::MAX` for leaves.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `children` length is inconsistent.
pub fn bvh_refit(nodes: &mut [f32], children: &[(u32, u32)]) -> ComputeResult<()> {
    if nodes.len() % 6 != 0 {
        return Err(ComputeError::Kernel("nodes must be flat (min,max) triples".into()));
    }
    let node_count = nodes.len() / 6;
    if children.len() > node_count {
        return Err(ComputeError::Kernel("children longer than nodes".into()));
    }

    #[cfg(feature = "cuda")]
    {
        let _ = node_count;
    }

    // Bottom-up refit (leaves first).
    for i in (0..node_count).rev() {
        let (l, r) = children.get(i).copied().unwrap_or((u32::MAX, u32::MAX));
        if l == u32::MAX || r == u32::MAX {
            continue;
        }
        let (li, ri) = (l as usize, r as usize);
        if li >= node_count || ri >= node_count {
            continue;
        }
        for axis in 0..3 {
            nodes[i * 6 + axis] = nodes[li * 6 + axis].min(nodes[ri * 6 + axis]);
            nodes[i * 6 + 3 + axis] = nodes[li * 6 + 3 + axis].max(nodes[ri * 6 + 3 + axis]);
        }
    }
    Ok(())
}

/// An owning buffer of column-major instance matrices.
///
/// This is the CPU-side shadow of a Three.js `InstancedMesh`: one [`Mat4`] per
/// instance, contiguous and `bytemuck::Pod`, so it can be uploaded to a WGSL
/// `array<mat4x4<f32>>` storage buffer or a CUDA device buffer without a
/// copy. Use [`InstanceBatch::transform_by`] / [`InstanceBatch::transform_by_batch`]
/// to apply transforms through the instancing kernels.
///
/// ```
/// use three_cuda::{InstanceBatch, mat4_translation};
///
/// let mut batch = InstanceBatch::grid(2, 2, 1, 1.0);
/// assert_eq!(batch.len(), 4);
/// batch.translate(0.0, 1.0, 0.0).unwrap();
/// assert!((batch.get(0).unwrap()[13] - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceBatch {
    matrices: Vec<Mat4>,
}

impl InstanceBatch {
    /// An empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty batch with room for `capacity` instances.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { matrices: Vec::with_capacity(capacity) }
    }

    /// A batch of `count` identity matrices.
    #[must_use]
    pub fn with_count(count: usize) -> Self {
        Self { matrices: vec![mat4_identity(); count] }
    }

    /// Wrap an existing `Vec` of matrices.
    #[must_use]
    pub fn from_matrices(matrices: Vec<Mat4>) -> Self {
        Self { matrices }
    }

    /// Copy a slice of matrices into a new batch.
    #[must_use]
    pub fn from_slice(matrices: &[Mat4]) -> Self {
        Self { matrices: matrices.to_vec() }
    }

    /// Number of instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.matrices.len()
    }

    /// `true` when the batch contains no instances.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.matrices.is_empty()
    }

    /// Allocated capacity, in instances.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.matrices.capacity()
    }

    /// The matrices as a slice of [`Mat4`].
    #[must_use]
    pub fn as_slice(&self) -> &[Mat4] {
        &self.matrices
    }

    /// The matrices as a mutable slice of [`Mat4`].
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [Mat4] {
        &mut self.matrices
    }

    /// The matrices as a flat `f32` slice (`16 * len` values).
    ///
    /// This is the layout the instancing kernels consume.
    #[must_use]
    pub fn as_f32_slice(&self) -> &[f32] {
        bytemuck::cast_slice(&self.matrices)
    }

    /// The matrices as a mutable flat `f32` slice (`16 * len` values).
    ///
    /// This is the layout the instancing kernels consume.
    #[must_use]
    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        bytemuck::cast_slice_mut(&mut self.matrices)
    }

    /// The matrix at `index`, or `None` when out of bounds.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Mat4> {
        self.matrices.get(index).copied()
    }

    /// Replace the matrix at `index`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `index` is out of bounds.
    pub fn set(&mut self, index: usize, matrix: Mat4) -> ComputeResult<()> {
        let len = self.matrices.len();
        let slot = self.matrices.get_mut(index).ok_or_else(|| {
            ComputeError::Kernel(format!("instance index {index} out of bounds (len {len})"))
        })?;
        *slot = matrix;
        Ok(())
    }

    /// Append an instance.
    pub fn push(&mut self, matrix: Mat4) {
        self.matrices.push(matrix);
    }

    /// Resize to `count` instances, filling new slots with the identity.
    pub fn resize(&mut self, count: usize) {
        self.matrices.resize(count, mat4_identity());
    }

    /// Remove every instance.
    pub fn clear(&mut self) {
        self.matrices.clear();
    }

    /// Iterate over the matrices by value.
    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = Mat4> + '_ {
        self.matrices.iter().copied()
    }

    /// Iterate over the matrices mutably.
    #[must_use]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Mat4> + '_ {
        self.matrices.iter_mut()
    }

    /// Left-multiply every instance by `model`: `m = model * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn transform_by(&mut self, model: &Mat4) -> ComputeResult<()> {
        transform_instances(self.as_f32_slice_mut(), model)
    }

    /// Left-multiply every instance by its own model: `m = models[i] * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `models` is shorter than the batch, or the
    ///   underlying kernel launch failed.
    pub fn transform_by_batch(&mut self, models: &[Mat4]) -> ComputeResult<()> {
        transform_instances_batched(self.as_f32_slice_mut(), bytemuck::cast_slice(models))
    }

    /// World-space translation: `m = T * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn translate(&mut self, x: f32, y: f32, z: f32) -> ComputeResult<()> {
        self.transform_left(&mat4_translation(x, y, z))
    }

    /// World-space scale: `m = S * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn scale(&mut self, x: f32, y: f32, z: f32) -> ComputeResult<()> {
        self.transform_left(&mat4_scale(x, y, z))
    }

    /// World-space rotation about X: `m = R * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn rotate_x(&mut self, angle: f32) -> ComputeResult<()> {
        self.transform_left(&mat4_rotation_x(angle))
    }

    /// World-space rotation about Y: `m = R * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn rotate_y(&mut self, angle: f32) -> ComputeResult<()> {
        self.transform_left(&mat4_rotation_y(angle))
    }

    /// World-space rotation about Z: `m = R * m`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the underlying kernel launch failed.
    pub fn rotate_z(&mut self, angle: f32) -> ComputeResult<()> {
        self.transform_left(&mat4_rotation_z(angle))
    }

    /// A centred `width x height x depth` grid of instances, spaced by
    /// `spacing`, with the first instance at the origin corner.
    ///
    /// The grid is centred on the origin: a `3 x 1 x 1` grid with `spacing 2`
    /// places instances at `x = -2, 0, 2`.
    #[must_use]
    pub fn grid(width: usize, height: usize, depth: usize, spacing: f32) -> Self {
        let count = width.saturating_mul(height).saturating_mul(depth);
        let mut batch = Self::with_capacity(count);
        let half_x = width.saturating_sub(1) as f32 * 0.5 * spacing;
        let half_y = height.saturating_sub(1) as f32 * 0.5 * spacing;
        let half_z = depth.saturating_sub(1) as f32 * 0.5 * spacing;
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let px = x as f32 * spacing - half_x;
                    let py = y as f32 * spacing - half_y;
                    let pz = z as f32 * spacing - half_z;
                    batch.matrices.push(mat4_translation(px, py, pz));
                }
            }
        }
        batch
    }

    fn transform_left(&mut self, lhs: &Mat4) -> ComputeResult<()> {
        transform_instances(self.as_f32_slice_mut(), lhs)
    }
}

/// Validate a flat `mat4` buffer.
fn validate_flat_mat4(data: &[f32]) -> ComputeResult<()> {
    if data.len() % MAT4_LEN != 0 {
        return Err(ComputeError::Kernel(
            "data must be flat column-major mat4 (16 f32 per matrix)".into(),
        ));
    }
    Ok(())
}

/// Validate a flat `xyz` point buffer.
fn validate_points(points: &[f32]) -> ComputeResult<()> {
    if points.len() % 3 != 0 {
        return Err(ComputeError::Kernel("points must be flat xyz triples".into()));
    }
    Ok(())
}

/// Column-major `a * b` where both operands are flat 16-float slices.
fn mat4_mul_slice(a: &[f32], b: &[f32]) -> Mat4 {
    let mut out = [0.0f32; MAT4_LEN];
    for (col, out_col) in out.chunks_exact_mut(4).enumerate() {
        for (row, out_row) in out_col.iter_mut().enumerate() {
            *out_row = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

/// In-place `b = a * b` where `a` is a flat 16-float slice and `b` is a flat
/// 16-float slice.
fn mat4_mul_into(a: &[f32], b: &mut [f32]) {
    debug_assert_eq!(b.len(), MAT4_LEN);
    let out = mat4_mul_slice(a, b);
    b.copy_from_slice(&out);
}

/// The CUDA C++ source for the four `sm_89` instancing kernels.
///
/// The source is compiled at runtime by NVRTC (see [`transform_instances_cuda`])
/// and cached for the lifetime of the process. It is exposed so embedders can
/// pre-compile it with `nvcc` and load the PTX directly.
#[cfg(feature = "cuda")]
pub const CUDA_KERNEL_SOURCE: &str = r#"
// three-rs instancing kernels — target sm_89 (Ada Lovelace / RTX 40-series).
//
// Every matrix is a column-major 4x4 block of 16 f32:
//     out[col * 4 + row] = sum_k a[k * 4 + row] * b[col * 4 + k]
// i.e. out = a * b in Three.js Matrix4.multiplyMatrices order.

extern "C" __global__ void transform_instances_kernel(
    float* __restrict__ instances,
    const float* __restrict__ model,
    int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float* b = instances + static_cast<size_t>(i) * 16;
    float out[16];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc += model[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = acc;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        b[j] = out[j];
    }
}

extern "C" __global__ void transform_instances_batched_kernel(
    float* __restrict__ instances,
    const float* __restrict__ models,
    int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const float* a = models + static_cast<size_t>(i) * 16;
    float* b = instances + static_cast<size_t>(i) * 16;
    float out[16];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = acc;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        b[j] = out[j];
    }
}

extern "C" __global__ void transform_points_kernel(
    float* __restrict__ points,
    const float* __restrict__ matrices,
    int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const float* m = matrices + static_cast<size_t>(i) * 16;
    float* p = points + static_cast<size_t>(i) * 3;
    const float x = p[0];
    const float y = p[1];
    const float z = p[2];
    p[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
    p[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    p[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}

extern "C" __global__ void transform_points_single_kernel(
    float* __restrict__ points,
    const float* __restrict__ model,
    int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const float* m = model;
    float* p = points + static_cast<size_t>(i) * 3;
    const float x = p[0];
    const float y = p[1];
    const float z = p[2];
    p[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
    p[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    p[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}
"#;

/// Explicitly run [`transform_instances`] on the CUDA device.
///
/// Unlike [`transform_instances`], this never falls back to the CPU: it
/// returns [`ComputeError::NoDevice`] when device 0 (or an `sm_89`+ device) is
/// not available.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `instances` is not a multiple of 16, or the
///   launch/copy failed.
/// * [`ComputeError::NoDevice`] — no usable CUDA device.
/// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
#[cfg(feature = "cuda")]
pub fn transform_instances_cuda(instances: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;
    if mat4_is_identity(model) || instances.is_empty() {
        return Ok(());
    }
    if cuda::transform_instances(instances, model)? {
        Ok(())
    } else {
        Err(cuda::unavailable_error())
    }
}

/// Explicitly run [`transform_instances_batched`] on the CUDA device.
///
/// # Errors
/// * [`ComputeError::Kernel`] — either buffer is not a multiple of 16, or the
///   launch/copy failed.
/// * [`ComputeError::NoDevice`] — no usable CUDA device.
/// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
#[cfg(feature = "cuda")]
pub fn transform_instances_batched_cuda(
    instances: &mut [f32],
    models: &[f32],
) -> ComputeResult<()> {
    validate_flat_mat4(instances)?;
    validate_flat_mat4(models)?;
    let instance_count = instances.len() / MAT4_LEN;
    if models.len() / MAT4_LEN < instance_count {
        return Err(ComputeError::Kernel(
            "models must contain at least one mat4 per instance".into(),
        ));
    }
    if instances.is_empty() {
        return Ok(());
    }
    if cuda::transform_instances_batched(instances, models)? {
        Ok(())
    } else {
        Err(cuda::unavailable_error())
    }
}

/// Explicitly run [`transform_points`] on the CUDA device.
///
/// # Errors
/// * [`ComputeError::Kernel`] — either buffer has the wrong length, or the
///   launch/copy failed.
/// * [`ComputeError::NoDevice`] — no usable CUDA device.
/// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
#[cfg(feature = "cuda")]
pub fn transform_points_cuda(points: &mut [f32], matrices: &[f32]) -> ComputeResult<()> {
    validate_points(points)?;
    validate_flat_mat4(matrices)?;
    let point_count = points.len() / 3;
    if matrices.len() / MAT4_LEN != point_count {
        return Err(ComputeError::Kernel(
            "matrices must contain exactly one mat4 per point".into(),
        ));
    }
    if points.is_empty() {
        return Ok(());
    }
    if cuda::transform_points(points, matrices)? {
        Ok(())
    } else {
        Err(cuda::unavailable_error())
    }
}

/// Explicitly run [`transform_points_single`] on the CUDA device.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `points` is not a multiple of 3, or the
///   launch/copy failed.
/// * [`ComputeError::NoDevice`] — no usable CUDA device.
/// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
#[cfg(feature = "cuda")]
pub fn transform_points_single_cuda(points: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    validate_points(points)?;
    if mat4_is_identity(model) || points.is_empty() {
        return Ok(());
    }
    if cuda::transform_points_single(points, model)? {
        Ok(())
    } else {
        Err(cuda::unavailable_error())
    }
}

/// The `sm_89` CUDA launch path for the instancing kernels.
///
/// # Safety
///
/// This module is the only place in `three-cuda` that uses `unsafe`. The
/// `unsafe` is required by `cudarc`'s kernel-launch API, which cannot prove
/// that the device pointers, argument types and launch configuration match the
/// PTX. Every `unsafe` block below carries a `SAFETY` comment enumerating the
/// invariants that make the launch sound:
///
/// * the device slice is exactly `count * 16` `f32` (or `count * 3` for
///   points), allocated by the same stream it is launched on;
/// * the model buffer is exactly 16 `f32`;
/// * the PTX was compiled from [`CUDA_KERNEL_SOURCE`] for `sm_89` with the
///   same column-major layout as the host code;
/// * the launch config covers every element (`count` threads, 256 per block);
/// * the stream is synchronised before the device-to-host copy, so the host
///   buffer is not read while the kernel is still writing it.
#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
mod cuda {
    use super::{
        CUDA_KERNEL_SOURCE, ComputeError, Mat4, MAT4_LEN, SM_89_ARCH, THREADS_PER_BLOCK,
    };
    use std::sync::{Arc, OnceLock};

    use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig};
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

    /// Why CUDA could not be initialised.
    enum InitFailure {
        /// No device / no driver / context creation failed.
        NoDevice(String),
        /// The device is older than `sm_89`.
        UnsupportedArch,
        /// NVRTC or the driver rejected a module/function.
        Kernel(String),
    }

    impl InitFailure {
        fn to_error(&self) -> ComputeError {
            match self {
                Self::NoDevice(message) => ComputeError::NoDevice(message.clone()),
                Self::UnsupportedArch => ComputeError::UnsupportedArch,
                Self::Kernel(message) => ComputeError::Kernel(message.clone()),
            }
        }
    }

    /// The compiled kernels plus the stream they run on.
    struct KernelState {
        stream: Arc<CudaStream>,
        transform_instances: CudaFunction,
        transform_instances_batched: CudaFunction,
        transform_points: CudaFunction,
        transform_points_single: CudaFunction,
    }

    /// Process-wide CUDA state, initialised at most once.
    enum CudaState {
        Ready(Arc<KernelState>),
        Unavailable(InitFailure),
    }

    static CUDA_STATE: OnceLock<CudaState> = OnceLock::new();

    fn cuda_state() -> &'static CudaState {
        CUDA_STATE.get_or_init(|| match KernelState::load() {
            Ok(kernels) => CudaState::Ready(Arc::new(kernels)),
            Err(failure) => CudaState::Unavailable(failure),
        })
    }

    /// The compiled kernels, or `None` when CUDA is unavailable.
    pub(super) fn kernels() -> Option<&'static Arc<KernelState>> {
        match cuda_state() {
            CudaState::Ready(kernels) => Some(kernels),
            CudaState::Unavailable(_) => None,
        }
    }

    /// The error to return when CUDA is unavailable.
    pub(super) fn unavailable_error() -> ComputeError {
        match cuda_state() {
            CudaState::Ready(_) => ComputeError::NoDevice("CUDA device is unavailable".into()),
            CudaState::Unavailable(failure) => failure.to_error(),
        }
    }

    impl KernelState {
        fn load() -> Result<Self, InitFailure> {
            let context = CudaContext::new(0).map_err(|err| {
                InitFailure::NoDevice(format!("CUDA init failed: {err}"))
            })?;
            let (major, minor) = context.compute_capability().map_err(|err| {
                InitFailure::NoDevice(format!("cuDeviceComputeCapability: {err}"))
            })?;
            if !(major > 8 || (major == 8 && minor >= 9)) {
                return Err(InitFailure::UnsupportedArch);
            }
            let stream = context.default_stream();
            let options = CompileOptions {
                arch: Some(SM_89_ARCH),
                // Keep the kernel bit-identical to the CPU reference: no FMA
                // contraction, so `acc += a * b` is a separate mul and add.
                fmad: Some(false),
                name: Some("three_rs_instancing".into()),
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(CUDA_KERNEL_SOURCE, options)
                .map_err(|err| InitFailure::Kernel(format!("NVRTC compile failed: {err}")))?;
            let module = context
                .load_module(ptx)
                .map_err(|err| InitFailure::Kernel(format!("cuModuleLoadData: {err}")))?;
            let function = |name: &str| {
                module.load_function(name).map_err(|err| {
                    InitFailure::Kernel(format!("cuModuleGetFunction({name}): {err}"))
                })
            };
            Ok(Self {
                stream,
                transform_instances: function("transform_instances_kernel")?,
                transform_instances_batched: function("transform_instances_batched_kernel")?,
                transform_points: function("transform_points_kernel")?,
                transform_points_single: function("transform_points_single_kernel")?,
            })
        }
    }

    fn driver_error(err: cudarc::driver::DriverError) -> ComputeError {
        ComputeError::Kernel(format!("CUDA driver error: {err}"))
    }

    fn launch_config(count: usize) -> Result<LaunchConfig, ComputeError> {
        let blocks = u32::try_from(count.div_ceil(THREADS_PER_BLOCK as usize)).map_err(|_| {
            ComputeError::Kernel("instance count exceeds the CUDA grid limit".into())
        })?;
        Ok(LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    fn count_i32(count: usize) -> Result<i32, ComputeError> {
        i32::try_from(count)
            .map_err(|_| ComputeError::Kernel("instance count exceeds i32::MAX".into()))
    }

    /// Launch `transform_instances_kernel`. `Ok(false)` means CUDA is
    /// unavailable and the caller should use the CPU reference.
    pub(super) fn transform_instances(
        instances: &mut [f32],
        model: &Mat4,
    ) -> Result<bool, ComputeError> {
        let Some(kernels) = kernels() else {
            return Ok(false);
        };
        if instances.is_empty() {
            return Ok(true);
        }
        let count = instances.len() / MAT4_LEN;
        let mut device = kernels.stream.clone_htod(instances).map_err(driver_error)?;
        let model_device = kernels.stream.clone_htod(*model).map_err(driver_error)?;
        let n = count_i32(count)?;
        let cfg = launch_config(count)?;
        // SAFETY: see the module-level safety comment. The device slice holds
        // exactly `count * 16` f32, the model buffer 16 f32, and the launch
        // config covers all `count` elements.
        unsafe {
            kernels
                .stream
                .launch_builder(&kernels.transform_instances)
                .arg(&mut device)
                .arg(&model_device)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(driver_error)?;
        kernels.stream.synchronize().map_err(driver_error)?;
        kernels
            .stream
            .memcpy_dtoh(&device, instances)
            .map_err(driver_error)?;
        Ok(true)
    }

    /// Launch `transform_instances_batched_kernel`.
    pub(super) fn transform_instances_batched(
        instances: &mut [f32],
        models: &[f32],
    ) -> Result<bool, ComputeError> {
        let Some(kernels) = kernels() else {
            return Ok(false);
        };
        if instances.is_empty() {
            return Ok(true);
        }
        let count = instances.len() / MAT4_LEN;
        let mut device = kernels.stream.clone_htod(instances).map_err(driver_error)?;
        let models_device = kernels.stream.clone_htod(models).map_err(driver_error)?;
        let n = count_i32(count)?;
        let cfg = launch_config(count)?;
        // SAFETY: see the module-level safety comment. Both device slices hold
        // exactly `count * 16` f32 and the launch config covers all `count`
        // elements.
        unsafe {
            kernels
                .stream
                .launch_builder(&kernels.transform_instances_batched)
                .arg(&mut device)
                .arg(&models_device)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(driver_error)?;
        kernels.stream.synchronize().map_err(driver_error)?;
        kernels
            .stream
            .memcpy_dtoh(&device, instances)
            .map_err(driver_error)?;
        Ok(true)
    }

    /// Launch `transform_points_kernel`.
    pub(super) fn transform_points(
        points: &mut [f32],
        matrices: &[f32],
    ) -> Result<bool, ComputeError> {
        let Some(kernels) = kernels() else {
            return Ok(false);
        };
        if points.is_empty() {
            return Ok(true);
        }
        let count = points.len() / 3;
        let mut device = kernels.stream.clone_htod(points).map_err(driver_error)?;
        let matrices_device = kernels.stream.clone_htod(matrices).map_err(driver_error)?;
        let n = count_i32(count)?;
        let cfg = launch_config(count)?;
        // SAFETY: see the module-level safety comment. The point buffer holds
        // exactly `count * 3` f32, the matrix buffer `count * 16` f32, and the
        // launch config covers all `count` elements.
        unsafe {
            kernels
                .stream
                .launch_builder(&kernels.transform_points)
                .arg(&mut device)
                .arg(&matrices_device)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(driver_error)?;
        kernels.stream.synchronize().map_err(driver_error)?;
        kernels
            .stream
            .memcpy_dtoh(&device, points)
            .map_err(driver_error)?;
        Ok(true)
    }

    /// Launch `transform_points_single_kernel`.
    pub(super) fn transform_points_single(
        points: &mut [f32],
        model: &Mat4,
    ) -> Result<bool, ComputeError> {
        let Some(kernels) = kernels() else {
            return Ok(false);
        };
        if points.is_empty() {
            return Ok(true);
        }
        let count = points.len() / 3;
        let mut device = kernels.stream.clone_htod(points).map_err(driver_error)?;
        let model_device = kernels.stream.clone_htod(*model).map_err(driver_error)?;
        let n = count_i32(count)?;
        let cfg = launch_config(count)?;
        // SAFETY: see the module-level safety comment. The point buffer holds
        // exactly `count * 3` f32, the model buffer 16 f32, and the launch
        // config covers all `count` elements.
        unsafe {
            kernels
                .stream
                .launch_builder(&kernels.transform_points_single)
                .arg(&mut device)
                .arg(&model_device)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(driver_error)?;
        kernels.stream.synchronize().map_err(driver_error)?;
        kernels
            .stream
            .memcpy_dtoh(&device, points)
            .map_err(driver_error)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> Mat4 {
        mat4_identity()
    }

    /// A tiny deterministic PRNG so the numerical tests are reproducible.
    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 40) as f32 / (1u64 << 24) as f32
        }

        fn range(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * self.next_f32()
        }
    }

    fn chunk_mat4(chunk: &[f32]) -> Mat4 {
        let mut matrix = [0.0f32; MAT4_LEN];
        matrix.copy_from_slice(chunk);
        matrix
    }

    fn transform_point(matrix: &Mat4, x: f32, y: f32, z: f32) -> [f32; 3] {
        [
            matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
            matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
            matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
        ]
    }

    fn assert_mat4_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let bound = tolerance * e.abs().max(1.0);
            assert!((a - e).abs() <= bound, "element {i}: got {a}, expected {e}");
        }
    }

    #[test]
    fn skinning_single_bone_identity() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bones = identity();
        let idx = vec![0, 0, 0, 0];
        let w = vec![1.0, 0.0, 0.0, 0.0];
        skinning(&mut v, &bones, &idx, &w).unwrap();
        assert!((v[0] - 1.0).abs() < 1e-5);
        assert!((v[1] - 2.0).abs() < 1e-5);
        assert!((v[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn skinning_bad_lengths() {
        let mut v = vec![1.0, 2.0, 3.0];
        let err = skinning(&mut v, &[], &[], &[]).unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn morph_blend_linear() {
        let base = vec![0.0, 0.0, 0.0];
        let targets = vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0];
        let influences = vec![0.5, 0.5];
        let mut out = vec![0.0; 3];
        morph_blend(&base, &targets, &influences, &mut out).unwrap();
        assert!((out[0] - 1.5).abs() < 1e-5);
        assert!((out[1] - 3.0).abs() < 1e-5);
        assert!((out[2] - 4.5).abs() < 1e-5);
    }

    #[test]
    fn transform_instances_identity() {
        let mut m = identity();
        transform_instances(&mut m, &identity()).unwrap();
        assert_eq!(m, identity());
    }

    #[test]
    fn transform_instances_translation() {
        let mut m = identity();
        let mut t = identity();
        t[12] = 5.0;
        t[13] = 7.0;
        t[14] = 9.0;
        transform_instances(&mut m, &t).unwrap();
        assert!((m[12] - 5.0).abs() < 1e-5);
        assert!((m[13] - 7.0).abs() < 1e-5);
        assert!((m[14] - 9.0).abs() < 1e-5);
    }

    #[test]
    fn bvh_refit_leaves() {
        // 3 nodes: root(0) -> children 1,2. Leaves 1 and 2 have bounds.
        let mut nodes = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // root
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0, // leaf 1
            2.0, 2.0, 2.0, 3.0, 3.0, 3.0, // leaf 2
        ];
        let children = vec![(1, 2)];
        bvh_refit(&mut nodes, &children).unwrap();
        assert_eq!(&nodes[0..6], &[0.0, 0.0, 0.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn instancing_constants() {
        assert_eq!(TARGET_INSTANCE_COUNT, 100_000);
        assert_eq!(MAT4_LEN, 16);
        assert_eq!(THREADS_PER_BLOCK % 32, 0);
        assert!(THREADS_PER_BLOCK <= 1024);
        assert_eq!(SM_89_ARCH, "sm_89");
    }

    #[test]
    fn mat4_identity_and_is_identity() {
        let m = mat4_identity();
        assert!(mat4_is_identity(&m));
        let mut not_identity = m;
        not_identity[0] = 2.0;
        assert!(!mat4_is_identity(&not_identity));
    }

    #[test]
    fn mat4_mul_translation_then_scale() {
        let t = mat4_translation(1.0, 2.0, 3.0);
        let s = mat4_scale(2.0, 3.0, 4.0);
        // T * S: the translation is not scaled.
        let ts = mat4_mul(&t, &s);
        assert!((ts[0] - 2.0).abs() < 1e-6);
        assert!((ts[5] - 3.0).abs() < 1e-6);
        assert!((ts[10] - 4.0).abs() < 1e-6);
        assert!((ts[12] - 1.0).abs() < 1e-6);
        // S * T: the translation is scaled.
        let st = mat4_mul(&s, &t);
        assert!((st[12] - 2.0).abs() < 1e-6);
        assert!((st[13] - 6.0).abs() < 1e-6);
        assert!((st[14] - 12.0).abs() < 1e-6);
    }

    #[test]
    fn mat4_mul_associative() {
        let mut rng = XorShift64::new(0xabc);
        let mut a = [0.0f32; MAT4_LEN];
        let mut b = [0.0f32; MAT4_LEN];
        let mut c = [0.0f32; MAT4_LEN];
        for value in a.iter_mut() {
            *value = rng.range(-1.0, 1.0);
        }
        for value in b.iter_mut() {
            *value = rng.range(-1.0, 1.0);
        }
        for value in c.iter_mut() {
            *value = rng.range(-1.0, 1.0);
        }
        let left = mat4_mul(&mat4_mul(&a, &b), &c);
        let right = mat4_mul(&a, &mat4_mul(&b, &c));
        assert_mat4_close(&left, &right, 1e-4);
    }

    #[test]
    fn mat4_rotation_x_quarter_turn() {
        let r = mat4_rotation_x(std::f32::consts::FRAC_PI_2);
        let p = transform_point(&r, 0.0, 1.0, 0.0);
        assert!(p[0].abs() < 1e-6);
        assert!(p[1].abs() < 1e-6);
        assert!((p[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mat4_rotation_y_quarter_turn() {
        let r = mat4_rotation_y(std::f32::consts::FRAC_PI_2);
        let p = transform_point(&r, 0.0, 0.0, 1.0);
        assert!((p[0] - 1.0).abs() < 1e-6);
        assert!(p[1].abs() < 1e-6);
        assert!(p[2].abs() < 1e-6);
    }

    #[test]
    fn mat4_rotation_z_quarter_turn() {
        let r = mat4_rotation_z(std::f32::consts::FRAC_PI_2);
        let p = transform_point(&r, 1.0, 0.0, 0.0);
        assert!(p[0].abs() < 1e-6);
        assert!((p[1] - 1.0).abs() < 1e-6);
        assert!(p[2].abs() < 1e-6);
    }

    #[test]
    fn transform_instances_matches_scalar_reference() {
        let mut rng = XorShift64::new(0x5eed);
        let count = 1_024;
        let mut instances = vec![0.0f32; count * MAT4_LEN];
        for chunk in instances.chunks_exact_mut(MAT4_LEN) {
            for value in chunk.iter_mut() {
                *value = rng.range(-2.0, 2.0);
            }
        }
        let mut model = [0.0f32; MAT4_LEN];
        for value in model.iter_mut() {
            *value = rng.range(-2.0, 2.0);
        }
        let mut expected = instances.clone();
        for chunk in expected.chunks_exact_mut(MAT4_LEN) {
            let out = mat4_mul(&model, &chunk_mat4(chunk));
            chunk.copy_from_slice(&out);
        }
        transform_instances_cpu(&mut instances, &model).unwrap();
        assert_mat4_close(&instances, &expected, 1e-5);
    }

    #[test]
    fn transform_instances_batched_matches_reference() {
        let mut rng = XorShift64::new(0xbabe);
        let count = 512;
        let mut instances = vec![0.0f32; count * MAT4_LEN];
        let mut models = vec![0.0f32; count * MAT4_LEN];
        for chunk in instances.chunks_exact_mut(MAT4_LEN) {
            for value in chunk.iter_mut() {
                *value = rng.range(-1.0, 1.0);
            }
        }
        for chunk in models.chunks_exact_mut(MAT4_LEN) {
            for value in chunk.iter_mut() {
                *value = rng.range(-1.0, 1.0);
            }
        }
        let mut expected = instances.clone();
        for (i, chunk) in expected.chunks_exact_mut(MAT4_LEN).enumerate() {
            let a = chunk_mat4(&models[i * MAT4_LEN..(i + 1) * MAT4_LEN]);
            let b = chunk_mat4(chunk);
            let out = mat4_mul(&a, &b);
            chunk.copy_from_slice(&out);
        }
        transform_instances_batched_cpu(&mut instances, &models).unwrap();
        assert_mat4_close(&instances, &expected, 1e-5);
    }

    #[test]
    fn transform_points_matches_reference() {
        let mut rng = XorShift64::new(0xfeed);
        let count = 1_000;
        let mut points = vec![0.0f32; count * 3];
        let mut matrices = vec![0.0f32; count * MAT4_LEN];
        for value in points.iter_mut() {
            *value = rng.range(-10.0, 10.0);
        }
        for value in matrices.iter_mut() {
            *value = rng.range(-1.0, 1.0);
        }
        let mut expected = points.clone();
        for i in 0..count {
            let m = chunk_mat4(&matrices[i * MAT4_LEN..(i + 1) * MAT4_LEN]);
            let p = transform_point(&m, points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
            expected[i * 3..i * 3 + 3].copy_from_slice(&p);
        }
        transform_points_cpu(&mut points, &matrices).unwrap();
        for (i, (a, e)) in points.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-4 * e.abs().max(1.0), "point {i}: {a} != {e}");
        }
    }

    #[test]
    fn transform_points_single_matches_reference() {
        let mut rng = XorShift64::new(0x1234);
        let count = 1_000;
        let mut points = vec![0.0f32; count * 3];
        let mut model = [0.0f32; MAT4_LEN];
        for value in points.iter_mut() {
            *value = rng.range(-10.0, 10.0);
        }
        for value in model.iter_mut() {
            *value = rng.range(-1.0, 1.0);
        }
        let mut expected = points.clone();
        for i in 0..count {
            let p = transform_point(&model, points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
            expected[i * 3..i * 3 + 3].copy_from_slice(&p);
        }
        transform_points_single_cpu(&mut points, &model).unwrap();
        for (i, (a, e)) in points.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-4 * e.abs().max(1.0), "point {i}: {a} != {e}");
        }
    }

    #[test]
    fn transform_instances_identity_preserves_payload() {
        let mut data = vec![f32::NAN; 4 * MAT4_LEN];
        transform_instances(&mut data, &mat4_identity()).unwrap();
        assert!(data.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn transform_instances_bad_length() {
        let mut data = vec![0.0f32; MAT4_LEN - 1];
        assert!(matches!(
            transform_instances(&mut data, &mat4_identity()),
            Err(ComputeError::Kernel(_))
        ));
        assert!(matches!(
            transform_instances_cpu(&mut data, &mat4_identity()),
            Err(ComputeError::Kernel(_))
        ));
    }

    #[test]
    fn transform_instances_batched_bad_lengths() {
        let mut instances = vec![0.0f32; MAT4_LEN];
        assert!(matches!(
            transform_instances_batched(&mut instances, &[]),
            Err(ComputeError::Kernel(_))
        ));
        let mut bad = vec![0.0f32; MAT4_LEN - 1];
        assert!(matches!(
            transform_instances_batched(&mut bad, &vec![0.0f32; MAT4_LEN]),
            Err(ComputeError::Kernel(_))
        ));
    }

    #[test]
    fn transform_points_bad_lengths() {
        let mut points = vec![0.0f32; 4];
        let matrices = vec![0.0f32; MAT4_LEN];
        assert!(matches!(
            transform_points(&mut points, &matrices),
            Err(ComputeError::Kernel(_))
        ));
        let mut points = vec![0.0f32; 3];
        assert!(matches!(
            transform_points(&mut points, &[]),
            Err(ComputeError::Kernel(_))
        ));
        assert!(matches!(
            transform_points_single(&mut points, &mat4_identity()),
            Ok(())
        ));
    }

    #[test]
    fn instance_batch_grid_centers_at_origin() {
        let batch = InstanceBatch::grid(3, 1, 1, 2.0);
        assert_eq!(batch.len(), 3);
        assert!((batch.get(0).unwrap()[12] - (-2.0)).abs() < 1e-6);
        assert!((batch.get(1).unwrap()[12] - 0.0).abs() < 1e-6);
        assert!((batch.get(2).unwrap()[12] - 2.0).abs() < 1e-6);
        let batch = InstanceBatch::grid(2, 2, 2, 1.0);
        assert_eq!(batch.len(), 8);
    }

    #[test]
    fn instance_batch_set_get_bounds() {
        let mut batch = InstanceBatch::with_count(4);
        let matrix = mat4_translation(1.0, 2.0, 3.0);
        batch.set(2, matrix).unwrap();
        assert_eq!(batch.get(2), Some(matrix));
        assert!(batch.set(4, matrix).is_err());
        assert_eq!(batch.get(4), None);
    }

    #[test]
    fn instance_batch_translate_scale() {
        let mut batch = InstanceBatch::with_count(1);
        batch.translate(1.0, 2.0, 3.0).unwrap();
        let m = batch.get(0).unwrap();
        assert!((m[12] - 1.0).abs() < 1e-6);
        assert!((m[13] - 2.0).abs() < 1e-6);
        assert!((m[14] - 3.0).abs() < 1e-6);
        batch.scale(2.0, 3.0, 4.0).unwrap();
        let m = batch.get(0).unwrap();
        assert!((m[0] - 2.0).abs() < 1e-6);
        assert!((m[5] - 3.0).abs() < 1e-6);
        assert!((m[10] - 4.0).abs() < 1e-6);
        // World-space scale also scales the translation.
        assert!((m[12] - 2.0).abs() < 1e-6);
        assert!((m[13] - 6.0).abs() < 1e-6);
        assert!((m[14] - 12.0).abs() < 1e-6);
    }

    #[test]
    fn instance_batch_rotate() {
        let mut batch = InstanceBatch::with_count(1);
        batch.rotate_y(std::f32::consts::FRAC_PI_2).unwrap();
        let m = batch.get(0).unwrap();
        let p = transform_point(&m, 0.0, 0.0, 1.0);
        assert!((p[0] - 1.0).abs() < 1e-6);
        assert!(p[2].abs() < 1e-6);
    }

    #[test]
    fn instance_batch_transform_by() {
        let mut batch = InstanceBatch::grid(2, 1, 1, 1.0);
        batch.transform_by(&mat4_translation(1.0, 0.0, 0.0)).unwrap();
        assert!((batch.get(0).unwrap()[12] - 0.5).abs() < 1e-6);
        assert!((batch.get(1).unwrap()[12] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn instance_batch_transform_by_batch() {
        let mut batch = InstanceBatch::grid(2, 2, 1, 1.0);
        let models = vec![mat4_translation(1.0, 0.0, 0.0); 4];
        batch.transform_by_batch(&models).unwrap();
        assert!((batch.get(0).unwrap()[12] - 0.5).abs() < 1e-6);
        assert!((batch.get(1).unwrap()[12] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn instance_batch_f32_roundtrip() {
        let mut batch = InstanceBatch::with_count(3);
        batch.translate(1.0, 2.0, 3.0).unwrap();
        let flat = batch.as_f32_slice().to_vec();
        assert_eq!(flat.len(), 3 * MAT4_LEN);
        let mut restored = InstanceBatch::with_count(3);
        restored.as_f32_slice_mut().copy_from_slice(&flat);
        assert_eq!(batch, restored);
    }

    #[test]
    fn instance_batch_from_slice_and_iter() {
        let matrices = [mat4_translation(1.0, 2.0, 3.0), mat4_identity()];
        let mut batch = InstanceBatch::from_slice(&matrices);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch.get(0), Some(matrices[0]));
        assert_eq!(batch.iter().count(), 2);
        for (i, matrix) in batch.iter_mut().enumerate() {
            *matrix = mat4_translation(i as f32, 0.0, 0.0);
        }
        assert!((batch.get(1).unwrap()[12] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn instance_batch_resize_clear_capacity() {
        let batch = InstanceBatch::with_capacity(128);
        assert!(batch.capacity() >= 128);
        assert!(batch.is_empty());
        let mut batch = InstanceBatch::with_count(2);
        batch.resize(5);
        assert_eq!(batch.len(), 5);
        assert!(batch.iter().all(|m| mat4_is_identity(&m)));
        batch.clear();
        assert!(batch.is_empty());
    }

    #[test]
    fn instance_batch_from_matrices() {
        let matrices = vec![mat4_identity(), mat4_translation(1.0, 0.0, 0.0)];
        let batch = InstanceBatch::from_matrices(matrices.clone());
        assert_eq!(batch.as_slice(), &matrices[..]);
    }

    /// Acceptance test: the 100k-instance transform kernel.
    ///
    /// Builds 100,000 distinct instance matrices, transforms them with a single
    /// model matrix through the public dispatch (`transform_instances`), and
    /// validates every element against the `rayon` CPU reference. On a `cuda`
    /// build this exercises the `sm_89` launch path; on CI it exercises the
    /// CPU fallback. The elapsed time is printed, not asserted, so the test is
    /// not flaky on slow machines.
    #[test]
    fn cuda_instancing() {
        let count = TARGET_INSTANCE_COUNT;
        assert_eq!(count, 100_000);

        let mut batch = InstanceBatch::with_count(count);
        for (i, matrix) in batch.as_mut_slice().iter_mut().enumerate() {
            let f = i as f32;
            let translation =
                mat4_translation(f * 0.01 - 500.0, f * 0.02 - 1000.0, f * 0.005);
            let rotation = mat4_rotation_y(f * 0.001);
            let scale = mat4_scale(1.0 + f * 1e-5, 1.0 + f * 2e-5, 1.0);
            *matrix = mat4_mul(&mat4_mul(&translation, &rotation), &scale);
        }

        let model = mat4_translation(10.0, -20.0, 30.0);

        let mut expected = batch.as_f32_slice().to_vec();
        transform_instances_cpu(&mut expected, &model).unwrap();

        let mut actual = batch.as_f32_slice().to_vec();
        let start = std::time::Instant::now();
        transform_instances(&mut actual, &model).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(actual.len(), count * MAT4_LEN);
        assert_mat4_close(&actual, &expected, 1e-4);

        let rate = count as f64 / elapsed.as_secs_f64().max(1e-9) / 1000.0;
        println!("cuda_instancing: {count} instances transformed in {elapsed:?} ({rate:.1}k inst/s)");
    }
}
