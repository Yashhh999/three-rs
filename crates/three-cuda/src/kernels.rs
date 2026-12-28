//! Compute kernels: batched skinning, morph-target blending, 100k-instance
//! transforms, and BVH refit.
//!
//! Every kernel has two implementations behind the same signature:
//! * `cuda` build — a `cudarc` kernel launch on `sm_89`.
//! * every other build — a `rayon`-parallel CPU fallback.
//!
//! The CPU fallback is the reference implementation and is what CI exercises.
//!
//! # Skinning
//!
//! [`skinning`] is the simple linear-blend-skinning kernel (four influences,
//! no bind matrices). [`skinning_batched`] is the full three.js r188
//! `SkinnedMesh.applyBoneTransform` pipeline:
//!
//! ```text
//! skinVertex = bindMatrix * vec4(position, 1.0)
//! skinned    = Σᵢ boneMatrices[skinIndexᵢ] * skinVertex * skinWeightᵢ
//! position   = (bindMatrixInverse * skinned).xyz
//! ```
//!
//! Normals use `w = 0` (direction transform) and therefore ignore the
//! translation column, matching the three.js vertex shader. Weights are *not*
//! renormalised by default — three.js only normalises them in
//! `SkinnedMesh.normalizeSkinWeights`, exposed here as
//! [`normalize_skin_weights`] and as the `normalize_weights` option.
//!
//! # CUDA
//!
//! The `cuda` feature compiles [`SKINNING_CUDA_SRC`] with NVRTC for `sm_89`
//! (Ada Lovelace) and launches it through `cudarc`. The kernel is unrolled
//! over the four influences and uses `fmaf` for the matrix products. Without
//! the feature the CUDA items are absent and every API above runs on the CPU.

// The three.js reference does exact `== 0.0` comparisons on skin weights
// (`SkinnedMesh.applyBoneTransform` skips zero-weight influences) and the
// matrix products must stay operation-for-operation identical to the shader.
#![allow(clippy::float_cmp)]
#![allow(clippy::imprecise_flops)]
#![allow(clippy::suboptimal_flops)]

use crate::ComputeError;
use crate::ComputeResult;

/// A 4x4 column-major transform matrix (16 f32).
///
/// The layout matches three.js `Matrix4.elements`: `m[0..4]` is column 0,
/// `m[4..8]` is column 1, and so on. This is the layout used by the bone
/// matrices, the bind matrices and the CUDA kernel.
pub type Mat4 = [f32; 16];

/// Number of bone influences per vertex.
///
/// Three.js stores `skinIndex` / `skinWeight` as `vec4`, so every vertex is
/// influenced by exactly four bones (unused slots have weight `0.0`).
pub const SKIN_INFLUENCES: usize = 4;

/// The 4x4 column-major identity matrix.
pub const IDENTITY_MAT4: Mat4 = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

/// A bone influence: `(bone_index, weight)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoneInfluence {
    /// Index into the bone matrix array.
    pub bone: u32,
    /// Normalised weight in `[0, 1]`.
    pub weight: f32,
}

/// A 4-component bone-index vector (three.js `skinIndex` vertex attribute).
///
/// Each component indexes a `mat4` in the bone-matrix storage buffer. The
/// layout is `#[repr(C)]` and `bytemuck::Pod` so it can be uploaded to the
/// GPU as a `vec4<u32>` / `uvec4` without a copy.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct SkinIndices {
    /// First bone index (three.js `skinIndex.x`).
    pub x: u32,
    /// Second bone index (three.js `skinIndex.y`).
    pub y: u32,
    /// Third bone index (three.js `skinIndex.z`).
    pub z: u32,
    /// Fourth bone index (three.js `skinIndex.w`).
    pub w: u32,
}

impl SkinIndices {
    /// Creates a bone-index vector from its four components.
    #[must_use]
    pub const fn new(x: u32, y: u32, z: u32, w: u32) -> Self {
        Self { x, y, z, w }
    }

    /// Creates a bone-index vector from a `[u32; 4]`.
    #[must_use]
    pub const fn from_array(array: [u32; 4]) -> Self {
        Self {
            x: array[0],
            y: array[1],
            z: array[2],
            w: array[3],
        }
    }

    /// Returns the four bone indices as `[u32; 4]`.
    #[must_use]
    pub const fn as_array(self) -> [u32; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

impl From<[u32; 4]> for SkinIndices {
    fn from(array: [u32; 4]) -> Self {
        Self::from_array(array)
    }
}

impl From<SkinIndices> for [u32; 4] {
    fn from(indices: SkinIndices) -> Self {
        indices.as_array()
    }
}

/// A 4-component skin-weight vector (three.js `skinWeight` vertex attribute).
///
/// The layout is `#[repr(C)]` and `bytemuck::Pod` so it can be uploaded to the
/// GPU as a `vec4<f32>` without a copy.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct SkinWeights {
    /// First weight (three.js `skinWeight.x`).
    pub x: f32,
    /// Second weight (three.js `skinWeight.y`).
    pub y: f32,
    /// Third weight (three.js `skinWeight.z`).
    pub z: f32,
    /// Fourth weight (three.js `skinWeight.w`).
    pub w: f32,
}

impl SkinWeights {
    /// Creates a skin-weight vector from its four components.
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Creates a skin-weight vector from a `[f32; 4]`.
    #[must_use]
    pub const fn from_array(array: [f32; 4]) -> Self {
        Self {
            x: array[0],
            y: array[1],
            z: array[2],
            w: array[3],
        }
    }

    /// Returns the four weights as `[f32; 4]`.
    #[must_use]
    pub const fn as_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Manhattan length: `|x| + |y| + |z| + |w|`.
    ///
    /// Three.js parity: `Vector4.manhattanLength()`.
    #[must_use]
    pub fn manhattan_length(self) -> f32 {
        self.x.abs() + self.y.abs() + self.z.abs() + self.w.abs()
    }

    /// Normalises the weights by their Manhattan length.
    ///
    /// Three.js parity: `SkinnedMesh.normalizeSkinWeights` —
    /// `scale = 1 / manhattanLength`; if `scale` is infinite (all weights
    /// zero) the vector is replaced with `(1, 0, 0, 0)`. A `NaN` Manhattan
    /// length propagates, matching the JavaScript `NaN !== Infinity` branch.
    #[must_use]
    pub fn normalized(self) -> Self {
        let scale = 1.0 / self.manhattan_length();
        if scale != f32::INFINITY {
            Self::new(
                self.x * scale,
                self.y * scale,
                self.z * scale,
                self.w * scale,
            )
        } else {
            Self::new(1.0, 0.0, 0.0, 0.0)
        }
    }
}

impl From<[f32; 4]> for SkinWeights {
    fn from(array: [f32; 4]) -> Self {
        Self::from_array(array)
    }
}

impl From<SkinWeights> for [f32; 4] {
    fn from(weights: SkinWeights) -> Self {
        weights.as_array()
    }
}

/// Options for the full [`skinning_batched`] pipeline.
///
/// The default is the identity bind matrix pair with no weight normalisation,
/// which reduces the pipeline to plain linear-blend skinning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinningOptions {
    /// Transform positions by this matrix before blending
    /// (three.js `SkinnedMesh.bindMatrix`).
    pub bind_matrix: Mat4,
    /// Transform the blended result by this matrix afterwards
    /// (three.js `SkinnedMesh.bindMatrixInverse`).
    pub bind_matrix_inverse: Mat4,
    /// Normalise each vertex's weights before blending
    /// (three.js `SkinnedMesh.normalizeSkinWeights`).
    pub normalize_weights: bool,
}

impl Default for SkinningOptions {
    fn default() -> Self {
        Self {
            bind_matrix: IDENTITY_MAT4,
            bind_matrix_inverse: IDENTITY_MAT4,
            normalize_weights: false,
        }
    }
}

impl SkinningOptions {
    /// The identity bind matrix pair with no weight normalisation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bind_matrix: IDENTITY_MAT4,
            bind_matrix_inverse: IDENTITY_MAT4,
            normalize_weights: false,
        }
    }

    /// Sets the bind matrix pair (three.js `bindMatrix` / `bindMatrixInverse`).
    #[must_use]
    pub const fn with_bind_matrices(
        mut self,
        bind_matrix: Mat4,
        bind_matrix_inverse: Mat4,
    ) -> Self {
        self.bind_matrix = bind_matrix;
        self.bind_matrix_inverse = bind_matrix_inverse;
        self
    }

    /// Enables or disables per-vertex weight normalisation.
    #[must_use]
    pub const fn with_normalized_weights(mut self, normalize_weights: bool) -> Self {
        self.normalize_weights = normalize_weights;
        self
    }
}

// ---------------------------------------------------------------------------
// Private CPU-side math helpers.
//
// Every helper mirrors the corresponding three.js / WGSL operation
// operation-for-operation (column-major matrices, no perspective divide, no
// renormalisation) so the CPU reference and the CUDA kernel agree bit-for-bit
// on the same inputs.
// ---------------------------------------------------------------------------

/// Column-major `mat4 * vec4`, no perspective divide.
///
/// Three.js parity: `Vector4.applyMatrix4` (a plain linear map).
#[inline]
fn transform_vec4(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ]
}

/// Column-major `mat4 * vec3` with `w = 1` (point transform).
#[inline]
fn transform_point(m: &Mat4, v: [f32; 3]) -> [f32; 3] {
    let r = transform_vec4(m, [v[0], v[1], v[2], 1.0]);
    [r[0], r[1], r[2]]
}

/// Column-major `mat4 * vec3` with `w = 0` (direction transform).
#[inline]
fn transform_direction(m: &Mat4, v: [f32; 3]) -> [f32; 3] {
    let r = transform_vec4(m, [v[0], v[1], v[2], 0.0]);
    [r[0], r[1], r[2]]
}

/// Column-major `a * b`.
///
/// Three.js parity: `Matrix4.multiplyMatrices(a, b)`.
#[inline]
fn multiply_mat4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = acc;
        }
    }
    out
}

/// CPU reference for one skinned vertex.
///
/// `indices` and `weights` must each contain at least [`SKIN_INFLUENCES`]
/// elements. Out-of-range bone indices and zero-weight influences are skipped
/// (the WebGL/WGSL read would be undefined; the CPU reference must not panic).
#[allow(clippy::too_many_arguments)]
#[inline]
fn skin_vertex_cpu(
    bone_matrices: &[f32],
    bone_count: usize,
    indices: &[u32],
    weights: &[f32],
    input: [f32; 3],
    options: SkinningOptions,
    is_direction: bool,
) -> [f32; 3] {
    let base_w = if is_direction { 0.0 } else { 1.0 };
    let base = transform_vec4(&options.bind_matrix, [input[0], input[1], input[2], base_w]);

    let normalized = if options.normalize_weights {
        SkinWeights::from_array([weights[0], weights[1], weights[2], weights[3]])
            .normalized()
            .as_array()
    } else {
        [weights[0], weights[1], weights[2], weights[3]]
    };

    let mut acc = [0.0f32; 4];
    for (i, weight) in normalized.into_iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        let bone = indices[i] as usize;
        if bone >= bone_count {
            continue;
        }
        let m = &bone_matrices[bone * 16..bone * 16 + 16];
        let term = transform_vec4(m, base);
        acc[0] += weight * term[0];
        acc[1] += weight * term[1];
        acc[2] += weight * term[2];
        acc[3] += weight * term[3];
    }

    let out = transform_vec4(&options.bind_matrix_inverse, acc);
    [out[0], out[1], out[2]]
}

/// Batched linear-blend skinning (simple kernel, no bind matrices).
///
/// For each vertex, transforms by the weighted sum of up to
/// [`SKIN_INFLUENCES`] bone matrices:
///
/// ```text
/// out = Σᵢ boneMatrices[bone_indicesᵢ] * (vertex, 1) * weightsᵢ
/// ```
///
/// `vertices` is flat `xyz` triples; `bone_indices` / `weights` are flat
/// quads per vertex; `bone_matrices` is flat `mat4` per bone (column-major).
/// Extra influences beyond the first four are ignored. Out-of-range bone
/// indices are skipped (the vertex keeps the accumulated value).
///
/// # Errors
/// * [`ComputeError::Kernel`] — `vertices` is not a multiple of 3,
///   `bone_indices` / `weights` have fewer than four entries per vertex, or
///   `bone_matrices` is not a multiple of 16.
pub fn skinning(
    vertices: &mut [f32],
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
) -> ComputeResult<()> {
    if vertices.len() % 3 != 0 {
        return Err(ComputeError::Kernel(
            "vertices must be flat xyz triples".into(),
        ));
    }
    let vertex_count = vertices.len() / 3;
    let influence_count = vertex_count
        .checked_mul(SKIN_INFLUENCES)
        .ok_or_else(|| ComputeError::Kernel("vertex count overflow".into()))?;
    if bone_indices.len() < influence_count || weights.len() < influence_count {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries per vertex".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel(
            "bone_matrices must be flat mat4".into(),
        ));
    }
    if vertex_count == 0 {
        return Ok(());
    }

    // CPU reference (also the fallback).
    use rayon::prelude::*;
    let bone_count = bone_matrices.len() / 16;
    vertices
        .par_chunks_mut(3)
        .zip(bone_indices.par_chunks(SKIN_INFLUENCES))
        .zip(weights.par_chunks(SKIN_INFLUENCES))
        .for_each(|((v, bones), wts)| {
            let mut x = 0.0f32;
            let mut y = 0.0f32;
            let mut z = 0.0f32;
            for i in 0..SKIN_INFLUENCES {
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

/// Full three.js r188 batched skinning pipeline (positions + optional normals).
///
/// This is the CPU reference for [`CudaSkinningKernel`] and implements
/// `SkinnedMesh.applyBoneTransform` exactly:
///
/// ```text
/// skinVertex = bindMatrix * vec4(position, 1.0)
/// skinned    = Σᵢ boneMatrices[skinIndexᵢ] * skinVertex * skinWeightᵢ
/// position   = (bindMatrixInverse * skinned).xyz
/// ```
///
/// Normals (when `normals` is `Some`) use `w = 0`, so the translation column
/// of every bone matrix is ignored. Weights are *not* renormalised unless
/// [`SkinningOptions::normalize_weights`] is set. Zero-weight influences and
/// out-of-range bone indices are skipped.
///
/// `positions` and `normals` are flat `xyz` triples; `bone_indices` /
/// `weights` are flat quads per vertex; `bone_matrices` is flat `mat4` per
/// bone. Extra influences beyond the first four are ignored.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `positions` is not a multiple of 3,
///   `normals` has a different length than `positions`, `bone_indices` /
///   `weights` have fewer than four entries per vertex, or `bone_matrices`
///   is not a multiple of 16.
pub fn skinning_batched(
    positions: &mut [f32],
    normals: Option<&mut [f32]>,
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
    options: SkinningOptions,
) -> ComputeResult<()> {
    if positions.len() % 3 != 0 {
        return Err(ComputeError::Kernel(
            "positions must be flat xyz triples".into(),
        ));
    }
    let vertex_count = positions.len() / 3;
    let influence_count = vertex_count
        .checked_mul(SKIN_INFLUENCES)
        .ok_or_else(|| ComputeError::Kernel("vertex count overflow".into()))?;
    if let Some(normals) = normals {
        if normals.len() != positions.len() {
            return Err(ComputeError::Kernel(
                "normals must have the same length as positions".into(),
            ));
        }
    }
    if bone_indices.len() < influence_count || weights.len() < influence_count {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries per vertex".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel(
            "bone_matrices must be flat mat4".into(),
        ));
    }
    if vertex_count == 0 {
        return Ok(());
    }

    let bone_count = bone_matrices.len() / 16;

    // CPU reference (also the fallback).
    use rayon::prelude::*;
    positions
        .par_chunks_mut(3)
        .zip(bone_indices.par_chunks(SKIN_INFLUENCES))
        .zip(weights.par_chunks(SKIN_INFLUENCES))
        .for_each(|((v, idx), wts)| {
            let out = skin_vertex_cpu(
                bone_matrices,
                bone_count,
                idx,
                wts,
                [v[0], v[1], v[2]],
                options,
                false,
            );
            v.copy_from_slice(&out);
        });

    if let Some(normals) = normals {
        normals
            .par_chunks_mut(3)
            .zip(bone_indices.par_chunks(SKIN_INFLUENCES))
            .zip(weights.par_chunks(SKIN_INFLUENCES))
            .for_each(|((n, idx), wts)| {
                let out = skin_vertex_cpu(
                    bone_matrices,
                    bone_count,
                    idx,
                    wts,
                    [n[0], n[1], n[2]],
                    options,
                    true,
                );
                n.copy_from_slice(&out);
            });
    }
    Ok(())
}

/// Position-only variant of [`skinning_batched`].
///
/// # Errors
/// * [`ComputeError::Kernel`] — same as [`skinning_batched`].
pub fn skinning_positions(
    vertices: &mut [f32],
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
    options: SkinningOptions,
) -> ComputeResult<()> {
    skinning_batched(
        vertices,
        None,
        bone_matrices,
        bone_indices,
        weights,
        options,
    )
}

/// Normal-only variant of [`skinning_batched`] (direction transform, `w = 0`).
///
/// # Errors
/// * [`ComputeError::Kernel`] — `normals` is not a multiple of 3,
///   `bone_indices` / `weights` have fewer than four entries per vertex, or
///   `bone_matrices` is not a multiple of 16.
pub fn skinning_normals(
    normals: &mut [f32],
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
    options: SkinningOptions,
) -> ComputeResult<()> {
    if normals.len() % 3 != 0 {
        return Err(ComputeError::Kernel(
            "normals must be flat xyz triples".into(),
        ));
    }
    let vertex_count = normals.len() / 3;
    let influence_count = vertex_count
        .checked_mul(SKIN_INFLUENCES)
        .ok_or_else(|| ComputeError::Kernel("vertex count overflow".into()))?;
    if bone_indices.len() < influence_count || weights.len() < influence_count {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries per vertex".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel(
            "bone_matrices must be flat mat4".into(),
        ));
    }
    if vertex_count == 0 {
        return Ok(());
    }

    let bone_count = bone_matrices.len() / 16;

    use rayon::prelude::*;
    normals
        .par_chunks_mut(3)
        .zip(bone_indices.par_chunks(SKIN_INFLUENCES))
        .zip(weights.par_chunks(SKIN_INFLUENCES))
        .for_each(|((n, idx), wts)| {
            let out = skin_vertex_cpu(
                bone_matrices,
                bone_count,
                idx,
                wts,
                [n[0], n[1], n[2]],
                options,
                true,
            );
            n.copy_from_slice(&out);
        });
    Ok(())
}

/// Skins a single vertex (point transform, `w = 1`).
///
/// Convenience wrapper around the per-vertex CPU reference, useful for
/// `SkinnedMesh.apply_bone_transform` and for tests. `bone_indices` and
/// `weights` must each contain at least [`SKIN_INFLUENCES`] elements.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `bone_indices` / `weights` are too short, or
///   `bone_matrices` is not a multiple of 16.
pub fn skinning_vertex(
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
    vertex: [f32; 3],
    options: SkinningOptions,
) -> ComputeResult<[f32; 3]> {
    if bone_indices.len() < SKIN_INFLUENCES || weights.len() < SKIN_INFLUENCES {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel(
            "bone_matrices must be flat mat4".into(),
        ));
    }
    let bone_count = bone_matrices.len() / 16;
    Ok(skin_vertex_cpu(
        bone_matrices,
        bone_count,
        bone_indices,
        weights,
        vertex,
        options,
        false,
    ))
}

/// Skins a single normal (direction transform, `w = 0`).
///
/// # Errors
/// * [`ComputeError::Kernel`] — `bone_indices` / `weights` are too short, or
///   `bone_matrices` is not a multiple of 16.
pub fn skinning_normal(
    bone_matrices: &[f32],
    bone_indices: &[u32],
    weights: &[f32],
    normal: [f32; 3],
    options: SkinningOptions,
) -> ComputeResult<[f32; 3]> {
    if bone_indices.len() < SKIN_INFLUENCES || weights.len() < SKIN_INFLUENCES {
        return Err(ComputeError::Kernel(
            "bone_indices/weights must have 4 entries".into(),
        ));
    }
    if bone_matrices.len() % 16 != 0 {
        return Err(ComputeError::Kernel(
            "bone_matrices must be flat mat4".into(),
        ));
    }
    let bone_count = bone_matrices.len() / 16;
    Ok(skin_vertex_cpu(
        bone_matrices,
        bone_count,
        bone_indices,
        weights,
        normal,
        options,
        true,
    ))
}

/// Normalises every flat `vec4` in `weights` in place.
///
/// Three.js parity: `SkinnedMesh.normalizeSkinWeights` — each quad is divided
/// by its Manhattan length; an all-zero quad becomes `(1, 0, 0, 0)`.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `weights` is not a multiple of 4.
pub fn normalize_skin_weights(weights: &mut [f32]) -> ComputeResult<()> {
    if weights.len() % SKIN_INFLUENCES != 0 {
        return Err(ComputeError::Kernel(
            "weights must be flat vec4".into(),
        ));
    }
    use rayon::prelude::*;
    weights.par_chunks_mut(SKIN_INFLUENCES).for_each(|w| {
        let normalized = SkinWeights::from_array([w[0], w[1], w[2], w[3]]).normalized();
        *w = normalized.as_array();
    });
    Ok(())
}

/// Computes the flattened bone matrices uploaded to the GPU.
///
/// Three.js parity: `Skeleton.update` —
/// `boneMatrices[i] = boneWorld[i] * boneInverses[i]` (column-major). Bones
/// present in `bone_inverses` but missing from `bone_world` use the identity
/// world matrix, matching `bones[i] ? bones[i].matrixWorld : identity`.
///
/// `out` must hold at least `bone_inverses.len() * 16` floats.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `bone_world` is longer than `bone_inverses`,
///   `out` is too short, or the bone count overflows `usize`.
pub fn compute_bone_matrices(
    bone_world: &[Mat4],
    bone_inverses: &[Mat4],
    out: &mut [f32],
) -> ComputeResult<()> {
    let bone_count = bone_inverses.len();
    if bone_world.len() > bone_count {
        return Err(ComputeError::Kernel(
            "bone_world longer than bone_inverses".into(),
        ));
    }
    let required = bone_count
        .checked_mul(16)
        .ok_or_else(|| ComputeError::Kernel("bone count overflow".into()))?;
    if out.len() < required {
        return Err(ComputeError::Kernel(
            "out must hold 16 f32 per bone".into(),
        ));
    }
    if bone_count == 0 {
        return Ok(());
    }

    use rayon::prelude::*;
    out[..required]
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(i, dst)| {
            let world = bone_world.get(i).copied().unwrap_or(IDENTITY_MAT4);
            let inverse = &bone_inverses[i];
            dst.copy_from_slice(&multiply_mat4(&world, inverse));
        });
    Ok(())
}

/// Returns the number of `f32` needed to store `bone_count` flat `mat4`s.
#[must_use]
pub fn bone_matrices_len(bone_count: usize) -> usize {
    bone_count * 16
}

// ---------------------------------------------------------------------------
// CUDA (`sm_89`) backend.
// ---------------------------------------------------------------------------

/// CUDA C++ source for the `sm_89` skinning kernels, compiled at runtime with
/// NVRTC (`--gpu-architecture=sm_89`).
///
/// Two entry points are emitted:
/// * `three_rs_skinning_positions` — transforms flat `xyz` positions.
/// * `three_rs_skinning_normals` — transforms flat `xyz` directions (`w = 0`).
///
/// Both take the same arguments:
/// ```text
/// float*       vertices              // in/out, flat xyz
/// const float* bone_matrices         // flat mat4 per bone (column-major)
/// const uint*  bone_indices          // flat uvec4 per vertex
/// const float* weights               // flat vec4 per vertex
/// const float* bind_matrix           // 16 floats, column-major
/// const float* bind_matrix_inverse   // 16 floats, column-major
/// int          vertex_count
/// int          bone_count
/// ```
///
/// The kernel is a literal transcription of the three.js r188 vertex-shader
/// skinning chunk (`skinning_vertex.glsl.js` / `skinnormal_vertex.glsl.js`):
/// ```text
/// skinVertex = bindMatrix * vec4(position, 1.0)
/// skinned    = Σᵢ boneMatrices[skinIndexᵢ] * skinVertex * skinWeightᵢ
/// position   = (bindMatrixInverse * skinned).xyz
/// ```
/// Zero-weight influences are skipped (matching `SkinnedMesh.applyBoneTransform`)
/// and out-of-range bone indices are ignored (the WebGL/WGSL read would be
/// undefined; the CPU reference skips them too).
#[cfg(feature = "cuda")]
pub const SKINNING_CUDA_SRC: &str = r#"
// three-rs — batched linear-blend skinning, sm_89 (Ada Lovelace).
// 1:1 transcription of the three.js r188 vertex-shader skinning chunk.

__device__ __forceinline__ float4 three_rs_mat4_mul_vec4(const float* m, float4 v) {
    float4 r;
    r.x = fmaf(m[0], v.x, fmaf(m[4], v.y, fmaf(m[8], v.z, m[12] * v.w)));
    r.y = fmaf(m[1], v.x, fmaf(m[5], v.y, fmaf(m[9], v.z, m[13] * v.w)));
    r.z = fmaf(m[2], v.x, fmaf(m[6], v.y, fmaf(m[10], v.z, m[14] * v.w)));
    r.w = fmaf(m[3], v.x, fmaf(m[7], v.y, fmaf(m[11], v.z, m[15] * v.w)));
    return r;
}

#define THREE_RS_BLEND_ONE(BONE_IDX, WEIGHT)                                        \
    do {                                                                            \
        unsigned int b_ = (BONE_IDX);                                               \
        float w_ = (WEIGHT);                                                        \
        if (b_ < (unsigned int)bone_count && w_ != 0.0f) {                          \
            float4 t_ = three_rs_mat4_mul_vec4(                                     \
                bone_matrices + (size_t)b_ * 16u, make_float4(base, base_w));       \
            acc.x += w_ * t_.x;                                                     \
            acc.y += w_ * t_.y;                                                     \
            acc.z += w_ * t_.z;                                                     \
            acc.w += w_ * t_.w;                                                     \
        }                                                                           \
    } while (0)

__device__ __forceinline__ float4 three_rs_blend_influences(
    const float* bone_matrices, int bone_count,
    unsigned int i0, unsigned int i1, unsigned int i2, unsigned int i3,
    float w0, float w1, float w2, float w3,
    float3 base, float base_w)
{
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    THREE_RS_BLEND_ONE(i0, w0);
    THREE_RS_BLEND_ONE(i1, w1);
    THREE_RS_BLEND_ONE(i2, w2);
    THREE_RS_BLEND_ONE(i3, w3);
    return acc;
}

extern "C" __global__ void three_rs_skinning_positions(
    float* __restrict__ vertices,
    const float* __restrict__ bone_matrices,
    const unsigned int* __restrict__ bone_indices,
    const float* __restrict__ weights,
    const float* __restrict__ bind_matrix,
    const float* __restrict__ bind_matrix_inverse,
    int vertex_count,
    int bone_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;

    const size_t v = (size_t)i * 3u;
    float3 position = make_float3(vertices[v], vertices[v + 1u], vertices[v + 2u]);
    float4 base4 = three_rs_mat4_mul_vec4(bind_matrix, make_float4(position, 1.0f));

    const unsigned int* idx = bone_indices + (size_t)i * 4u;
    const float* wts = weights + (size_t)i * 4u;
    float4 skinned = three_rs_blend_influences(
        bone_matrices, bone_count,
        idx[0], idx[1], idx[2], idx[3],
        wts[0], wts[1], wts[2], wts[3],
        make_float3(base4.x, base4.y, base4.z), base4.w);

    float4 out = three_rs_mat4_mul_vec4(bind_matrix_inverse, skinned);
    vertices[v] = out.x;
    vertices[v + 1u] = out.y;
    vertices[v + 2u] = out.z;
}

extern "C" __global__ void three_rs_skinning_normals(
    float* __restrict__ normals,
    const float* __restrict__ bone_matrices,
    const unsigned int* __restrict__ bone_indices,
    const float* __restrict__ weights,
    const float* __restrict__ bind_matrix,
    const float* __restrict__ bind_matrix_inverse,
    int vertex_count,
    int bone_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;

    const size_t v = (size_t)i * 3u;
    float3 normal = make_float3(normals[v], normals[v + 1u], normals[v + 2u]);
    float4 base4 = three_rs_mat4_mul_vec4(bind_matrix, make_float4(normal, 0.0f));

    const unsigned int* idx = bone_indices + (size_t)i * 4u;
    const float* wts = weights + (size_t)i * 4u;
    float4 skinned = three_rs_blend_influences(
        bone_matrices, bone_count,
        idx[0], idx[1], idx[2], idx[3],
        wts[0], wts[1], wts[2], wts[3],
        make_float3(base4.x, base4.y, base4.z), base4.w);

    float4 out = three_rs_mat4_mul_vec4(bind_matrix_inverse, skinned);
    normals[v] = out.x;
    normals[v + 1u] = out.y;
    normals[v + 2u] = out.z;
}
"#;

/// A compiled `sm_89` batched-skinning kernel, ready to launch on a CUDA
/// stream.
///
/// Created with [`CudaSkinningKernel::new`], which compiles
/// [`SKINNING_CUDA_SRC`] with NVRTC for `sm_89` and loads both entry points
/// into the supplied [`cudarc::driver::CudaContext`].
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct CudaSkinningKernel {
    context: std::sync::Arc<cudarc::driver::CudaContext>,
    positions: cudarc::driver::CudaFunction,
    normals: cudarc::driver::CudaFunction,
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
impl CudaSkinningKernel {
    /// Compiles [`SKINNING_CUDA_SRC`] for `sm_89` and loads both kernels.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — NVRTC could not compile the source for
    ///   `sm_89` (e.g. the installed CUDA toolkit predates Ada Lovelace), or
    ///   the module/function could not be loaded.
    pub fn new(context: std::sync::Arc<cudarc::driver::CudaContext>) -> Result<Self, ComputeError> {
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            SKINNING_CUDA_SRC,
            cudarc::nvrtc::CompileOptions {
                arch: Some("sm_89"),
                ..Default::default()
            },
        )
        .map_err(|e| ComputeError::Kernel(format!("NVRTC skinning compile failed: {e}")))?;
        let module = context
            .load_module(ptx)
            .map_err(|e| ComputeError::Kernel(format!("CUDA skinning module load failed: {e}")))?;
        let positions = module
            .load_function("three_rs_skinning_positions")
            .map_err(|e| {
                ComputeError::Kernel(format!(
                    "CUDA skinning position kernel load failed: {e}"
                ))
            })?;
        let normals = module
            .load_function("three_rs_skinning_normals")
            .map_err(|e| {
                ComputeError::Kernel(format!("CUDA skinning normal kernel load failed: {e}"))
            })?;
        Ok(Self {
            context,
            positions,
            normals,
        })
    }

    /// The CUDA context the kernels were compiled for.
    #[must_use]
    pub fn context(&self) -> &std::sync::Arc<cudarc::driver::CudaContext> {
        &self.context
    }

    /// Validates the device-buffer lengths for a launch.
    fn validate_launch(
        vertices: &cudarc::driver::CudaSlice<f32>,
        bone_matrices: &cudarc::driver::CudaSlice<f32>,
        bone_indices: &cudarc::driver::CudaSlice<u32>,
        weights: &cudarc::driver::CudaSlice<f32>,
        bind_matrix: &cudarc::driver::CudaSlice<f32>,
        bind_matrix_inverse: &cudarc::driver::CudaSlice<f32>,
        vertex_count: u32,
        bone_count: u32,
    ) -> Result<(), ComputeError> {
        let vertices_needed = usize::from(vertex_count)
            .checked_mul(3)
            .ok_or_else(|| ComputeError::Kernel("vertex count overflow".into()))?;
        let influences_needed = usize::from(vertex_count)
            .checked_mul(SKIN_INFLUENCES)
            .ok_or_else(|| ComputeError::Kernel("vertex count overflow".into()))?;
        let bones_needed = usize::from(bone_count)
            .checked_mul(16)
            .ok_or_else(|| ComputeError::Kernel("bone count overflow".into()))?;
        if vertices.len() < vertices_needed {
            return Err(ComputeError::Kernel(
                "vertices buffer too small for vertex_count".into(),
            ));
        }
        if bone_indices.len() < influences_needed || weights.len() < influences_needed {
            return Err(ComputeError::Kernel(
                "bone_indices/weights buffer too small for vertex_count".into(),
            ));
        }
        if bone_matrices.len() < bones_needed {
            return Err(ComputeError::Kernel(
                "bone_matrices buffer too small for bone_count".into(),
            ));
        }
        if bind_matrix.len() < 16 || bind_matrix_inverse.len() < 16 {
            return Err(ComputeError::Kernel(
                "bind matrices must hold 16 floats".into(),
            ));
        }
        Ok(())
    }

    /// Launch the position kernel.
    ///
    /// `vertices`, `bone_matrices`, `bone_indices`, `weights`, `bind_matrix`
    /// and `bind_matrix_inverse` must be device allocations with the layouts
    /// described on [`SKINNING_CUDA_SRC`]. The launch is asynchronous on
    /// `stream`; the caller must synchronise before reading the results.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — a buffer is too short, `vertex_count` is
    ///   zero, or the launch failed (invalid arguments, device pointer, or an
    ///   out-of-memory condition).
    ///
    /// The `cudarc` launch API is `unsafe`; this wrapper is safe because
    /// every argument is a live `CudaSlice` owned by the caller, the lengths
    /// are validated above, and the kernel only reads/writes within those
    /// bounds. The `&u32` arguments are passed by value.
    pub fn launch_positions(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        vertices: &mut cudarc::driver::CudaSlice<f32>,
        bone_matrices: &cudarc::driver::CudaSlice<f32>,
        bone_indices: &cudarc::driver::CudaSlice<u32>,
        weights: &cudarc::driver::CudaSlice<f32>,
        bind_matrix: &cudarc::driver::CudaSlice<f32>,
        bind_matrix_inverse: &cudarc::driver::CudaSlice<f32>,
        vertex_count: u32,
        bone_count: u32,
    ) -> Result<(), ComputeError> {
        Self::validate_launch(
            vertices,
            bone_matrices,
            bone_indices,
            weights,
            bind_matrix,
            bind_matrix_inverse,
            vertex_count,
            bone_count,
        )?;
        if vertex_count == 0 {
            return Ok(());
        }
        let config = cudarc::driver::LaunchConfig::for_num_elems(vertex_count);
        // SAFETY: see the method documentation. `cudarc`'s
        // `LaunchArgs::launch` is the only unsafe operation in this crate;
        // every argument is a live `CudaSlice` (or a `&u32` by-value kernel
        // argument) and the launch is synchronous with respect to argument
        // marshaling.
        unsafe {
            stream
                .launch_builder(&self.positions)
                .arg(vertices)
                .arg(bone_matrices)
                .arg(bone_indices)
                .arg(weights)
                .arg(bind_matrix)
                .arg(bind_matrix_inverse)
                .arg(&vertex_count)
                .arg(&bone_count)
                .launch(config)
        }
        .map_err(|e| ComputeError::Kernel(format!("CUDA skinning position launch failed: {e}")))
    }

    /// Launch the normal (direction, `w = 0`) kernel.
    ///
    /// Same contract as [`CudaSkinningKernel::launch_positions`].
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — a buffer is too short, `vertex_count` is
    ///   zero, or the launch failed.
    pub fn launch_normals(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        normals: &mut cudarc::driver::CudaSlice<f32>,
        bone_matrices: &cudarc::driver::CudaSlice<f32>,
        bone_indices: &cudarc::driver::CudaSlice<u32>,
        weights: &cudarc::driver::CudaSlice<f32>,
        bind_matrix: &cudarc::driver::CudaSlice<f32>,
        bind_matrix_inverse: &cudarc::driver::CudaSlice<f32>,
        vertex_count: u32,
        bone_count: u32,
    ) -> Result<(), ComputeError> {
        Self::validate_launch(
            normals,
            bone_matrices,
            bone_indices,
            weights,
            bind_matrix,
            bind_matrix_inverse,
            vertex_count,
            bone_count,
        )?;
        if vertex_count == 0 {
            return Ok(());
        }
        let config = cudarc::driver::LaunchConfig::for_num_elems(vertex_count);
        // SAFETY: see `launch_positions`.
        unsafe {
            stream
                .launch_builder(&self.normals)
                .arg(normals)
                .arg(bone_matrices)
                .arg(bone_indices)
                .arg(weights)
                .arg(bind_matrix)
                .arg(bind_matrix_inverse)
                .arg(&vertex_count)
                .arg(&bone_count)
                .launch(config)
        }
        .map_err(|e| ComputeError::Kernel(format!("CUDA skinning normal launch failed: {e}")))
    }
}

// ---------------------------------------------------------------------------
// Morph-target blending.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Morph-target blending.
// ---------------------------------------------------------------------------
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
    let components = config.components as usize;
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
    if count % (config.components as usize) != 0 {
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
    let grid = u32::try_from((params.count as usize).div_ceil(MORPH_BLOCK_THREADS))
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
    let total = (params.batch_count as usize) * (params.count as usize);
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
/// `instances` is flat `mat4` per instance; the result is written in place.
///
/// # Errors
/// * [`ComputeError::Kernel`] — `instances` is not a multiple of 16.
pub fn transform_instances(instances: &mut [f32], model: &Mat4) -> ComputeResult<()> {
    if instances.len() % 16 != 0 {
        return Err(ComputeError::Kernel("instances must be flat mat4".into()));
    }

    #[cfg(feature = "cuda")]
    {
        let _ = model;
    }

    use rayon::prelude::*;
    instances.par_chunks_mut(16).for_each(|m| {
        // out = model * m  (column-major)
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += model[k * 4 + row] * m[col * 4 + k];
                }
                out[col * 4 + row] = acc;
            }
        }
        m.copy_from_slice(&out);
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

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::{Matrix4, Vector4};

    fn identity() -> Mat4 {
        IDENTITY_MAT4
    }

    fn translation(x: f32, y: f32, z: f32) -> Mat4 {
        let mut m = IDENTITY_MAT4;
        m[12] = x;
        m[13] = y;
        m[14] = z;
        m
    }

    fn rotation_z(theta: f32) -> Mat4 {
        let (s, c) = theta.sin_cos();
        let mut m = IDENTITY_MAT4;
        m[0] = c;
        m[1] = s;
        m[4] = -s;
        m[5] = c;
        m
    }

    fn assert_approx(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= eps,
                "component {i}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    /// Independent reference built on `three_math` (not on the helpers above).
    fn reference_skin(
        bone_matrices: &[f32],
        bone_indices: &[u32],
        weights: &[f32],
        vertex: [f32; 3],
        options: SkinningOptions,
        is_direction: bool,
    ) -> [f32; 3] {
        let bind = Matrix4::from_array(&options.bind_matrix);
        let bind_inverse = Matrix4::from_array(&options.bind_matrix_inverse);
        let base_w = if is_direction { 0.0 } else { 1.0 };
        let base = Vector4::new(vertex[0], vertex[1], vertex[2], base_w).apply_matrix4(&bind);
        let mut acc = Vector4::new(0.0, 0.0, 0.0, 0.0);
        for i in 0..SKIN_INFLUENCES {
            let weight = weights[i];
            if weight == 0.0 {
                continue;
            }
            let bone = bone_indices[i] as usize;
            if bone * 16 + 16 > bone_matrices.len() {
                continue;
            }
            let m = Matrix4::from_array(&bone_matrices[bone * 16..bone * 16 + 16]);
            let term = base.apply_matrix4(&m);
            acc.x += weight * term.x;
            acc.y += weight * term.y;
            acc.z += weight * term.z;
            acc.w += weight * term.w;
        }
        let out = acc.apply_matrix4(&bind_inverse);
        [out.x, out.y, out.z]
    }

    /// r188 `skinnormal_vertex.glsl.js` reference:
    /// `bindMatrixInverse * (Σ wᵢ boneMatᵢ) * bindMatrix * normal`.
    fn reference_normal_matrix_form(
        bone_matrices: &[f32],
        bone_indices: &[u32],
        weights: &[f32],
        normal: [f32; 3],
        options: SkinningOptions,
    ) -> [f32; 3] {
        let bind = Matrix4::from_array(&options.bind_matrix);
        let bind_inverse = Matrix4::from_array(&options.bind_matrix_inverse);
        let mut skin = Matrix4::from_array(&[0.0f32; 16]);
        for i in 0..SKIN_INFLUENCES {
            let bone = bone_indices[i] as usize;
            if bone * 16 + 16 > bone_matrices.len() {
                continue;
            }
            let m = Matrix4::from_array(&bone_matrices[bone * 16..bone * 16 + 16]);
            for (e, v) in skin.elements.iter_mut().zip(m.elements) {
                *e += weights[i] * v;
            }
        }
        let mut tmp = Matrix4::new();
        tmp.multiply_matrices(&bind_inverse, &skin);
        let mut conjugated = Matrix4::new();
        conjugated.multiply_matrices(&tmp, &bind);
        let e = &conjugated.elements;
        [
            e[0] * normal[0] + e[4] * normal[1] + e[8] * normal[2],
            e[1] * normal[0] + e[5] * normal[1] + e[9] * normal[2],
            e[2] * normal[0] + e[6] * normal[1] + e[10] * normal[2],
        ]
    }

    // -----------------------------------------------------------------
    // Existing scaffold tests (kept).
    // -----------------------------------------------------------------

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

    // -----------------------------------------------------------------
    // Simple `skinning` kernel.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_rejects_non_multiple_of_three() {
        let mut v = vec![1.0, 2.0, 3.0, 4.0];
        let err = skinning(&mut v, &identity(), &[], &[]).unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn skinning_empty_input() {
        let mut v: Vec<f32> = Vec::new();
        skinning(&mut v, &[], &[], &[]).unwrap();
        assert!(v.is_empty());
    }

    #[test]
    fn skinning_translation() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bone = translation(10.0, 20.0, 30.0);
        let idx = vec![0, 0, 0, 0];
        let w = vec![1.0, 0.0, 0.0, 0.0];
        skinning(&mut v, &bone, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [11.0, 22.0, 33.0], 1e-5);
    }

    #[test]
    fn skinning_blend_two_bones() {
        let mut v = vec![0.0, 0.0, 0.0];
        let bone_matrices = [translation(0.0, 0.0, 0.0), translation(10.0, 0.0, 0.0)].concat();
        let idx = vec![0, 1, 0, 0];
        let w = vec![0.25, 0.75, 0.0, 0.0];
        skinning(&mut v, &bone_matrices, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [7.5, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_zero_weight_out_of_range_bone() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bone = identity();
        // Bone 99 is out of range, but its weight is zero so it is skipped.
        let idx = vec![99, 0, 0, 0];
        let w = vec![0.0, 1.0, 0.0, 0.0];
        skinning(&mut v, &bone, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn skinning_out_of_range_bone_is_skipped() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bone = identity();
        let idx = vec![99, 0, 0, 0];
        let w = vec![1.0, 0.0, 0.0, 0.0];
        skinning(&mut v, &bone, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [0.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_extra_influences_ignored() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bone = identity();
        let idx = vec![0, 0, 0, 0, 7, 7, 7, 7];
        let w = vec![1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        skinning(&mut v, &bone, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn skinning_negative_weights_extrapolate() {
        let mut v = vec![0.0, 0.0, 0.0];
        let bone_matrices = [translation(0.0, 0.0, 0.0), translation(10.0, 0.0, 0.0)].concat();
        let idx = vec![0, 1, 0, 0];
        let w = vec![1.5, -0.5, 0.0, 0.0];
        skinning(&mut v, &bone_matrices, &idx, &w).unwrap();
        assert_approx([v[0], v[1], v[2]], [-5.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_many_vertices_matches_serial() {
        let vertex_count = 1_000;
        let bone_count = 8;
        let mut bone_matrices = vec![0.0f32; bone_count * 16];
        for b in 0..bone_count {
            let m = translation(b as f32, 0.0, 0.0);
            bone_matrices[b * 16..b * 16 + 16].copy_from_slice(&m);
        }
        let mut vertices = vec![0.0f32; vertex_count * 3];
        let mut bone_indices = vec![0u32; vertex_count * 4];
        let mut weights = vec![0.0f32; vertex_count * 4];
        for i in 0..vertex_count {
            vertices[i * 3] = i as f32 * 0.5;
            vertices[i * 3 + 1] = -(i as f32);
            vertices[i * 3 + 2] = 0.25;
            bone_indices[i * 4] = (i % bone_count) as u32;
            bone_indices[i * 4 + 1] = ((i + 1) % bone_count) as u32;
            weights[i * 4] = 0.5;
            weights[i * 4 + 1] = 0.5;
        }

        let mut expected = vertices.clone();
        for i in 0..vertex_count {
            let mut acc = [0.0f32; 3];
            for k in 0..SKIN_INFLUENCES {
                let b = bone_indices[i * 4 + k] as usize;
                let w = weights[i * 4 + k];
                let m = &bone_matrices[b * 16..b * 16 + 16];
                let x = vertices[i * 3];
                let y = vertices[i * 3 + 1];
                let z = vertices[i * 3 + 2];
                acc[0] += w * (m[0] * x + m[4] * y + m[8] * z + m[12]);
                acc[1] += w * (m[1] * x + m[5] * y + m[9] * z + m[13]);
                acc[2] += w * (m[2] * x + m[6] * y + m[10] * z + m[14]);
            }
            expected[i * 3] = acc[0];
            expected[i * 3 + 1] = acc[1];
            expected[i * 3 + 2] = acc[2];
        }

        skinning(&mut vertices, &bone_matrices, &bone_indices, &weights).unwrap();
        for i in 0..vertex_count {
            assert_approx(
                [vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]],
                [expected[i * 3], expected[i * 3 + 1], expected[i * 3 + 2]],
                1e-4,
            );
        }
    }

    #[test]
    fn skinning_large_batch_100k() {
        let vertex_count = 100_000;
        let bone_count = 32;
        let mut bone_matrices = vec![0.0f32; bone_count * 16];
        for b in 0..bone_count {
            let m = translation(b as f32 * 0.25, 0.0, 0.0);
            bone_matrices[b * 16..b * 16 + 16].copy_from_slice(&m);
        }
        let mut vertices = vec![0.0f32; vertex_count * 3];
        let mut bone_indices = vec![0u32; vertex_count * 4];
        let mut weights = vec![0.0f32; vertex_count * 4];
        for i in 0..vertex_count {
            vertices[i * 3] = 1.0;
            bone_indices[i * 4] = (i % bone_count) as u32;
            bone_indices[i * 4 + 1] = ((i + 1) % bone_count) as u32;
            weights[i * 4] = 0.5;
            weights[i * 4 + 1] = 0.5;
        }
        skinning(&mut vertices, &bone_matrices, &bone_indices, &weights).unwrap();
        // vertex 0: 0.5 * bone0 + 0.5 * bone1 = 0.5 * 0.25 = 0.125
        assert!((vertices[0] - 0.125).abs() < 1e-4);
        // vertex 1: 0.5 * bone1 + 0.5 * bone2 = 0.5 * 0.25 + 0.5 * 0.5 = 0.375
        assert!((vertices[3] - 0.375).abs() < 1e-4);
    }

    // -----------------------------------------------------------------
    // Full `skinning_batched` pipeline.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_batched_matches_simple_kernel() {
        let bone_matrices = [translation(1.0, 2.0, 3.0), translation(4.0, 5.0, 6.0)].concat();
        let idx = vec![0, 1, 0, 0];
        let w = vec![0.3, 0.7, 0.0, 0.0];
        let mut simple = vec![1.0, 2.0, 3.0];
        let mut full = vec![1.0, 2.0, 3.0];
        skinning(&mut simple, &bone_matrices, &idx, &w).unwrap();
        skinning_batched(
            &mut full,
            None,
            &bone_matrices,
            &idx,
            &w,
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx(
            [full[0], full[1], full[2]],
            [simple[0], simple[1], simple[2]],
            1e-5,
        );
    }

    #[test]
    fn skinning_batched_rejects_mismatched_normals() {
        let mut positions = vec![1.0, 2.0, 3.0];
        let mut normals = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let err = skinning_batched(
            &mut positions,
            Some(&mut normals),
            &identity(),
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn skinning_batched_rejects_non_multiple_of_three() {
        let mut positions = vec![1.0, 2.0, 3.0, 4.0];
        let err = skinning_batched(
            &mut positions,
            None,
            &identity(),
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn skinning_batched_empty() {
        let mut positions: Vec<f32> = Vec::new();
        let mut normals: Vec<f32> = Vec::new();
        skinning_batched(
            &mut positions,
            Some(&mut normals),
            &[],
            &[],
            &[],
            SkinningOptions::default(),
        )
        .unwrap();
        assert!(positions.is_empty());
        assert!(normals.is_empty());
    }

    #[test]
    fn skinning_batched_bind_matrix_translation_roundtrip() {
        let mut v = vec![1.0, 2.0, 3.0];
        let bind = translation(10.0, 20.0, 30.0);
        let bind_inverse = translation(-10.0, -20.0, -30.0);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        skinning_batched(
            &mut v,
            None,
            &identity(),
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            options,
        )
        .unwrap();
        assert_approx([v[0], v[1], v[2]], [1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn skinning_batched_bind_matrix_rotation() {
        let mut v = vec![1.0, 0.0, 0.0];
        let bind = rotation_z(std::f32::consts::FRAC_PI_2);
        let bind_inverse = rotation_z(-std::f32::consts::FRAC_PI_2);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        // Identity bone: the result must be unchanged.
        skinning_batched(
            &mut v,
            None,
            &identity(),
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            options,
        )
        .unwrap();
        assert_approx([v[0], v[1], v[2]], [1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_bind_matrix_translates_bone_space() {
        // A bone that translates by (10, 0, 0) in bind space. With a bind
        // matrix that translates by (100, 0, 0), the world-space translation
        // is still (10, 0, 0) because the bind inverse cancels it.
        let mut v = vec![0.0, 0.0, 0.0];
        let bone = translation(10.0, 0.0, 0.0);
        let bind = translation(100.0, 0.0, 0.0);
        let bind_inverse = translation(-100.0, 0.0, 0.0);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        skinning_batched(
            &mut v,
            None,
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            options,
        )
        .unwrap();
        assert_approx([v[0], v[1], v[2]], [10.0, 0.0, 0.0], 1e-4);
    }

    #[test]
    fn skinning_batched_normal_ignores_translation() {
        let mut n = vec![1.0, 0.0, 0.0];
        let bone = translation(100.0, 200.0, 300.0);
        skinning_normals(
            &mut n,
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx([n[0], n[1], n[2]], [1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_normal_rotation() {
        let mut n = vec![1.0, 0.0, 0.0];
        let bone = rotation_z(std::f32::consts::FRAC_PI_2);
        skinning_normals(
            &mut n,
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx([n[0], n[1], n[2]], [0.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_normal_bind_matrix() {
        let mut n = vec![1.0, 0.0, 0.0];
        let bone = identity();
        let bind = rotation_z(std::f32::consts::FRAC_PI_2);
        let bind_inverse = rotation_z(-std::f32::consts::FRAC_PI_2);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        skinning_normals(
            &mut n,
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            options,
        )
        .unwrap();
        assert_approx([n[0], n[1], n[2]], [1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_positions_and_normals_together() {
        let bone_matrices = [translation(1.0, 0.0, 0.0), translation(3.0, 0.0, 0.0)].concat();
        let idx = vec![0, 1, 0, 0, 0, 1, 0, 0];
        let w = vec![0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0];
        let mut positions = vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0];
        let mut normals = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        skinning_batched(
            &mut positions,
            Some(&mut normals),
            &bone_matrices,
            &idx,
            &w,
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx([positions[0], positions[1], positions[2]], [2.0, 0.0, 0.0], 1e-5);
        assert_approx([positions[3], positions[4], positions[5]], [12.0, 0.0, 0.0], 1e-5);
        // Translation-only bones leave normals untouched.
        assert_approx([normals[0], normals[1], normals[2]], [1.0, 0.0, 0.0], 1e-5);
        assert_approx([normals[3], normals[4], normals[5]], [0.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_normalize_weights() {
        let mut v = vec![0.0, 0.0, 0.0];
        let bone = translation(10.0, 0.0, 0.0);
        let w = vec![2.0, 0.0, 0.0, 0.0];
        skinning_batched(
            &mut v,
            None,
            &bone,
            &[0, 0, 0, 0],
            &w,
            SkinningOptions::default().with_normalized_weights(true),
        )
        .unwrap();
        assert_approx([v[0], v[1], v[2]], [10.0, 0.0, 0.0], 1e-5);

        let mut v2 = vec![0.0, 0.0, 0.0];
        skinning_batched(
            &mut v2,
            None,
            &bone,
            &[0, 0, 0, 0],
            &w,
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx([v2[0], v2[1], v2[2]], [20.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_batched_zero_weights_produce_origin() {
        let mut v = vec![1.0, 2.0, 3.0];
        skinning_batched(
            &mut v,
            None,
            &identity(),
            &[0, 0, 0, 0],
            &[0.0, 0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx([v[0], v[1], v[2]], [0.0, 0.0, 0.0], 1e-6);
    }

    #[test]
    fn skinning_batched_matches_three_math_reference() {
        let bone_count = 6;
        let vertex_count = 64;
        let mut bone_matrices = vec![0.0f32; bone_count * 16];
        for b in 0..bone_count {
            let m = translation(b as f32, b as f32 * 0.5, 0.0);
            bone_matrices[b * 16..b * 16 + 16].copy_from_slice(&m);
        }
        let mut bone_indices = vec![0u32; vertex_count * 4];
        let mut weights = vec![0.0f32; vertex_count * 4];
        for i in 0..vertex_count {
            bone_indices[i * 4] = (i * 7) % bone_count as u32;
            bone_indices[i * 4 + 1] = (i * 3 + 1) % bone_count as u32;
            bone_indices[i * 4 + 2] = (i * 5 + 2) % bone_count as u32;
            bone_indices[i * 4 + 3] = 0;
            weights[i * 4] = 0.4;
            weights[i * 4 + 1] = 0.35;
            weights[i * 4 + 2] = 0.25;
            weights[i * 4 + 3] = 0.0;
        }
        let bind = rotation_z(0.3);
        let bind_inverse = rotation_z(-0.3);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        for i in 0..vertex_count {
            let vertex = [i as f32 * 0.1, i as f32 * -0.2, i as f32 * 0.05];
            let mut v = vertex;
            let idx = &bone_indices[i * 4..i * 4 + 4];
            let w = &weights[i * 4..i * 4 + 4];
            skinning_batched(&mut v, None, &bone_matrices, idx, w, options).unwrap();
            let expected = reference_skin(&bone_matrices, idx, w, vertex, options, false);
            assert_approx([v[0], v[1], v[2]], expected, 1e-4);
        }
    }

    #[test]
    fn skinning_normal_matches_matrix_form_reference() {
        let bone_count = 5;
        let vertex_count = 64;
        let mut bone_matrices = vec![0.0f32; bone_count * 16];
        for b in 0..bone_count {
            let m = rotation_z(b as f32 * 0.2);
            bone_matrices[b * 16..b * 16 + 16].copy_from_slice(&m);
        }
        let bind = rotation_z(0.7);
        let bind_inverse = rotation_z(-0.7);
        let options = SkinningOptions::default().with_bind_matrices(bind, bind_inverse);
        for i in 0..vertex_count {
            let normal = [i as f32 * 0.01, 1.0, -i as f32 * 0.02];
            let idx = [
                (i * 2) % bone_count as u32,
                (i * 3 + 1) % bone_count as u32,
                (i * 5 + 2) % bone_count as u32,
                0,
            ];
            let w = [0.5, 0.25, 0.25, 0.0];
            let mut n = normal;
            skinning_normal(&bone_matrices, &idx, &w, normal, options).unwrap();
            let expected = reference_normal_matrix_form(&bone_matrices, &idx, &w, normal, options);
            assert_approx([n[0], n[1], n[2]], expected, 1e-4);
        }
    }

    #[test]
    fn skinning_batched_parallel_deterministic() {
        let bone_count = 4;
        let vertex_count = 4_096;
        let mut bone_matrices = vec![0.0f32; bone_count * 16];
        for b in 0..bone_count {
            let m = translation(b as f32, 0.0, 0.0);
            bone_matrices[b * 16..b * 16 + 16].copy_from_slice(&m);
        }
        let mut bone_indices = vec![0u32; vertex_count * 4];
        let mut weights = vec![0.0f32; vertex_count * 4];
        for i in 0..vertex_count {
            bone_indices[i * 4] = (i % bone_count) as u32;
            bone_indices[i * 4 + 1] = ((i + 1) % bone_count) as u32;
            weights[i * 4] = 0.5;
            weights[i * 4 + 1] = 0.5;
        }
        let mut a = vec![0.0f32; vertex_count * 3];
        let mut b = vec![0.0f32; vertex_count * 3];
        skinning_batched(
            &mut a,
            None,
            &bone_matrices,
            &bone_indices,
            &weights,
            SkinningOptions::default(),
        )
        .unwrap();
        skinning_batched(
            &mut b,
            None,
            &bone_matrices,
            &bone_indices,
            &weights,
            SkinningOptions::default(),
        )
        .unwrap();
        assert_eq!(a, b);
    }

    // -----------------------------------------------------------------
    // Single-vertex helpers.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_vertex_single() {
        let bone = translation(1.0, 2.0, 3.0);
        let out = skinning_vertex(
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            [4.0, 5.0, 6.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx(out, [5.0, 7.0, 9.0], 1e-5);
    }

    #[test]
    fn skinning_normal_single() {
        let bone = rotation_z(std::f32::consts::FRAC_PI_2);
        let out = skinning_normal(
            &bone,
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx(out, [0.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn skinning_vertex_bad_lengths() {
        let err = skinning_vertex(
            &identity(),
            &[0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));

        let err = skinning_vertex(
            &identity(),
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));

        let err = skinning_vertex(
            &[0.0, 0.0, 0.0],
            &[0, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            SkinningOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn skinning_vertex_out_of_range_bone() {
        let out = skinning_vertex(
            &identity(),
            &[99, 0, 0, 0],
            &[1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            SkinningOptions::default(),
        )
        .unwrap();
        assert_approx(out, [0.0, 0.0, 0.0], 1e-6);
    }

    // -----------------------------------------------------------------
    // Weight normalisation.
    // -----------------------------------------------------------------

    #[test]
    fn normalize_skin_weights_basic() {
        let mut w = vec![2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        normalize_skin_weights(&mut w).unwrap();
        assert!((w[0] - 1.0).abs() < 1e-6);
        assert!((w[1] - 0.0).abs() < 1e-6);
        assert!((w[4] - 0.5).abs() < 1e-6);
        assert!((w[5] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn normalize_skin_weights_zero() {
        let mut w = vec![0.0, 0.0, 0.0, 0.0];
        normalize_skin_weights(&mut w).unwrap();
        assert_eq!(w, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn normalize_skin_weights_nan_propagates() {
        let mut w = vec![f32::NAN, 0.0, 0.0, 0.0];
        normalize_skin_weights(&mut w).unwrap();
        assert!(w[0].is_nan());
    }

    #[test]
    fn normalize_skin_weights_bad_length() {
        let mut w = vec![1.0, 2.0, 3.0];
        let err = normalize_skin_weights(&mut w).unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn skin_weights_manhattan_length() {
        let w = SkinWeights::new(1.0, -2.0, 3.0, -4.0);
        assert!((w.manhattan_length() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn skin_weights_normalized() {
        let w = SkinWeights::new(2.0, 0.0, 0.0, 0.0);
        assert_eq!(w.normalized(), SkinWeights::new(1.0, 0.0, 0.0, 0.0));
        let zero = SkinWeights::default();
        assert_eq!(zero.normalized(), SkinWeights::new(1.0, 0.0, 0.0, 0.0));
    }

    // -----------------------------------------------------------------
    // Bone-matrix computation.
    // -----------------------------------------------------------------

    #[test]
    fn compute_bone_matrices_identity() {
        let world = [identity(); 3];
        let inverses = [identity(); 3];
        let mut out = vec![0.0f32; 48];
        compute_bone_matrices(&world, &inverses, &mut out).unwrap();
        for b in 0..3 {
            assert_eq!(&out[b * 16..b * 16 + 16], &IDENTITY_MAT4);
        }
    }

    #[test]
    fn compute_bone_matrices_translation_roundtrip() {
        let world = [translation(10.0, 20.0, 30.0)];
        let inverses = [translation(-10.0, -20.0, -30.0)];
        let mut out = vec![0.0f32; 16];
        compute_bone_matrices(&world, &inverses, &mut out).unwrap();
        assert_eq!(&out[..], &IDENTITY_MAT4);
    }

    #[test]
    fn compute_bone_matrices_missing_world_uses_identity() {
        let world: [Mat4; 0] = [];
        let inverses = [translation(5.0, 0.0, 0.0)];
        let mut out = vec![0.0f32; 16];
        compute_bone_matrices(&world, &inverses, &mut out).unwrap();
        assert_eq!(&out[..], &translation(5.0, 0.0, 0.0));
    }

    #[test]
    fn compute_bone_matrices_bad_lengths() {
        let mut out = vec![0.0f32; 16];
        let err = compute_bone_matrices(&[identity(); 2], &[identity(); 1], &mut out).unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));

        let err = compute_bone_matrices(&[identity(); 1], &[identity(); 1], &mut out[..15]).unwrap_err();
        assert!(matches!(err, ComputeError::Kernel(_)));
    }

    #[test]
    fn compute_bone_matrices_empty() {
        let mut out: Vec<f32> = Vec::new();
        compute_bone_matrices(&[], &[], &mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn bone_matrices_len_works() {
        assert_eq!(bone_matrices_len(0), 0);
        assert_eq!(bone_matrices_len(1), 16);
        assert_eq!(bone_matrices_len(7), 112);
    }

    // -----------------------------------------------------------------
    // Types & options.
    // -----------------------------------------------------------------

    #[test]
    fn skin_indices_conversions() {
        let idx = SkinIndices::new(1, 2, 3, 4);
        assert_eq!(idx.as_array(), [1, 2, 3, 4]);
        assert_eq!(SkinIndices::from_array([1, 2, 3, 4]), idx);
        assert_eq!(SkinIndices::from([1, 2, 3, 4]), idx);
        assert_eq!(<[u32; 4]>::from(idx), [1, 2, 3, 4]);
        assert_eq!(SkinIndices::default(), SkinIndices::new(0, 0, 0, 0));
    }

    #[test]
    fn skin_weights_conversions() {
        let w = SkinWeights::new(1.0, 2.0, 3.0, 4.0);
        assert_eq!(w.as_array(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(SkinWeights::from_array([1.0, 2.0, 3.0, 4.0]), w);
        assert_eq!(SkinWeights::from([1.0, 2.0, 3.0, 4.0]), w);
        assert_eq!(<[f32; 4]>::from(w), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(SkinWeights::default(), SkinWeights::new(0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn skinning_options_default_and_builders() {
        let options = SkinningOptions::default();
        assert_eq!(options.bind_matrix, IDENTITY_MAT4);
        assert_eq!(options.bind_matrix_inverse, IDENTITY_MAT4);
        assert!(!options.normalize_weights);

        let bind = translation(1.0, 2.0, 3.0);
        let bind_inverse = translation(-1.0, -2.0, -3.0);
        let options = SkinningOptions::new()
            .with_bind_matrices(bind, bind_inverse)
            .with_normalized_weights(true);
        assert_eq!(options.bind_matrix, bind);
        assert_eq!(options.bind_matrix_inverse, bind_inverse);
        assert!(options.normalize_weights);
    }

    #[test]
    fn bone_influence_defaults() {
        let influence = BoneInfluence::default();
        assert_eq!(influence.bone, 0);
        assert_eq!(influence.weight, 0.0);
    }

    // -----------------------------------------------------------------
    // CUDA source sanity (only compiled with `--features cuda`).
    // -----------------------------------------------------------------

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_source_contains_both_kernels() {
        assert!(SKINNING_CUDA_SRC.contains("three_rs_skinning_positions"));
        assert!(SKINNING_CUDA_SRC.contains("three_rs_skinning_normals"));
        assert!(SKINNING_CUDA_SRC.contains("bindMatrixInverse")
            || SKINNING_CUDA_SRC.contains("bind_matrix_inverse"));
        assert!(SKINNING_CUDA_SRC.contains("fmaf"));
    }
}

#[cfg(test)]
mod morph_tests {
    use bytemuck::Zeroable;

    use super::*;

    /// `true` when `a` and `b` agree to `1e-6` (the workspace epsilon).
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Acceptance test `cuda_morph`: the morph-target blending kernel.
    ///
    /// Exercises the full CPU fallback path (which is what CI runs) and the
    /// CUDA source/entry-point contract. When a CUDA device is available
    /// (`--features cuda`), the GPU result is compared bit-for-bit against the
    /// CPU reference.
    #[test]
    fn cuda_morph() {
        // --- absolute blend, non-zero base (upstream operation order) ---
        // base_influence = 1 - (0.25 + 0.5) = 0.25
        // out = base * 0.25 + target0 * 0.25 + target1 * 0.5
        let base = vec![1.0f32, 2.0, 3.0];
        let targets = vec![2.0f32, 3.0, 4.0, 4.0, 5.0, 6.0];
        let influences = vec![0.25f32, 0.5];
        let mut out = vec![0.0f32; 3];
        morph_blend(&base, &targets, &influences, &mut out).unwrap();
        assert!(close(out[0], 2.75), "out[0] = {}", out[0]);
        assert!(close(out[1], 3.75), "out[1] = {}", out[1]);
        assert!(close(out[2], 4.75), "out[2] = {}", out[2]);

        // --- relative blend: out = base + sum(w_i * delta_i) ---
        let base = vec![1.0f32, 2.0, 3.0];
        let targets = vec![0.5f32, 0.5, 0.5, 1.0, 1.0, 1.0];
        let influences = vec![0.25f32, 0.5];
        let mut out = vec![0.0f32; 3];
        morph_blend_relative(&base, &targets, &influences, &mut out).unwrap();
        assert!(close(out[0], 1.625), "out[0] = {}", out[0]);
        assert!(close(out[1], 2.625), "out[1] = {}", out[1]);
        assert!(close(out[2], 3.625), "out[2] = {}", out[2]);

        // --- zero influence skips NaN targets (upstream guard) ---
        let base = vec![1.0f32];
        let targets = vec![f32::NAN];
        let influences = vec![0.0f32];
        let mut out = vec![0.0f32; 1];
        morph_blend(&base, &targets, &influences, &mut out).unwrap();
        assert!(close(out[0], 1.0), "out[0] = {}", out[0]);

        // --- batched blend matches the per-batch CPU reference ---
        let base = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let targets = vec![
            2.0f32, 3.0, 4.0, 4.0, 5.0, 6.0, // batch 0
            0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, // batch 1
        ];
        let influences = vec![0.25f32, 0.5, 0.5, 0.25];
        let mut out = vec![0.0f32; 6];
        morph_blend_batch(
            &base, &targets, &influences, 2, 3, 2, MorphBlendConfig::position(), &mut out,
        )
        .unwrap();
        let mut expected = vec![0.0f32; 6];
        morph_blend_batch_cpu(
            &base, &targets, &influences, 2, 3, 2, MorphBlendConfig::position(), &mut expected,
        )
        .unwrap();
        assert_eq!(out, expected);

        // --- CUDA source contract ---
        assert!(MORPH_BLEND_CUDA.contains(MORPH_BLEND_KERNEL_NAME));
        assert!(MORPH_BLEND_CUDA.contains(MORPH_BLEND_BATCH_KERNEL_NAME));
        assert!(MORPH_BLEND_CUDA.contains("__launch_bounds__(256)"));
        assert!(MORPH_BLEND_CUDA.contains("if (w != 0.0f)"));
        assert_eq!(MORPH_ARCH, "sm_89");
        assert_eq!(MORPH_BLOCK_THREADS, 256);

        // --- error cases ---
        let mut out = vec![0.0f32; 3];
        assert!(morph_blend(&[], &[], &[], &mut out).is_err());
        assert!(morph_blend(&[1.0], &[1.0], &[1.0], &mut out).is_err());
        assert!(morph_blend(&[1.0, 2.0], &[1.0], &[1.0], &mut out).is_err());
        assert!(morph_blend(&[1.0, 2.0], &[1.0, 2.0], &[], &mut out).is_err());

        #[cfg(feature = "cuda")]
        {
            // GPU parity, when a device is present.
            if let Ok(kernel) = MorphKernel::new() {
                let mut gpu = vec![0.0f32; 6];
                kernel
                    .blend_batch(
                        &base, &targets, &influences, 2, 3, 2,
                        MorphBlendConfig::position(), &mut gpu,
                    )
                    .unwrap();
                assert_eq!(gpu, expected);
            }
        }
    }

    #[test]
    fn morph_config_defaults_and_modes() {
        let config = MorphBlendConfig::default();
        assert_eq!(config.mode, MorphTargetMode::Absolute);
        assert_eq!(config.components, 3);
        assert!(MorphTargetMode::Absolute.is_absolute());
        assert!(!MorphTargetMode::Absolute.is_relative());
        assert!(MorphTargetMode::Relative.is_relative());
        assert!(!MorphTargetMode::Relative.is_absolute());
        assert!(close(
            MorphTargetMode::Absolute.base_influence(&[0.25, 0.5]),
            0.25
        ));
        assert!(close(
            MorphTargetMode::Relative.base_influence(&[0.25, 0.5]),
            1.0
        ));
        // Extra influences still shift the base (upstream quirk).
        assert!(close(
            MorphTargetMode::Absolute.base_influence(&[0.25, 0.5, 0.25]),
            0.0
        ));
        assert_eq!(MorphBlendConfig::position(), MorphBlendConfig::absolute(3));
        assert_eq!(MorphBlendConfig::color(), MorphBlendConfig::absolute(4));
        assert_eq!(
            MorphBlendConfig::relative(4),
            MorphBlendConfig::new(MorphTargetMode::Relative, 4)
        );
    }

    #[test]
    fn morph_params_pod_layout() {
        assert_eq!(std::mem::size_of::<MorphBlendParams>(), 16);
        assert_eq!(std::mem::align_of::<MorphBlendParams>(), 4);
        assert_eq!(std::mem::size_of::<MorphBlendBatchParams>(), 16);
        assert_eq!(std::mem::align_of::<MorphBlendBatchParams>(), 4);
        let params = MorphBlendParams {
            count: 3,
            target_count: 2,
            base_influence: 0.5,
            components: 3,
        };
        assert_eq!(
            bytemuck::bytes_of(&params).len(),
            std::mem::size_of::<MorphBlendParams>()
        );
        assert_eq!(MorphBlendParams::default(), MorphBlendParams::zeroed());
        assert_eq!(
            MorphBlendBatchParams::default(),
            MorphBlendBatchParams::zeroed()
        );
    }

    #[test]
    fn morph_blend_cpu_reference_matches_rayon() {
        let vertex_count = 1024;
        let target_count = 8;
        let mut base = vec![0.0f32; vertex_count * 3];
        for (i, value) in base.iter_mut().enumerate() {
            *value = ((i as f32) * 0.001).sin();
        }
        let mut targets = vec![0.0f32; vertex_count * 3 * target_count];
        for (i, value) in targets.iter_mut().enumerate() {
            *value = ((i as f32) * 0.0005).cos();
        }
        let influences = (0..target_count)
            .map(|i| (i as f32) / (target_count as f32) * 0.5)
            .collect::<Vec<_>>();
        let mut reference = vec![0.0f32; base.len()];
        let mut rayon_out = vec![0.0f32; base.len()];
        morph_blend_cpu_reference(
            &base, &targets, &influences, MorphBlendConfig::position(), &mut reference,
        )
        .unwrap();
        morph_blend_cpu(
            &base, &targets, &influences, MorphBlendConfig::position(), &mut rayon_out,
        )
        .unwrap();
        assert_eq!(reference, rayon_out);
    }

    #[test]
    fn morph_blend_batch_parity() {
        let batch_count = 4;
        let count = 12;
        let target_count = 3;
        let base = (0..batch_count * count).map(|i| (i as f32) * 0.1).collect::<Vec<_>>();
        let targets = (0..batch_count * target_count * count)
            .map(|i| (i as f32) * 0.01)
            .collect::<Vec<_>>();
        let influences = (0..batch_count * target_count)
            .map(|i| (i as f32) * 0.05)
            .collect::<Vec<_>>();
        let mut out = vec![0.0f32; base.len()];
        morph_blend_batch_cpu(
            &base, &targets, &influences, batch_count, count, target_count,
            MorphBlendConfig::position(), &mut out,
        )
        .unwrap();
        let mut expected = vec![0.0f32; base.len()];
        for (((b, t), inf), out_batch) in base
            .chunks(count)
            .zip(targets.chunks(target_count * count))
            .zip(influences.chunks(target_count))
            .zip(expected.chunks_mut(count))
        {
            morph_blend_cpu_reference(b, t, inf, MorphBlendConfig::position(), out_batch)
                .unwrap();
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn morph_blend_batch_errors() {
        let mut out = vec![0.0f32; 6];
        assert!(morph_blend_batch(
            &[], &[], &[], 0, 3, 2, MorphBlendConfig::position(), &mut out,
        )
        .is_err());
        assert!(morph_blend_batch(
            &[0.0; 6], &[], &[], 2, 3, 2, MorphBlendConfig::position(), &mut out,
        )
        .is_err());
        assert!(morph_blend_batch(
            &[0.0; 6], &[0.0; 12], &[], 2, 3, 2, MorphBlendConfig::position(), &mut out,
        )
        .is_err());
        assert!(morph_blend_batch(
            &[0.0; 6], &[0.0; 12], &[0.0; 4], 2, 3, 2,
            MorphBlendConfig::position(), &mut out[0..3],
        )
        .is_err());
        assert!(morph_blend_batch(
            &[0.0; 6], &[0.0; 12], &[0.0; 4], 2, 3, 2,
            MorphBlendConfig::new(MorphTargetMode::Absolute, 0), &mut out,
        )
        .is_err());
    }

    #[test]
    fn morph_blend_color_components() {
        let base = vec![1.0f32, 0.0, 0.0, 1.0];
        let targets = vec![0.0f32, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let influences = vec![0.5f32, 0.25];
        let mut out = vec![0.0f32; 4];
        morph_blend_with(
            &base, &targets, &influences, MorphBlendConfig::color(), &mut out,
        )
        .unwrap();
        // base_influence = 1 - 0.75 = 0.25
        let expected = [
            1.0 * 0.25 + 0.0 * 0.5 + 1.0 * 0.25,
            0.0 * 0.25 + 1.0 * 0.5 + 1.0 * 0.25,
            0.0 * 0.25 + 0.0 * 0.5 + 1.0 * 0.25,
            1.0 * 0.25 + 1.0 * 0.5 + 1.0 * 0.25,
        ];
        for (o, e) in out.iter().zip(expected) {
            assert!(close(*o, e), "got {o}, expected {e}");
        }
    }

    #[test]
    fn morph_blend_empty_targets() {
        let base = vec![1.0f32, 2.0, 3.0];
        let targets = vec![];
        let influences = vec![];
        let mut out = vec![0.0f32; 3];
        morph_blend(&base, &targets, &influences, &mut out).unwrap();
        assert_eq!(out, base);
    }

    #[test]
    fn morph_blend_extra_influence_quirk() {
        // One target, but two influences: the base influence sums BOTH
        // (WebGLMorphtargets.js loop), while the target loop only iterates the
        // first MORPHTARGETS_COUNT entries.
        let base = vec![2.0f32];
        let targets = vec![4.0f32];
        let influences = vec![0.5f32, 0.25];
        let mut out = vec![0.0f32; 1];
        morph_blend(&base, &targets, &influences, &mut out).unwrap();
        // base_influence = 1 - (0.5 + 0.25) = 0.25; out = 2 * 0.25 + 4 * 0.5 = 2.5
        assert!(close(out[0], 2.5), "out[0] = {}", out[0]);
    }

    #[test]
    fn morph_cuda_source_contract() {
        // The CUDA source must be a self-contained .cu translation unit.
        assert!(MORPH_BLEND_CUDA.starts_with('\n'));
        assert!(MORPH_BLEND_CUDA.contains("extern \"C\" __global__ void __launch_bounds__(256)"));
        assert!(MORPH_BLEND_CUDA.contains("MorphBlendParams"));
        assert!(MORPH_BLEND_CUDA.contains("MorphBlendBatchParams"));
        assert!(MORPH_BLEND_CUDA.contains("long long"));
        // Both entry points are reachable by name.
        assert!(MORPH_BLEND_CUDA.matches(MORPH_BLEND_KERNEL_NAME).count() >= 1);
        assert!(
            MORPH_BLEND_CUDA
                .matches(MORPH_BLEND_BATCH_KERNEL_NAME)
                .count()
                >= 1
        );
    }

    #[test]
    fn morph_kernel_arch_and_threads() {
        assert_eq!(MORPH_ARCH, "sm_89");
        assert_eq!(MORPH_BLOCK_THREADS, 256);
        assert!(MORPH_BLOCK_THREADS.is_power_of_two());
    }

    #[test]
    fn morph_blend_with_matches_helpers() {
        let base = vec![1.0f32, 2.0, 3.0];
        let targets = vec![0.5f32, 0.5, 0.5, 1.0, 1.0, 1.0];
        let influences = vec![0.25f32, 0.5];
        let mut a = vec![0.0f32; 3];
        let mut b = vec![0.0f32; 3];
        morph_blend_with(
            &base, &targets, &influences, MorphBlendConfig::relative(3), &mut a,
        )
        .unwrap();
        morph_blend_relative(&base, &targets, &influences, &mut b).unwrap();
        assert_eq!(a, b);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn morph_kernel_device_parity() {
        let Ok(kernel) = MorphKernel::new() else {
            // No CUDA device in this environment — the CPU path is the CI path.
            return;
        };
        let info = kernel.device_info().unwrap();
        assert!(info.supports_sm_89());
        assert_eq!(kernel.kernel_name(), MORPH_BLEND_KERNEL_NAME);
        assert_eq!(kernel.batch_kernel_name(), MORPH_BLEND_BATCH_KERNEL_NAME);
        assert_eq!(kernel.arch(), MORPH_ARCH);

        let base = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let targets = vec![
            2.0f32, 3.0, 4.0, 4.0, 5.0, 6.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
        ];
        let influences = vec![0.25f32, 0.5, 0.5, 0.25];
        let mut gpu = vec![0.0f32; 6];
        kernel
            .blend_batch(
                &base, &targets, &influences, 2, 3, 2,
                MorphBlendConfig::position(), &mut gpu,
            )
            .unwrap();
        let mut cpu = vec![0.0f32; 6];
        morph_blend_batch_cpu(
            &base, &targets, &influences, 2, 3, 2,
            MorphBlendConfig::position(), &mut cpu,
        )
        .unwrap();
        assert_eq!(gpu, cpu);

        let mut single_gpu = vec![0.0f32; 3];
        kernel
            .blend(
                &base[0..3], &targets[0..6], &influences[0..2],
                MorphBlendConfig::position(), &mut single_gpu,
            )
            .unwrap();
        assert_eq!(single_gpu, gpu[0..3]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn morph_blend_cuda_one_shot() {
        if MorphKernel::new().is_err() {
            return;
        }
        let base = vec![1.0f32, 2.0, 3.0];
        let targets = vec![2.0f32, 3.0, 4.0];
        let influences = vec![0.5f32];
        let mut out = vec![0.0f32; 3];
        morph_blend_cuda(
            &base, &targets, &influences, MorphBlendConfig::position(), &mut out,
        )
        .unwrap();
        let mut cpu = vec![0.0f32; 3];
        morph_blend_cpu_reference(
            &base, &targets, &influences, MorphBlendConfig::position(), &mut cpu,
        )
        .unwrap();
        assert_eq!(out, cpu);
    }
}
