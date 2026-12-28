//! Skeletal skinning, morph-target, instancing and batching nodes.
//!
//! 1:1 port of the upstream r188 accessor modules:
//!
//! | Upstream (r188)                   | Rust                                                                    |
//! | --------------------------------- | ----------------------------------------------------------------------- |
//! | `src/nodes/accessors/Skinning.js` | [`SkinningNode`], [`SkinningBuilder`], [`skinning`]                     |
//! | `src/nodes/accessors/Morph.js`    | [`MorphNode`], [`MorphBuilder`], [`morph`]                               |
//! | `src/nodes/accessors/Batch.js`    | [`BatchedMeshNode`], [`BatchedMeshBuilder`], [`batched_mesh`]            |
//! | `src/nodes/accessors/Instance.js` | [`InstancedMeshNode`], [`InstancedMeshBuilder`], [`instanced_mesh`]      |
//!
//! Each node is a self-contained description of one vertex-stage operation:
//!
//! * The CPU reference math ([`SkinningNode::skinned_position`],
//!   [`MorphNode::morphed_position`], [`InstancedMeshNode::instanced_position`],
//!   [`BatchedMeshNode::batched_position`], ...) is a literal transcription of
//!   the upstream JavaScript, so it can be tested without a GPU.
//! * [`SkinningNode::emit_wgsl`] and friends emit a standalone WGSL module
//!   that uses the frozen bind-group layout of CONTRACTS.md §9.4 and is
//!   validated with naga in the unit tests below.
//!
//! # v0.2.0 — full r188 accessor parity
//!
//! The v0.1.0 emitters covered the common path only. This module now ports the
//! remaining r188 branches:
//!
//! * **`computeSkinning`** (r188 `Skinning.js` lines 322-395) —
//!   [`SkinningNode::compute_skinned_position`] / [`SkinningNode::emit_compute_wgsl`].
//!   The compute-pass variant reads `position` / `skinIndex` / `skinWeight`
//!   from storage buffers instead of vertex attributes and *returns* the
//!   skinned position instead of assigning `positionLocal`.
//! * **Previous-frame data** (r188 `Skinning.js` lines 155-236, `Morph.js`
//!   lines 50-98) — [`SkinningNode::previous_skinned_position`],
//!   [`MorphNode::previous_morphed_position`]. Motion vectors need the
//!   previous-frame bone matrices / morph influences; an empty previous-frame
//!   list lazily seeds itself from the current frame, exactly like the
//!   upstream `setupPreviousBoneData` / `getPreviousMorphInfluences` WeakMaps.
//! * **`morphColor`** (r188 `Morph.js` lines 149-159) —
//!   [`MorphNode::morphed_color`] and the `morph_color` WGSL emitter,
//!   including the `hasColorAlpha` (`itemSize === 4`) branch.
//! * **Instanced morph** (r188 `Morph.js` lines 339-405) —
//!   [`MorphNode::is_instanced`] switches the influence source from the
//!   `morphTargetInfluences` uniform array to the per-instance `morphTexture`
//!   row layout (`row 0` = base influence, `row i + 1` = target `i`).
//!
//! # Numerical parity
//!
//! Upstream `OperatorNode` emits `matrix * scalar` as `scalar * matrix`
//! (WGSL has no matrix-scalar operator), so `boneMatX.mul(skinWeight.x)`
//! becomes `(skinWeight.x * boneMatX)`. The emitters below preserve that
//! evaluation order — `(weight * bone) * vertex` — rather than the
//! algebraically-equivalent `bone * (weight * vertex)`, because f32 rounding
//! differs.
//!
//! # Integration surface
//!
//! This module intentionally has no dependency on `node.rs` / `context.rs` /
//! `wgsl.rs` so that it compiles and tests green while the AST and emitter are
//! built in parallel. The emitted WGSL functions (`skin_position`,
//! `morph_position`, `instanced_position`, `batched_position`, ...) are the
//! integration surface: the AST emitter inlines them or references them by
//! name, and the CPU reference math is the golden source for parity tests.
//!
//! # Bind groups (CONTRACTS.md §9.4)
//!
//! ```text
//! @binding(2) @group(2) var<storage, read> instances: array<...>;       // instancing
//! @binding(3) @group(2) var<storage, read> bone_matrices: array<mat4x4<f32>>; // skinning
//! @binding(4) @group(2) var<storage, read> morph_targets: array<vec4<f32>>;   // morphing
//! ```

#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit, not `hypot`.
#![allow(clippy::suboptimal_flops)] // dot products must match the WGSL emission exactly.
#![allow(clippy::unreadable_literal)] // upstream constants are copied verbatim.

use std::fmt::Write as _;

use three_math::Matrix4;

use crate::validate::{NagaError, ValidatedShader, validate_wgsl};

/// Bind group index of the storage buffers (CONTRACTS.md §9.4).
pub const STORAGE_GROUP: u32 = 2;

/// `@binding(2) @group(2)`: per-instance matrices.
pub const INSTANCES_BINDING: u32 = 2;

/// `@binding(3) @group(2)`: skinning bone matrices (`array<mat4x4<f32>>`).
pub const BONE_MATRICES_BINDING: u32 = 3;

/// `@binding(4) @group(2)`: morph-target data (`array<vec4<f32>>`).
pub const MORPH_TARGETS_BINDING: u32 = 4;

/// `@binding(5) @group(2)`: compute-pass vertex data (`computeSkinning`).
///
/// **Extension** of CONTRACTS.md §9.4 (the frozen layout defines bindings
/// `0..=4`): the upstream `computeSkinning` TSL function (r188 `Skinning.js`
/// lines 322-395) reads `position` / `skinIndex` / `skinWeight` from storage
/// buffers instead of vertex attributes, so the standalone compute emitter
/// needs one more read-only storage binding. The array element is a
/// `ComputeVertex` struct (`vec4<f32>` position, `vec4<u32>` skin index,
/// `vec4<f32>` skin weight).
pub const COMPUTE_VERTEX_DATA_BINDING: u32 = 5;

/// `@binding(6) @group(2)`: compute-pass skinned-position output.
///
/// **Extension** of CONTRACTS.md §9.4: `array<vec4<f32>>` written by the
/// `computeSkinning` entry point (one `vec4<f32>` per vertex, `xyzw` =
/// skinned position + `1.0`).
pub const COMPUTE_OUTPUT_BINDING: u32 = 6;

// ---------------------------------------------------------------------------
// Private CPU-side math helpers.
//
// Every helper mirrors the corresponding WGSL operation operation-for-operation
// (column-major matrices, no perspective divide, no renormalization) so the
// CPU reference and the shader agree bit-for-bit on the same inputs.
// ---------------------------------------------------------------------------

/// Column-major `mat4x4<f32> * vec4<f32>` — no perspective divide.
#[inline]
fn mat4_mul_vec4(m: &Matrix4, v: [f32; 4]) -> [f32; 4] {
    let e = &m.elements;
    [
        e[0] * v[0] + e[4] * v[1] + e[8] * v[2] + e[12] * v[3],
        e[1] * v[0] + e[5] * v[1] + e[9] * v[2] + e[13] * v[3],
        e[2] * v[0] + e[6] * v[1] + e[10] * v[2] + e[14] * v[3],
        e[3] * v[0] + e[7] * v[1] + e[11] * v[2] + e[15] * v[3],
    ]
}

/// Column-major `mat4x4<f32> * mat4x4<f32>`.
#[inline]
fn mat4_mul_mat4(a: &Matrix4, b: &Matrix4) -> Matrix4 {
    let ae = &a.elements;
    let be = &b.elements;
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += ae[k * 4 + row] * be[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    Matrix4::from_array(&out)
}

/// Scalar multiplication `mat4x4<f32> * s` (component-wise).
#[inline]
fn mat4_scale_scalar(m: &Matrix4, s: f32) -> Matrix4 {
    let mut out = [0.0f32; 16];
    for (i, element) in m.elements.iter().enumerate() {
        out[i] = element * s;
    }
    Matrix4::from_array(&out)
}

/// Matrix addition `a + b` (component-wise).
#[inline]
fn mat4_add_mat4(a: &Matrix4, b: &Matrix4) -> Matrix4 {
    let mut out = [0.0f32; 16];
    for (i, (x, y)) in a.elements.iter().zip(b.elements.iter()).enumerate() {
        out[i] = x + y;
    }
    Matrix4::from_array(&out)
}

/// Extracts the upper-left 3x3 of a `mat4x4<f32>` as column-major columns.
#[inline]
fn mat3_columns(m: &Matrix4) -> [[f32; 3]; 3] {
    let e = &m.elements;
    [[e[0], e[1], e[2]], [e[4], e[5], e[6]], [e[8], e[9], e[10]]]
}

/// Column-major `mat3x3<f32> * vec3<f32>`.
#[inline]
fn mat3_mul_vec3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Inverse of a column-major 3x3 matrix via the cofactor/determinant method.
///
/// A singular matrix yields the identity: WGSL 2.0 (naga 31) has no
/// `inverse()` builtin, so the CPU reference must not produce NaN panics.
#[inline]
fn mat3_inverse(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[2][1] * m[1][2])
        - m[1][0] * (m[0][1] * m[2][2] - m[2][1] * m[0][2])
        + m[2][0] * (m[0][1] * m[1][2] - m[1][1] * m[0][2]);
    if det == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv_det = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[2][1] * m[1][2]) * inv_det,
            (m[2][1] * m[0][2] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * inv_det,
        ],
        [
            (m[2][0] * m[1][2] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[2][0] * m[0][2]) * inv_det,
            (m[1][0] * m[0][2] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * inv_det,
            (m[2][0] * m[0][1] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * inv_det,
        ],
    ]
}

/// Transpose of a column-major 3x3 matrix.
#[inline]
fn mat3_transpose(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// 3-component dot product.
#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3-component normalization; a zero-length vector stays zero (WGSL parity).
#[inline]
fn vec3_normalize(v: [f32; 3]) -> [f32; 3] {
    let len = vec3_dot(v, v).sqrt();
    if len == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let inv = 1.0 / len;
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Formats an `f32` as a WGSL float literal.
///
/// `Debug` formatting of finite `f32` values always produces a valid WGSL
/// literal (`1.0`, `0.1`, `1e-10`, `-0.0`). WGSL has no `inf`/`NaN` literals,
/// so those clamp to `±f32::MAX` / `0.0` to keep the emitted module valid.
#[inline]
fn wgsl_float(value: f32) -> String {
    if value.is_nan() {
        return "0.0".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 {
            "3.4028235e38".to_owned()
        } else {
            "-3.4028235e38".to_owned()
        };
    }
    format!("{value:?}")
}

/// Formats a `mat4x4<f32>` constructor expression from column-major elements.
#[inline]
fn wgsl_mat4_expr(m: &Matrix4) -> String {
    let elements = m
        .elements
        .iter()
        .map(|element| wgsl_float(*element))
        .collect::<Vec<_>>()
        .join(", ");
    format!("mat4x4<f32>({elements})")
}

/// Formats a `const` declaration holding a `mat4x4<f32>`.
#[inline]
fn wgsl_mat4_const(name: &str, m: &Matrix4) -> String {
    format!("const {name}: mat4x4<f32> = {};\n", wgsl_mat4_expr(m))
}

/// Formats a `const` declaration holding an `array<mat4x4<f32>, N>`.
///
/// Used for the previous-frame bone matrices (upstream
/// `skeleton.previousBoneMatrices` / `previousBoneTexture`), which are
/// immutable for the duration of one emitted module.
#[inline]
fn wgsl_mat4_array_const(name: &str, matrices: &[Matrix4]) -> String {
    let count = matrices.len();
    let expressions = matrices
        .iter()
        .map(wgsl_mat4_expr)
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "const {name}: array<mat4x4<f32>, {count}> = array<mat4x4<f32>, {count}>({expressions});\n"
    )
}

/// Formats a `const` declaration holding an `array<f32, N>`.
#[inline]
fn wgsl_f32_array_const(name: &str, values: &[f32]) -> String {
    let count = values.len();
    let expressions = values
        .iter()
        .map(|value| wgsl_float(*value))
        .collect::<Vec<_>>()
        .join(", ");
    format!("const {name}: array<f32, {count}> = array<f32, {count}>({expressions});\n")
}

/// The shared vertex-output struct + entry-point prologue emitted by every node.
const VERTEX_OUT_WGSL: &str = r"struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_position: vec3<f32>,
};
";

/// Vertex-output struct used when `needs_previous_data` is set.
///
/// `@location(3)` carries the previous-frame local position (upstream
/// `positionPrevious`), which the velocity / motion-vector node reads.
const VERTEX_OUT_PREVIOUS_WGSL: &str = r"struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_position: vec3<f32>,
    @location(3) previous_position: vec3<f32>,
};
";

// ---------------------------------------------------------------------------
// SkinningNode — 1:1 port of r188 `src/nodes/accessors/Skinning.js`.
// ---------------------------------------------------------------------------

/// Skeletal skinning node.
///
/// 1:1 port of `getSkinnedPosition` / `getSkinnedNormalAndTangent` from r188
/// `Skinning.js`. The bone matrices are read from `@binding(3) @group(2)`
/// (`bone_matrices: array<mat4x4<f32>>`, CONTRACTS.md §9.4). The bind matrix
/// and its inverse are per-object values (upstream
/// `reference('bindMatrix', 'mat4')` / `reference('bindMatrixInverse', 'mat4')`).
///
/// ```rust
/// use three_math::Matrix4;
/// use three_tsl::skinning_nodes::SkinningNode;
///
/// let node = SkinningNode {
///     bone_matrices: vec![Matrix4::make_translation(10.0, 20.0, 30.0)],
///     ..Default::default()
/// };
/// let position = node.skinned_position(
///     [1.0, 2.0, 3.0],
///     [0, 0, 0, 0],
///     [1.0, 0.0, 0.0, 0.0],
/// );
/// assert_eq!(position, [11.0, 22.0, 33.0]);
/// ```
#[derive(Clone, Debug)]
pub struct SkinningNode {
    /// Name of the `vec4<u32>` skin-index vertex attribute (upstream `skinIndex`).
    pub skin_index_attribute: String,
    /// Name of the `vec4<f32>` skin-weight vertex attribute (upstream `skinWeight`).
    pub skin_weight_attribute: String,
    /// Per-object bind matrix (upstream `reference('bindMatrix', 'mat4')`).
    pub bind_matrix: Matrix4,
    /// Per-object inverse bind matrix (upstream `reference('bindMatrixInverse', 'mat4')`).
    pub bind_matrix_inverse: Matrix4,
    /// Bone matrices uploaded to `@binding(3) @group(2)`.
    pub bone_matrices: Vec<Matrix4>,
    /// Previous-frame bone matrices (upstream `skeleton.previousBoneMatrices`).
    ///
    /// An empty list means "no previous frame yet": the upstream
    /// `setupPreviousBoneData` lazily seeds `previousBoneMatrices` from
    /// `boneMatrices` on first use, so [`SkinningNode::previous_skinned_position`]
    /// falls back to [`SkinningNode::bone_matrices`].
    pub previous_bone_matrices: Vec<Matrix4>,
    /// Previous-frame inverse bind matrix (upstream
    /// `getPreviousBindMatrixInverseNode`).
    ///
    /// `None` means "same as [`SkinningNode::bind_matrix_inverse`]" — the
    /// first-frame behaviour of the upstream `_bindMatrices` WeakMap, which
    /// seeds `previousBindMatrixInverse` from `object.bindMatrixInverse`.
    pub previous_bind_matrix_inverse: Option<Matrix4>,
    /// Whether the geometry provides a `normal` attribute (upstream
    /// `builder.hasGeometryAttribute('normal')`).
    pub has_normal: bool,
    /// Whether the geometry provides a `tangent` attribute (upstream
    /// `builder.hasGeometryAttribute('tangent')`).
    pub has_tangent: bool,
    /// Whether motion vectors need the previous-frame skinned position
    /// (upstream `builder.needsPreviousData()`).
    pub needs_previous_data: bool,
}

impl Default for SkinningNode {
    /// The identity skinning node: upstream attribute names, identity bind
    /// matrices, no bone matrices, `has_normal = true`.
    fn default() -> Self {
        Self {
            skin_index_attribute: "skinIndex".to_owned(),
            skin_weight_attribute: "skinWeight".to_owned(),
            bind_matrix: Matrix4::IDENTITY,
            bind_matrix_inverse: Matrix4::IDENTITY,
            bone_matrices: Vec::new(),
            previous_bone_matrices: Vec::new(),
            previous_bind_matrix_inverse: None,
            has_normal: true,
            has_tangent: false,
            needs_previous_data: false,
        }
    }
}

impl SkinningNode {
    /// Creates a node with identity bind matrices, no bone matrices and the
    /// upstream default attribute names (`skinIndex`, `skinWeight`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the bone matrix for `index`, clamped into [`SkinningNode::bone_matrices`].
    ///
    /// An empty [`SkinningNode::bone_matrices`] yields the identity (no
    /// skinning). Out-of-range indices clamp to the last bone — WGSL leaves
    /// out-of-range reads undefined, so the CPU reference must not panic.
    #[must_use]
    pub fn bone_matrix(&self, index: u32) -> Matrix4 {
        Self::matrix_at(&self.bone_matrices, index)
    }

    /// Returns `matrices[index]`, clamped into `matrices`.
    ///
    /// An empty slice yields the identity. Out-of-range indices clamp to the
    /// last matrix — WGSL leaves out-of-range reads undefined, so the CPU
    /// reference must not panic.
    #[inline]
    fn matrix_at(matrices: &[Matrix4], index: u32) -> Matrix4 {
        if matrices.is_empty() {
            return Matrix4::IDENTITY;
        }
        let i = (index as usize).min(matrices.len() - 1);
        matrices[i]
    }

    /// Resolves the previous-frame bone matrix list.
    ///
    /// Upstream `setupPreviousBoneData` lazily seeds
    /// `skeleton.previousBoneMatrices` from `skeleton.boneMatrices`, so an
    /// empty [`SkinningNode::previous_bone_matrices`] falls back to
    /// [`SkinningNode::bone_matrices`].
    #[inline]
    fn previous_bone_matrices_slice(&self) -> &[Matrix4] {
        if self.previous_bone_matrices.is_empty() {
            &self.bone_matrices
        } else {
            &self.previous_bone_matrices
        }
    }

    /// Resolves the previous-frame inverse bind matrix.
    ///
    /// `None` falls back to [`SkinningNode::bind_matrix_inverse`] (the
    /// first-frame behaviour of the upstream `_bindMatrices` WeakMap).
    #[inline]
    fn previous_bind_matrix_inverse_value(&self) -> Matrix4 {
        self.previous_bind_matrix_inverse
            .unwrap_or(self.bind_matrix_inverse)
    }

    /// Shared implementation of [`SkinningNode::skinned_position`],
    /// [`SkinningNode::previous_skinned_position`] and
    /// [`SkinningNode::compute_skinned_position`].
    #[inline]
    fn skinned_position_with(
        bone_matrices: &[Matrix4],
        bind_matrix: &Matrix4,
        bind_matrix_inverse: &Matrix4,
        position: [f32; 3],
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> [f32; 3] {
        let bone_mat_x = Self::matrix_at(bone_matrices, skin_index[0]);
        let bone_mat_y = Self::matrix_at(bone_matrices, skin_index[1]);
        let bone_mat_z = Self::matrix_at(bone_matrices, skin_index[2]);
        let bone_mat_w = Self::matrix_at(bone_matrices, skin_index[3]);

        let skin_vertex = mat4_mul_vec4(bind_matrix, [position[0], position[1], position[2], 1.0]);

        // (boneMat * weight) * skinVertex — the upstream evaluation order.
        let mut skinned = [0.0f32; 4];
        for (bone, weight) in [
            (&bone_mat_x, skin_weight[0]),
            (&bone_mat_y, skin_weight[1]),
            (&bone_mat_z, skin_weight[2]),
            (&bone_mat_w, skin_weight[3]),
        ] {
            let scaled = mat4_scale_scalar(bone, weight);
            let term = mat4_mul_vec4(&scaled, skin_vertex);
            for (accumulator, value) in skinned.iter_mut().zip(term) {
                *accumulator += value;
            }
        }

        let out = mat4_mul_vec4(bind_matrix_inverse, skinned);
        [out[0], out[1], out[2]]
    }

    /// CPU reference for `getSkinnedPosition` (r188 `Skinning.js` lines 89-109).
    ///
    /// ```text
    /// boneMatX = boneMatrices[skinIndex.x]  (same for Y, Z, W)
    /// skinVertex = bindMatrix * position
    /// skinned = boneMatX * skinWeight.x * skinVertex
    ///         + boneMatY * skinWeight.y * skinVertex
    ///         + boneMatZ * skinWeight.z * skinVertex
    ///         + boneMatW * skinWeight.w * skinVertex
    /// return (bindMatrixInverse * skinned).xyz
    /// ```
    #[must_use]
    pub fn skinned_position(
        &self,
        position: [f32; 3],
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> [f32; 3] {
        Self::skinned_position_with(
            &self.bone_matrices,
            &self.bind_matrix,
            &self.bind_matrix_inverse,
            position,
            skin_index,
            skin_weight,
        )
    }

    /// CPU reference for the previous-frame branch of `skinning` (r188
    /// `Skinning.js` lines 283-292):
    ///
    /// ```text
    /// getSkinnedPosition(
    ///     previousBoneMatricesNode, positionPrevious,
    ///     bindMatrixNode, previousBindMatrixInverseNode,
    ///     skinIndexNode, skinWeightNode,
    /// )
    /// ```
    ///
    /// The bind matrix is the *current* one; only the bone matrices and the
    /// inverse bind matrix come from the previous frame.
    #[must_use]
    pub fn previous_skinned_position(
        &self,
        position: [f32; 3],
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> [f32; 3] {
        Self::skinned_position_with(
            self.previous_bone_matrices_slice(),
            &self.bind_matrix,
            &self.previous_bind_matrix_inverse_value(),
            position,
            skin_index,
            skin_weight,
        )
    }

    /// CPU reference for `computeSkinning` (r188 `Skinning.js` lines 322-395).
    ///
    /// The compute-pass variant reads `position` / `skinIndex` / `skinWeight`
    /// from storage buffers instead of vertex attributes and *returns* the
    /// skinned position instead of assigning `positionLocal`; the math is
    /// identical to [`SkinningNode::skinned_position`].
    #[must_use]
    pub fn compute_skinned_position(
        &self,
        position: [f32; 3],
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> [f32; 3] {
        self.skinned_position(position, skin_index, skin_weight)
    }

    /// CPU reference for `getSkinnedNormalAndTangent` (r188 `Skinning.js`
    /// lines 123-148).
    ///
    /// ```text
    /// skinMatrix = skinWeight.x * boneMatX + skinWeight.y * boneMatY
    ///            + skinWeight.z * boneMatZ + skinWeight.w * boneMatW
    /// skinMatrix = bindMatrixInverse * skinMatrix * bindMatrix
    /// skinMatrix3 = mat3(skinMatrix)
    /// skinNormal = skinMatrix3 * normal
    /// skinTangent = skinMatrix3 * tangent
    /// ```
    #[must_use]
    pub fn skinned_normal_and_tangent(
        &self,
        normal: [f32; 3],
        tangent: Option<[f32; 3]>,
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> ([f32; 3], Option<[f32; 3]>) {
        let bone_mat_x = self.bone_matrix(skin_index[0]);
        let bone_mat_y = self.bone_matrix(skin_index[1]);
        let bone_mat_z = self.bone_matrix(skin_index[2]);
        let bone_mat_w = self.bone_matrix(skin_index[3]);

        let mut skin_matrix = mat4_scale_scalar(&bone_mat_x, skin_weight[0]);
        skin_matrix = mat4_add_mat4(
            &skin_matrix,
            &mat4_scale_scalar(&bone_mat_y, skin_weight[1]),
        );
        skin_matrix = mat4_add_mat4(
            &skin_matrix,
            &mat4_scale_scalar(&bone_mat_z, skin_weight[2]),
        );
        skin_matrix = mat4_add_mat4(
            &skin_matrix,
            &mat4_scale_scalar(&bone_mat_w, skin_weight[3]),
        );

        let conjugated = mat4_mul_mat4(
            &mat4_mul_mat4(&self.bind_matrix_inverse, &skin_matrix),
            &self.bind_matrix,
        );
        let skin_matrix3 = mat3_columns(&conjugated);

        let skin_normal = mat3_mul_vec3(&skin_matrix3, normal);
        let skin_tangent = tangent.map(|tangent| mat3_mul_vec3(&skin_matrix3, tangent));
        (skin_normal, skin_tangent)
    }

    /// Convenience wrapper around [`SkinningNode::skinned_normal_and_tangent`]
    /// that returns only the skinned normal.
    #[must_use]
    pub fn skinned_normal(
        &self,
        normal: [f32; 3],
        skin_index: [u32; 4],
        skin_weight: [f32; 4],
    ) -> [f32; 3] {
        self.skinned_normal_and_tangent(normal, None, skin_index, skin_weight)
            .0
    }

    /// Emits the shared bind-group declarations, bind-matrix constants and
    /// skinning helper functions (no entry point).
    ///
    /// Shared by [`SkinningNode::emit_wgsl`] and
    /// [`SkinningNode::emit_compute_wgsl`] so both modules expose the same
    /// `skin_position` / `skin_normal` / `skin_tangent` integration surface.
    fn emit_helpers(&self, wgsl: &mut String) {
        wgsl.push_str(
            "// three-tsl SkinningNode — 1:1 port of Three.js r188 `src/nodes/accessors/Skinning.js`\n",
        );
        wgsl.push_str("// BindGroup 2: storage (vertex/index/instance data) — CONTRACTS.md §9.4\n");
        wgsl.write_fmt(format_args!("@binding({BONE_MATRICES_BINDING}) @group({STORAGE_GROUP}) var<storage, read> bone_matrices: array<mat4x4<f32>>;\n\n")).expect("writing to a String is infallible");
        wgsl.push_str(&wgsl_mat4_const("BIND_MATRIX", &self.bind_matrix));
        wgsl.push('\n');
        wgsl.push_str(&wgsl_mat4_const(
            "BIND_MATRIX_INVERSE",
            &self.bind_matrix_inverse,
        ));
        wgsl.push('\n');
        if self.needs_previous_data {
            // Upstream `setupPreviousBoneData` seeds `previousBoneMatrices`
            // from `boneMatrices` on first use; an empty list therefore
            // reuses the current-frame storage buffer.
            if self.previous_bone_matrices.is_empty() {
                Self::emit_previous_position(wgsl, "bone_matrices[{index}]");
            } else {
                wgsl.push_str(&wgsl_mat4_array_const(
                    "PREVIOUS_BONE_MATRICES",
                    &self.previous_bone_matrices,
                ));
                wgsl.push('\n');
                Self::emit_previous_position(wgsl, "PREVIOUS_BONE_MATRICES[{index}]");
            }
            wgsl.push_str(&wgsl_mat4_const(
                "PREVIOUS_BIND_MATRIX_INVERSE",
                &self.previous_bind_matrix_inverse_value(),
            ));
            wgsl.push('\n');
        }
        wgsl.push_str(SKIN_POSITION_WGSL);
        if self.has_normal {
            wgsl.push('\n');
            wgsl.push_str(SKIN_NORMAL_WGSL);
        }
        if self.has_tangent {
            wgsl.push('\n');
            wgsl.push_str(SKIN_TANGENT_WGSL);
        }
    }

    /// Emits `skin_previous_position`, indexing `bone_matrix_expr` (a
    /// `format!` template with an `{index}` placeholder, e.g.
    /// `bone_matrices[{index}]` or `PREVIOUS_BONE_MATRICES[{index}]`).
    ///
    /// 1:1 port of the previous-frame branch of r188 `Skinning.js`
    /// (lines 283-292): `getSkinnedPosition(previousBoneMatricesNode,
    /// positionPrevious, bindMatrixNode, previousBindMatrixInverseNode,
    /// skinIndexNode, skinWeightNode)`.
    fn emit_previous_position(wgsl: &mut String, bone_matrix_expr: &str) {
        let bone_mat_x = bone_matrix_expr.replace("{index}", "skin_index.x");
        let bone_mat_y = bone_matrix_expr.replace("{index}", "skin_index.y");
        let bone_mat_z = bone_matrix_expr.replace("{index}", "skin_index.z");
        let bone_mat_w = bone_matrix_expr.replace("{index}", "skin_index.w");
        wgsl.write_fmt(format_args!(
            r"fn skin_previous_position(position: vec3<f32>, skin_index: vec4<u32>, skin_weight: vec4<f32>) -> vec3<f32> {{
    let bone_mat_x = {bone_mat_x};
    let bone_mat_y = {bone_mat_y};
    let bone_mat_z = {bone_mat_z};
    let bone_mat_w = {bone_mat_w};
    let skin_vertex = BIND_MATRIX * vec4<f32>(position, 1.0);
    let skinned = (skin_weight.x * bone_mat_x) * skin_vertex
        + (skin_weight.y * bone_mat_y) * skin_vertex
        + (skin_weight.z * bone_mat_z) * skin_vertex
        + (skin_weight.w * bone_mat_w) * skin_vertex;
    return (PREVIOUS_BIND_MATRIX_INVERSE * skinned).xyz;
}}
"
        ))
        .expect("writing to a String is infallible");
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The module declares the frozen `@binding(3) @group(2)` bone-matrix
    /// storage buffer, embeds the bind matrices as `const` values, and defines
    /// `skin_position`, `skin_normal` (when [`SkinningNode::has_normal`]) and
    /// `skin_tangent` (when [`SkinningNode::has_tangent`]) plus a `@vertex`
    /// smoke-test entry point.
    ///
    /// When [`SkinningNode::needs_previous_data`] is set, the module also
    /// defines `skin_previous_position` and the entry point writes it to
    /// `@location(3)` (upstream `positionPrevious`).
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        self.emit_helpers(&mut wgsl);
        wgsl.push('\n');
        if self.needs_previous_data {
            wgsl.push_str(VERTEX_OUT_PREVIOUS_WGSL);
            wgsl.push_str(
                r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @location(1) skin_index: vec4<u32>,
    @location(2) skin_weight: vec4<f32>,
) -> VertexOut {
    var out: VertexOut;
    let p = skin_position(position, skin_index, skin_weight);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    out.previous_position = skin_previous_position(position, skin_index, skin_weight);
    return out;
}
",
            );
        } else {
            wgsl.push_str(VERTEX_OUT_WGSL);
            wgsl.push_str(
                r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @location(1) skin_index: vec4<u32>,
    @location(2) skin_weight: vec4<f32>,
) -> VertexOut {
    var out: VertexOut;
    let p = skin_position(position, skin_index, skin_weight);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    return out;
}
",
            );
        }
        wgsl
    }

    /// Emits a standalone, naga-validatable WGSL **compute** module
    /// implementing the upstream `computeSkinning` variant (r188 `Skinning.js`
    /// lines 322-395).
    ///
    /// The module declares the frozen `@binding(3) @group(2)` bone-matrix
    /// storage buffer plus a documented **extension** of CONTRACTS.md §9.4:
    /// `@binding(5) @group(2)` read-only `ComputeVertex` data and
    /// `@binding(6) @group(2)` read-write skinned-position output. The
    /// `@compute @workgroup_size(64)` entry point skinning one vertex per
    /// invocation and returns nothing (the result is written to
    /// `output_positions`), matching the upstream `toPosition` assignment.
    #[must_use]
    pub fn emit_compute_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl SkinningNode — computeSkinning (r188 `src/nodes/accessors/Skinning.js` lines 322-395)\n",
        );
        self.emit_helpers(&mut wgsl);
        wgsl.write_fmt(format_args!(
            r"
struct ComputeVertex {{
    position: vec4<f32>,
    skin_index: vec4<u32>,
    skin_weight: vec4<f32>,
}};

@binding({COMPUTE_VERTEX_DATA_BINDING}) @group({STORAGE_GROUP}) var<storage, read> vertex_data: array<ComputeVertex>;
@binding({COMPUTE_OUTPUT_BINDING}) @group({STORAGE_GROUP}) var<storage, read_write> output_positions: array<vec4<f32>>;

fn compute_skin_position(position: vec3<f32>, skin_index: vec4<u32>, skin_weight: vec4<f32>) -> vec3<f32> {{
    return skin_position(position, skin_index, skin_weight);
}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {{
    let index = global_id.x;
    if (index >= arrayLength(&output_positions)) {{
        return;
    }}
    let vertex = vertex_data[index];
    let p = compute_skin_position(vertex.position.xyz, vertex.skin_index, vertex.skin_weight);
    output_positions[index] = vec4<f32>(p, 1.0);
}}
"
        ))
        .expect("writing to a String is infallible");
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }

    /// Emits the compute-pass WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate_compute(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_compute_wgsl())
    }
}

/// Builder for [`SkinningNode`] — the Rust counterpart of the upstream
/// `skinning(skinnedMesh)` TSL function (r188 `Skinning.js` lines 246-311).
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct SkinningBuilder {
    node: SkinningNode,
}

impl SkinningBuilder {
    /// Sets the `vec4<u32>` skin-index attribute name (default `skinIndex`).
    pub fn skin_index_attribute(mut self, name: &str) -> Self {
        name.clone_into(&mut self.node.skin_index_attribute);
        self
    }

    /// Sets the `vec4<f32>` skin-weight attribute name (default `skinWeight`).
    pub fn skin_weight_attribute(mut self, name: &str) -> Self {
        name.clone_into(&mut self.node.skin_weight_attribute);
        self
    }

    /// Sets the per-object bind matrix (default identity).
    pub fn bind_matrix(mut self, matrix: Matrix4) -> Self {
        self.node.bind_matrix = matrix;
        self
    }

    /// Sets the per-object inverse bind matrix (default identity).
    pub fn bind_matrix_inverse(mut self, matrix: Matrix4) -> Self {
        self.node.bind_matrix_inverse = matrix;
        self
    }

    /// Sets the bone matrices uploaded to `@binding(3) @group(2)`.
    pub fn bone_matrices(mut self, bones: Vec<Matrix4>) -> Self {
        self.node.bone_matrices = bones;
        self
    }

    /// Sets the previous-frame bone matrices (upstream
    /// `skeleton.previousBoneMatrices`).
    ///
    /// An empty list (the default) lazily seeds itself from
    /// [`SkinningBuilder::bone_matrices`], matching the upstream
    /// `setupPreviousBoneData` WeakMap.
    pub fn previous_bone_matrices(mut self, bones: Vec<Matrix4>) -> Self {
        self.node.previous_bone_matrices = bones;
        self
    }

    /// Sets the previous-frame inverse bind matrix (upstream
    /// `getPreviousBindMatrixInverseNode`).
    ///
    /// `None` (the default) falls back to
    /// [`SkinningBuilder::bind_matrix_inverse`].
    pub fn previous_bind_matrix_inverse(mut self, matrix: Option<Matrix4>) -> Self {
        self.node.previous_bind_matrix_inverse = matrix;
        self
    }

    /// Sets whether the geometry provides a `normal` attribute (default `true`).
    pub fn has_normal(mut self, value: bool) -> Self {
        self.node.has_normal = value;
        self
    }

    /// Sets whether the geometry provides a `tangent` attribute (default `false`).
    pub fn has_tangent(mut self, value: bool) -> Self {
        self.node.has_tangent = value;
        self
    }

    /// Sets whether motion vectors need the previous-frame skinned position.
    pub fn needs_previous_data(mut self, value: bool) -> Self {
        self.node.needs_previous_data = value;
        self
    }

    /// Builds the [`SkinningNode`].
    #[must_use]
    pub fn build(self) -> SkinningNode {
        self.node
    }
}

/// Creates a [`SkinningBuilder`] with the upstream defaults.
///
/// Counterpart of the r188 `skinning(skinnedMesh)` TSL function.
pub fn skinning() -> SkinningBuilder {
    SkinningBuilder::default()
}

const SKIN_POSITION_WGSL: &str = r"fn skin_position(position: vec3<f32>, skin_index: vec4<u32>, skin_weight: vec4<f32>) -> vec3<f32> {
    let bone_mat_x = bone_matrices[skin_index.x];
    let bone_mat_y = bone_matrices[skin_index.y];
    let bone_mat_z = bone_matrices[skin_index.z];
    let bone_mat_w = bone_matrices[skin_index.w];
    let skin_vertex = BIND_MATRIX * vec4<f32>(position, 1.0);
    let skinned = (skin_weight.x * bone_mat_x) * skin_vertex
        + (skin_weight.y * bone_mat_y) * skin_vertex
        + (skin_weight.z * bone_mat_z) * skin_vertex
        + (skin_weight.w * bone_mat_w) * skin_vertex;
    return (BIND_MATRIX_INVERSE * skinned).xyz;
}
";

const SKIN_NORMAL_WGSL: &str = r"fn skin_normal(normal: vec3<f32>, skin_index: vec4<u32>, skin_weight: vec4<f32>) -> vec3<f32> {
    let bone_mat_x = bone_matrices[skin_index.x];
    let bone_mat_y = bone_matrices[skin_index.y];
    let bone_mat_z = bone_matrices[skin_index.z];
    let bone_mat_w = bone_matrices[skin_index.w];
    var skin_matrix = skin_weight.x * bone_mat_x
        + skin_weight.y * bone_mat_y
        + skin_weight.z * bone_mat_z
        + skin_weight.w * bone_mat_w;
    skin_matrix = BIND_MATRIX_INVERSE * skin_matrix * BIND_MATRIX;
    let skin_matrix3 = mat3x3<f32>(skin_matrix[0].xyz, skin_matrix[1].xyz, skin_matrix[2].xyz);
    return skin_matrix3 * normal;
}
";

const SKIN_TANGENT_WGSL: &str = r"fn skin_tangent(tangent: vec3<f32>, skin_index: vec4<u32>, skin_weight: vec4<f32>) -> vec3<f32> {
    let bone_mat_x = bone_matrices[skin_index.x];
    let bone_mat_y = bone_matrices[skin_index.y];
    let bone_mat_z = bone_matrices[skin_index.z];
    let bone_mat_w = bone_matrices[skin_index.w];
    var skin_matrix = skin_weight.x * bone_mat_x
        + skin_weight.y * bone_mat_y
        + skin_weight.z * bone_mat_z
        + skin_weight.w * bone_mat_w;
    skin_matrix = BIND_MATRIX_INVERSE * skin_matrix * BIND_MATRIX;
    let skin_matrix3 = mat3x3<f32>(skin_matrix[0].xyz, skin_matrix[1].xyz, skin_matrix[2].xyz);
    return skin_matrix3 * tangent;
}
";

// ---------------------------------------------------------------------------
// MorphNode — 1:1 port of r188 `src/nodes/accessors/Morph.js`.
// ---------------------------------------------------------------------------

/// Morph-target blending node.
///
/// 1:1 port of `getMorph` / `morphReference` / `morphColor` from r188
/// `Morph.js`. The per-vertex morph data is read from `@binding(4) @group(2)`
/// (`morph_targets: array<vec4<f32>>`, CONTRACTS.md §9.4), laid out exactly
/// like the upstream `DataArrayTexture`: target `t` occupies
/// `width * height` consecutive vec4s, and vertex `v`'s `offset`-th vec4
/// (0 = position, 1 = normal, 2 = color) lives at
/// `t * width * height + v * vertex_data_count + offset`.
#[derive(Clone, Debug)]
pub struct MorphNode {
    /// `geometry.morphTargetsRelative` — when `true` the base influence is `1`.
    pub morph_targets_relative: bool,
    /// Per-target animation influences (`mesh.morphTargetInfluences`).
    pub influences: Vec<f32>,
    /// Base vertex position (upstream `positionLocal`).
    pub position: [f32; 3],
    /// Base vertex normal (upstream `normalLocal`; defaults to `(0, 1, 0)`).
    pub normal: [f32; 3],
    /// Per-target position deltas (absolute values when `morph_targets_relative`).
    pub morph_positions: Vec<[f32; 3]>,
    /// Per-target normal deltas.
    pub morph_normals: Vec<[f32; 3]>,
    /// Whether the geometry provides morph colors (upstream `hasMorphColors`,
    /// `builder.material.vertexColors === true && geometry.morphAttributes.color !== undefined`).
    pub has_color: bool,
    /// Per-target color deltas (RGBA; upstream `morphAttributes.color`).
    pub morph_colors: Vec<[f32; 4]>,
    /// Whether the color morph targets carry alpha (upstream `hasColorAlpha`,
    /// `geometry.morphAttributes.color[0].itemSize === 4`).
    ///
    /// When `false` the upstream `morphColor` preserves `color.a` and only
    /// accumulates `morphColorSum.rgb`.
    pub has_color_alpha: bool,
    /// Vertex index used by the WGSL texel-address computation.
    pub vertex_index: u32,
    /// Width of the morph-target data array (upstream `size.width`).
    pub width: u32,
    /// Height of the morph-target data array (upstream `size.height`).
    pub height: u32,
    /// Number of vec4 slots per vertex (1 = position, 2 = +normal, 3 = +color).
    pub vertex_data_count: u32,
    /// Whether the geometry provides morph normals (upstream `hasMorphNormals`,
    /// `geometry.hasAttribute('normal') && geometry.morphAttributes.normal !== undefined`).
    pub has_normal: bool,
    /// Whether the mesh is instanced (upstream `mesh.isInstancedMesh`).
    ///
    /// Instanced meshes read the per-instance influences from
    /// [`MorphNode::instance_influences`] — the upstream `mesh.morphTexture`
    /// row layout (`row 0` = base influence, `row i + 1` = target `i`,
    /// column = instance index) — instead of [`MorphNode::influences`].
    pub is_instanced: bool,
    /// Instance index (upstream `instanceIndex`), used when `is_instanced`.
    pub instance_index: u32,
    /// Per-instance morph influences, laid out exactly like the upstream
    /// `mesh.morphTexture`: row 0 holds the base influence and rows
    /// `1..=morph_targets_count` hold the per-target influences, column
    /// `instance_index`. Flattened as `instance_index * (count + 1) + row`.
    pub instance_influences: Vec<f32>,
    /// Whether motion vectors need the previous-frame morphed position
    /// (upstream `builder.needsPreviousData()`).
    pub needs_previous_data: bool,
    /// Previous-frame morph influences (upstream `getPreviousMorphInfluences`).
    ///
    /// An empty list means "no previous frame yet": the upstream WeakMap
    /// seeds `previous` from a copy of `morphTargetInfluences` on first use,
    /// so [`MorphNode::previous_morphed_position`] falls back to
    /// [`MorphNode::influences`].
    pub previous_influences: Vec<f32>,
    /// Previous-frame per-instance morph influences (upstream
    /// `getPreviousMorphTexture`). An empty list falls back to
    /// [`MorphNode::instance_influences`].
    pub previous_instance_influences: Vec<f32>,
}

impl Default for MorphNode {
    /// The identity morph: no targets, no influences, base normal `(0, 1, 0)`.
    fn default() -> Self {
        Self {
            morph_targets_relative: false,
            influences: Vec::new(),
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            morph_positions: Vec::new(),
            morph_normals: Vec::new(),
            has_color: false,
            morph_colors: Vec::new(),
            has_color_alpha: false,
            vertex_index: 0,
            width: 0,
            height: 0,
            vertex_data_count: 1,
            has_normal: false,
            is_instanced: false,
            instance_index: 0,
            instance_influences: Vec::new(),
            needs_previous_data: false,
            previous_influences: Vec::new(),
            previous_instance_influences: Vec::new(),
        }
    }
}

impl MorphNode {
    /// Creates the identity morph node (see [`MorphNode::default`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Upstream `getBaseInfluence` (r188 `Morph.js` lines 31-41).
    ///
    /// Returns `1` when `morph_targets_relative` is `true`, otherwise
    /// `1 - sum(influences)`.
    #[must_use]
    pub fn base_influence(&self) -> f32 {
        Self::base_influence_of(&self.influences, self.morph_targets_relative)
    }

    /// Upstream `getBaseInfluence` for an explicit influence slice.
    #[inline]
    fn base_influence_of(influences: &[f32], morph_targets_relative: bool) -> f32 {
        if morph_targets_relative {
            return 1.0;
        }
        let sum: f32 = influences.iter().sum();
        1.0 - sum
    }

    /// Resolves the per-target influence slice for the current mesh kind.
    ///
    /// Regular meshes return [`MorphNode::influences`]; instanced meshes
    /// return rows `1..=count` of the [`MorphNode::instance_index`] column of
    /// [`MorphNode::instance_influences`] (upstream `mesh.morphTexture`).
    /// When the instanced data is missing, the regular influences are used.
    #[must_use]
    pub fn resolved_influences(&self) -> Vec<f32> {
        if self.is_instanced {
            let count = self.influences.len();
            let stride = count + 1;
            let start = (self.instance_index as usize)
                .saturating_mul(stride)
                .saturating_add(1);
            let end = start.saturating_add(count);
            match self.instance_influences.get(start..end) {
                Some(slice) => slice.to_vec(),
                None => self.influences.clone(),
            }
        } else {
            self.influences.clone()
        }
    }

    /// Resolves the base influence for the current mesh kind.
    ///
    /// Regular meshes use [`MorphNode::base_influence`]; instanced meshes read
    /// row 0 of the [`MorphNode::instance_index`] column (upstream
    /// `textureLoad(mesh.morphTexture, ivec2(0, instanceIndex)).r`).
    #[must_use]
    pub fn resolved_base_influence(&self) -> f32 {
        if self.is_instanced {
            let stride = self.influences.len() + 1;
            let index = (self.instance_index as usize).saturating_mul(stride);
            self.instance_influences
                .get(index)
                .copied()
                .unwrap_or_else(|| self.base_influence())
        } else {
            self.base_influence()
        }
    }

    /// Resolves the previous-frame per-target influence slice.
    ///
    /// Mirrors [`MorphNode::resolved_influences`] but for the previous frame:
    /// an empty previous-frame list lazily seeds itself from the current
    /// frame, exactly like the upstream `getPreviousMorphInfluences` /
    /// `getPreviousMorphTexture` WeakMaps.
    #[must_use]
    pub fn resolved_previous_influences(&self) -> Vec<f32> {
        if self.is_instanced {
            let count = self.influences.len();
            let stride = count + 1;
            let start = (self.instance_index as usize)
                .saturating_mul(stride)
                .saturating_add(1);
            let end = start.saturating_add(count);
            match self.previous_instance_influences.get(start..end) {
                Some(slice) => slice.to_vec(),
                None => match self.instance_influences.get(start..end) {
                    Some(slice) => slice.to_vec(),
                    None => self.influences.clone(),
                },
            }
        } else if self.previous_influences.is_empty() {
            self.influences.clone()
        } else {
            self.previous_influences.clone()
        }
    }

    /// Resolves the previous-frame base influence.
    ///
    /// Instanced meshes read row 0 of the previous-frame instance column;
    /// regular meshes compute `1 - sum(previous_influences)`.
    #[must_use]
    pub fn resolved_previous_base_influence(&self) -> f32 {
        if self.is_instanced {
            let stride = self.influences.len() + 1;
            let index = (self.instance_index as usize).saturating_mul(stride);
            self.previous_instance_influences
                .get(index)
                .or_else(|| self.instance_influences.get(index))
                .copied()
                .unwrap_or_else(|| {
                    Self::base_influence_of(
                        &self.resolved_previous_influences(),
                        self.morph_targets_relative,
                    )
                })
        } else {
            Self::base_influence_of(
                &self.resolved_previous_influences(),
                self.morph_targets_relative,
            )
        }
    }

    /// CPU reference for the upstream position blend:
    /// `position * morphBase + sum(influence_i * morph_position_i)`.
    ///
    /// Targets whose influence is exactly `0.0` are skipped (upstream
    /// `If(influence.notEqual(0))`). Missing morph positions are treated as
    /// zero; extra influences are ignored.
    #[must_use]
    pub fn morphed_position(&self) -> [f32; 3] {
        self.morphed_position_from(self.position)
    }

    /// CPU reference for the upstream position blend from an explicit base
    /// position (upstream `positionPrevious`).
    #[must_use]
    pub fn morphed_position_from(&self, position: [f32; 3]) -> [f32; 3] {
        let base = self.resolved_base_influence();
        let influences = self.resolved_influences();
        let mut out = [position[0] * base, position[1] * base, position[2] * base];
        for (i, influence) in influences.iter().enumerate() {
            if *influence != 0.0 {
                if let Some(delta) = self.morph_positions.get(i) {
                    out[0] += delta[0] * *influence;
                    out[1] += delta[1] * *influence;
                    out[2] += delta[2] * *influence;
                }
            }
        }
        out
    }

    /// CPU reference for the upstream normal blend:
    /// `normal * morphBase + sum(influence_i * morph_normal_i)`.
    #[must_use]
    pub fn morphed_normal(&self) -> [f32; 3] {
        let base = self.resolved_base_influence();
        let influences = self.resolved_influences();
        let mut out = [
            self.normal[0] * base,
            self.normal[1] * base,
            self.normal[2] * base,
        ];
        for (i, influence) in influences.iter().enumerate() {
            if *influence != 0.0 {
                if let Some(delta) = self.morph_normals.get(i) {
                    out[0] += delta[0] * *influence;
                    out[1] += delta[1] * *influence;
                    out[2] += delta[2] * *influence;
                }
            }
        }
        out
    }

    /// CPU reference for `morphColor` (r188 `Morph.js` lines 149-159).
    ///
    /// ```text
    /// hasColorAlpha ? varying(color * morphBase + morphColorSum)
    ///               : varying(vec4(color.rgb * morphBase + morphColorSum.rgb, color.a))
    /// ```
    ///
    /// `morphColorSum` is the sum of the weighted color morph targets,
    /// accumulated only for targets whose influence is not exactly `0.0`.
    #[must_use]
    pub fn morphed_color(&self, color: [f32; 4]) -> [f32; 4] {
        let base = self.resolved_base_influence();
        let influences = self.resolved_influences();
        let mut sum = [0.0f32; 4];
        for (i, influence) in influences.iter().enumerate() {
            if *influence != 0.0 {
                if let Some(delta) = self.morph_colors.get(i) {
                    for (accumulator, value) in sum.iter_mut().zip(delta) {
                        *accumulator += value * *influence;
                    }
                }
            }
        }
        if self.has_color_alpha {
            [
                color[0] * base + sum[0],
                color[1] * base + sum[1],
                color[2] * base + sum[2],
                color[3] * base + sum[3],
            ]
        } else {
            [
                color[0] * base + sum[0],
                color[1] * base + sum[1],
                color[2] * base + sum[2],
                color[3],
            ]
        }
    }

    /// CPU reference for the previous-frame position blend (upstream
    /// `positionPrevious.mulAssign(morphBase)` followed by
    /// `positionPrevious.addAssign(getMorph(...))`).
    #[must_use]
    pub fn previous_morphed_position(&self) -> [f32; 3] {
        let base = self.resolved_previous_base_influence();
        let influences = self.resolved_previous_influences();
        let mut out = [
            self.position[0] * base,
            self.position[1] * base,
            self.position[2] * base,
        ];
        for (i, influence) in influences.iter().enumerate() {
            if *influence != 0.0 {
                if let Some(delta) = self.morph_positions.get(i) {
                    out[0] += delta[0] * *influence;
                    out[1] += delta[1] * *influence;
                    out[2] += delta[2] * *influence;
                }
            }
        }
        out
    }

    /// Storage-buffer index of the texel holding target `target`'s `offset`-th
    /// vec4 for [`MorphNode::vertex_index`].
    ///
    /// Mirrors the upstream `getMorph` address computation:
    /// `texel_index = vertex_index * stride + offset`,
    /// `y = texel_index / width`, `x = texel_index - y * width`, and the flat
    /// storage index `target * width * height + y * width + x`.
    #[must_use]
    pub fn morph_texel_index(&self, target: u32, offset: u32) -> u32 {
        let width = self.width.max(1);
        let height = self.height.max(1);
        let stride = self.vertex_data_count;
        let texel_index = self
            .vertex_index
            .saturating_mul(stride)
            .saturating_add(offset);
        let y = texel_index / width;
        let x = texel_index - y * width;
        target
            .saturating_mul(width * height)
            .saturating_add(y * width)
            .saturating_add(x)
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The module declares the frozen `@binding(4) @group(2)` morph-target
    /// storage buffer, embeds the influences as `const` arrays, and defines
    /// `morph_base_influence`, `morph_texel`, `morph_position`,
    /// `morph_normal` (when [`MorphNode::has_normal`]), `morph_color` (when
    /// [`MorphNode::has_color`]) and `morph_previous_position` (when
    /// [`MorphNode::needs_previous_data`]) plus a `@vertex` smoke-test entry
    /// point.
    ///
    /// Every blend function takes an `instance_index: u32` parameter so the
    /// same emitter covers both the regular-mesh path (influences from
    /// [`MorphNode::influences`]) and the instanced-mesh path (influences from
    /// [`MorphNode::instance_influences`], the upstream `mesh.morphTexture`
    /// row layout).
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl MorphNode — 1:1 port of Three.js r188 `src/nodes/accessors/Morph.js`\n",
        );
        wgsl.push_str("// BindGroup 2: storage (vertex/index/instance data) — CONTRACTS.md §9.4\n");
        wgsl.write_fmt(format_args!("@binding({MORPH_TARGETS_BINDING}) @group({STORAGE_GROUP}) var<storage, read> morph_targets: array<vec4<f32>>;\n\n")).expect("writing to a String is infallible");

        let width = self.width.max(1);
        let height = self.height.max(1);
        let stride = self.vertex_data_count;
        let count = self.influences.len();
        // Instanced meshes read the per-instance influences from a flattened
        // `mesh.morphTexture` copy. When that copy is missing, fall back to the
        // regular influence array so the emitted module is always valid.
        let use_instance = self.is_instanced && !self.instance_influences.is_empty();
        let use_previous_instance = use_instance && !self.previous_instance_influences.is_empty();

        if count == 0 {
            // No morph targets: the blend is the identity.
            wgsl.push_str(
                "fn morph_base_influence(instance_index: u32) -> f32 {\n    return 1.0;\n}\n\n",
            );
            wgsl.push_str(
                "fn morph_position(position: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {\n    return position;\n}\n",
            );
            if self.has_normal {
                wgsl.push_str(
                    "\nfn morph_normal(normal: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {\n    return normal;\n}\n",
                );
            }
            if self.has_color {
                wgsl.push_str(
                    "\nfn morph_color(color: vec4<f32>, vertex_index: u32, instance_index: u32) -> vec4<f32> {\n    return color;\n}\n",
                );
            }
            if self.needs_previous_data {
                wgsl.push_str(
                    "\nfn morph_previous_base_influence(instance_index: u32) -> f32 {\n    return 1.0;\n}\n\nfn morph_previous_position(position: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {\n    return position;\n}\n",
                );
            }
        } else {
            // --- const declarations -------------------------------------
            if use_instance {
                wgsl.push_str(&wgsl_f32_array_const(
                    "MORPH_INSTANCE_INFLUENCES",
                    &self.instance_influences,
                ));
                let instance_stride = count + 1;
                wgsl.write_fmt(format_args!(
                    "const MORPH_INSTANCE_STRIDE: u32 = {instance_stride}u;\n"
                ))
                .expect("writing to a String is infallible");
            } else {
                wgsl.push_str(&wgsl_f32_array_const("MORPH_INFLUENCES", &self.influences));
            }
            wgsl.write_fmt(format_args!("const MORPH_WIDTH: u32 = {width}u;\n"))
                .expect("writing to a String is infallible");
            wgsl.write_fmt(format_args!("const MORPH_HEIGHT: u32 = {height}u;\n"))
                .expect("writing to a String is infallible");
            wgsl.write_fmt(format_args!(
                "const MORPH_VERTEX_DATA_COUNT: u32 = {stride}u;\n\n"
            ))
            .expect("writing to a String is infallible");

            // --- previous-frame consts ----------------------------------
            if self.needs_previous_data {
                if use_previous_instance {
                    wgsl.push_str(&wgsl_f32_array_const(
                        "PREVIOUS_MORPH_INSTANCE_INFLUENCES",
                        &self.previous_instance_influences,
                    ));
                } else {
                    let previous = if self.previous_influences.is_empty() {
                        &self.influences
                    } else {
                        &self.previous_influences
                    };
                    wgsl.push_str(&wgsl_f32_array_const("PREVIOUS_MORPH_INFLUENCES", previous));
                }
                wgsl.push('\n');
            }

            // --- morph_base_influence -----------------------------------
            if use_instance {
                wgsl.push_str(
                    "fn morph_base_influence(instance_index: u32) -> f32 {\n    return MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE];\n}\n\n",
                );
            } else if self.morph_targets_relative {
                wgsl.push_str(
                    "fn morph_base_influence(instance_index: u32) -> f32 {\n    return 1.0;\n}\n\n",
                );
            } else {
                wgsl.write_fmt(format_args!(
                    r"fn morph_base_influence(instance_index: u32) -> f32 {{
    var sum = 0.0;
    for (var i = 0u; i < {count}u; i++) {{
        sum = sum + MORPH_INFLUENCES[i];
    }}
    return 1.0 - sum;
}}

"
                ))
                .expect("writing to a String is infallible");
            }

            // --- morph_texel --------------------------------------------
            wgsl.push_str(MORPH_TEXEL_WGSL);
            wgsl.push('\n');

            // --- influence expression -----------------------------------
            let influence_expr = if use_instance {
                "MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE + i + 1u]"
            } else {
                "MORPH_INFLUENCES[i]"
            };

            // --- morph_position -----------------------------------------
            wgsl.write_fmt(format_args!(
                r"fn morph_position(position: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {{
    var result = position * morph_base_influence(instance_index);
    for (var i = 0u; i < {count}u; i++) {{
        let influence = {influence_expr};
        if (influence != 0.0) {{
            result = result + morph_texel(i, vertex_index, 0u).xyz * influence;
        }}
    }}
    return result;
}}
"
            ))
            .expect("writing to a String is infallible");

            // --- morph_normal -------------------------------------------
            if self.has_normal {
                wgsl.write_fmt(format_args!(
                    r"
fn morph_normal(normal: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {{
    var result = normal * morph_base_influence(instance_index);
    for (var i = 0u; i < {count}u; i++) {{
        let influence = {influence_expr};
        if (influence != 0.0) {{
            result = result + morph_texel(i, vertex_index, 1u).xyz * influence;
        }}
    }}
    return result;
}}
"
                ))
                .expect("writing to a String is infallible");
            }

            // --- morph_color --------------------------------------------
            if self.has_color {
                let alpha = if self.has_color_alpha {
                    "return color * morph_base_influence(instance_index) + sum;"
                } else {
                    "return vec4<f32>(color.rgb * morph_base_influence(instance_index) + sum.rgb, color.a);"
                };
                wgsl.write_fmt(format_args!(
                    r"
fn morph_color(color: vec4<f32>, vertex_index: u32, instance_index: u32) -> vec4<f32> {{
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < {count}u; i++) {{
        let influence = {influence_expr};
        if (influence != 0.0) {{
            sum = sum + morph_texel(i, vertex_index, 2u) * influence;
        }}
    }}
    {alpha}
}}
"
                ))
                .expect("writing to a String is infallible");
            }

            // --- morph_previous_position --------------------------------
            if self.needs_previous_data {
                if use_previous_instance {
                    wgsl.push_str(
                        "fn morph_previous_base_influence(instance_index: u32) -> f32 {\n    return PREVIOUS_MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE];\n}\n\n",
                    );
                } else if self.morph_targets_relative {
                    wgsl.push_str(
                        "fn morph_previous_base_influence(instance_index: u32) -> f32 {\n    return 1.0;\n}\n\n",
                    );
                } else {
                    wgsl.write_fmt(format_args!(
                        r"fn morph_previous_base_influence(instance_index: u32) -> f32 {{
    var sum = 0.0;
    for (var i = 0u; i < {count}u; i++) {{
        sum = sum + PREVIOUS_MORPH_INFLUENCES[i];
    }}
    return 1.0 - sum;
}}

"
                    ))
                    .expect("writing to a String is infallible");
                }
                let previous_expr = if use_previous_instance {
                    "PREVIOUS_MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE + i + 1u]"
                } else {
                    "PREVIOUS_MORPH_INFLUENCES[i]"
                };
                wgsl.write_fmt(format_args!(
                    r"
fn morph_previous_position(position: vec3<f32>, vertex_index: u32, instance_index: u32) -> vec3<f32> {{
    var result = position * morph_previous_base_influence(instance_index);
    for (var i = 0u; i < {count}u; i++) {{
        let influence = {previous_expr};
        if (influence != 0.0) {{
            result = result + morph_texel(i, vertex_index, 0u).xyz * influence;
        }}
    }}
    return result;
}}
"
                ))
                .expect("writing to a String is infallible");
            }
        }

        wgsl.push('\n');
        if self.needs_previous_data {
            wgsl.push_str(VERTEX_OUT_PREVIOUS_WGSL);
            wgsl.push_str(
                r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @builtin(vertex_index) vertex_index: u32,
) -> VertexOut {
    var out: VertexOut;
    let p = morph_position(position, vertex_index, 0u);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    out.previous_position = morph_previous_position(position, vertex_index, 0u);
    return out;
}
",
            );
        } else {
            wgsl.push_str(VERTEX_OUT_WGSL);
            wgsl.push_str(
                r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @builtin(vertex_index) vertex_index: u32,
) -> VertexOut {
    var out: VertexOut;
    let p = morph_position(position, vertex_index, 0u);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    return out;
}
",
            );
        }
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// Builder for [`MorphNode`] — the Rust counterpart of the upstream
/// `morphReference(mesh)` TSL function (r188 `Morph.js` lines 301-506).
#[derive(Clone, Debug)]
#[must_use]
pub struct MorphBuilder {
    node: MorphNode,
}

impl Default for MorphBuilder {
    /// Creates a builder with the upstream defaults.
    fn default() -> Self {
        Self {
            node: MorphNode::default(),
        }
    }
}

impl MorphBuilder {
    /// Sets `geometry.morphTargetsRelative` (default `false`).
    pub fn morph_targets_relative(mut self, value: bool) -> Self {
        self.node.morph_targets_relative = value;
        self
    }

    /// Sets the per-target animation influences.
    pub fn influences(mut self, influences: Vec<f32>) -> Self {
        self.node.influences = influences;
        self
    }

    /// Sets the base vertex position.
    pub fn position(mut self, position: [f32; 3]) -> Self {
        self.node.position = position;
        self
    }

    /// Sets the base vertex normal.
    pub fn normal(mut self, normal: [f32; 3]) -> Self {
        self.node.normal = normal;
        self
    }

    /// Sets the per-target position deltas.
    pub fn morph_positions(mut self, positions: Vec<[f32; 3]>) -> Self {
        self.node.morph_positions = positions;
        self
    }

    /// Sets the per-target normal deltas.
    pub fn morph_normals(mut self, normals: Vec<[f32; 3]>) -> Self {
        self.node.morph_normals = normals;
        self
    }

    /// Sets the vertex index used by the WGSL texel-address computation.
    pub fn vertex_index(mut self, index: u32) -> Self {
        self.node.vertex_index = index;
        self
    }

    /// Sets the width of the morph-target data array.
    pub fn width(mut self, width: u32) -> Self {
        self.node.width = width;
        self
    }

    /// Sets the height of the morph-target data array.
    pub fn height(mut self, height: u32) -> Self {
        self.node.height = height;
        self
    }

    /// Sets the number of vec4 slots per vertex (1 = position, 2 = +normal).
    pub fn vertex_data_count(mut self, count: u32) -> Self {
        self.node.vertex_data_count = count;
        self
    }

    /// Sets whether the geometry provides morph normals.
    pub fn has_normal(mut self, value: bool) -> Self {
        self.node.has_normal = value;
        self
    }

    /// Sets whether the geometry provides morph colors (upstream
    /// `hasMorphColors`).
    pub fn has_color(mut self, value: bool) -> Self {
        self.node.has_color = value;
        self
    }

    /// Sets the per-target color deltas (RGBA; upstream `morphAttributes.color`).
    pub fn morph_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.node.morph_colors = colors;
        self
    }

    /// Sets whether the color morph targets carry alpha (upstream
    /// `hasColorAlpha`, `itemSize === 4`).
    pub fn has_color_alpha(mut self, value: bool) -> Self {
        self.node.has_color_alpha = value;
        self
    }

    /// Sets whether the mesh is instanced (upstream `mesh.isInstancedMesh`).
    ///
    /// Instanced meshes read the per-instance influences from
    /// [`MorphBuilder::instance_influences`] instead of
    /// [`MorphBuilder::influences`].
    pub fn is_instanced(mut self, value: bool) -> Self {
        self.node.is_instanced = value;
        self
    }

    /// Sets the instance index (upstream `instanceIndex`).
    pub fn instance_index(mut self, index: u32) -> Self {
        self.node.instance_index = index;
        self
    }

    /// Sets the per-instance morph influences, laid out like the upstream
    /// `mesh.morphTexture`: row 0 = base influence, rows `1..=count` =
    /// per-target influences, column = instance index.
    pub fn instance_influences(mut self, influences: Vec<f32>) -> Self {
        self.node.instance_influences = influences;
        self
    }

    /// Sets whether motion vectors need the previous-frame morphed position.
    pub fn needs_previous_data(mut self, value: bool) -> Self {
        self.node.needs_previous_data = value;
        self
    }

    /// Sets the previous-frame morph influences (upstream
    /// `getPreviousMorphInfluences`).
    ///
    /// An empty list (the default) lazily seeds itself from
    /// [`MorphBuilder::influences`].
    pub fn previous_influences(mut self, influences: Vec<f32>) -> Self {
        self.node.previous_influences = influences;
        self
    }

    /// Sets the previous-frame per-instance morph influences (upstream
    /// `getPreviousMorphTexture`).
    ///
    /// An empty list (the default) lazily seeds itself from
    /// [`MorphBuilder::instance_influences`].
    pub fn previous_instance_influences(mut self, influences: Vec<f32>) -> Self {
        self.node.previous_instance_influences = influences;
        self
    }

    /// Builds the [`MorphNode`].
    #[must_use]
    pub fn build(self) -> MorphNode {
        self.node
    }
}

/// Creates a [`MorphBuilder`] with the upstream defaults.
///
/// Counterpart of the r188 `morphReference(mesh)` TSL function.
pub fn morph() -> MorphBuilder {
    MorphBuilder::default()
}

const MORPH_TEXEL_WGSL: &str = r"fn morph_texel(layer: u32, vertex_index: u32, offset: u32) -> vec4<f32> {
    let texel_index = vertex_index * MORPH_VERTEX_DATA_COUNT + offset;
    let y = texel_index / MORPH_WIDTH;
    let x = texel_index - y * MORPH_WIDTH;
    let index = layer * (MORPH_WIDTH * MORPH_HEIGHT) + y * MORPH_WIDTH + x;
    return morph_targets[index];
}
";

// ---------------------------------------------------------------------------
// BatchedMeshNode — 1:1 port of r188 `src/nodes/accessors/Batch.js`.
// ---------------------------------------------------------------------------

/// Batched-mesh node.
///
/// 1:1 port of `batch(batchMesh)` from r188 `Batch.js`. Upstream reads the
/// per-batch matrices from a `DataTexture`; the frozen CONTRACTS.md §9.4 layout
/// has no batching binding, so the standalone WGSL emission embeds the
/// matrices as a `const` array instead. The normal transform reproduces the
/// upstream quirk exactly:
///
/// ```text
/// transformedNormal = normalLocal / vec3(bm[0]·bm[0], bm[1]·bm[1], bm[2]·bm[2])
/// batchingNormal    = bm * transformedNormal
/// ```
#[derive(Clone, Debug)]
pub struct BatchedMeshNode {
    /// Per-batch transformation matrices (upstream `_matricesTexture`).
    pub matrices: Vec<Matrix4>,
    /// Indirect batch id (upstream `indirectId`, read from the indirect texture).
    pub batch_id: u32,
    /// Base vertex position (upstream `positionLocal`).
    pub position: [f32; 3],
    /// Base vertex normal (upstream `normalLocal`).
    pub normal: [f32; 3],
    /// Optional base vertex tangent (upstream `tangentLocal`).
    pub tangent: Option<[f32; 3]>,
    /// Whether motion vectors need the previous-frame batched position
    /// (upstream `builder.needsPreviousData()`).
    pub needs_previous_data: bool,
}

impl Default for BatchedMeshNode {
    /// The identity batch: no matrices, batch id 0, zero position.
    fn default() -> Self {
        Self {
            matrices: Vec::new(),
            batch_id: 0,
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 0.0],
            tangent: None,
            needs_previous_data: false,
        }
    }
}

impl BatchedMeshNode {
    /// Creates the identity batch node (see [`BatchedMeshNode::default`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the batching matrix for [`BatchedMeshNode::batch_id`], clamped
    /// into [`BatchedMeshNode::matrices`]. An empty list yields the identity.
    #[must_use]
    pub fn batching_matrix(&self) -> Matrix4 {
        if self.matrices.is_empty() {
            return Matrix4::IDENTITY;
        }
        let i = (self.batch_id as usize).min(self.matrices.len() - 1);
        self.matrices[i]
    }

    /// CPU reference for the upstream position transform:
    /// `batchingMatrix * positionLocal`.
    #[must_use]
    pub fn batched_position(&self) -> [f32; 3] {
        let matrix = self.batching_matrix();
        let v = mat4_mul_vec4(
            &matrix,
            [self.position[0], self.position[1], self.position[2], 1.0],
        );
        [v[0], v[1], v[2]]
    }

    /// CPU reference for the upstream normal transform:
    /// `bm * (normalLocal / vec3(bm[0]·bm[0], bm[1]·bm[1], bm[2]·bm[2]))`.
    ///
    /// Note: a zero-scale column yields `0/0 = NaN`, matching WGSL.
    #[must_use]
    pub fn batched_normal(&self) -> [f32; 3] {
        let matrix = self.batching_matrix();
        let bm = mat3_columns(&matrix);
        let scale = [
            vec3_dot(bm[0], bm[0]),
            vec3_dot(bm[1], bm[1]),
            vec3_dot(bm[2], bm[2]),
        ];
        let transformed_normal = [
            self.normal[0] / scale[0],
            self.normal[1] / scale[1],
            self.normal[2] / scale[2],
        ];
        mat3_mul_vec3(&bm, transformed_normal)
    }

    /// CPU reference for the upstream tangent transform: `bm * tangentLocal`.
    pub fn batched_tangent(&self) -> Option<[f32; 3]> {
        self.tangent.map(|tangent| {
            let bm = mat3_columns(&self.batching_matrix());
            mat3_mul_vec3(&bm, tangent)
        })
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The matrices are embedded as a `const` array (the frozen §9.4 layout has
    /// no batching binding), and the module defines `batching_matrix`,
    /// `batched_position`, `batched_normal` and (when
    /// [`BatchedMeshNode::tangent`] is `Some`) `batched_tangent` plus a
    /// `@vertex` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl BatchedMeshNode — 1:1 port of Three.js r188 `src/nodes/accessors/Batch.js`\n",
        );
        let matrices = if self.matrices.is_empty() {
            vec![Matrix4::IDENTITY]
        } else {
            self.matrices.clone()
        };
        let count = matrices.len();
        let expressions = matrices
            .iter()
            .map(wgsl_mat4_expr)
            .collect::<Vec<_>>()
            .join(", ");
        wgsl.write_fmt(format_args!("const BATCH_MATRICES: array<mat4x4<f32>, {count}> = array<mat4x4<f32>, {count}>({expressions});\n\n")).expect("writing to a String is infallible");
        wgsl.push_str(BATCHED_WGSL);
        if self.tangent.is_some() {
            wgsl.push('\n');
            wgsl.push_str(BATCHED_TANGENT_WGSL);
        }
        wgsl.push('\n');
        wgsl.push_str(VERTEX_OUT_WGSL);
        wgsl.push_str(
            r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @builtin(instance_index) batch_id: u32,
) -> VertexOut {
    var out: VertexOut;
    let p = batched_position(position, batch_id);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    return out;
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// Builder for [`BatchedMeshNode`] — the Rust counterpart of the upstream
/// `batch(batchMesh)` TSL function (r188 `Batch.js` lines 138-212).
#[derive(Clone, Debug)]
#[must_use]
pub struct BatchedMeshBuilder {
    node: BatchedMeshNode,
}

impl Default for BatchedMeshBuilder {
    /// Creates a builder with the upstream defaults.
    fn default() -> Self {
        Self {
            node: BatchedMeshNode::default(),
        }
    }
}

impl BatchedMeshBuilder {
    /// Sets the per-batch transformation matrices.
    pub fn matrices(mut self, matrices: Vec<Matrix4>) -> Self {
        self.node.matrices = matrices;
        self
    }

    /// Sets the indirect batch id.
    pub fn batch_id(mut self, id: u32) -> Self {
        self.node.batch_id = id;
        self
    }

    /// Sets the base vertex position.
    pub fn position(mut self, position: [f32; 3]) -> Self {
        self.node.position = position;
        self
    }

    /// Sets the base vertex normal.
    pub fn normal(mut self, normal: [f32; 3]) -> Self {
        self.node.normal = normal;
        self
    }

    /// Sets the optional base vertex tangent.
    pub fn tangent(mut self, tangent: Option<[f32; 3]>) -> Self {
        self.node.tangent = tangent;
        self
    }

    /// Sets whether motion vectors need the previous-frame batched position.
    pub fn needs_previous_data(mut self, value: bool) -> Self {
        self.node.needs_previous_data = value;
        self
    }

    /// Builds the [`BatchedMeshNode`].
    #[must_use]
    pub fn build(self) -> BatchedMeshNode {
        self.node
    }
}

/// Creates a [`BatchedMeshBuilder`] with the upstream defaults.
///
/// Counterpart of the r188 `batch(batchMesh)` TSL function.
pub fn batched_mesh() -> BatchedMeshBuilder {
    BatchedMeshBuilder::default()
}

const BATCHED_WGSL: &str = r"fn batching_matrix(batch_id: u32) -> mat4x4<f32> {
    return BATCH_MATRICES[batch_id];
}

fn batched_position(position: vec3<f32>, batch_id: u32) -> vec3<f32> {
    let bm = batching_matrix(batch_id);
    return (bm * vec4<f32>(position, 1.0)).xyz;
}

fn batched_normal(normal: vec3<f32>, batch_id: u32) -> vec3<f32> {
    let m4 = batching_matrix(batch_id);
    let bm = mat3x3<f32>(m4[0].xyz, m4[1].xyz, m4[2].xyz);
    let scale = vec3<f32>(dot(bm[0], bm[0]), dot(bm[1], bm[1]), dot(bm[2], bm[2]));
    let transformed_normal = normal / scale;
    return bm * transformed_normal;
}
";

const BATCHED_TANGENT_WGSL: &str = r"fn batched_tangent(tangent: vec3<f32>, batch_id: u32) -> vec3<f32> {
    let m4 = batching_matrix(batch_id);
    let bm = mat3x3<f32>(m4[0].xyz, m4[1].xyz, m4[2].xyz);
    return bm * tangent;
}
";

// ---------------------------------------------------------------------------
// InstancedMeshNode — 1:1 port of r188 `src/nodes/accessors/Instance.js`.
// ---------------------------------------------------------------------------

/// Instanced-mesh node.
///
/// 1:1 port of `transformInstance` / `instance` / `instancedMesh` from r188
/// `Instance.js`. The per-instance matrices are read from
/// `@binding(2) @group(2)` (CONTRACTS.md §9.4). The normal transform is the
/// upstream `transformNormal`: `normalize(transpose(inverse(mat3(M))) * n)`.
#[derive(Clone, Debug)]
pub struct InstancedMeshNode {
    /// Per-instance matrices (upstream `instanceMatrix`).
    pub instance_matrices: Vec<Matrix4>,
    /// Instance index (upstream `instanceIndex`).
    pub instance_index: u32,
    /// Base vertex position (upstream `positionLocal`).
    pub position: [f32; 3],
    /// Base vertex normal (upstream `normalLocal`).
    pub normal: [f32; 3],
    /// Optional base vertex tangent (upstream `tangentLocal`).
    pub tangent: Option<[f32; 3]>,
    /// Optional per-instance color (upstream `instanceColor`).
    pub instance_color: Option<[f32; 3]>,
    /// Whether motion vectors need the previous-frame instance position
    /// (upstream `builder.needsPreviousData()`).
    pub needs_previous_data: bool,
}

impl Default for InstancedMeshNode {
    /// The identity instance: no matrices, index 0, zero position.
    fn default() -> Self {
        Self {
            instance_matrices: Vec::new(),
            instance_index: 0,
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 0.0],
            tangent: None,
            instance_color: None,
            needs_previous_data: false,
        }
    }
}

impl InstancedMeshNode {
    /// Creates the identity instance node (see [`InstancedMeshNode::default`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the instance matrix for [`InstancedMeshNode::instance_index`],
    /// clamped into [`InstancedMeshNode::instance_matrices`]. An empty list
    /// yields the identity.
    #[must_use]
    pub fn instance_matrix(&self) -> Matrix4 {
        if self.instance_matrices.is_empty() {
            return Matrix4::IDENTITY;
        }
        let i = (self.instance_index as usize).min(self.instance_matrices.len() - 1);
        self.instance_matrices[i]
    }

    /// CPU reference for the upstream position transform:
    /// `(instanceMatrix * vec4(positionLocal, 1.0)).xyz`.
    #[must_use]
    pub fn instanced_position(&self) -> [f32; 3] {
        let matrix = self.instance_matrix();
        let v = mat4_mul_vec4(
            &matrix,
            [self.position[0], self.position[1], self.position[2], 1.0],
        );
        [v[0], v[1], v[2]]
    }

    /// CPU reference for the upstream `transformNormal`:
    /// `normalize(transpose(inverse(mat3(M))) * normalLocal)`.
    #[must_use]
    pub fn instanced_normal(&self) -> [f32; 3] {
        let matrix = self.instance_matrix();
        let m3 = mat3_columns(&matrix);
        let normal_matrix = mat3_transpose(&mat3_inverse(&m3));
        vec3_normalize(mat3_mul_vec3(&normal_matrix, self.normal))
    }

    /// CPU reference for the upstream tangent transform:
    /// `mat3(instanceMatrix) * tangentLocal`.
    pub fn instanced_tangent(&self) -> Option<[f32; 3]> {
        self.tangent.map(|tangent| {
            let m3 = mat3_columns(&self.instance_matrix());
            mat3_mul_vec3(&m3, tangent)
        })
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The module declares the frozen `@binding(2) @group(2)` instance storage
    /// buffer and defines `instance_matrix`, `instanced_position`,
    /// `instanced_normal` and (when [`InstancedMeshNode::tangent`] is `Some`)
    /// `instanced_tangent` plus a `@vertex` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl InstancedMeshNode — 1:1 port of Three.js r188 `src/nodes/accessors/Instance.js`\n",
        );
        wgsl.push_str("// BindGroup 2: storage (vertex/index/instance data) — CONTRACTS.md §9.4\n");
        wgsl.write_fmt(format_args!("@binding({INSTANCES_BINDING}) @group({STORAGE_GROUP}) var<storage, read> instances: array<mat4x4<f32>>;\n\n")).expect("writing to a String is infallible");
        wgsl.push_str(MAT3_INVERSE_WGSL);
        wgsl.push('\n');
        wgsl.push_str(INSTANCED_WGSL);
        if self.tangent.is_some() {
            wgsl.push('\n');
            wgsl.push_str(INSTANCED_TANGENT_WGSL);
        }
        wgsl.push('\n');
        wgsl.push_str(VERTEX_OUT_WGSL);
        wgsl.push_str(
            r"
@vertex
fn main(
    @location(0) position: vec3<f32>,
    @builtin(instance_index) instance_index: u32,
) -> VertexOut {
    var out: VertexOut;
    let p = instanced_position(position, instance_index);
    out.clip_position = vec4<f32>(p, 1.0);
    out.local_position = p;
    return out;
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// Builder for [`InstancedMeshNode`] — the Rust counterpart of the upstream
/// `instance(matrices, colors)` / `instancedMesh(instancedMesh)` TSL functions
/// (r188 `Instance.js` lines 275-379).
#[derive(Clone, Debug)]
#[must_use]
pub struct InstancedMeshBuilder {
    node: InstancedMeshNode,
}

impl Default for InstancedMeshBuilder {
    /// Creates a builder with the upstream defaults.
    fn default() -> Self {
        Self {
            node: InstancedMeshNode::default(),
        }
    }
}

impl InstancedMeshBuilder {
    /// Sets the per-instance matrices.
    pub fn instance_matrices(mut self, matrices: Vec<Matrix4>) -> Self {
        self.node.instance_matrices = matrices;
        self
    }

    /// Sets the instance index.
    pub fn instance_index(mut self, index: u32) -> Self {
        self.node.instance_index = index;
        self
    }

    /// Sets the base vertex position.
    pub fn position(mut self, position: [f32; 3]) -> Self {
        self.node.position = position;
        self
    }

    /// Sets the base vertex normal.
    pub fn normal(mut self, normal: [f32; 3]) -> Self {
        self.node.normal = normal;
        self
    }

    /// Sets the optional base vertex tangent.
    pub fn tangent(mut self, tangent: Option<[f32; 3]>) -> Self {
        self.node.tangent = tangent;
        self
    }

    /// Sets the optional per-instance color.
    pub fn instance_color(mut self, color: Option<[f32; 3]>) -> Self {
        self.node.instance_color = color;
        self
    }

    /// Sets whether motion vectors need the previous-frame instance position.
    pub fn needs_previous_data(mut self, value: bool) -> Self {
        self.node.needs_previous_data = value;
        self
    }

    /// Builds the [`InstancedMeshNode`].
    #[must_use]
    pub fn build(self) -> InstancedMeshNode {
        self.node
    }
}

/// Creates an [`InstancedMeshBuilder`] with the upstream defaults.
///
/// Counterpart of the r188 `instancedMesh(instancedMesh)` TSL function.
pub fn instanced_mesh() -> InstancedMeshBuilder {
    InstancedMeshBuilder::default()
}

/// Creates an [`InstancedMeshBuilder`] with the upstream defaults.
///
/// Counterpart of the r188 `instance(matrices, colors)` TSL function.
pub fn instance() -> InstancedMeshBuilder {
    InstancedMeshBuilder::default()
}

const INSTANCED_WGSL: &str = r"fn instance_matrix(instance_index: u32) -> mat4x4<f32> {
    return instances[instance_index];
}

fn instanced_position(position: vec3<f32>, instance_index: u32) -> vec3<f32> {
    return (instance_matrix(instance_index) * vec4<f32>(position, 1.0)).xyz;
}

fn instanced_normal(normal: vec3<f32>, instance_index: u32) -> vec3<f32> {
    let m4 = instance_matrix(instance_index);
    let m = mat3x3<f32>(m4[0].xyz, m4[1].xyz, m4[2].xyz);
    let normal_matrix = transpose(mat3_inverse(m));
    return normalize(normal_matrix * normal);
}
";

const INSTANCED_TANGENT_WGSL: &str = r"fn instanced_tangent(tangent: vec3<f32>, instance_index: u32) -> vec3<f32> {
    let m4 = instance_matrix(instance_index);
    let m = mat3x3<f32>(m4[0].xyz, m4[1].xyz, m4[2].xyz);
    return m * tangent;
}
";

/// Manual 3x3 inverse (cofactor/determinant method).
///
/// WGSL 2.0 (naga 31) removed the `inverse()` builtin, so the upstream
/// `mat3(matrix).inverse().transpose()` normal-matrix computation is emitted
/// as an explicit cofactor expansion. A singular matrix produces `inf`/`NaN`
/// in WGSL (the CPU reference falls back to the identity instead).
const MAT3_INVERSE_WGSL: &str = r"fn mat3_inverse(m: mat3x3<f32>) -> mat3x3<f32> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[2][1] * m[1][2])
        - m[1][0] * (m[0][1] * m[2][2] - m[2][1] * m[0][2])
        + m[2][0] * (m[0][1] * m[1][2] - m[1][1] * m[0][2]);
    let inv_det = 1.0 / det;
    return mat3x3<f32>(
        (m[1][1] * m[2][2] - m[2][1] * m[1][2]) * inv_det,
        (m[2][1] * m[0][2] - m[0][1] * m[2][2]) * inv_det,
        (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * inv_det,
        (m[2][0] * m[1][2] - m[1][0] * m[2][2]) * inv_det,
        (m[0][0] * m[2][2] - m[2][0] * m[0][2]) * inv_det,
        (m[1][0] * m[0][2] - m[0][0] * m[1][2]) * inv_det,
        (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * inv_det,
        (m[2][0] * m[0][1] - m[0][0] * m[2][1]) * inv_det,
        (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * inv_det
    );
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::Matrix4;

    /// Translation matrix helper.
    fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
        Matrix4::make_translation(x, y, z)
    }

    /// Asserts two `vec3` values are equal within `epsilon`.
    fn assert_vec3_eq(actual: [f32; 3], expected: [f32; 3], epsilon: f32) {
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= epsilon,
                "component {i}: expected {expected:?}, got {actual:?}"
            );
        }
    }

    /// Asserts two `vec3` values are exactly equal.
    fn assert_vec3_exact(actual: [f32; 3], expected: [f32; 3]) {
        assert_vec3_eq(actual, expected, 0.0);
    }

    // -----------------------------------------------------------------
    // skinning_skin_base — CPU reference for getSkinnedPosition.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_skin_base() {
        // Identity skinning: no bones, identity bind matrices.
        let node = SkinningNode::default();
        let position = node.skinned_position([1.0, 2.0, 3.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(position, [1.0, 2.0, 3.0]);

        // Single translation bone.
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 20.0, 30.0)],
            ..Default::default()
        };
        let position = node.skinned_position([1.0, 2.0, 3.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(position, [11.0, 22.0, 33.0]);

        // Weighted blend of two translation bones:
        // boneX * 0.25 * v + boneY * 0.75 * v = (3.5, 16.0, 1.0, 1.0).
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 0.0, 0.0), translation(0.0, 20.0, 0.0)],
            ..Default::default()
        };
        let position = node.skinned_position([1.0, 1.0, 1.0], [0, 1, 0, 0], [0.25, 0.75, 0.0, 0.0]);
        assert_vec3_exact(position, [3.5, 16.0, 1.0]);

        // Non-identity bind matrices: bindMatrix * v, then bone, then inverse.
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 0.0, 0.0)],
            bind_matrix: translation(5.0, 0.0, 0.0),
            bind_matrix_inverse: translation(-5.0, 0.0, 0.0),
            ..Default::default()
        };
        let position = node.skinned_position([1.0, 2.0, 3.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(position, [11.0, 2.0, 3.0]);

        // Zero weights collapse the skinned vertex to the origin.
        let position = node.skinned_position([1.0, 2.0, 3.0], [0, 0, 0, 0], [0.0; 4]);
        assert_vec3_exact(position, [0.0, 0.0, 0.0]);

        // Out-of-range skin indices clamp to the last bone (no panic).
        let position = node.skinned_position([1.0, 0.0, 0.0], [5, 5, 5, 5], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(position, [11.0, 0.0, 0.0]);
    }

    #[test]
    fn skinning_bone_matrix_clamps() {
        let node = SkinningNode {
            bone_matrices: vec![translation(1.0, 0.0, 0.0), translation(2.0, 0.0, 0.0)],
            ..Default::default()
        };
        assert!(node.bone_matrix(0).equals(&translation(1.0, 0.0, 0.0)));
        assert!(node.bone_matrix(1).equals(&translation(2.0, 0.0, 0.0)));
        assert!(node.bone_matrix(99).equals(&translation(2.0, 0.0, 0.0)));
        assert!(
            SkinningNode::default()
                .bone_matrix(0)
                .equals(&Matrix4::IDENTITY)
        );
    }

    #[test]
    fn skinning_attribute_defaults() {
        let node = SkinningNode::new();
        assert_eq!(node.skin_index_attribute, "skinIndex");
        assert_eq!(node.skin_weight_attribute, "skinWeight");
        assert!(node.bind_matrix.equals(&Matrix4::IDENTITY));
        assert!(node.bind_matrix_inverse.equals(&Matrix4::IDENTITY));
        assert_eq!(node.bone_matrices.len(), 0);
        assert!(node.has_normal);
        assert!(!node.has_tangent);
        assert!(!node.needs_previous_data);
    }

    // -----------------------------------------------------------------
    // skinning_skin_normal — CPU reference for getSkinnedNormalAndTangent.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_skin_normal() {
        // Identity skinning leaves the normal and tangent untouched.
        let node = SkinningNode::default();
        let (normal, tangent) = node.skinned_normal_and_tangent(
            [0.0, 1.0, 0.0],
            Some([1.0, 0.0, 0.0]),
            [0, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
        );
        assert_vec3_exact(normal, [0.0, 1.0, 0.0]);
        assert_vec3_exact(tangent.expect("tangent"), [1.0, 0.0, 0.0]);

        // Uniform scale bone scales the normal (no renormalization upstream).
        let node = SkinningNode {
            bone_matrices: vec![Matrix4::make_scale(2.0, 2.0, 2.0)],
            ..Default::default()
        };
        let normal = node.skinned_normal([0.0, 1.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(normal, [0.0, 2.0, 0.0]);

        // 90° Z rotation bone rotates the normal.
        let node = SkinningNode {
            bone_matrices: vec![Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2)],
            ..Default::default()
        };
        let normal = node.skinned_normal([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_eq(normal, [0.0, 1.0, 0.0], 1e-6);

        // Translation bones do not affect normals (mat3 of a translation is I).
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 20.0, 30.0)],
            ..Default::default()
        };
        let normal = node.skinned_normal([0.0, 1.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(normal, [0.0, 1.0, 0.0]);

        // Weighted blend of two rotation bones:
        // 0.5 * Rz + 0.5 * Rx applied to (1,0,0) = (0.5, 0.5, 0).
        let node = SkinningNode {
            bone_matrices: vec![
                Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2),
                Matrix4::make_rotation_x(std::f32::consts::FRAC_PI_2),
            ],
            ..Default::default()
        };
        let normal = node.skinned_normal([1.0, 0.0, 0.0], [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]);
        assert_vec3_eq(normal, [0.5, 0.5, 0.0], 1e-6);

        // Bind-matrix conjugation: bindInv * T(10) * bind = T(10) -> mat3 is I.
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 0.0, 0.0)],
            bind_matrix: translation(5.0, 0.0, 0.0),
            bind_matrix_inverse: translation(-5.0, 0.0, 0.0),
            ..Default::default()
        };
        let normal = node.skinned_normal([0.0, 1.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_vec3_exact(normal, [0.0, 1.0, 0.0]);

        // No tangent input -> no tangent output.
        let (_, tangent) = node.skinned_normal_and_tangent(
            [0.0, 1.0, 0.0],
            None,
            [0, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
        );
        assert!(tangent.is_none());
    }

    #[test]
    fn skinning_builder() {
        let node = skinning()
            .skin_index_attribute("myIndex")
            .skin_weight_attribute("myWeight")
            .bind_matrix(translation(1.0, 0.0, 0.0))
            .bind_matrix_inverse(translation(-1.0, 0.0, 0.0))
            .bone_matrices(vec![translation(2.0, 0.0, 0.0)])
            .has_normal(false)
            .has_tangent(true)
            .needs_previous_data(true)
            .build();
        assert_eq!(node.skin_index_attribute, "myIndex");
        assert_eq!(node.skin_weight_attribute, "myWeight");
        assert!(node.bind_matrix.equals(&translation(1.0, 0.0, 0.0)));
        assert!(
            node.bind_matrix_inverse
                .equals(&translation(-1.0, 0.0, 0.0))
        );
        assert_eq!(node.bone_matrices.len(), 1);
        assert!(!node.has_normal);
        assert!(node.has_tangent);
        assert!(node.needs_previous_data);
    }

    #[test]
    fn skinning_wgsl_validates() {
        // Default node (has_normal = true).
        let node = SkinningNode::new();
        let source = node.emit_wgsl();
        assert!(
            source.contains("@binding(3) @group(2) var<storage, read> bone_matrices"),
            "{source}"
        );
        assert!(source.contains("fn skin_position("), "{source}");
        assert!(source.contains("fn skin_normal("), "{source}");
        assert!(!source.contains("fn skin_tangent("), "{source}");
        let shader = node.validate().expect("skinning WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Vertex));

        // Tangent enabled.
        let node = SkinningNode {
            has_tangent: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(source.contains("fn skin_tangent("), "{source}");
        assert!(node.validate().is_ok());

        // Normal disabled.
        let node = SkinningNode {
            has_normal: false,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(!source.contains("fn skin_normal("), "{source}");
        assert!(node.validate().is_ok());
    }

    // -----------------------------------------------------------------
    // previous-frame skinning — CPU reference for positionPrevious.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_previous() {
        // Empty previous bone matrices lazily seed from the current frame.
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 0.0, 0.0)],
            ..Default::default()
        };
        assert_eq!(
            node.previous_skinned_position([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            [11.0, 0.0, 0.0]
        );

        // Explicit previous bone matrices + previous inverse bind matrix.
        let node = SkinningNode {
            bone_matrices: vec![translation(10.0, 0.0, 0.0)],
            previous_bone_matrices: vec![translation(20.0, 0.0, 0.0)],
            bind_matrix: translation(5.0, 0.0, 0.0),
            bind_matrix_inverse: translation(-5.0, 0.0, 0.0),
            previous_bind_matrix_inverse: Some(translation(-7.0, 0.0, 0.0)),
            ..Default::default()
        };
        // skinVertex = T(5) * (1,0,0,1) = (6,0,0,1)
        // skinned  = T(20) * skinVertex = (26,0,0,1)
        // out      = T(-7) * skinned = (19,0,0)
        assert_eq!(
            node.previous_skinned_position([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            [19.0, 0.0, 0.0]
        );
        // The current frame still uses the current bone matrices.
        assert_eq!(
            node.skinned_position([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            [11.0, 0.0, 0.0]
        );

        // computeSkinning returns the same math as skinning.
        assert_eq!(
            node.compute_skinned_position([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            node.skinned_position([1.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        );
    }

    #[test]
    fn skinning_previous_wgsl_validates() {
        // Empty previous list -> skin_previous_position indexes the storage
        // buffer (upstream setupPreviousBoneData seeds from boneMatrices).
        let node = SkinningNode {
            bone_matrices: vec![translation(1.0, 0.0, 0.0)],
            needs_previous_data: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(source.contains("fn skin_previous_position("), "{source}");
        assert!(
            source.contains("let bone_mat_x = bone_matrices[skin_index.x];"),
            "{source}"
        );
        assert!(
            source.contains("const PREVIOUS_BIND_MATRIX_INVERSE: mat4x4<f32>"),
            "{source}"
        );
        assert!(
            source.contains("@location(3) previous_position: vec3<f32>"),
            "{source}"
        );
        node.validate()
            .expect("previous skinning WGSL must validate");

        // Explicit previous bone matrices -> const array.
        let node = SkinningNode {
            bone_matrices: vec![translation(1.0, 0.0, 0.0)],
            previous_bone_matrices: vec![translation(2.0, 0.0, 0.0), translation(3.0, 0.0, 0.0)],
            previous_bind_matrix_inverse: Some(translation(-1.0, 0.0, 0.0)),
            needs_previous_data: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const PREVIOUS_BONE_MATRICES: array<mat4x4<f32>, 2>"),
            "{source}"
        );
        assert!(
            source.contains("let bone_mat_x = PREVIOUS_BONE_MATRICES[skin_index.x];"),
            "{source}"
        );
        node.validate()
            .expect("previous bone const WGSL must validate");
    }

    // -----------------------------------------------------------------
    // computeSkinning — CPU + WGSL compute-pass variant.
    // -----------------------------------------------------------------

    #[test]
    fn skinning_compute_wgsl_validates() {
        let node = SkinningNode {
            bone_matrices: vec![translation(1.0, 0.0, 0.0)],
            has_tangent: true,
            ..Default::default()
        };
        let source = node.emit_compute_wgsl();
        assert!(source.contains("@compute @workgroup_size(64)"), "{source}");
        assert!(
            source.contains("@builtin(global_invocation_id)"),
            "{source}"
        );
        assert!(
            source.contains(
                "@binding(5) @group(2) var<storage, read> vertex_data: array<ComputeVertex>;"
            ),
            "{source}"
        );
        assert!(
            source.contains(
                "@binding(6) @group(2) var<storage, read_write> output_positions: array<vec4<f32>>;"
            ),
            "{source}"
        );
        assert!(source.contains("fn compute_skin_position("), "{source}");
        assert!(
            source.contains("arrayLength(&output_positions)"),
            "{source}"
        );
        let shader = node
            .validate_compute()
            .expect("compute skinning WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Compute));
        assert_eq!(shader.entry_point_count(), 1);

        // The compute module exposes the same helper surface as the vertex one.
        let vertex = node.emit_wgsl();
        for token in ["fn skin_position(", "fn skin_normal(", "fn skin_tangent("] {
            assert!(
                source.contains(token),
                "{token} missing from compute module"
            );
            assert!(vertex.contains(token), "{token} missing from vertex module");
        }
    }

    // -----------------------------------------------------------------
    // morph_position — CPU reference for getMorph / morphReference.
    // -----------------------------------------------------------------

    #[test]
    fn morph_position() {
        // getBaseInfluence: relative -> 1.
        let node = MorphNode {
            morph_targets_relative: true,
            influences: vec![0.5, 0.25],
            ..Default::default()
        };
        assert_eq!(node.base_influence(), 1.0);

        // getBaseInfluence: 1 - sum(influences).
        let node = MorphNode {
            influences: vec![0.5, 0.25],
            ..Default::default()
        };
        assert_eq!(node.base_influence(), 0.25);

        // Empty influences -> base 1.
        assert_eq!(MorphNode::default().base_influence(), 1.0);

        // Non-relative blend: position * 0 + 0.5 * (1,0,0) + 0.5 * (0,1,0).
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_position(), [0.5, 0.5, 0.0]);

        // Relative blend: position + 0.5 * (1,0,0) + 0.5 * (0,1,0).
        let node = MorphNode {
            morph_targets_relative: true,
            position: [1.0, 2.0, 3.0],
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_position(), [1.5, 2.5, 3.0]);

        // No morph targets -> identity.
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_position(), [1.0, 2.0, 3.0]);

        // Zero-influence targets are skipped (upstream If(influence != 0)).
        let node = MorphNode {
            influences: vec![0.0, 1.0],
            morph_positions: vec![[5.0, 5.0, 5.0], [1.0, 0.0, 0.0]],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_position(), [1.0, 0.0, 0.0]);

        // Missing morph positions are treated as zero.
        let node = MorphNode {
            influences: vec![1.0],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_position(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn morph_normal() {
        // Normal blend: normal * 0.5 + 0.5 * (0, 0.5, 0) = (0, 0.75, 0).
        let node = MorphNode {
            normal: [0.0, 1.0, 0.0],
            influences: vec![0.5],
            morph_normals: vec![[0.0, 0.5, 0.0]],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_normal(), [0.0, 0.75, 0.0]);

        // Relative blend: normal + delta.
        let node = MorphNode {
            morph_targets_relative: true,
            normal: [0.0, 1.0, 0.0],
            influences: vec![1.0],
            morph_normals: vec![[0.0, 0.0, 1.0]],
            ..Default::default()
        };
        assert_vec3_exact(node.morphed_normal(), [0.0, 1.0, 1.0]);

        // Default normal is (0, 1, 0) and survives an identity morph.
        let node = MorphNode::default();
        assert_vec3_exact(node.morphed_normal(), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn morph_texel_index() {
        let node = MorphNode {
            vertex_index: 3,
            width: 8,
            height: 2,
            vertex_data_count: 2,
            ..Default::default()
        };
        // texel_index = 3 * 2 + 0 = 6; y = 0; x = 6; index = target * 16 + 6.
        assert_eq!(node.morph_texel_index(0, 0), 6);
        assert_eq!(node.morph_texel_index(1, 0), 22);
        assert_eq!(node.morph_texel_index(0, 1), 7);
        assert_eq!(node.morph_texel_index(2, 1), 39);

        // Zero width/height are guarded to 1 (no division by zero).
        let node = MorphNode {
            vertex_index: 5,
            ..Default::default()
        };
        assert_eq!(node.morph_texel_index(0, 0), 5);
    }

    #[test]
    fn morph_builder() {
        let node = morph()
            .morph_targets_relative(true)
            .influences(vec![0.5])
            .position([1.0, 2.0, 3.0])
            .normal([0.0, 1.0, 0.0])
            .morph_positions(vec![[1.0, 0.0, 0.0]])
            .morph_normals(vec![[0.0, 0.0, 1.0]])
            .vertex_index(7)
            .width(16)
            .height(4)
            .vertex_data_count(2)
            .has_normal(true)
            .build();
        assert!(node.morph_targets_relative);
        assert_eq!(node.influences, vec![0.5]);
        assert_eq!(node.position, [1.0, 2.0, 3.0]);
        assert_eq!(node.normal, [0.0, 1.0, 0.0]);
        assert_eq!(node.morph_positions, vec![[1.0, 0.0, 0.0]]);
        assert_eq!(node.morph_normals, vec![[0.0, 0.0, 1.0]]);
        assert_eq!(node.vertex_index, 7);
        assert_eq!(node.width, 16);
        assert_eq!(node.height, 4);
        assert_eq!(node.vertex_data_count, 2);
        assert!(node.has_normal);
    }

    #[test]
    fn morph_wgsl_validates() {
        // Two targets, position + normal, non-relative.
        let node = MorphNode {
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            morph_normals: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            width: 8,
            height: 1,
            vertex_data_count: 2,
            has_normal: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("@binding(4) @group(2) var<storage, read> morph_targets"),
            "{source}"
        );
        assert!(
            source.contains("const MORPH_INFLUENCES: array<f32, 2>"),
            "{source}"
        );
        assert!(source.contains("fn morph_base_influence("), "{source}");
        assert!(source.contains("fn morph_texel("), "{source}");
        assert!(source.contains("fn morph_position("), "{source}");
        assert!(source.contains("fn morph_normal("), "{source}");
        node.validate().expect("morph WGSL must validate");

        // Relative influences -> constant base influence.
        let node = MorphNode {
            morph_targets_relative: true,
            influences: vec![1.0],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source
                .contains("fn morph_base_influence(instance_index: u32) -> f32 {\n    return 1.0;"),
            "{source}"
        );
        node.validate().expect("relative morph WGSL must validate");

        // No targets -> identity emission.
        let node = MorphNode::default();
        let source = node.emit_wgsl();
        assert!(!source.contains("MORPH_INFLUENCES"), "{source}");
        node.validate().expect("empty morph WGSL must validate");

        // has_normal = false -> no morph_normal function.
        let node = MorphNode {
            influences: vec![1.0],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(!source.contains("fn morph_normal("), "{source}");
        node.validate()
            .expect("position-only morph WGSL must validate");
    }

    // -----------------------------------------------------------------
    // morph_color — CPU reference for morphColor.
    // -----------------------------------------------------------------

    #[test]
    fn morph_color() {
        // hasColorAlpha = true: color * base + sum (all four components).
        let node = MorphNode {
            influences: vec![0.5],
            has_color: true,
            morph_colors: vec![[1.0, 2.0, 3.0, 4.0]],
            has_color_alpha: true,
            ..Default::default()
        };
        // base = 1 - 0.5 = 0.5; sum = 0.5 * (1,2,3,4) = (0.5,1,1.5,2).
        assert_eq!(
            node.morphed_color([2.0, 4.0, 6.0, 8.0]),
            [1.5, 3.0, 4.5, 6.0]
        );

        // hasColorAlpha = false: alpha is preserved, only rgb is blended.
        let node = MorphNode {
            influences: vec![0.5],
            has_color: true,
            morph_colors: vec![[1.0, 2.0, 3.0, 4.0]],
            has_color_alpha: false,
            ..Default::default()
        };
        assert_eq!(
            node.morphed_color([2.0, 4.0, 6.0, 8.0]),
            [1.5, 3.0, 4.5, 8.0]
        );

        // Zero influence is skipped; missing color targets are treated as zero.
        let node = MorphNode {
            influences: vec![0.0],
            has_color: true,
            has_color_alpha: true,
            ..Default::default()
        };
        assert_eq!(
            node.morphed_color([1.0, 1.0, 1.0, 1.0]),
            [1.0, 1.0, 1.0, 1.0]
        );

        // Instanced: base influence and per-target influences come from the
        // instance column (row 0 = base, row i + 1 = target i).
        let node = MorphNode {
            is_instanced: true,
            instance_index: 1,
            influences: vec![0.0, 0.0],
            instance_influences: vec![
                0.5, 0.25, 0.25, // instance 0: base 0.5, targets 0.25/0.25
                1.0, 1.0, 0.0, // instance 1: base 1.0, targets 1.0/0.0
            ],
            has_color: true,
            morph_colors: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            has_color_alpha: true,
            ..Default::default()
        };
        assert_eq!(node.resolved_base_influence(), 1.0);
        assert_eq!(node.resolved_influences(), vec![1.0, 0.0]);
        assert_eq!(
            node.morphed_color([0.0, 0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn morph_color_wgsl_validates() {
        let node = MorphNode {
            influences: vec![0.5, 0.5],
            has_color: true,
            morph_colors: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            has_color_alpha: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(source.contains("fn morph_color("), "{source}");
        assert!(
            source.contains("sum = sum + morph_texel(i, vertex_index, 2u) * influence;"),
            "{source}"
        );
        node.validate().expect("color morph WGSL must validate");

        // hasColorAlpha = false -> rgb-only blend.
        let node = MorphNode {
            influences: vec![0.5],
            has_color: true,
            morph_colors: vec![[1.0, 0.0, 0.0, 0.0]],
            has_color_alpha: false,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains(
                "return vec4<f32>(color.rgb * morph_base_influence(instance_index) + sum.rgb, color.a);"
            ),
            "{source}"
        );
        node.validate().expect("rgb-only morph WGSL must validate");

        // has_color = false -> no morph_color function.
        let node = MorphNode {
            influences: vec![0.5],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(!source.contains("fn morph_color("), "{source}");
        node.validate()
            .expect("position-only morph WGSL must validate");
    }

    // -----------------------------------------------------------------
    // previous-frame morph — CPU reference for positionPrevious.
    // -----------------------------------------------------------------

    #[test]
    fn morph_previous() {
        // Empty previous influences lazily seed from the current frame.
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            influences: vec![0.5],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            ..Default::default()
        };
        assert_eq!(node.resolved_previous_influences(), vec![0.5]);
        assert_eq!(node.resolved_previous_base_influence(), 0.5);
        assert_eq!(node.previous_morphed_position(), [1.0, 1.0, 1.5]);

        // Explicit previous influences.
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            influences: vec![0.5],
            previous_influences: vec![0.25],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            ..Default::default()
        };
        // base = 0.75; 1 * 0.75 + 1 * 0.25 = 1.0.
        assert_eq!(node.previous_morphed_position(), [1.0, 1.5, 2.25]);

        // Instanced previous data.
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            is_instanced: true,
            instance_index: 0,
            influences: vec![0.0, 0.0],
            instance_influences: vec![0.5, 0.25, 0.25],
            previous_instance_influences: vec![0.0, 1.0, 0.0],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ..Default::default()
        };
        assert_eq!(node.resolved_previous_influences(), vec![1.0, 0.0]);
        assert_eq!(node.resolved_previous_base_influence(), 0.0);
        assert_eq!(node.previous_morphed_position(), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn morph_previous_wgsl_validates() {
        let node = MorphNode {
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            needs_previous_data: true,
            previous_influences: vec![0.25, 0.25],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const PREVIOUS_MORPH_INFLUENCES: array<f32, 2>"),
            "{source}"
        );
        assert!(
            source.contains("fn morph_previous_base_influence("),
            "{source}"
        );
        assert!(source.contains("fn morph_previous_position("), "{source}");
        assert!(
            source.contains("@location(3) previous_position: vec3<f32>"),
            "{source}"
        );
        node.validate().expect("previous morph WGSL must validate");

        // Relative previous influences -> constant base.
        let node = MorphNode {
            morph_targets_relative: true,
            influences: vec![1.0],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            needs_previous_data: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains(
                "fn morph_previous_base_influence(instance_index: u32) -> f32 {\n    return 1.0;"
            ),
            "{source}"
        );
        node.validate()
            .expect("relative previous morph WGSL must validate");

        // Empty previous influences -> seeds from the current frame.
        let node = MorphNode {
            influences: vec![1.0],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            needs_previous_data: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const PREVIOUS_MORPH_INFLUENCES: array<f32, 1> = array<f32, 1>(1.0);"),
            "{source}"
        );
        node.validate()
            .expect("seeded previous morph WGSL must validate");
    }

    // -----------------------------------------------------------------
    // instanced morph — CPU reference for mesh.isInstancedMesh.
    // -----------------------------------------------------------------

    #[test]
    fn morph_instanced() {
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 1.0, 0.0],
            is_instanced: true,
            instance_index: 1,
            influences: vec![0.0, 0.0],
            instance_influences: vec![
                0.5, 0.25, 0.25, // instance 0
                1.0, 1.0, 0.0, // instance 1
            ],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            morph_normals: vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            ..Default::default()
        };
        assert_eq!(node.resolved_base_influence(), 1.0);
        assert_eq!(node.resolved_influences(), vec![1.0, 0.0]);
        assert_eq!(node.morphed_position(), [2.0, 2.0, 3.0]);
        assert_eq!(node.morphed_normal(), [0.0, 1.0, 1.0]);

        // Missing instance data falls back to the regular influences.
        let node = MorphNode {
            position: [1.0, 2.0, 3.0],
            is_instanced: true,
            instance_index: 0,
            influences: vec![0.5],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            ..Default::default()
        };
        assert_eq!(node.resolved_influences(), vec![0.5]);
        assert_eq!(node.morphed_position(), [1.0, 1.0, 1.5]);
    }

    #[test]
    fn morph_instanced_wgsl_validates() {
        let node = MorphNode {
            influences: vec![0.25, 0.25],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            is_instanced: true,
            instance_index: 1,
            instance_influences: vec![0.5, 0.25, 0.25, 1.0, 1.0, 0.0],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const MORPH_INSTANCE_INFLUENCES: array<f32, 6>"),
            "{source}"
        );
        assert!(
            source.contains("const MORPH_INSTANCE_STRIDE: u32 = 3u;"),
            "{source}"
        );
        assert!(
            source.contains("MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE]"),
            "{source}"
        );
        assert!(
            source.contains(
                "MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE + i + 1u]"
            ),
            "{source}"
        );
        node.validate().expect("instanced morph WGSL must validate");

        // Instanced + previous + color: the full r188 morphReference surface.
        let node = MorphNode {
            influences: vec![0.25, 0.25],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            is_instanced: true,
            instance_index: 0,
            instance_influences: vec![0.5, 0.25, 0.25],
            previous_instance_influences: vec![0.0, 1.0, 0.0],
            needs_previous_data: true,
            has_color: true,
            morph_colors: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            has_color_alpha: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const PREVIOUS_MORPH_INSTANCE_INFLUENCES: array<f32, 3>"),
            "{source}"
        );
        assert!(
            source.contains(
                "PREVIOUS_MORPH_INSTANCE_INFLUENCES[instance_index * MORPH_INSTANCE_STRIDE + i + 1u]"
            ),
            "{source}"
        );
        node.validate()
            .expect("full instanced morph WGSL must validate");

        // Instanced flag with no instance data -> regular influence path.
        let node = MorphNode {
            influences: vec![1.0],
            morph_positions: vec![[1.0, 0.0, 0.0]],
            is_instanced: true,
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const MORPH_INFLUENCES: array<f32, 1>"),
            "{source}"
        );
        assert!(!source.contains("MORPH_INSTANCE_INFLUENCES"), "{source}");
        node.validate().expect("fallback morph WGSL must validate");
    }

    // -----------------------------------------------------------------
    // instanced_matrix — CPU reference for transformInstance.
    // -----------------------------------------------------------------

    #[test]
    fn instanced_matrix() {
        // Translation instance.
        let node = InstancedMeshNode {
            instance_matrices: vec![translation(10.0, 20.0, 30.0)],
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        assert_vec3_exact(node.instanced_position(), [11.0, 22.0, 33.0]);

        // Empty instance list -> identity.
        let node = InstancedMeshNode {
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        assert_vec3_exact(node.instanced_position(), [1.0, 2.0, 3.0]);

        // Out-of-range instance index clamps (no panic).
        let node = InstancedMeshNode {
            instance_matrices: vec![translation(10.0, 0.0, 0.0)],
            instance_index: 42,
            position: [0.0; 3],
            ..Default::default()
        };
        assert_vec3_exact(node.instanced_position(), [10.0, 0.0, 0.0]);

        // Normal transform: normalize(transpose(inverse(mat3(M))) * n).
        // Non-uniform scale (2, 1, 1): normal_matrix = diag(0.5, 1, 1).
        let node = InstancedMeshNode {
            instance_matrices: vec![Matrix4::make_scale(2.0, 1.0, 1.0)],
            normal: [1.0, 1.0, 0.0],
            ..Default::default()
        };
        let normal = node.instanced_normal();
        assert_vec3_eq(normal, [0.4472136, 0.8944272, 0.0], 1e-5);

        // Rotation instance: transpose(inverse(R)) == R.
        let node = InstancedMeshNode {
            instance_matrices: vec![Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2)],
            normal: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        let normal = node.instanced_normal();
        assert_vec3_eq(normal, [0.0, 1.0, 0.0], 1e-5);

        // Tangent transform: mat3(M) * tangent.
        let node = InstancedMeshNode {
            instance_matrices: vec![Matrix4::make_scale(2.0, 2.0, 2.0)],
            tangent: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        };
        assert_vec3_exact(node.instanced_tangent().expect("tangent"), [2.0, 0.0, 0.0]);

        // No tangent -> no output.
        let node = InstancedMeshNode::default();
        assert!(node.instanced_tangent().is_none());

        // Instance color round-trips.
        let node = InstancedMeshNode {
            instance_color: Some([1.0, 0.5, 0.25]),
            ..Default::default()
        };
        assert_eq!(node.instance_color, Some([1.0, 0.5, 0.25]));
    }

    #[test]
    fn instanced_singular_matrix() {
        // A singular instance matrix must not panic: the CPU inverse falls
        // back to the identity, so the normal is merely normalized.
        let node = InstancedMeshNode {
            instance_matrices: vec![Matrix4::from_array(&[0.0; 16])],
            normal: [0.0, 1.0, 0.0],
            ..Default::default()
        };
        let normal = node.instanced_normal();
        assert_vec3_eq(normal, [0.0, 1.0, 0.0], 1e-6);
    }

    #[test]
    fn instanced_builder() {
        let node = instanced_mesh()
            .instance_matrices(vec![translation(1.0, 0.0, 0.0)])
            .instance_index(3)
            .position([1.0, 2.0, 3.0])
            .normal([0.0, 1.0, 0.0])
            .tangent(Some([1.0, 0.0, 0.0]))
            .instance_color(Some([1.0, 1.0, 1.0]))
            .needs_previous_data(true)
            .build();
        assert_eq!(node.instance_matrices.len(), 1);
        assert_eq!(node.instance_index, 3);
        assert_eq!(node.position, [1.0, 2.0, 3.0]);
        assert_eq!(node.normal, [0.0, 1.0, 0.0]);
        assert_eq!(node.tangent, Some([1.0, 0.0, 0.0]));
        assert_eq!(node.instance_color, Some([1.0, 1.0, 1.0]));
        assert!(node.needs_previous_data);

        // `instance()` is an alias constructor.
        let node = instance().build();
        assert_eq!(node.instance_matrices.len(), 0);
    }

    #[test]
    fn instanced_wgsl_validates() {
        let node = InstancedMeshNode {
            instance_matrices: vec![translation(1.0, 0.0, 0.0)],
            tangent: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("@binding(2) @group(2) var<storage, read> instances"),
            "{source}"
        );
        assert!(source.contains("fn instance_matrix("), "{source}");
        assert!(source.contains("fn instanced_position("), "{source}");
        assert!(source.contains("fn instanced_normal("), "{source}");
        assert!(source.contains("fn instanced_tangent("), "{source}");
        // WGSL 2.0 (naga 31) has no `inverse()` builtin: the normal matrix is
        // emitted as an explicit cofactor expansion.
        assert!(source.contains("transpose(mat3_inverse(m))"), "{source}");
        let shader = node.validate().expect("instanced WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Vertex));

        // No tangent -> no tangent function.
        let node = InstancedMeshNode::default();
        let source = node.emit_wgsl();
        assert!(!source.contains("fn instanced_tangent("), "{source}");
        node.validate().expect("instanced WGSL must validate");
    }

    // -----------------------------------------------------------------
    // batched_matrix — CPU reference for batch(batchMesh).
    // -----------------------------------------------------------------

    #[test]
    fn batched_matrix() {
        // Translation batch.
        let node = BatchedMeshNode {
            matrices: vec![translation(10.0, 20.0, 30.0)],
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        assert_vec3_exact(node.batched_position(), [11.0, 22.0, 33.0]);

        // Empty matrix list -> identity.
        let node = BatchedMeshNode {
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        assert_vec3_exact(node.batched_position(), [1.0, 2.0, 3.0]);

        // Out-of-range batch id clamps (no panic).
        let node = BatchedMeshNode {
            matrices: vec![translation(10.0, 0.0, 0.0)],
            batch_id: 99,
            position: [0.0; 3],
            ..Default::default()
        };
        assert_vec3_exact(node.batched_position(), [10.0, 0.0, 0.0]);

        // Normal transform: bm * (normal / vec3(bm[i]·bm[i])).
        // Uniform scale 2 -> normal / 2.
        let node = BatchedMeshNode {
            matrices: vec![Matrix4::make_scale(2.0, 2.0, 2.0)],
            normal: [0.0, 1.0, 0.0],
            ..Default::default()
        };
        assert_vec3_exact(node.batched_normal(), [0.0, 0.5, 0.0]);

        // Rotation batch: columns are unit vectors, normal is rotated.
        let node = BatchedMeshNode {
            matrices: vec![Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2)],
            normal: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        assert_vec3_eq(node.batched_normal(), [0.0, 1.0, 0.0], 1e-5);

        // Tangent transform: bm * tangent.
        let node = BatchedMeshNode {
            matrices: vec![Matrix4::make_scale(2.0, 2.0, 2.0)],
            tangent: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        };
        assert_vec3_exact(node.batched_tangent().expect("tangent"), [2.0, 0.0, 0.0]);

        // No tangent -> no output.
        let node = BatchedMeshNode::default();
        assert!(node.batched_tangent().is_none());
    }

    #[test]
    fn batched_builder() {
        let node = batched_mesh()
            .matrices(vec![translation(1.0, 0.0, 0.0)])
            .batch_id(2)
            .position([1.0, 2.0, 3.0])
            .normal([0.0, 1.0, 0.0])
            .tangent(Some([1.0, 0.0, 0.0]))
            .needs_previous_data(true)
            .build();
        assert_eq!(node.matrices.len(), 1);
        assert_eq!(node.batch_id, 2);
        assert_eq!(node.position, [1.0, 2.0, 3.0]);
        assert_eq!(node.normal, [0.0, 1.0, 0.0]);
        assert_eq!(node.tangent, Some([1.0, 0.0, 0.0]));
        assert!(node.needs_previous_data);
    }

    #[test]
    fn batched_wgsl_validates() {
        let node = BatchedMeshNode {
            matrices: vec![
                translation(1.0, 0.0, 0.0),
                Matrix4::make_scale(2.0, 2.0, 2.0),
            ],
            tangent: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const BATCH_MATRICES: array<mat4x4<f32>, 2>"),
            "{source}"
        );
        assert!(source.contains("fn batching_matrix("), "{source}");
        assert!(source.contains("fn batched_position("), "{source}");
        assert!(source.contains("fn batched_normal("), "{source}");
        assert!(source.contains("fn batched_tangent("), "{source}");
        let shader = node.validate().expect("batched WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Vertex));

        // Empty matrix list -> single identity fallback.
        let node = BatchedMeshNode::default();
        let source = node.emit_wgsl();
        assert!(
            source.contains("const BATCH_MATRICES: array<mat4x4<f32>, 1>"),
            "{source}"
        );
        node.validate().expect("batched WGSL must validate");

        // No tangent -> no tangent function.
        let node = BatchedMeshNode {
            matrices: vec![Matrix4::IDENTITY],
            ..Default::default()
        };
        let source = node.emit_wgsl();
        assert!(!source.contains("fn batched_tangent("), "{source}");
        node.validate().expect("batched WGSL must validate");
    }

    // -----------------------------------------------------------------
    // Acceptance tests — `.three-rs/TASKS/v2_agent_17.json`
    // (`skinning_validates`, `morph_validates`).
    // -----------------------------------------------------------------

    /// Acceptance test `skinning_validates`.
    ///
    /// Every `SkinningNode` configuration — default, tangent, no-normal,
    /// previous-frame (storage-buffer seed and explicit const array) — emits a
    /// naga-valid WGSL module with a `@vertex main` entry point.
    #[test]
    fn skinning_validates() {
        let configurations = [
            SkinningNode::default(),
            SkinningNode {
                has_tangent: true,
                ..Default::default()
            },
            SkinningNode {
                has_normal: false,
                ..Default::default()
            },
            SkinningNode {
                needs_previous_data: true,
                ..Default::default()
            },
            SkinningNode {
                bone_matrices: vec![translation(1.0, 2.0, 3.0)],
                previous_bone_matrices: vec![translation(4.0, 5.0, 6.0)],
                previous_bind_matrix_inverse: Some(translation(-1.0, -2.0, -3.0)),
                needs_previous_data: true,
                has_tangent: true,
                ..Default::default()
            },
        ];
        for (index, node) in configurations.iter().enumerate() {
            let shader = node.validate().unwrap_or_else(|error| {
                panic!(
                    "skinning configuration {index} failed: {error}\n{}",
                    node.emit_wgsl()
                )
            });
            assert!(
                shader.has_entry_point("main", naga::ShaderStage::Vertex),
                "skinning configuration {index} has no vertex entry point"
            );
        }
    }

    /// Acceptance test `morph_validates`.
    ///
    /// Every `MorphNode` configuration — default, position + normal, relative,
    /// color (alpha and rgb-only), previous-frame, and the full instanced
    /// surface — emits a naga-valid WGSL module with a `@vertex main` entry
    /// point.
    #[test]
    fn morph_validates() {
        let configurations = [
            MorphNode::default(),
            MorphNode {
                influences: vec![0.5, 0.5],
                morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                morph_normals: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                has_normal: true,
                ..Default::default()
            },
            MorphNode {
                morph_targets_relative: true,
                influences: vec![1.0],
                morph_positions: vec![[1.0, 0.0, 0.0]],
                ..Default::default()
            },
            MorphNode {
                influences: vec![0.5],
                has_color: true,
                morph_colors: vec![[1.0, 0.0, 0.0, 1.0]],
                has_color_alpha: true,
                ..Default::default()
            },
            MorphNode {
                influences: vec![0.5],
                has_color: true,
                morph_colors: vec![[1.0, 0.0, 0.0, 1.0]],
                has_color_alpha: false,
                ..Default::default()
            },
            MorphNode {
                influences: vec![0.5],
                needs_previous_data: true,
                ..Default::default()
            },
            MorphNode {
                influences: vec![0.25, 0.25],
                morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                is_instanced: true,
                instance_influences: vec![0.5, 0.25, 0.25],
                needs_previous_data: true,
                previous_instance_influences: vec![0.0, 0.5, 0.5],
                has_color: true,
                morph_colors: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
                has_color_alpha: true,
                ..Default::default()
            },
        ];
        for (index, node) in configurations.iter().enumerate() {
            let shader = node.validate().unwrap_or_else(|error| {
                panic!(
                    "morph configuration {index} failed: {error}\n{}",
                    node.emit_wgsl()
                )
            });
            assert!(
                shader.has_entry_point("main", naga::ShaderStage::Vertex),
                "morph configuration {index} has no vertex entry point"
            );
        }
    }

    // -----------------------------------------------------------------
    // Cross-cutting: determinism, formatting, Send/Sync.
    // -----------------------------------------------------------------

    #[test]
    fn wgsl_emission_is_deterministic() {
        let skinning = SkinningNode {
            bone_matrices: vec![translation(1.0, 2.0, 3.0)],
            has_tangent: true,
            ..Default::default()
        };
        let skinning_previous = SkinningNode {
            bone_matrices: vec![translation(1.0, 2.0, 3.0)],
            previous_bone_matrices: vec![translation(4.0, 5.0, 6.0)],
            needs_previous_data: true,
            ..Default::default()
        };
        let morph = MorphNode {
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            has_normal: true,
            ..Default::default()
        };
        let morph_full = MorphNode {
            influences: vec![0.5, 0.5],
            morph_positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            has_normal: true,
            has_color: true,
            morph_colors: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
            has_color_alpha: true,
            is_instanced: true,
            instance_influences: vec![0.5, 0.5, 0.5, 1.0, 0.5, 0.5],
            needs_previous_data: true,
            previous_instance_influences: vec![0.0, 0.5, 0.5, 1.0, 0.5, 0.5],
            ..Default::default()
        };
        let instanced = InstancedMeshNode {
            instance_matrices: vec![translation(1.0, 0.0, 0.0)],
            ..Default::default()
        };
        let batched = BatchedMeshNode {
            matrices: vec![translation(1.0, 0.0, 0.0)],
            ..Default::default()
        };
        for _ in 0..3 {
            assert_eq!(skinning.emit_wgsl(), skinning.emit_wgsl());
            assert_eq!(skinning_previous.emit_wgsl(), skinning_previous.emit_wgsl());
            assert_eq!(skinning.emit_compute_wgsl(), skinning.emit_compute_wgsl());
            assert_eq!(morph.emit_wgsl(), morph.emit_wgsl());
            assert_eq!(morph_full.emit_wgsl(), morph_full.emit_wgsl());
            assert_eq!(instanced.emit_wgsl(), instanced.emit_wgsl());
            assert_eq!(batched.emit_wgsl(), batched.emit_wgsl());
        }
    }

    #[test]
    fn wgsl_float_formatting() {
        assert_eq!(wgsl_float(1.0), "1.0");
        assert_eq!(wgsl_float(-0.0), "-0.0");
        assert_eq!(wgsl_float(0.1), "0.1");
        assert_eq!(wgsl_float(1e-10), "1e-10");
        assert_eq!(wgsl_float(f32::INFINITY), "3.4028235e38");
        assert_eq!(wgsl_float(f32::NEG_INFINITY), "-3.4028235e38");
        assert_eq!(wgsl_float(f32::NAN), "0.0");
        // Every emitted literal must round-trip through WGSL parsing.
        let source = format!(
            "const A: f32 = {};\nconst B: f32 = {};\nconst C: f32 = {};\n@vertex\nfn main() -> @builtin(position) vec4<f32> {{ return vec4<f32>(A + B + C, 0.0, 0.0, 1.0); }}\n",
            wgsl_float(1.5),
            wgsl_float(-2.25),
            wgsl_float(1e20)
        );
        assert!(validate_wgsl(&source).is_ok(), "{source}");
    }

    #[test]
    fn wgsl_mat4_const_round_trip() {
        let matrix = Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2);
        let source = format!(
            "{}\n@vertex\nfn main() -> @builtin(position) vec4<f32> {{ return M[3]; }}\n",
            wgsl_mat4_const("M", &matrix)
        );
        assert!(validate_wgsl(&source).is_ok(), "{source}");
    }

    #[test]
    fn wgsl_array_const_round_trip() {
        // `array<f32, N>` (morph influences) and `array<mat4x4<f32>, N>`
        // (previous bone matrices) must both parse and validate.
        let source = format!(
            "{}\n{}\n@vertex\nfn main() -> @builtin(position) vec4<f32> {{ return vec4<f32>(F[0] + M[0][0][0], 0.0, 0.0, 1.0); }}\n",
            wgsl_f32_array_const("F", &[0.5, 0.25]),
            wgsl_mat4_array_const("M", &[Matrix4::IDENTITY, Matrix4::IDENTITY])
        );
        if let Err(error) = validate_wgsl(&source) {
            panic!("{error}\n--- source ---\n{source}");
        }
    }

    #[test]
    fn nodes_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SkinningNode>();
        assert_send_sync::<MorphNode>();
        assert_send_sync::<BatchedMeshNode>();
        assert_send_sync::<InstancedMeshNode>();
        assert_send_sync::<SkinningBuilder>();
        assert_send_sync::<MorphBuilder>();
        assert_send_sync::<BatchedMeshBuilder>();
        assert_send_sync::<InstancedMeshBuilder>();
    }

    #[test]
    fn bind_group_constants_match_contract() {
        assert_eq!(STORAGE_GROUP, 2);
        assert_eq!(INSTANCES_BINDING, 2);
        assert_eq!(BONE_MATRICES_BINDING, 3);
        assert_eq!(MORPH_TARGETS_BINDING, 4);
        // Compute-pass extension of CONTRACTS.md §9.4 (bindings 0..=4 frozen).
        assert_eq!(COMPUTE_VERTEX_DATA_BINDING, 5);
        assert_eq!(COMPUTE_OUTPUT_BINDING, 6);
    }
}
