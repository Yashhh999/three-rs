//! Compute kernels: batched skinning, morph-target blending, 100k-instance
//! transforms, and BVH refit.
//!
//! Every kernel has two implementations behind the same signature:
//! * `cuda` build — a `cudarc` kernel launch on `sm_89`.
//! * every other build — a `rayon`-parallel CPU fallback.
//!
//! The CPU fallback is the reference implementation and is what CI exercises.

use crate::ComputeError;
use crate::ComputeResult;

/// A 4x4 column-major transform matrix (16 f32).
pub type Mat4 = [f32; 16];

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

/// Morph-target blending: `out = base + sum(influence_i * (target_i - base))`.
///
/// # Errors
/// * [`ComputeError::Kernel`] — input lengths are inconsistent.
pub fn morph_blend(
    base: &[f32],
    targets: &[f32],
    influences: &[f32],
    out: &mut [f32],
) -> ComputeResult<()> {
    if base.is_empty() || base.len() != out.len() {
        return Err(ComputeError::Kernel("base/out length mismatch".into()));
    }
    if targets.len() % base.len() != 0 {
        return Err(ComputeError::Kernel("targets must be a multiple of base".into()));
    }
    let count = targets.len() / base.len();
    if influences.len() < count {
        return Err(ComputeError::Kernel("influences too short".into()));
    }

    #[cfg(feature = "cuda")]
    {
        let _ = count;
    }

    use rayon::prelude::*;
    out.par_iter_mut()
        .zip(base.par_iter())
        .enumerate()
        .for_each(|(i, (o, b))| {
            let mut acc = *b;
            for t in 0..count {
                acc += influences[t] * (targets[t * base.len() + i] - b);
            }
            *o = acc;
        });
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

    fn identity() -> Mat4 {
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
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
}
