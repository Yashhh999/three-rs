//! Morph targets — `MorphTarget`, `MorphTargets`, `MorphNormals` and the
//! morph-blending math from Three.js r188.
//!
//! # Upstream mapping
//!
//! Three.js stores morph targets on `BufferGeometry` as
//! `morphAttributes: { position: BufferAttribute[], normal: BufferAttribute[] }`
//! and on `Mesh` / `Points` / `Line` as `morphTargetInfluences: number[]` plus
//! `morphTargetDictionary: { [name]: index }`. The relative-vs-absolute blend
//! lives in `Mesh.getVertexAttribute` and is gated by
//! `BufferGeometry.morphTargetsRelative`.
//!
//! This module factorises that data and math into three pieces:
//!
//! * [`MorphTarget`] — one named morph target: flat `positions` / `normals`
//!   arrays (3 `f32`s per vertex, column-independent, GPU-upload friendly).
//! * [`MorphTargets`] / [`MorphNormals`] — type aliases for `Vec<MorphTarget>`,
//!   matching the frozen contract (`CONTRACTS.md` §8).
//! * [`apply_morph_positions`] / [`apply_morph_normals`] — the exact
//!   `Mesh.getVertexAttribute` blend, and [`update_morph_targets`] — the exact
//!   `Mesh.updateMorphTargets` initialisation.
//!
//! # Dependency note
//!
//! `three-animation` cannot depend on `three-geometries` (the workspace
//! dependency graph is acyclic), so morph target data is stored here as plain
//! `Vec<f32>` rather than as `BufferAttribute`s. Loaders extract the morph
//! attributes from a geometry into [`MorphTarget`] values.
//!
//! ```
//! use three_animation::{
//!     apply_morph_positions, update_morph_targets, MorphTarget,
//! };
//! use three_math::Vector3;
//!
//! let morph = MorphTarget::with_positions("smile", vec![1.0, 0.0, 0.0]);
//! let (influences, dictionary) = update_morph_targets(&[morph.name.clone()]);
//! assert_eq!(influences, vec![0.0]);
//! assert_eq!(dictionary.get("smile"), Some(&0));
//!
//! let mut vertex = Vector3::new(0.0, 0.0, 0.0);
//! apply_morph_positions(&mut vertex, 0, &[morph], &[1.0], true);
//! assert_eq!(vertex, Vector3::new(1.0, 0.0, 0.0));
//! ```

// 1:1 JavaScript parity requires the exact `influence === 0` short-circuit,
// which clippy::float_cmp would otherwise flag.
#![allow(clippy::float_cmp)]
// `HashMap::insert` returns the previous value; discarding it is intended.
#![allow(unused_results)]

use std::collections::HashMap;

use three_math::Vector3;

/// A single morph target: a named set of position and/or normal values.
///
/// `positions` and `normals` are flat arrays holding **3 `f32`s per vertex**
/// (x, y, z triplets), mirroring the underlying `BufferAttribute.array` storage
/// so they can be uploaded to the GPU without marshalling. A morph target may
/// carry only positions, only normals, or both.
///
/// When [`BufferGeometry.morphTargetsRelative`](https://github.com/mrdoob/three.js/blob/dev/src/core/BufferGeometry.js)
/// is `false` (the default) the values are **absolute** vertex positions /
/// normals; when it is `true` they are **deltas** added to the base value.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTarget {
    /// The morph target name. Used as the key of
    /// `Mesh.morphTargetDictionary`; empty names fall back to the index string
    /// (upstream `morphAttribute[m].name || String(m)`).
    pub name: String,
    /// Flat position values, 3 `f32`s per vertex (x, y, z).
    pub positions: Vec<f32>,
    /// Flat normal values, 3 `f32`s per vertex (x, y, z).
    pub normals: Vec<f32>,
}

impl MorphTarget {
    /// Constructs an empty morph target with the given `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            positions: Vec::new(),
            normals: Vec::new(),
        }
    }

    /// Constructs a morph target with the given `name` and flat `positions`.
    ///
    /// `positions` must hold 3 `f32`s per vertex.
    #[must_use]
    pub fn with_positions(name: &str, positions: Vec<f32>) -> Self {
        Self {
            name: name.to_string(),
            positions,
            normals: Vec::new(),
        }
    }

    /// Constructs a morph target with the given `name`, flat `positions` and
    /// flat `normals`.
    #[must_use]
    pub fn with_positions_and_normals(name: &str, positions: Vec<f32>, normals: Vec<f32>) -> Self {
        Self {
            name: name.to_string(),
            positions,
            normals,
        }
    }

    /// Returns the number of vertices described by this morph target.
    ///
    /// Uses the `positions` array when present, otherwise the `normals` array;
    /// both are 3 `f32`s per vertex. A trailing partial triplet is ignored.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        if self.positions.is_empty() {
            self.normals.len() / 3
        } else {
            self.positions.len() / 3
        }
    }

    /// Returns `true` if this morph target describes no vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertex_count() == 0
    }

    /// Reads the morphed position of `vertex` as a [`Vector3`].
    ///
    /// Returns `None` when the vertex index is out of range or the target has
    /// no position data.
    #[must_use]
    pub fn position_at(&self, vertex: usize) -> Option<Vector3> {
        let start = vertex.checked_mul(3)?;
        let values = self.positions.get(start..)?;
        Some(Vector3::new(
            *values.first()?,
            *values.get(1)?,
            *values.get(2)?,
        ))
    }

    /// Reads the morphed normal of `vertex` as a [`Vector3`].
    ///
    /// Returns `None` when the vertex index is out of range or the target has
    /// no normal data.
    #[must_use]
    pub fn normal_at(&self, vertex: usize) -> Option<Vector3> {
        let start = vertex.checked_mul(3)?;
        let values = self.normals.get(start..)?;
        Some(Vector3::new(
            *values.first()?,
            *values.get(1)?,
            *values.get(2)?,
        ))
    }

    /// Appends a position triplet `(x, y, z)` for the next vertex.
    pub fn push_position(&mut self, x: f32, y: f32, z: f32) {
        self.positions.push(x);
        self.positions.push(y);
        self.positions.push(z);
    }

    /// Appends a normal triplet `(x, y, z)` for the next vertex.
    pub fn push_normal(&mut self, x: f32, y: f32, z: f32) {
        self.normals.push(x);
        self.normals.push(y);
        self.normals.push(z);
    }

    /// Sets the position triplet of `vertex`, extending the array with zeros
    /// when `vertex` is past the end.
    ///
    /// Mirrors `BufferAttribute.setXYZ` for a growable array.
    pub fn set_position_at(&mut self, vertex: usize, position: Vector3) {
        let start = match vertex.checked_mul(3) {
            Some(start) => start,
            None => return,
        };
        let needed = start + 3;
        if self.positions.len() < needed {
            self.positions.resize(needed, 0.0);
        }
        self.positions[start] = position.x;
        self.positions[start + 1] = position.y;
        self.positions[start + 2] = position.z;
    }

    /// Sets the normal triplet of `vertex`, extending the array with zeros
    /// when `vertex` is past the end.
    pub fn set_normal_at(&mut self, vertex: usize, normal: Vector3) {
        let start = match vertex.checked_mul(3) {
            Some(start) => start,
            None => return,
        };
        let needed = start + 3;
        if self.normals.len() < needed {
            self.normals.resize(needed, 0.0);
        }
        self.normals[start] = normal.x;
        self.normals[start + 1] = normal.y;
        self.normals[start + 2] = normal.z;
    }
}

/// A list of morph targets, typically the `position` morph attributes of a
/// geometry. Frozen contract alias: `MorphTargets = Vec<MorphTarget>`.
pub type MorphTargets = Vec<MorphTarget>;

/// A list of morph targets for normals, typically the `normal` morph
/// attributes of a geometry. Frozen contract alias: `MorphNormals = Vec<MorphTarget>`.
pub type MorphNormals = Vec<MorphTarget>;

/// Blends the position morph targets into `target` **in place**.
///
/// This is the exact morph section of `Mesh.getVertexAttribute(name = "position", ...)`:
///
/// 1. `target` already holds the un-morphed base position on entry.
/// 2. For every morph target `i` with a non-zero influence, read the morphed
///    value at `vertex`.
/// 3. When `relative` is `true` (`morphTargetsRelative`), accumulate
///    `delta += morphed * influence`; otherwise accumulate
///    `delta += (morphed - base) * influence`.
/// 4. Add the accumulated delta to `target`.
///
/// A zero influence short-circuits (upstream `if (influence === 0) continue`),
/// and a missing vertex / influence is treated as zero contribution.
///
/// ```
/// use three_animation::{apply_morph_positions, MorphTarget};
/// use three_math::Vector3;
///
/// // Absolute morph: a single target at full influence replaces the base.
/// let morph = MorphTarget::with_positions("m", vec![10.0, 0.0, 0.0]);
/// let mut vertex = Vector3::new(2.0, 0.0, 0.0);
/// apply_morph_positions(&mut vertex, 0, &[morph], &[1.0], false);
/// assert_eq!(vertex, Vector3::new(10.0, 0.0, 0.0));
/// ```
pub fn apply_morph_positions(
    target: &mut Vector3,
    vertex: usize,
    morphs: &[MorphTarget],
    influences: &[f32],
    relative: bool,
) {
    apply_morph(target, vertex, morphs, influences, relative, false);
}

/// Blends the normal morph targets into `target` **in place**.
///
/// Identical math to [`apply_morph_positions`] but reads [`MorphTarget::normal_at`].
/// Used by `Mesh.getVertexAttribute(name = "normal", ...)`.
pub fn apply_morph_normals(
    target: &mut Vector3,
    vertex: usize,
    morphs: &[MorphTarget],
    influences: &[f32],
    relative: bool,
) {
    apply_morph(target, vertex, morphs, influences, relative, true);
}

/// Shared implementation of [`apply_morph_positions`] and [`apply_morph_normals`].
fn apply_morph(
    target: &mut Vector3,
    vertex: usize,
    morphs: &[MorphTarget],
    influences: &[f32],
    relative: bool,
    use_normals: bool,
) {
    let base = *target;
    let mut delta_x = 0.0_f32;
    let mut delta_y = 0.0_f32;
    let mut delta_z = 0.0_f32;

    for (i, morph) in morphs.iter().enumerate() {
        let influence = influences.get(i).copied().unwrap_or(0.0);
        if influence == 0.0 {
            continue;
        }
        let morphed = if use_normals {
            morph.normal_at(vertex)
        } else {
            morph.position_at(vertex)
        };
        let Some(morphed) = morphed else {
            continue;
        };
        if relative {
            delta_x += morphed.x * influence;
            delta_y += morphed.y * influence;
            delta_z += morphed.z * influence;
        } else {
            delta_x += (morphed.x - base.x) * influence;
            delta_y += (morphed.y - base.y) * influence;
            delta_z += (morphed.z - base.z) * influence;
        }
    }

    target.x += delta_x;
    target.y += delta_y;
    target.z += delta_z;
}

/// Initialises `morphTargetInfluences` / `morphTargetDictionary`, mirroring
/// `Mesh.updateMorphTargets` (and the identical `Points` / `Line` overrides).
///
/// `names` is the list of morph target names taken from the **first** key of
/// `geometry.morphAttributes` (upstream `morphAttributes[keys[0]]`). Each
/// influence starts at `0`; the dictionary maps each name to its index. An
/// empty name falls back to the index string (`morphAttribute[m].name ||
/// String(m)`).
///
/// Returns `(influences, dictionary)`.
#[must_use]
pub fn update_morph_targets(names: &[String]) -> (Vec<f32>, HashMap<String, u32>) {
    let mut influences = Vec::with_capacity(names.len());
    let mut dictionary = HashMap::with_capacity(names.len());
    for (m, name) in names.iter().enumerate() {
        influences.push(0.0);
        let key = if name.is_empty() {
            m.to_string()
        } else {
            name.clone()
        };
        dictionary.insert(key, m as u32);
    }
    (influences, dictionary)
}

/// Extracts the morph target names from a `(name, MorphTargets)` list,
/// mirroring the `Object.keys(geometry.morphAttributes)` iteration.
///
/// Only the first attribute key contributes (upstream behaviour), so callers
/// typically pass a single entry. Returns the names in array order.
#[must_use]
pub fn morph_target_names(attributes: &[(String, MorphTargets)]) -> Vec<String> {
    attributes
        .first()
        .map(|(_, targets)| targets.iter().map(|target| target.name.clone()).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    // `assert!(x.is_empty())` is the idiomatic test assertion; clippy's
    // preferred `assert_eq!(x, [])` is less readable here.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use three_math::Vector3;

    fn approx_eq(a: Vector3, b: Vector3) -> bool {
        (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6 && (a.z - b.z).abs() < 1e-6
    }

    #[test]
    fn morph_target_constructors() {
        let empty = MorphTarget::new("empty");
        assert_eq!(empty.name, "empty");
        assert!(empty.positions.is_empty());
        assert!(empty.normals.is_empty());
        assert!(empty.is_empty());
        assert_eq!(empty.vertex_count(), 0);

        let with_positions = MorphTarget::with_positions("pos", vec![1.0, 2.0, 3.0]);
        assert_eq!(with_positions.vertex_count(), 1);
        assert!(!with_positions.is_empty());
        assert!(with_positions.normals.is_empty());

        let both = MorphTarget::with_positions_and_normals(
            "both",
            vec![1.0, 2.0, 3.0],
            vec![0.0, 1.0, 0.0],
        );
        assert_eq!(both.vertex_count(), 1);
        assert_eq!(both.normals, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn morph_target_position_at() {
        let morph = MorphTarget::with_positions(
            "m",
            vec![
                1.0, 2.0, 3.0, // vertex 0
                4.0, 5.0, 6.0, // vertex 1
            ],
        );
        assert_eq!(morph.position_at(0), Some(Vector3::new(1.0, 2.0, 3.0)));
        assert_eq!(morph.position_at(1), Some(Vector3::new(4.0, 5.0, 6.0)));
        assert_eq!(morph.position_at(2), None);
        assert_eq!(morph.normal_at(0), None);
    }

    #[test]
    fn morph_target_normal_at() {
        let morph = MorphTarget::with_positions_and_normals(
            "m",
            vec![],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        );
        assert_eq!(morph.normal_at(0), Some(Vector3::new(0.0, 1.0, 0.0)));
        assert_eq!(morph.normal_at(1), Some(Vector3::new(0.0, 0.0, 1.0)));
        assert_eq!(morph.normal_at(2), None);
        assert_eq!(morph.vertex_count(), 2);
    }

    #[test]
    fn morph_target_push_and_set() {
        let mut morph = MorphTarget::new("m");
        morph.push_position(1.0, 2.0, 3.0);
        morph.push_normal(0.0, 1.0, 0.0);
        assert_eq!(morph.positions, vec![1.0, 2.0, 3.0]);
        assert_eq!(morph.normals, vec![0.0, 1.0, 0.0]);

        morph.set_position_at(2, Vector3::new(7.0, 8.0, 9.0));
        assert_eq!(morph.positions.len(), 9);
        assert_eq!(morph.position_at(2), Some(Vector3::new(7.0, 8.0, 9.0)));
        // Gap vertex 1 is zero-filled.
        assert_eq!(morph.position_at(1), Some(Vector3::ZERO));

        morph.set_normal_at(1, Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(morph.normal_at(1), Some(Vector3::new(0.0, 0.0, 1.0)));
    }

    #[test]
    fn morph_target_set_position_overflow_safe() {
        // usize::MAX * 3 overflows; set_position_at must be a no-op, not panic.
        let mut morph = MorphTarget::new("m");
        morph.set_position_at(usize::MAX, Vector3::new(1.0, 1.0, 1.0));
        assert!(morph.positions.is_empty());
        assert_eq!(morph.position_at(usize::MAX), None);
    }

    #[test]
    fn morph_targets_type_aliases() {
        // The frozen contract aliases are plain Vec<MorphTarget>.
        let targets: MorphTargets = vec![MorphTarget::new("a"), MorphTarget::new("b")];
        let normals: MorphNormals = vec![MorphTarget::new("n")];
        assert_eq!(targets.len(), 2);
        assert_eq!(normals.len(), 1);
    }

    #[test]
    fn morph_target_influences() {
        // update_morph_targets initialises every influence to 0 and builds the
        // name -> index dictionary (Mesh.updateMorphTargets).
        let names = vec![
            "smile".to_string(),
            "frown".to_string(),
            "blink".to_string(),
        ];
        let (influences, dictionary) = update_morph_targets(&names);
        assert_eq!(influences, vec![0.0, 0.0, 0.0]);
        assert_eq!(dictionary.get("smile"), Some(&0));
        assert_eq!(dictionary.get("frown"), Some(&1));
        assert_eq!(dictionary.get("blink"), Some(&2));
        assert_eq!(dictionary.len(), 3);
    }

    #[test]
    fn morph_target_influences_empty_name_fallback() {
        // Upstream: `morphAttribute[m].name || String(m)`.
        let names = vec![String::new(), "named".to_string()];
        let (_, dictionary) = update_morph_targets(&names);
        assert_eq!(dictionary.get("0"), Some(&0));
        assert_eq!(dictionary.get("named"), Some(&1));
    }

    #[test]
    fn morph_target_influences_empty() {
        let (influences, dictionary) = update_morph_targets(&[]);
        assert!(influences.is_empty());
        assert!(dictionary.is_empty());
    }

    #[test]
    fn morph_targets_relative() {
        // Relative morph: result = base + sum(morph * influence).
        let morph = MorphTarget::with_positions("delta", vec![1.0, 0.0, 0.0]);
        let mut vertex = Vector3::new(2.0, 0.0, 0.0);
        apply_morph_positions(&mut vertex, 0, std::slice::from_ref(&morph), &[0.5], true);
        assert!(approx_eq(vertex, Vector3::new(2.5, 0.0, 0.0)));

        // Full influence adds the whole delta.
        let mut vertex = Vector3::new(2.0, 0.0, 0.0);
        apply_morph_positions(&mut vertex, 0, &[morph], &[1.0], true);
        assert!(approx_eq(vertex, Vector3::new(3.0, 0.0, 0.0)));
    }

    #[test]
    fn morph_targets_absolute() {
        // Absolute morph: result = base + sum((morph - base) * influence).
        let morph = MorphTarget::with_positions("abs", vec![10.0, 0.0, 0.0]);
        let mut vertex = Vector3::new(2.0, 0.0, 0.0);
        apply_morph_positions(&mut vertex, 0, std::slice::from_ref(&morph), &[1.0], false);
        assert!(approx_eq(vertex, Vector3::new(10.0, 0.0, 0.0)));

        // Half influence lerps halfway between base and morph.
        let mut vertex = Vector3::new(2.0, 0.0, 0.0);
        apply_morph_positions(&mut vertex, 0, &[morph], &[0.5], false);
        assert!(approx_eq(vertex, Vector3::new(6.0, 0.0, 0.0)));
    }

    #[test]
    fn morph_targets_zero_influence_short_circuits() {
        let morph = MorphTarget::with_positions("m", vec![100.0, 100.0, 100.0]);
        let mut vertex = Vector3::new(1.0, 2.0, 3.0);
        apply_morph_positions(&mut vertex, 0, &[morph], &[0.0], true);
        assert!(approx_eq(vertex, Vector3::new(1.0, 2.0, 3.0)));
    }

    #[test]
    fn morph_targets_multiple_influences() {
        let a = MorphTarget::with_positions("a", vec![1.0, 0.0, 0.0]);
        let b = MorphTarget::with_positions("b", vec![0.0, 1.0, 0.0]);
        let mut vertex = Vector3::new(0.0, 0.0, 0.0);
        apply_morph_positions(&mut vertex, 0, &[a, b], &[0.25, 0.5], true);
        assert!(approx_eq(vertex, Vector3::new(0.25, 0.5, 0.0)));
    }

    #[test]
    fn morph_targets_missing_vertex_is_ignored() {
        let morph = MorphTarget::with_positions("m", vec![1.0, 0.0, 0.0]);
        let mut vertex = Vector3::new(5.0, 5.0, 5.0);
        // Vertex 1 is out of range for a 1-vertex morph: no contribution.
        apply_morph_positions(&mut vertex, 1, &[morph], &[1.0], true);
        assert!(approx_eq(vertex, Vector3::new(5.0, 5.0, 5.0)));
    }

    #[test]
    fn morph_normals_blend() {
        let morph = MorphTarget::with_positions_and_normals("n", vec![], vec![0.0, 0.0, 1.0]);
        let mut normal = Vector3::new(0.0, 1.0, 0.0);
        apply_morph_normals(&mut normal, 0, &[morph], &[1.0], true);
        assert!(approx_eq(normal, Vector3::new(0.0, 1.0, 1.0)));
    }

    #[test]
    fn morph_target_names_extracts_first_key() {
        let attributes: Vec<(String, MorphTargets)> = vec![
            (
                "position".to_string(),
                vec![MorphTarget::new("a"), MorphTarget::new("b")],
            ),
            ("normal".to_string(), vec![MorphTarget::new("n")]),
        ];
        assert_eq!(
            morph_target_names(&attributes),
            vec!["a".to_string(), "b".to_string()]
        );
        assert!(morph_target_names(&[]).is_empty());
    }
}
