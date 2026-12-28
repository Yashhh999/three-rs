//! `ShadowMap` — the shadow render-target atlas allocator and cascade config.
//!
//! This module is the CPU-side planning layer for shadow rendering. It owns no
//! `wgpu` resources; instead it answers two questions the renderer needs:
//!
//! 1. **Where** in the shadow atlas does each light's depth target live?
//!    [`ShadowMap::allocate`] carves `(x, y, w, h)` slots out of a 2D atlas and
//!    returns a [`ShadowMapSlot`]. Point-light cube shadows occupy a 3×2 grid
//!    of faces inside one slot.
//! 2. **Which matrices** drive a cascaded directional shadow?
//!    [`ShadowMap::cascade_config`] / [`CascadeConfig`] compute the split
//!    distances and the per-cascade `bias * projection` matrices.
//!
//! # Upstream reference
//!
//! The atlas slot model mirrors the viewport / frame-extent machinery of
//! `LightShadow` (`_viewports`, `_frameExtents`, `getViewportCount`) and the
//! cube-face layout of `WebGLShadowMap` / `PointShadowNode`. The cascade split
//! schemes are a 1:1 port of the `CSMShadowNode` helpers `uniformSplit`,
//! `logarithmicSplit` and `practicalSplit` (λ = 0.5) from
//! `examples/jsm/csm/CSMShadowNode.js`.
//!
//! # Atlas growth
//!
//! [`ShadowMap::allocate`] is infallible (the frozen contract returns a
//! [`ShadowMapSlot`], not an `Option`): when the current row is exhausted it
//! starts a new row, and when the atlas height is exhausted it grows the atlas
//! vertically. Query [`ShadowMap::atlas_size`] after allocating to learn the
//! final texture dimensions. [`ShadowMap::try_allocate`] is the bounded
//! variant that returns `None` instead of growing.

// 1:1 Three.js parity requires exact float comparisons (split-scheme guards
// such as `far <= near` and `near <= 0.0`).
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]

use three_math::{Matrix4, Vector2};

use crate::shadow::UNSIGNED_BYTE_TYPE;

/// The number of cascades in a cascaded directional shadow map.
///
/// The split scheme produces `CASCADE_COUNT + 1` split distances and
/// `CASCADE_COUNT` cascade matrices, matching the frozen contract's
/// `[Matrix4; 4]`.
pub const CASCADE_COUNT: usize = 4;

/// The light type a [`ShadowMapSlot`] is allocated for.
///
/// Determines the slot's footprint and face count: directional / spot shadows
/// use a single square viewport, point shadows use a 3×2 cube-face grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadowLightType {
    /// A directional light: one square viewport, one face.
    Directional,
    /// A point light: a 3×2 grid of cube faces (six faces total).
    Point,
    /// A spot light: one square viewport, one face.
    Spot,
}

impl ShadowLightType {
    /// Returns the number of render faces for this light type: `1` for
    /// directional / spot, `6` for point.
    #[must_use]
    pub fn face_count(self) -> u32 {
        match self {
            Self::Directional | Self::Spot => 1,
            Self::Point => 6,
        }
    }

    /// Returns the slot footprint `(width, height)` in texels for a shadow map
    /// of `resolution` texels per face.
    ///
    /// Directional / spot slots are `resolution × resolution`; point slots are
    /// `3 * resolution × 2 * resolution` (a 3×2 cube-face grid).
    #[must_use]
    pub fn slot_size(self, resolution: u32) -> (u32, u32) {
        match self {
            Self::Directional | Self::Spot => (resolution, resolution),
            Self::Point => (resolution * 3, resolution * 2),
        }
    }
}

/// The frustum split scheme used by [`CascadeConfig`] / [`ShadowMap::cascade_config`].
///
/// Mirrors the `mode` field of `CSMShadowNode` (`'uniform' | 'logarithmic' |
/// 'practical'`). The upstream `'custom'` scheme (a user callback) is not
/// representable here; callers that need custom splits can compute them and
/// build the matrices directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CascadeSplitMode {
    /// **Uniform** split: `near + (far - near) * i / N`. For `near = 0` this
    /// is the task-note scheme `[near, far/4, far/2, far*3/4, far]`.
    #[default]
    Uniform,
    /// **Practical** split (λ = 0.5): the average of the uniform and
    /// logarithmic schemes. This is the upstream `CSMShadowNode` default.
    Practical,
    /// **Logarithmic** split: `near * (far / near) ^ (i / N)`.
    Logarithmic,
}

/// A fully-computed cascade configuration.
///
/// Bundles the inputs (`resolution`, `near`, `far`, `split_mode`) with the
/// derived split distances and per-cascade matrices. Construct with
/// [`CascadeConfig::compute`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeConfig {
    /// The shadow map resolution in texels (per cascade).
    pub resolution: u32,
    /// The near plane of the cascade range.
    pub near: f32,
    /// The far plane of the cascade range.
    pub far: f32,
    /// The split scheme.
    pub split_mode: CascadeSplitMode,
    /// The `CASCADE_COUNT + 1` split distances in ascending order. `splits[0]`
    /// is `near` and `splits[CASCADE_COUNT]` is `far`.
    pub splits: [f32; CASCADE_COUNT + 1],
    /// The `CASCADE_COUNT` per-cascade shadow matrices. Each is
    /// `bias * orthographic_projection` for the cascade's depth range, with a
    /// unit `[-1, 1]` XY box (WebGL depth range). The renderer multiplies by
    /// the light's view matrix on the right and scales the XY box to the
    /// light frustum.
    pub matrices: [Matrix4; CASCADE_COUNT],
}

impl CascadeConfig {
    /// Computes the `CASCADE_COUNT + 1` split distances for `near` / `far`
    /// and `split_mode`, mirroring the upstream `CSMShadowNode` helpers.
    ///
    /// * **Uniform**: `near + (far - near) * i / N`.
    /// * **Logarithmic**: `near * (far / near) ^ (i / N)`.
    /// * **Practical** (λ = 0.5): `lerp(uniform, logarithmic, 0.5)`.
    ///
    /// `splits[0]` is always exactly `near` and `splits[N]` is always exactly
    /// `far` (the upstream helpers push `1.0` as the last normalized break,
    /// which scales back to `far`).
    #[must_use]
    pub fn compute_splits(
        near: f32,
        far: f32,
        split_mode: CascadeSplitMode,
    ) -> [f32; CASCADE_COUNT + 1] {
        let mut splits = [0.0f32; CASCADE_COUNT + 1];
        splits[0] = near;
        splits[CASCADE_COUNT] = far;

        // Guard degenerate ranges (far <= near, or non-finite inputs) which
        // would otherwise produce NaN / Infinity splits.
        if far.is_nan() || near.is_nan() || far <= near || near <= 0.0 {
            for (i, slot) in splits
                .iter_mut()
                .enumerate()
                .skip(1)
                .take(CASCADE_COUNT - 1)
            {
                *slot = near + (far - near) * (i as f32) / (CASCADE_COUNT as f32);
            }
            return splits;
        }

        match split_mode {
            CascadeSplitMode::Uniform => {
                for (i, slot) in splits
                    .iter_mut()
                    .enumerate()
                    .skip(1)
                    .take(CASCADE_COUNT - 1)
                {
                    *slot = near + (far - near) * (i as f32) / (CASCADE_COUNT as f32);
                }
            }
            CascadeSplitMode::Logarithmic => {
                let ratio = far / near;
                for (i, slot) in splits
                    .iter_mut()
                    .enumerate()
                    .skip(1)
                    .take(CASCADE_COUNT - 1)
                {
                    *slot = near * ratio.powf(i as f32 / CASCADE_COUNT as f32);
                }
            }
            CascadeSplitMode::Practical => {
                let ratio = far / near;
                for (i, slot) in splits
                    .iter_mut()
                    .enumerate()
                    .skip(1)
                    .take(CASCADE_COUNT - 1)
                {
                    let t = i as f32 / CASCADE_COUNT as f32;
                    let uniform = near + (far - near) * t;
                    let logarithmic = near * ratio.powf(t);
                    // MathUtils.lerp(uniform, logarithmic, 0.5)
                    *slot = uniform + (logarithmic - uniform) * 0.5;
                }
            }
        }
        splits
    }

    /// Computes a full [`CascadeConfig`] from the inputs.
    #[must_use]
    pub fn compute(resolution: u32, near: f32, far: f32, split_mode: CascadeSplitMode) -> Self {
        let splits = Self::compute_splits(near, far, split_mode);
        let mut matrices = [Matrix4::identity(); CASCADE_COUNT];
        for (i, matrix) in matrices.iter_mut().enumerate() {
            *matrix = cascade_matrix(splits[i], splits[i + 1]);
        }
        Self {
            resolution,
            near,
            far,
            split_mode,
            splits,
            matrices,
        }
    }
}

/// A rectangular slot carved out of the shadow atlas.
///
/// `(x, y)` is the top-left corner in texels and `(width, height)` the size.
/// Point-light slots span a 3×2 grid of cube faces; use
/// [`ShadowMapSlot::face_rect`] to retrieve the individual face rectangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowMapSlot {
    /// The top-left x coordinate in the atlas, in texels.
    pub x: u32,
    /// The top-left y coordinate in the atlas, in texels.
    pub y: u32,
    /// The slot width in texels.
    pub width: u32,
    /// The slot height in texels.
    pub height: u32,
    /// The light type this slot was allocated for.
    pub light_type: ShadowLightType,
    /// The requested resolution in texels per face.
    pub resolution: u32,
    /// The number of render faces (`1` or `6`).
    pub face_count: u32,
    /// The allocation index (the order in which the slot was carved).
    pub index: u32,
}

impl ShadowMapSlot {
    /// Returns the rectangle `(x, y, w, h)` of cube face `face` within the
    /// slot, or `None` when `face` is out of range.
    ///
    /// Directional / spot slots have a single face (`0`) covering the whole
    /// slot. Point slots lay the six faces out in a 3×2 grid, in the upstream
    /// cube-face order `+X, -X, +Y, -Y, +Z, -Z`.
    #[must_use]
    pub fn face_rect(&self, face: usize) -> Option<(u32, u32, u32, u32)> {
        if face >= self.face_count as usize {
            return None;
        }
        match self.light_type {
            ShadowLightType::Point => {
                let col = (face % 3) as u32;
                let row = (face / 3) as u32;
                Some((
                    self.x + col * self.resolution,
                    self.y + row * self.resolution,
                    self.resolution,
                    self.resolution,
                ))
            }
            ShadowLightType::Directional | ShadowLightType::Spot => {
                Some((self.x, self.y, self.width, self.height))
            }
        }
    }

    /// Returns `true` when this is a real, allocated slot.
    ///
    /// A slot is invalid when its footprint is empty (width or height is zero),
    /// which can only happen for the sentinel returned by a failed bounded
    /// allocation.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.width > 0 && self.height > 0
    }

    /// Returns the normalized `[0, 1]` viewport of the whole slot within an
    /// atlas of `atlas_width × atlas_height`.
    #[must_use]
    pub fn viewport(&self, atlas_width: u32, atlas_height: u32) -> [f32; 4] {
        if atlas_width == 0 || atlas_height == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        [
            self.x as f32 / atlas_width as f32,
            self.y as f32 / atlas_height as f32,
            self.width as f32 / atlas_width as f32,
            self.height as f32 / atlas_height as f32,
        ]
    }
}

/// The shadow render-target atlas allocator.
///
/// Carves `(x, y, w, h)` slots out of a 2D atlas using a shelf (row-based)
/// packing strategy. See the module documentation for the growth semantics.
///
/// ```rust
/// # use three_lights::shadow_map::{ShadowMap, ShadowLightType};
/// let mut atlas = ShadowMap::new(2048, 2048);
/// let slot = atlas.allocate(ShadowLightType::Directional, 1024);
/// assert_eq!((slot.x, slot.y, slot.width, slot.height), (0, 0, 1024, 1024));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowMap {
    /// The atlas width in texels (fixed).
    pub width: u32,
    /// The atlas height in texels (grows on demand).
    pub height: u32,
    /// The allocated slots, in allocation order.
    pub slots: Vec<ShadowMapSlot>,
    /// The current shelf cursor x (texels).
    cursor_x: u32,
    /// The current shelf cursor y (texels).
    cursor_y: u32,
    /// The height of the current shelf (row).
    row_height: u32,
    /// The default shadow-map color texture type (upstream `UnsignedByteType`).
    pub map_type: u32,
}

impl Default for ShadowMap {
    /// Returns a [`ShadowMap`] with a 2048×2048 atlas.
    fn default() -> Self {
        Self::new(2048, 2048)
    }
}

impl ShadowMap {
    /// Constructs a new shadow atlas allocator with the given initial
    /// `width × height` (texels). The height grows on demand; the width is
    /// fixed.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            slots: Vec::new(),
            cursor_x: 0,
            cursor_y: 0,
            row_height: 0,
            map_type: UNSIGNED_BYTE_TYPE,
        }
    }

    /// Allocates a slot for `light_type` at `resolution` texels per face.
    ///
    /// Infallible: starts a new shelf row when the current row is exhausted and
    /// grows the atlas height when the bottom is reached. Query
    /// [`ShadowMap::atlas_size`] for the final texture dimensions.
    #[must_use]
    pub fn allocate(&mut self, light_type: ShadowLightType, resolution: u32) -> ShadowMapSlot {
        let resolution = resolution.max(1);
        let (slot_width, slot_height) = light_type.slot_size(resolution);

        // Start a new row when the current one cannot fit the slot.
        if self.cursor_x + slot_width > self.width {
            self.cursor_x = 0;
            self.cursor_y = self.cursor_y.saturating_add(self.row_height);
            self.row_height = 0;
        }

        // Grow the atlas vertically when the bottom is reached.
        let required_height = self.cursor_y.saturating_add(slot_height);
        if required_height > self.height {
            self.height = required_height;
        }

        let index = self.slots.len() as u32;
        let slot = ShadowMapSlot {
            x: self.cursor_x,
            y: self.cursor_y,
            width: slot_width,
            height: slot_height,
            light_type,
            resolution,
            face_count: light_type.face_count(),
            index,
        };

        self.cursor_x = self.cursor_x.saturating_add(slot_width);
        self.row_height = self.row_height.max(slot_height);
        self.slots.push(slot);
        slot
    }

    /// Allocates a slot without growing the atlas.
    ///
    /// Returns `None` when the slot does not fit in the remaining space of the
    /// current row or the atlas height. Unlike [`ShadowMap::allocate`], this
    /// never moves to a new row implicitly — it only succeeds if the slot fits
    /// at the current cursor position.
    #[must_use]
    pub fn try_allocate(
        &mut self,
        light_type: ShadowLightType,
        resolution: u32,
    ) -> Option<ShadowMapSlot> {
        let resolution = resolution.max(1);
        let (slot_width, slot_height) = light_type.slot_size(resolution);

        if self.cursor_x + slot_width > self.width {
            return None;
        }
        if self.cursor_y + slot_height > self.height {
            return None;
        }

        let index = self.slots.len() as u32;
        let slot = ShadowMapSlot {
            x: self.cursor_x,
            y: self.cursor_y,
            width: slot_width,
            height: slot_height,
            light_type,
            resolution,
            face_count: light_type.face_count(),
            index,
        };
        self.cursor_x = self.cursor_x.saturating_add(slot_width);
        self.row_height = self.row_height.max(slot_height);
        self.slots.push(slot);
        Some(slot)
    }

    /// Computes the `CASCADE_COUNT` per-cascade shadow matrices for a
    /// directional light (see [`CascadeConfig::compute`]).
    ///
    /// This is the frozen-contract `cascade_config(resolution, near, far,
    /// split_mode) -> [Matrix4; 4]`.
    #[must_use]
    pub fn cascade_config(
        &self,
        resolution: u32,
        near: f32,
        far: f32,
        split_mode: CascadeSplitMode,
    ) -> [Matrix4; CASCADE_COUNT] {
        CascadeConfig::compute(resolution, near, far, split_mode).matrices
    }

    /// Returns the current atlas dimensions `(width, height)` in texels.
    #[must_use]
    pub fn atlas_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the number of allocated slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when no slots have been allocated.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Removes all allocated slots and resets the allocator cursor.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.row_height = 0;
    }

    /// Returns the slot with the given allocation `index`, or `None`.
    #[must_use]
    pub fn slot(&self, index: usize) -> Option<&ShadowMapSlot> {
        self.slots.get(index)
    }
}

/// Builds the per-cascade shadow matrix `bias * orthographic_projection`.
///
/// The orthographic projection uses a unit `[-1, 1]` XY box and the cascade's
/// `[near, far]` depth range with the WebGL (non-reversed) depth mapping. The
/// bias maps NDC `[-1, 1]` to the normalized `[0, 1]` atlas range. The
/// resulting matrix is a *template*: the renderer multiplies by the light's
/// view matrix on the right and scales the XY box to the light frustum.
fn cascade_matrix(near: f32, far: f32) -> Matrix4 {
    // Orthographic projection (WebGL, non-reversed) over the unit [-1, 1] XY
    // box: x = 2 / (right - left) = 1, y = 2 / (top - bottom) = 1, and the
    // centre offsets a = b = 0.
    let c = -2.0 / (far - near);
    let d = -(far + near) / (far - near);

    let mut projection = Matrix4::identity();
    projection.elements = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, c, 0.0, //
        0.0, 0.0, d, 1.0,
    ];

    // Bias: NDC [-1, 1] -> [0, 1], Z mapped by the projection.
    let mut bias = Matrix4::identity();
    bias.elements = [
        0.5, 0.0, 0.0, 0.0, //
        0.0, 0.5, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.0, //
        0.5, 0.5, 0.5, 1.0,
    ];

    let mut result = Matrix4::identity();
    result.multiply_matrices(&bias, &projection);
    result
}

/// Returns the default shadow-map color texture type (upstream
/// `UnsignedByteType = 1009`).
#[must_use]
pub const fn default_map_type() -> u32 {
    UNSIGNED_BYTE_TYPE
}

/// Returns the frame extents of a `CASCADE_COUNT`-cascade 2×2 atlas.
///
/// The frame extents are the number of viewports per axis, i.e. `(2, 2)`.
#[must_use]
pub const fn cascade_frame_extents() -> Vector2 {
    Vector2::new(2.0, 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::Vector4;

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    #[test]
    fn shadow_map_allocate_slot() {
        // Acceptance: shadow_map_allocate_slot.
        let mut atlas = ShadowMap::new(2048, 2048);
        let slot = atlas.allocate(ShadowLightType::Directional, 1024);
        assert_eq!(slot.x, 0);
        assert_eq!(slot.y, 0);
        assert_eq!(slot.width, 1024);
        assert_eq!(slot.height, 1024);
        assert_eq!(slot.face_count, 1);
        assert_eq!(slot.index, 0);
        assert!(slot.is_valid());
        assert_eq!(slot.light_type, ShadowLightType::Directional);
        assert_eq!(atlas.len(), 1);
        assert!(!atlas.is_empty());
    }

    #[test]
    fn shadow_map_atlas_layout() {
        // Acceptance: shadow_map_atlas_layout.
        let mut atlas = ShadowMap::new(2048, 2048);

        // Two 1024-wide directional slots fit side by side.
        let a = atlas.allocate(ShadowLightType::Directional, 1024);
        let b = atlas.allocate(ShadowLightType::Directional, 1024);
        assert_eq!((a.x, a.y), (0, 0));
        assert_eq!((b.x, b.y), (1024, 0));

        // A third slot wraps to the next row.
        let c = atlas.allocate(ShadowLightType::Directional, 1024);
        assert_eq!((c.x, c.y), (0, 1024));

        // A 512 slot fits next to c.
        let d = atlas.allocate(ShadowLightType::Spot, 512);
        assert_eq!((d.x, d.y), (1024, 1024));
        assert_eq!(d.width, 512);
        assert_eq!(d.height, 512);

        assert_eq!(atlas.atlas_size(), (2048, 2048));
        assert_eq!(atlas.len(), 4);
    }

    #[test]
    fn shadow_map_atlas_grows_vertically() {
        let mut atlas = ShadowMap::new(1024, 1024);
        let a = atlas.allocate(ShadowLightType::Directional, 1024);
        assert_eq!((a.x, a.y), (0, 0));
        // Second 1024 slot cannot fit on the same row (width 1024) nor below
        // (height 1024), so the atlas grows.
        let b = atlas.allocate(ShadowLightType::Directional, 1024);
        assert_eq!((b.x, b.y), (0, 1024));
        assert_eq!(atlas.atlas_size(), (1024, 2048));
    }

    #[test]
    fn shadow_map_try_allocate_bounded() {
        let mut atlas = ShadowMap::new(1024, 1024);
        let a = atlas.try_allocate(ShadowLightType::Directional, 1024);
        assert!(a.is_some());
        // No room left on the row or below.
        let b = atlas.try_allocate(ShadowLightType::Directional, 1024);
        assert!(b.is_none());
        assert_eq!(atlas.len(), 1);
        assert_eq!(atlas.atlas_size(), (1024, 1024));
    }

    #[test]
    fn shadow_map_point_cube_slot() {
        let mut atlas = ShadowMap::new(2048, 2048);
        let slot = atlas.allocate(ShadowLightType::Point, 512);
        // 3x2 grid: 1536 x 1024.
        assert_eq!(slot.width, 1536);
        assert_eq!(slot.height, 1024);
        assert_eq!(slot.face_count, 6);

        // Face order +X, -X, +Y, -Y, +Z, -Z in a 3x2 grid.
        assert_eq!(slot.face_rect(0), Some((0, 0, 512, 512)));
        assert_eq!(slot.face_rect(1), Some((512, 0, 512, 512)));
        assert_eq!(slot.face_rect(2), Some((1024, 0, 512, 512)));
        assert_eq!(slot.face_rect(3), Some((0, 512, 512, 512)));
        assert_eq!(slot.face_rect(4), Some((512, 512, 512, 512)));
        assert_eq!(slot.face_rect(5), Some((1024, 512, 512, 512)));
        assert_eq!(slot.face_rect(6), None);

        // Normalized viewport of the whole slot.
        let vp = slot.viewport(2048, 2048);
        assert_near(vp[0], 0.0, 1e-6);
        assert_near(vp[1], 0.0, 1e-6);
        assert_near(vp[2], 0.75, 1e-6);
        assert_near(vp[3], 0.5, 1e-6);
    }

    #[test]
    fn shadow_map_clear_and_slot() {
        let mut atlas = ShadowMap::new(2048, 2048);
        let slot = atlas.allocate(ShadowLightType::Directional, 512);
        assert_eq!(atlas.slot(0), Some(&slot));
        assert_eq!(atlas.slot(1), None);
        atlas.clear();
        assert!(atlas.is_empty());
        assert_eq!(atlas.len(), 0);
        // The cursor is reset: the next allocation starts at the origin.
        let slot2 = atlas.allocate(ShadowLightType::Directional, 512);
        assert_eq!((slot2.x, slot2.y), (0, 0));
        assert_eq!(slot2.index, 0);
    }

    #[test]
    fn shadow_map_resolution_clamped() {
        let mut atlas = ShadowMap::new(2048, 2048);
        // A zero resolution is clamped to 1 texel.
        let slot = atlas.allocate(ShadowLightType::Directional, 0);
        assert_eq!(slot.width, 1);
        assert_eq!(slot.height, 1);
        assert!(slot.is_valid());
    }

    #[test]
    fn cascade_split_uniform() {
        let splits = CascadeConfig::compute_splits(0.0, 1000.0, CascadeSplitMode::Uniform);
        assert_eq!(splits, [0.0, 250.0, 500.0, 750.0, 1000.0]);

        let splits = CascadeConfig::compute_splits(10.0, 1000.0, CascadeSplitMode::Uniform);
        assert_near(splits[0], 10.0, 1e-5);
        assert_near(splits[1], 257.5, 1e-4);
        assert_near(splits[2], 505.0, 1e-4);
        assert_near(splits[3], 752.5, 1e-4);
        assert_near(splits[4], 1000.0, 1e-5);
    }

    #[test]
    fn cascade_split_logarithmic() {
        let splits = CascadeConfig::compute_splits(1.0, 10000.0, CascadeSplitMode::Logarithmic);
        assert_near(splits[0], 1.0, 1e-5);
        assert_near(splits[1], 10.0, 1e-3);
        assert_near(splits[2], 100.0, 1e-3);
        assert_near(splits[3], 1000.0, 1e-3);
        assert_near(splits[4], 10000.0, 1e-2);
    }

    #[test]
    fn cascade_split_practical() {
        let uniform = CascadeConfig::compute_splits(1.0, 10000.0, CascadeSplitMode::Uniform);
        let log = CascadeConfig::compute_splits(1.0, 10000.0, CascadeSplitMode::Logarithmic);
        let practical = CascadeConfig::compute_splits(1.0, 10000.0, CascadeSplitMode::Practical);
        for i in 0..5 {
            assert_near(practical[i], f32::midpoint(uniform[i], log[i]), 1e-3);
        }
    }

    #[test]
    fn cascade_split_degenerate_range() {
        // far <= near must not produce NaN / Infinity.
        let splits = CascadeConfig::compute_splits(100.0, 100.0, CascadeSplitMode::Uniform);
        for split in splits {
            assert!(split.is_finite(), "split = {split}");
        }
        let splits = CascadeConfig::compute_splits(0.0, 0.0, CascadeSplitMode::Logarithmic);
        for split in splits {
            assert!(split.is_finite(), "split = {split}");
        }
    }

    #[test]
    fn cascade_config_matrices() {
        let config = CascadeConfig::compute(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
        assert_eq!(config.resolution, 1024);
        assert_eq!(config.near, 0.5);
        assert_eq!(config.far, 500.0);
        assert_eq!(config.split_mode, CascadeSplitMode::Uniform);
        assert_eq!(config.splits.len(), CASCADE_COUNT + 1);
        assert_eq!(config.matrices.len(), CASCADE_COUNT);

        // Each cascade matrix maps its own depth range. The Z column encodes
        // c = -2 / (far - near) and d = -(far + near) / (far - near), scaled by
        // the 0.5 bias; the bias also adds a +0.5 Z offset.
        let m = &config.matrices[0].elements;
        let near = config.splits[0];
        let far = config.splits[1];
        let expected_c = 0.5 * (-2.0 / (far - near));
        let expected_d = 0.5 * (-(far + near) / (far - near)) + 0.5;
        assert_near(m[10], expected_c, 1e-5);
        assert_near(m[14], expected_d, 1e-5);

        // The matrices differ per cascade.
        assert_ne!(config.matrices[0], config.matrices[1]);
        assert_ne!(config.matrices[1], config.matrices[2]);
        assert_ne!(config.matrices[2], config.matrices[3]);
    }

    #[test]
    fn shadow_map_cascade_config_delegate() {
        let atlas = ShadowMap::new(2048, 2048);
        let matrices = atlas.cascade_config(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
        let config = CascadeConfig::compute(1024, 0.5, 500.0, CascadeSplitMode::Uniform);
        assert_eq!(matrices, config.matrices);
    }

    #[test]
    fn shadow_map_prelude() {
        // Acceptance: shadow_map_prelude — the prelude re-exports the atlas API.
        use crate::prelude::*;
        let mut atlas = ShadowMap::new(2048, 2048);
        let slot: ShadowMapSlot = atlas.allocate(ShadowLightType::Directional, 512);
        assert!(slot.is_valid());
        let _: CascadeSplitMode = CascadeSplitMode::Uniform;
        let _: CascadeConfig = CascadeConfig::compute(512, 0.5, 500.0, CascadeSplitMode::Uniform);
        let _: usize = CASCADE_COUNT;
    }

    #[test]
    fn shadow_light_type_face_counts() {
        assert_eq!(ShadowLightType::Directional.face_count(), 1);
        assert_eq!(ShadowLightType::Spot.face_count(), 1);
        assert_eq!(ShadowLightType::Point.face_count(), 6);
        assert_eq!(ShadowLightType::Directional.slot_size(512), (512, 512));
        assert_eq!(ShadowLightType::Spot.slot_size(512), (512, 512));
        assert_eq!(ShadowLightType::Point.slot_size(512), (1536, 1024));
    }

    #[test]
    fn cascade_frame_extents_and_defaults() {
        assert_eq!(cascade_frame_extents(), Vector2::new(2.0, 2.0));
        assert_eq!(default_map_type(), UNSIGNED_BYTE_TYPE);
        assert_eq!(ShadowMap::default().atlas_size(), (2048, 2048));
        assert_eq!(CascadeSplitMode::default(), CascadeSplitMode::Uniform);
        // Unused import guard for Vector4 (used by the prelude test above).
        let _ = Vector4::new(0.0, 0.0, 1.0, 1.0);
    }
}
