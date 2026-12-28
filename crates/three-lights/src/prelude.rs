//! # three-lights prelude
//!
//! The ergonomic entry point for the [`three-lights`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_lights::prelude::*;`
//! instead of importing from each module individually. The re-exports are
//! glob-based so that new public items added to a module automatically appear
//! in the prelude without this file needing to be touched.
//!
//! ```rust
//! use three_lights::prelude::*;
//!
//! let shadow = DirectionalLightShadow::new();
//! assert_eq!(shadow.camera.left, -5.0);
//!
//! let mut atlas = ShadowMap::new(2048, 2048);
//! let slot = atlas.allocate(ShadowLightType::Directional, 1024);
//! assert_eq!((slot.x, slot.y), (0, 0));
//! ```
//!
//! ## Modules re-exported
//!
//! * [`ambient_light`] — `AmbientLight`
//! * [`directional_light`] — `DirectionalLight`
//! * [`directional_shadow`] — `DirectionalLightShadow`
//! * [`hemisphere_light`] — `HemisphereLight`
//! * [`light`] — the `Light` trait
//! * [`light_probe`] — `LightProbe`
//! * [`point_light`] — `PointLight`
//! * [`point_shadow`] — `PointLightShadow`, the cube-face tables
//! * [`rect_area_light`] — `RectAreaLight`
//! * [`shadow`] — `LightShadow`, `ShadowCamera`, `UNSIGNED_BYTE_TYPE`
//! * [`shadow_map`] — `ShadowMap`, `ShadowMapSlot`, `ShadowLightType`,
//!   `CascadeConfig`, `CascadeSplitMode`, `CASCADE_COUNT`
//! * [`spot_light`] — `SpotLight`
//! * [`spot_shadow`] — `SpotLightShadow`

// NOTE: `prelude` itself is intentionally NOT re-exported (that would be a
// self-referential glob). Every other public module is.
#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]
pub use crate::ambient_light::*;
pub use crate::directional_light::*;
pub use crate::directional_shadow::*;
pub use crate::hemisphere_light::*;
pub use crate::light::*;
pub use crate::light_probe::*;
pub use crate::point_light::*;
pub use crate::point_shadow::*;
pub use crate::rect_area_light::*;
pub use crate::shadow::*;
pub use crate::shadow_map::*;
pub use crate::spot_light::*;
pub use crate::spot_shadow::*;

#[cfg(test)]
mod tests {
    //! Verifies the prelude re-exports the shadow + atlas surface.

    use super::*;

    #[test]
    fn prelude_reexports_shadow_types() {
        // Every item below resolves through `crate::prelude::*`.
        let shadow = DirectionalLightShadow::new();
        assert_eq!(shadow.camera.left, -5.0);
        assert!(shadow.is_directional_light_shadow());

        let point = PointLightShadow::new();
        assert_eq!(point.face_count(), 6);

        let spot = SpotLightShadow::new();
        assert_eq!(spot.focus, 1.0);

        let base = LightShadow::new();
        assert_eq!(base.intensity, 1.0);

        let camera = ShadowCamera::Orthographic(shadow.camera);
        assert!(camera.is_orthographic());
        assert_eq!(UNSIGNED_BYTE_TYPE, 1009);
    }

    #[test]
    fn prelude_reexports_atlas_types() {
        let mut atlas = ShadowMap::new(2048, 2048);
        let slot: ShadowMapSlot = atlas.allocate(ShadowLightType::Directional, 512);
        assert!(slot.is_valid());
        assert_eq!(slot.face_count, 1);

        let point_slot = atlas.allocate(ShadowLightType::Point, 256);
        assert_eq!(point_slot.face_count, 6);
        // The point slot lands at x=512 (after the 512-wide directional slot);
        // face 5 is column 2, row 1 of its 3×2 grid.
        assert_eq!(point_slot.face_rect(5), Some((1024, 256, 256, 256)));

        let mode: CascadeSplitMode = CascadeSplitMode::Uniform;
        let config: CascadeConfig = CascadeConfig::compute(512, 0.5, 500.0, mode);
        assert_eq!(config.splits.len(), CASCADE_COUNT + 1);
        assert_eq!(config.matrices.len(), CASCADE_COUNT);
    }
}
