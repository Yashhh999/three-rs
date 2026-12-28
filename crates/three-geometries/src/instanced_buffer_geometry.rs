//! `InstancedBufferGeometry` — 1:1 Rust port of Three.js r188
//! `src/core/InstancedBufferGeometry.js`.
//!
//! An instanced version of [`BufferGeometry`]. The renderer draws
//! [`InstancedBufferGeometry::instance_count`] copies of the base geometry;
//! per-instance data is supplied through [`crate::InstancedBufferAttribute`]
//! (or, in this crate's simplified model, through attributes marked as
//! instanced by the caller).
//!
//! # `instanceCount = Infinity`
//!
//! JavaScript initializes `instanceCount` to `Infinity`. The frozen contract
//! uses `u32`, so [`InstancedBufferGeometry::INFINITE`] (`u32::MAX`) is the
//! sentinel; [`InstancedBufferGeometry::is_infinite`] tests for it.
//!
//! # Composition
//!
//! Three.js uses prototype inheritance (`extends BufferGeometry`). Rust uses
//! composition plus [`Deref`] / [`DerefMut`], so every [`BufferGeometry`]
//! field and method is available directly on `InstancedBufferGeometry`.

#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::multiple_inherent_impl)]

use std::ops::{Deref, DerefMut};

use crate::buffer_geometry::BufferGeometry;

/// An instanced version of a geometry.
///
/// See the [module docs](self) for the `instanceCount = Infinity` sentinel and
/// the composition model.
#[derive(Clone, Debug)]
pub struct InstancedBufferGeometry {
    /// The base geometry.
    pub geometry: BufferGeometry,
    /// The number of instances to draw; [`InstancedBufferGeometry::INFINITE`]
    /// means "let the renderer decide" (JavaScript `Infinity`).
    pub instance_count: u32,
}

impl Default for InstancedBufferGeometry {
    fn default() -> Self {
        Self::new()
    }
}

impl InstancedBufferGeometry {
    /// The sentinel for JavaScript's `instanceCount = Infinity`.
    pub const INFINITE: u32 = u32::MAX;

    /// Constructs a new instanced geometry with
    /// `instance_count = InstancedBufferGeometry::INFINITE`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            geometry: BufferGeometry::new(),
            instance_count: Self::INFINITE,
        }
    }

    /// Constructs a new instanced geometry wrapping `geometry`.
    #[must_use]
    pub fn from_buffer_geometry(geometry: BufferGeometry) -> Self {
        Self {
            geometry,
            instance_count: Self::INFINITE,
        }
    }

    /// Returns the instance count.
    #[must_use]
    pub const fn instance_count(&self) -> u32 {
        self.instance_count
    }

    /// Sets the instance count.
    pub fn set_instance_count(&mut self, instance_count: u32) -> &mut Self {
        self.instance_count = instance_count;
        self
    }

    /// Returns `true` when the instance count is
    /// [`InstancedBufferGeometry::INFINITE`].
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        self.instance_count == Self::INFINITE
    }

    /// Copies the values of `source` into this instance.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        let _ = self.geometry.copy(&source.geometry);
        self.instance_count = source.instance_count;
        self
    }

    /// Consumes this geometry and returns the inner [`BufferGeometry`].
    #[must_use]
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Deref for InstancedBufferGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for InstancedBufferGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

#[cfg(test)]
mod tests {
    #![allow(unused_results)] // tests intentionally discard builder-style returns
    #![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` is clearer than `assert_eq!(x.len(), 0)`

    use super::*;
    use crate::attributes::Attribute;

    #[test]
    fn instanced_buffer_geometry_instance_count() {
        let geometry = InstancedBufferGeometry::new();
        assert_eq!(geometry.instance_count(), u32::MAX);
        assert_eq!(geometry.instance_count(), InstancedBufferGeometry::INFINITE);
        assert!(geometry.is_infinite());
        assert_eq!(InstancedBufferGeometry::INFINITE, u32::MAX);

        let mut geometry = InstancedBufferGeometry::new();
        geometry.set_instance_count(16);
        assert_eq!(geometry.instance_count(), 16);
        assert!(!geometry.is_infinite());

        // Builder-style chaining.
        let geometry = geometry.set_instance_count(4);
        assert_eq!(geometry.instance_count(), 4);
    }

    #[test]
    fn instanced_buffer_geometry_deref_to_buffer_geometry() {
        let mut geometry = InstancedBufferGeometry::new();
        // Every BufferGeometry method is reachable through Deref.
        geometry.set_attribute("position", Attribute::f32(vec![0.0, 0.0, 0.0], 3));
        geometry.set_index_from_slice(&[0]);
        assert_eq!(geometry.vertex_count(), 1);
        assert_eq!(geometry.index_count(), 1);
        assert!(geometry.has_attribute("position"));
        geometry.compute_bounding_box();
        assert!(geometry.bounding_box.is_some());

        // DerefMut reaches the inner fields.
        geometry.attributes.clear();
        assert!(geometry.attributes.is_empty());
    }

    #[test]
    fn instanced_buffer_geometry_copy_and_conversion() {
        let mut source = InstancedBufferGeometry::from_buffer_geometry(BufferGeometry::new());
        source.set_attribute("position", Attribute::f32(vec![1.0, 2.0, 3.0], 3));
        source.set_instance_count(8);

        let mut copy = InstancedBufferGeometry::new();
        copy.copy(&source);
        assert_eq!(copy.instance_count(), 8);
        assert_eq!(copy.vertex_count(), 1);
        assert_eq!(
            copy.get_attribute("position").unwrap(),
            source.get_attribute("position").unwrap()
        );

        let inner = copy.into_buffer_geometry();
        assert_eq!(inner.vertex_count(), 1);
        assert!(inner.has_attribute("position"));
    }

    #[test]
    fn instanced_buffer_geometry_default_and_clone() {
        let geometry = InstancedBufferGeometry::default();
        assert_eq!(geometry.instance_count(), InstancedBufferGeometry::INFINITE);
        let cloned = geometry.clone();
        assert_eq!(cloned.instance_count(), InstancedBufferGeometry::INFINITE);
        assert_eq!(cloned.uuid, geometry.uuid);
    }
}
