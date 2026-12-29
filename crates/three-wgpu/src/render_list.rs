//! Render list — 1:1 Rust port of Three.js r188's render-list pipeline.
//!
//! This module ports the scene-analysis half of the WebGPU renderer:
//!
//! * [`src/renderers/common/RenderList.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderList.js)
//!   — the per-scene/camera list of [`RenderItem`]s, the painter / reverse
//!   painter comparators, `push` / `unshift` / `sort` / `clear` / `finish`.
//! * [`src/renderers/common/RenderLists.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderLists.js)
//!   — the scene/camera keyed cache (the contract's `WebGpuRenderer` owns a
//!   single [`RenderList`], so the cache is intentionally not reproduced).
//! * [`src/renderers/common/RenderObject.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderObject.js)
//!   and
//!   [`src/renderers/common/RenderObjects.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderObjects.js)
//!   — the draw-parameter / cache-key surface that the renderer consumes
//!   through [`RenderItem::program_id`] / [`RenderItem::material_id`].
//! * [`src/renderers/common/RenderContext.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderContext.js)
//!   — the render-context state (the contract models it as the renderer's
//!   fields, not as a separate object).
//! * [`src/renderers/common/StandardDrawingPipeline.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/StandardDrawingPipeline.js)
//!   — `projectObject`, the recursive scene traversal that fills the list.
//!
//! # Upstream mapping
//!
//! | Three.js r188 | `three-wgpu` |
//! | --- | --- |
//! | `RenderList#opaque` | [`RenderList::opaque`] |
//! | `RenderList#transparent` | [`RenderList::transparent`] |
//! | `RenderList#transparentDoublePass` | [`RenderItem::needs_double_pass`] |
//! | `RenderList#transmissive` (WebGL) | [`RenderList::transmissive`] |
//! | `RenderList#renderItems` (pool) | not pooled — items are `Copy` values |
//! | `RenderList#lightsArray` | [`RenderList::lights`] |
//! | `RenderList#bundles` | not supported (no render bundles) |
//! | `RenderList#begin` / `#finish` | [`RenderList::build`] / [`RenderList::sort`] |
//! | `RenderList#push` / `#unshift` | [`RenderList::push`] |
//! | `RenderList#pushLight` | [`RenderList::push_light`] |
//! | `RenderList#sort` | [`RenderList::sort`] / [`RenderList::sort_with`] |
//! | `RenderList#clear` | [`RenderList::clear`] |
//! | `painterSortStable` | [`painter_sort_stable`] |
//! | `reversePainterSortStable` | [`reverse_painter_sort_stable`] |
//! | `needsDoublePass` | [`MaterialView::needs_double_pass`] |
//! | `projectObject` | [`RenderList::build`] (private traversal) |
//!
//! # Contract extensions
//!
//! The frozen contract (§10.4) fixes the nine [`RenderItem`] fields and the
//! five [`RenderList`] methods. This module adds:
//!
//! * [`RenderItem::id`] — the stable object id used for the final tie-break
//!   (upstream `a.id - b.id`). Without it the sort is not deterministic.
//! * [`RenderItem::group`] — the draw group (`{ start, count, materialIndex }`)
//!   for multi-group geometries. Upstream only splits a mesh into per-group
//!   render items when the material is an array; the frozen `Mesh` has a
//!   single material, so `geometry.groups` is IGNORED and the whole geometry
//!   is drawn in one item (v0.3.0 root-cause fix — 1 draw call, not N).
//! * [`RenderItem::instance_count`] — the effective instance count (`1` for
//!   non-instanced draws), mirroring `RenderObject#getDrawParameters`.
//! * [`RenderItem::needs_double_pass`] — the upstream
//!   `transparentDoublePass` flag, kept on the item so the renderer can draw
//!   the back/front passes without a second list.
//! * [`RenderList::lights`] — the upstream `lightsArray`.
//! * [`RenderList::sort_with`], [`RenderList::push`], [`RenderList::push_light`],
//!   [`RenderList::iter`], [`RenderList::is_empty`].
//! * [`MaterialView`] — a `Copy` snapshot of the material state the list needs,
//!   plus deterministic `material_id` / `program_id` hashes.
//! * [`InstancedBatch`] / [`batch_instanced`] — contiguous, pipeline-compatible
//!   runs consumed by the renderer's multi-draw-indirect path. Batching never
//!   reorders render items: each batch is a slice of its source list.
//!
//! # Frustum culling
//!
//! [`RenderList::build`] builds a [`Frustum`] with
//! `Frustum::set_from_projection_matrix(camera.projection_matrix *
//! camera.matrix_world_inverse)` and tests each object's **local** bounding
//! sphere (from `World::bounding_spheres`) transformed by
//! `Object3D::matrix_world` through [`Frustum::intersects_sphere`]. Objects
//! with `frustum_culled == false` are never culled. An empty / uninitialised
//! sphere (radius `<= 0` at the origin) is treated as "no bounds" and is
//! never culled — the caller is expected to populate
//! `World::bounding_spheres` before building.
//!
//! # Sorting
//!
//! * Opaque: `group_order` → `render_order` → `z` ascending (front-to-back)
//!   → `id`.
//! * Transparent / transmissive: `group_order` → `render_order` → `z`
//!   descending (back-to-front) → `id`.
//!
//! `z` is the clip-space z of the bounding-sphere centre (no perspective
//! divide), matching upstream `_vector4.applyMatrix4(_projScreenMatrix).z`.
//! NaN-safe `f32::total_cmp` is used instead of JS subtraction so the sort is
//! a total order.
//!
//! No `unwrap()` is used outside of tests.

#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::float_cmp)]
#![allow(clippy::print_stderr)]

use std::cmp::Ordering;

use three_core::{
    Camera, GeometryHandle, Layers, LightHandle, MaterialHandle, Mesh, MeshHandle, Object3D,
    ObjectHandle, ObjectKind, Scene, Uuid, World,
};
use three_geometries::{Group, InstancedBufferGeometry};
use three_materials::{
    Blending, LineBasicMaterial, LineDashedMaterial, Material, MeshBasicMaterial,
    MeshDepthMaterial, MeshDistanceMaterial, MeshLambertMaterial, MeshMatcapMaterial,
    MeshNormalMaterial, MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial,
    MeshToonMaterial, PointsMaterial, RawShaderMaterial, ShaderMaterial, ShadowMaterial, Side,
    SpriteMaterial,
};
use three_math::{Frustum, Matrix4, Sphere, Vector3, Vector4};
use wgpu::Device;

/// FNV-1a offset basis (64-bit).
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime (64-bit).
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A single draw call queued by [`RenderList`].
///
/// The first nine fields are frozen by contract §10.4; the remaining four are
/// additive extensions documented in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderItem {
    /// The scene-graph node being drawn.
    pub object: ObjectHandle,
    /// The mesh payload (geometry + material handles, instance count).
    pub mesh: MeshHandle,
    /// The geometry resource.
    pub geometry: GeometryHandle,
    /// The material resource.
    pub material: MaterialHandle,
    /// Clip-space z of the bounding-sphere centre (no perspective divide).
    pub z: f32,
    /// The `renderOrder` of the enclosing group (upstream `groupOrder`).
    pub group_order: u32,
    /// The object's `renderOrder`.
    pub render_order: i32,
    /// Deterministic shader-program cache key (see
    /// [`MaterialView::program_id`]).
    pub program_id: u64,
    /// Deterministic material cache key (see [`MaterialView::material_id`]).
    pub material_id: u64,
    /// Stable object id (`object.index()`), the final sort tie-break.
    pub id: u64,
    /// The draw group, or `None` for a whole-geometry draw.
    pub group: Option<Group>,
    /// Effective instance count (`1` for non-instanced draws).
    pub instance_count: u32,
    /// Whether the transparent material needs a back/front double pass
    /// (upstream `needsDoublePass`).
    pub needs_double_pass: bool,
    /// Whether the world matrix has a negative determinant (mirrored
    /// transform), which reverses triangle winding and requires a flipped
    /// front-face pipeline state.
    pub mirrored: bool,
    /// The mesh payload's explicit draw range (`(0, u32::MAX)` = geometry range).
    pub mesh_draw_range: (u32, u32),
}

impl RenderItem {
    /// Creates a render item from the nine contract fields.
    ///
    /// The additive fields default to `id = 0`, `group = None`,
    /// `instance_count = 1`, `needs_double_pass = false`.
    #[must_use]
    pub const fn new(
        object: ObjectHandle,
        mesh: MeshHandle,
        geometry: GeometryHandle,
        material: MaterialHandle,
        z: f32,
        group_order: u32,
        render_order: i32,
        program_id: u64,
        material_id: u64,
    ) -> Self {
        Self {
            object,
            mesh,
            geometry,
            material,
            z,
            group_order,
            render_order,
            program_id,
            material_id,
            id: 0,
            group: None,
            instance_count: 1,
            needs_double_pass: false,
            mirrored: false,
            mesh_draw_range: (0, u32::MAX),
        }
    }

    /// Returns `true` when this item draws a sub-range of a multi-group
    /// geometry.
    #[must_use]
    pub fn is_grouped(&self) -> bool {
        self.group.is_some()
    }

    /// Returns the draw-group start (vertex or index offset), or `0`.
    #[must_use]
    pub fn group_start(&self) -> u32 {
        self.group.map_or(0, |group| group.start)
    }

    /// Returns the draw-group count, or `u32::MAX` (draw all).
    #[must_use]
    pub fn group_count(&self) -> u32 {
        self.group.map_or(u32::MAX, |group| group.count)
    }

    /// Returns the draw-group material index, or `0`.
    #[must_use]
    pub fn group_material_index(&self) -> u32 {
        self.group.map_or(0, |group| group.material_index)
    }

    /// Returns the state that must match for two draws to share an indirect
    /// render pass state.
    ///
    /// The key deliberately excludes the object, draw group, depth and instance
    /// count: those values are encoded in the renderer's per-draw storage and
    /// indirect argument buffers. It includes the geometry and material handles
    /// (and therefore their GPU buffers), all shader-affecting material state,
    /// and the upstream sort keys that must not be changed by batching.
    #[must_use]
    pub fn batch_key(&self) -> InstancedBatchKey {
        InstancedBatchKey {
            geometry: self.geometry,
            material: self.material,
            program_id: self.program_id,
            material_id: self.material_id,
            group_order: self.group_order,
            render_order: self.render_order,
            needs_double_pass: self.needs_double_pass,
            mirrored: self.mirrored,
        }
    }
}

/// Pipeline and render-state compatibility key for [`InstancedBatch`].
///
/// Two items with equal keys can be submitted by one
/// `multi_draw_(indexed_)indirect` call. The key is computed entirely from
/// [`RenderItem`], so it does not depend on a GPU device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstancedBatchKey {
    /// Shared vertex and index buffers.
    pub geometry: GeometryHandle,
    /// Shared material resource and CPU-side colour lookup.
    pub material: MaterialHandle,
    /// Shared shader program / pipeline state.
    pub program_id: u64,
    /// Shared material uniforms.
    pub material_id: u64,
    /// Upstream `groupOrder`; retained to preserve sort semantics.
    pub group_order: u32,
    /// Upstream `renderOrder`; retained to preserve sort semantics.
    pub render_order: i32,
    /// Double-pass items must not be mixed with single-pass items.
    pub needs_double_pass: bool,
    /// Mirrored transforms need the opposite front-face winding state.
    pub mirrored: bool,
}

/// A contiguous run of pipeline-compatible render items.
///
/// The slice borrows the source [`RenderList`] bucket, so batching allocates no
/// copies of [`RenderItem`] and cannot reorder draws. A one-item batch is valid;
/// the renderer submits it directly and reserves indirect draws for runs of at
/// least two items.
#[derive(Clone, Copy, Debug)]
pub struct InstancedBatch<'a> {
    /// The compatible items, in their original draw order.
    pub items: &'a [RenderItem],
    /// The common state of every item in `items`.
    pub key: InstancedBatchKey,
}

impl InstancedBatch<'_> {
    /// Returns the number of render items (and indirect draw commands when the
    /// run is submitted indirectly).
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when the run contains no render items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the total instance count, saturating at `u32::MAX`.
    ///
    /// This is a statistics/planning helper; the renderer performs checked
    /// arithmetic before writing GPU indirect arguments.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        self.items.iter().fold(0u32, |total, item| {
            total.saturating_add(item.instance_count)
        })
    }
}

/// The bucket a [`RenderItem`] is pushed into.
///
/// Mirrors the three render lists of the frozen contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RenderBucket {
    /// Opaque geometry, drawn first, front-to-back.
    #[default]
    Opaque,
    /// Transparent geometry, drawn last, back-to-front.
    Transparent,
    /// Transmissive geometry (`transmission > 0`), drawn between opaque and
    /// transparent.
    Transmissive,
}

/// A per-scene/camera list of render items, sorted for drawing.
///
/// See the [module documentation](self) for the upstream mapping and the
/// sorting rules.
#[derive(Clone, Debug, Default)]
pub struct RenderList {
    /// Opaque render items, sorted front-to-back.
    pub opaque: Vec<RenderItem>,
    /// Transparent render items, sorted back-to-front.
    pub transparent: Vec<RenderItem>,
    /// Transmissive render items (`transmission > 0`), sorted back-to-front.
    pub transmissive: Vec<RenderItem>,
    /// The scene's lights, in traversal order (upstream `lightsArray`).
    pub lights: Vec<LightHandle>,
}

impl RenderList {
    /// Creates an empty render list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the render list from `scene` / `camera`.
    ///
    /// Clears the list first, then traverses the scene graph from
    /// [`Scene::root`], frustum-culling and classifying every mesh. The
    /// `device` parameter is reserved for future GPU-side work (occlusion
    /// queries) and is currently unused.
    ///
    /// Camera layers are treated as [`Layers::ALL`]; use
    /// [`RenderList::build_with_camera_layers`] to honour a camera layer mask.
    ///
    /// # Panics
    ///
    /// Never panics: invalid handles, missing resources and empty bounding
    /// spheres are skipped.
    pub fn build(&mut self, scene: &Scene, camera: &Camera, device: &Device) {
        self.build_with_camera_layers(scene, camera, Layers::ALL, device);
    }

    /// Builds the render list honouring the camera's layer mask.
    ///
    /// This is the full form of [`RenderList::build`]; the camera's
    /// [`Layers`] live on its [`Object3D`] node, which the frozen
    /// [`RenderList::build`] signature does not provide.
    ///
    /// # Panics
    ///
    /// Never panics.
    pub fn build_with_camera_layers(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        camera_layers: Layers,
        _device: &Device,
    ) {
        self.clear();

        let world = &scene.world;
        let mut proj_screen = Matrix4::IDENTITY;
        proj_screen.multiply_matrices(&camera.projection_matrix, &camera.matrix_world_inverse);
        let frustum = Frustum::new().set_from_projection_matrix(&proj_screen);

        let root = scene.root();
        let mut material_cache: Option<(MaterialHandle, MaterialView, u64, u64)> = None;
        self.project_object(
            world,
            root,
            &frustum,
            &proj_screen,
            0,
            camera_layers,
            &mut material_cache,
        );
    }

    /// Sorts the three lists with the default comparators.
    ///
    /// Opaque items are sorted front-to-back; transparent and transmissive
    /// items back-to-front. Lists of length `<= 1` are left untouched.
    pub fn sort(&mut self) {
        // The comparator has a unique `id` tie-break, so the resulting total
        // order is deterministic without a stable sort; `sort_unstable_by`
        // avoids the merge-sort scratch allocation every frame.
        if self.opaque.len() > 1 {
            let first = self.opaque[0];
            let same_state = self.opaque.iter().all(|item| {
                item.group_order == first.group_order
                    && item.render_order == first.render_order
                    && item.program_id == first.program_id
                    && item.material_id == first.material_id
                    && item.geometry == first.geometry
            });
            if same_state {
                // Fast path: one draw state, so only depth/id order matters.
                self.opaque.sort_unstable_by(|a, b| {
                    match a.z.total_cmp(&b.z) {
                        Ordering::Equal => a.id.cmp(&b.id),
                        order => order,
                    }
                });
            } else {
                self.opaque.sort_unstable_by(render_state_sort_stable);
            }
        }
        if self.transmissive.len() > 1 {
            self.transmissive.sort_unstable_by(reverse_painter_sort_stable);
        }
        if self.transparent.len() > 1 {
            self.transparent.sort_unstable_by(reverse_painter_sort_stable);
        }
    }

    /// Sorts the three lists with custom comparators.
    ///
    /// `None` selects the default comparator for that list (see
    /// [`RenderList::sort`]).
    pub fn sort_with(
        &mut self,
        custom_opaque: Option<fn(&RenderItem, &RenderItem) -> Ordering>,
        custom_transparent: Option<fn(&RenderItem, &RenderItem) -> Ordering>,
    ) {
        let opaque_sort = custom_opaque.unwrap_or(render_state_sort_stable);
        let transparent_sort = custom_transparent.unwrap_or(reverse_painter_sort_stable);
        if self.opaque.len() > 1 {
            self.opaque.sort_by(opaque_sort);
        }
        if self.transmissive.len() > 1 {
            self.transmissive.sort_by(transparent_sort);
        }
        if self.transparent.len() > 1 {
            self.transparent.sort_by(transparent_sort);
        }
    }

    /// Clears every list and the light array.
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.transparent.clear();
        self.transmissive.clear();
        self.lights.clear();
    }

    /// Returns the total number of render items across all three lists.
    #[must_use]
    pub fn len(&self) -> usize {
        self.opaque.len() + self.transparent.len() + self.transmissive.len()
    }

    /// Returns `true` when every list is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates over every render item (opaque, then transparent, then
    /// transmissive).
    pub fn iter(&self) -> impl Iterator<Item = &RenderItem> {
        self.opaque
            .iter()
            .chain(self.transparent.iter())
            .chain(self.transmissive.iter())
    }

    /// Pushes a render item into the given bucket.
    pub fn push(&mut self, bucket: RenderBucket, item: RenderItem) {
        match bucket {
            RenderBucket::Opaque => self.opaque.push(item),
            RenderBucket::Transparent => self.transparent.push(item),
            RenderBucket::Transmissive => self.transmissive.push(item),
        }
    }

    /// Groups the opaque list into contiguous [`InstancedBatch`] runs.
    ///
    /// This is a convenience wrapper around the free [`batch_instanced`]
    /// function. Use that function directly for the transparent and transmissive
    /// buckets.
    #[must_use]
    pub fn batch_instanced(&self) -> Vec<InstancedBatch<'_>> {
        batch_instanced(&self.opaque)
    }

    /// Alias of [`RenderList::batch_instanced`] for callers that prefer the
    /// plural noun form.
    #[must_use]
    pub fn instanced_batches(&self) -> Vec<InstancedBatch<'_>> {
        self.batch_instanced()
    }

    /// Pushes a light handle (upstream `RenderList#pushLight`).
    pub fn push_light(&mut self, light: LightHandle) {
        self.lights.push(light);
    }

    /// Recursively projects `object_handle` into the list.
    ///
    /// Mirrors upstream `projectObject`: invisible objects prune their whole
    /// subtree, layer mismatches skip only the object itself, groups update
    /// `groupOrder`, lights are collected, and meshes are culled / classified.
    #[allow(clippy::too_many_arguments)]
    fn project_object(
        &mut self,
        world: &World,
        object_handle: ObjectHandle,
        frustum: &Frustum,
        proj_screen: &Matrix4,
        group_order: u32,
        camera_layers: Layers,
        material_cache: &mut Option<(MaterialHandle, MaterialView, u64, u64)>,
    ) {
        let Some(object) = world.object(object_handle) else {
            return;
        };
        if !object.visible {
            return;
        }

        let group_order = if matches!(object.kind, ObjectKind::Group) {
            // Upstream stores `renderOrder` (an i32) in a JS number; the
            // contract types `groupOrder` as u32, so negative orders clamp to
            // zero.
            object.render_order.max(0) as u32
        } else {
            group_order
        };

        if object.layers.test(&camera_layers) {
            match object.kind {
                ObjectKind::Light(light) => self.lights.push(light),
                ObjectKind::Mesh(mesh_handle) => {
                    self.project_mesh(
                        world,
                        object_handle,
                        object,
                        mesh_handle,
                        frustum,
                        proj_screen,
                        group_order,
                        material_cache,
                    );
                }
                ObjectKind::Group
                | ObjectKind::Camera(_)
                | ObjectKind::Bone
                | ObjectKind::SkeletonRoot(_)
                | ObjectKind::Other => {}
            }
        }

        for &child in &object.children {
            self.project_object(
                world,
                child,
                frustum,
                proj_screen,
                group_order,
                camera_layers,
                material_cache,
            );
        }
    }

    /// Culls, classifies and enqueues a single mesh.
    #[allow(clippy::too_many_arguments)]
    fn project_mesh(
        &mut self,
        world: &World,
        object_handle: ObjectHandle,
        object: &Object3D,
        mesh_handle: MeshHandle,
        frustum: &Frustum,
        proj_screen: &Matrix4,
        group_order: u32,
        material_cache: &mut Option<(MaterialHandle, MaterialView, u64, u64)>,
    ) {
        // Contiguous SoA hot arrays: read the world transform and local bounds
        // directly by dense index instead of chasing the AoS node again.
        let index = object_handle.index();
        let world_matrix = world
            .world_matrices
            .get(index)
            .unwrap_or(&object.matrix_world);
        let sphere = world
            .bounding_spheres
            .get(index)
            .copied()
            .unwrap_or_default();
        let has_bounds = sphere.radius > 0.0 || sphere.center != Vector3::ZERO;

        if object.frustum_culled && has_bounds {
            // Contract §10.4: `Frustum::set_from_projection_matrix` +
            // `Frustum::intersects_sphere`. The local-space sphere is
            // transformed to world space exactly like `Object3D::intersectsFrustum`.
            let world_center = sphere.center.apply_matrix4(world_matrix);
            let world_radius = sphere.radius * world_matrix.get_max_scale_on_axis();
            let world_sphere = Sphere {
                center: world_center,
                radius: world_radius,
            };
            if !frustum.intersects_sphere(&world_sphere) {
                return;
            }
        }

        let Some(mesh) = world.mesh(mesh_handle) else {
            return;
        };
        let geometry_handle = mesh.geometry;
        let material_handle = mesh.material;
        if geometry_handle.is_null() || material_handle.is_null() {
            return;
        }
        let (material, program_id, material_id) = match material_cache {
            Some((handle, view, program_id, material_id)) if *handle == material_handle => {
                (*view, *program_id, *material_id)
            }
            _ => {
                let Some(view) = material_view(world, material_handle) else {
                    return;
                };
                let program_id = view.program_id();
                let material_id = view.material_id();
                *material_cache = Some((material_handle, view, program_id, material_id));
                (view, program_id, material_id)
            }
        };
        if !material.visible {
            return;
        }

        let center = if has_bounds {
            sphere.center
        } else {
            let elements = &world_matrix.elements;
            Vector3::new(elements[12], elements[13], elements[14])
        };
        let z = project_z(&center, world_matrix, proj_screen);
        let instance_count = effective_instance_count(world, mesh, geometry_handle);
        let needs_double_pass = material.needs_double_pass();
        let mirrored = world_matrix.determinant_affine() < 0.0;
        let mesh_draw_range = mesh.draw_range;
        let id = object_handle.index() as u64;
        let render_order = object.render_order;

        // v0.3.0 root-cause fix: three-rs's `Mesh` carries a SINGLE
        // `MaterialHandle` (no multi-material array), so `geometry.groups`
        // cannot map to distinct materials. Upstream Three.js only splits a
        // mesh into per-group draw items when it has a multi-material array;
        // a single-material mesh draws the WHOLE geometry in one item. Always
        // emit one whole-geometry item here — this is what makes instanced and
        // grouped meshes render as 1 draw call instead of N.
        self.push_classified(
            &material,
            RenderItem {
                object: object_handle,
                mesh: mesh_handle,
                geometry: geometry_handle,
                material: material_handle,
                z,
                group_order,
                render_order,
                program_id,
                material_id,
                id,
                group: None,
                instance_count,
                needs_double_pass,
                mirrored,
                mesh_draw_range,
            },
        );
    }

    /// Pushes `item` into the bucket selected by `material`.
    fn push_classified(&mut self, material: &MaterialView, item: RenderItem) {
        if material.transmission > 0.0 {
            self.transmissive.push(item);
        } else if material.transparent {
            self.transparent.push(item);
        } else {
            self.opaque.push(item);
        }
    }
}

/// Default opaque comparator: `groupOrder` → `renderOrder` → `z` ascending →
/// `id`.
///
/// Port of upstream `painterSortStable`.
pub fn painter_sort_stable(a: &RenderItem, b: &RenderItem) -> Ordering {
    a.group_order
        .cmp(&b.group_order)
        .then_with(|| a.render_order.cmp(&b.render_order))
        .then_with(|| a.z.total_cmp(&b.z))
        .then_with(|| a.id.cmp(&b.id))
}

/// State-sorted opaque comparator: `groupOrder` → `renderOrder` →
/// `program_id` (pipeline) → `material_id` → geometry handle → `z`
/// ascending → `id`.
///
/// Grouping compatible draw state makes multi-draw batches and state caching
/// effective while preserving front-to-back ordering for equal state.
#[must_use]
#[inline(always)]
pub fn render_state_sort_stable(a: &RenderItem, b: &RenderItem) -> Ordering {
    if a.group_order != b.group_order {
        return a.group_order.cmp(&b.group_order);
    }
    if a.render_order != b.render_order {
        return a.render_order.cmp(&b.render_order);
    }
    if a.program_id != b.program_id {
        return a.program_id.cmp(&b.program_id);
    }
    if a.material_id != b.material_id {
        return a.material_id.cmp(&b.material_id);
    }
    let ga = a.geometry.get();
    let gb = b.geometry.get();
    if ga.index != gb.index {
        return ga.index.cmp(&gb.index);
    }
    if ga.generation != gb.generation {
        return ga.generation.cmp(&gb.generation);
    }
    match a.z.total_cmp(&b.z) {
        Ordering::Equal => a.id.cmp(&b.id),
        order => order,
    }
}

/// Default transparent comparator: `groupOrder` → `renderOrder` → `z`
/// descending → `id`.
///
/// Port of upstream `reversePainterSortStable`.
pub fn reverse_painter_sort_stable(a: &RenderItem, b: &RenderItem) -> Ordering {
    a.group_order
        .cmp(&b.group_order)
        .then_with(|| a.render_order.cmp(&b.render_order))
        .then_with(|| b.z.total_cmp(&a.z))
        .then_with(|| a.id.cmp(&b.id))
}

/// Splits `items` into contiguous runs that can share one indirect draw state.
///
/// The algorithm is linear in the number of render items. It never sorts,
/// clones or otherwise reorders `items`; every batch is a borrowed slice of the
/// input. Empty input returns an empty vector. A one-element run is returned as
/// a batch so callers can use one uniform iteration for direct and indirect
/// submission.
///
/// ```ignore
/// for batch in batch_instanced(&render_list.opaque) {
///     if batch.len() >= 2 {
///         // multi_draw_(indexed_)indirect(batch.items)
///     } else {
///         // draw(batch.items[0])
///     }
/// }
/// ```
#[must_use]
pub fn batch_instanced(items: &[RenderItem]) -> Vec<InstancedBatch<'_>> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut index = 1usize;
    while index <= items.len() {
        let starts_new_run = index == items.len()
            || items[index].batch_key() != items[start].batch_key();
        if starts_new_run {
            batches.push(InstancedBatch {
                items: &items[start..index],
                key: items[start].batch_key(),
            });
            start = index;
        }
        index += 1;
    }
    batches
}

/// Returns the clip-space z of `center` transformed by `matrix_world` then
/// `proj_screen` (no perspective divide).
fn project_z(center: &Vector3, matrix_world: &Matrix4, proj_screen: &Matrix4) -> f32 {
    let mut vector = Vector4::new(center.x, center.y, center.z, 1.0);
    vector = vector.apply_matrix4(matrix_world);
    vector = vector.apply_matrix4(proj_screen);
    vector.z
}

/// Returns the effective instance count for `mesh` / `handle`.
///
/// `Mesh::instance_count > 0` wins; otherwise an
/// [`InstancedBufferGeometry`] contributes its instance count (unless
/// [`InstancedBufferGeometry::INFINITE`]); otherwise `1`.
fn effective_instance_count(world: &World, mesh: &Mesh, handle: GeometryHandle) -> u32 {
    if mesh.instance_count > 0 {
        return mesh.instance_count;
    }
    if let Some(geometry) = world.geometry::<InstancedBufferGeometry>(handle) {
        let count = geometry.instance_count();
        if count != InstancedBufferGeometry::INFINITE {
            return count.max(1);
        }
    }
    1
}

/// A `Copy` snapshot of the material state the render list needs.
///
/// Extracted once per mesh during [`RenderList::build`] so the traversal does
/// not repeat trait-object virtual calls. `transmission` and
/// `force_single_pass` are only non-default for [`MeshPhysicalMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialView {
    /// The material UUID.
    pub uuid: Uuid,
    /// Whether the material is transparent.
    pub transparent: bool,
    /// Whether the material is visible.
    pub visible: bool,
    /// Which faces are rendered.
    pub side: Side,
    /// The material version (bumped by `needsUpdate`).
    pub version: u32,
    /// The opacity in `[0, 1]`.
    pub opacity: f32,
    /// The alpha-test threshold.
    pub alpha_test: f32,
    /// Whether the geometry is rendered as a wireframe.
    pub wireframe: bool,
    /// Whether vertex colors are used.
    pub vertex_colors: bool,
    /// Whether flat shading is used.
    pub flat_shading: bool,
    /// Whether the material is affected by fog.
    pub fog: bool,
    /// Whether the material is tone mapped.
    pub tone_mapped: bool,
    /// Whether the depth test is enabled.
    pub depth_test: bool,
    /// Whether the depth buffer is written.
    pub depth_write: bool,
    /// The blending mode.
    pub blending: Blending,
    /// Optical transmission (`MeshPhysicalMaterial` only).
    pub transmission: f32,
    /// Whether the material forces a single pass for double-sided
    /// transparency.
    pub force_single_pass: bool,
}

impl MaterialView {
    /// Builds a view from a material trait object.
    ///
    /// `transmission` and `force_single_pass` default to `0.0` / `false`;
    /// [`material_view`] overrides them for [`MeshPhysicalMaterial`].
    #[must_use]
    pub fn from_trait(material: &dyn Material) -> Self {
        Self {
            uuid: material.uuid(),
            transparent: material.transparent(),
            visible: material.visible(),
            side: material.side(),
            version: material.version(),
            opacity: material.opacity(),
            alpha_test: material.alpha_test(),
            wireframe: material.wireframe(),
            vertex_colors: material.vertex_colors(),
            flat_shading: material.flat_shading(),
            fog: material.fog(),
            tone_mapped: material.tone_mapped(),
            depth_test: material.depth_test(),
            depth_write: material.depth_write(),
            blending: material.blending(),
            transmission: 0.0,
            force_single_pass: false,
        }
    }

    /// Returns `true` when the material needs a back/front double pass.
    ///
    /// Port of upstream `needsDoublePass`: `transmission > 0 && side ==
    /// DoubleSide && !forceSinglePass`.
    #[must_use]
    pub fn needs_double_pass(&self) -> bool {
        self.transmission > 0.0 && self.side == Side::Double && !self.force_single_pass
    }

    /// Returns a deterministic 64-bit material identifier.
    ///
    /// FNV-1a over the material UUID. Stable for the lifetime of the material
    /// (the UUID is random per material, matching upstream `material.id`).
    #[must_use]
    pub fn material_id(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        fnv1a_bytes(&mut hash, self.uuid.as_bytes());
        hash
    }

    /// Returns a deterministic 64-bit shader-program identifier.
    ///
    /// FNV-1a over the UUID plus every material flag that changes the emitted
    /// WGSL. The pipeline cache may refine this with geometry / vertex-layout
    /// state; this value is the material-only component.
    #[must_use]
    pub fn program_id(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        fnv1a_bytes(&mut hash, self.uuid.as_bytes());
        fnv1a_u32(&mut hash, self.version);
        fnv1a_u32(&mut hash, u32::from(self.transparent));
        fnv1a_u32(&mut hash, u32::from(self.visible));
        fnv1a_u32(&mut hash, self.side.as_u32());
        fnv1a_u32(&mut hash, self.blending.as_u32());
        fnv1a_f32(&mut hash, self.opacity);
        fnv1a_f32(&mut hash, self.alpha_test);
        fnv1a_f32(&mut hash, self.transmission);
        fnv1a_u32(&mut hash, u32::from(self.force_single_pass));
        fnv1a_u32(&mut hash, u32::from(self.wireframe));
        fnv1a_u32(&mut hash, u32::from(self.vertex_colors));
        fnv1a_u32(&mut hash, u32::from(self.flat_shading));
        fnv1a_u32(&mut hash, u32::from(self.fog));
        fnv1a_u32(&mut hash, u32::from(self.tone_mapped));
        fnv1a_u32(&mut hash, u32::from(self.depth_test));
        fnv1a_u32(&mut hash, u32::from(self.depth_write));
        hash
    }
}

/// Extracts a [`MaterialView`] from a material handle.
///
/// `three-core` stores materials as type-erased `Box<dyn Resource>` and only
/// exposes a generic `World::material::<M>` downcast, so this function tries
/// the `Box<dyn Material>` fast path first and then every concrete material
/// type shipped by `three-materials`. Custom materials inserted as
/// `Box<dyn Material>` are supported; custom concrete types are not (insert
/// them as `Box<dyn Material>`).
fn material_view(world: &World, handle: MaterialHandle) -> Option<MaterialView> {
    // Fast path: the material was inserted as a trait object.
    if let Some(resource) = world.materials.get_handle(handle.get())
        && let Some(boxed) = resource
            .as_ref()
            .as_any()
            .downcast_ref::<Box<dyn Material>>()
    {
        let material: &dyn Material = &**boxed;
        return Some(MaterialView::from_trait(material));
    }

    // MeshPhysicalMaterial: the only material with transmission / double-pass
    // state.
    if let Some(material) = world.material::<MeshPhysicalMaterial>(handle) {
        let mut view = MaterialView::from_trait(material);
        view.transmission = material.transmission();
        view.force_single_pass = material.force_single_pass();
        return Some(view);
    }

    macro_rules! try_material {
        ($ty:ty) => {
            if let Some(material) = world.material::<$ty>(handle) {
                return Some(MaterialView::from_trait(material));
            }
        };
    }

    try_material!(MeshStandardMaterial);
    try_material!(MeshBasicMaterial);
    try_material!(MeshDepthMaterial);
    try_material!(MeshDistanceMaterial);
    try_material!(MeshLambertMaterial);
    try_material!(MeshMatcapMaterial);
    try_material!(MeshNormalMaterial);
    try_material!(MeshPhongMaterial);
    try_material!(MeshToonMaterial);
    try_material!(PointsMaterial);
    try_material!(LineBasicMaterial);
    try_material!(LineDashedMaterial);
    try_material!(ShaderMaterial);
    try_material!(RawShaderMaterial);
    try_material!(ShadowMaterial);
    try_material!(SpriteMaterial);

    None
}

/// Feeds `bytes` into a running FNV-1a hash.
fn fnv1a_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Feeds a `u32` into a running FNV-1a hash.
fn fnv1a_u32(hash: &mut u64, value: u32) {
    fnv1a_bytes(hash, &value.to_le_bytes());
}

/// Feeds an `f32` (by bit pattern) into a running FNV-1a hash.
fn fnv1a_f32(hash: &mut u64, value: f32) {
    fnv1a_bytes(hash, &value.to_bits().to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::{Camera, CameraKind, PerspectiveCamera};
    use three_geometries::{Attribute, BufferGeometry};
    use three_materials::{
        MeshBasicMaterial, MeshBasicMaterialParameters, MeshPhysicalMaterial,
        MeshPhysicalMaterialParameters, MeshStandardMaterial, MeshStandardMaterialParameters,
    };
    use three_math::Color;
    use wgpu::{
        Backends, DeviceDescriptor, Instance, InstanceDescriptor, PowerPreference, Queue,
        RequestAdapterOptions,
    };

    /// A `Device` plus its default `Queue`, kept alive for the test duration.
    ///
    /// wgpu 31 stores the queue as a `Weak` reference inside the device;
    /// dropping the `Queue` returned by `request_device` makes
    /// `Device::create_command_encoder` panic with `Option::unwrap()` on
    /// `None`.
    struct TestDevice {
        device: Device,
        _queue: Queue,
    }

    impl std::ops::Deref for TestDevice {
        type Target = Device;

        fn deref(&self) -> &Device {
            &self.device
        }
    }

    /// Creates a real `wgpu` device (only used by tests that need a
    /// `&Device` for [`RenderList::build`]).
    fn test_device() -> Option<TestDevice> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::all(),
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("three-wgpu render_list test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            ..DeviceDescriptor::default()
        }))
        .ok()?;
        Some(TestDevice {
            device,
            _queue: queue,
        })
    }

    fn require_device() -> TestDevice {
        let device = test_device();
        if device.is_none() {
            log::warn!("three-wgpu render_list tests: no wgpu adapter, skipping");
        }
        device.expect("wgpu adapter required for this test")
    }

    /// A perspective camera at the origin looking down `-Z`.
    fn test_camera() -> Camera {
        let perspective = PerspectiveCamera::new(50.0, 1.0, 0.1, 2000.0);
        let mut camera = Camera::new();
        perspective.sync_to(&mut camera);
        camera
    }

    /// An orthographic camera at the origin looking down `-Z`.
    fn ortho_camera() -> Camera {
        let mut camera = Camera::new_with_kind(CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        });
        camera.near = 0.1;
        camera.far = 2000.0;
        camera.projection_matrix = Matrix4::make_orthographic(-1.0, 1.0, 1.0, -1.0, 0.1, 2000.0);
        let mut inverse = camera.projection_matrix;
        inverse.invert();
        camera.projection_matrix_inverse = inverse;
        camera
    }

    /// A single-triangle geometry with a computed bounding sphere.
    fn test_geometry() -> BufferGeometry {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
        );
        geometry.compute_bounding_sphere();
        geometry
    }

    fn basic_material() -> MeshBasicMaterial {
        MeshBasicMaterial::new(MeshBasicMaterialParameters::default())
    }

    fn standard_material() -> MeshStandardMaterial {
        MeshStandardMaterial::new(MeshStandardMaterialParameters::default())
    }

    fn physical_material(
        transmission: f32,
        side: Side,
        force_single_pass: bool,
    ) -> MeshPhysicalMaterial {
        let mut material = MeshPhysicalMaterial::new(MeshPhysicalMaterialParameters::default());
        material.set_transmission(transmission);
        material.set_side(side);
        material.parameters.force_single_pass = force_single_pass;
        material
    }

    /// Adds a mesh at `position` and returns its object handle.
    fn add_mesh(
        scene: &mut Scene,
        geometry: BufferGeometry,
        material: impl Material + 'static,
        position: [f32; 3],
    ) -> ObjectHandle {
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material_handle = scene.world.insert_material(material);
        let mesh = scene.create_mesh(geometry_handle, material_handle);
        let object = scene.add(mesh);
        scene.set_position(object, position[0], position[1], position[2]);
        object
    }

    /// Finishes a scene: updates world matrices and seeds unit bounding
    /// spheres for every mesh.
    fn finish(scene: &mut Scene) {
        scene.update_matrix_world(true);
        scene.world.ensure_soa();
        let meshes: Vec<MeshHandle> = scene
            .world
            .objects
            .iter()
            .filter_map(|(_, object)| match object.kind {
                ObjectKind::Mesh(mesh) => Some(mesh),
                _ => None,
            })
            .collect();
        for mesh in meshes {
            let index = mesh.index();
            if index < scene.world.bounding_spheres.len() {
                scene.world.bounding_spheres[index] = Sphere {
                    center: Vector3::ZERO,
                    radius: 1.0,
                };
            }
        }
    }

    fn build(scene: &Scene, camera: &Camera, device: &Device) -> RenderList {
        let mut list = RenderList::new();
        list.build(scene, camera, device);
        list.sort();
        list
    }

    #[test]
    fn render_item_new_and_group_accessors() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(1, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(2, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(3, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(4, 0));
        let item = RenderItem::new(object, mesh, geometry, material, 0.5, 7, -3, 11, 22);
        assert_eq!(item.object, object);
        assert_eq!(item.mesh, mesh);
        assert_eq!(item.geometry, geometry);
        assert_eq!(item.material, material);
        assert_eq!(item.z, 0.5);
        assert_eq!(item.group_order, 7);
        assert_eq!(item.render_order, -3);
        assert_eq!(item.program_id, 11);
        assert_eq!(item.material_id, 22);
        assert_eq!(item.id, 0);
        assert!(!item.is_grouped());
        assert_eq!(item.group_start(), 0);
        assert_eq!(item.group_count(), u32::MAX);
        assert_eq!(item.group_material_index(), 0);
        assert_eq!(item.instance_count, 1);
        assert!(!item.needs_double_pass);

        let grouped = RenderItem {
            group: Some(Group::new(6, 9, 2)),
            ..item
        };
        assert!(grouped.is_grouped());
        assert_eq!(grouped.group_start(), 6);
        assert_eq!(grouped.group_count(), 9);
        assert_eq!(grouped.group_material_index(), 2);
    }

    #[test]
    fn render_list_new_clear_len_iter() {
        let mut list = RenderList::new();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert_eq!(list.opaque.len(), 0);
        assert_eq!(list.transparent.len(), 0);
        assert_eq!(list.transmissive.len(), 0);
        assert_eq!(list.lights.len(), 0);

        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let item = RenderItem::new(object, mesh, geometry, material, 0.0, 0, 0, 0, 0);
        list.push(RenderBucket::Opaque, item);
        list.push(RenderBucket::Transparent, item);
        list.push(RenderBucket::Transmissive, item);
        assert_eq!(list.len(), 3);
        assert!(!list.is_empty());
        assert_eq!(list.iter().count(), 3);

        list.clear();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert_eq!(list.iter().count(), 0);
    }

    #[test]
    fn render_list_push_light() {
        let mut list = RenderList::new();
        let light = LightHandle::from_handle(three_core::Handle::new(5, 0));
        list.push_light(light);
        assert_eq!(list.lights, vec![light]);
        list.clear();
        assert_eq!(list.lights.len(), 0);
    }

    #[test]
    fn painter_sort_stable_orders_by_group_render_z_id() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let make = |id: u64, group: u32, order: i32, z: f32| RenderItem {
            z,
            group_order: group,
            render_order: order,
            id,
            ..RenderItem::new(object, mesh, geometry, material, z, group, order, 0, 0)
        };

        let mut items = [
            make(3, 0, 0, 1.0),
            make(2, 1, 0, 0.0),
            make(1, 0, 1, 5.0),
            make(0, 0, 0, 2.0),
        ];
        items.sort_by(painter_sort_stable);
        let ids: Vec<u64> = items.iter().map(|item| item.id).collect();
        // group 0 first; within group 0: renderOrder 0 (z 1, z 2) then
        // renderOrder 1 (z 5); group 1 last.
        assert_eq!(ids, vec![3, 0, 1, 2]);

        let mut items = [make(0, 0, 0, 1.0), make(1, 0, 0, 1.0)];
        items.sort_by(painter_sort_stable);
        assert_eq!(items[0].id, 0);
        assert_eq!(items[1].id, 1);
    }

    #[test]
    fn reverse_painter_sort_stable_orders_z_descending() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let make = |id: u64, z: f32| RenderItem {
            z,
            id,
            ..RenderItem::new(object, mesh, geometry, material, z, 0, 0, 0, 0)
        };

        let mut items = [make(0, 1.0), make(1, 3.0), make(2, 2.0)];
        items.sort_by(reverse_painter_sort_stable);
        let zs: Vec<f32> = items.iter().map(|item| item.z).collect();
        assert_eq!(zs, vec![3.0, 2.0, 1.0]);

        // Equal z falls back to id ascending.
        let mut items = [make(2, 1.0), make(1, 1.0)];
        items.sort_by(reverse_painter_sort_stable);
        assert_eq!(items[0].id, 1);
        assert_eq!(items[1].id, 2);
    }

    #[test]
    fn sort_with_custom_comparators() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let make = |id: u64, z: f32| RenderItem {
            z,
            id,
            ..RenderItem::new(object, mesh, geometry, material, z, 0, 0, 0, 0)
        };

        let mut list = RenderList::new();
        list.opaque = vec![make(0, 1.0), make(1, 3.0), make(2, 2.0)];
        list.transparent = vec![make(0, 1.0), make(1, 3.0), make(2, 2.0)];
        list.sort_with(
            Some(|a, b| b.z.total_cmp(&a.z)),
            Some(|a, b| a.z.total_cmp(&b.z)),
        );
        assert_eq!(
            list.opaque.iter().map(|i| i.z).collect::<Vec<_>>(),
            vec![3.0, 2.0, 1.0]
        );
        assert_eq!(
            list.transparent.iter().map(|i| i.z).collect::<Vec<_>>(),
            vec![1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn render_list_build_opaque_transparent() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        let mut transparent = basic_material();
        transparent.set_transparent(true);
        transparent.set_opacity(0.5);
        add_mesh(&mut scene, test_geometry(), transparent, [0.0, 0.0, -6.0]);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.transparent.len(), 1);
        assert_eq!(list.transmissive.len(), 0);
        assert_eq!(list.len(), 2);

        let opaque = &list.opaque[0];
        assert_eq!(opaque.render_order, 0);
        assert_eq!(opaque.group_order, 0);
        assert_eq!(opaque.instance_count, 1);
        assert!(!opaque.needs_double_pass);
        assert!(opaque.group.is_none());
        assert!(opaque.z.is_finite());
        assert_ne!(opaque.material_id, 0);
        assert_ne!(opaque.program_id, 0);

        let transparent = &list.transparent[0];
        assert!(transparent.z.is_finite());
    }

    #[test]
    fn render_list_frustum_cull() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let inside = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        let outside = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [100.0, 0.0, -5.0],
        );
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.opaque[0].object, inside);

        // Disabling culling keeps the off-screen object.
        scene.object_mut(outside).frustum_culled = false;
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 2);

        // Invisible objects prune their subtree.
        scene.object_mut(inside).visible = false;
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.opaque[0].object, outside);
    }

    #[test]
    fn render_list_frustum_cull_empty_bounds_never_culled() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [100.0, 0.0, -5.0],
        );
        scene.update_matrix_world(true);
        // No bounding spheres seeded: the object must not be culled.
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
    }

    #[test]
    fn render_list_sort_front_to_back_and_back_to_front() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        // Shared geometry/material so the state-sorted opaque comparator falls
        // through to front-to-back depth ordering.
        let shared_geometry = scene.world.insert_geometry(test_geometry());
        let shared_material = scene.world.insert_material(basic_material());
        for z in [-1.0, -2.0, -3.0] {
            let mesh = scene.create_mesh(shared_geometry, shared_material);
            scene.add(mesh);
            scene.set_position(mesh, 0.0, 0.0, z);
        }
        for z in [-1.0, -2.0, -3.0] {
            let mut material = basic_material();
            material.set_transparent(true);
            add_mesh(&mut scene, test_geometry(), material, [0.0, 0.0, z]);
        }
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 3);
        assert_eq!(list.transparent.len(), 3);

        let opaque_z: Vec<f32> = list.opaque.iter().map(|item| item.z).collect();
        assert!(
            opaque_z[0] < opaque_z[1] && opaque_z[1] < opaque_z[2],
            "opaque must be front-to-back: {opaque_z:?}"
        );
        let transparent_z: Vec<f32> = list.transparent.iter().map(|item| item.z).collect();
        assert!(
            transparent_z[0] > transparent_z[1] && transparent_z[1] > transparent_z[2],
            "transparent must be back-to-front: {transparent_z:?}"
        );
    }

    #[test]
    fn render_list_sort_group_order_and_render_order() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();

        let group = scene.create_group();
        scene.add(group);
        scene.object_mut(group).render_order = 5;
        let group_mesh = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        scene.add(group_mesh);
        // Re-parent under the group so groupOrder propagates.
        scene.add_child(group, group_mesh);

        let plain = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -6.0],
        );
        scene.object_mut(plain).render_order = 1;
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 2);
        let grouped = list
            .opaque
            .iter()
            .find(|item| item.object == group_mesh)
            .expect("grouped item");
        let plain_item = list
            .opaque
            .iter()
            .find(|item| item.object == plain)
            .expect("plain item");
        assert_eq!(grouped.group_order, 5);
        assert_eq!(plain_item.group_order, 0);
        // groupOrder sorts before renderOrder.
        assert!(list.opaque[0].group_order <= list.opaque[1].group_order);
    }

    #[test]
    fn render_list_single_material_ignores_draw_groups() {
        let device = require_device();
        let camera = test_camera();
        let mut geometry = test_geometry();
        geometry.add_group(0, 3, 0);
        geometry.add_group(3, 3, 1);

        let mut scene = Scene::new();
        let mesh = add_mesh(&mut scene, geometry, basic_material(), [0.0, 0.0, -5.0]);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        // v0.3.0 root-cause fix: a single-material mesh draws the WHOLE
        // geometry in ONE item, ignoring geometry.groups. Upstream Three.js
        // only splits per-group for multi-material arrays, which three-rs's
        // single-material `Mesh` does not have.
        assert_eq!(list.opaque.len(), 1);
        assert!(list.opaque[0].group.is_none());
        assert_eq!(list.opaque[0].object, mesh);
        assert_eq!(list.opaque[0].instance_count, 1);
    }

    #[test]
    fn render_list_instanced_mesh_and_geometry() {
        let device = require_device();
        let camera = test_camera();

        // Mesh::instance_count wins.
        let mut scene = Scene::new();
        let geometry_handle = scene.world.insert_geometry(test_geometry());
        let material_handle = scene.world.insert_material(basic_material());
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.world.mesh_mut(mesh_handle).unwrap().instance_count = 4;
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, -5.0);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.opaque[0].instance_count, 4);

        // InstancedBufferGeometry::instance_count is used when the mesh is not
        // instanced.
        let mut scene = Scene::new();
        let mut instanced = InstancedBufferGeometry::new();
        instanced.set_attribute(
            "position",
            Attribute::v3(vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
        );
        instanced.set_instance_count(8);
        let geometry_handle = scene.world.insert_geometry(instanced);
        let material_handle = scene.world.insert_material(basic_material());
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, -5.0);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.opaque[0].instance_count, 8);
    }

    #[test]
    fn instanced_batch_groups_only_compatible_contiguous_items() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let other_material = MaterialHandle::from_handle(three_core::Handle::new(1, 0));
        let make = |id: u64, z: f32, instances: u32, material: MaterialHandle| RenderItem {
            id,
            z,
            instance_count: instances,
            material,
            ..RenderItem::new(object, mesh, geometry, material, z, 0, 0, 12, 34)
        };

        let items = [
            make(0, 1.0, 1, material),
            make(1, 2.0, 4, material),
            make(2, 3.0, 1, other_material),
            make(3, 4.0, 2, material),
            make(4, 5.0, 8, material),
        ];
        let batches = batch_instanced(&items);
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[0].items[0].id, 0);
        assert_eq!(batches[0].items[1].id, 1);
        assert_eq!(batches[0].instance_count(), 5);
        assert_eq!(batches[1].len(), 1);
        assert_eq!(batches[2].len(), 2);
        assert_eq!(batches[2].instance_count(), 10);
        assert!(batches.iter().all(|batch| batch.key == items[0].batch_key()
            || batch.key == items[2].batch_key()));

        // The method form uses the opaque bucket without copying items.
        let mut list = RenderList::new();
        list.opaque = items.to_vec();
        let method_batches = list.batch_instanced();
        assert_eq!(method_batches.len(), batches.len());
        assert_eq!(method_batches[0].items.as_ptr(), list.opaque.as_ptr());

        assert!(batch_instanced(&[]).is_empty());
    }

    #[test]
    fn instanced_batch_key_includes_render_state_but_not_draw_parameters() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let base = RenderItem::new(object, mesh, geometry, material, 1.0, 0, 0, 1, 2);

        let other_group = RenderItem {
            group: Some(Group::new(3, 6, 0)),
            instance_count: 9,
            z: f32::NAN,
            id: 100,
            object: ObjectHandle::from_handle(three_core::Handle::new(99, 0)),
            ..base
        };
        assert_eq!(base.batch_key(), other_group.batch_key());

        let other_geometry = RenderItem {
            geometry: GeometryHandle::from_handle(three_core::Handle::new(8, 0)),
            ..base
        };
        assert_ne!(base.batch_key(), other_geometry.batch_key());

        let double_pass = RenderItem {
            needs_double_pass: true,
            ..base
        };
        assert_ne!(base.batch_key(), double_pass.batch_key());
    }

    #[test]
    fn render_list_transmissive_and_double_pass() {
        let device = require_device();
        let camera = test_camera();

        // Transmission > 0 routes to the transmissive list.
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            physical_material(0.5, Side::Front, false),
            [0.0, 0.0, -5.0],
        );
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.transmissive.len(), 1);
        assert_eq!(list.opaque.len(), 0);
        assert_eq!(list.transparent.len(), 0);
        assert!(!list.transmissive[0].needs_double_pass);

        // Double-sided transmissive material needs a double pass.
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            physical_material(0.5, Side::Double, false),
            [0.0, 0.0, -5.0],
        );
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.transmissive.len(), 1);
        assert!(list.transmissive[0].needs_double_pass);

        // forceSinglePass disables the double pass.
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            physical_material(0.5, Side::Double, true),
            [0.0, 0.0, -5.0],
        );
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert!(!list.transmissive[0].needs_double_pass);

        // Transparent (non-transmissive) material stays in the transparent list.
        let mut scene = Scene::new();
        let mut material = basic_material();
        material.set_transparent(true);
        add_mesh(&mut scene, test_geometry(), material, [0.0, 0.0, -5.0]);
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.transparent.len(), 1);
        assert_eq!(list.transmissive.len(), 0);
    }

    #[test]
    fn render_list_build_is_idempotent() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        finish(&mut scene);

        let mut list = RenderList::new();
        list.build(&scene, &camera, &device);
        let first = list.len();
        list.build(&scene, &camera, &device);
        assert_eq!(list.len(), first);
        assert_eq!(list.opaque.len(), 1);
    }

    #[test]
    fn render_list_camera_layers() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let layer0 = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        let layer1 = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -6.0],
        );
        scene.object_mut(layer1).layers.set(1);
        finish(&mut scene);

        let mut list = RenderList::new();
        list.build_with_camera_layers(&scene, &camera, Layers::new(), &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.opaque[0].object, layer0);

        let mut list = RenderList::new();
        let mut all = Layers::new();
        all.enable(1);
        list.build_with_camera_layers(&scene, &camera, all, &device);
        assert_eq!(list.opaque.len(), 2);
    }

    #[test]
    fn render_list_ortho_camera_and_lights() {
        let device = require_device();
        let camera = ortho_camera();
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        let light = scene.create_light();
        scene.add(light);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.lights, vec![light]);
        assert!(list.opaque[0].z.is_finite());
    }

    #[test]
    fn render_list_nested_groups_and_visibility() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();

        let outer = scene.create_group();
        scene.add(outer);
        scene.object_mut(outer).render_order = 2;
        let inner = scene.create_group();
        scene.add_child(outer, inner);
        scene.object_mut(inner).render_order = 7;
        let mesh = add_mesh(
            &mut scene,
            test_geometry(),
            basic_material(),
            [0.0, 0.0, -5.0],
        );
        scene.add_child(inner, mesh);
        finish(&mut scene);

        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        // The innermost group's renderOrder wins.
        assert_eq!(list.opaque[0].group_order, 7);

        // Hiding the outer group prunes the whole subtree.
        scene.object_mut(outer).visible = false;
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 0);
    }

    #[test]
    fn material_view_ids_are_deterministic() {
        let a = basic_material();
        let b = basic_material();
        let view_a = MaterialView::from_trait(&a);
        let view_b = MaterialView::from_trait(&b);
        assert_eq!(view_a.material_id(), view_a.material_id());
        assert_eq!(view_a.program_id(), view_a.program_id());
        assert_ne!(view_a.material_id(), view_b.material_id());
        assert_ne!(view_a.program_id(), view_b.program_id());
    }

    #[test]
    fn material_view_program_id_changes_with_state() {
        let mut material = basic_material();
        let before = MaterialView::from_trait(&material).program_id();
        material.parameters.opacity = 0.5;
        let after = MaterialView::from_trait(&material).program_id();
        assert_ne!(before, after);

        let mut material = basic_material();
        let before = MaterialView::from_trait(&material).program_id();
        material.parameters.wireframe = true;
        let after = MaterialView::from_trait(&material).program_id();
        assert_ne!(before, after);
    }

    #[test]
    fn material_view_needs_double_pass() {
        let mut world = World::new();
        let double = world.insert_material(physical_material(0.5, Side::Double, false));
        let single = world.insert_material(physical_material(0.5, Side::Double, true));
        let zero = world.insert_material(physical_material(0.0, Side::Double, false));
        let front = world.insert_material(physical_material(0.5, Side::Front, false));

        assert!(material_view(&world, double).unwrap().needs_double_pass());
        assert!(!material_view(&world, single).unwrap().needs_double_pass());
        assert!(!material_view(&world, zero).unwrap().needs_double_pass());
        assert!(!material_view(&world, front).unwrap().needs_double_pass());
    }

    #[test]
    fn material_view_boxed_trait_object() {
        let material: Box<dyn Material> = Box::new(basic_material());
        let view = MaterialView::from_trait(&*material);
        assert_eq!(view.uuid, material.uuid());
        assert!(!view.transparent);
        assert!(view.visible);
    }

    #[test]
    fn render_list_standard_material_is_opaque() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        add_mesh(
            &mut scene,
            test_geometry(),
            standard_material(),
            [0.0, 0.0, -5.0],
        );
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
        assert_eq!(list.transparent.len(), 0);
    }

    #[test]
    fn render_list_color_is_irrelevant() {
        // A material with a non-default colour still classifies identically.
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let mut material = basic_material();
        material.parameters.color = Color::new_hex(0xff0000);
        add_mesh(&mut scene, test_geometry(), material, [0.0, 0.0, -5.0]);
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 1);
    }

    #[test]
    fn render_list_null_material_is_skipped() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let geometry_handle = scene.world.insert_geometry(test_geometry());
        let mesh_handle = scene.create_mesh(geometry_handle, MaterialHandle::NULL);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, -5.0);
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 0);
    }

    #[test]
    fn render_list_missing_geometry_is_skipped() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let material_handle = scene.world.insert_material(basic_material());
        let mesh_handle = scene.create_mesh(GeometryHandle::NULL, material_handle);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, -5.0);
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 0);
    }

    #[test]
    fn render_list_invisible_material_is_skipped() {
        let device = require_device();
        let camera = test_camera();
        let mut scene = Scene::new();
        let mut material = basic_material();
        material.parameters.visible = false;
        add_mesh(&mut scene, test_geometry(), material, [0.0, 0.0, -5.0]);
        finish(&mut scene);
        let list = build(&scene, &camera, &device);
        assert_eq!(list.opaque.len(), 0);
    }

    #[test]
    fn render_list_draw_range_and_group_defaults() {
        let item = RenderItem::new(
            ObjectHandle::NULL,
            MeshHandle::NULL,
            GeometryHandle::NULL,
            MaterialHandle::NULL,
            f32::NAN,
            0,
            0,
            0,
            0,
        );
        assert!(item.z.is_nan());
        assert_eq!(item.group_count(), u32::MAX);
        // NaN is handled deterministically by total_cmp: positive NaN sorts
        // after every finite value.
        let other = RenderItem { z: 0.0, ..item };
        assert_eq!(painter_sort_stable(&item, &other), Ordering::Greater);
        assert_eq!(painter_sort_stable(&other, &item), Ordering::Less);
    }

    #[test]
    fn render_list_clone_and_debug() {
        let object = ObjectHandle::from_handle(three_core::Handle::new(0, 0));
        let mesh = MeshHandle::from_handle(three_core::Handle::new(0, 0));
        let geometry = GeometryHandle::from_handle(three_core::Handle::new(0, 0));
        let material = MaterialHandle::from_handle(three_core::Handle::new(0, 0));
        let item = RenderItem::new(object, mesh, geometry, material, 0.0, 0, 0, 0, 0);
        let cloned = item;
        assert_eq!(cloned, item);
        let debug = format!("{item:?}");
        assert!(debug.contains("RenderItem"));
        let list = RenderList::new();
        assert!(format!("{list:?}").contains("RenderList"));
    }

    #[test]
    fn material_view_world_boxed_trait_object() {
        let material = basic_material();
        let uuid = material.uuid();
        let mut world = World::new();
        let boxed: Box<dyn Material> = Box::new(material);
        let handle = world.insert_material(boxed);
        let view = material_view(&world, handle).expect("material view");
        assert!(!view.transparent);
        assert!(view.visible);
        assert_eq!(view.uuid, uuid);
    }

    #[test]
    fn material_view_world_concrete_types() {
        let mut world = World::new();
        let basic = world.insert_material(basic_material());
        let standard = world.insert_material(standard_material());
        let physical = world.insert_material(physical_material(0.5, Side::Double, false));

        let basic_view = material_view(&world, basic).expect("basic");
        assert!(!basic_view.transparent);
        assert_eq!(basic_view.transmission, 0.0);

        let standard_view = material_view(&world, standard).expect("standard");
        assert!(!standard_view.transparent);
        assert_eq!(standard_view.transmission, 0.0);

        let physical_view = material_view(&world, physical).expect("physical");
        assert_eq!(physical_view.transmission, 0.5);
        assert!(physical_view.needs_double_pass());

        let missing = MaterialHandle::from_handle(three_core::Handle::new(99, 0));
        assert!(material_view(&world, missing).is_none());
    }
}
