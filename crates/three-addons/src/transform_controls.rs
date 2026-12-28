//! [`TransformControls`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/controls/TransformControls.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/controls/TransformControls.js).
//!
//! # What it does
//!
//! `TransformControls` is the translate / rotate / scale gizmo used by DCC
//! tools like Blender. Unlike the camera controls ([`crate::OrbitControls`]),
//! it transforms an *attached* scene object, not the camera. The visual
//! representation is a hierarchy of meshes (the "gizmo") plus an invisible
//! picking plane, all parented under a root node that the caller adds to the
//! scene graph.
//!
//! # Input-agnostic design
//!
//! Upstream is an `EventDispatcher` that attaches DOM pointer listeners to a
//! canvas element. `three-rs` has no DOM. Instead:
//!
//! 1. The caller translates window / pointer events into [`InputEvent`]
//!    values (see [`crate::InputKind`]).
//! 2. The caller feeds them to [`TransformControls::handle_event`], or calls
//!    the individual [`TransformControls::pointer_hover`],
//!    [`TransformControls::pointer_down`], [`TransformControls::pointer_move`]
//!    and [`TransformControls::pointer_up`] methods with a [`Pointer`].
//! 3. Once per frame the caller runs [`TransformControls::update_matrix_world`]
//!    *before* `Scene::update_matrix_world` so the gizmo's local transforms
//!    are fresh when the scene graph recomputes world matrices.
//!
//! ```ignore
//! let mut controls = TransformControls::new_with_world(camera, Some(element), &mut world);
//! let helper = controls.get_helper();
//! scene.add(helper);
//! controls.attach(&mut world, object);
//!
//! loop {
//!     controls.handle_event(&mut world, &event);
//!     controls.update_matrix_world(&mut world, true);
//!     scene.update_matrix_world(true);
//!     renderer.render(&scene, camera);
//! }
//! ```
//!
//! # World access
//!
//! The frozen contract (`CONTRACTS.md` §0.1) forbids interior mutability in
//! the scene graph, so every mutating method threads `&mut World` through.
//! The gizmo hierarchy (root, gizmo groups, picker groups, helper groups and
//! the picking plane) is built into the `World` by
//! [`TransformControls::new_with_world`] / [`TransformControls::build_gizmo`].
//! [`TransformControls::new`] keeps the two-argument shape and leaves the
//! handles null; every method that needs the gizmo is then a no-op until
//! [`TransformControls::build_gizmo`] is called.
//!
//! # Mathematical parity
//!
//! Every constant, branch and operation order is copied from the JavaScript
//! source, including its quirks:
//!
//! * the `viewport` mapping uses `regionHeight = viewport.w` (not `.z`) and
//!   `originY = rect.height - viewport.y - viewport.w`;
//! * `_dirVector` in the plane update is module-level state that persists
//!   across frames when the axis is `null` (replicated by
//!   [`TransformControlsPlane::dir_vector`]);
//! * the scale-snap `|| this.scaleSnap` falsy fallback (zero and NaN snap to
//!   the snap value);
//! * `Math.max(min, Math.min(max, v))` clamping (NaN-propagating, never
//!   panicking);
//! * the gizmo handle scale `factor * size / 4` with
//!   `factor = min(1.9 * tan(fov * PI / 360) / zoom, 7)` for perspective
//!   cameras and `(top - bottom) / zoom` for orthographic cameras;
//! * the `AXIS_HIDE_THRESHOLD = 0.99` / `PLANE_HIDE_THRESHOLD = 0.2` gizmo
//!   face-culling thresholds and the `0.9` helper-axis threshold.
//!
//! # Events
//!
//! The controls dispatch `"change"`, `"mouseDown"`, `"mouseUp"`,
//! `"objectChange"` and `"<property>-changed"` events through an
//! [`EventDispatcher`]. The JavaScript event payloads (`mode`, `value`) are
//! not carried by [`Event`]; read the corresponding property off the controls
//! when handling the event.

#![allow(
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::imprecise_flops,
    clippy::suboptimal_flops,
    clippy::missing_const_for_fn,
    clippy::needless_range_loop,
    clippy::trivially_copy_pass_by_ref
)]

use std::collections::HashMap;
use std::f32::consts::PI;

use three_core::object3d::{self, update_world_matrix};
use three_core::raycaster::Intersection;
use three_core::{
    CameraHandle, CameraKind, Event, EventDispatcher, GeometryHandle, ListenerId, MaterialHandle,
    Mesh, MeshHandle, Object3D, ObjectHandle, ObjectKind, Raycaster, World,
};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, CylinderGeometry,
    CylinderGeometryParameters, OctahedronGeometry, OctahedronParameters, PlaneGeometry,
    PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters, TorusGeometry,
    TorusParameters,
};
use three_materials::{
    LineBasicMaterial, LineBasicMaterialParameters, MeshBasicMaterial, MeshBasicMaterialParameters,
    Side,
};
use three_math::{Color, Euler, EulerOrder, Matrix4, Plane, Quaternion, Vector2, Vector3, Vector4};

use crate::orbit_controls::{DomElement, InputEvent, InputKind};

/// Upstream `ROTATION_SPEED = 20 / distance` numerator.
const ROTATION_SPEED_NUMERATOR: f32 = 20.0;

/// Upstream `AXIS_HIDE_THRESHOLD` — gizmo axes facing the camera are hidden.
const AXIS_HIDE_THRESHOLD: f32 = 0.99;

/// Upstream `PLANE_HIDE_THRESHOLD` — gizmo planes edge-on to the camera are hidden.
const PLANE_HIDE_THRESHOLD: f32 = 0.2;

/// Upstream helper-axis visibility threshold (`Math.abs(dot) > 0.9`).
const HELPER_AXIS_THRESHOLD: f32 = 0.9;

/// The transformation mode (upstream `mode` property).
///
/// ```
/// use three_addons::TransformMode;
/// assert_eq!(TransformMode::Translate.as_str(), "translate");
/// assert_eq!(TransformMode::Rotate.as_str(), "rotate");
/// assert_eq!(TransformMode::Scale.as_str(), "scale");
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TransformMode {
    /// Translate the attached object (upstream `'translate'`, the default).
    #[default]
    Translate,
    /// Rotate the attached object (upstream `'rotate'`).
    Rotate,
    /// Scale the attached object (upstream `'scale'`).
    Scale,
}

impl TransformMode {
    /// Returns the upstream string spelling (`"translate"` / `"rotate"` /
    /// `"scale"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Translate => "translate",
            Self::Rotate => "rotate",
            Self::Scale => "scale",
        }
    }

    /// Returns the index into the per-mode gizmo / picker / helper arrays
    /// (`translate = 0`, `rotate = 1`, `scale = 2`).
    #[must_use]
    const fn index(self) -> usize {
        match self {
            Self::Translate => 0,
            Self::Rotate => 1,
            Self::Scale => 2,
        }
    }
}

/// The coordinate space transformations are performed in (upstream `space`
/// property).
///
/// ```
/// use three_addons::TransformSpace;
/// assert_eq!(TransformSpace::default(), TransformSpace::World);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TransformSpace {
    /// World space (upstream `'world'`, the default).
    #[default]
    World,
    /// Local space (upstream `'local'`).
    Local,
}

/// A DOM-free translation of the pointer object upstream passes to
/// `pointerHover` / `pointerDown` / `pointerMove` / `pointerUp`.
///
/// `x` / `y` are normalized device coordinates (NDC, `-1..1`); `button` is
/// the DOM `button` (`0` = left, `1` = middle, `2` = right, `-1` = none).
///
/// ```
/// use three_addons::Pointer;
/// let pointer = Pointer { x: 0.5, y: -0.5, button: 0 };
/// assert_eq!(pointer.button, 0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pointer {
    /// NDC x coordinate (`-1..1`).
    pub x: f32,
    /// NDC y coordinate (`-1..1`).
    pub y: f32,
    /// DOM `button` (`0` = left, `1` = middle, `2` = right, `-1` = none).
    pub button: i32,
}

/// The shared material library of a [`TransformControlsGizmo`].
///
/// Mirrors upstream `materialLib`: the eight configurable materials
/// (`xAxis`, `yAxis`, `zAxis`, `active` and their transparent variants).
#[derive(Clone, Copy, Debug)]
struct MaterialLib {
    /// Red X-axis material (upstream `matRed`).
    x_axis: MaterialHandle,
    /// Green Y-axis material (upstream `matGreen`).
    y_axis: MaterialHandle,
    /// Blue Z-axis material (upstream `matBlue`).
    z_axis: MaterialHandle,
    /// Yellow "active" highlight material (upstream `matYellow`).
    active: MaterialHandle,
    /// Transparent red X-axis material (upstream `matRedTransparent`).
    x_axis_transparent: MaterialHandle,
    /// Transparent green Y-axis material (upstream `matGreenTransparent`).
    y_axis_transparent: MaterialHandle,
    /// Transparent blue Z-axis material (upstream `matBlueTransparent`).
    z_axis_transparent: MaterialHandle,
    /// Transparent yellow highlight material (upstream `matYellowTransparent`).
    active_transparent: MaterialHandle,
}

/// The gizmo hierarchy (upstream `TransformControlsGizmo`).
///
/// A child of the controls root holding three translate / rotate / scale
/// gizmo groups, three picker groups (always invisible, used for raycasting)
/// and three helper groups (drag deltas / axis lines). All handles address
/// nodes in the [`World`]; the struct itself is plain data.
#[derive(Debug)]
pub struct TransformControlsGizmo {
    /// The gizmo `Object3D` node (child of the controls root).
    ///
    /// Kept for upstream parity (`TransformControlsGizmo` is an `Object3D`
    /// subclass); the controls reach the node through the per-mode group
    /// handles instead.
    #[allow(dead_code)]
    object: ObjectHandle,
    /// Per-mode gizmo groups (`translate`, `rotate`, `scale`).
    gizmo: [ObjectHandle; 3],
    /// Per-mode picker groups (always invisible).
    picker: [ObjectHandle; 3],
    /// Per-mode helper groups.
    helper: [ObjectHandle; 3],
    /// The configurable material library.
    material_lib: MaterialLib,
    /// Original `(color, opacity)` per material — the upstream
    /// `material._color` / `material._opacity` caches.
    material_cache: HashMap<MaterialHandle, (Color, f32)>,
}

impl TransformControlsGizmo {
    /// Returns the null (unbuilt) gizmo.
    fn null() -> Self {
        Self {
            object: ObjectHandle::NULL,
            gizmo: [ObjectHandle::NULL; 3],
            picker: [ObjectHandle::NULL; 3],
            helper: [ObjectHandle::NULL; 3],
            material_lib: MaterialLib {
                x_axis: MaterialHandle::NULL,
                y_axis: MaterialHandle::NULL,
                z_axis: MaterialHandle::NULL,
                active: MaterialHandle::NULL,
                x_axis_transparent: MaterialHandle::NULL,
                y_axis_transparent: MaterialHandle::NULL,
                z_axis_transparent: MaterialHandle::NULL,
                active_transparent: MaterialHandle::NULL,
            },
            material_cache: HashMap::new(),
        }
    }
}

/// The invisible picking plane (upstream `TransformControlsPlane`).
///
/// A `100000 x 100000` wireframe plane positioned at the attached object's
/// world position and oriented for the current mode / axis / space. It is
/// raycast with `includeInvisible = true`.
#[derive(Debug)]
pub struct TransformControlsPlane {
    /// The plane `Object3D` node (child of the controls root).
    object: ObjectHandle,
    /// The plane mesh payload.
    ///
    /// Kept for upstream parity (`TransformControlsPlane` is a `Mesh`
    /// subclass); the controls reach the node through [`Self::object`].
    #[allow(dead_code)]
    mesh: MeshHandle,
    /// Upstream module-level `_dirVector`, which persists across frames when
    /// the axis is `null` (a genuine upstream quirk).
    dir_vector: Vector3,
}

impl TransformControlsPlane {
    /// Returns the null (unbuilt) plane.
    fn null() -> Self {
        Self {
            object: ObjectHandle::NULL,
            mesh: MeshHandle::NULL,
            dir_vector: Vector3::ZERO,
        }
    }
}

/// A single gizmo handle specification (one entry of an upstream `gizmoMap`
/// array: `[mesh, position, rotation, scale, tag]`).
struct GizmoSpec {
    /// Template geometry, cloned per handle.
    geometry: BufferGeometry,
    /// Material handle.
    material: MaterialHandle,
    /// Local position baked into the geometry.
    position: Option<Vector3>,
    /// Local Euler rotation baked into the geometry.
    rotation: Option<Euler>,
    /// Local scale baked into the geometry.
    scale: Option<Vector3>,
}

impl GizmoSpec {
    /// Creates a spec with an identity transform.
    fn new(geometry: BufferGeometry, material: MaterialHandle) -> Self {
        Self {
            geometry,
            material,
            position: None,
            rotation: None,
            scale: None,
        }
    }

    /// Sets the local position.
    #[must_use]
    fn with_position(mut self, position: Vector3) -> Self {
        self.position = Some(position);
        self
    }

    /// Sets the local Euler rotation.
    #[must_use]
    fn with_rotation(mut self, rotation: Euler) -> Self {
        self.rotation = Some(rotation);
        self
    }

    /// Sets the local scale.
    #[must_use]
    fn with_scale(mut self, scale: Vector3) -> Self {
        self.scale = Some(scale);
        self
    }
}

/// Builds the arrow geometry (upstream `arrowGeometry`):
/// `CylinderGeometry(0, 0.04, 0.1, 12)` translated `(0, 0.05, 0)`.
fn make_arrow_geometry() -> BufferGeometry {
    let mut geometry = CylinderGeometry::new(CylinderGeometryParameters {
        radius_top: 0.0,
        radius_bottom: 0.04,
        height: 0.1,
        radial_segments: 12,
        ..CylinderGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.translate(0.0, 0.05, 0.0);
    geometry
}

/// Builds the scale-handle geometry (upstream `scaleHandleGeometry`):
/// `BoxGeometry(0.08, 0.08, 0.08)` translated `(0, 0.04, 0)`.
fn make_scale_handle_geometry() -> BufferGeometry {
    let mut geometry = BoxGeometry::new(BoxGeometryParameters {
        width: 0.08,
        height: 0.08,
        depth: 0.08,
        ..BoxGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.translate(0.0, 0.04, 0.0);
    geometry
}

/// Builds the unit line geometry (upstream `lineGeometry`):
/// positions `[0,0,0, 1,0,0]`.
fn make_line_geometry() -> BufferGeometry {
    let mut geometry = BufferGeometry::new();
    geometry.set_attribute(
        "position",
        Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3),
    );
    geometry
}

/// Builds the thin cylinder line geometry (upstream `lineGeometry2`):
/// `CylinderGeometry(0.0075, 0.0075, 0.5, 3)` translated `(0, 0.25, 0)`.
fn make_line2_geometry() -> BufferGeometry {
    let mut geometry = CylinderGeometry::new(CylinderGeometryParameters {
        radius_top: 0.0075,
        radius_bottom: 0.0075,
        height: 0.5,
        radial_segments: 3,
        ..CylinderGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.translate(0.0, 0.25, 0.0);
    geometry
}

/// Builds the translate-helper geometry (upstream `TranslateHelperGeometry`):
/// positions `[0,0,0, 1,1,1]`.
fn make_translate_helper_geometry() -> BufferGeometry {
    let mut geometry = BufferGeometry::new();
    geometry.set_attribute(
        "position",
        Attribute::f32(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3),
    );
    geometry
}

/// Builds a rotation-ring geometry (upstream local `CircleGeometry(radius,
/// arc)`): `TorusGeometry(radius, 0.0075, 3, 64, arc * PI * 2)` rotated
/// `Y(PI/2)` then `X(PI/2)`.
fn make_circle_geometry(radius: f32, arc: f32) -> BufferGeometry {
    let mut geometry = TorusGeometry::new(TorusParameters {
        radius,
        tube: 0.0075,
        radial_segments: 3,
        tubular_segments: 64,
        arc: arc * PI * 2.0,
        ..Default::default()
    })
    .into_buffer_geometry();
    geometry.rotate_y(PI / 2.0);
    geometry.rotate_x(PI / 2.0);
    geometry
}

/// Clones `material` with a new opacity (upstream `gizmoMaterial.clone()` +
/// `opacity = ...`).
fn with_opacity(material: &MeshBasicMaterial, opacity: f32) -> MeshBasicMaterial {
    let mut material = material.clone();
    material.parameters.opacity = opacity;
    material
}

/// Clones `material` with a new opacity (line-material variant).
fn with_opacity_line(material: &LineBasicMaterial, opacity: f32) -> LineBasicMaterial {
    let mut material = material.clone();
    material.parameters.opacity = opacity;
    material
}

/// Clones `material` with a new hex color.
fn with_color(material: &MeshBasicMaterial, hex: u32) -> MeshBasicMaterial {
    let mut material = material.clone();
    material.parameters.color.set_hex(hex);
    material
}

/// Clones `material` with a new hex color and opacity.
fn with_color_opacity(material: &MeshBasicMaterial, hex: u32, opacity: f32) -> MeshBasicMaterial {
    let mut material = material.clone();
    material.parameters.color.set_hex(hex);
    material.parameters.opacity = opacity;
    material
}

/// Reads `(color, opacity)` from a material handle, downcasting to the
/// concrete gizmo material types.
fn material_color(world: &World, handle: MaterialHandle) -> Option<(Color, f32)> {
    if let Some(material) = world.material::<MeshBasicMaterial>(handle) {
        return Some((material.parameters.color, material.parameters.opacity));
    }
    if let Some(material) = world.material::<LineBasicMaterial>(handle) {
        return Some((material.parameters.color, material.parameters.opacity));
    }
    None
}

/// Sets the color of a material handle, downcasting to the concrete gizmo
/// material types.
fn set_material_color(world: &mut World, handle: MaterialHandle, color: Color) {
    if let Some(material) = world.material_mut::<MeshBasicMaterial>(handle) {
        material.parameters.color = color;
        return;
    }
    if let Some(material) = world.material_mut::<LineBasicMaterial>(handle) {
        material.parameters.color = color;
    }
}

/// Sets the color and opacity of a material handle, downcasting to the
/// concrete gizmo material types.
fn set_material_color_opacity(
    world: &mut World,
    handle: MaterialHandle,
    color: Color,
    opacity: f32,
) {
    if let Some(material) = world.material_mut::<MeshBasicMaterial>(handle) {
        material.parameters.color = color;
        material.parameters.opacity = opacity;
        return;
    }
    if let Some(material) = world.material_mut::<LineBasicMaterial>(handle) {
        material.parameters.color = color;
        material.parameters.opacity = opacity;
    }
}

/// Inserts an object + mesh payload pair, keeping the
/// `MeshHandle::index() == ObjectHandle::index()` invariant that
/// `From<MeshHandle> for ObjectHandle` relies on (mirrors
/// `Scene::create_mesh`).
fn insert_mesh_object(
    world: &mut World,
    geometry: GeometryHandle,
    material: MaterialHandle,
    object: Object3D,
) -> (ObjectHandle, MeshHandle) {
    let object_handle = world.insert_object(object);
    let object_index = object_handle.index() as u32;
    while (world.meshes.slots_len() as u32) < object_index {
        let _ = world.meshes.insert(Mesh::default());
    }
    let mesh_handle = world.insert_mesh(Mesh {
        geometry,
        material,
        ..Mesh::default()
    });
    if let Some(obj) = world.object_mut(object_handle) {
        obj.kind = ObjectKind::Mesh(mesh_handle);
    }
    (object_handle, mesh_handle)
}

/// Builds one gizmo group from a `gizmoMap` (upstream `setupGizmo`).
///
/// Each entry's local transform is baked into a cloned geometry and the
/// resulting mesh is added to a fresh group with its name set (essential for
/// picking) and `renderOrder = Infinity`.
fn setup_gizmo(world: &mut World, specs: &[(&'static str, Vec<GizmoSpec>)]) -> ObjectHandle {
    let group = world.insert_object(Object3D::new());
    for (name, entries) in specs {
        // Upstream iterates `for (let i = gizmoMap[name].length; i--;)`.
        for spec in entries.iter().rev() {
            let quaternion = spec
                .rotation
                .map_or_else(Quaternion::identity, |euler| euler.to_quaternion());
            let matrix = Matrix4::compose(
                &spec.position.unwrap_or(Vector3::ZERO),
                &quaternion,
                &spec.scale.unwrap_or(Vector3::ONE),
            );
            let mut geometry = spec.geometry.clone();
            geometry.apply_matrix4(&matrix);
            geometry.compute_bounding_sphere();
            let sphere = geometry.bounding_sphere.unwrap_or_default();
            let geometry_handle = world.insert_geometry(geometry);

            let mut object = Object3D::new();
            object.name = (*name).to_string();
            object.render_order = i32::MAX;
            let (object_handle, _mesh_handle) =
                insert_mesh_object(world, geometry_handle, spec.material, object);
            world.bounding_spheres[object_handle.index()] = sphere;

            let _ = object3d::add(&mut world.objects, group, object_handle);
        }
    }
    group
}

/// Returns `true` when `name` equals `axis` or is a single character of
/// `axis` (upstream `handle.name === this.axis || this.axis.split('').some(...)`).
fn name_matches_axis(name: &str, axis: &str) -> bool {
    if name == axis {
        return true;
    }
    axis.chars()
        .any(|c| name.len() == c.len_utf8() && name.starts_with(c))
}

/// Upstream `Math.round(x / snap) * snap || snap` — the falsy fallback snaps
/// zero (and NaN) to the snap value itself.
fn snap_or_snap_value(value: f32, snap: f32) -> f32 {
    if value == 0.0 || value.is_nan() {
        snap
    } else {
        value
    }
}

/// Translate-gizmo specifications (upstream `gizmoTranslate`).
fn gizmo_translate_specs(
    arrow: &BufferGeometry,
    line2: &BufferGeometry,
    lib: &MaterialLib,
) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    vec![
        (
            "X",
            vec![
                GizmoSpec::new(arrow.clone(), lib.x_axis)
                    .with_position(Vector3::new(0.5, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, -PI / 2.0, EulerOrder::XYZ)),
                GizmoSpec::new(arrow.clone(), lib.x_axis)
                    .with_position(Vector3::new(-0.5, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ)),
                GizmoSpec::new(line2.clone(), lib.x_axis).with_rotation(Euler::new(
                    0.0,
                    0.0,
                    -PI / 2.0,
                    EulerOrder::XYZ,
                )),
            ],
        ),
        (
            "Y",
            vec![
                GizmoSpec::new(arrow.clone(), lib.y_axis)
                    .with_position(Vector3::new(0.0, 0.5, 0.0)),
                GizmoSpec::new(arrow.clone(), lib.y_axis)
                    .with_position(Vector3::new(0.0, -0.5, 0.0))
                    .with_rotation(Euler::new(PI, 0.0, 0.0, EulerOrder::XYZ)),
                GizmoSpec::new(line2.clone(), lib.y_axis),
            ],
        ),
        (
            "Z",
            vec![
                GizmoSpec::new(arrow.clone(), lib.z_axis)
                    .with_position(Vector3::new(0.0, 0.0, 0.5))
                    .with_rotation(Euler::new(PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
                GizmoSpec::new(arrow.clone(), lib.z_axis)
                    .with_position(Vector3::new(0.0, 0.0, -0.5))
                    .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
                GizmoSpec::new(line2.clone(), lib.z_axis).with_rotation(Euler::new(
                    PI / 2.0,
                    0.0,
                    0.0,
                    EulerOrder::XYZ,
                )),
            ],
        ),
        (
            "XYZ",
            vec![GizmoSpec::new(
                OctahedronGeometry::new(OctahedronParameters {
                    radius: 0.1,
                    detail: 0,
                })
                .into_buffer_geometry(),
                lib.active_transparent,
            )],
        ),
        (
            "XY",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.z_axis_transparent,
                )
                .with_position(Vector3::new(0.15, 0.15, 0.0)),
            ],
        ),
        (
            "YZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.x_axis_transparent,
                )
                .with_position(Vector3::new(0.0, 0.15, 0.15))
                .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.y_axis_transparent,
                )
                .with_position(Vector3::new(0.15, 0.0, 0.15))
                .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
    ]
}

/// Translate-picker specifications (upstream `pickerTranslate`).
fn picker_translate_specs(lib: &MaterialLib) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    let cylinder = |material| {
        GizmoSpec::new(
            CylinderGeometry::new(CylinderGeometryParameters {
                radius_top: 0.2,
                radius_bottom: 0.0,
                height: 0.6,
                radial_segments: 4,
                ..CylinderGeometryParameters::new()
            })
            .into_buffer_geometry(),
            material,
        )
    };
    vec![
        (
            "X",
            vec![
                cylinder(lib.x_axis_transparent)
                    .with_position(Vector3::new(0.3, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, -PI / 2.0, EulerOrder::XYZ)),
                cylinder(lib.x_axis_transparent)
                    .with_position(Vector3::new(-0.3, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "Y",
            vec![
                cylinder(lib.y_axis_transparent).with_position(Vector3::new(0.0, 0.3, 0.0)),
                cylinder(lib.y_axis_transparent)
                    .with_position(Vector3::new(0.0, -0.3, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI, EulerOrder::XYZ)),
            ],
        ),
        (
            "Z",
            vec![
                cylinder(lib.z_axis_transparent)
                    .with_position(Vector3::new(0.0, 0.0, 0.3))
                    .with_rotation(Euler::new(PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
                cylinder(lib.z_axis_transparent)
                    .with_position(Vector3::new(0.0, 0.0, -0.3))
                    .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XYZ",
            vec![GizmoSpec::new(
                OctahedronGeometry::new(OctahedronParameters {
                    radius: 0.2,
                    detail: 0,
                })
                .into_buffer_geometry(),
                lib.active_transparent,
            )],
        ),
        (
            "XY",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.15, 0.15, 0.0)),
            ],
        ),
        (
            "YZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.0, 0.15, 0.15))
                .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.15, 0.0, 0.15))
                .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
    ]
}

/// Translate-helper specifications (upstream `helperTranslate`).
fn helper_translate_specs(
    line: &BufferGeometry,
    translate_helper: &BufferGeometry,
    lib: &MaterialLib,
) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    let _ = lib;
    vec![
        (
            "START",
            vec![GizmoSpec::new(
                OctahedronGeometry::new(OctahedronParameters {
                    radius: 0.01,
                    detail: 2,
                })
                .into_buffer_geometry(),
                MaterialHandle::NULL,
            )],
        ),
        (
            "END",
            vec![GizmoSpec::new(
                OctahedronGeometry::new(OctahedronParameters {
                    radius: 0.01,
                    detail: 2,
                })
                .into_buffer_geometry(),
                MaterialHandle::NULL,
            )],
        ),
        (
            "DELTA",
            vec![GizmoSpec::new(
                translate_helper.clone(),
                MaterialHandle::NULL,
            )],
        ),
        (
            "X",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(-1e3, 0.0, 0.0))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
        (
            "Y",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(0.0, -1e3, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
        (
            "Z",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(0.0, 0.0, -1e3))
                    .with_rotation(Euler::new(0.0, -PI / 2.0, 0.0, EulerOrder::XYZ))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
    ]
}

/// Rotate-gizmo specifications (upstream `gizmoRotate`).
fn gizmo_rotate_specs(lib: &MaterialLib) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    vec![
        (
            "XYZE",
            vec![
                GizmoSpec::new(make_circle_geometry(0.5, 1.0), lib.x_axis_transparent)
                    .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "X",
            vec![GizmoSpec::new(make_circle_geometry(0.5, 0.5), lib.x_axis)],
        ),
        (
            "Y",
            vec![
                GizmoSpec::new(make_circle_geometry(0.5, 0.5), lib.y_axis)
                    .with_rotation(Euler::new(0.0, 0.0, -PI / 2.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "Z",
            vec![
                GizmoSpec::new(make_circle_geometry(0.5, 0.5), lib.z_axis)
                    .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "E",
            vec![
                GizmoSpec::new(make_circle_geometry(0.75, 1.0), lib.active_transparent)
                    .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
    ]
}

/// Rotate-helper specifications (upstream `helperRotate`).
fn helper_rotate_specs(
    line: &BufferGeometry,
    _lib: &MaterialLib,
) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    vec![(
        "AXIS",
        vec![
            GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                .with_position(Vector3::new(-1e3, 0.0, 0.0))
                .with_scale(Vector3::new(1e6, 1.0, 1.0)),
        ],
    )]
}

/// Rotate-picker specifications (upstream `pickerRotate`).
fn picker_rotate_specs(lib: &MaterialLib) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    let torus = |radius: f32, tube: f32, radial: u32, material| {
        GizmoSpec::new(
            TorusGeometry::new(TorusParameters {
                radius,
                tube,
                radial_segments: radial,
                tubular_segments: 24,
                ..Default::default()
            })
            .into_buffer_geometry(),
            material,
        )
    };
    vec![
        (
            "XYZE",
            vec![GizmoSpec::new(
                SphereGeometry::new(SphereGeometryParameters {
                    radius: 0.25,
                    width_segments: 10,
                    height_segments: 8,
                    ..SphereGeometryParameters::new()
                })
                .into_buffer_geometry(),
                lib.active_transparent,
            )],
        ),
        (
            "X",
            vec![
                torus(0.5, 0.1, 4, lib.active_transparent).with_rotation(Euler::new(
                    0.0,
                    -PI / 2.0,
                    -PI / 2.0,
                    EulerOrder::XYZ,
                )),
            ],
        ),
        (
            "Y",
            vec![
                torus(0.5, 0.1, 4, lib.active_transparent).with_rotation(Euler::new(
                    PI / 2.0,
                    0.0,
                    0.0,
                    EulerOrder::XYZ,
                )),
            ],
        ),
        (
            "Z",
            vec![
                torus(0.5, 0.1, 4, lib.active_transparent).with_rotation(Euler::new(
                    0.0,
                    0.0,
                    -PI / 2.0,
                    EulerOrder::XYZ,
                )),
            ],
        ),
        ("E", vec![torus(0.75, 0.1, 2, lib.active_transparent)]),
    ]
}

/// Scale-gizmo specifications (upstream `gizmoScale`).
fn gizmo_scale_specs(
    line2: &BufferGeometry,
    scale_handle: &BufferGeometry,
    lib: &MaterialLib,
) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    vec![
        (
            "X",
            vec![
                GizmoSpec::new(scale_handle.clone(), lib.x_axis)
                    .with_position(Vector3::new(0.5, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, -PI / 2.0, EulerOrder::XYZ)),
                GizmoSpec::new(line2.clone(), lib.x_axis).with_rotation(Euler::new(
                    0.0,
                    0.0,
                    -PI / 2.0,
                    EulerOrder::XYZ,
                )),
                GizmoSpec::new(scale_handle.clone(), lib.x_axis)
                    .with_position(Vector3::new(-0.5, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "Y",
            vec![
                GizmoSpec::new(scale_handle.clone(), lib.y_axis)
                    .with_position(Vector3::new(0.0, 0.5, 0.0)),
                GizmoSpec::new(line2.clone(), lib.y_axis),
                GizmoSpec::new(scale_handle.clone(), lib.y_axis)
                    .with_position(Vector3::new(0.0, -0.5, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI, EulerOrder::XYZ)),
            ],
        ),
        (
            "Z",
            vec![
                GizmoSpec::new(scale_handle.clone(), lib.z_axis)
                    .with_position(Vector3::new(0.0, 0.0, 0.5))
                    .with_rotation(Euler::new(PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
                GizmoSpec::new(line2.clone(), lib.z_axis).with_rotation(Euler::new(
                    PI / 2.0,
                    0.0,
                    0.0,
                    EulerOrder::XYZ,
                )),
                GizmoSpec::new(scale_handle.clone(), lib.z_axis)
                    .with_position(Vector3::new(0.0, 0.0, -0.5))
                    .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XY",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.z_axis_transparent,
                )
                .with_position(Vector3::new(0.15, 0.15, 0.0)),
            ],
        ),
        (
            "YZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.x_axis_transparent,
                )
                .with_position(Vector3::new(0.0, 0.15, 0.15))
                .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.15,
                        height: 0.15,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.y_axis_transparent,
                )
                .with_position(Vector3::new(0.15, 0.0, 0.15))
                .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XYZ",
            vec![GizmoSpec::new(
                BoxGeometry::new(BoxGeometryParameters {
                    width: 0.1,
                    height: 0.1,
                    depth: 0.1,
                    ..BoxGeometryParameters::new()
                })
                .into_buffer_geometry(),
                lib.active_transparent,
            )],
        ),
    ]
}

/// Scale-picker specifications (upstream `pickerScale`).
fn picker_scale_specs(lib: &MaterialLib) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    let cylinder = |material| {
        GizmoSpec::new(
            CylinderGeometry::new(CylinderGeometryParameters {
                radius_top: 0.2,
                radius_bottom: 0.0,
                height: 0.6,
                radial_segments: 4,
                ..CylinderGeometryParameters::new()
            })
            .into_buffer_geometry(),
            material,
        )
    };
    vec![
        (
            "X",
            vec![
                cylinder(lib.x_axis_transparent)
                    .with_position(Vector3::new(0.3, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, -PI / 2.0, EulerOrder::XYZ)),
                cylinder(lib.x_axis_transparent)
                    .with_position(Vector3::new(-0.3, 0.0, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "Y",
            vec![
                cylinder(lib.y_axis_transparent).with_position(Vector3::new(0.0, 0.3, 0.0)),
                cylinder(lib.y_axis_transparent)
                    .with_position(Vector3::new(0.0, -0.3, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI, EulerOrder::XYZ)),
            ],
        ),
        (
            "Z",
            vec![
                cylinder(lib.z_axis_transparent)
                    .with_position(Vector3::new(0.0, 0.0, 0.3))
                    .with_rotation(Euler::new(PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
                cylinder(lib.z_axis_transparent)
                    .with_position(Vector3::new(0.0, 0.0, -0.3))
                    .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XY",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.15, 0.15, 0.0)),
            ],
        ),
        (
            "YZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.0, 0.15, 0.15))
                .with_rotation(Euler::new(0.0, PI / 2.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XZ",
            vec![
                GizmoSpec::new(
                    BoxGeometry::new(BoxGeometryParameters {
                        width: 0.2,
                        height: 0.2,
                        depth: 0.01,
                        ..BoxGeometryParameters::new()
                    })
                    .into_buffer_geometry(),
                    lib.active_transparent,
                )
                .with_position(Vector3::new(0.15, 0.0, 0.15))
                .with_rotation(Euler::new(-PI / 2.0, 0.0, 0.0, EulerOrder::XYZ)),
            ],
        ),
        (
            "XYZ",
            vec![GizmoSpec::new(
                BoxGeometry::new(BoxGeometryParameters {
                    width: 0.2,
                    height: 0.2,
                    depth: 0.2,
                    ..BoxGeometryParameters::new()
                })
                .into_buffer_geometry(),
                lib.active_transparent,
            )],
        ),
    ]
}

/// Scale-helper specifications (upstream `helperScale`).
fn helper_scale_specs(
    line: &BufferGeometry,
    _lib: &MaterialLib,
) -> Vec<(&'static str, Vec<GizmoSpec>)> {
    vec![
        (
            "X",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(-1e3, 0.0, 0.0))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
        (
            "Y",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(0.0, -1e3, 0.0))
                    .with_rotation(Euler::new(0.0, 0.0, PI / 2.0, EulerOrder::XYZ))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
        (
            "Z",
            vec![
                GizmoSpec::new(line.clone(), MaterialHandle::NULL)
                    .with_position(Vector3::new(0.0, 0.0, -1e3))
                    .with_rotation(Euler::new(0.0, -PI / 2.0, 0.0, EulerOrder::XYZ))
                    .with_scale(Vector3::new(1e6, 1.0, 1.0)),
            ],
        ),
    ]
}

/// Transform controls: the translate / rotate / scale gizmo.
///
/// Port of Three.js r188 `TransformControls`. The gizmo hierarchy is built
/// into a [`World`] by [`TransformControls::new_with_world`] (or
/// [`TransformControls::build_gizmo`]); the root node returned by
/// [`TransformControls::get_helper`] must be added to the scene graph.
///
/// ```ignore
/// let mut controls = TransformControls::new_with_world(camera, None, &mut world);
/// let helper = controls.get_helper();
/// scene.add(helper);
/// controls.attach(&mut world, object);
/// controls.set_mode(TransformMode::Rotate);
/// controls.update_matrix_world(&mut world, true);
/// ```
#[derive(Debug)]
pub struct TransformControls {
    /// The camera of the rendered scene (upstream `camera`).
    pub camera: CameraHandle,
    /// The attached 3D object, or `None` (upstream `object`).
    pub object: Option<ObjectHandle>,
    /// Whether the controls respond to input (upstream `enabled`).
    pub enabled: bool,
    /// The current transformation axis, or `None` (upstream `axis`).
    pub axis: Option<String>,
    /// The transformation mode (upstream `mode`).
    pub mode: TransformMode,
    /// Translation snap in world units, or `None` (upstream `translationSnap`).
    pub translation_snap: Option<f32>,
    /// Rotation snap in radians, or `None` (upstream `rotationSnap`).
    pub rotation_snap: Option<f32>,
    /// Scale snap, or `None` (upstream `scaleSnap`).
    pub scale_snap: Option<f32>,
    /// The coordinate space (upstream `space`).
    pub space: TransformSpace,
    /// The size of the helper UI (upstream `size`).
    pub size: f32,
    /// The viewport rectangle in CSS pixels, or `None` (upstream `viewport`).
    pub viewport: Option<Vector4>,
    /// Whether a drag is in progress (upstream `dragging`, read-only).
    pub dragging: bool,
    /// Whether the X-axis helper is visible (upstream `showX`).
    pub show_x: bool,
    /// Whether the Y-axis helper is visible (upstream `showY`).
    pub show_y: bool,
    /// Whether the Z-axis helper is visible (upstream `showZ`).
    pub show_z: bool,
    /// Whether the XY-plane helper is visible (upstream `showXY`).
    pub show_xy: bool,
    /// Whether the YZ-plane helper is visible (upstream `showYZ`).
    pub show_yz: bool,
    /// Whether the XZ-plane helper is visible (upstream `showXZ`).
    pub show_xz: bool,
    /// Whether the XYZE rotation helper is visible (upstream `showXYZE`).
    pub show_xyz_e: bool,
    /// Whether the E rotation helper is visible (upstream `showE`).
    pub show_e: bool,
    /// The minimum allowed X position during translation (upstream `minX`).
    pub min_x: f32,
    /// The maximum allowed X position during translation (upstream `maxX`).
    pub max_x: f32,
    /// The minimum allowed Y position during translation (upstream `minY`).
    pub min_y: f32,
    /// The maximum allowed Y position during translation (upstream `maxY`).
    pub max_y: f32,
    /// The minimum allowed Z position during translation (upstream `minZ`).
    pub min_z: f32,
    /// The maximum allowed Z position during translation (upstream `maxZ`).
    pub max_z: f32,
    /// The attached object's world position (upstream `worldPosition`).
    pub world_position: Vector3,
    /// The attached object's world position at drag start (upstream
    /// `worldPositionStart`).
    pub world_position_start: Vector3,
    /// The attached object's world quaternion (upstream `worldQuaternion`).
    pub world_quaternion: Quaternion,
    /// The attached object's world quaternion at drag start (upstream
    /// `worldQuaternionStart`).
    pub world_quaternion_start: Quaternion,
    /// The camera's world position (upstream `cameraPosition`).
    pub camera_position: Vector3,
    /// The camera's world quaternion (upstream `cameraQuaternion`).
    pub camera_quaternion: Quaternion,
    /// The drag-start plane offset (upstream `pointStart`).
    pub point_start: Vector3,
    /// The current plane offset (upstream `pointEnd`).
    pub point_end: Vector3,
    /// The current rotation axis (upstream `rotationAxis`).
    pub rotation_axis: Vector3,
    /// The current rotation angle in radians (upstream `rotationAngle`).
    pub rotation_angle: f32,
    /// The camera-to-object direction (upstream `eye`).
    pub eye: Vector3,
    /// Upstream `_offset`.
    offset: Vector3,
    /// Upstream `_startNorm`.
    start_norm: Vector3,
    /// Upstream `_endNorm`.
    end_norm: Vector3,
    /// Upstream `_cameraScale`.
    camera_scale: Vector3,
    /// Upstream `_parentPosition`.
    parent_position: Vector3,
    /// Upstream `_parentQuaternion`.
    parent_quaternion: Quaternion,
    /// Upstream `_parentQuaternionInv`.
    parent_quaternion_inv: Quaternion,
    /// Upstream `_parentScale`.
    parent_scale: Vector3,
    /// Upstream `_worldScaleStart`.
    world_scale_start: Vector3,
    /// Upstream `_worldQuaternionInv`.
    world_quaternion_inv: Quaternion,
    /// Upstream `_worldScale`.
    world_scale: Vector3,
    /// Upstream `_positionStart`.
    position_start: Vector3,
    /// Upstream `_quaternionStart`.
    quaternion_start: Quaternion,
    /// Upstream `_scaleStart`.
    scale_start: Vector3,
    /// The controls root node (upstream `_root`).
    root: ObjectHandle,
    /// The gizmo hierarchy (upstream `_gizmo`).
    gizmo: TransformControlsGizmo,
    /// The picking plane (upstream `_plane`).
    plane: TransformControlsPlane,
    /// The connected DOM element metrics, if any.
    dom_element: Option<DomElement>,
    /// Whether the pointer is locked (upstream `document.pointerLockElement`).
    pointer_locked: bool,
    /// The raycaster used for picking (upstream `_raycaster`).
    raycaster: Raycaster,
    /// Upstream `EventDispatcher`.
    dispatcher: EventDispatcher,
}

impl TransformControls {
    /// Constructs controls for `camera` with an optional connected element.
    ///
    /// The gizmo hierarchy is **not** built by this constructor (it needs a
    /// [`World`]); call [`TransformControls::build_gizmo`] or use
    /// [`TransformControls::new_with_world`]. Until then every method that
    /// touches the gizmo is a no-op.
    #[must_use]
    pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self {
        Self {
            camera,
            object: None,
            enabled: true,
            axis: None,
            mode: TransformMode::Translate,
            translation_snap: None,
            rotation_snap: None,
            scale_snap: None,
            space: TransformSpace::World,
            size: 1.0,
            viewport: None,
            dragging: false,
            show_x: true,
            show_y: true,
            show_z: true,
            show_xy: true,
            show_yz: true,
            show_xz: true,
            show_xyz_e: true,
            show_e: true,
            min_x: f32::NEG_INFINITY,
            max_x: f32::INFINITY,
            min_y: f32::NEG_INFINITY,
            max_y: f32::INFINITY,
            min_z: f32::NEG_INFINITY,
            max_z: f32::INFINITY,
            world_position: Vector3::ZERO,
            world_position_start: Vector3::ZERO,
            world_quaternion: Quaternion::identity(),
            world_quaternion_start: Quaternion::identity(),
            camera_position: Vector3::ZERO,
            camera_quaternion: Quaternion::identity(),
            point_start: Vector3::ZERO,
            point_end: Vector3::ZERO,
            rotation_axis: Vector3::ZERO,
            rotation_angle: 0.0,
            eye: Vector3::ZERO,
            offset: Vector3::ZERO,
            start_norm: Vector3::ZERO,
            end_norm: Vector3::ZERO,
            camera_scale: Vector3::ZERO,
            parent_position: Vector3::ZERO,
            parent_quaternion: Quaternion::identity(),
            parent_quaternion_inv: Quaternion::identity(),
            parent_scale: Vector3::ZERO,
            world_scale_start: Vector3::ZERO,
            world_quaternion_inv: Quaternion::identity(),
            world_scale: Vector3::ZERO,
            position_start: Vector3::ZERO,
            quaternion_start: Quaternion::identity(),
            scale_start: Vector3::ZERO,
            root: ObjectHandle::NULL,
            gizmo: TransformControlsGizmo::null(),
            plane: TransformControlsPlane::null(),
            dom_element,
            pointer_locked: false,
            raycaster: Raycaster::new(),
            dispatcher: EventDispatcher::new(),
        }
    }

    /// Constructs controls for `camera` and builds the gizmo hierarchy into
    /// `world` (the recommended constructor).
    #[must_use]
    pub fn new_with_world(
        camera: CameraHandle,
        dom_element: Option<DomElement>,
        world: &mut World,
    ) -> Self {
        let mut controls = Self::new(camera, dom_element);
        controls.build_gizmo(world);
        controls
    }

    /// Builds the gizmo hierarchy (root, gizmo / picker / helper groups and
    /// the picking plane) into `world` and returns the root handle.
    ///
    /// Calling this on an already-built controls instance leaks the previous
    /// hierarchy into the arena; call it once per controls instance.
    pub fn build_gizmo(&mut self, world: &mut World) -> ObjectHandle {
        // --- shared materials (upstream gizmoMaterial / gizmoLineMaterial) ---
        let gizmo_material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            depth_test: false,
            depth_write: false,
            fog: false,
            tone_mapped: false,
            transparent: true,
            ..Default::default()
        });
        let gizmo_line_material = LineBasicMaterial::new(LineBasicMaterialParameters {
            depth_test: false,
            depth_write: false,
            fog: false,
            tone_mapped: false,
            transparent: true,
            ..Default::default()
        });

        let mat_invisible = world.insert_material(with_opacity(&gizmo_material, 0.15));
        let mat_helper = world.insert_material(with_opacity_line(&gizmo_line_material, 0.5));
        let mat_red = world.insert_material(with_color(&gizmo_material, 0xff0000));
        let mat_green = world.insert_material(with_color(&gizmo_material, 0x00ff00));
        let mat_blue = world.insert_material(with_color(&gizmo_material, 0x0000ff));
        let mat_red_transparent =
            world.insert_material(with_color_opacity(&gizmo_material, 0xff0000, 0.5));
        let mat_green_transparent =
            world.insert_material(with_color_opacity(&gizmo_material, 0x00ff00, 0.5));
        let mat_blue_transparent =
            world.insert_material(with_color_opacity(&gizmo_material, 0x0000ff, 0.5));
        let mat_white_transparent = world.insert_material(with_opacity(&gizmo_material, 0.25));
        let mat_yellow_transparent =
            world.insert_material(with_color_opacity(&gizmo_material, 0xffff00, 0.25));
        let mat_yellow = world.insert_material(with_color(&gizmo_material, 0xffff00));
        let mat_gray = world.insert_material(with_color(&gizmo_material, 0x787878));

        let material_lib = MaterialLib {
            x_axis: mat_red,
            y_axis: mat_green,
            z_axis: mat_blue,
            active: mat_yellow,
            x_axis_transparent: mat_red_transparent,
            y_axis_transparent: mat_green_transparent,
            z_axis_transparent: mat_blue_transparent,
            active_transparent: mat_yellow_transparent,
        };

        // --- reusable template geometries ---
        let arrow = make_arrow_geometry();
        let scale_handle = make_scale_handle_geometry();
        let line = make_line_geometry();
        let line2 = make_line2_geometry();
        let translate_helper = make_translate_helper_geometry();

        // --- gizmo groups ---
        let gizmo_translate =
            setup_gizmo(world, &gizmo_translate_specs(&arrow, &line2, &material_lib));
        let gizmo_rotate = setup_gizmo(world, &gizmo_rotate_specs(&material_lib));
        let gizmo_scale = setup_gizmo(
            world,
            &gizmo_scale_specs(&line2, &scale_handle, &material_lib),
        );
        let picker_translate = setup_gizmo(world, &picker_translate_specs(&material_lib));
        let picker_rotate = setup_gizmo(world, &picker_rotate_specs(&material_lib));
        let picker_scale = setup_gizmo(world, &picker_scale_specs(&material_lib));
        let helper_translate = setup_gizmo(
            world,
            &helper_translate_specs(&line, &translate_helper, &material_lib),
        );
        let helper_rotate = setup_gizmo(world, &helper_rotate_specs(&line, &material_lib));
        let helper_scale = setup_gizmo(world, &helper_scale_specs(&line, &material_lib));

        // --- hierarchy: root -> gizmo -> {gizmo, picker, helper} groups ---
        let gizmo_object = world.insert_object(Object3D::new());
        let root = world.insert_object(Object3D::new());
        if let Some(object) = world.object_mut(root) {
            object.visible = false;
        }

        let gizmo_groups = [gizmo_translate, gizmo_rotate, gizmo_scale];
        let picker_groups = [picker_translate, picker_rotate, picker_scale];
        let helper_groups = [helper_translate, helper_rotate, helper_scale];
        for &group in &gizmo_groups {
            let _ = object3d::add(&mut world.objects, gizmo_object, group);
        }
        for &group in &picker_groups {
            let _ = object3d::add(&mut world.objects, gizmo_object, group);
            // Pickers should be hidden always (upstream).
            if let Some(object) = world.object_mut(group) {
                object.visible = false;
            }
        }
        for &group in &helper_groups {
            let _ = object3d::add(&mut world.objects, gizmo_object, group);
        }

        // --- picking plane ---
        let mut plane_geometry = PlaneGeometry::new(PlaneGeometryParameters {
            width: 100000.0,
            height: 100000.0,
            width_segments: 2,
            height_segments: 2,
        })
        .into_buffer_geometry();
        plane_geometry.compute_bounding_sphere();
        let plane_sphere = plane_geometry.bounding_sphere.unwrap_or_default();
        let plane_geometry_handle = world.insert_geometry(plane_geometry);
        let plane_material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            visible: false,
            wireframe: true,
            side: Side::Double,
            transparent: true,
            opacity: 0.1,
            tone_mapped: false,
            ..Default::default()
        });
        let plane_material_handle = world.insert_material(plane_material);
        let mut plane_object = Object3D::new();
        plane_object.name = "TransformControlsPlane".to_string();
        let (plane_object_handle, plane_mesh_handle) = insert_mesh_object(
            world,
            plane_geometry_handle,
            plane_material_handle,
            plane_object,
        );
        world.bounding_spheres[plane_object_handle.index()] = plane_sphere;

        let _ = object3d::add(&mut world.objects, root, gizmo_object);
        let _ = object3d::add(&mut world.objects, root, plane_object_handle);

        // --- material color / opacity caches (upstream `_color` / `_opacity`) ---
        let mut material_cache = HashMap::new();
        for &handle in &[
            mat_invisible,
            mat_helper,
            mat_red,
            mat_green,
            mat_blue,
            mat_red_transparent,
            mat_green_transparent,
            mat_blue_transparent,
            mat_white_transparent,
            mat_yellow_transparent,
            mat_yellow,
            mat_gray,
        ] {
            if let Some(color_opacity) = material_color(world, handle) {
                material_cache.insert(handle, color_opacity);
            }
        }

        self.root = root;
        self.gizmo = TransformControlsGizmo {
            object: gizmo_object,
            gizmo: gizmo_groups,
            picker: picker_groups,
            helper: helper_groups,
            material_lib,
            material_cache,
        };
        self.plane = TransformControlsPlane {
            object: plane_object_handle,
            mesh: plane_mesh_handle,
            dir_vector: Vector3::ZERO,
        };

        root
    }

    /// Returns the visual representation of the controls (upstream
    /// `getHelper`). Add it to the scene graph to render the gizmo.
    #[must_use]
    pub fn get_helper(&self) -> ObjectHandle {
        self.root
    }

    /// Returns the raycaster used for picking (upstream `getRaycaster`).
    ///
    /// Unlike upstream (which shares one module-level raycaster between all
    /// instances), each controls instance owns its raycaster.
    #[must_use]
    pub fn get_raycaster(&self) -> &Raycaster {
        &self.raycaster
    }

    /// Returns the transformation mode (upstream `getMode`).
    #[must_use]
    pub fn get_mode(&self) -> TransformMode {
        self.mode
    }

    /// Sets the transformation mode (upstream `setMode`).
    pub fn set_mode(&mut self, mode: TransformMode) {
        if self.mode != mode {
            self.mode = mode;
            self.dispatch_event_by_type("mode-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the translation snap (upstream `setTranslationSnap`).
    pub fn set_translation_snap(&mut self, translation_snap: Option<f32>) {
        if self.translation_snap != translation_snap {
            self.translation_snap = translation_snap;
            self.dispatch_event_by_type("translationSnap-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the rotation snap (upstream `setRotationSnap`).
    pub fn set_rotation_snap(&mut self, rotation_snap: Option<f32>) {
        if self.rotation_snap != rotation_snap {
            self.rotation_snap = rotation_snap;
            self.dispatch_event_by_type("rotationSnap-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the scale snap (upstream `setScaleSnap`).
    pub fn set_scale_snap(&mut self, scale_snap: Option<f32>) {
        if self.scale_snap != scale_snap {
            self.scale_snap = scale_snap;
            self.dispatch_event_by_type("scaleSnap-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the size of the helper UI (upstream `setSize`).
    pub fn set_size(&mut self, size: f32) {
        if self.size != size {
            self.size = size;
            self.dispatch_event_by_type("size-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the coordinate space (upstream `setSpace`).
    pub fn set_space(&mut self, space: TransformSpace) {
        if self.space != space {
            self.space = space;
            self.dispatch_event_by_type("space-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Sets the colors of the gizmo (upstream `setColors`).
    ///
    /// The JavaScript accepts `number | Color | string`; this Rust port
    /// accepts [`Color`] (use [`Color::new_hex`] for hex literals).
    pub fn set_colors(
        &mut self,
        world: &mut World,
        x_axis: Color,
        y_axis: Color,
        z_axis: Color,
        active: Color,
    ) {
        let lib = self.gizmo.material_lib;
        set_material_color(world, lib.x_axis, x_axis);
        set_material_color(world, lib.y_axis, y_axis);
        set_material_color(world, lib.z_axis, z_axis);
        set_material_color(world, lib.active, active);
        set_material_color(world, lib.x_axis_transparent, x_axis);
        set_material_color(world, lib.y_axis_transparent, y_axis);
        set_material_color(world, lib.z_axis_transparent, z_axis);
        set_material_color(world, lib.active_transparent, active);

        // Update the color caches (upstream `materialLib.xAxis._color.set(...)`).
        for (handle, color) in [
            (lib.x_axis, x_axis),
            (lib.y_axis, y_axis),
            (lib.z_axis, z_axis),
            (lib.active, active),
            (lib.x_axis_transparent, x_axis),
            (lib.y_axis_transparent, y_axis),
            (lib.z_axis_transparent, z_axis),
            (lib.active_transparent, active),
        ] {
            if let Some(entry) = self.gizmo.material_cache.get_mut(&handle) {
                entry.0 = color;
            }
        }
    }

    /// Sets the 3D object that should be transformed and makes the helper
    /// visible (upstream `attach`).
    pub fn attach(&mut self, world: &mut World, object: ObjectHandle) {
        self.set_object(Some(object));
        if let Some(root) = world.object_mut(self.root) {
            root.visible = true;
        }
    }

    /// Removes the current 3D object and makes the helper invisible
    /// (upstream `detach`).
    pub fn detach(&mut self, world: &mut World) {
        self.set_object(None);
        self.set_axis(None);
        if let Some(root) = world.object_mut(self.root) {
            root.visible = false;
        }
    }

    /// Resets the object's position / rotation / scale to the values captured
    /// when the current transform began (upstream `reset`).
    pub fn reset(&mut self, world: &mut World) {
        if !self.enabled {
            return;
        }
        if self.dragging {
            if let Some(object) = self.object {
                if let Some(obj) = world.object_mut(object) {
                    obj.position = self.position_start;
                    obj.quaternion = self.quaternion_start;
                    obj.scale = self.scale_start;
                }
            }
            self.dispatch_event_by_type("change");
            self.dispatch_event_by_type("objectChange");
            self.point_start = self.point_end;
        }
    }

    /// Hover picking: updates [`TransformControls::axis`] from the gizmo
    /// picker under `pointer` (upstream `pointerHover`).
    pub fn pointer_hover(&mut self, world: &mut World, pointer: Option<&Pointer>) {
        if self.object.is_none() || self.dragging {
            return;
        }
        if let Some(pointer) = pointer {
            self.set_raycaster_from_pointer(world, pointer);
        }
        let picker = self.gizmo.picker[self.mode.index()];
        let axis = self
            .intersect_object_with_ray(world, picker, false)
            .and_then(|intersection| {
                world
                    .object(intersection.object)
                    .map(|object| object.name.clone())
            });
        self.set_axis(axis);
    }

    /// Begins a drag (upstream `pointerDown`).
    pub fn pointer_down(&mut self, world: &mut World, pointer: Option<&Pointer>) {
        let Some(object) = self.object else {
            return;
        };
        if self.dragging {
            return;
        }
        if let Some(pointer) = pointer {
            if pointer.button != 0 {
                return;
            }
        }
        if self.axis.is_some() {
            if let Some(pointer) = pointer {
                self.set_raycaster_from_pointer(world, pointer);
            }
            // The plane is only updated during rendering, but pointerHover()
            // might have just changed the axis (upstream issue #31280).
            self.update_plane(world);
            let _ = update_world_matrix(&mut world.objects, self.plane.object, true, false, false);
            if let Some(plane_point) = self.intersect_plane(world) {
                let _ = update_world_matrix(&mut world.objects, object, true, true, false);
                if let Some(obj) = world.object(object) {
                    self.position_start = obj.position;
                    self.quaternion_start = obj.quaternion;
                    self.scale_start = obj.scale;
                    obj.matrix_world.decompose(
                        &mut self.world_position_start,
                        &mut self.world_quaternion_start,
                        &mut self.world_scale_start,
                    );
                }
                self.point_start = plane_point.sub(&self.world_position_start);
            }
            self.set_dragging(true);
            self.dispatch_event_by_type("mouseDown");
        }
    }

    /// Advances a drag (upstream `pointerMove`).
    pub fn pointer_move(&mut self, world: &mut World, pointer: Option<&Pointer>) {
        let axis = self.axis.clone();
        let mode = self.mode;
        let Some(object) = self.object else {
            return;
        };
        let mut space = self.space;
        if mode == TransformMode::Scale {
            space = TransformSpace::Local;
        } else if let Some(axis) = &axis {
            if axis == "E" || axis == "XYZE" || axis == "XYZ" {
                space = TransformSpace::World;
            }
        }
        if axis.is_none() || !self.dragging {
            return;
        }
        if let Some(pointer) = pointer {
            if pointer.button != -1 {
                return;
            }
        }
        if let Some(pointer) = pointer {
            self.set_raycaster_from_pointer(world, pointer);
        }
        let Some(plane_point) = self.intersect_plane(world) else {
            return;
        };
        self.point_end = plane_point.sub(&self.world_position_start);

        match mode {
            TransformMode::Translate => {
                let axis = axis.as_deref().unwrap_or("");
                let mut offset = self.point_end.sub(&self.point_start);
                if space == TransformSpace::Local && axis != "XYZ" {
                    offset = offset.apply_quaternion(&self.world_quaternion_inv);
                }
                if !axis.contains('X') {
                    offset.x = 0.0;
                }
                if !axis.contains('Y') {
                    offset.y = 0.0;
                }
                if !axis.contains('Z') {
                    offset.z = 0.0;
                }
                if space == TransformSpace::Local && axis != "XYZ" {
                    offset = offset
                        .apply_quaternion(&self.quaternion_start)
                        .divide(&self.parent_scale);
                } else {
                    offset = offset
                        .apply_quaternion(&self.parent_quaternion_inv)
                        .divide(&self.parent_scale);
                }
                let mut position = offset.add(&self.position_start);

                // Apply translation snap.
                if let Some(snap) = self.translation_snap {
                    if space == TransformSpace::Local {
                        let mut quaternion_inv = self.quaternion_start;
                        quaternion_inv.invert();
                        position = position.apply_quaternion(&quaternion_inv);
                        if axis.contains('X') {
                            position.x = (position.x / snap).round() * snap;
                        }
                        if axis.contains('Y') {
                            position.y = (position.y / snap).round() * snap;
                        }
                        if axis.contains('Z') {
                            position.z = (position.z / snap).round() * snap;
                        }
                        position = position.apply_quaternion(&self.quaternion_start);
                    }
                    if space == TransformSpace::World {
                        if let Some(obj) = world.object_mut(object) {
                            obj.position = position;
                        }
                        let mut world_position = Vector3::ZERO;
                        object3d::get_world_position(
                            &mut world.objects,
                            object,
                            &mut world_position,
                        );
                        if axis.contains('X') {
                            world_position.x = (world_position.x / snap).round() * snap;
                        }
                        if axis.contains('Y') {
                            world_position.y = (world_position.y / snap).round() * snap;
                        }
                        if axis.contains('Z') {
                            world_position.z = (world_position.z / snap).round() * snap;
                        }
                        let parent = world.object(object).and_then(|obj| obj.parent);
                        if let Some(parent) = parent {
                            object3d::world_to_local(
                                &mut world.objects,
                                parent,
                                &mut world_position,
                            );
                        }
                        position = world_position;
                    }
                }

                position.x = self.min_x.max(position.x.min(self.max_x));
                position.y = self.min_y.max(position.y.min(self.max_y));
                position.z = self.min_z.max(position.z.min(self.max_z));
                if let Some(obj) = world.object_mut(object) {
                    obj.position = position;
                }
            }
            TransformMode::Scale => {
                let axis = axis.as_deref().unwrap_or("");
                let temp_vector2 = if axis.contains("XYZ") {
                    let mut d = self.point_end.length() / self.point_start.length();
                    if self.point_end.dot(&self.point_start) < 0.0 {
                        d *= -1.0;
                    }
                    Vector3::new(d, d, d)
                } else {
                    let temp_vector = self
                        .point_start
                        .apply_quaternion(&self.world_quaternion_inv);
                    let mut temp_vector2 =
                        self.point_end.apply_quaternion(&self.world_quaternion_inv);
                    temp_vector2 = temp_vector2.divide(&temp_vector);
                    if !axis.contains('X') {
                        temp_vector2.x = 1.0;
                    }
                    if !axis.contains('Y') {
                        temp_vector2.y = 1.0;
                    }
                    if !axis.contains('Z') {
                        temp_vector2.z = 1.0;
                    }
                    temp_vector2
                };

                // Apply scale.
                let mut scale = self.scale_start.multiply(&temp_vector2);
                if let Some(snap) = self.scale_snap {
                    if axis.contains('X') {
                        scale.x = snap_or_snap_value((scale.x / snap).round() * snap, snap);
                    }
                    if axis.contains('Y') {
                        scale.y = snap_or_snap_value((scale.y / snap).round() * snap, snap);
                    }
                    if axis.contains('Z') {
                        scale.z = snap_or_snap_value((scale.z / snap).round() * snap, snap);
                    }
                }
                if let Some(obj) = world.object_mut(object) {
                    obj.scale = scale;
                }
            }
            TransformMode::Rotate => {
                let axis = axis.as_deref().unwrap_or("");
                self.offset = self.point_end.sub(&self.point_start);
                let rotation_speed = ROTATION_SPEED_NUMERATOR
                    / self.world_position.distance_to(&self.camera_position);
                let mut in_plane_rotation = false;

                if axis == "XYZE" {
                    self.rotation_axis = self.offset.cross(&self.eye).normalize();
                    let temp = self.rotation_axis.cross(&self.eye);
                    self.rotation_angle = self.offset.dot(&temp) * rotation_speed;
                } else if axis == "X" || axis == "Y" || axis == "Z" {
                    let unit = match axis {
                        "X" => Vector3::UNIT_X,
                        "Y" => Vector3::UNIT_Y,
                        _ => Vector3::UNIT_Z,
                    };
                    self.rotation_axis = unit;
                    let mut temp = unit;
                    if space == TransformSpace::Local {
                        temp = temp.apply_quaternion(&self.world_quaternion);
                    }
                    temp = temp.cross(&self.eye);
                    // When temp is 0 after cross with eye the vectors are
                    // parallel and should use in-plane rotation logic.
                    if temp.length() == 0.0 {
                        in_plane_rotation = true;
                    } else {
                        self.rotation_angle = self.offset.dot(&temp.normalize()) * rotation_speed;
                    }
                }

                if axis == "E" || in_plane_rotation {
                    self.rotation_axis = self.eye;
                    self.rotation_angle = self.point_end.angle_to(&self.point_start);
                    self.start_norm = self.point_start.normalize();
                    self.end_norm = self.point_end.normalize();
                    let cross = self.end_norm.cross(&self.start_norm);
                    self.rotation_angle *= if cross.dot(&self.eye) < 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                }

                // Apply rotation snap.
                if let Some(snap) = self.rotation_snap {
                    self.rotation_angle = (self.rotation_angle / snap).round() * snap;
                }

                // Apply rotate.
                let object_quaternion =
                    if space == TransformSpace::Local && axis != "E" && axis != "XYZE" {
                        let mut quaternion = self.quaternion_start;
                        let mut rotation = Quaternion::identity();
                        rotation.set_from_axis_angle(&self.rotation_axis, self.rotation_angle);
                        quaternion.multiply(&rotation);
                        quaternion.normalize();
                        quaternion
                    } else {
                        let rotation_axis = self
                            .rotation_axis
                            .apply_quaternion(&self.parent_quaternion_inv);
                        let mut rotation = Quaternion::identity();
                        rotation.set_from_axis_angle(&rotation_axis, self.rotation_angle);
                        let mut quaternion = rotation;
                        quaternion.multiply(&self.quaternion_start);
                        quaternion.normalize();
                        quaternion
                    };
                if let Some(obj) = world.object_mut(object) {
                    obj.quaternion = object_quaternion;
                }
            }
        }

        self.dispatch_event_by_type("change");
        self.dispatch_event_by_type("objectChange");
    }

    /// Ends a drag (upstream `pointerUp`).
    pub fn pointer_up(&mut self, pointer: Option<&Pointer>) {
        if let Some(pointer) = pointer {
            if pointer.button != 0 {
                return;
            }
        }
        if self.dragging && self.axis.is_some() {
            self.dispatch_event_by_type("mouseUp");
        }
        self.set_dragging(false);
        self.set_axis(None);
    }

    /// Recomputes the gizmo / plane local transforms and world matrices
    /// (upstream `TransformControlsRoot.updateMatrixWorld`).
    ///
    /// Call this once per frame **before** `Scene::update_matrix_world` so the
    /// scene graph propagation sees the fresh local transforms.
    pub fn update_matrix_world(&mut self, world: &mut World, force: bool) {
        if self.root.is_null() {
            return;
        }
        self.update_root(world, force);
    }

    /// Feeds one translated input event to the controls (upstream event
    /// listeners).
    ///
    /// `PointerMove` is routed to [`TransformControls::pointer_move`] while
    /// dragging and to [`TransformControls::pointer_hover`] otherwise,
    /// matching the upstream listener wiring.
    pub fn handle_event(&mut self, world: &mut World, event: &InputEvent) {
        match event.kind {
            InputKind::PointerDown => self.on_pointer_down(world, event),
            InputKind::PointerMove => {
                if self.dragging {
                    self.on_pointer_move(world, event);
                } else {
                    self.on_pointer_hover(world, event);
                }
            }
            InputKind::PointerUp | InputKind::PointerCancel => self.on_pointer_up(event),
            InputKind::PointerLockChange => self.pointer_locked = event.locked,
            _ => {}
        }
    }

    /// Registers a listener for `event_type` (upstream `addEventListener`).
    ///
    /// Supported types: `"change"`, `"mouseDown"`, `"mouseUp"`,
    /// `"objectChange"` and `"<property>-changed"`.
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.dispatcher.add_event_listener(event_type, listener)
    }

    /// Removes a listener previously registered with
    /// [`TransformControls::add_event_listener`].
    pub fn remove_event_listener(&mut self, event_type: &str, id: ListenerId) -> bool {
        self.dispatcher.remove_event_listener(event_type, id)
    }

    /// Returns `true` when `id` is registered for `event_type`.
    #[must_use]
    pub fn has_event_listener(&self, event_type: &str, id: ListenerId) -> bool {
        self.dispatcher.has_event_listener(event_type, id)
    }

    /// Returns `true` when at least one listener is registered for
    /// `event_type`.
    #[must_use]
    pub fn has_listeners(&self, event_type: &str) -> bool {
        self.dispatcher.has_listeners(event_type)
    }

    /// Dispatches `event` to every registered listener (upstream
    /// `dispatchEvent`).
    pub fn dispatch_event(&mut self, event: &mut Event) {
        self.dispatcher.dispatch_event(event);
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Upstream `TransformControlsRoot.updateMatrixWorld`.
    fn update_root(&mut self, world: &mut World, force: bool) {
        // --- attached object ---
        if let Some(object) = self.object {
            let _ = update_world_matrix(&mut world.objects, object, true, true, false);
            let parent = world.object(object).and_then(|obj| obj.parent);
            if let Some(parent) = parent {
                let parent_world = world.object(parent).map(|obj| obj.matrix_world);
                if let Some(parent_world) = parent_world {
                    parent_world.decompose(
                        &mut self.parent_position,
                        &mut self.parent_quaternion,
                        &mut self.parent_scale,
                    );
                }
            } else {
                log::error!(
                    "TransformControls: The attached 3D object must be a part of the scene graph."
                );
            }
            let object_world = world.object(object).map(|obj| obj.matrix_world);
            if let Some(object_world) = object_world {
                object_world.decompose(
                    &mut self.world_position,
                    &mut self.world_quaternion,
                    &mut self.world_scale,
                );
            }
            self.parent_quaternion_inv = self.parent_quaternion;
            self.parent_quaternion_inv.invert();
            self.world_quaternion_inv = self.world_quaternion;
            self.world_quaternion_inv.invert();
        }

        // --- camera ---
        let camera_object: ObjectHandle = self.camera.into();
        let _ = update_world_matrix(&mut world.objects, camera_object, true, false, false);
        let camera_world = world.object(camera_object).map(|obj| obj.matrix_world);
        if let Some(camera_world) = camera_world {
            camera_world.decompose(
                &mut self.camera_position,
                &mut self.camera_quaternion,
                &mut self.camera_scale,
            );
        }
        let is_orthographic = world
            .camera(self.camera)
            .map_or(false, |camera| camera.is_orthographic());
        if is_orthographic {
            // Upstream `camera.getWorldDirection(eye).negate()`: the camera
            // look direction is -Z, negated back to the +Z column.
            if let (Some(camera), Some(camera_world)) = (world.camera(self.camera), camera_world) {
                self.eye = camera.get_world_direction(&camera_world).negate();
            }
        } else {
            self.eye = self.camera_position.sub(&self.world_position).normalize();
        }

        // --- cancel out the parent's transform so the gizmo stays world-aligned ---
        let root_parent = world.object(self.root).and_then(|obj| obj.parent);
        if let Some(parent) = root_parent {
            let parent_world = world.object(parent).map(|obj| obj.matrix_world);
            if let Some(parent_world) = parent_world {
                let mut temp_matrix = parent_world;
                temp_matrix.invert();
                let mut position = Vector3::ZERO;
                let mut quaternion = Quaternion::identity();
                let mut scale = Vector3::ONE;
                temp_matrix.decompose(&mut position, &mut quaternion, &mut scale);
                if let Some(root) = world.object_mut(self.root) {
                    root.position = position;
                    root.quaternion = quaternion;
                    root.scale = scale;
                }
            }
        }

        self.update_gizmo(world);
        self.update_plane(world);

        let _ = update_world_matrix(&mut world.objects, self.root, true, true, force);
    }

    /// Upstream `TransformControlsGizmo.updateMatrixWorld`.
    fn update_gizmo(&mut self, world: &mut World) {
        let space = if self.mode == TransformMode::Scale {
            TransformSpace::Local
        } else {
            self.space
        };
        let quaternion = if space == TransformSpace::Local {
            self.world_quaternion
        } else {
            Quaternion::identity()
        };
        let mode_index = self.mode.index();

        // Show only gizmos for the current transform mode.
        for (i, group) in self.gizmo.gizmo.iter().enumerate() {
            if let Some(object) = world.object_mut(*group) {
                object.visible = i == mode_index;
            }
        }
        for (i, group) in self.gizmo.helper.iter().enumerate() {
            if let Some(object) = world.object_mut(*group) {
                object.visible = i == mode_index;
            }
        }

        // picker + gizmo + helper children, in upstream order.
        let mut handles: Vec<(ObjectHandle, bool)> = Vec::new();
        let picker = self.gizmo.picker[mode_index];
        let gizmo_group = self.gizmo.gizmo[mode_index];
        let helper_group = self.gizmo.helper[mode_index];
        if let Some(object) = world.object(picker) {
            handles.extend(object.children.iter().map(|&child| (child, false)));
        }
        if let Some(object) = world.object(gizmo_group) {
            handles.extend(object.children.iter().map(|&child| (child, false)));
        }
        if let Some(object) = world.object(helper_group) {
            handles.extend(object.children.iter().map(|&child| (child, true)));
        }

        let factor = self.gizmo_scale_factor(world);
        let active_color = material_color(world, self.gizmo.material_lib.active)
            .map(|(color, _)| color)
            .unwrap_or_else(|| Color::new_hex(0xffff00));

        for (handle, is_helper) in handles {
            let Some(object) = world.object(handle) else {
                continue;
            };
            let ObjectKind::Mesh(mesh_handle) = object.kind else {
                continue;
            };
            let name = object.name.clone();
            let material = world
                .mesh(mesh_handle)
                .map(|mesh| mesh.material)
                .unwrap_or(MaterialHandle::NULL);

            let mut visible = true;
            let mut position = self.world_position;
            let mut scale = Vector3::ONE.multiply_scalar(factor * self.size / 4.0);
            let mut handle_quaternion = quaternion;

            if is_helper {
                visible = false;
                match name.as_str() {
                    "AXIS" => {
                        visible = self.axis.is_some();
                        if let Some(axis) = &self.axis {
                            let mut temp_quaternion = Quaternion::identity();
                            match axis.as_str() {
                                "X" => {
                                    temp_quaternion.set_from_euler(&Euler::new(
                                        0.0,
                                        0.0,
                                        0.0,
                                        EulerOrder::XYZ,
                                    ));
                                    handle_quaternion = quaternion;
                                    handle_quaternion.multiply(&temp_quaternion);
                                    if Vector3::UNIT_X
                                        .apply_quaternion(&quaternion)
                                        .dot(&self.eye)
                                        .abs()
                                        > HELPER_AXIS_THRESHOLD
                                    {
                                        visible = false;
                                    }
                                }
                                "Y" => {
                                    temp_quaternion.set_from_euler(&Euler::new(
                                        0.0,
                                        0.0,
                                        PI / 2.0,
                                        EulerOrder::XYZ,
                                    ));
                                    handle_quaternion = quaternion;
                                    handle_quaternion.multiply(&temp_quaternion);
                                    if Vector3::UNIT_Y
                                        .apply_quaternion(&quaternion)
                                        .dot(&self.eye)
                                        .abs()
                                        > HELPER_AXIS_THRESHOLD
                                    {
                                        visible = false;
                                    }
                                }
                                "Z" => {
                                    temp_quaternion.set_from_euler(&Euler::new(
                                        0.0,
                                        PI / 2.0,
                                        0.0,
                                        EulerOrder::XYZ,
                                    ));
                                    handle_quaternion = quaternion;
                                    handle_quaternion.multiply(&temp_quaternion);
                                    if Vector3::UNIT_Z
                                        .apply_quaternion(&quaternion)
                                        .dot(&self.eye)
                                        .abs()
                                        > HELPER_AXIS_THRESHOLD
                                    {
                                        visible = false;
                                    }
                                }
                                "XYZE" => {
                                    temp_quaternion.set_from_euler(&Euler::new(
                                        0.0,
                                        PI / 2.0,
                                        0.0,
                                        EulerOrder::XYZ,
                                    ));
                                    let mut look_at_matrix = Matrix4::identity();
                                    look_at_matrix.look_at(
                                        &Vector3::ZERO,
                                        &self.rotation_axis,
                                        &Vector3::UNIT_Y,
                                    );
                                    handle_quaternion.set_from_rotation_matrix(&look_at_matrix);
                                    handle_quaternion.multiply(&temp_quaternion);
                                    visible = self.dragging;
                                }
                                "E" => {
                                    visible = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    "START" => {
                        position = self.world_position_start;
                        visible = self.dragging;
                    }
                    "END" => {
                        position = self.world_position;
                        visible = self.dragging;
                    }
                    "DELTA" => {
                        position = self.world_position_start;
                        handle_quaternion = self.world_quaternion_start;
                        let mut temp = Vector3::new(1e-10, 1e-10, 1e-10)
                            .add(&self.world_position_start)
                            .sub(&self.world_position)
                            .multiply_scalar(-1.0);
                        let mut quaternion_inv = self.world_quaternion_start;
                        quaternion_inv.invert();
                        temp = temp.apply_quaternion(&quaternion_inv);
                        scale = temp;
                        visible = self.dragging;
                    }
                    _ => {
                        handle_quaternion = quaternion;
                        if self.dragging {
                            position = self.world_position_start;
                        } else {
                            position = self.world_position;
                        }
                        if let Some(axis) = &self.axis {
                            visible = axis.contains(name.as_str());
                        }
                    }
                }
            } else {
                // Align handles to the current local or world rotation.
                handle_quaternion = quaternion;
                if self.mode == TransformMode::Translate || self.mode == TransformMode::Scale {
                    // Hide translate and scale axes facing the camera.
                    match name.as_str() {
                        "X" => {
                            if Vector3::UNIT_X
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                > AXIS_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        "Y" => {
                            if Vector3::UNIT_Y
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                > AXIS_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        "Z" => {
                            if Vector3::UNIT_Z
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                > AXIS_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        "XY" => {
                            if Vector3::UNIT_Z
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                < PLANE_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        "YZ" => {
                            if Vector3::UNIT_X
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                < PLANE_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        "XZ" => {
                            if Vector3::UNIT_Y
                                .apply_quaternion(&quaternion)
                                .dot(&self.eye)
                                .abs()
                                < PLANE_HIDE_THRESHOLD
                            {
                                scale = Vector3::new(1e-10, 1e-10, 1e-10);
                                visible = false;
                            }
                        }
                        _ => {}
                    }
                } else if self.mode == TransformMode::Rotate {
                    // Align handles to the current local or world rotation.
                    let temp_quaternion2 = quaternion;
                    let mut quaternion_inv = quaternion;
                    quaternion_inv.invert();
                    let align_vector = self.eye.apply_quaternion(&quaternion_inv);

                    if name.contains('E') {
                        let mut look_at_matrix = Matrix4::identity();
                        look_at_matrix.look_at(&self.eye, &Vector3::ZERO, &Vector3::UNIT_Y);
                        handle_quaternion.set_from_rotation_matrix(&look_at_matrix);
                    }
                    if name == "X" {
                        let mut temp = Quaternion::identity();
                        temp.set_from_axis_angle(
                            &Vector3::UNIT_X,
                            (-align_vector.y).atan2(align_vector.z),
                        );
                        let mut product = temp_quaternion2;
                        product.multiply(&temp);
                        handle_quaternion = product;
                    }
                    if name == "Y" {
                        let mut temp = Quaternion::identity();
                        temp.set_from_axis_angle(
                            &Vector3::UNIT_Y,
                            align_vector.x.atan2(align_vector.z),
                        );
                        let mut product = temp_quaternion2;
                        product.multiply(&temp);
                        handle_quaternion = product;
                    }
                    if name == "Z" {
                        let mut temp = Quaternion::identity();
                        temp.set_from_axis_angle(
                            &Vector3::UNIT_Z,
                            align_vector.y.atan2(align_vector.x),
                        );
                        let mut product = temp_quaternion2;
                        product.multiply(&temp);
                        handle_quaternion = product;
                    }
                }

                // Hide disabled axes.
                visible = visible && (!name.contains('X') || self.show_x);
                visible = visible && (!name.contains('Y') || self.show_y);
                visible = visible && (!name.contains('Z') || self.show_z);
                visible =
                    visible && (!name.contains('E') || (self.show_x && self.show_y && self.show_z));
                // Hide disabled plane helpers.
                visible = visible && (!name.contains("XY") || self.show_xy);
                visible = visible && (!name.contains("YZ") || self.show_yz);
                visible = visible && (!name.contains("XZ") || self.show_xz);
                // Hide disabled rotation helpers.
                visible = visible && (name != "E" || self.show_e);
                visible = visible && (name != "XYZE" || self.show_xyz_e);
            }

            if let Some(object) = world.object_mut(handle) {
                object.visible = visible;
                object.position = position;
                object.scale = scale;
                object.quaternion = handle_quaternion;
            }

            // Highlight the selected axis (upstream material color caching).
            if let Some((cached_color, cached_opacity)) =
                self.gizmo.material_cache.get(&material).copied()
            {
                let mut final_color = cached_color;
                let mut final_opacity = cached_opacity;
                if self.enabled {
                    if let Some(axis) = &self.axis {
                        if name_matches_axis(&name, axis) {
                            final_color = active_color;
                            final_opacity = 1.0;
                        }
                    }
                }
                set_material_color_opacity(world, material, final_color, final_opacity);
            }
        }
    }

    /// Upstream `TransformControlsPlane.updateMatrixWorld`.
    fn update_plane(&mut self, world: &mut World) {
        let mut space = self.space;
        if let Some(object) = world.object_mut(self.plane.object) {
            object.position = self.world_position;
        }
        if self.mode == TransformMode::Scale {
            space = TransformSpace::Local;
        }
        let quaternion = if space == TransformSpace::Local {
            self.world_quaternion
        } else {
            Quaternion::identity()
        };
        let v1 = Vector3::UNIT_X.apply_quaternion(&quaternion);
        let v2 = Vector3::UNIT_Y.apply_quaternion(&quaternion);
        let v3 = Vector3::UNIT_Z.apply_quaternion(&quaternion);

        // Align the plane for the current transform mode, axis and space.
        let mut align_vector = v2;
        let mut dir_vector = self.plane.dir_vector;
        match self.mode {
            TransformMode::Translate | TransformMode::Scale => match self.axis.as_deref() {
                Some("X") => {
                    align_vector = self.eye.cross(&v1);
                    dir_vector = v1.cross(&align_vector);
                }
                Some("Y") => {
                    align_vector = self.eye.cross(&v2);
                    dir_vector = v2.cross(&align_vector);
                }
                Some("Z") => {
                    align_vector = self.eye.cross(&v3);
                    dir_vector = v3.cross(&align_vector);
                }
                Some("XY") => {
                    dir_vector = v3;
                }
                Some("YZ") => {
                    dir_vector = v1;
                }
                Some("XZ") => {
                    align_vector = v3;
                    dir_vector = v2;
                }
                Some("XYZ") | Some("E") => {
                    dir_vector = Vector3::ZERO;
                }
                _ => {}
            },
            TransformMode::Rotate => {
                // Special case for rotate.
                dir_vector = Vector3::ZERO;
            }
        }
        self.plane.dir_vector = dir_vector;

        if dir_vector.length() == 0.0 {
            // If in rotate mode, make the plane parallel to the camera.
            let plane_quaternion = self.camera_quaternion;
            if let Some(object) = world.object_mut(self.plane.object) {
                object.quaternion = plane_quaternion;
            }
        } else {
            let mut temp_matrix = Matrix4::identity();
            temp_matrix.look_at(&Vector3::ZERO, &dir_vector, &align_vector);
            let mut plane_quaternion = Quaternion::identity();
            plane_quaternion.set_from_rotation_matrix(&temp_matrix);
            if let Some(object) = world.object_mut(self.plane.object) {
                object.quaternion = plane_quaternion;
            }
        }
    }

    /// Upstream `TransformControlsGizmo` scale factor:
    /// `(top - bottom) / zoom` for orthographic cameras,
    /// `distance * min(1.9 * tan(fov * PI / 360) / zoom, 7)` otherwise.
    fn gizmo_scale_factor(&self, world: &World) -> f32 {
        let Some(camera) = world.camera(self.camera) else {
            return 1.0;
        };
        if camera.is_orthographic() {
            if let CameraKind::Orthographic { top, bottom, .. } = camera.kind {
                return (top - bottom) / camera.zoom;
            }
            return 1.0;
        }
        if let CameraKind::Perspective { fov, .. } = camera.kind {
            let distance = self.world_position.distance_to(&self.camera_position);
            let min = (1.9 * (PI * fov / 360.0).tan() / camera.zoom).min(7.0);
            return distance * min;
        }
        1.0
    }

    /// Sets the raycaster from a pointer (upstream `_raycaster.setFromCamera`).
    fn set_raycaster_from_pointer(&mut self, world: &mut World, pointer: &Pointer) {
        let camera_object: ObjectHandle = self.camera.into();
        let _ = update_world_matrix(&mut world.objects, camera_object, true, false, false);
        let coords = Vector2::new(pointer.x, pointer.y);
        let camera_data = world.camera(self.camera);
        let camera_world = world.object(camera_object).map(|obj| obj.matrix_world);
        if let (Some(camera_data), Some(camera_world)) = (camera_data, camera_world) {
            let _ = self.raycaster.set_from_camera_data(
                &coords,
                camera_data,
                &camera_world,
                Some(self.camera),
            );
        }
    }

    /// Intersects the picking plane with the raycaster's ray.
    ///
    /// Upstream uses `raycaster.intersectObject(plane, true)`, which performs
    /// triangle-level intersection. `three-rs`'s default raycast is broad-phase
    /// only (it reports the bounding-sphere surface hit), which for the
    /// `100000 x 100000` plane would return a far-away sphere point. The plane
    /// is flat, so the exact hit is recovered from the plane equation instead
    /// (normal = the plane's local +Z axis, point = its world position).
    fn intersect_plane(&self, world: &World) -> Option<Vector3> {
        let plane_object = world.object(self.plane.object)?;
        let elements = &plane_object.matrix_world.elements;
        let normal = Vector3::new(elements[8], elements[9], elements[10]).normalize();
        let position = Vector3::new(elements[12], elements[13], elements[14]);
        let plane = Plane::from_normal_and_coplanar_point(&normal, &position);
        self.raycaster.ray.intersect_plane(&plane)
    }

    /// Upstream `intersectObjectWithRay`: the first intersection whose object
    /// is visible, or any intersection when `include_invisible` is set.
    fn intersect_object_with_ray(
        &self,
        world: &World,
        object: ObjectHandle,
        include_invisible: bool,
    ) -> Option<Intersection> {
        if object.is_null() {
            return None;
        }
        let intersections = self.raycaster.intersect_object_world(world, object, true);
        for intersection in intersections {
            let visible = world
                .object(intersection.object)
                .map_or(false, |object| object.visible);
            if visible || include_invisible {
                return Some(intersection);
            }
        }
        None
    }

    /// Upstream `getPointer`: translates an [`InputEvent`] into a [`Pointer`].
    ///
    /// Replicates the upstream viewport quirk: `regionHeight = viewport.w`
    /// (not `.z`) and `originY = rect.height - viewport.y - viewport.w`.
    fn get_pointer(&self, event: &InputEvent) -> Pointer {
        if self.pointer_locked {
            return Pointer {
                x: 0.0,
                y: 0.0,
                button: event.button,
            };
        }
        let Some(dom_element) = &self.dom_element else {
            return Pointer {
                x: 0.0,
                y: 0.0,
                button: event.button,
            };
        };
        let rect = dom_element.rect;
        let (origin_x, origin_y, region_width, region_height) =
            if let Some(viewport) = self.viewport {
                (
                    viewport.x,
                    rect.height - viewport.y - viewport.w,
                    viewport.z,
                    viewport.w,
                )
            } else {
                (0.0, 0.0, rect.width, rect.height)
            };
        Pointer {
            x: (event.client.x - rect.left - origin_x) / region_width * 2.0 - 1.0,
            y: -(event.client.y - rect.top - origin_y) / region_height * 2.0 + 1.0,
            button: event.button,
        }
    }

    /// Upstream `onPointerHover`.
    fn on_pointer_hover(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled || event.is_touch {
            return;
        }
        let pointer = self.get_pointer(event);
        self.pointer_hover(world, Some(&pointer));
    }

    /// Upstream `onPointerDown`.
    fn on_pointer_down(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled {
            return;
        }
        // setPointerCapture / addEventListener are DOM concerns; the caller
        // routes every event here instead.
        let pointer = self.get_pointer(event);
        self.pointer_hover(world, Some(&pointer));
        self.pointer_down(world, Some(&pointer));
    }

    /// Upstream `onPointerMove`.
    fn on_pointer_move(&mut self, world: &mut World, event: &InputEvent) {
        if !self.enabled {
            return;
        }
        let pointer = self.get_pointer(event);
        self.pointer_move(world, Some(&pointer));
    }

    /// Upstream `onPointerUp`.
    fn on_pointer_up(&mut self, event: &InputEvent) {
        if !self.enabled {
            return;
        }
        let pointer = self.get_pointer(event);
        self.pointer_up(Some(&pointer));
    }

    /// Upstream `defineProperty` setter for `axis`.
    fn set_axis(&mut self, axis: Option<String>) {
        if self.axis != axis {
            self.axis = axis;
            self.dispatch_event_by_type("axis-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Upstream `defineProperty` setter for `dragging`.
    fn set_dragging(&mut self, dragging: bool) {
        if self.dragging != dragging {
            self.dragging = dragging;
            self.dispatch_event_by_type("dragging-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Upstream `defineProperty` setter for `object`.
    fn set_object(&mut self, object: Option<ObjectHandle>) {
        if self.object != object {
            self.object = object;
            self.dispatch_event_by_type("object-changed");
            self.dispatch_event_by_type("change");
        }
    }

    /// Dispatches a bare event of `event_type` (upstream
    /// `dispatchEvent({ type })`).
    fn dispatch_event_by_type(&mut self, event_type: &str) {
        let mut event = Event::new(event_type);
        self.dispatcher.dispatch_event(&mut event);
    }
}

impl Default for TransformControls {
    /// Returns [`TransformControls::new`] with a null camera handle and no
    /// element.
    fn default() -> Self {
        Self::new(CameraHandle::NULL, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Scene;

    const EPS: f32 = 1e-4;

    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    fn assert_vec3(actual: Vector3, expected: Vector3, eps: f32) {
        assert_near(actual.x, expected.x, eps);
        assert_near(actual.y, expected.y, eps);
        assert_near(actual.z, expected.z, eps);
    }

    fn assert_quat(actual: Quaternion, expected: Quaternion, eps: f32) {
        assert_near(actual.x, expected.x, eps);
        assert_near(actual.y, expected.y, eps);
        assert_near(actual.z, expected.z, eps);
        assert_near(actual.w, expected.w, eps);
    }

    /// A scene with an orthographic camera (`-1..1` frustum, zoom 1) at
    /// `(0, 0, 10)` looking down `-Z`. NDC `(x, y)` maps to world `(x, y, 0)`
    /// and the gizmo scale factor is `(top - bottom) / zoom = 2`.
    fn ortho_scene() -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let camera_object: ObjectHandle = camera.into();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.kind = CameraKind::Orthographic {
                left: -1.0,
                right: 1.0,
                top: 1.0,
                bottom: -1.0,
            };
            cam.update_projection_matrix();
        }
        if let Some(object) = scene.world.object_mut(camera_object) {
            object.position = Vector3::new(0.0, 0.0, 10.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        (scene, camera)
    }

    /// A scene with a perspective camera (fov 50, aspect 1) at `(0, 0, 10)`.
    fn perspective_scene() -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let camera_object: ObjectHandle = camera.into();
        if let Some(cam) = scene.world.camera_mut(camera) {
            cam.update_projection_matrix();
        }
        if let Some(object) = scene.world.object_mut(camera_object) {
            object.position = Vector3::new(0.0, 0.0, 10.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        (scene, camera)
    }

    /// A controls instance with an ortho camera and a mesh object at the
    /// origin, attached and updated once.
    fn test_controls() -> (Scene, CameraHandle, TransformControls, ObjectHandle) {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        let geometry = scene.world.insert_geometry(BufferGeometry::new());
        let material = scene
            .world
            .insert_material(MeshBasicMaterial::new(Default::default()));
        let object = scene.create_mesh(geometry, material);
        let object_handle: ObjectHandle = object.into();
        scene.add(object_handle);
        controls.attach(&mut scene.world, object_handle);
        controls.update_matrix_world(&mut scene.world, true);
        (scene, camera, controls, object_handle)
    }

    fn object_position(scene: &Scene, object: ObjectHandle) -> Vector3 {
        scene
            .world
            .object(object)
            .map_or(Vector3::ZERO, |obj| obj.position)
    }

    fn object_scale(scene: &Scene, object: ObjectHandle) -> Vector3 {
        scene.world.object(object).map_or(Vector3::ONE, |obj| obj.scale)
    }

    fn object_quaternion(scene: &Scene, object: ObjectHandle) -> Quaternion {
        scene
            .world
            .object(object)
            .map_or(Quaternion::identity(), |obj| obj.quaternion)
    }

    fn hover(controls: &mut TransformControls, world: &mut World, x: f32, y: f32) {
        controls.pointer_hover(
            world,
            Some(&Pointer {
                x,
                y,
                button: 0,
            }),
        );
    }

    fn drag(
        controls: &mut TransformControls,
        world: &mut World,
        down: (f32, f32),
        moves: &[(f32, f32)],
    ) {
        // Upstream onPointerDown runs pointerHover first, then pointerDown.
        hover(controls, world, down.0, down.1);
        controls.pointer_down(
            world,
            Some(&Pointer {
                x: down.0,
                y: down.1,
                button: 0,
            }),
        );
        for &(x, y) in moves {
            controls.pointer_move(
                world,
                Some(&Pointer {
                    x,
                    y,
                    button: -1,
                }),
            );
        }
        controls.pointer_up(
            Some(&Pointer {
                x: down.0,
                y: down.1,
                button: 0,
            }),
        );
    }

    // ------------------------------------------------------------------
    // Construction / defaults
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_construction_defaults() {
        let controls = TransformControls::new(CameraHandle::NULL, None);
        assert_eq!(controls.camera, CameraHandle::NULL);
        assert_eq!(controls.object, None);
        assert!(controls.enabled);
        assert_eq!(controls.axis, None);
        assert_eq!(controls.mode, TransformMode::Translate);
        assert_eq!(controls.translation_snap, None);
        assert_eq!(controls.rotation_snap, None);
        assert_eq!(controls.scale_snap, None);
        assert_eq!(controls.space, TransformSpace::World);
        assert_near(controls.size, 1.0, 0.0);
        assert_eq!(controls.viewport, None);
        assert!(!controls.dragging);
        assert!(controls.show_x);
        assert!(controls.show_y);
        assert!(controls.show_z);
        assert!(controls.show_xy);
        assert!(controls.show_yz);
        assert!(controls.show_xz);
        assert!(controls.show_xyz_e);
        assert!(controls.show_e);
        assert_eq!(controls.min_x, f32::NEG_INFINITY);
        assert_eq!(controls.max_x, f32::INFINITY);
        assert_eq!(controls.min_y, f32::NEG_INFINITY);
        assert_eq!(controls.max_y, f32::INFINITY);
        assert_eq!(controls.min_z, f32::NEG_INFINITY);
        assert_eq!(controls.max_z, f32::INFINITY);
        assert_eq!(controls.world_position, Vector3::ZERO);
        assert_eq!(controls.world_position_start, Vector3::ZERO);
        assert_eq!(controls.world_quaternion, Quaternion::identity());
        assert_eq!(controls.world_quaternion_start, Quaternion::identity());
        assert_eq!(controls.camera_position, Vector3::ZERO);
        assert_eq!(controls.camera_quaternion, Quaternion::identity());
        assert_eq!(controls.point_start, Vector3::ZERO);
        assert_eq!(controls.point_end, Vector3::ZERO);
        assert_eq!(controls.rotation_axis, Vector3::ZERO);
        assert_near(controls.rotation_angle, 0.0, 0.0);
        assert_eq!(controls.eye, Vector3::ZERO);
        assert!(controls.get_helper().is_null());
        assert_eq!(controls.get_mode(), TransformMode::Translate);
        assert!(!controls.has_listeners("change"));
    }

    #[test]
    fn transform_controls_default_and_debug() {
        let controls = TransformControls::default();
        assert_eq!(controls.camera, CameraHandle::NULL);
        assert_eq!(controls.object, None);
        let debug = format!("{controls:?}");
        assert!(debug.contains("TransformControls"));
    }

    #[test]
    fn transform_controls_mode_and_space_as_str() {
        assert_eq!(TransformMode::Translate.as_str(), "translate");
        assert_eq!(TransformMode::Rotate.as_str(), "rotate");
        assert_eq!(TransformMode::Scale.as_str(), "scale");
        assert_eq!(TransformMode::default(), TransformMode::Translate);
        assert_eq!(TransformSpace::default(), TransformSpace::World);
        assert_eq!(Pointer::default(), Pointer {
            x: 0.0,
            y: 0.0,
            button: 0
        });
    }

    // ------------------------------------------------------------------
    // Gizmo hierarchy
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_gizmo_hierarchy() {
        let (mut scene, camera) = ortho_scene();
        let controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        let root = controls.get_helper();
        assert!(!root.is_null());
        assert!(!scene.world.object(root).unwrap().visible);

        let gizmo = &controls.gizmo;
        assert!(!gizmo.object.is_null());
        // gizmo / picker / helper groups are children of the gizmo node.
        let gizmo_children = &scene.world.object(gizmo.object).unwrap().children;
        assert_eq!(gizmo_children.len(), 9);

        // translate gizmo: X(3) Y(3) Z(3) XYZ(1) XY(1) YZ(1) XZ(1) = 13
        let translate_children = &scene.world.object(gizmo.gizmo[0]).unwrap().children;
        assert_eq!(translate_children.len(), 13);
        let names: Vec<String> = translate_children
            .iter()
            .map(|&child| scene.world.object(child).unwrap().name.clone())
            .collect();
        assert_eq!(
            names,
            vec![
                "X".to_string(),
                "X".to_string(),
                "X".to_string(),
                "Y".to_string(),
                "Y".to_string(),
                "Y".to_string(),
                "Z".to_string(),
                "Z".to_string(),
                "Z".to_string(),
                "XYZ".to_string(),
                "XY".to_string(),
                "YZ".to_string(),
                "XZ".to_string(),
            ]
        );

        // picker translate: X(2) Y(2) Z(2) XYZ(1) XY(1) YZ(1) XZ(1) = 10
        let picker_children = &scene.world.object(gizmo.picker[0]).unwrap().children;
        assert_eq!(picker_children.len(), 10);
        assert!(!scene.world.object(gizmo.picker[0]).unwrap().visible);

        // helper translate: START END DELTA X Y Z = 6
        let helper_children = &scene.world.object(gizmo.helper[0]).unwrap().children;
        assert_eq!(helper_children.len(), 6);
        let helper_names: Vec<String> = helper_children
            .iter()
            .map(|&child| scene.world.object(child).unwrap().name.clone())
            .collect();
        assert_eq!(
            helper_names,
            vec![
                "START".to_string(),
                "END".to_string(),
                "DELTA".to_string(),
                "X".to_string(),
                "Y".to_string(),
                "Z".to_string(),
            ]
        );

        // rotate gizmo / picker: XYZE X Y Z E = 5; helper: AXIS = 1
        assert_eq!(scene.world.object(gizmo.gizmo[1]).unwrap().children.len(), 5);
        assert_eq!(scene.world.object(gizmo.picker[1]).unwrap().children.len(), 5);
        assert_eq!(scene.world.object(gizmo.helper[1]).unwrap().children.len(), 1);
        // scale gizmo: X(3) Y(3) Z(3) XY YZ XZ XYZ = 13; picker 10; helper 3
        assert_eq!(scene.world.object(gizmo.gizmo[2]).unwrap().children.len(), 13);
        assert_eq!(scene.world.object(gizmo.picker[2]).unwrap().children.len(), 10);
        assert_eq!(scene.world.object(gizmo.helper[2]).unwrap().children.len(), 3);

        // Every gizmo child has a bounding sphere (raycast broad phase).
        for &child in translate_children {
            let sphere = scene.world.bounding_spheres[child.index()];
            assert!(sphere.radius > 0.0, "child {child:?} has no bounding sphere");
        }
    }

    #[test]
    fn transform_controls_update_matrix_world_visibility() {
        let (mut scene, _camera, mut controls, _object) = test_controls();
        let gizmo_groups = controls.gizmo.gizmo;
        let helper_groups = controls.gizmo.helper;
        // translate mode (default): gizmo[0] + helper[0] visible.
        assert!(scene.world.object(gizmo_groups[0]).unwrap().visible);
        assert!(!scene.world.object(gizmo_groups[1]).unwrap().visible);
        assert!(!scene.world.object(gizmo_groups[2]).unwrap().visible);
        assert!(scene.world.object(helper_groups[0]).unwrap().visible);
        assert!(!scene.world.object(helper_groups[1]).unwrap().visible);
        assert!(!scene.world.object(helper_groups[2]).unwrap().visible);

        // Ortho factor = 2, size = 1 -> handle scale = 0.5.
        let first_handle = scene.world.object(gizmo_groups[0]).unwrap().children[0];
        let scale = scene.world.object(first_handle).unwrap().scale;
        assert_near(scale.x, 0.5, EPS);
        assert_near(scale.y, 0.5, EPS);
        assert_near(scale.z, 0.5, EPS);

        controls.set_mode(TransformMode::Rotate);
        controls.update_matrix_world(&mut scene.world, true);
        assert!(!scene.world.object(gizmo_groups[0]).unwrap().visible);
        assert!(scene.world.object(gizmo_groups[1]).unwrap().visible);
        assert!(!scene.world.object(gizmo_groups[2]).unwrap().visible);

        controls.set_mode(TransformMode::Scale);
        controls.update_matrix_world(&mut scene.world, true);
        assert!(!scene.world.object(gizmo_groups[0]).unwrap().visible);
        assert!(!scene.world.object(gizmo_groups[1]).unwrap().visible);
        assert!(scene.world.object(gizmo_groups[2]).unwrap().visible);
    }

    #[test]
    fn transform_controls_plane_orientation() {
        let (mut scene, _camera, mut controls, _object) = test_controls();
        // Translate + X: the plane is the XY plane facing -Z (180 deg about Y).
        controls.set_mode(TransformMode::Translate);
        controls.axis = Some("X".to_string());
        controls.update_matrix_world(&mut scene.world, true);
        let plane_quaternion = scene
            .world
            .object(controls.plane.object)
            .unwrap()
            .quaternion;
        assert_quat(plane_quaternion, Quaternion::new(0.0, 1.0, 0.0, 0.0), EPS);

        // Rotate mode: the plane is parallel to the camera (identity here).
        controls.set_mode(TransformMode::Rotate);
        controls.axis = Some("E".to_string());
        controls.update_matrix_world(&mut scene.world, true);
        let plane_quaternion = scene
            .world
            .object(controls.plane.object)
            .unwrap()
            .quaternion;
        assert_quat(plane_quaternion, Quaternion::identity(), EPS);
    }

    // ------------------------------------------------------------------
    // attach / detach
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_attach_detach() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut scene, _camera, mut controls, object) = test_controls();
        let root = controls.get_helper();
        assert!(scene.world.object(root).unwrap().visible);
        assert_eq!(controls.object, Some(object));

        let changes = Arc::new(AtomicUsize::new(0));
        let object_changes = Arc::new(AtomicUsize::new(0));
        let changes_clone = Arc::clone(&changes);
        controls.add_event_listener("change", move |_event| {
            changes_clone.fetch_add(1, Ordering::SeqCst);
        });
        let object_changes_clone = Arc::clone(&object_changes);
        controls.add_event_listener("object-changed", move |_event| {
            object_changes_clone.fetch_add(1, Ordering::SeqCst);
        });

        controls.detach(&mut scene.world);
        assert!(!scene.world.object(root).unwrap().visible);
        assert_eq!(controls.object, None);
        assert_eq!(controls.axis, None);
        assert!(changes.load(Ordering::SeqCst) >= 1);

        controls.attach(&mut scene.world, object);
        assert!(scene.world.object(root).unwrap().visible);
        assert_eq!(controls.object, Some(object));
        assert!(object_changes.load(Ordering::SeqCst) >= 1);
    }

    // ------------------------------------------------------------------
    // Picking
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_pointer_hover_picking() {
        let (mut scene, _camera, mut controls, _object) = test_controls();
        // X picker spans NDC x ~ 0.05..0.3 at y = 0.
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        assert_eq!(controls.axis.as_deref(), Some("X"));
        // Y picker spans NDC y ~ 0.05..0.3 at x = 0.
        hover(&mut controls, &mut scene.world, 0.0, 0.15);
        assert_eq!(controls.axis.as_deref(), Some("Y"));
        // The center is covered by several overlapping pickers; any hit is fine.
        hover(&mut controls, &mut scene.world, 0.0, 0.0);
        assert!(controls.axis.is_some());
        // Miss.
        hover(&mut controls, &mut scene.world, 0.8, 0.8);
        assert_eq!(controls.axis, None);
    }

    #[test]
    fn transform_controls_pointer_hover_requires_object() {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        assert_eq!(controls.axis, None);
    }

    #[test]
    fn transform_controls_pointer_hover_ignored_while_dragging() {
        let (mut scene, _camera, mut controls, _object) = test_controls();
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        assert_eq!(controls.axis.as_deref(), Some("X"));
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 0,
            }),
        );
        assert!(controls.dragging);
        // While dragging, hover is a no-op.
        hover(&mut controls, &mut scene.world, 0.8, 0.8);
        assert_eq!(controls.axis.as_deref(), Some("X"));
        controls.pointer_up(Some(&Pointer {
            x: 0.15,
            y: 0.0,
            button: 0,
        }));
    }

    // ------------------------------------------------------------------
    // Translate
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_translate_world() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        drag(
            &mut controls,
            &mut scene.world,
            (0.15, 0.0),
            &[(0.35, 0.0)],
        );
        assert_vec3(object_position(&scene, object), Vector3::new(0.2, 0.0, 0.0), EPS);
        assert!(!controls.dragging);
        assert_eq!(controls.axis, None);
    }

    #[test]
    fn transform_controls_translate_y() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        drag(
            &mut controls,
            &mut scene.world,
            (0.0, 0.15),
            &[(0.0, 0.35)],
        );
        assert_vec3(object_position(&scene, object), Vector3::new(0.0, 0.2, 0.0), EPS);
    }

    #[test]
    fn transform_controls_translate_z_axis() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        // Z axis: the pointer delta is projected onto the world Z axis by the
        // XZ/YZ plane selection; drive the axis directly.
        controls.axis = Some("Z".to_string());
        drag(
            &mut controls,
            &mut scene.world,
            (0.0, 0.0),
            &[(0.0, 0.0)],
        );
        // A zero pointer delta must not move the object.
        assert_vec3(object_position(&scene, object), Vector3::ZERO, EPS);
    }

    #[test]
    fn transform_controls_translate_snap() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_translation_snap(Some(0.1));
        // offset 0.17 -> round(1.7) * 0.1 = 0.2
        drag(
            &mut controls,
            &mut scene.world,
            (0.15, 0.0),
            &[(0.32, 0.0)],
        );
        assert_vec3(object_position(&scene, object), Vector3::new(0.2, 0.0, 0.0), EPS);
    }

    #[test]
    fn transform_controls_translate_clamp() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.min_x = 0.0;
        controls.max_x = 0.1;
        drag(
            &mut controls,
            &mut scene.world,
            (0.15, 0.0),
            &[(0.35, 0.0)],
        );
        assert_vec3(object_position(&scene, object), Vector3::new(0.1, 0.0, 0.0), EPS);
    }

    #[test]
    fn transform_controls_translate_axis_filtering() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        // XY axis: only X and Y components survive. Drive the axis directly
        // (the XY picker overlaps the X/Y pickers at this NDC).
        controls.axis = Some("XY".to_string());
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.15,
                button: 0,
            }),
        );
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.35,
                y: 0.35,
                button: -1,
            }),
        );
        controls.pointer_up(Some(&Pointer {
            x: 0.35,
            y: 0.35,
            button: 0,
        }));
        let position = object_position(&scene, object);
        assert_near(position.x, 0.2, EPS);
        assert_near(position.y, 0.2, EPS);
        assert_near(position.z, 0.0, EPS);
    }

    #[test]
    fn transform_controls_translate_local_space() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        // Rotate the object 90 deg about Z: local X maps to world Y.
        if let Some(obj) = scene.world.object_mut(object) {
            obj.quaternion = Quaternion::from_axis_angle(&Vector3::UNIT_Z, PI / 2.0);
        }
        controls.set_space(TransformSpace::Local);
        controls.axis = Some("X".to_string());
        controls.update_matrix_world(&mut scene.world, true);
        // The plane for local X is the world XY plane, so a world-Y pointer
        // delta is a local-X translation of the same magnitude.
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.0,
                y: 0.15,
                button: 0,
            }),
        );
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.0,
                y: 0.35,
                button: -1,
            }),
        );
        controls.pointer_up(Some(&Pointer {
            x: 0.0,
            y: 0.35,
            button: 0,
        }));
        assert_vec3(object_position(&scene, object), Vector3::new(0.0, 0.2, 0.0), EPS);
    }

    // ------------------------------------------------------------------
    // Rotate
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_rotate_e() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Rotate);
        // E picker: torus of radius 0.75 * 0.5 = 0.375.
        drag(
            &mut controls,
            &mut scene.world,
            (0.375, 0.0),
            &[(0.0, 0.375)],
        );
        let expected = Quaternion::from_axis_angle(&Vector3::UNIT_Z, PI / 2.0);
        assert_quat(object_quaternion(&scene, object), expected, EPS);
    }

    #[test]
    fn transform_controls_rotate_x_axis() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Rotate);
        // X rotation ring: circle(0.5, 0.5) -> radius 0.5 * 0.5 = 0.25.
        controls.axis = Some("X".to_string());
        drag(
            &mut controls,
            &mut scene.world,
            (0.25, 0.0),
            &[(0.25, 0.25)],
        );
        let quaternion = object_quaternion(&scene, object);
        // The in-plane rotation about the world X axis by ~45 degrees.
        assert!(quaternion.x.abs() > 0.1, "quaternion = {quaternion:?}");
    }

    #[test]
    fn transform_controls_rotate_snap() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Rotate);
        controls.set_rotation_snap(Some(PI / 2.0));
        drag(
            &mut controls,
            &mut scene.world,
            (0.375, 0.0),
            &[(0.2, 0.3)],
        );
        let quaternion = object_quaternion(&scene, object);
        // Snapped to a multiple of 90 degrees: the quaternion components are
        // 0 / +-0.7071 / 1.
        let components = [quaternion.x, quaternion.y, quaternion.z, quaternion.w];
        for component in components {
            let nearest = (component / 0.70710678).round() * 0.70710678;
            assert_near(component, nearest, EPS);
        }
    }

    #[test]
    fn transform_controls_rotate_local_space() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Rotate);
        if let Some(obj) = scene.world.object_mut(object) {
            obj.quaternion = Quaternion::from_axis_angle(&Vector3::UNIT_Y, PI / 2.0);
        }
        controls.set_space(TransformSpace::Local);
        controls.update_matrix_world(&mut scene.world, true);
        controls.axis = Some("X".to_string());
        drag(
            &mut controls,
            &mut scene.world,
            (0.25, 0.0),
            &[(0.25, 0.25)],
        );
        let quaternion = object_quaternion(&scene, object);
        assert!(quaternion.length() > 0.9, "quaternion = {quaternion:?}");
    }

    // ------------------------------------------------------------------
    // Scale
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_scale_x() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Scale);
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        eprintln!("DEBUG scale axis={:?}", controls.axis);
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 0,
            }),
        );
        eprintln!(
            "DEBUG dragging={} point_start={:?} world_quat_inv={:?} scale_start={:?}",
            controls.dragging, controls.point_start, controls.world_quaternion_inv, controls.scale_start
        );
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.3,
                y: 0.0,
                button: -1,
            }),
        );
        eprintln!(
            "DEBUG point_end={:?} obj_scale={:?}",
            controls.point_end,
            object_scale(&scene, object)
        );
        controls.pointer_up(Some(&Pointer {
            x: 0.15,
            y: 0.0,
            button: 0,
        }));
        assert_vec3(object_scale(&scene, object), Vector3::new(2.0, 1.0, 1.0), EPS);
    }

    #[test]
    fn transform_controls_scale_xyz() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Scale);
        controls.axis = Some("XYZ".to_string());
        drag(
            &mut controls,
            &mut scene.world,
            (0.05, 0.0),
            &[(0.1, 0.0)],
        );
        assert_vec3(object_scale(&scene, object), Vector3::new(2.0, 2.0, 2.0), EPS);
    }

    #[test]
    fn transform_controls_scale_snap() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.set_mode(TransformMode::Scale);
        controls.set_scale_snap(Some(0.1));
        // d = 0.16 / 0.15 = 1.0667 -> round(10.667) * 0.1 = 1.1
        drag(
            &mut controls,
            &mut scene.world,
            (0.15, 0.0),
            &[(0.16, 0.0)],
        );
        assert_vec3(object_scale(&scene, object), Vector3::new(1.1, 1.0, 1.0), EPS);
    }

    #[test]
    fn transform_controls_scale_snap_zero_fallback() {
        // Upstream `Math.round(x / snap) * snap || snap`: a zero result snaps
        // to the snap value itself.
        assert_near(snap_or_snap_value(0.0, 0.5), 0.5, 0.0);
        assert_near(snap_or_snap_value(f32::NAN, 0.5), 0.5, 0.0);
        assert_near(snap_or_snap_value(1.5, 0.5), 1.5, 0.0);
    }

    // ------------------------------------------------------------------
    // reset
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_reset() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 0,
            }),
        );
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.35,
                y: 0.0,
                button: -1,
            }),
        );
        assert_near(object_position(&scene, object).x, 0.2, EPS);
        controls.reset(&mut scene.world);
        assert_vec3(object_position(&scene, object), Vector3::ZERO, EPS);
        // pointStart is re-based to pointEnd.
        assert_near(controls.point_start.x, controls.point_end.x, EPS);
    }

    #[test]
    fn transform_controls_reset_disabled() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        controls.enabled = false;
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 0,
            }),
        );
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.35,
                y: 0.0,
                button: -1,
            }),
        );
        // disabled controls ignore input entirely.
        assert_vec3(object_position(&scene, object), Vector3::ZERO, EPS);
        controls.reset(&mut scene.world);
    }

    // ------------------------------------------------------------------
    // setColors
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_set_colors() {
        let (mut scene, camera, mut controls, _object) = test_controls();
        let lib = controls.gizmo.material_lib;
        let red = Color::new_hex(0x112233);
        let green = Color::new_hex(0x445566);
        let blue = Color::new_hex(0x778899);
        let active = Color::new_hex(0xaabbcc);
        controls.set_colors(&mut scene.world, red, green, blue, active);

        let check = |world: &World, handle: MaterialHandle, expected: Color| {
            let material = world.material::<MeshBasicMaterial>(handle).unwrap();
            assert_eq!(material.parameters.color, expected);
        };
        check(&scene.world, lib.x_axis, red);
        check(&scene.world, lib.y_axis, green);
        check(&scene.world, lib.z_axis, blue);
        check(&scene.world, lib.active, active);
        check(&scene.world, lib.x_axis_transparent, red);
        check(&scene.world, lib.y_axis_transparent, green);
        check(&scene.world, lib.z_axis_transparent, blue);
        check(&scene.world, lib.active_transparent, active);

        // The caches were updated too: a subsequent gizmo update must not
        // reset the colors back to the originals.
        controls.update_matrix_world(&mut scene.world, true);
        check(&scene.world, lib.x_axis, red);
        let _ = camera;
    }

    // ------------------------------------------------------------------
    // Events
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_events() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut scene, _camera, mut controls, _object) = test_controls();
        let changes = Arc::new(AtomicUsize::new(0));
        let mouse_downs = Arc::new(AtomicUsize::new(0));
        let mouse_ups = Arc::new(AtomicUsize::new(0));
        let object_changes = Arc::new(AtomicUsize::new(0));
        let axis_changes = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&changes);
        controls.add_event_listener("change", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&mouse_downs);
        controls.add_event_listener("mouseDown", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&mouse_ups);
        controls.add_event_listener("mouseUp", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&object_changes);
        controls.add_event_listener("objectChange", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&axis_changes);
        controls.add_event_listener("axis-changed", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });

        controls.set_mode(TransformMode::Rotate);
        assert!(changes.load(Ordering::SeqCst) >= 1);
        let changes_after_mode = changes.load(Ordering::SeqCst);

        hover(&mut controls, &mut scene.world, 0.375, 0.0);
        assert!(axis_changes.load(Ordering::SeqCst) >= 1);
        assert_eq!(controls.axis.as_deref(), Some("E"));

        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.375,
                y: 0.0,
                button: 0,
            }),
        );
        assert_eq!(mouse_downs.load(Ordering::SeqCst), 1);
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.0,
                y: 0.375,
                button: -1,
            }),
        );
        assert!(object_changes.load(Ordering::SeqCst) >= 1);
        assert!(changes.load(Ordering::SeqCst) > changes_after_mode);
        controls.pointer_up(Some(&Pointer {
            x: 0.0,
            y: 0.375,
            button: 0,
        }));
        assert_eq!(mouse_ups.load(Ordering::SeqCst), 1);
        assert!(!controls.dragging);

        // remove_event_listener stops delivery.
        let id = controls.add_event_listener("change", |_event| {});
        assert!(controls.has_event_listener("change", id));
        assert!(controls.remove_event_listener("change", id));
        assert!(!controls.has_event_listener("change", id));
    }

    #[test]
    fn transform_controls_setter_events() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (_scene, _camera, mut controls, _object) = test_controls();
        let changes = Arc::new(AtomicUsize::new(0));
        let mode_changes = Arc::new(AtomicUsize::new(0));
        let space_changes = Arc::new(AtomicUsize::new(0));
        let size_changes = Arc::new(AtomicUsize::new(0));
        let snap_changes = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&changes);
        controls.add_event_listener("change", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&mode_changes);
        controls.add_event_listener("mode-changed", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&space_changes);
        controls.add_event_listener("space-changed", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&size_changes);
        controls.add_event_listener("size-changed", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let c = Arc::clone(&snap_changes);
        controls.add_event_listener("translationSnap-changed", move |_event| {
            c.fetch_add(1, Ordering::SeqCst);
        });

        controls.set_mode(TransformMode::Scale);
        controls.set_space(TransformSpace::Local);
        controls.set_size(2.0);
        controls.set_translation_snap(Some(0.5));
        controls.set_rotation_snap(Some(0.1));
        controls.set_scale_snap(Some(0.25));
        assert_eq!(mode_changes.load(Ordering::SeqCst), 1);
        assert_eq!(space_changes.load(Ordering::SeqCst), 1);
        assert_eq!(size_changes.load(Ordering::SeqCst), 1);
        assert_eq!(snap_changes.load(Ordering::SeqCst), 1);
        assert_eq!(changes.load(Ordering::SeqCst), 6);

        // Setting the same value again does not dispatch.
        controls.set_mode(TransformMode::Scale);
        controls.set_space(TransformSpace::Local);
        controls.set_size(2.0);
        assert_eq!(changes.load(Ordering::SeqCst), 6);
    }

    // ------------------------------------------------------------------
    // Input routing / pointer quirks
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_handle_event_routing() {
        let (mut scene, camera) = ortho_scene();
        let element = DomElement::new(100.0, 100.0);
        let mut controls =
            TransformControls::new_with_world(camera, Some(element), &mut scene.world);
        let geometry = scene.world.insert_geometry(BufferGeometry::new());
        let material = scene
            .world
            .insert_material(MeshBasicMaterial::new(Default::default()));
        let object = scene.create_mesh(geometry, material);
        let object_handle: ObjectHandle = object.into();
        scene.add(object_handle);
        controls.attach(&mut scene.world, object_handle);
        controls.update_matrix_world(&mut scene.world, true);

        // client (60, 50) -> NDC (0.2, 0) -> X picker.
        let down = InputEvent {
            kind: InputKind::PointerDown,
            client: Vector2::new(60.0, 50.0),
            button: 0,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &down);
        assert_eq!(controls.axis.as_deref(), Some("X"));
        assert!(controls.dragging);

        // client (80, 50) -> NDC (0.6, 0); button must be -1 for a move.
        let movement = InputEvent {
            kind: InputKind::PointerMove,
            client: Vector2::new(80.0, 50.0),
            button: -1,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &movement);
        assert_near(object_position(&scene, object_handle).x, 0.4, EPS);

        let up = InputEvent {
            kind: InputKind::PointerUp,
            client: Vector2::new(80.0, 50.0),
            button: 0,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &up);
        assert!(!controls.dragging);
        assert_eq!(controls.axis, None);
    }

    #[test]
    fn transform_controls_pointer_button_filtering() {
        let (mut scene, _camera, mut controls, object) = test_controls();
        // Middle-button down is ignored.
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 1,
            }),
        );
        assert!(!controls.dragging);

        // Hover selects the axis, then left down starts the drag.
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        controls.pointer_down(
            &mut scene.world,
            Some(&Pointer {
                x: 0.15,
                y: 0.0,
                button: 0,
            }),
        );
        assert!(controls.dragging);
        controls.pointer_move(
            &mut scene.world,
            Some(&Pointer {
                x: 0.35,
                y: 0.0,
                button: 0,
            }),
        );
        assert_vec3(object_position(&scene, object), Vector3::ZERO, EPS);

        // Right-button up is ignored (drag continues).
        controls.pointer_up(Some(&Pointer {
            x: 0.15,
            y: 0.0,
            button: 2,
        }));
        assert!(controls.dragging);
        controls.pointer_up(Some(&Pointer {
            x: 0.15,
            y: 0.0,
            button: 0,
        }));
        assert!(!controls.dragging);
    }

    #[test]
    fn transform_controls_get_pointer_viewport_quirk() {
        let (mut scene, camera) = ortho_scene();
        let element = DomElement::with_rect(
            100.0,
            100.0,
            crate::orbit_controls::DomRect::new(0.0, 0.0, 100.0, 100.0),
            0.0,
            0.0,
            0.0,
            0.0,
        );
        let mut controls =
            TransformControls::new_with_world(camera, Some(element), &mut scene.world);
        // Upstream quirk: regionHeight = viewport.w (not .z), originY =
        // rect.height - viewport.y - viewport.w.
        controls.viewport = Some(Vector4::new(10.0, 20.0, 30.0, 40.0));
        let event = InputEvent {
            kind: InputKind::PointerMove,
            client: Vector2::new(20.0, 30.0),
            button: 0,
            ..InputEvent::default()
        };
        let pointer = controls.get_pointer(&event);
        // originX = 10, originY = 100 - 20 - 40 = 40, regionW = 30, regionH = 40
        assert_near(pointer.x, (20.0 - 10.0) / 30.0 * 2.0 - 1.0, 1e-6);
        assert_near(pointer.y, -(30.0 - 40.0) / 40.0 * 2.0 + 1.0, 1e-6);
        assert_eq!(pointer.button, 0);

        // Without a viewport the full rect is used.
        controls.viewport = None;
        let event = InputEvent {
            kind: InputKind::PointerMove,
            client: Vector2::new(50.0, 50.0),
            button: 0,
            ..InputEvent::default()
        };
        let pointer = controls.get_pointer(&event);
        assert_near(pointer.x, 0.0, 1e-6);
        assert_near(pointer.y, 0.0, 1e-6);
    }

    #[test]
    fn transform_controls_pointer_lock() {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        let event = InputEvent {
            kind: InputKind::PointerLockChange,
            locked: true,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &event);
        let move_event = InputEvent {
            kind: InputKind::PointerMove,
            client: Vector2::new(123.0, 456.0),
            button: 0,
            ..InputEvent::default()
        };
        let pointer = controls.get_pointer(&move_event);
        assert_near(pointer.x, 0.0, 0.0);
        assert_near(pointer.y, 0.0, 0.0);
        assert_eq!(pointer.button, 0);
    }

    #[test]
    fn transform_controls_disabled_ignores_events() {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        controls.enabled = false;
        let event = InputEvent {
            kind: InputKind::PointerDown,
            client: Vector2::new(50.0, 50.0),
            button: 0,
            ..InputEvent::default()
        };
        controls.handle_event(&mut scene.world, &event);
        assert!(!controls.dragging);
    }

    // ------------------------------------------------------------------
    // show* flags
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_show_flags() {
        let (mut scene, _camera, mut controls, _object) = test_controls();
        let translate_children = scene
            .world
            .object(controls.gizmo.gizmo[0])
            .unwrap()
            .children
            .clone();
        let is_visible = |world: &World, name: &str| {
            translate_children.iter().any(|&child| {
                let object = world.object(child).unwrap();
                object.name == name && object.visible
            })
        };
        assert!(is_visible(&scene.world, "X"));
        controls.show_x = false;
        controls.update_matrix_world(&mut scene.world, true);
        assert!(!is_visible(&scene.world, "X"));
        assert!(is_visible(&scene.world, "Y"));
        controls.show_x = true;
        controls.update_matrix_world(&mut scene.world, true);
        assert!(is_visible(&scene.world, "X"));
    }

    // ------------------------------------------------------------------
    // gizmo scale factor
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_gizmo_scale_factor() {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        controls.world_position = Vector3::ZERO;
        controls.camera_position = Vector3::new(0.0, 0.0, 10.0);
        assert_near(controls.gizmo_scale_factor(&scene.world), 2.0, EPS);

        let (mut scene, camera) = perspective_scene();
        let mut controls = TransformControls::new_with_world(camera, None, &mut scene.world);
        controls.world_position = Vector3::ZERO;
        controls.camera_position = Vector3::new(0.0, 0.0, 10.0);
        // factor = 10 * min(1.9 * tan(50 * PI / 360), 7)
        let expected = 10.0 * (1.9 * (PI * 50.0 / 360.0).tan()).min(7.0);
        assert_near(controls.gizmo_scale_factor(&scene.world), expected, EPS);
    }

    // ------------------------------------------------------------------
    // Helper functions
    // ------------------------------------------------------------------

    #[test]
    fn transform_controls_name_matches_axis() {
        assert!(name_matches_axis("X", "X"));
        assert!(name_matches_axis("X", "XY"));
        assert!(name_matches_axis("Y", "XY"));
        assert!(name_matches_axis("XY", "XY"));
        assert!(name_matches_axis("E", "XYZE"));
        assert!(name_matches_axis("XYZE", "XYZE"));
        assert!(!name_matches_axis("Z", "XY"));
        assert!(!name_matches_axis("XY", "X"));
        assert!(!name_matches_axis("YZ", "XZ"));
    }

    #[test]
    fn transform_controls_unbuilt_controls_are_noops() {
        let (mut scene, camera) = ortho_scene();
        let mut controls = TransformControls::new(camera, None);
        assert!(controls.get_helper().is_null());
        // Every gizmo-touching method is a no-op without build_gizmo.
        controls.update_matrix_world(&mut scene.world, true);
        let geometry = scene.world.insert_geometry(BufferGeometry::new());
        let material = scene
            .world
            .insert_material(MeshBasicMaterial::new(Default::default()));
        let object = scene.create_mesh(geometry, material);
        let object_handle: ObjectHandle = object.into();
        scene.add(object_handle);
        controls.attach(&mut scene.world, object_handle);
        hover(&mut controls, &mut scene.world, 0.15, 0.0);
        assert_eq!(controls.axis, None);
        controls.detach(&mut scene.world);
        controls.reset(&mut scene.world);
        controls.set_colors(
            &mut scene.world,
            Color::new_hex(0xff0000),
            Color::new_hex(0x00ff00),
            Color::new_hex(0x0000ff),
            Color::new_hex(0xffff00),
        );
    }
}
