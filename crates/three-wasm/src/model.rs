//! glTF / GLB model loading and auto-framing for the browser demo.
//!
//! [`load_model`] parses an in-memory glTF 2.0 asset (JSON or GLB) with
//! [`GltfLoader::parse`] and wraps the resulting [`Scene`] in a [`BuiltScene`]
//! whose orbit rig frames the model:
//!
//! 1. every mesh's world-space bounding box is accumulated,
//! 2. the whole model is reparented under a single group that is uniformly
//!    scaled so its longest axis spans ~2 world units and translated so its
//!    centre sits at the origin,
//! 3. the perspective camera is placed on the orbit rig to fit the bounding
//!    sphere (aspect-aware), and the shared key/fill/rim light rig is added,
//! 4. every animation clip is kept for looping playback in the model view
//!    (see [`AnimationState`]); the inspector exposes them for selection.
//!
//! The mesh / triangle / material counts are returned for the HUD. Parsing is
//! panic-free: malformed assets return a human-readable `Err` instead of
//! panicking.

use std::collections::HashSet;

use three_core::{Background, MaterialHandle, MeshHandle, ObjectKind};
use three_geometries::BufferGeometry;
use three_loaders::gltf_loader::GltfLoader;
use three_math::{Box3, Color, Vector3};

use crate::scenes::{AnimationState, BuiltScene, Rig, add_lights, make_camera};

/// The longest axis of a loaded model spans this many world units.
const MODEL_SPAN: f32 = 2.0;
/// Camera field of view (degrees) for the model view.
const MODEL_FOV: f32 = 50.0;
/// Extra margin between the model and the frustum edge.
const FRAME_MARGIN: f32 = 1.35;

/// Mesh / triangle / material counts for a loaded model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelStats {
    /// Number of mesh objects in the loaded scene.
    pub meshes: u32,
    /// Number of triangles (indexed or non-indexed, multiplied by instances).
    pub triangles: u32,
    /// Number of distinct materials referenced by the meshes.
    pub materials: u32,
}

/// Parses `bytes` (glTF JSON or GLB) into a camera-framed [`BuiltScene`].
///
/// Returns the scene plus its [`ModelStats`], or a human-readable error string
/// when the asset is malformed / unsupported. Never panics.
pub fn load_model(
    bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<(BuiltScene, ModelStats), String> {
    let mut document = GltfLoader::new()
        .parse(bytes)
        .map_err(|error| format!("{error}"))?;
    if document.scenes.is_empty() {
        return Err("the glTF asset contains no scenes".to_string());
    }
    let index = document.scene.min(document.scenes.len() - 1);
    // Keep the animation clips: the model view plays the first one, looped.
    // Track targets are resolved against the scene graph below, once the
    // model has been reparented under its `Model` group.
    let animations = std::mem::take(&mut document.animations);
    let mut scene = document
        .scenes
        .into_iter()
        .nth(index)
        .ok_or_else(|| "the glTF asset contains no scenes".to_string())?;

    // --- statistics + world-space bounds --------------------------------
    scene.update_matrix_world(true);
    let root = scene.root();
    let mut mesh_handles: Vec<MeshHandle> = Vec::new();
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(mesh) = object.kind {
            mesh_handles.push(mesh);
        }
    });
    if mesh_handles.is_empty() {
        return Err("the glTF asset contains no meshes".to_string());
    }

    let mut stats = ModelStats::default();
    let mut materials: HashSet<MaterialHandle> = HashSet::new();
    let mut bounds = Box3::new(
        Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        Vector3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    );
    let mut has_bounds = false;
    for mesh_handle in &mesh_handles {
        let mesh = scene.mesh(*mesh_handle);
        stats.meshes += 1;
        materials.insert(mesh.material);
        let instances = mesh.instance_count.max(1);
        let geometry_handle = mesh.geometry;
        // Ensure a bounding box exists (the loader usually computes one).
        let needs_box = scene
            .world
            .geometry::<BufferGeometry>(geometry_handle)
            .is_some_and(|geometry| geometry.bounding_box.is_none());
        if needs_box {
            if let Some(geometry) = scene.world.geometry_mut::<BufferGeometry>(geometry_handle) {
                geometry.compute_bounding_box();
            }
        }
        let Some(geometry) = scene.world.geometry::<BufferGeometry>(geometry_handle) else {
            continue;
        };
        stats.triangles = stats
            .triangles
            .saturating_add(geometry.draw_count() / 3 * instances);
        if let Some(box_) = &geometry.bounding_box {
            let matrix = scene.object((*mesh_handle).into()).matrix_world;
            let mut world_box = *box_;
            world_box.apply_matrix4(&matrix);
            bounds.union(&world_box);
            has_bounds = true;
        }
    }
    stats.materials = materials.len() as u32;
    if !has_bounds {
        return Err("the glTF asset contains no renderable geometry".to_string());
    }

    // --- auto-centre + auto-scale ---------------------------------------
    let mut center = Vector3::new(0.0, 0.0, 0.0);
    bounds.get_center(&mut center);
    let mut size = Vector3::new(0.0, 0.0, 0.0);
    bounds.get_size(&mut size);
    let max_dim = size.x.max(size.y).max(size.z);
    if !max_dim.is_finite() || max_dim <= 0.0 {
        return Err("the glTF asset has an invalid bounding box".to_string());
    }
    let scale = MODEL_SPAN / max_dim;

    // Reparent every top-level node under a single group so the whole model
    // can be scaled / translated as one unit.
    let model_root = scene.create_group();
    scene.object_mut(model_root).name = "Model".to_string();
    let top_level = scene.object(root).children.clone();
    for child in top_level {
        scene.add_child(model_root, child);
    }
    scene.add(model_root);
    scene.set_scale(model_root, scale, scale, scale);
    scene.set_position(
        model_root,
        -scale * center.x,
        -scale * center.y,
        -scale * center.z,
    );

    // --- camera + lights ------------------------------------------------
    let aspect = width as f32 / height as f32;
    // Bounding-sphere radius: half the bounding-box diagonal (centre → farthest
    // corner), matching Three.js `Box3::getBoundingSphere`. Half the longest
    // axis would under-frame flat / corner-heavy models whose corners stick out
    // past the inscribed sphere.
    let radius = 0.5 * size.length() * scale;
    let half_fov = MODEL_FOV.to_radians() * 0.5;
    let vertical = radius / half_fov.tan();
    let horizontal = radius / (half_fov.tan() * aspect);
    let distance = vertical.max(horizontal) * FRAME_MARGIN;
    let rig = Rig {
        yaw: 0.6,
        pitch: 0.42,
        distance: distance.clamp(2.0, 120.0),
        target: Vector3::new(0.0, 0.0, 0.0),
    };
    scene.background = Some(Background::Color(Color::new_hex(0x0b_0b_14)));
    add_lights(&mut scene, false);
    let camera = make_camera(&mut scene, &rig, aspect, MODEL_FOV);

    // --- animation -------------------------------------------------------
    // Keep every clip: the inspector exposes a clip selector and the model
    // view plays the active one, looped. Track targets are resolved to node
    // handles now that the graph is final.
    let animation = if animations.is_empty() {
        None
    } else {
        Some(AnimationState::new(animations, &scene))
    };

    Ok((
        BuiltScene {
            scene,
            camera,
            rig,
            morph: None,
            animation,
        },
        stats,
    ))
}

/// Formats [`ModelStats`] for the HUD (`"3 meshes · 1.2k tris · 2 mats"`).
#[must_use]
pub fn format_stats(stats: &ModelStats) -> String {
    let triangles = if stats.triangles >= 1000 {
        format!("{:.1}k", stats.triangles as f64 / 1000.0)
    } else {
        stats.triangles.to_string()
    };
    format!(
        "{} meshes · {} tris · {} mats",
        stats.meshes, triangles, stats.materials
    )
}
