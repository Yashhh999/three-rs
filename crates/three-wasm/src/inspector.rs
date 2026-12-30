//! Inspector drawer data: hierarchy tree, scene statistics, material list
//! (base-color swatches + texture resolutions) and animation clip state.
//!
//! Everything is serialised to a single JSON document consumed by
//! `docs/index.html`. The walk is read-only and panic-free: stale handles /
//! missing attributes are skipped.

use std::collections::HashMap;

use serde_json::{json, Value};
use three_core::{
    CameraKind, LightKind, MaterialHandle, MeshHandle, ObjectHandle, ObjectKind, Scene,
    TextureHandle, World,
};
use three_geometries::{BufferGeometry, InstancedBufferGeometry};
use three_materials::{
    CubeTexture, DataTexture, MeshBasicMaterial, MeshLambertMaterial, MeshPhongMaterial,
    MeshPhysicalMaterial, MeshStandardMaterial, Texture,
};
use three_math::Color;

use crate::overlay::{linear_to_srgb, ModeMaterials, RenderMode};
use crate::scenes::AnimationState;

/// Renderer counters surfaced in the inspector's stats section.
#[derive(Clone, Copy, Default)]
pub struct InspectorStats {
    /// Draw calls of the last rendered frame.
    pub draw_calls: u32,
    /// Triangles of the last rendered frame.
    pub triangles: u32,
    /// Cached geometry resources.
    pub geometries: u32,
    /// Cached texture resources.
    pub textures: u32,
    /// Cached shader programs.
    pub programs: u32,
}

/// A material entry in the inspector list.
struct MaterialEntry {
    /// Type name (`MeshStandardMaterial`, ...).
    type_name: String,
    /// Material name (empty when unnamed).
    name: String,
    /// Base-color swatch (`#rrggbb`, sRGB).
    color: String,
    /// Texture slots with their resolutions.
    textures: Vec<Value>,
}

/// Builds the inspector JSON document for the active scene.
#[must_use]
pub fn inspector_json(
    scene: &Scene,
    stats: &InspectorStats,
    animation: Option<&AnimationState>,
    mode: RenderMode,
    mode_materials: &ModeMaterials,
    scene_name: &str,
    model_name: &str,
) -> String {
    let world = &scene.world;

    // --- hierarchy + per-mesh statistics --------------------------------
    let mut nodes: Vec<Value> = Vec::new();
    let mut mesh_count = 0u32;
    let mut triangle_count = 0u64;
    let mut material_indices: HashMap<usize, usize> = HashMap::new();
    let mut materials: Vec<MaterialEntry> = Vec::new();

    let root = scene.root();
    let mut stack: Vec<(ObjectHandle, Option<usize>, usize)> = vec![(root, None, 0)];
    while let Some((handle, parent, depth)) = stack.pop() {
        let Some(object) = world.object(handle) else {
            continue;
        };
        for child in object.children.iter().rev() {
            stack.push((*child, Some(handle.index()), depth + 1));
        }

        let (kind_label, mesh_triangles, material_opt) = match object.kind {
            ObjectKind::Mesh(mesh_handle) => {
                mesh_count += 1;
                let triangles = mesh_triangles(world, mesh_handle);
                triangle_count += u64::from(triangles);
                let current = mesh_material(world, mesh_handle);
                let material = mode_materials.resolve(mesh_handle, current);
                let index = material_list_index(
                    world,
                    &mut material_indices,
                    &mut materials,
                    material,
                );
                ("mesh", triangles, Some(index))
            }
            ObjectKind::Group => ("group", 0, None),
            ObjectKind::Camera(camera_handle) => {
                let label = world
                    .cameras
                    .get_handle(camera_handle.get())
                    .map_or("camera", |camera| match camera.kind {
                        CameraKind::Perspective { .. } => "perspective",
                        CameraKind::Orthographic { .. } => "orthographic",
                        CameraKind::Array => "array",
                        CameraKind::Cube { .. } => "cube",
                    });
                (label, 0, None)
            }
            ObjectKind::Light(light_handle) => {
                let label = world
                    .lights
                    .get_handle(light_handle.get())
                    .map_or("light", |light| match light.kind {
                        LightKind::Ambient => "ambient",
                        LightKind::Hemisphere => "hemisphere",
                        LightKind::Directional => "directional",
                        LightKind::Point => "point",
                        LightKind::Spot => "spot",
                        LightKind::RectArea => "rectarea",
                        LightKind::LightProbe => "probe",
                    });
                (label, 0, None)
            }
            ObjectKind::Bone => ("bone", 0, None),
            ObjectKind::SkeletonRoot(_) => ("skeleton", 0, None),
            ObjectKind::Other => ("object", 0, None),
        };
        let name = if object.name.is_empty() {
            format!("{} {}", kind_label, handle.index())
        } else {
            object.name.clone()
        };
        nodes.push(json!({
            "i": handle.index(),
            "p": parent,
            "d": depth,
            "n": name,
            "k": kind_label,
            "v": object.visible,
            "t": mesh_triangles,
            "m": material_opt,
        }));
    }

    // --- animation -------------------------------------------------------
    let animations = animation.map(|state| {
        let clips: Vec<Value> = (0..state.clip_count())
            .map(|index| {
                json!({
                    "name": state.clip_name(index).unwrap_or("clip"),
                    "duration": state.clip_duration(index).unwrap_or(0.0),
                })
            })
            .collect();
        json!({
            "count": state.clip_count(),
            "clips": clips,
            "active": state.active_clip(),
            "playing": state.playing(),
            "time": state.time(),
            "duration": state.duration(),
        })
    });

    let material_values: Vec<Value> = materials
        .iter()
        .map(|material| {
            json!({
                "type": material.type_name,
                "name": material.name,
                "color": material.color,
                "textures": material.textures,
            })
        })
        .collect();

    json!({
        "scene": scene_name,
        "model": model_name,
        "mode": mode.name(),
        "modeId": mode.as_u32(),
        "stats": {
            "nodes": nodes.len(),
            "meshes": mesh_count,
            "triangles": triangle_count,
            "materials": materials.len(),
            "drawCalls": stats.draw_calls,
            "frameTriangles": stats.triangles,
            "geometries": stats.geometries,
            "textures": stats.textures,
            "programs": stats.programs,
        },
        "nodes": nodes,
        "materials": material_values,
        "animations": animations,
    })
    .to_string()
}

/// Resolves a mesh's material handle (the original when a mode swap is active).
fn mesh_material(world: &World, mesh_handle: MeshHandle) -> MaterialHandle {
    world
        .mesh(mesh_handle)
        .map(|mesh| mesh.material)
        .unwrap_or(MaterialHandle::NULL)
}

/// Triangle count of a mesh (draw range × instances).
fn mesh_triangles(world: &World, mesh_handle: MeshHandle) -> u32 {
    let Some(mesh) = world.mesh(mesh_handle) else {
        return 0;
    };
    let instances = mesh.instance_count.max(1);
    let Some(geometry) = geometry_view(world, mesh.geometry) else {
        return 0;
    };
    let draw_count = geometry.draw_count();
    let (start, count) = geometry.draw_range();
    let count = if count == u32::MAX {
        draw_count.saturating_sub(start)
    } else {
        count.min(draw_count.saturating_sub(start))
    };
    count / 3 * instances
}

/// The base `BufferGeometry` of either supported geometry resource type.
fn geometry_view(world: &World, handle: three_core::GeometryHandle) -> Option<&BufferGeometry> {
    if let Some(geometry) = world.geometry::<BufferGeometry>(handle) {
        return Some(geometry);
    }
    world
        .geometry::<InstancedBufferGeometry>(handle)
        .map(|geometry| &geometry.geometry)
}

/// Deduplicates materials and returns the list index for `handle`.
fn material_list_index(
    world: &World,
    indices: &mut HashMap<usize, usize>,
    materials: &mut Vec<MaterialEntry>,
    handle: MaterialHandle,
) -> usize {
    if let Some(&index) = indices.get(&handle.index()) {
        return index;
    }
    let entry = material_entry(world, handle);
    let index = materials.len();
    materials.push(entry);
    indices.insert(handle.index(), index);
    index
}

/// Reads a material's type, name, base color and texture slots.
fn material_entry(world: &World, handle: MaterialHandle) -> MaterialEntry {
    if let Some(material) = world.material::<MeshStandardMaterial>(handle) {
        return standard_entry("MeshStandardMaterial", &material.name, material.parameters.color, world, &[
            ("map", material.parameters.map),
            ("normalMap", material.parameters.normal_map),
            ("roughnessMap", material.parameters.roughness_map),
            ("metalnessMap", material.parameters.metalness_map),
            ("aoMap", material.parameters.ao_map),
            ("emissiveMap", material.parameters.emissive_map),
            ("alphaMap", material.parameters.alpha_map),
        ]);
    }
    if let Some(material) = world.material::<MeshPhysicalMaterial>(handle) {
        return standard_entry("MeshPhysicalMaterial", &material.name, material.parameters.color, world, &[
            ("map", material.parameters.map),
            ("normalMap", material.parameters.normal_map),
            ("roughnessMap", material.parameters.roughness_map),
            ("metalnessMap", material.parameters.metalness_map),
            ("aoMap", material.parameters.ao_map),
            ("emissiveMap", material.parameters.emissive_map),
            ("alphaMap", material.parameters.alpha_map),
        ]);
    }
    if let Some(material) = world.material::<MeshBasicMaterial>(handle) {
        return standard_entry("MeshBasicMaterial", &material.name, material.parameters.color, world, &[
            ("map", material.parameters.map),
            ("aoMap", material.parameters.ao_map),
            ("alphaMap", material.parameters.alpha_map),
            ("lightMap", material.parameters.light_map),
            ("specularMap", material.parameters.specular_map),
            ("envMap", material.parameters.env_map),
        ]);
    }
    if let Some(material) = world.material::<MeshLambertMaterial>(handle) {
        return standard_entry("MeshLambertMaterial", &material.name, material.parameters.color, world, &[
            ("map", material.parameters.map),
            ("normalMap", material.parameters.normal_map),
            ("aoMap", material.parameters.ao_map),
            ("emissiveMap", material.parameters.emissive_map),
            ("alphaMap", material.parameters.alpha_map),
            ("lightMap", material.parameters.light_map),
            ("envMap", material.parameters.env_map),
        ]);
    }
    if let Some(material) = world.material::<MeshPhongMaterial>(handle) {
        return standard_entry("MeshPhongMaterial", &material.name, material.parameters.color, world, &[
            ("map", material.parameters.map),
            ("normalMap", material.parameters.normal_map),
            ("aoMap", material.parameters.ao_map),
            ("emissiveMap", material.parameters.emissive_map),
            ("alphaMap", material.parameters.alpha_map),
            ("specularMap", material.parameters.specular_map),
            ("envMap", material.parameters.env_map),
        ]);
    }
    // Unmapped material type: keep the handle visible with a neutral swatch.
    MaterialEntry {
        type_name: "Material".to_string(),
        name: String::new(),
        color: "#ffffff".to_string(),
        textures: Vec::new(),
    }
}

/// Builds a material entry from a colour + texture slot list.
fn standard_entry(
    type_name: &str,
    name: &str,
    color: Color,
    world: &World,
    slots: &[(&str, Option<TextureHandle>)],
) -> MaterialEntry {
    MaterialEntry {
        type_name: type_name.to_string(),
        name: name.to_string(),
        color: color_hex(color),
        textures: texture_slots(world, slots),
    }
}

/// Resolves texture slots to `{ slot, width, height }` entries.
fn texture_slots(world: &World, slots: &[(&str, Option<TextureHandle>)]) -> Vec<Value> {
    let mut textures = Vec::new();
    for (slot, handle) in slots {
        let Some(handle) = handle else {
            continue;
        };
        let (width, height) = texture_size(world, *handle);
        if width == 0 || height == 0 {
            continue;
        }
        textures.push(json!({ "slot": slot, "width": width, "height": height }));
    }
    textures
}

/// Texture resolution (`0, 0` when the payload has no intrinsic size).
fn texture_size(world: &World, handle: TextureHandle) -> (u32, u32) {
    if let Some(texture) = world.texture::<Texture>(handle) {
        let (width, height, _) = texture.image().size();
        if width > 0 && height > 0 {
            return (width, height);
        }
        let (width, height, _) = texture.source.data.size();
        if width > 0 && height > 0 {
            return (width, height);
        }
    }
    if let Some(texture) = world.texture::<DataTexture>(handle) {
        return (texture.width, texture.height);
    }
    if let Some(texture) = world.texture::<CubeTexture>(handle) {
        if let Some(image) = texture.images.first() {
            return (image.width(), image.height());
        }
    }
    (0, 0)
}

/// Linear-light `Color` → `#rrggbb` sRGB swatch.
fn color_hex(color: Color) -> String {
    let channel = |component: f32| {
        (linear_to_srgb(component).clamp(0.0, 1.0) * 255.0).round() as u8
    };
    format!(
        "#{:02x}{:02x}{:02x}",
        channel(color.r),
        channel(color.g),
        channel(color.b)
    )
}
