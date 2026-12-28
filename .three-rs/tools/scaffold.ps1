#!/usr/bin/env pwsh
# three-rs scaffold - creates the frozen module skeleton for every crate.
# Idempotent: existing files are never overwritten.
# Run from anywhere:  powershell -NoProfile -ExecutionPolicy Bypass -File .three-rs/tools/scaffold.ps1
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location $root

$modules = [ordered]@{
    'three-math' = @(
        'box2','box3','color','color_management','cylindrical','euler','frustum',
        'frustum_array','interpolant','line3','math_utils','matrix2','matrix3',
        'matrix4','plane','prelude','quaternion','ray','sphere','spherical',
        'spherical_harmonics3','triangle','vector2','vector3','vector4'
    )
    'three-core' = @(
        'array_camera','camera','clock','constants','cube_camera','event','handle',
        'layers','object3d','orthographic_camera','perspective_camera','prelude',
        'raycaster','scene','world'
    )
    'three-geometries' = @(
        'attributes','box_geometry','buffer_attribute','buffer_geometry',
        'capsule_geometry','circle_geometry','cone_geometry','cylinder_geometry',
        'dodecahedron_geometry','edges_geometry','extrude_geometry',
        'icosahedron_geometry','instanced_buffer_geometry','lathe_geometry',
        'normals_geometry','octahedron_geometry','plane_geometry','polyhedron_geometry',
        'prelude','ring_geometry','shape','sphere_geometry','tetrahedron_geometry',
        'torus_geometry','torus_knot_geometry','tube_geometry','wireframe_geometry'
    )
    'three-materials' = @(
        'canvas_texture','cube_texture','data_texture','line_dashed_material',
        'line_material','material','mesh_basic','mesh_depth','mesh_distance',
        'mesh_lambert','mesh_matcap','mesh_normal','mesh_phong','mesh_physical',
        'mesh_standard','mesh_toon','points_material','prelude','raw_shader_material',
        'shader_material','shadow_material','sprite_material','texture',
        'texture_source','video_texture'
    )
    'three-lights' = @(
        'ambient_light','directional_light','directional_shadow','hemisphere_light',
        'light','light_probe','point_light','point_shadow','prelude','rect_area_light',
        'shadow','shadow_map','spot_light','spot_shadow'
    )
    'three-animation' = @(
        'animation_action','animation_clip','animation_mixer','animation_object_group',
        'bone','interpolant','keyframe_track','morph_targets','prelude','skeleton',
        'skinned_mesh'
    )
    'three-tsl' = @(
        'accessors','context','fog_nodes','lighting_nodes','math_nodes','node',
        'pbr_nodes','prelude','skinning_nodes','tonemapping_nodes','types','validate',
        'wgsl'
    )
    'three-wgpu' = @(
        'bind_group_cache','bind_groups','buffer','device','headless','msaa',
        'pipeline_cache','prelude','render_list','render_target','renderer',
        'shadow_pass','shader','texture','uniform'
    )
    'three-loaders' = @(
        'cache','exr_loader','file_loader','fbx_loader','hdr_loader','image_loader',
        'loader','obj_loader','ply_loader','prelude','stl_loader','texture_loader'
    )
    'three-addons' = @(
        'arrow_helper','axes_helper','bloom_pass','box_helper','effect_composer',
        'face_normals_helper','fly_controls','fxaa_pass','grid_helper',
        'headless_harness','mask_pass','orbit_controls','output_pass','png_exporter',
        'prelude','render_pass','ssao_pass','smaa_pass','shader_pass','skeleton_helper',
        'trackball_controls','vertex_normals_helper','pointer_lock_controls'
    )
}

$created = 0
foreach ($crateName in $modules.Keys) {
    $srcDir = Join-Path $root 'crates' | Join-Path -ChildPath "$crateName\src"
    if (-not (Test-Path $srcDir)) { New-Item -ItemType Directory -Force -Path $srcDir | Out-Null }
    foreach ($m in $modules[$crateName]) {
        $file = Join-Path $srcDir "$m.rs"
        if (-not (Test-Path $file)) {
            $body = '//! ' + $crateName + ' ' + $m + ' - TODO: implement (see .three-rs/TASKS/agent_*.json).' + "`r`n"
            [System.IO.File]::WriteAllText($file, $body)
            $created++
        }
    }
}

# --- three-addons/environments is a directory module ---
$envDir = Join-Path $root 'crates\three-addons\src\environments'
if (-not (Test-Path $envDir)) { New-Item -ItemType Directory -Force -Path $envDir | Out-Null }
$envMod = Join-Path $envDir 'mod.rs'
if (-not (Test-Path $envMod)) {
    $envBody = '//! Environment generators (upstream examples/jsm/environments/*).' + "`r`n`r`n" + 'pub mod room_environment;' + "`r`n`r`n" + 'pub use room_environment::*;' + "`r`n"
    [System.IO.File]::WriteAllText($envMod, $envBody)
    $created++
}
$envRoom = Join-Path $envDir 'room_environment.rs'
if (-not (Test-Path $envRoom)) {
    [System.IO.File]::WriteAllText($envRoom, '//! RoomEnvironment - TODO: implement.' + "`r`n")
    $created++
}

# --- document the VERSION constants (missing_docs lint) ---
$old = 'pub const VERSION: &str = env!("CARGO_PKG_VERSION");'
$new = '/// Crate version, mirroring the upstream package.json version.' + "`r`n" + $old
Get-ChildItem -Path (Join-Path $root 'crates') -Filter 'lib.rs' -Recurse | ForEach-Object {
    $p = $_.FullName
    $c = [System.IO.File]::ReadAllText($p)
    if ($c.Contains($old)) { [System.IO.File]::WriteAllText($p, $c.Replace($old, $new)) }
}

Pop-Location
Write-Host "scaffold: created $created module files under $root"
