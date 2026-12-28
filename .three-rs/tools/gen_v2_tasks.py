#!/usr/bin/env python3
"""Generate .three-rs/TASKS/v2_agent_XX.json for the v0.2.0 upgrade."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = os.path.join(HERE, "..", "TASKS")
REF = r"C:\Users\gupta\AppData\Local\Temp\threejs-ref"
os.makedirs(TASKS, exist_ok=True)

AGENTS = []


def add(aid, crate, title, files, upstream, contracts, tests, loc, depends, notes, wave):
    AGENTS.append({
        "id": aid, "name": title, "crate": crate, "wave": wave,
        "status": "pending",
        "owned_files": files,
        "upstream_refs": [os.path.join(REF, u).replace("\\", "/") for u in upstream],
        "required_contracts": contracts,
        "acceptance_tests": tests,
        "estimated_loc": loc,
        "depends_on": depends,
        "notes": notes,
        "env": "CARGO_TARGET_DIR=/tmp/three-rs-agent-%02d" % aid,
    })


# ---- Agents 01-06: three-animation & three-materials ----
add(1, "three-animation", "anim-mixer-send-sync",
    ["crates/three-animation/src/animation_mixer.rs"],
    ["src/animation/AnimationMixer.js", "src/animation/PropertyMixer.js"],
    ["AnimationMixer", "Send + Sync", "arena/handle-driven"],
    ["mixer_send_sync", "mixer_update", "mixer_clip_action"],
    2000, [], ["Refactor Rc<RefCell<MixerInner>> to arena/handle-driven Send+Sync."], 1)
add(2, "three-animation", "anim-uuid-migration",
    ["crates/three-animation/src/animation_clip.rs", "crates/three-animation/src/skeleton.rs"],
    ["src/animation/AnimationClip.js", "src/objects/Skeleton.js"],
    ["AnimationClip", "uuid::Uuid"],
    ["clip_uuid_is_uuid", "skeleton_uuid_is_uuid"],
    800, [], ["Switch String ids to uuid::Uuid v4."], 1)
add(3, "three-materials", "mat-depth-shadow-defaults",
    ["crates/three-materials/src/mesh_depth.rs", "crates/three-materials/src/shadow_material.rs"],
    ["src/materials/MeshDepthMaterial.js", "src/materials/ShadowMaterial.js"],
    ["MeshDepthMaterial", "ShadowMaterial", "BasicDepthPacking"],
    ["depth_packing_basic", "shadow_opacity_one"],
    400, [], ["Align depth_packing=BasicDepthPacking, ShadowMaterial opacity=1.0 with upstream."], 1)
add(4, "three-materials", "mat-pmrem-hdr",
    ["crates/three-materials/src/texture.rs", "crates/three-materials/src/prelude.rs"],
    ["src/textures/Texture.js", "src/extras/PMREMGenerator.js"],
    ["Texture", "PMREM", "mipmap generation"],
    ["pmrem_generate", "hdr_mipmap"],
    1500, [], ["Add PMREM / HDR texture mipmap generation."], 1)
add(5, "three-materials", "mat-normal-map-type",
    ["crates/three-materials/src/mesh_standard.rs", "crates/three-materials/src/mesh_physical.rs"],
    ["src/materials/MeshStandardMaterial.js", "src/materials/MeshPhysicalMaterial.js"],
    ["NormalMapType", "normal_map_type"],
    ["normal_map_type_enum"],
    400, [], ["Standardize normal_map_type as NormalMapType enum."], 1)
add(6, "three-animation", "anim-interpolate-mode",
    ["crates/three-animation/src/keyframe_track.rs", "crates/three-animation/src/interpolant.rs"],
    ["src/animation/KeyframeTrack.js"],
    ["InterpolateMode", "InterpolationMode"],
    ["interpolate_mode_unified"],
    600, [], ["Unify InterpolateMode/InterpolationMode naming."], 1)

# ---- Agents 07-18: three-tsl (full PBR/IBL WGSL) ----
tsl_common = ["src/nodes/functions/BSDF/", "src/nodes/functions/PhysicalLightingModel.js"]
add(7, "three-tsl", "tsl-brdf-ggx",
    ["crates/three-tsl/src/pbr_nodes.rs"],
    ["src/nodes/functions/BSDF/BRDF_Lambert.js", "src/nodes/functions/BSDF/BRDF_GGX.js"],
    ["brdf_ggx", "d_ggx", "v_ggx_smith", "f_schlick"],
    ["brdf_ggx_validates", "brdf_lambert_validates"],
    2000, [], ["Full Cook-Torrance GGX specular BRDF."], 1)
add(8, "three-tsl", "tsl-ibl-pmrem",
    ["crates/three-tsl/src/pbr_nodes.rs"],
    ["src/nodes/functions/IBL.js", "src/nodes/pmrem/"],
    ["ibl", "pmrem", "split-sum"],
    ["ibl_validates", "pmrem_validates"],
    2000, [], ["Split-sum IBL environment maps (PMREM)."], 1)
add(9, "three-tsl", "tsl-clearcoat",
    ["crates/three-tsl/src/pbr_nodes.rs"],
    ["src/nodes/functions/BSDF/BRDF_Clearcoat.js"],
    ["clearcoat", "clearcoat_roughness"],
    ["clearcoat_validates"],
    1200, [], ["Clearcoat lobe."], 1)
add(10, "three-tsl", "tsl-transmission",
    ["crates/three-tsl/src/pbr_nodes.rs"],
    ["src/nodes/functions/BSDF/BRDF_Transmission.js"],
    ["transmission", "volume_attenuation"],
    ["transmission_validates"],
    1200, [], ["Transmission + volume attenuation."], 1)
add(11, "three-tsl", "tsl-sheen-iridescence",
    ["crates/three-tsl/src/pbr_nodes.rs"],
    ["src/nodes/functions/BSDF/BRDF_Sheen.js"],
    ["sheen", "iridescence", "anisotropy"],
    ["sheen_validates", "iridescence_validates"],
    1500, [], ["Sheen, iridescence, anisotropy lobes."], 1)
add(12, "three-tsl", "tsl-shadow-sampling",
    ["crates/three-tsl/src/lighting_nodes.rs"],
    ["src/nodes/lighting/ShadowNode.js", "src/nodes/lighting/PointShadowNode.js"],
    ["shadow_sampling", "cascaded_shadow"],
    ["shadow_sampling_validates", "cascaded_shadow_validates"],
    1500, [], ["Cascaded shadow sampling."], 1)
add(13, "three-tsl", "tsl-fog-exp2",
    ["crates/three-tsl/src/fog_nodes.rs"],
    ["src/nodes/fog/Fog.js", "src/nodes/fog/FogExp2.js"],
    ["fog", "fog_exp2"],
    ["fog_validates", "fog_exp2_validates"],
    800, [], ["Fog + FogExp2 node emitters."], 1)
add(14, "three-tsl", "tsl-tonemapping-aces",
    ["crates/three-tsl/src/tonemapping_nodes.rs"],
    ["src/nodes/display/ToneMappingNode.js", "src/nodes/display/ToneMappingFunctions.js"],
    ["tone_mapping", "aces_filmic", "agx", "neutral"],
    ["tonemapping_aces_validates", "tonemapping_agx_validates"],
    1500, [], ["ACES Filmic, AgX, Neutral, Reinhard tone mapping."], 1)
add(15, "three-tsl", "tsl-lighting-direct",
    ["crates/three-tsl/src/lighting_nodes.rs"],
    ["src/nodes/lighting/DirectionalLightNode.js", "src/nodes/lighting/PointLightNode.js", "src/nodes/lighting/SpotLightNode.js"],
    ["directional_light", "point_light", "spot_light"],
    ["lighting_direct_validates"],
    1500, [], ["Direct lighting nodes."], 1)
add(16, "three-tsl", "tsl-lighting-hemi-rect",
    ["crates/three-tsl/src/lighting_nodes.rs"],
    ["src/nodes/lighting/HemisphereLightNode.js", "src/nodes/lighting/RectAreaLightNode.js"],
    ["hemisphere_light", "rect_area_light", "ltc"],
    ["lighting_hemi_validates", "lighting_rect_validates"],
    1200, [], ["Hemisphere + RectArea (LTC) lighting."], 1)
add(17, "three-tsl", "tsl-skinning-morph",
    ["crates/three-tsl/src/skinning_nodes.rs"],
    ["src/nodes/accessors/Skinning.js", "src/nodes/accessors/Morph.js"],
    ["skinning", "morph"],
    ["skinning_validates", "morph_validates"],
    1200, [], ["Skinning + morph node emitters."], 1)
add(18, "three-tsl", "tsl-validation-suite",
    ["crates/three-tsl/tests/wgsl_validation.rs", "crates/three-tsl/src/validate.rs"],
    ["src/nodes/"],
    ["validate_wgsl", "naga"],
    ["all_shaders_validate", "no_duplicate_bindings"],
    1000, [], ["100% WGSL validation with naga."], 1)

# ---- Agents 19-28: three-wgpu ----
add(19, "three-wgpu", "wgpu-winit-surface",
    ["crates/three-wgpu/src/window.rs", "crates/three-wgpu/src/lib.rs"],
    ["src/renderers/webgpu/WebGPURenderer.js"],
    ["WindowedRenderer", "wgpu::Surface", "swapchain"],
    ["window_create", "window_resize", "window_render"],
    2500, [], ["winit window + Surface swapchain + resize."], 2)
add(20, "three-wgpu", "wgpu-postprocessing-graph",
    ["crates/three-wgpu/src/postprocessing.rs"],
    ["src/renderers/common/PostProcessing.js"],
    ["EffectComposer", "multi-pass"],
    ["postprocessing_graph"],
    2000, [], ["Multi-pass post-processing graph."], 2)
add(21, "three-wgpu", "wgpu-multidraw-indirect",
    ["crates/three-wgpu/src/render_list.rs", "crates/three-wgpu/src/renderer.rs"],
    ["src/renderers/common/RenderList.js"],
    ["MULTI_DRAW_INDIRECT", "instanced batching"],
    ["multidraw_indirect", "instanced_batch"],
    1800, [], ["Instanced multi-draw-indirect batching."], 2)
add(22, "three-wgpu", "wgpu-cascaded-shadows",
    ["crates/three-wgpu/src/shadow_pass.rs"],
    ["src/renderers/webgl/WebGLShadowMap.js", "examples/jsm/csm/CSMShadowNode.js"],
    ["cascaded shadow", "CSM"],
    ["cascaded_shadow_render"],
    2000, [], ["Cascaded shadow atlas rendering."], 2)
add(23, "three-wgpu", "wgpu-hdr-tonemapping",
    ["crates/three-wgpu/src/renderer.rs", "crates/three-wgpu/src/render_target.rs"],
    ["src/renderers/common/PostProcessing.js"],
    ["HDR", "tone mapping"],
    ["hdr_tonemapping"],
    1500, [], ["HDR tone mapping (ACES, AgX, Neutral, Reinhard)."], 2)
add(24, "three-wgpu", "wgpu-msaa-resolve",
    ["crates/three-wgpu/src/msaa.rs", "crates/three-wgpu/src/render_target.rs"],
    ["src/renderers/common/PostProcessing.js"],
    ["MSAA", "resolve"],
    ["msaa_resolve"],
    1000, [], ["MSAA resolve."], 2)
add(25, "three-wgpu", "wgpu-render-target-pingpong",
    ["crates/three-wgpu/src/render_target.rs"],
    ["src/renderers/common/RenderContext.js"],
    ["RenderTarget", "ping-pong"],
    ["render_target_pingpong"],
    1000, [], ["Render target ping-ponging."], 2)
add(26, "three-wgpu", "wgpu-bindgroup-cache",
    ["crates/three-wgpu/src/bind_group_cache.rs", "crates/three-wgpu/src/pipeline_cache.rs"],
    ["src/renderers/common/BindGroup.js", "src/renderers/common/Pipelines.js"],
    ["BindGroupCache", "PipelineCache"],
    ["bindgroup_cache_hit", "pipeline_cache_hit"],
    1000, [], ["Bind group + pipeline caching."], 2)
add(27, "three-wgpu", "wgpu-window-input",
    ["crates/three-wgpu/src/window.rs"],
    ["src/renderers/webgpu/WebGPURenderer.js"],
    ["winit events", "input"],
    ["window_input"],
    1200, [], ["winit event handling."], 2)
add(28, "three-wgpu", "wgpu-headless-verification",
    ["crates/three-wgpu/src/headless.rs", "crates/three-wgpu/tests/headless.rs"],
    ["examples/jsm/offscreen/"],
    ["HeadlessDevice", "Frame", "deterministic"],
    ["headless_deterministic", "headless_non_blank"],
    1200, [], ["Headless offscreen verification."], 2)

# ---- Agents 29-36: three-loaders ----
add(29, "three-loaders", "load-gltf-extensions",
    ["crates/three-loaders/src/gltf_loader.rs"],
    ["examples/jsm/loaders/GLTFLoader.js"],
    ["GLTFLoader", "KHR_materials_pbrSpecularGlossiness", "KHR_materials_transmission"],
    ["gltf_extensions"],
    2000, [], ["Full glTF PBR extensions."], 2)
add(30, "three-loaders", "load-gltf-skinning-morph",
    ["crates/three-loaders/src/gltf_loader.rs"],
    ["examples/jsm/loaders/GLTFLoader.js"],
    ["skins", "morph targets"],
    ["gltf_skins", "gltf_morph"],
    1500, [], ["glTF skinning + morph targets."], 2)
add(31, "three-loaders", "load-gltf-buffers",
    ["crates/three-loaders/src/gltf_loader.rs"],
    ["examples/jsm/loaders/GLTFLoader.js"],
    ["embedded buffers", "external buffers"],
    ["gltf_embedded", "gltf_external"],
    1200, [], ["Embedded + external buffers."], 2)
add(32, "three-loaders", "load-fbx-binary",
    ["crates/three-loaders/src/fbx_loader.rs"],
    ["examples/jsm/loaders/FBXLoader.js"],
    ["FBX binary", "zlib"],
    ["fbx_binary"],
    1500, [], ["FBX binary parser."], 2)
add(33, "three-loaders", "load-fbx-ascii",
    ["crates/three-loaders/src/fbx_loader.rs"],
    ["examples/jsm/loaders/FBXLoader.js"],
    ["FBX ASCII"],
    ["fbx_ascii"],
    1000, [], ["FBX ASCII parser."], 2)
add(34, "three-loaders", "load-rgbeloader",
    ["crates/three-loaders/src/hdr_loader.rs"],
    ["examples/jsm/loaders/RGBELoader.js", "examples/jsm/loaders/HDRLoader.js"],
    ["RGBE", "HDR"],
    ["rgbe_decode"],
    800, [], ["RGBE HDR decoding."], 2)
add(35, "three-loaders", "load-exrloader",
    ["crates/three-loaders/src/exr_loader.rs"],
    ["examples/jsm/loaders/EXRLoader.js"],
    ["EXR", "half float"],
    ["exr_decode"],
    1000, [], ["EXR HDR decoding."], 2)
add(36, "three-loaders", "load-obj-mtl",
    ["crates/three-loaders/src/obj_loader.rs"],
    ["examples/jsm/loaders/OBJLoader.js", "examples/jsm/loaders/MTLLoader.js"],
    ["OBJLoader", "MTLLoader"],
    ["obj_parse", "mtl_parse"],
    1000, [], ["OBJ + MTL full spec."], 2)

# ---- Agents 37-42: three-addons ----
add(37, "three-addons", "addons-winit-events",
    ["crates/three-addons/src/winit_events.rs", "crates/three-addons/src/lib.rs"],
    ["examples/jsm/controls/OrbitControls.js"],
    ["winit events", "InputEvent"],
    ["winit_event_adapter"],
    1500, [], ["winit event adapters."], 2)
add(38, "three-addons", "addons-orbit-controls",
    ["crates/three-addons/src/orbit_controls.rs"],
    ["examples/jsm/controls/OrbitControls.js"],
    ["OrbitControls"],
    ["orbit_full"],
    1500, [], ["Full OrbitControls."], 2)
add(39, "three-addons", "addons-transform-controls",
    ["crates/three-addons/src/transform_controls.rs", "crates/three-addons/src/lib.rs"],
    ["examples/jsm/controls/TransformControls.js"],
    ["TransformControls"],
    ["transform_controls"],
    2000, [], ["TransformControls."], 2)
add(40, "three-addons", "addons-postprocessing",
    ["crates/three-addons/src/effect_composer.rs", "crates/three-addons/src/bloom_pass.rs", "crates/three-addons/src/ssao_pass.rs", "crates/three-addons/src/smaa_pass.rs", "crates/three-addons/src/output_pass.rs"],
    ["examples/jsm/postprocessing/"],
    ["EffectComposer", "UnrealBloomPass", "SSAOPass", "SMAAPass", "OutputPass"],
    ["postprocessing_passes"],
    3000, [], ["Full post-processing passes."], 2)
add(41, "three-addons", "addons-room-environment",
    ["crates/three-addons/src/environments/room_environment.rs"],
    ["examples/jsm/environments/RoomEnvironment.js"],
    ["RoomEnvironment", "IBL"],
    ["room_environment"],
    1000, [], ["RoomEnvironment IBL generator."], 2)
add(42, "three-addons", "addons-fly-controls",
    ["crates/three-addons/src/fly_controls.rs", "crates/three-addons/src/trackball_controls.rs"],
    ["examples/jsm/controls/FlyControls.js", "examples/jsm/controls/TrackballControls.js"],
    ["FlyControls", "TrackballControls"],
    ["fly_controls", "trackball_controls"],
    1200, [], ["Fly + Trackball controls."], 2)

# ---- Agents 43-46: three-cuda ----
add(43, "three-cuda", "cuda-kernels-skinning",
    ["crates/three-cuda/src/kernels.rs"],
    [],
    ["skinning", "sm_89", "cudarc"],
    ["cuda_skinning"],
    1500, [], ["Batched skinning kernel."], 2)
add(44, "three-cuda", "cuda-kernels-morph",
    ["crates/three-cuda/src/kernels.rs"],
    [],
    ["morph", "sm_89"],
    ["cuda_morph"],
    1000, [], ["Morph-target blending kernel."], 2)
add(45, "three-cuda", "cuda-kernels-instancing",
    ["crates/three-cuda/src/kernels.rs"],
    [],
    ["instancing", "100k", "sm_89"],
    ["cuda_instancing"],
    1200, [], ["100k-instance transform kernel."], 2)
add(46, "three-cuda", "cuda-interop-vulkan",
    ["crates/three-cuda/src/interop.rs", "crates/three-cuda/src/backend.rs"],
    [],
    ["VK_KHR_external_memory_fd", "cudarc", "zero-copy"],
    ["cuda_interop"],
    1500, [], ["Zero-copy Vulkan-CUDA interop."], 2)

# ---- Agents 47-50: examples (15 scenes, ~4 per agent) ----
EXAMPLES = [
    "damaged_helmet_gltf", "pbr_spheres_ibl", "instanced_cubes_100k",
    "skinned_animation", "cascaded_shadows", "bloom_postprocessing",
    "fog_tonemapping", "morph_targets", "raycaster_picking", "text_geometry",
    "points_particles", "lines_dashed", "cube_camera_refraction",
    "room_environment", "headless_triangle",
]
example_groups = {
    47: EXAMPLES[0:4],
    48: EXAMPLES[4:8],
    49: EXAMPLES[8:12],
    50: EXAMPLES[12:15],
}
for aid, exs in example_groups.items():
    files = [f"examples/{ex}.rs" for ex in exs]
    tests = [f"example_{ex}_headless" for ex in exs]
    add(aid, "three-addons", f"examples-batch-{aid}",
        files, [], ["example", "headless", "winit"], tests,
        800 * len(exs), [],
        [f"Reference scenes: {', '.join(exs)}. Dual interactive (winit) + --headless PNG."], 3)

PROMPT = """You are **Subagent {id}/50** upgrading `three-rs` to **v0.2.0**.
1. Read `.three-rs/CONTRACTS.md` and `.three-rs/TASKS/v2_agent_{id}.json`.
2. Compare against `C:\\Users\\gupta\\AppData\\Local\\Temp\\threejs-ref\\` for 1:1 parity with Three.js r188.
3. Edit ONLY your assigned files. Set `CARGO_TARGET_DIR=/tmp/three-rs-agent-{id}` when running cargo to avoid target lock contention.
4. Ensure zero rustc/clippy warnings and complete tests before finishing.
"""

for a in AGENTS:
    a["dispatch_prompt"] = PROMPT.format(id=a["id"])
    path = os.path.join(TASKS, f"v2_agent_{a['id']:02d}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(a, fh, indent=2)
        fh.write("\n")

print(f"wrote {len(AGENTS)} v2 task specs")
by_crate = {}
for a in AGENTS:
    by_crate.setdefault(a["crate"], []).append(a["id"])
for c, ids in by_crate.items():
    print(f"  {c}: {ids}")
