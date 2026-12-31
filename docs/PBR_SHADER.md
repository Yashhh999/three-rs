# The three-rs PBR shader

This documents the metallic-roughness shading model implemented in
`crates/three-wgpu/src/renderer.rs` (`MAIN_SHADER_WGSL` and
`STORAGE_SHADER_WGSL`), ported from Three.js r188
(`src/renderers/shaders/ShaderChunk/lights_physical_pars_fragment.glsl.js`).

## Uniform layout

```wgsl
struct MaterialUniform {
    color : vec4<f32>,              // rgb = base colour, a = opacity
    emissive : vec4<f32>,           // rgb = emissive radiance (colour * intensity)
    roughness_metalness : vec2<f32>,// x = roughness, y = metalness
    opacity_alpha_test : vec2<f32>, // x = opacity, y = alpha test
    shading : vec4<f32>,            // x = unlit flag, y = env-map intensity
}

struct LightUniform {
    ambient : f32,          // ambient intensity (summed from AmbientLights)
    key_intensity : f32,    // strongest DirectionalLight intensity
    fill_intensity : f32,   // HemisphereLight intensity * 0.5
    _pad : f32,
    key_direction : vec3<f32>,  // normalized, toward the key light
    fill_direction : vec3<f32>,
    key_color : vec3<f32>,
    fill_color : vec3<f32>,
    ambient_color : vec3<f32>,
}
```

`LightUniform` is 96 bytes (4 floats + 5 vec3, each vec3 padded to 16). The
CPU mirror is `LightUniform` in `renderer.rs` (`bytemuck::Pod`,
`#[repr(C, align(16))]`).

## The BRDF

The key difference from the old Lambert shader is the **1/π factor**. Three.js
uses physically-based lighting: irradiance is multiplied by the Lambertian
BRDF `diffuseColor / π`. The old shader omitted the `1/π`, making every
surface ~3.14× too bright. This was the dominant source of the visual-parity
gap (MAE 67 → 16 on the instanced scenes).

```wgsl
const RECIPROCAL_PI : f32 = 0.3183098861837907;

fn distribution_ggx(n, h, roughness) -> f32 {   // GGX normal distribution
    let a = roughness * roughness;
    let a2 = a * a;
    let ndh = max(dot(n, h), 0.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn geometry_schlick_ggx(ndotx, roughness) -> f32 {  // Smith G1
    let r = roughness + 1.0;
    let k = r * r / 8.0;
    return ndotx / (ndotx * (1.0 - k) + k);
}

fn geometry_smith(n, v, l, roughness) -> f32 {      // Smith G
    return G1(dot(n,v)) * G1(dot(n,l));
}

fn fresnel_schlick(cos_theta, f0) -> vec3<f32> {    // Schlick Fresnel
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0);
}
```

Per light (Three.js `RE_Direct`):

```wgsl
fn direct_pbr(n, v, l, light_color, diffuse_color, f0, roughness, ndotv) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l + v);
    let d = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let f = fresnel_schlick(max(dot(v, h), 0.0), f0);
    // BRDF_GGX = D*G*F / (4*NdotL*NdotV + eps); irradiance = NdotL * lightColor
    let spec = d * g * f * ndotl / (4.0 * ndotl * ndotv + 0.0001);
    let irradiance = light_color * ndotl;
    return diffuse_color * irradiance * RECIPROCAL_PI + spec * light_color;
}
```

Fragment main:

```wgsl
let base = material.color.rgb * object.color.rgb * tex.rgb;
if (material.shading.x > 0.5) { return vec4(base, alpha); }   // MeshBasicMaterial
let metallic = clamp(material.roughness_metalness.y, 0.0, 1.0);
let roughness = max(material.roughness_metalness.x, 0.0525);  // avoid div-by-zero
let diffuse_color = base * (1.0 - metallic);
let f0 = mix(vec3(0.04), base, vec3(metallic));               // dielectric vs metal
let ndotv = max(dot(n, v), 0.0);

// Indirect diffuse (ambient light)
var lit = diffuse_color * (light.ambient_color * light.ambient) * RECIPROCAL_PI;
// Direct key + fill
lit += direct_pbr(n, v, normalize(light.key_direction), light.key_color * light.key_intensity, ...);
lit += direct_pbr(n, v, normalize(light.fill_direction), light.fill_color * light.fill_intensity, ...);
// Emissive (map sampled at UV; white fallback when absent)
let emissive_tex = textureSample(emissive_map, emissive_sampler, input.uv);
lit += material.emissive.rgb * emissive_tex.rgb;
```

## Material parameters

`make_material_uniform` downcasts the arena material handle:

| Material | roughness | metalness | emissive | unlit |
| --- | --- | --- | --- | --- |
| `MeshStandardMaterial` | `parameters.roughness` | `parameters.metalness` | `emissive * emissive_intensity` | 0 |
| `MeshPhysicalMaterial` | `parameters.roughness` | `parameters.metalness` | `emissive * emissive_intensity` | 0 |
| `MeshBasicMaterial` | 1.0 | 0.0 | black | 1 |
| other | 1.0 | 0.0 | black | 0 |

## Light sync

`sync_light_uniform_from_scene` derives the global uniform from the scene
lights (Three.js parity: the scene lights drive the lighting, not renderer
defaults):

- **Ambient**: summed `AmbientLight.intensity`; hemisphere lights contribute
  `intensity * 0.5` to ambient and `intensity * 0.5` to fill.
- **Key**: the strongest `DirectionalLight.intensity`; direction =
  `normalize(lightWorldPosition - targetWorldPosition)` (the arena payload has
  no target field, so the target is the world origin; a light at the origin
  falls back to the historical `(0.5, 1, 0.75)` direction).
- **Fill**: hemisphere intensity; white when no hemisphere light.
- When the scene has no directional light, only the ambient term is
  overridden (point/spot-lit scenes keep the default key/fill).

## Storage path

The storage shader forwards `roughness_metalness`, `shading`, `emissive` and
`alpha_test` as vertex varyings from the per-draw `DrawObject` record, so
multi-draw-indirect batches shade with the correct per-draw material. The
alpha uses `input.base_color.a` (per-draw object × material × instance
colour), not the slot-0 uniforms.

## Environment map / IBL

The texture bind group (group 1 main / group 2 storage) carries four texture
slots, all always present:

| Binding | Resource | Fallback |
| --- | --- | --- |
| 0 / 1 | `base_color` + sampler | 1×1 white |
| 2 / 3 | `env_map` + sampler (prefiltered equirect) | 1×1 black |
| 4 / 5 | `emissive_map` + sampler | 1×1 white |

The cache key is the composite `(base_color, env_map, emissive_map)` handle
triple, each validated by `(version, uuid)`. The env map is uploaded with a
full GPU-prefiltered mip chain (`MipmapGenerator`, per-level 2×2 box blit);
the fragment shader samples it for diffuse irradiance (normal direction, max
LOD) and specular radiance (reflection vector, `LOD = roughness · maxLod`),
gated on `shading.y > 0.0`. The emissive map is a level-0 upload sampled at
the fragment UV.

## Known limitations

- Scalar material parameters only: normal/occlusion/metalness/roughness
  **maps** are not sampled (DamagedHelmet uses them). Emissive and
  environment maps *are* sampled.
- `MeshPhysicalMaterial` extras (clearcoat, sheen, transmission, iridescence)
  are ignored; only the standard metallic-roughness parameters are read.
- No importance-sampled IBL; envMap sampling is a box-filtered prefiltered
  mip chain (see `docs/RELEASE_NOTES_v0.10.0.md`).
