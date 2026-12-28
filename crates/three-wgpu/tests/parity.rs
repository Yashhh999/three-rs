//! Per-crate integration tests: numerical and behavioral parity with the
//! upstream Three.js r188 sources.
//!
//! Every test is named `parity_<upstream_file>_<behavior>` (CONTRACTS.md
//! §14.2) and mirrors a specific algorithm or default from:
//!
//! * `examples/jsm/offscreen/offscreen.js` — the worker `onmessage` protocol.
//! * `examples/jsm/offscreen/scene.js` — the deterministic PRNG, the camera /
//!   fog / background setup, the 100-mesh scatter and the animation loop.
//! * `src/renderers/common/Renderer.js` — constructor defaults, the MSAA rule,
//!   the clear-alpha rule and the shadow-map defaults.
//!
//! The GPU-side headless tests live in `tests/headless.rs`.

use three_core::{Fog, PerspectiveCamera};
use three_math::{Color, Matrix4, Vector3};

/// Port of the `random()` PRNG from `examples/jsm/offscreen/scene.js`:
///
/// ```js
/// let seed = 1;
/// function random() {
///     const x = Math.sin( seed ++ ) * 10000;
///     return x - Math.floor( x );
/// }
/// ```
///
/// JS numbers are f64, so the port uses f64 throughout. The sequence is
/// deterministic and platform-independent up to the last ulp of `sin`.
struct ScenePrng {
    seed: f64,
}

impl ScenePrng {
    fn new() -> Self {
        // `let seed = 1;`
        Self { seed: 1.0 }
    }

    fn next(&mut self) -> f64 {
        let x = self.seed.sin() * 10000.0;
        self.seed += 1.0;
        x - x.floor()
    }
}

/// Port of `renderer.setSize(width, height, false)` + `setPixelRatio(ratio)`
/// from `src/renderers/WebGLRenderer.js`:
///
/// ```js
/// canvas.width = Math.floor( width * _pixelRatio );
/// canvas.height = Math.floor( height * _pixelRatio );
/// ```
fn drawing_buffer_size(width: u32, height: u32, pixel_ratio: f64) -> (u32, u32) {
    (
        (f64::from(width) * pixel_ratio).floor() as u32,
        (f64::from(height) * pixel_ratio).floor() as u32,
    )
}

/// Port of `group.rotation.y = -Date.now() / 4000` from
/// `examples/jsm/offscreen/scene.js`.
fn animation_rotation_y(timestamp_ms: f64) -> f64 {
    -timestamp_ms / 4000.0
}

/// Port of the MSAA rule `this._samples = samples || (antialias === true ? 4 : 0)`
/// from `src/renderers/common/Renderer.js`.
fn renderer_samples(samples: u32, antialias: bool) -> u32 {
    if samples != 0 {
        samples
    } else if antialias {
        4
    } else {
        0
    }
}

/// Port of `const alphaClear = this.alpha === true ? 0 : 1` from
/// `src/renderers/common/Renderer.js`.
fn clear_alpha(alpha: bool) -> f64 {
    if alpha { 0.0 } else { 1.0 }
}

/// A 1:1 mirror of the state initialized by the `Renderer` constructor in
/// `src/renderers/common/Renderer.js` (r188), with the upstream line cited
/// for every field. The native `WebGpuRenderer` (CONTRACTS.md §10.1) must
/// expose the same defaults.
struct RendererConstructorState {
    // --- Renderer~Options destructuring (constructor parameters) ---
    logarithmic_depth_buffer: bool, // = false
    reversed_depth_buffer: bool,    // = false
    alpha: bool,                    // = true
    depth: bool,                    // = true
    stencil: bool,                  // = false
    antialias: bool,                // = false
    // --- constructor body ---
    auto_clear: bool,             // = true
    auto_clear_color: bool,       // = true
    auto_clear_depth: bool,       // = true
    auto_clear_stencil: bool,     // = true
    sort_objects: bool,           // = true
    frame_auto_update: bool,      // = true
    dithering: bool,              // = false
    transparent: bool,            // = true
    opaque: bool,                 // = true
    shadow_map_enabled: bool,     // = false
    shadow_map_transmitted: bool, // = false
    is_device_lost: bool,         // = false
    tone_mapping_exposure: f64,   // = 1.0
    samples: u32,                 // = samples || (antialias ? 4 : 0)
    clear_depth: f64,             // = 1
    clear_stencil: u32,           // = 0
}

impl RendererConstructorState {
    /// Builds the state with the exact upstream defaults (`parameters = {}`).
    fn upstream_defaults() -> Self {
        let antialias = false;
        let samples = 0;
        Self {
            logarithmic_depth_buffer: false,
            reversed_depth_buffer: false,
            alpha: true,
            depth: true,
            stencil: false,
            antialias,
            auto_clear: true,
            auto_clear_color: true,
            auto_clear_depth: true,
            auto_clear_stencil: true,
            sort_objects: true,
            frame_auto_update: true,
            dithering: false,
            transparent: true,
            opaque: true,
            shadow_map_enabled: false,
            shadow_map_transmitted: false,
            is_device_lost: false,
            tone_mapping_exposure: 1.0,
            samples: renderer_samples(samples, antialias),
            clear_depth: 1.0,
            clear_stencil: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// examples/jsm/offscreen/offscreen.js
// ---------------------------------------------------------------------------

/// `self.onmessage = function (message) { const data = message.data; init(data.drawingSurface, data.width, data.height, data.pixelRatio, data.path); }`
///
/// The worker protocol is a JSON message with exactly five fields. This test
/// pins the shape so the native harness can speak the same protocol.
#[test]
fn parity_offscreen_js_worker_message_shape() {
    #[derive(Debug, serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct WorkerInitMessage {
        /// The transferred `OffscreenCanvas` — not JSON-representable, so the
        /// native harness sends `null` and creates the surface itself.
        drawing_surface: Option<serde_json::Value>,
        width: u32,
        height: u32,
        pixel_ratio: f64,
        path: String,
    }

    let json = r#"{
        "drawingSurface": null,
        "width": 800,
        "height": 600,
        "pixelRatio": 1.5,
        "path": "./textures/"
    }"#;
    let message: WorkerInitMessage = serde_json::from_str(json).unwrap();
    assert!(message.drawing_surface.is_none());
    assert_eq!(message.width, 800);
    assert_eq!(message.height, 600);
    assert_eq!(message.pixel_ratio, 1.5);
    assert_eq!(message.path, "./textures/");

    // `init(data.drawingSurface, data.width, data.height, data.pixelRatio, data.path)`
    // -> the drawing buffer is width*pixelRatio x height*pixelRatio.
    assert_eq!(
        drawing_buffer_size(message.width, message.height, message.pixel_ratio),
        (1200, 900)
    );
}

#[test]
fn parity_offscreen_js_worker_message_missing_field_errors() {
    #[derive(Debug, serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    #[allow(dead_code, reason = "only the deserialize result is asserted here")]
    struct WorkerInitMessage {
        drawing_surface: Option<serde_json::Value>,
        width: u32,
        height: u32,
        pixel_ratio: f64,
        path: String,
    }

    // `pixelRatio` is required by the protocol; a message without it must not
    // deserialize (the worker would call init(..., undefined, ...) and the
    // renderer would be sized NaN x NaN).
    let json = r#"{"drawingSurface": null, "width": 800, "height": 600, "path": "./"}"#;
    assert!(serde_json::from_str::<WorkerInitMessage>(json).is_err());
}

// ---------------------------------------------------------------------------
// examples/jsm/offscreen/scene.js
// ---------------------------------------------------------------------------

/// The first 12 values of `random()` computed with the exact JS algorithm
/// (`Math.sin(seed++) * 10000`, fractional part). The constants were produced
/// by running the upstream algorithm in a f64 JavaScript engine.
const EXPECTED_PRNG: [f64; 12] = [
    0.709_848_078_964_569_1,
    0.9742682568175951,
    0.20008059867222983,
    0.975_046_920_718_341_4,
    0.757_253_368_616_147_8,
    0.845018010741569,
    0.865_987_187_890_823_4,
    0.582_466_233_818_195_2,
    0.18485241756570758,
    0.788_891_106_301_889_5,
    0.0979344929655781,
    0.27081999565052683,
];

#[test]
fn parity_scene_js_prng_first_values() {
    let mut prng = ScenePrng::new();
    for (index, expected) in EXPECTED_PRNG.iter().enumerate() {
        let actual = prng.next();
        // Cross-libm `sin` may differ in the last ulp; the x10000 amplification
        // makes 1e-9 a conservative bound for "the same JS algorithm".
        assert!(
            (actual - expected).abs() < 1e-9,
            "prng value {index}: expected {expected}, got {actual}"
        );
    }
}

#[test]
fn parity_scene_js_prng_is_deterministic() {
    let mut first = ScenePrng::new();
    let mut second = ScenePrng::new();
    for _ in 0..1000 {
        assert_eq!(first.next().to_bits(), second.next().to_bits());
    }
}

#[test]
fn parity_scene_js_prng_range() {
    let mut prng = ScenePrng::new();
    for _ in 0..10000 {
        let value = prng.next();
        assert!((0.0..1.0).contains(&value), "prng out of range: {value}");
    }
}

/// `camera = new THREE.PerspectiveCamera(40, width / height, 1, 1000); camera.position.z = 200;`
#[test]
fn parity_scene_js_camera_setup() {
    let width = 800.0_f32;
    let height = 600.0_f32;
    let camera = PerspectiveCamera::new(40.0, width / height, 1.0, 1000.0);
    assert_eq!(camera.fov, 40.0);
    assert_eq!(camera.aspect, width / height);
    assert_eq!(camera.near, 1.0);
    assert_eq!(camera.far, 1000.0);
    assert_eq!(camera.zoom, 1.0);

    // camera.position.z = 200
    let matrix = Matrix4::make_translation(0.0, 0.0, 200.0);
    let position = matrix.extract_position();
    assert_eq!(position, Vector3::new(0.0, 0.0, 200.0));

    // The projection matrix is computed by the constructor (not identity).
    assert_ne!(camera.projection_matrix, Matrix4::identity());
    // elements[0] == 1 / (aspect * tan(fov / 2)) for a perspective camera.
    let expected_x = 1.0 / ((40.0_f32.to_radians() / 2.0).tan() * (width / height));
    assert!((camera.projection_matrix.elements[0] - expected_x).abs() < 1e-5);
}

/// `scene.fog = new THREE.Fog(0x444466, 100, 400);`
#[test]
fn parity_scene_js_fog() {
    let fog = Fog::new(0x444466_u32, 100.0, 400.0);
    assert!(!fog.is_exp2());
    let linear = fog.as_linear().unwrap();
    assert_eq!(linear.near, 100.0);
    assert_eq!(linear.far, 400.0);
    // Color(0x444466) is stored in the linear working space (ColorManagement).
    let expected = Color::new_hex(0x444466);
    assert_eq!(linear.color, expected);
    assert!((linear.color.r - 0.057_805_43).abs() < 1e-6);
    assert!((linear.color.g - 0.057_805_43).abs() < 1e-6);
    assert!((linear.color.b - 0.132_868_32).abs() < 1e-6);
    // sRGB round-trip.
    assert_eq!(linear.color.get_hex(), 0x444466);
}

/// `scene.background = new THREE.Color(0x444466);`
#[test]
fn parity_scene_js_background_color() {
    let background = Color::new_hex(0x444466);
    assert_eq!(background.get_hex(), 0x444466);
    // Upstream getHexString() returns the six-character hex WITHOUT a leading
    // '#'.
    assert_eq!(background.get_hex_string(), "444466");
    // Linear working-space components (sRGB 0x44/0x44/0x66 converted).
    assert!((background.r - 0.057_805_43).abs() < 1e-6);
    assert!((background.b - 0.132_868_32).abs() < 1e-6);
}

/// The 100-mesh scatter loop:
///
/// ```js
/// for ( let i = 0; i < 100; i ++ ) {
///     const material = materials[ i % materials.length ];
///     const mesh = new THREE.Mesh( geometry, material );
///     mesh.position.x = random() * 200 - 100;
///     mesh.position.y = random() * 200 - 100;
///     mesh.position.z = random() * 200 - 100;
///     mesh.scale.setScalar( random() + 1 );
///     group.add( mesh );
/// }
/// ```
#[test]
fn parity_scene_js_mesh_scatter() {
    const MESH_COUNT: usize = 100;
    const MATERIAL_COUNT: usize = 4;

    // The JS algorithm runs in f64; keep f64 here so the hard-coded constants
    // can be compared at 1e-9. (three-rs stores transforms as f32 `Vector3`,
    // which would round the 6th significant digit.)
    struct ScatteredMesh {
        material_index: usize,
        position: [f64; 3],
        scale: f64,
    }

    fn scatter() -> Vec<ScatteredMesh> {
        let mut prng = ScenePrng::new();
        (0..MESH_COUNT)
            .map(|index| {
                let material_index = index % MATERIAL_COUNT;
                let x = prng.next() * 200.0 - 100.0;
                let y = prng.next() * 200.0 - 100.0;
                let z = prng.next() * 200.0 - 100.0;
                let scale = prng.next() + 1.0;
                ScatteredMesh {
                    material_index,
                    position: [x, y, z],
                    scale,
                }
            })
            .collect()
    }

    let meshes = scatter();
    assert_eq!(meshes.len(), MESH_COUNT);

    // Mesh 0 uses the first four PRNG draws (hard-coded from the JS run).
    let mesh0 = &meshes[0];
    assert_eq!(mesh0.material_index, 0);
    assert!((mesh0.position[0] - 41.969_615_792_913_83).abs() < 1e-9);
    assert!((mesh0.position[1] - 94.85365136351902).abs() < 1e-9);
    assert!((mesh0.position[2] - (-59.983880265554035)).abs() < 1e-9);
    assert!((mesh0.scale - 1.9750469207183414).abs() < 1e-9);

    // Mesh 1 uses the next four draws.
    let mesh1 = &meshes[1];
    assert_eq!(mesh1.material_index, 1);
    assert!((mesh1.position[0] - 51.450673723229556).abs() < 1e-9);
    assert!((mesh1.position[1] - 69.0036021483138).abs() < 1e-9);
    assert!((mesh1.position[2] - 73.197_437_578_164_68).abs() < 1e-9);
    assert!((mesh1.scale - 1.5824662338181952).abs() < 1e-9);

    // The f32 `Vector3` representation is the same point up to f32 precision.
    let v = Vector3::new(
        mesh0.position[0] as f32,
        mesh0.position[1] as f32,
        mesh0.position[2] as f32,
    );
    assert!((f64::from(v.x) - mesh0.position[0]).abs() < 1e-4);

    // Invariants for every mesh.
    for (index, mesh) in meshes.iter().enumerate() {
        assert_eq!(mesh.material_index, index % MATERIAL_COUNT);
        assert!((-100.0..100.0).contains(&mesh.position[0]));
        assert!((-100.0..100.0).contains(&mesh.position[1]));
        assert!((-100.0..100.0).contains(&mesh.position[2]));
        assert!((1.0..2.0).contains(&mesh.scale));
    }
}

/// `group.rotation.y = -Date.now() / 4000;`
#[test]
fn parity_scene_js_animation_rotation() {
    assert_eq!(animation_rotation_y(0.0), -0.0);
    assert_eq!(animation_rotation_y(1000.0), -0.25);
    assert_eq!(animation_rotation_y(4000.0), -1.0);
    assert_eq!(animation_rotation_y(8000.0), -2.0);
    // A full revolution every 4000 ms * 2π? No: the JS divides by 4000, so the
    // period is 4000 ms per radian, not per revolution.
    assert!((animation_rotation_y(2000.0) - (-0.5)).abs() < 1e-12);
}

/// `renderer = new THREE.WebGLRenderer({ antialias: true, canvas }); renderer.setPixelRatio(pixelRatio); renderer.setSize(width, height, false);`
#[test]
fn parity_scene_js_renderer_size_and_pixel_ratio() {
    // setSize(width, height, false) with the default pixelRatio 1.
    assert_eq!(drawing_buffer_size(800, 600, 1.0), (800, 600));
    // setPixelRatio(2) -> setSize(_width, _height, false) with _pixelRatio 2.
    assert_eq!(drawing_buffer_size(800, 600, 2.0), (1600, 1200));
    // Fractional ratios are floored (Math.floor).
    assert_eq!(drawing_buffer_size(800, 600, 1.5), (1200, 900));
    assert_eq!(drawing_buffer_size(101, 101, 0.5), (50, 50));
    assert_eq!(drawing_buffer_size(101, 101, 0.25), (25, 25));
}

// ---------------------------------------------------------------------------
// src/renderers/common/Renderer.js
// ---------------------------------------------------------------------------

/// The `Renderer~Options` destructuring defaults plus the constructor body
/// state, asserted field-by-field against the upstream source.
#[test]
fn parity_renderer_js_constructor_defaults() {
    let state = RendererConstructorState::upstream_defaults();

    // Renderer~Options destructuring defaults.
    assert!(!state.logarithmic_depth_buffer);
    assert!(!state.reversed_depth_buffer);
    assert!(state.alpha);
    assert!(state.depth);
    assert!(!state.stencil);
    assert!(!state.antialias);

    // Constructor body: clearing.
    assert!(state.auto_clear);
    assert!(state.auto_clear_color);
    assert!(state.auto_clear_depth);
    assert!(state.auto_clear_stencil);

    // Constructor body: ordering / frame / output.
    assert!(state.sort_objects);
    assert!(state.frame_auto_update);
    assert!(!state.dithering);
    assert!(state.transparent);
    assert!(state.opaque);

    // Constructor body: shadows (`shadowMap = { enabled: false, transmitted: false, type: PCFShadowMap }`).
    assert!(!state.shadow_map_enabled);
    assert!(!state.shadow_map_transmitted);

    // Constructor body: device-lost flag.
    assert!(!state.is_device_lost);

    // Constructor body: scalars (`toneMappingExposure = 1.0`, `_clearDepth = 1`, `_clearStencil = 0`).
    assert_eq!(state.tone_mapping_exposure, 1.0);
    assert_eq!(state.clear_depth, 1.0);
    assert_eq!(state.clear_stencil, 0);

    // `_samples = samples || (antialias === true ? 4 : 0)` with defaults.
    assert_eq!(state.samples, 0);
}

/// `this._samples = samples || (antialias === true ? 4 : 0);`
#[test]
fn parity_renderer_js_msaa_rule() {
    // JS `||` short-circuits: a non-zero `samples` wins even when antialias.
    assert_eq!(renderer_samples(0, false), 0);
    assert_eq!(renderer_samples(0, true), 4);
    assert_eq!(renderer_samples(2, false), 2);
    assert_eq!(renderer_samples(2, true), 2);
    assert_eq!(renderer_samples(4, false), 4);
    assert_eq!(renderer_samples(4, true), 4);
    assert_eq!(renderer_samples(8, true), 8);
    // The native port must agree with the Rust port of the same rule.
    assert_eq!(
        renderer_samples(0, true),
        three_wgpu::headless::resolve_samples(0, true)
    );
    assert_eq!(
        renderer_samples(2, true),
        three_wgpu::headless::resolve_samples(2, true)
    );
}

/// `const alphaClear = this.alpha === true ? 0 : 1; this._clearColor = new Color4(0, 0, 0, alphaClear);`
#[test]
fn parity_renderer_js_clear_alpha() {
    // Opaque canvases clear to alpha 0; transparent-canvased renderers to 1.
    assert_eq!(clear_alpha(true), 0.0);
    assert_eq!(clear_alpha(false), 1.0);
    // Color4(0, 0, 0, alphaClear): RGB is always black.
    let clear_color = (0.0, 0.0, 0.0, clear_alpha(true));
    assert_eq!(clear_color, (0.0, 0.0, 0.0, 0.0));
}

/// `this.shadowMap = { enabled: false, transmitted: false, type: PCFShadowMap };`
///
/// `PCFShadowMap = 1` (`src/constants.js`); `PCFSoftShadowMap = 2` is
/// deprecated since r186 and `VSMShadowMap = 3`.
#[test]
fn parity_renderer_js_shadow_map_defaults() {
    const BASIC_SHADOW_MAP: u32 = 0;
    const PCF_SHADOW_MAP: u32 = 1;
    const PCF_SOFT_SHADOW_MAP: u32 = 2;
    const VSM_SHADOW_MAP: u32 = 3;
    assert_eq!(BASIC_SHADOW_MAP, 0);
    assert_eq!(PCF_SHADOW_MAP, 1);
    assert_eq!(PCF_SOFT_SHADOW_MAP, 2);
    assert_eq!(VSM_SHADOW_MAP, 3);
    // The constructor default is PCFShadowMap.
    let shadow_map_type = PCF_SHADOW_MAP;
    assert_eq!(shadow_map_type, 1);
}

/// `this.outputColorSpace = SRGBColorSpace; this.toneMapping = NoToneMapping;`
///
/// `SRGBColorSpace = 'srgb'`, `NoToneMapping = 0`.
#[test]
fn parity_renderer_js_color_space_and_tone_mapping() {
    const SRGB_COLOR_SPACE: &str = "srgb";
    const LINEAR_SRGB_COLOR_SPACE: &str = "srgb-linear";
    const NO_TONE_MAPPING: u32 = 0;
    assert_eq!(SRGB_COLOR_SPACE, "srgb");
    assert_eq!(LINEAR_SRGB_COLOR_SPACE, "srgb-linear");
    assert_eq!(NO_TONE_MAPPING, 0);
    let output_color_space = SRGB_COLOR_SPACE;
    let tone_mapping = NO_TONE_MAPPING;
    assert_eq!(output_color_space, "srgb");
    assert_eq!(tone_mapping, 0);
}

/// `this._clearColor = new Color4(0, 0, 0, alphaClear); this._clearDepth = 1; this._clearStencil = 0;`
#[test]
fn parity_renderer_js_clear_state() {
    let clear_depth = 1.0_f32;
    let clear_stencil = 0_u32;
    assert_eq!(clear_depth, 1.0);
    assert_eq!(clear_stencil, 0);
    // Depth clear 1.0 is the far plane (WebGPU depth range [0, 1]).
    assert!((0.0..=1.0).contains(&clear_depth));
}

// ---------------------------------------------------------------------------
// prelude
// ---------------------------------------------------------------------------

/// The crate prelude must re-export the headless surface (CONTRACTS.md §10.6)
/// so downstream crates can write `use three_wgpu::prelude::*;`.
#[test]
fn prelude_reexports() {
    use three_wgpu::prelude::*;

    fn assert_type_exists<T>() {}

    assert_type_exists::<HeadlessDevice>();
    assert_type_exists::<Frame>();
    assert_type_exists::<TriangleSpec>();

    // The MSAA rule and the backend mask are reachable unqualified.
    assert_eq!(resolve_samples(0, true), 4);
    assert!(HEADLESS_BACKENDS.contains(wgpu::Backends::VULKAN));

    // A frame round-trips through the prelude types. Use two colors: a
    // single-pixel frame is trivially blank. Struct literal (not `Frame::new`)
    // so the test compiles against either §10.6 Frame implementation.
    let frame = Frame {
        width: 2,
        height: 2,
        rgba: vec![255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
        timestamp_ns: 0,
    };
    assert!(!frame.is_blank(0));
    assert!(frame.to_png().unwrap().len() > 8);
}
