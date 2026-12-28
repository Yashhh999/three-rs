# three-rs — FROZEN CONTRACTS

**This document is the single source of truth for cross-crate APIs.** No subagent
may change a signature defined here without filing a contract-amendment request
to the Lead Orchestrator (edit `.three-rs/JOURNAL.md` with a `CONTRACT-AMENDMENT`
entry and wait for approval).

Reference implementation: `C:\Users\gupta\AppData\Local\Temp\threejs-ref` (Three.js **r188**, `package.json` version `0.188.0`).
All paths below are relative to the `three-rs/` workspace root.

---

## 0. Non-negotiable principles

1. **No `Rc<RefCell<T>>`, no `Arc<Mutex<T>>` in the scene graph.** Mutation is
   always explicit through `&mut World`. The borrow checker is an ally.
2. **No re-implementation of `wgpu`, `glam`, `naga`, `gltf`, `image`.** They are
   workspace dependencies. We rewrite *Three.js engine logic* on top of them.
3. **Every mathematical value type is `#[repr(C)]`, `Copy`, `bytemuck::Pod`,
   `bytemuck::Zeroable`.** Zero-copy GPU upload is a hard requirement.
4. **Every WGSL string emitted by `three-tsl` is validated with
   `naga::front::wgsl::parse_str` + `naga::valid::Validator` in a unit test.**
5. **Numerical parity with the JavaScript source**, including its quirks. When
   the JS does `1e-6` comparisons, we do `1e-6` comparisons.
6. **Idiomatic `snake_case` Rust** with Three.js-shaped method names
   (`apply_matrix4`, `make_perspective`, `intersect_triangle`).
7. **`#![deny(unsafe_code)]` at workspace level.** No `unsafe` without a
   `// SAFETY:` comment and a JOURNAL entry.
8. **Zero warnings.** `cargo clippy --workspace -- -D warnings` must pass.

---

## 1. Workspace & crate dependency graph

```
three-math            (glam, bytemuck, num-traits, rayon, thiserror, smallvec)
   ▲
three-core            (three-math, slotmap, bytemuck, glam, thiserror, rayon,
   ▲                    hashbrown, smallvec, parking_lot, num-traits)
   ├── three-geometries   (+ bytemuck, glam, rayon, smallvec, num-traits)
   ├── three-materials    (+ bytemuck, glam, image, serde, serde_json, half, smallvec)
   ├── three-lights       (+ bytemuck, glam, serde, smallvec, num-traits)
   ├── three-animation    (+ bytemuck, glam, rayon, smallvec, num-traits)
   ├── three-tsl          (+ naga, bytemuck, glam, smallvec, hashbrown)
   ├── three-wgpu         (+ wgpu, naga, pollster, anyhow, image, png, log, tracing)
   ├── three-loaders      (+ gltf, exr, png, half, log, anyhow)
   └── three-addons       (+ wgpu, image, png, anyhow, all above)
```

**A crate may only depend on crates above it in this graph.** `three-tsl`
depends on `three-math` only. `three-materials` does **not** depend on
`three-tsl`: `ShaderMaterial` stores WGSL source strings + `UniformDecl`s, and
`three-tsl` is the compiler that *produces* those strings. This keeps the
dependency graph acyclic and lets Wave 1 (materials) and Wave 2 (tsl) proceed
independently.

### 1.1 Root `Cargo.toml`

* Workspace `members` = the 10 crates under `crates/`.
* `[workspace.package]` version `0.1.0`, edition `2024`, rust-version `1.85`.
* `[workspace.lints.rust]` `unsafe_code = "deny"`, `missing_docs = "warn"`.
* `[workspace.lints.clippy]` `all = "warn"`, `pedantic = "warn"`.
* `[workspace.lints.cargo]` `unused_dependencies = "allow"` (Wave 0 scaffold
  only — **remove in Wave 4** once every dependency is consumed).

### 1.2 Crate `lib.rs` conventions

* Every crate has `pub const VERSION: &str = env!("CARGO_PKG_VERSION");`.
* Every module is declared `pub mod x;` **and** re-exported `pub use x::*;` from
  `lib.rs`. The re-exports are **frozen** — do not remove them.
* `pub mod prelude;` re-exports the most-used types for `use three_math::prelude::*`.
* Integration tests live in `crates/<crate>/tests/`, never in `src/`.

---

## 2. Handle & Arena conventions (`three-core/src/handle.rs`, `world.rs`)

### 2.1 `Handle`

```rust
/// A dense, generational index into an `Arena<T>`.
/// `index` is the SoA array index; `generation` prevents ABA reuse.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
#[repr(C)]
pub struct Handle {
    pub index: u32,
    pub generation: u32,
}

impl Handle {
    pub const NULL: Handle = Handle { index: u32::MAX, generation: 0 };
    pub const fn new(index: u32, generation: u32) -> Self;
    pub const fn index(self) -> usize;          // == self.index as usize
    pub const fn is_null(self) -> bool;         // self == Handle::NULL
}
```

**Typed handles** are newtype wrappers, never raw `Handle`:

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct ObjectHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct MeshHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CameraHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct LightHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct GeometryHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct MaterialHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TextureHandle(pub Handle);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SkeletonHandle(pub Handle);
```

Each typed handle exposes `fn get(self) -> Handle`, `fn from_handle(h: Handle) -> Self`,
`fn is_null(self) -> bool`, and `impl From<Handle>`.

### 2.2 `Arena<T>`

```rust
pub struct Arena<T> {
    slots: Vec<Slot<T>>,   // Slot<T> { value: Option<T>, generation: u32 }
    free: Vec<u32>,        // recycled dense indices
    len: usize,            // live element count
}

impl<T> Arena<T> {
    pub fn new() -> Self;
    pub fn with_capacity(cap: usize) -> Self;
    pub fn insert(&mut self, value: T) -> u32;      // returns dense index
    pub fn remove(&mut self, index: u32) -> Option<T>;
    pub fn get(&self, index: u32) -> Option<&T>;
    pub fn get_mut(&mut self, index: u32) -> Option<&mut T>;
    pub fn contains(&self, index: u32) -> bool;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)>;
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u32, &mut T)>;
    pub fn clear(&mut self);
    pub fn reserve(&mut self, additional: usize);
}
```

**Dense indices are stable across removals** (free list reuse), which is what makes
the SoA hot arrays valid. Generation is tracked in `Slot<T>` and exposed through
the typed handles; `Arena::get` validates generation.

### 2.3 Type-erased resources

```rust
// three-core/src/resource.rs
pub trait Resource: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}
impl<T: 'static + Send + Sync> Resource for T { /* ... */ }
```

`World` stores `Arena<Box<dyn Resource>>` for geometries, materials and textures.
Typed access is via downcast:

```rust
impl World {
    pub fn insert_geometry<G: 'static + Send + Sync>(&mut self, g: G) -> GeometryHandle;
    pub fn geometry<G: 'static>(&self, h: GeometryHandle) -> Option<&G>;
    pub fn geometry_mut<G: 'static>(&mut self, h: GeometryHandle) -> Option<&mut G>;
    // ... same shape for materials / textures
}
```

---

## 3. Scene graph (`three-core`)

### 3.1 `Object3D`

```rust
pub struct Object3D {
    pub name: String,
    pub parent: Option<ObjectHandle>,
    pub children: Vec<ObjectHandle>,
    pub position: Vector3,
    pub quaternion: Quaternion,
    pub scale: Vector3,
    pub matrix: Matrix4,            // local
    pub matrix_world: Matrix4,      // world
    pub matrix_auto_update: bool,   // default true
    pub matrix_world_needs_update: bool,
    pub visible: bool,              // default true
    pub layers: Layers,             // default Layers::all()
    pub render_order: i32,          // default 0
    pub frustum_culled: bool,       // default true
    pub up: Vector3,                // default UNIT_Y
    pub kind: ObjectKind,
}

pub enum ObjectKind {
    Group,
    Mesh(MeshHandle),
    Camera(CameraHandle),
    Light(LightHandle),
    Bone,
    SkeletonRoot(SkeletonHandle),
    Other,
}
```

`Object3D` is **AoS** inside `Arena<Object3D>` (graph traversal is pointer-chasing
by nature); the renderer's hot loops use the SoA arrays below.

### 3.2 `World` — SoA hot arrays

```rust
pub struct World {
    pub objects: Arena<Object3D>,
    pub meshes: Arena<Mesh>,
    pub cameras: Arena<Camera>,
    pub lights: Arena<Light>,
    pub geometries: Arena<Box<dyn Resource>>,
    pub materials: Arena<Box<dyn Resource>>,
    pub textures: Arena<Box<dyn Resource>>,

    // --- SoA hot arrays, indexed by ObjectHandle.index() ---
    pub world_matrices: Vec<Matrix4>,      // len == objects capacity
    pub bounding_spheres: Vec<Sphere>,
    pub dirty: Vec<DirtyFlags>,
    pub visible: Vec<bool>,
}

bitflags! {
    pub struct DirtyFlags: u8 {
        const NONE = 0;
        const LOCAL = 1 << 0;
        const WORLD = 1 << 1;
        const BOUNDS = 1 << 2;
        const VISIBILITY = 1 << 3;
    }
}
```

### 3.3 `Scene`

```rust
pub struct Scene {
    pub world: World,
    pub background: Option<Background>,   // Color | Texture | CubeTexture
    pub environment: Option<TextureHandle>,
    pub fog: Option<Fog>,                 // Fog | FogExp2
    pub override_material: Option<MaterialHandle>,
    pub auto_update: bool,                // default true
}

impl Scene {
    pub fn new() -> Self;
    pub fn root(&self) -> ObjectHandle;              // the scene itself
    pub fn add(&mut self, object: ObjectHandle) -> ObjectHandle;
    pub fn remove(&mut self, object: ObjectHandle) -> Option<ObjectHandle>;
    pub fn clear(&mut self);
    pub fn object(&self, h: ObjectHandle) -> &Object3D;
    pub fn object_mut(&mut self, h: ObjectHandle) -> &mut Object3D;
    pub fn get_object_by_name(&self, name: &str) -> Option<ObjectHandle>;
    pub fn traverse(&self, root: ObjectHandle, f: &mut dyn FnMut(&Object3D));
    pub fn traverse_mut(&mut self, root: ObjectHandle, f: &mut dyn FnMut(&mut Object3D));
    pub fn update_matrix_world(&mut self, force: bool);
    pub fn create_mesh(&mut self, geometry: GeometryHandle, material: MaterialHandle) -> MeshHandle;
    pub fn create_camera(&mut self) -> CameraHandle;
    pub fn create_light(&mut self) -> LightHandle;
    pub fn create_group(&mut self) -> ObjectHandle;
    pub fn mesh(&self, h: MeshHandle) -> &Mesh;
    pub fn mesh_mut(&mut self, h: MeshHandle) -> &mut Mesh;
}
```

**Ergonomic builder** (required by the spec):

```rust
// scene.add(mesh) — MeshHandle implicitly converts to ObjectHandle
impl From<MeshHandle> for ObjectHandle;
impl From<CameraHandle> for ObjectHandle;
impl From<LightHandle> for ObjectHandle;

// mesh.set_position(...) / mesh.set_scale(...) / mesh.set_rotation(...)
impl Scene {
    pub fn set_position(&mut self, h: impl Into<ObjectHandle>, x: f32, y: f32, z: f32);
    pub fn set_scale(&mut self, h: impl Into<ObjectHandle>, x: f32, y: f32, z: f32);
    pub fn look_at(&mut self, h: impl Into<ObjectHandle>, target: Vector3);
}
```

### 3.4 `Layers`

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Layers { pub mask: u32 }   // 32 layers, bit 0 == layer 0
impl Layers {
    pub const ALL: Layers = Layers { mask: u32::MAX };
    pub fn new() -> Self;             // mask = 1 << 0
    pub fn set(&mut self, channel: u32);
    pub fn enable(&mut self, channel: u32);
    pub fn enable_all(&mut self);
    pub fn toggle(&mut self, channel: u32);
    pub fn disable(&mut self, channel: u32);
    pub fn disable_all(&mut self);
    pub fn test(&self, other: &Layers) -> bool;   // mask & other.mask != 0
    pub fn is_enabled(&self, channel: u32) -> bool;
}
```

### 3.5 `Mesh`, `Camera`, `Light`

```rust
pub struct Mesh {
    pub geometry: GeometryHandle,
    pub material: MaterialHandle,
    pub morph_target_influences: Vec<f32>,
    pub morph_target_dictionary: HashHashMap<String, u32>,
    pub skeleton: Option<SkeletonHandle>,
    pub bind_matrix: Matrix4,
    pub bind_matrix_inverse: Matrix4,
    pub draw_range: (u32, u32),       // start, count
    pub instance_count: u32,          // 0 == not instanced
}

pub struct Camera {
    pub kind: CameraKind,
    pub zoom: f32,                    // default 1
    pub near: f32,                    // default 0.1
    pub far: f32,                     // default 2000
    pub view: Option<Matrix4>,        // view offset
    pub projection_matrix: Matrix4,
    pub projection_matrix_inverse: Matrix4,
    pub matrix_world_inverse: Matrix4,
}

pub enum CameraKind {
    Perspective { fov: f32, aspect: f32 },
    Orthographic { left: f32, right: f32, top: f32, bottom: f32 },
    Array,
    Cube { texture: Option<TextureHandle> },
}

pub struct Light {
    pub kind: LightKind,
    pub color: Color,
    pub intensity: f32,               // default 1
    pub cast_shadow: bool,            // default false
    pub shadow: Option<ShadowConfig>,
}
```

---

## 4. Math (`three-math`)

All types are `#[repr(C)]`, `Copy`, `Pod`, `Zeroable`, `PartialEq`, `Debug`, `Clone`.
Floating point is **f32** (Three.js is f64 in JS but WebGL/CPU math is f32 — we
match the GPU). `approx` comparisons use `1e-6` unless the upstream uses another
epsilon.

### 4.1 `Vector3`

```rust
pub struct Vector3 { pub x: f32, pub y: f32, pub z: f32 }
// Associated consts: ZERO, ONE, UNIT_X, UNIT_Y, UNIT_Z, NEG_UNIT_X/Y/Z,
//                    NEG_ONE, NEG_ZERO, NAN, INFINITY, NEG_INFINITY
// Constructors: new(x,y,z), new_scalar(s), from_array(&[f32]), from_slice,
//               from_vec3(glam::Vec3), from_point3
// Access: x(), y(), z() setters; set(x,y,z), set_scalar(s), set_from_vector3,
//         set_from_matrix_position, set_from_matrix_column, set_from_matrix_scale,
//         set_from_matrix_normal, set_from_matrix3_column, set_from_points,
//         set_from_spherical, set_from_cylindrical, set_length, set_component
// Arithmetic: add, add_scalar, add_vectors, sub, sub_vectors, sub_scalar,
//   mul, mul_scalar, mul_vectors, div, div_scalar, div_vectors, negate,
//   multiply_scalar (alias), multiply, divide, divide_scalar
// Dot/cross: dot, cross, cross_vectors, length, length_sq, distance_to,
//   distance_sq_to, manhattan_length, manhattan_distance_to
// Normalize: normalize, normalize_vectors, clamp, clamp_length, clamp_scalar,
//   clamp_length, floor, ceil, round, round_to_zero, abs, max, min,
//   max_component, min_component
// Transform: apply_matrix3, apply_matrix4, apply_quaternion, apply_euler,
//   apply_axis_angle, apply_normal_matrix, project, unproject, transform_direction
// Lerp: lerp, lerp_vectors, slerp, slerp_vectors
// Random: random, random_direction
// Compare: equals, is_zero, is_nan, is_finite
// Serde: from_array, to_array, to_array_writable, from_buffer_attribute
// Glam: From<Vector3> for glam::Vec3, From<glam::Vec3> for Vector3
```

### 4.2 `Vector2`, `Vector4`

Same shape as `Vector3` (with `width`/`height` aliases on `Vector2`, and
`w` on `Vector4`). `Vector4::from_array`, `apply_matrix4`, `dot`, etc.

### 4.3 `Matrix4`

```rust
pub struct Matrix4 { pub elements: [f32; 16] }   // column-major, Three.js order
// Constructors: new(), identity(), from_array, from_slice, from_cols,
//   make_translation, make_rotation_x/y/z, make_rotation_from_euler,
//   make_rotation_from_quaternion, make_scale, make_shear, make_perspective,
//   make_orthographic, make_look_at, make_basis, compose, extract_basis
// Decompose: decompose(position, quaternion, scale), extract_position,
//   extract_scale, extract_rotation, extract_rotation_matrix
// Multiply: multiply, multiply_matrices, multiply_scalar, premultiply,
//   multiply_matrix3, multiply_matrix4
// Invert: invert, determinant, transpose, transpose_into, adjoint
// Transform: apply_to_vector3 (point), transform_direction, transform_vector3_array,
//   transform_vector4_array
// Frustum: contains_point, intersects_box, intersects_sphere, intersects_ray
// Set: set, set_position, set_column, set_row, identity, zero
// Glam: From<Matrix4> for glam::Mat4, From<glam::Mat4> for Matrix4
```

**Critical parity notes:**
* `elements` are column-major: `elements[0..4]` is column 0.
* `make_perspective(left, right, top, bottom, near, far)` uses
  `2 * near / (right - left)` etc. and handles `zfar == znear` exactly as JS.
* `multiply_matrices(a, b)` computes `a * b` (JS `multiplyMatrices`).
* `apply_matrix4` does perspective divide **only** for `transform_vector4_array`.

### 4.4 `Matrix3`, `Matrix2`

`Matrix3 { elements: [f32; 9] }` column-major. `set`, `identity`, `set_from_matrix4`,
`multiply`, `multiply_matrices`, `premultiply`, `transpose`, `invert`, `determinant`,
`apply_to_vector3`, `transform_direction`, `normalize`, `get_normal_matrix`,
`set_uv_transform`, `scale`, `rotate`, `translate`, `make_rotation`, `make_scale`.

### 4.5 `Quaternion`

```rust
pub struct Quaternion { pub x: f32, pub y: f32, pub z: f32, pub w: f32 }
// new(), identity(), set, set_from_axis_angle, set_from_rotation_matrix,
//   set_from_euler, set_from_unit_vectors, set_from_rotation_matrix,
//   angle_to, rotate_towards, slerp, slerp_quaternions, multiply, premultiply,
//   multiply_quaternions, invert, conjugate, dot, length_sq, length, normalize,
//   equals, from_array, to_array, from_axis_angle
```

### 4.6 `Euler`

```rust
pub struct Euler { pub x: f32, pub y: f32, pub z: f32, pub order: EulerOrder }
pub enum EulerOrder { XYZ, YXZ, ZXY, ZYX, YZX, XZY }   // + FromStr / Display
impl Euler {
    pub fn new(x: f32, y: f32, z: f32, order: impl Into<EulerOrder>) -> Self;
    pub fn set(&mut self, x: f32, y: f32, z: f32, order: Option<EulerOrder>);
    pub fn from_quaternion(q: &Quaternion) -> Self;
    pub fn to_quaternion(&self) -> Quaternion;
    pub fn set_from_quaternion(&mut self, q: &Quaternion, update: bool);
    pub fn equals(&self, other: &Euler) -> bool;
    pub fn from_array(a: &[f32]) -> Self;
    pub fn to_array(&self) -> [f32; 3];
}
```

**Euler order parity is a Wave-1 acceptance test** — `'XYZ'`, `'YXZ'`, `'ZXY'`,
`'ZYX'`, `'YZX'`, `'XZY'` must match Three.js `Euler.js` exactly.

### 4.7 Bounds & intersection

* `Box3 { min: Vector3, max: Vector3 }` — `set_from_points`, `set_from_center_and_size`,
  `set_from_object`, `contains_point`, `contains_box`, `contains_sphere`,
  `intersects_box`, `intersects_sphere`, `intersects_plane`, `clamp_point`,
  `distance_to_point`, `get_center`, `get_size`, `get_bounding_sphere`, `apply_matrix4`,
  `translate`, `expand_by_point`, `expand_by_scalar`, `expand_by_vector`, `union`,
  `intersect`, `is_empty`, `equals`.
* `Sphere { center: Vector3, radius: f32 }` — `set`, `set_from_points`,
  `set_from_bounding_box`, `contains_point`, `intersects_box`, `intersects_sphere`,
  `intersects_plane`, `intersects_triangle`, `distance_to_point`, `clamp_point`,
  `apply_matrix4`, `translate`, `equals`, `is_empty`.
* `Frustum { planes: [Plane; 6] }` — `set`, `set_from_projection_matrix`,
  `contains_point`, `intersects_box`, `intersects_sphere`, `intersects_object`,
  `intersects_sprite`, `intersects_ray`, `clone`, `copy`, `equals`.
* `Ray { origin: Vector3, direction: Vector3 }` — `set`, `set_from_camera`,
  `at`, `look_at`, `intersect_box`, `intersect_sphere`, `intersect_plane`,
  `intersect_triangle`, `intersect_triangle_backface`, `distance_sq_to_point`,
  `distance_to_point`, `closest_point_to_point`, `apply_matrix4`, `equals`,
  `origin`, `direction`, `recast`.
* `Plane { normal: Vector3, constant: f32 }`, `Line3`, `Triangle`, `Spherical`,
  `Cylindrical`, `SphericalHarmonics3`, `Box2`, `FrustumArray` — 1:1 with upstream.

### 4.8 `Color` & `ColorManagement`

```rust
pub struct Color { pub r: f32, pub g: f32, pub b: f32 }
// new(), new_hex(hex), new_rgb, new_hsl, new_color, set, set_hex, set_rgb,
//   set_hsl, set_style, set_name, set_scalar, add, add_colors, add_scalar,
//   sub, multiply, multiply_scalar, lerp, lerp_colors, copy, clone, equals,
//   to_array, from_array, get_hex, get_hex_string, get_style, get_hsl, get_rgb,
//   convert_srgb_to_linear, convert_linear_to_srgb, offset_hsl, copy_array,
//   is_black, is_white, is_gray
pub enum ColorSpace { Srgb, LinearSrgb, SrgbLinear, ... }   // ColorManagement
```

`ColorManagement` must expose `working_color_space()`, `set_working_color_space`,
`get_color_space`, `set_color_space`, `convert_color_space`, `to_working_color_space`,
`from_working_color_space`, `srgb_to_linear`, `linear_to_srgb`, `get_conversion`.

### 4.9 `MathUtils`

`deg_to_rad`, `rad_to_deg`, `euclidean_modulo`, `generate_uuid`, `clamp`,
`euclidean_modulo`, `map_linear`, `inverse_lerp`, `lerp`, `damp`, `rand`,
`rand_float`, `rand_int`, `smoothstep`, `smootherstep`, `set_monte_carlo`,
`is_power_of_two`, `ceil_power_of_two`, `floor_power_of_two`, `is_integer`,
`nearest_power_of_two`, `next_power_of_two`, `wrap`, `wrap_x`, `wrap_y`,
`wrap_z`, `seeded_random`, `uuid`, `to_half_float`, `from_half_float`,
`denormalize`, `normalize`, `reverse_lerp`, `sign`, `rand_int`, `rand_float`.

### 4.10 `Interp` / `Interpolant`

`Interpolant` trait + `LinearInterpolant`, `CubicInterpolant`, `DiscreteInterpolant`,
`QuaternionLinearInterpolant` (ported from `src/math/interpolants/*`).

---

## 5. Geometries (`three-geometries`)

### 5.1 `BufferAttribute`

```rust
#[derive(Clone, Debug)]
pub struct BufferAttribute<T: Pod> {
    pub array: Vec<T>,          // contiguous, Pod
    pub item_size: u32,
    pub normalized: bool,
    pub usage: Usage,           // StaticDraw, DynamicDraw, StreamDraw
    pub update_range: Option<(u32, u32)>,
}
impl<T: Pod> BufferAttribute<T> {
    pub fn new(array: Vec<T>, item_size: u32) -> Self;
    pub fn count(&self) -> u32;                 // array.len() / item_size
    pub fn set(&mut self, index: u32, value: &[T]);
    pub fn set_component(&mut self, index: u32, component: u32, value: f32);
    pub fn get(&self, index: u32) -> Vec<T>;
    pub fn get_component(&self, index: u32, component: u32) -> f32;
    pub fn needs_update(&mut self);
    pub fn add_update_range(&mut self, start: u32, count: u32);
    pub fn clear_update_ranges(&mut self);
    pub fn as_bytes(&self) -> &[u8];            // bytemuck::cast_slice
    pub fn clone_array(&self) -> Vec<T>;
}
```

Concrete aliases: `Float32BufferAttribute`, `Uint16BufferAttribute`,
`Uint32BufferAttribute`, `Int8BufferAttribute`, `Uint8BufferAttribute`,
`Int16BufferAttribute`, `Int32BufferAttribute`, `InterleavedBufferAttribute`.

### 5.2 `BufferGeometry`

```rust
pub struct BufferGeometry {
    pub attributes: HashMap<String, Attribute>,   // Attribute is an enum of typed buffers
    pub index: Option<IndexArray>,                // Uint16 or Uint32
    pub morph_attributes: HashMap<String, Vec<Attribute>>,
    pub groups: Vec<Group>,                       // { start, count, material_index }
    pub bounding_box: Option<Box3>,
    pub bounding_sphere: Option<Sphere>,
    pub draw_range: (u32, u32),                   // start, count
    pub user_data: Value,
}
impl BufferGeometry {
    pub fn new() -> Self;
    pub fn set_attribute(&mut self, name: &str, attr: Attribute);
    pub fn get_attribute(&self, name: &str) -> Option<&Attribute>;
    pub fn get_attribute_mut(&mut self, name: &str) -> Option<&mut Attribute>;
    pub fn set_index(&mut self, index: IndexArray);
    pub fn index(&self) -> Option<&IndexArray>;
    pub fn set_draw_range(&mut self, start: u32, count: u32);
    pub fn add_group(&mut self, start: u32, count: u32, material_index: u32);
    pub fn clear_groups(&mut self);
    pub fn compute_bounding_box(&mut self);
    pub fn compute_bounding_sphere(&mut self);
    pub fn compute_vertex_normals(&mut self);
    pub fn normalize_normals(&mut self);
    pub fn compute_tangents(&mut self);
    pub fn merge(&mut self, other: &BufferGeometry, offset: u32) -> Result<(), GeoError>;
    pub fn center(&mut self);
    pub fn apply_matrix4(&mut self, m: &Matrix4);
    pub fn rotate_x/y/z(&mut self, angle: f32);
    pub fn scale(&mut self, x: f32, y: f32, z: f32);
    pub fn translate(&mut self, x: f32, y: f32, z: f32);
    pub fn to_non_indexed(&self) -> BufferGeometry;
    pub fn to_wireframe(&self) -> BufferGeometry;
    pub fn clone(&self) -> BufferGeometry;
    pub fn vertex_count(&self) -> u32;
    pub fn index_count(&self) -> u32;
}
```

`Attribute` enum: `F32(BufferAttribute<f32>)`, `V2(BufferAttribute<[f32;2]>)`,
`V3(BufferAttribute<[f32;3]>)`, `V4(BufferAttribute<[f32;4]>)`,
`U8(BufferAttribute<u8>)`, `U16(BufferAttribute<u16>)`, `U32(BufferAttribute<u32>)`,
`I8`, `I16`, `I32`, `NormU8`, `NormU16`, `Interleaved(InterleavedBufferAttribute)`.

### 5.3 Primitives

Every generator is a `pub struct XxxGeometry { pub parameters: XxxParameters }`
with `impl XxxGeometry { pub fn new(params) -> Self; }` and `Deref<Target=BufferGeometry>`
or an explicit `into_buffer_geometry()`. Parameters must be `#[derive(Default, Clone, Debug)]`
and match upstream field names:

| Geometry | Parameters (upstream) |
| --- | --- |
| `BoxGeometry` | width, height, depth, width_segments, height_segments, depth_segments |
| `SphereGeometry` | radius, width_segments, height_segments, phi_start, phi_length, theta_start, theta_length |
| `PlaneGeometry` | width, height, width_segments, height_segments |
| `CircleGeometry` | radius, segments, theta_start, theta_length |
| `RingGeometry` | inner_radius, outer_radius, theta_segments, phi_segments, theta_start, theta_length |
| `CylinderGeometry` | radius_top, radius_bottom, height, radial_segments, height_segments, open_ended, theta_start, theta_length |
| `ConeGeometry` | radius, height, radial_segments, height_segments, open_ended, theta_start, theta_length |
| `CapsuleGeometry` | radius, length, cap_segments, radial_segments, height_segments |
| `TorusGeometry` | radius, tube, radial_segments, tubular_segments, arc |
| `TorusKnotGeometry` | radius, tube, tubular_segments, radial_segments, p, q |
| `TubeGeometry` | path, tubular_segments, radius, radial_segments, closed |
| `LatheGeometry` | points, segments, phi_start, phi_length |
| `PolyhedronGeometry` | vertices, indices, radius, detail |
| `TetrahedronGeometry` | radius, detail |
| `OctahedronGeometry` | radius, detail |
| `DodecahedronGeometry` | radius, detail |
| `IcosahedronGeometry` | radius, detail |
| `ShapeGeometry` | shapes, curve_segments |
| `ExtrudeGeometry` | shapes, options |
| `EdgesGeometry` | geometry, threshold_angle |
| `WireframeGeometry` | geometry |
| `NormalsGeometry` | geometry, size |

`Shape` / `Path` / `Curve` / `CurvePath` / `EllipseCurve` / `ArcCurve` /
`CubicBezierCurve` / `QuadraticBezierCurve` / `SplineCurve` / `CatmullRomCurve3`
/ `LineCurve` / `LineCurve3` live in `shape.rs` / `extrude_geometry.rs`.

---

## 6. Materials & textures (`three-materials`)

### 6.1 `Material` trait

```rust
pub trait Material: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn uuid(&self) -> Uuid;
    fn name(&self) -> &str;
    fn set_name(&mut self, name: &str);
    fn transparent(&self) -> bool;
    fn set_transparent(&mut self, t: bool);
    fn opacity(&self) -> f32;
    fn set_opacity(&mut self, o: f32);
    fn side(&self) -> Side;
    fn set_side(&mut self, s: Side);
    fn depth_test(&self) -> bool;
    fn depth_write(&self) -> bool;
    fn blending(&self) -> Blending;
    fn blend_src(&self) -> BlendingFactor;
    fn blend_dst(&self) -> BlendingFactor;
    fn blend_equation(&self) -> BlendingEquation;
    fn alpha_test(&self) -> f32;
    fn wireframe(&self) -> bool;
    fn wireframe_line_width(&self) -> f32;
    fn vertex_colors(&self) -> bool;
    fn flat_shading(&self) -> bool;
    fn fog(&self) -> bool;
    fn tone_mapped(&self) -> bool;
    fn visible(&self) -> bool;
    fn color_write(&self) -> bool;
    fn precision(&self) -> Option<Precision>;
    fn polygon_offset(&self) -> bool;
    fn polygon_offset_factor(&self) -> f32;
    fn polygon_offset_units(&self) -> f32;
    fn clip_shadows(&self) -> bool;
    fn shadow_side(&self) -> Option<Side>;
    fn dithering(&self) -> bool;
    fn user_data(&self) -> &Value;
    fn version(&self) -> u32;
    fn needs_update(&mut self);
    fn clone_box(&self) -> Box<dyn Material>;
}
```

`Side { Front, Back, Double }`, `Blending { Normal, Additive, Subtractive, Multiply, Custom }`,
`BlendingFactor`, `BlendingEquation`, `Precision`, `FrontFace`, `CullFace`.

### 6.2 Concrete materials

Each is a `#[repr(C)]` struct with a `parameters: XxxParameters` field plus
`uuid`, `name`, `version`, and the trait impl. Parameters are
`#[derive(Clone, Debug, Default)]` and match upstream field names exactly:

* `MeshBasicMaterialParameters`: color, map, light_map, ao_map, specular_map,
  alpha_map, env_map, combine, reflectivity, refraction_ratio, wireframe,
  wireframe_line_width, wireframe_line_cap, wireframe_line_join, fog, vertex_colors,
  flat_shading, transparent, opacity, side, blending, ...
* `MeshStandardMaterialParameters`: color, roughness (1.0), metalness (0.0),
  map, light_map, ao_map, emissive, emissive_map, bump_map, bump_scale,
  normal_map, normal_map_type, normal_scale, displacement_map, displacement_scale,
  displacement_bias, roughness_map, metalness_map, alpha_map, env_map, env_map_intensity,
  wireframe, flat_shading, fog, ...
* `MeshPhysicalMaterialParameters`: extends Standard + clearcoat, clearcoat_map,
  clearcoat_roughness, clearcoat_roughness_map, clearcoat_normal_map,
  clearcoat_normal_scale, iridescence, iridescence_map, iridescence_ior,
  iridescence_thickness_range, sheen, sheen_color, sheen_color_map, sheen_roughness,
  sheen_roughness_map, transmission, transmission_map, thickness, thickness_map,
  attenuation_color, attenuation_distance, specular_intensity, specular_intensity_map,
  specular_color, specular_color_map, anisotropy, anisotropy_rotation, anisotropy_map.
* `MeshLambertMaterialParameters`, `MeshPhongMaterialParameters` (shininess 30,
  specular 0x111111), `MeshToonMaterialParameters`, `MeshMatcapMaterialParameters`,
  `MeshNormalMaterialParameters`, `MeshDepthMaterialParameters`,
  `MeshDistanceMaterialParameters`, `PointsMaterialParameters` (size 1, size_attenuation true),
  `LineBasicMaterialParameters`, `LineDashedMaterialParameters` (dash_size 3, gap_size 1, scale 1),
  `ShaderMaterialParameters` (uniforms, vertex_shader, fragment_shader,
  defines, glsl_version, default_attribute_values), `RawShaderMaterialParameters`,
  `SpriteMaterialParameters`, `ShadowMaterialParameters` (color 0x000000,
  **opacity 1.0** — v0.2.0 correction: upstream r188 `ShadowMaterial.js` does not
  override opacity; the base `Material` default is 1.0).

### 6.3 Textures

```rust
pub struct Texture {
    pub uuid: Uuid,
    pub name: String,
    pub source: TextureSource,
    pub mapping: TextureMapping,       // Uvmapping, CubeReflectionMapping, ...
    pub channel: u32,
    pub version: u32,
    pub flip_y: bool,                  // default true
    pub premultiply_alpha: bool,
    pub unpack_alignment: u32,         // default 4
    pub color_space: ColorSpace,       // default NoColorSpace
    pub min_filter: TextureFilter,     // LinearMipmapLinear
    pub mag_filter: TextureFilter,     // Linear
    pub wrap_s: Wrapping,              // ClampToEdge
    pub wrap_t: Wrapping,
    pub anisotropy: f32,               // default 1
    pub generate_mipmaps: bool,        // default true
    pub internal_format: Option<String>,
    pub mipmaps: Vec<Mipmap>,
    pub user_data: Value,
}
pub struct TextureSource { pub data: TextureData, pub version: u32, pub needs_update: bool }
pub enum TextureData { Image(Image), Data(Vec<u8>), Canvas(String), Video(String), Empty }
pub struct DataTexture { pub data: Vec<u8>, pub width: u32, pub height: u32,
                         pub format: PixelFormat, pub type_: PixelType, pub texture: Texture }
pub struct CubeTexture { pub images: Vec<Image>, pub texture: Texture }
```

`TextureFilter { Nearest, NearestMipmapNearest, NearestMipmapLinear, Linear, LinearMipmapNearest, LinearMipmapLinear }`,
`Wrapping { Repeat, ClampToEdge, MirroredRepeat }`, `PixelFormat`, `PixelType`,
`TextureMapping`, `Mipmap { width, height, data }`.

---

## 7. Lights (`three-lights`)

```rust
pub trait Light: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn color(&self) -> Color;
    fn intensity(&self) -> f32;
    fn cast_shadow(&self) -> bool;
    fn is_visible(&self) -> bool;
}
```

* `AmbientLight { color, intensity }`
* `HemisphereLight { color, ground_color, intensity }`
* `DirectionalLight { color, intensity, target: ObjectHandle, shadow: DirectionalLightShadow }`
  — `shadow.camera: OrthographicCamera`, `shadow.map_size: Vector2`, `shadow.bias: f32`,
    `shadow.normal_bias: f32`, `shadow.radius: f32`, `shadow.blur_samples: u32`
* `PointLight { color, intensity, distance: f32 (0), decay: f32 (2), shadow: PointLightShadow }`
  — `shadow.map_size`, `shadow.bias`, `shadow.normal_bias`, `shadow.radius`, `shadow.blur_samples`, `shadow.camera: PerspectiveCamera`
* `SpotLight { color, intensity, distance, angle: f32 (PI/3), penumbra: f32 (0),
    decay: f32 (2), target: ObjectHandle, shadow: SpotLightShadow }`
* `RectAreaLight { color, intensity, width, height, look_at(target) }`
* `LightProbe { sh: SphericalHarmonics3, intensity: f32 }`

`ShadowConfig` is a `#[repr(C)]` struct with `map_size: [u32;2]`, `bias: f32`,
`normal_bias: f32`, `radius: f32`, `blur_samples: u32`, `camera_near: f32`,
`camera_far: f32`, `camera_left/right/top/bottom: f32`.

`ShadowMap` manages the atlas: `allocate(light_type, resolution) -> ShadowMapSlot`,
`cascade_config(resolution, near, far, split_mode) -> [Matrix4; 4]`.

---

## 8. Animation (`three-animation`)

```rust
pub struct AnimationClip { pub name: String, pub duration: f32, pub tracks: Vec<KeyframeTrack>, pub uuid: Uuid }
impl AnimationClip { pub fn new(name: &str) -> Self; pub fn with_track(mut self, t: KeyframeTrack) -> Self;
    pub fn optimize(&mut self); pub fn reset_duration(&mut self) -> f32; pub fn trim(&mut self); }

pub enum KeyframeTrack {
    Boolean(BooleanKeyframeTrack), Quaternion(QuaternionKeyframeTrack),
    String(StringKeyframeTrack), Number(NumberKeyframeTrack),
    Vector(VectorKeyframeTrack), Color(ColorKeyframeTrack),
}
pub struct NumberKeyframeTrack { pub name: String, pub times: Vec<f32>, pub values: Vec<f32> }
// + interpolation: InterpolateLinear/Discrete/Cubic, createInterpolant()
```

`AnimationMixer`:
```rust
impl AnimationMixer {
    pub fn new() -> Self;
    pub fn clip_action(&mut self, clip: &AnimationClip) -> AnimationAction;
    pub fn existing_action(&self, clip: &AnimationClip) -> Option<AnimationAction>;
    pub fn stop_all_action(&mut self) -> &mut Self;
    pub fn update(&mut self, delta_time: f32) -> &mut Self;
    pub fn set_time(&mut self, time: f32) -> &mut Self;
    pub fn time(&self) -> f32;
    pub fn time_scale(&self) -> f32;
    pub fn set_time_scale(&mut self, t: f32);
}
```
`AnimationAction`: `play`, `pause`, `stop`, `reset`, `set_loop`, `set_effective_weight`,
`set_effective_time_scale`, `set_duration`, `set_clamp_when_finished`, `sync_with`,
`warp`, `cross_fade_from`, `cross_fade_to`, `fade_in`, `fade_out`, `enabled`, `paused`,
`weight`, `time`, `time_scale`, `loop`, `clamp_when_finished`, `zero_slerp`.

`Skeleton { bones: Vec<ObjectHandle>, bone_inverses: Vec<Matrix4>, bone_matrices: Vec<Matrix4> }`
with `init`, `update`, `pose`, `clone`, `calculate_inverses`, `get_bone_list`.
`SkinnedMesh` is `Mesh` + `skeleton: SkeletonHandle`, `bind_matrix`, `bind_matrix_inverse`,
`bind(skeleton, bind_matrix)`, `pose()`, `update_matrix_world`, `apply_bone_transform`.
`Bone` is `Object3D` with `is_bone: bool`. `MorphTargets` / `MorphNormals` are
`Vec<MorphTarget>` with `name`, `positions`, `normals`.

---

## 9. TSL (`three-tsl`)

### 9.1 `NodeExpr` AST

```rust
/// A typed node in the shading-language graph. Handles are indices into a
/// `NodeArena`; the graph is a DAG, never a tree, so nodes can be shared.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId(pub u32);

pub struct NodeArena { nodes: Vec<Node>, }

pub enum Node {
    // --- literals ---
    Float(f32), Int(i32), UInt(u32), Bool(bool), Vec2([f32;2]), Vec3([f32;3]),
    Vec4([f32;4]), Color(Color), Mat3([f32;9]), Mat4([f32;16]),
    // --- accessors (built-ins) ---
    Uv { channel: u32 }, Uv2, Uv3, Position, PositionWorld, PositionLocal,
    Normal, NormalWorld, NormalLocal, NormalView, ViewDirection, ViewPosition,
    CameraPosition, Color { node: Option<NodeId> }, Alpha, VertexColor,
    ModelViewMatrix, ProjectionMatrix, NormalMatrix, ModelMatrix, ViewMatrix,
    Time, Timer, FrameId, InstanceIndex, DrawId, FrontFacing,
    // --- swizzle / constructors ---
    Swizzle { input: NodeId, mask: SwizzleMask },
    ConstructVec2 { x: NodeId, y: NodeId }, ConstructVec3 { x: NodeId, y: NodeId, z: NodeId },
    ConstructVec4 { x: NodeId, y: NodeId, z: NodeId, w: NodeId },
    ConstructMat3 { ... }, ConstructMat4 { ... },
    // --- arithmetic ---
    Add(NodeId, NodeId), Sub(NodeId, NodeId), Mul(NodeId, NodeId), Div(NodeId, NodeId),
    Mod(NodeId, NodeId), Pow(NodeId, NodeId), Min(NodeId, NodeId), Max(NodeId, NodeId),
    Step(NodeId, NodeId), SmoothStep { edge0: NodeId, edge1: NodeId, x: NodeId },
    Abs(NodeId), Sign(NodeId), Floor(NodeId), Ceil(NodeId), Fract(NodeId), Round(NodeId),
    Sin(NodeId), Cos(NodeId), Tan(NodeId), Asin(NodeId), Acos(NodeId), Atan(NodeId),
    Atan2(NodeId, NodeId), Sinh(NodeId), Cosh(NodeId), Tanh(NodeId),
    Exp(NodeId), Exp2(NodeId), Log(NodeId), Log2(NodeId), Sqrt(NodeId), Inversesqrt(NodeId),
    Dot(NodeId, NodeId), Cross(NodeId, NodeId), Normalize(NodeId), Length(NodeId),
    Distance(NodeId, NodeId), Reflect(NodeId, NodeId), Refract { ... },
    // --- matrices / vectors ---
    Mat3MulVec3 { m: NodeId, v: NodeId }, Mat4MulVec4 { m: NodeId, v: NodeId },
    Mat4MulMat4 { a: NodeId, b: NodeId }, Mat4MulMat3 { a: NodeId, b: NodeId },
    Mat3MulMat3 { a: NodeId, b: NodeId }, InverseMat4(NodeId), TransposeMat4(NodeId),
    DeterminantMat4(NodeId), Mat4ToMat3(NodeId),
    // --- conversion ---
    ToFloat(NodeId), ToInt(NodeId), ToUInt(NodeId), ToBool(NodeId),
    ToVec2(NodeId), ToVec3(NodeId), ToVec4(NodeId), ToColor(NodeId),
    // --- control flow ---
    Select { cond: NodeId, if_true: NodeId, if_false: NodeId },
    If { cond: NodeId, then: NodeId, else_: Option<NodeId> },
    // --- texture / sampling ---
    TextureSample { texture: NodeId, uv: NodeId, sampler: Option<NodeId> },
    TextureSampleLevel { texture: NodeId, uv: NodeId, level: NodeId },
    TextureSampleBias { texture: NodeId, uv: NodeId, bias: NodeId },
    TextureLoad { texture: NodeId, coord: NodeId },
    // --- lighting / PBR / fog / tonemapping / skinning ---
    Lighting { ... }, Pbr { ... }, Fog { ... }, ToneMapping { ... },
    Skinning { ... }, Morph { ... },
    // --- user function call ---
    Call { function: FunctionId, args: Vec<NodeId> },
    // --- variable reference ---
    Var(VarId),
}
```

### 9.2 Builder API (the user-facing surface)

```rust
// accessors.rs
pub fn uv() -> NodeId;  pub fn uv2() -> NodeId;  pub fn uv3() -> NodeId;
pub fn position() -> NodeId;  pub fn position_world() -> NodeId;  pub fn position_local() -> NodeId;
pub fn normal() -> NodeId;  pub fn normal_world() -> NodeId;  pub fn normal_view() -> NodeId;
pub fn view_direction() -> NodeId;  pub fn camera_position() -> NodeId;
pub fn color() -> NodeId;  pub fn alpha() -> NodeId;  pub fn vertex_color() -> NodeId;
pub fn time() -> NodeId;  pub fn timer() -> NodeId;  pub fn frame_id() -> NodeId;
pub fn instance_index() -> NodeId;  pub fn front_facing() -> NodeId;
pub fn model_view_matrix() -> NodeId;  pub fn projection_matrix() -> NodeId;
pub fn normal_matrix() -> NodeId;  pub fn model_matrix() -> NodeId;  pub fn view_matrix() -> NodeId;

// math_nodes.rs
pub fn float(v: f32) -> NodeId;  pub fn int(v: i32) -> NodeId;  pub fn uint(v: u32) -> NodeId;
pub fn vec2(x: f32, y: f32) -> NodeId;  pub fn vec3(x: f32, y: f32, z: f32) -> NodeId;
pub fn vec4(x: f32, y: f32, z: f32, w: f32) -> NodeId;
pub fn add(a: NodeId, b: NodeId) -> NodeId;  pub fn sub, mul, div, mod_, pow, min, max,
    step, smoothstep, abs, sign, floor, ceil, fract, round, sin, cos, tan, asin, acos,
    atan, atan2, sinh, cosh, tanh, exp, exp2, log, log2, sqrt, inversesqrt, dot, cross,
    normalize, length, distance, reflect, refract, ...
// Trait-based operator overloading (required):
impl std::ops::Add for NodeId { type Output = NodeId; }   // etc.
impl std::ops::Mul for NodeId { ... }  impl std::ops::Sub, Div, Neg, ...
pub trait NodeMath { fn sin(self) -> NodeId; fn cos(self) -> NodeId; /* ... */ }
impl NodeMath for NodeId { ... }

// types.rs
pub enum SwizzleMask { X, Y, Z, W, XY, XZ, YZ, XYZ, XYZW, RGBA, RGB, ... }

// pbr_nodes.rs
pub fn pbr() -> PbrBuilder;   // .diffuse_color(), .metalness(), .roughness(), ...
pub fn lighting() -> LightingBuilder;
pub fn fog() -> FogBuilder;   // .color(), .density(), .near(), .far()
pub fn tone_mapping() -> ToneMappingBuilder;  // .mode(ToneMappingMode::AcesFilmic)
pub fn skinning() -> SkinningBuilder;
pub fn morph() -> MorphBuilder;
```

### 9.3 `Shader` & compilation

```rust
pub struct Shader {
    pub name: String,
    pub vertex: NodeId,
    pub fragment: NodeId,
    pub uniforms: Vec<UniformDecl>,
    pub defines: Vec<(String, String)>,
    pub vertex_layout: VertexLayout,
    pub render_target_format: Option<wgpu::TextureFormat>,
}
pub struct UniformDecl { pub name: String, pub ty: UniformType, pub binding: u32 }
pub enum UniformType { F32, Vec2, Vec3, Vec4, Mat4, Mat3, I32, U32, Color, Texture2D, Sampler, ... }

impl Shader {
    pub fn compile_to_wgsl(&self) -> Result<String, TslError>;
    pub fn compile_to_wgsl_with(&self, ctx: &Context) -> Result<String, TslError>;
}
```

### 9.4 WGSL bind-group layout (FROZEN)

```wgsl
// ---- BindGroup 0: uniforms (all stages) ----
@binding(0) @group(0) var<uniform> camera: CameraUniform;
@binding(1) @group(0) var<uniform> object: ObjectUniform;
@binding(2) @group(0) var<uniform> material: MaterialUniform;
@binding(3) @group(0) var<uniform> lights: LightsUniform;
@binding(4) @group(0) var<uniform> fog: FogUniform;
@binding(5) @group(0) var<uniform> shadow: ShadowUniform;

// ---- BindGroup 1: textures + samplers ----
@binding(0) @group(1) var base_color: texture_2d<f32>;
@binding(1) @group(1) var base_color_sampler: sampler;
@binding(2) @group(1) var normal_map: texture_2d<f32>;
@binding(3) @group(1) var normal_sampler: sampler;
@binding(4) @group(1) var roughness_map: texture_2d<f32>;
@binding(5) @group(1) var metalness_map: texture_2d<f32>;
@binding(6) @group(1) var ao_map: texture_2d<f32>;
@binding(7) @group(1) var emissive_map: texture_2d<f32>;
@binding(8) @group(1) var env_map: texture_cube<f32>;
@binding(9) @group(1) var env_sampler: sampler;
@binding(10) @group(1) var shadow_map: texture_depth_2d_array;

// ---- BindGroup 2: storage (vertex/index/instance data) ----
@binding(0) @group(2) var<storage, read> vertices: array<Vertex>;
@binding(1) @group(2) var<storage, read> indices: array<u32>;
@binding(2) @group(2) var<storage, read> instances: array<Instance>;
@binding(3) @group(2) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@binding(4) @group(2) var<storage, read> morph_targets: array<vec4<f32>>;

// ---- Uniform layouts (repr(C), bytemuck::Pod) ----
// NOTE: WGSL rounds a struct's size UP to its alignment (16 bytes for mat4/vec4).
// The raw field sums are 224 / 216 / 56, but the *actual* GPU sizes are
// **224 / 224 / 64**. This was proven by parsing the WGSL with naga and
// asserting `naga::valid::Validator`'s `TypeLayout` (agent 42,
// `uniform_struct_sizes_match_naga_layout`). The `pad2` fields absorb the
// rounding. Do not "simplify" these structs — the sizes are load-bearing.
struct CameraUniform {
  view_proj: mat4x4<f32>,   // 64 bytes
  view: mat4x4<f32>,        // 64
  proj: mat4x4<f32>,        // 64
  position: vec4<f32>,      // 16
  near_far: vec2<f32>,      // 8
  _pad: vec2<f32>,          // 8  => 224 bytes (already 16-aligned)
}
struct ObjectUniform {
  model: mat4x4<f32>,       // 64
  model_view: mat4x4<f32>,  // 64
  normal: mat4x4<f32>,      // 64
  color: vec4<f32>,         // 16
  _pad: vec2<f32>,          // 8
  pad2: vec2<f32>,          // 8  => 224 bytes (rounded up from 216)
}
struct MaterialUniform {
  color: vec4<f32>,         // 16
  emissive: vec4<f32>,      // 16
  roughness_metalness: vec2<f32>, // 8
  opacity_alpha_test: vec2<f32>,  // 8
  _pad: vec2<f32>,          // 8
  pad2: vec2<f32>,          // 8  => 64 bytes (rounded up from 56)
}
```

**Every WGSL string must be validated by `naga::front::wgsl::parse_str` and
`naga::valid::Validator::new(ValidatorFlags::all()).validate(...)` in a unit test.**
The `validate.rs` module exposes:

```rust
pub fn validate_wgsl(source: &str) -> Result<ValidatedShader, NagaError>;
pub fn validate_wgsl_module(module: &naga::Module) -> Result<(), NagaError>;
```

---

## 10. Renderer (`three-wgpu`)

### 10.1 `WebGpuRenderer`

```rust
pub struct WebGpuRenderer {
    pub device: Device,
    pub queue: Queue,
    pub surface: Option<Surface>,
    pub config: SurfaceConfiguration,
    pub pipelines: PipelineCache,
    pub bind_groups: BindGroupCache,
    pub render_list: RenderList,
    pub shadow_pass: ShadowPass,
    pub render_target: RenderTarget,
    pub msaa: Msaa,
    pub width: u32,
    pub height: u32,
    pub pixel_ratio: f32,
    pub clear_color: Color,
    pub auto_clear: bool,
    pub info: RenderInfo,
}

impl WebGpuRenderer {
    pub async fn new(config: RendererConfig) -> Result<Self, RendererError>;
    pub fn new_headless(width: u32, height: u32) -> Result<Self, RendererError>;
    pub fn set_size(&mut self, width: u32, height: u32);
    pub fn set_pixel_ratio(&mut self, ratio: f32);
    pub fn set_clear_color(&mut self, color: Color, alpha: f32);
    pub fn set_auto_clear(&mut self, v: bool);
    pub fn render(&mut self, scene: &Scene, camera: &Camera) -> Result<(), RendererError>;
    pub fn render_async(&mut self, scene: &Scene, camera: &Camera) -> impl Future<Output = Result<(), RendererError>>;
    pub fn read_pixels(&mut self) -> Result<Vec<u8>, RendererError>;
    pub fn capture_frame(&mut self) -> Result<Frame, RendererError>;
    pub fn set_render_target(&mut self, target: Option<RenderTargetHandle>);
    pub fn set_viewport(&mut self, x: u32, y: u32, w: u32, h: u32);
    pub fn set_scissor(&mut self, x: u32, y: u32, w: u32, h: u32);
    pub fn dispose(&mut self);
}

pub struct RendererConfig {
    pub width: u32, pub height: u32, pub pixel_ratio: f32,
    pub backends: wgpu::Backends,
    pub power_preference: wgpu::PowerPreference,
    pub msaa_samples: u32,
    pub enable_shadows: bool,
    pub enable_multidraw: bool,
    pub shader_validation: bool,
}
impl Default for RendererConfig { /* 1920x1080, 1.0, Backends::all(), HighPerformance, 4, true, true, true */ }
```

### 10.2 Pipeline cache

```rust
pub struct PipelineCache {
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    layouts: HashMap<LayoutKey, wgpu::PipelineLayout>,
}
#[derive(Hash, Eq, PartialEq, Clone, Debug)]
pub struct PipelineKey {
    pub material_hash: u64,
    pub vertex_layout: VertexLayout,
    pub target_format: wgpu::TextureFormat,
    pub msaa_samples: u32,
    pub depth_format: wgpu::TextureFormat,
    pub primitive_topology: wgpu::PrimitiveTopology,
    pub cull_mode: Option<wgpu::Face>,
    pub blend: Option<wgpu::BlendState>,
}
impl PipelineCache {
    pub fn get_or_create(&mut self, device: &Device, key: &PipelineKey, label: &str) -> Result<wgpu::RenderPipeline, RendererError>;
    pub fn clear(&mut self);
    pub fn len(&self) -> usize;
}
```

### 10.3 Bind group cache

```rust
pub struct BindGroupCache {
    groups: HashMap<BindGroupKey, wgpu::BindGroup>,
    layouts: HashMap<LayoutKey, wgpu::BindGroupLayout>,
}
impl BindGroupCache {
    pub fn get_or_create_uniforms(&mut self, device: &Device, layout: &BindGroupLayout, entries: &[BindGroupEntry]) -> wgpu::BindGroup;
    pub fn clear(&mut self);
}
```

### 10.4 Render list

```rust
pub struct RenderList {
    pub opaque: Vec<RenderItem>,
    pub transparent: Vec<RenderItem>,
    pub transmissive: Vec<RenderItem>,
}
pub struct RenderItem {
    pub object: ObjectHandle,
    pub mesh: MeshHandle,
    pub geometry: GeometryHandle,
    pub material: MaterialHandle,
    pub z: f32,
    pub group_order: u32,
    pub render_order: i32,
    pub program_id: u64,
    pub material_id: u64,
}
impl RenderList {
    pub fn new() -> Self;
    pub fn build(&mut self, scene: &Scene, camera: &Camera, device: &Device);
    pub fn sort(&mut self);
    pub fn clear(&mut self);
    pub fn len(&self) -> usize;
}
```

Frustum culling uses `Frustum::set_from_projection_matrix(camera.projection_matrix * camera.matrix_world_inverse)`
and `Frustum::intersects_sphere(bounding_sphere)`.

### 10.5 Render targets, MSAA, shadows

```rust
pub struct RenderTarget { pub texture: wgpu::Texture, pub view: wgpu::TextureView,
    pub depth: Option<wgpu::Texture>, pub depth_view: Option<wgpu::TextureView>,
    pub width: u32, pub height: u32, pub format: wgpu::TextureFormat,
    pub sample_count: u32, pub resolve_target: Option<wgpu::TextureView> }
impl RenderTarget { pub fn new(device: &Device, w: u32, h: u32, format: wgpu::TextureFormat, samples: u32) -> Self;
    pub fn resize(&mut self, device: &Device, w: u32, h: u32); }

pub struct Msaa { pub samples: u32, pub resolve: bool }
impl Msaa { pub fn new(samples: u32) -> Self; pub fn supported(device: &Device) -> u32; }

pub struct ShadowPass { /* directional cascades, point cube, spot */ }
impl ShadowPass { pub fn new(device: &Device, width: u32, height: u32) -> Self;
    pub fn render(&mut self, encoder: &mut wgpu::CommandEncoder, scene: &Scene, lights: &[LightHandle], camera: &Camera); }
```

### 10.6 Headless

```rust
pub struct HeadlessDevice { pub device: Device, pub queue: Queue, pub adapter: Adapter }
impl HeadlessDevice {
    pub async fn new(backends: wgpu::Backends) -> Result<Self, RendererError>;
    pub fn new_sync(backends: wgpu::Backends) -> Result<Self, RendererError>;  // pollster
}
pub struct Frame { pub width: u32, pub height: u32, pub rgba: Vec<u8>, pub timestamp_ns: u128 }
impl Frame { pub fn to_png(&self) -> Result<Vec<u8>, RendererError>; pub fn is_blank(&self, tolerance: u8) -> bool; }
```

---

## 11. Loaders (`three-loaders`)

```rust
pub trait Loader<T> {
    type Error: std::error::Error + Send + Sync + 'static;
    fn new() -> Self;
    fn load(&self, url: &str) -> Result<T, Self::Error>;
    fn load_async(&self, url: &str) -> impl Future<Output = Result<T, Self::Error>>;
    fn parse(&self, data: &[u8]) -> Result<T, Self::Error>;
}

pub struct GltfLoader { pub path: PathBuf, pub draco_decoder: Option<DracoDecoder>, ... }
impl GltfLoader {
    pub fn new() -> Self;
    pub fn load(&self, url: &str) -> Result<GltfDocument, LoaderError>;
    pub fn parse(&self, data: &[u8]) -> Result<GltfDocument, LoaderError>;
}
pub struct GltfDocument {
    pub scenes: Vec<Scene>,           // three-core Scene
    pub scene: usize,
    pub animations: Vec<AnimationClip>,
    pub cameras: Vec<Camera>,
    pub textures: Vec<TextureHandle>,
}
pub struct ObjLoader { pub materials: Option<MaterialCreator>, }
pub struct FbxLoader { /* binary + ascii */ }
pub struct StlLoader { }
pub struct PlyLoader { }
pub struct HdrLoader { pub data: Vec<f32>, pub width: u32, pub height: u32 }
pub struct ExrLoader { }
pub struct TextureLoader { }
pub struct FileLoader { }
```

`LoaderError` is a `thiserror` enum covering IO, parse, unsupported feature,
and image decode errors. `Cache` is a `HashMap<Url, Vec<u8>>` with `get`/`add`/`clear`.

---

## 12. Addons (`three-addons`)

```rust
// controls
pub struct OrbitControls { pub enable_damping: bool, pub damping_factor: f32,
    pub enable_zoom: bool, pub zoom_speed: f32, pub enable_rotate: bool,
    pub rotate_speed: f32, pub enable_pan: bool, pub pan_speed: f32,
    pub min_distance: f32, pub max_distance: f32, pub min_polar_angle: f32,
    pub max_polar_angle: f32, pub target: Vector3, /* ... */ }
impl OrbitControls { pub fn new(camera: CameraHandle, dom_element: Option<DomElement>) -> Self;
    pub fn update(&mut self, delta: f32) -> bool; pub fn connect(&mut self, ...);
    pub fn dispose(&mut self); pub fn save_state(&mut self); pub fn reset(&mut self); }
// TrackballControls, PointerLockControls, FlyControls — same shape.

// postprocessing
pub struct EffectComposer { pub render_target1: RenderTarget, pub render_target2: RenderTarget,
    pub passes: Vec<Box<dyn Pass>>, /* ... */ }
impl EffectComposer { pub fn new(renderer: &WebGpuRenderer, render_target: Option<RenderTarget>) -> Self;
    pub fn add_pass(&mut self, pass: Box<dyn Pass>); pub fn insert_pass(&mut self, index: usize, pass: Box<dyn Pass>);
    pub fn remove_pass(&mut self, pass: &dyn Pass); pub fn set_size(&mut self, w: u32, h: u32);
    pub fn set_pixel_ratio(&mut self, r: f32); pub fn render(&mut self, delta: f32) -> Result<(), RendererError>;
    pub fn reset(&mut self, render_target: Option<RenderTarget>); pub fn dispose(&mut self); }
pub trait Pass { fn render(&mut self, renderer: &mut WebGpuRenderer, write: Option<&RenderTarget>, read: Option<&RenderTarget>, delta: f32, mask_active: bool) -> Result<(), RendererError>;
    fn set_size(&mut self, w: u32, h: u32); fn dispose(&mut self); }
// RenderPass, ShaderPass, MaskPass, ClearMaskPass, UnrealBloomPass, FXAAShader,
// SMAAPass, SSAOPass, OutputPass, TexturePass, RenderPixelatedPass, ...

// helpers
pub struct GridHelper { pub size: u32, pub divisions: u32, pub color_center_line: Color,
    pub color_grid: Color, pub geometry: BufferGeometry, pub material: LineBasicMaterial }
impl GridHelper { pub fn new(size: u32, divisions: u32) -> Self; pub fn dispose(&self); }
// AxesHelper, BoxHelper, SkeletonHelper, ArrowHelper, PlaneHelper,
// VertexNormalsHelper, FaceNormalsHelper

// environments
pub struct RoomEnvironment { pub geometry: BufferGeometry, pub materials: Vec<MeshStandardMaterial> }
impl RoomEnvironment { pub fn new() -> Self; pub fn dispose(&self); }

// headless harness
pub struct HeadlessHarness { pub renderer: WebGpuRenderer, pub width: u32, pub height: u32 }
impl HeadlessHarness { pub fn new(width: u32, height: u32) -> Result<Self, HarnessError>;
    pub fn capture(&mut self, name: &str, scene: &Scene, camera: &Camera) -> Result<CaptureReport, HarnessError>;
    pub fn run_suite(&mut self, scenes: &[SceneSpec]) -> Result<Vec<CaptureReport>, HarnessError>; }
pub struct CaptureReport { pub name: String, pub non_blank: bool, pub mean_luma: f32,
    pub stddev_luma: f32, pub unique_colors: usize, pub frame_time_ms: f32,
    pub png_sha256: String, pub deterministic: bool, pub passed: bool }
```

---

## 13. Error handling

Every crate defines a `thiserror` enum named `<Crate>Error` (e.g. `MathError`,
`GeoError`, `TslError`, `RendererError`, `LoaderError`, `HarnessError`) and a
`pub type Result<T> = std::result::Result<T, XxxError>`. Public APIs return
`Result<T>`; internal hot paths return `Option<T>` or use `unwrap_unchecked`
**only** with a `// SAFETY:` comment.

```rust
#[derive(Debug, Error)]
pub enum RendererError {
    #[error("wgpu init failed: {0}")]
    Wgpu(#[from] wgpu::RequestDeviceError),
    #[error("shader validation failed: {0}")]
    ShaderValidation(String),
    #[error("pipeline cache miss: {0}")]
    PipelineMiss(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not supported: {0}")]
    NotSupported(String),
}
```

---

## 14. Testing & acceptance gates

### 14.1 Per-module unit tests (required)

Every module **must** contain `#[cfg(test)] mod tests` with:
* **Construction** — every `new`/`Default` produces the documented defaults.
* **Numerical parity** — at least 3 hard-coded cases copied from the upstream
  JS behavior (e.g. `Matrix4::make_perspective(1, -1, 1, -1, 1, 100)`).
* **Edge cases** — zero-length vectors, singular matrices, NaN, empty arenas,
  out-of-range indices, generation wraparound.
* **Round-trips** — `to_array`/`from_array`, `compose`/`decompose`,
  `to_quaternion`/`from_quaternion`.
* **GPU uploads** — `bytemuck::bytes_of(&value)` length matches `size_of`.

### 14.2 Per-crate integration tests

`crates/<crate>/tests/parity.rs` with `#[test]` functions named
`parity_<upstream_file>_<behavior>`.

### 14.3 Gates

| Gate | Command | Must |
| --- | --- | --- |
| 0 | `cargo check --workspace` | exit 0, 0 warnings |
| 1 | `cargo test -p three-math -p three-core -p three-geometries -p three-materials -p three-lights -p three-animation` | all pass |
| 2 | `cargo test -p three-tsl -p three-wgpu` | all pass, incl. headless device |
| 3 | `cargo test --workspace --all-targets` + `cargo clippy --workspace -- -D warnings` | all pass, 0 warnings |
| 4 | `git status` clean, `v0.1.0` tag, `git push origin main --tags` | done |

### 14.4 Headless rendering verification

`three-wgpu` must create an offscreen device without a display:
`wgpu::Instance::new(InstanceDescriptor { backends: Backends::VULKAN | Backends::DX12 | Backends::METAL, .. })`
then `request_adapter` with `PowerPreference::LowPower` and fall back to
`Backends::GL` + llvmpipe/lavapipe. The test renders a single triangle and
asserts `!frame.is_blank()`.

---

## 15. Coding style

* `cargo fmt` — `rustfmt.toml` is frozen (100 cols, 4 spaces, edition 2024).
* Doc comments on **every** public item (`missing_docs = "warn"`).
* `#[must_use]` on all pure getters and builders.
* `clippy::pedantic` is enabled — fix or `#[allow]` with a reason.
* No `unwrap()` in non-test code; use `?`, `expect("reason")`, or `unwrap_or`.
* No `println!` in library code; use `log::debug!` / `tracing`.
* `SmallVec` for hot small collections; `HashMap` from `hashbrown` for lookups.
* `rayon` for CPU-side parallelism (geometry generation, BVH build, culling).
* `#[inline]` on hot small functions; `#[inline(never)]` on cold error paths.
* `const fn` where possible.
* Test names: `test_<behavior>`, `parity_<upstream>_<case>`.

---

## 16. Contract amendment process

1. Append to `.three-rs/JOURNAL.md`:
   ```
   ### CONTRACT-AMENDMENT <id> — <date>
   - **Requested by**: agent_XX
   - **Current**: <signature>
   - **Proposed**: <signature>
   - **Rationale**: ...
   - **Blast radius**: <crates/files>
   ```
2. Lead Orchestrator reviews and either approves (edits this file + all affected
   task JSONs + JOURNAL `APPROVED` entry) or rejects.
3. Only the Orchestrator edits `CONTRACTS.md`.
