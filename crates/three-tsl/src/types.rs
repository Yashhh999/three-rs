//! Core TSL types: [`NodeType`], [`SwizzleMask`], [`UniformDecl`], [`VarId`], [`FunctionId`].
//!
//! 1:1 port of the type system used by Three.js r188's node graph
//! ([`src/nodes/core/constants.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/core/constants.js)
//! `NodeType`, and the `NodeBuilder` type-promotion helpers).
//!
//! ## `NodeType`
//!
//! Three.js represents shader types as strings (`'float'`, `'vec3'`, `'mat4'`,
//! `'color'`, ...). This module lifts those strings into a type-safe enum with
//! WGSL name mapping, component/element-type extraction, and the
//! `bool < uint < int < float` promotion ranking used by binary operators
//! (`NodeBuilder.getPromotedComponentType`).
//!
//! ## `SwizzleMask`
//!
//! TSL swizzles accept every 1-4 component sequence over `x/y/z/w`, `r/g/b/a`
//! and `s/t/p/q` (see `parseSwizzle` in `src/nodes/tsl/TSLCore.js`). The
//! canonical spellings are enum variants; any other sequence is stored in
//! [`SwizzleMask::Custom`] as a packed `u32`.
//!
//! ## `UniformDecl` / `UniformType`
//!
//! The frozen uniform-declaration shape shared by `Shader` (section 9.3 of
//! the contracts) and `ShaderMaterial` in `three-materials`.
//!
//! ## `VarId` / `FunctionId`
//!
//! Dense `u32` handles into the variable and function arenas owned by the
//! builder context (`crate::context`). They are newtypes over `u32` so they
//! cannot be confused with [`crate::node::NodeId`].

use std::fmt;
use std::str::FromStr;

use thiserror::Error;

/// A shader type in the TSL type system.
///
/// Mirrors the string node types of Three.js r188 (`'float'`, `'vec3'`,
/// `'mat4'`, `'color'`, ...) as a type-safe enum, with WGSL name mapping.
///
/// Derives `Ord` so node types can be used as `BTreeMap` keys or sorted for
/// deterministic code generation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum NodeType {
    /// No type (void functions, statements).
    Void,
    /// Boolean scalar.
    Bool,
    /// 32-bit float scalar.
    Float,
    /// 32-bit signed integer scalar.
    Int,
    /// 32-bit unsigned integer scalar.
    UInt,
    /// 2-component float vector.
    Vec2,
    /// 3-component float vector.
    Vec3,
    /// 4-component float vector.
    Vec4,
    /// 2-component signed integer vector.
    Ivec2,
    /// 3-component signed integer vector.
    Ivec3,
    /// 4-component signed integer vector.
    Ivec4,
    /// 2-component unsigned integer vector.
    Uvec2,
    /// 3-component unsigned integer vector.
    Uvec3,
    /// 4-component unsigned integer vector.
    Uvec4,
    /// 2-component boolean vector.
    Bvec2,
    /// 3-component boolean vector.
    Bvec3,
    /// 4-component boolean vector.
    Bvec4,
    /// 2x2 float matrix.
    Mat2,
    /// 3x3 float matrix.
    Mat3,
    /// 4x4 float matrix.
    Mat4,
    /// Three.js `'color'` type: a `vec3` alias.
    Color,
    /// 2D texture reference.
    Texture2D,
    /// Cube texture reference.
    TextureCube,
    /// 3D texture reference.
    Texture3D,
    /// Depth texture reference.
    DepthTexture,
    /// Storage texture reference.
    StorageTexture,
    /// Sampler reference.
    Sampler,
    /// Comparison sampler reference.
    SamplerComparison,
    /// Type could not be inferred (e.g. a function call whose return type is
    /// resolved by the builder context).
    Unknown,
}

impl NodeType {
    /// Returns the WGSL base name of this type (without generic arguments).
    ///
    /// The WGSL emitter appends `<f32>` / `<i32>` / `<u32>` where required.
    /// For example [`NodeType::Vec3`] maps to `"vec3"` and
    /// [`NodeType::Mat4`] maps to `"mat4x4"`.
    #[must_use]
    pub fn wgsl_name(self) -> &'static str {
        match self {
            NodeType::Void => "void",
            NodeType::Bool => "bool",
            NodeType::Float => "f32",
            NodeType::Int => "i32",
            NodeType::UInt => "u32",
            NodeType::Vec2 => "vec2",
            NodeType::Vec3 | NodeType::Color => "vec3",
            NodeType::Vec4 => "vec4",
            NodeType::Ivec2 => "ivec2",
            NodeType::Ivec3 => "ivec3",
            NodeType::Ivec4 => "ivec4",
            NodeType::Uvec2 => "uvec2",
            NodeType::Uvec3 => "uvec3",
            NodeType::Uvec4 => "uvec4",
            NodeType::Bvec2 => "bvec2",
            NodeType::Bvec3 => "bvec3",
            NodeType::Bvec4 => "bvec4",
            NodeType::Mat2 => "mat2x2",
            NodeType::Mat3 => "mat3x3",
            NodeType::Mat4 => "mat4x4",
            NodeType::Texture2D => "texture_2d",
            NodeType::TextureCube => "texture_cube",
            NodeType::Texture3D => "texture_3d",
            NodeType::DepthTexture => "texture_depth_2d",
            NodeType::StorageTexture => "texture_storage_2d",
            NodeType::Sampler => "sampler",
            NodeType::SamplerComparison => "sampler_comparison",
            NodeType::Unknown => "unknown",
        }
    }

    /// Parses a Three.js node-type string (`'float'`, `'vec3'`, `'mat4'`,
    /// `'color'`, `'texture'`, `'cubeTexture'`, ...) into a [`NodeType`].
    ///
    /// Returns `None` for unrecognized strings. This mirrors the string
    /// comparisons performed by `NodeBuilder.getType` / `getVectorType`.
    #[must_use]
    pub fn from_threejs(name: &str) -> Option<Self> {
        Some(match name {
            "void" => Self::Void,
            "bool" => Self::Bool,
            "float" => Self::Float,
            "int" => Self::Int,
            "uint" => Self::UInt,
            "vec2" => Self::Vec2,
            "vec3" => Self::Vec3,
            "vec4" => Self::Vec4,
            "ivec2" => Self::Ivec2,
            "ivec3" => Self::Ivec3,
            "ivec4" => Self::Ivec4,
            "uvec2" => Self::Uvec2,
            "uvec3" => Self::Uvec3,
            "uvec4" => Self::Uvec4,
            "bvec2" => Self::Bvec2,
            "bvec3" => Self::Bvec3,
            "bvec4" => Self::Bvec4,
            "mat2" => Self::Mat2,
            "mat3" => Self::Mat3,
            "mat4" => Self::Mat4,
            "color" => Self::Color,
            "texture" | "texture2D" | "texture_2d" => Self::Texture2D,
            "cubeTexture" | "texture_cube" => Self::TextureCube,
            "texture3D" | "texture_3d" => Self::Texture3D,
            "depthTexture" => Self::DepthTexture,
            "storageTexture" => Self::StorageTexture,
            "sampler" => Self::Sampler,
            "samplerComparison" => Self::SamplerComparison,
            _ => return None,
        })
    }

    /// Parses a WGSL base type name (`"f32"`, `"vec3"`, `"mat4x4"`,
    /// `"texture_2d"`, ...) into a [`NodeType`].
    ///
    /// Generic arguments are not accepted; strip them before calling.
    #[must_use]
    pub fn from_wgsl(name: &str) -> Option<Self> {
        Some(match name {
            "void" => Self::Void,
            "bool" => Self::Bool,
            "f32" => Self::Float,
            "i32" => Self::Int,
            "u32" => Self::UInt,
            "vec2" => Self::Vec2,
            "vec3" => Self::Vec3,
            "vec4" => Self::Vec4,
            "ivec2" => Self::Ivec2,
            "ivec3" => Self::Ivec3,
            "ivec4" => Self::Ivec4,
            "uvec2" => Self::Uvec2,
            "uvec3" => Self::Uvec3,
            "uvec4" => Self::Uvec4,
            "bvec2" => Self::Bvec2,
            "bvec3" => Self::Bvec3,
            "bvec4" => Self::Bvec4,
            "mat2x2" => Self::Mat2,
            "mat3x3" => Self::Mat3,
            "mat4x4" => Self::Mat4,
            "texture_2d" => Self::Texture2D,
            "texture_cube" => Self::TextureCube,
            "texture_3d" => Self::Texture3D,
            "texture_depth_2d" => Self::DepthTexture,
            "texture_storage_2d" => Self::StorageTexture,
            "sampler" => Self::Sampler,
            "sampler_comparison" => Self::SamplerComparison,
            _ => return None,
        })
    }

    /// Returns the scalar component type of this type, if any.
    ///
    /// Mirrors `NodeBuilder.getComponentType`: scalars return themselves,
    /// `vec3` returns `Float`, `ivec2` returns `Int`, `mat4` returns `Float`.
    /// Reference types ([`NodeType::Texture2D`], [`NodeType::Sampler`], ...)
    /// and [`NodeType::Unknown`] return `None`.
    #[must_use]
    pub fn component_type(self) -> Option<Self> {
        match self {
            NodeType::Bool | NodeType::Bvec2 | NodeType::Bvec3 | NodeType::Bvec4 => {
                Some(Self::Bool)
            }
            NodeType::Float
            | NodeType::Vec2
            | NodeType::Vec3
            | NodeType::Vec4
            | NodeType::Mat2
            | NodeType::Mat3
            | NodeType::Mat4
            | NodeType::Color => Some(Self::Float),
            NodeType::Int | NodeType::Ivec2 | NodeType::Ivec3 | NodeType::Ivec4 => Some(Self::Int),
            NodeType::UInt | NodeType::Uvec2 | NodeType::Uvec3 | NodeType::Uvec4 => {
                Some(Self::UInt)
            }
            _ => None,
        }
    }

    /// Returns the element type of this type, if any.
    ///
    /// Mirrors `NodeBuilder.getElementType`: `mat3` returns `Vec3`,
    /// `mat4` returns `Vec4`, everything else falls back to
    /// [`NodeType::component_type`].
    #[must_use]
    pub fn element_type(self) -> Option<Self> {
        match self {
            NodeType::Mat2 => Some(Self::Vec2),
            NodeType::Mat3 => Some(Self::Vec3),
            NodeType::Mat4 => Some(Self::Vec4),
            _ => self.component_type(),
        }
    }

    /// Returns the vector type of this type.
    ///
    /// Mirrors `NodeBuilder.getVectorType`: `color` becomes `Vec3`,
    /// texture types become `Vec4`, everything else is unchanged.
    #[must_use]
    pub fn vector_type(self) -> Self {
        match self {
            NodeType::Color => Self::Vec3,
            NodeType::Texture2D
            | NodeType::TextureCube
            | NodeType::Texture3D
            | NodeType::DepthTexture
            | NodeType::StorageTexture => Self::Vec4,
            _ => self,
        }
    }

    /// Returns the number of scalar components in this type.
    ///
    /// Mirrors `NodeBuilder._getTypeLength`: `vec3` returns 3, `mat3`
    /// returns 9, `mat4` returns 16, scalars return 1. Reference types and
    /// [`NodeType::Unknown`] return 0.
    #[must_use]
    pub fn length(self) -> usize {
        match self {
            NodeType::Bool | NodeType::Float | NodeType::Int | NodeType::UInt => 1,
            NodeType::Vec2 | NodeType::Ivec2 | NodeType::Uvec2 | NodeType::Bvec2 => 2,
            NodeType::Vec3
            | NodeType::Ivec3
            | NodeType::Uvec3
            | NodeType::Bvec3
            | NodeType::Color => 3,
            NodeType::Vec4
            | NodeType::Ivec4
            | NodeType::Uvec4
            | NodeType::Bvec4
            | NodeType::Mat2 => 4,
            NodeType::Mat3 => 9,
            NodeType::Mat4 => 16,
            _ => 0,
        }
    }

    /// Returns `true` if this is a scalar type (`bool`, `float`, `int`, `uint`).
    #[must_use]
    pub fn is_scalar(self) -> bool {
        matches!(
            self,
            NodeType::Bool | NodeType::Float | NodeType::Int | NodeType::UInt
        )
    }

    /// Returns `true` if this is a vector type (`vecN`, `ivecN`, `uvecN`, `bvecN`).
    #[must_use]
    pub fn is_vector(self) -> bool {
        matches!(
            self,
            NodeType::Vec2
                | NodeType::Vec3
                | NodeType::Vec4
                | NodeType::Ivec2
                | NodeType::Ivec3
                | NodeType::Ivec4
                | NodeType::Uvec2
                | NodeType::Uvec3
                | NodeType::Uvec4
                | NodeType::Bvec2
                | NodeType::Bvec3
                | NodeType::Bvec4
        )
    }

    /// Returns `true` if this is a matrix type (`mat2`, `mat3`, `mat4`).
    #[must_use]
    pub fn is_matrix(self) -> bool {
        matches!(self, NodeType::Mat2 | NodeType::Mat3 | NodeType::Mat4)
    }

    /// Returns `true` if this is an integer type (`int`, `uint`, `ivecN`, `uvecN`).
    #[must_use]
    pub fn is_integer(self) -> bool {
        matches!(
            self,
            NodeType::Int
                | NodeType::UInt
                | NodeType::Ivec2
                | NodeType::Ivec3
                | NodeType::Ivec4
                | NodeType::Uvec2
                | NodeType::Uvec3
                | NodeType::Uvec4
        )
    }

    /// Returns `true` if this is a reference type (void, textures, samplers).
    ///
    /// Mirrors `NodeBuilder.isReference`.
    #[must_use]
    pub fn is_reference(self) -> bool {
        matches!(
            self,
            NodeType::Void
                | NodeType::Texture2D
                | NodeType::TextureCube
                | NodeType::Texture3D
                | NodeType::DepthTexture
                | NodeType::StorageTexture
                | NodeType::Sampler
                | NodeType::SamplerComparison
        )
    }

    /// Returns `true` if this is a numeric type (float, int, uint, and their
    /// vector/matrix forms, including `color`).
    ///
    /// `bool` is **not** numeric: it has no arithmetic promotions.
    #[must_use]
    pub fn is_numeric(self) -> bool {
        matches!(
            self.component_type(),
            Some(NodeType::Float | NodeType::Int | NodeType::UInt)
        )
    }

    /// Returns the component-promotion rank of this type.
    ///
    /// Mirrors `_componentTypeRanks` in `NodeBuilder.js`:
    /// `bool = 0`, `uint = 1`, `int = 2`, `float = 3`. Non-scalar types use
    /// their component type. Unknown types return 0.
    #[must_use]
    pub fn component_rank(self) -> u8 {
        match self.component_type() {
            Some(NodeType::UInt) => 1,
            Some(NodeType::Int) => 2,
            Some(NodeType::Float) => 3,
            _ => 0,
        }
    }

    /// Rebuilds this type with a new scalar component type.
    ///
    /// For example `Vec3.with_component_type(Int)` returns `Ivec3`.
    /// Matrices are always float in WGSL, so they are returned unchanged.
    /// Reference types and [`NodeType::Unknown`] are returned unchanged.
    #[must_use]
    pub fn with_component_type(self, comp: Self) -> Self {
        match self {
            NodeType::Bool | NodeType::Float | NodeType::Int | NodeType::UInt => comp,
            NodeType::Vec2
            | NodeType::Vec3
            | NodeType::Vec4
            | NodeType::Ivec2
            | NodeType::Ivec3
            | NodeType::Ivec4
            | NodeType::Uvec2
            | NodeType::Uvec3
            | NodeType::Uvec4
            | NodeType::Bvec2
            | NodeType::Bvec3
            | NodeType::Bvec4 => {
                let len = self.length();
                match comp {
                    NodeType::Float => match len {
                        2 => NodeType::Vec2,
                        3 => NodeType::Vec3,
                        4 => NodeType::Vec4,
                        _ => self,
                    },
                    NodeType::Int => match len {
                        2 => NodeType::Ivec2,
                        3 => NodeType::Ivec3,
                        4 => NodeType::Ivec4,
                        _ => self,
                    },
                    NodeType::UInt => match len {
                        2 => NodeType::Uvec2,
                        3 => NodeType::Uvec3,
                        4 => NodeType::Uvec4,
                        _ => self,
                    },
                    NodeType::Bool => match len {
                        2 => NodeType::Bvec2,
                        3 => NodeType::Bvec3,
                        4 => NodeType::Bvec4,
                        _ => self,
                    },
                    _ => self,
                }
            }
            NodeType::Color => match comp {
                NodeType::Float => NodeType::Color,
                NodeType::Int => NodeType::Ivec3,
                NodeType::UInt => NodeType::Uvec3,
                NodeType::Bool => NodeType::Bvec3,
                _ => self,
            },
            _ => self,
        }
    }

    /// Returns the common component type of two types for binary operations.
    ///
    /// Mirrors `NodeBuilder.getPromotedComponentType` (simplified): the
    /// component type with the higher rank wins. If both are reference types
    /// or unknown, returns [`NodeType::Float`].
    #[must_use]
    pub fn promote_component(a: Self, b: Self) -> Self {
        if a.is_reference() {
            return b.component_type().unwrap_or(Self::Float);
        }
        if b.is_reference() {
            return a.component_type().unwrap_or(Self::Float);
        }
        let comp = if a.component_rank() >= b.component_rank() {
            a.component_type()
        } else {
            b.component_type()
        };
        comp.unwrap_or(Self::Float)
    }

    /// Returns the common type of two operands for a binary operation.
    ///
    /// The component type is promoted by rank (`bool < uint < int < float`),
    /// and the shape (scalar/vector/matrix) of the operand with more
    /// components wins, so `Vec3 + Float` yields `Vec3` (scalar broadcast).
    /// Reference types yield the other operand.
    #[must_use]
    pub fn promote(a: Self, b: Self) -> Self {
        if a.is_reference() {
            return b;
        }
        if b.is_reference() {
            return a;
        }
        if a == b {
            return a;
        }
        let comp = Self::promote_component(a, b);
        let shape = if a.length() >= b.length() { a } else { b };
        shape.with_component_type(comp)
    }
}

impl fmt::Display for NodeType {
    /// Formats the type using its Three.js spelling (`"float"`, `"vec3"`,
    /// `"mat4"`, `"color"`, ...).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            NodeType::Void => "void",
            NodeType::Bool => "bool",
            NodeType::Float => "float",
            NodeType::Int => "int",
            NodeType::UInt => "uint",
            NodeType::Vec2 => "vec2",
            NodeType::Vec3 => "vec3",
            NodeType::Vec4 => "vec4",
            NodeType::Ivec2 => "ivec2",
            NodeType::Ivec3 => "ivec3",
            NodeType::Ivec4 => "ivec4",
            NodeType::Uvec2 => "uvec2",
            NodeType::Uvec3 => "uvec3",
            NodeType::Uvec4 => "uvec4",
            NodeType::Bvec2 => "bvec2",
            NodeType::Bvec3 => "bvec3",
            NodeType::Bvec4 => "bvec4",
            NodeType::Mat2 => "mat2",
            NodeType::Mat3 => "mat3",
            NodeType::Mat4 => "mat4",
            NodeType::Color => "color",
            NodeType::Texture2D => "texture",
            NodeType::TextureCube => "cubeTexture",
            NodeType::Texture3D => "texture3D",
            NodeType::DepthTexture => "depthTexture",
            NodeType::StorageTexture => "storageTexture",
            NodeType::Sampler => "sampler",
            NodeType::SamplerComparison => "samplerComparison",
            NodeType::Unknown => "unknown",
        };
        f.write_str(s)
    }
}

/// A swizzle mask selecting 1-4 components from a vector.
///
/// TSL supports every 1-4 component sequence over `x/y/z/w`, `r/g/b/a` and
/// `s/t/p/q` (see `parseSwizzle` in `src/nodes/tsl/TSLCore.js`). The
/// canonical spellings are enum variants; any other sequence (for example
/// `"xg"`, `"rrr"` or `"stpq"`) is stored in [`SwizzleMask::Custom`] as a
/// packed `u32`.
///
/// `r/g/b/a` are spelling variants of `x/y/z/w`: [`SwizzleMask::R`] and
/// [`SwizzleMask::X`] are distinct enum variants (so `==` is spelling-sensitive)
/// but [`SwizzleMask::components`] returns the same component indices. Compare
/// semantically via [`SwizzleMask::components`] or [`SwizzleMask::len`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SwizzleMask {
    /// `.x` — component 0.
    X,
    /// `.y` — component 1.
    Y,
    /// `.z` — component 2.
    Z,
    /// `.w` — component 3.
    W,
    /// `.xy` — components 0, 1.
    XY,
    /// `.xz` — components 0, 2.
    XZ,
    /// `.xw` — components 0, 3.
    XW,
    /// `.yz` — components 1, 2.
    YZ,
    /// `.yw` — components 1, 3.
    YW,
    /// `.zw` — components 2, 3.
    ZW,
    /// `.xyz` — components 0, 1, 2.
    XYZ,
    /// `.xyw` — components 0, 1, 3.
    XYW,
    /// `.xzw` — components 0, 2, 3.
    XZW,
    /// `.yzw` — components 1, 2, 3.
    YZW,
    /// `.xyzw` — components 0, 1, 2, 3.
    XYZW,
    /// `.r` — component 0 (color spelling of [`SwizzleMask::X`]).
    R,
    /// `.g` — component 1 (color spelling of [`SwizzleMask::Y`]).
    G,
    /// `.b` — component 2 (color spelling of [`SwizzleMask::Z`]).
    B,
    /// `.a` — component 3 (color spelling of [`SwizzleMask::W`]).
    A,
    /// `.rg` — components 0, 1 (color spelling of [`SwizzleMask::XY`]).
    RG,
    /// `.rb` — components 0, 2.
    RB,
    /// `.ra` — components 0, 3.
    RA,
    /// `.gb` — components 1, 2.
    GB,
    /// `.ga` — components 1, 3.
    GA,
    /// `.ba` — components 2, 3.
    BA,
    /// `.rgb` — components 0, 1, 2.
    RGB,
    /// `.rga` — components 0, 1, 3.
    RGA,
    /// `.rba` — components 0, 2, 3.
    RBA,
    /// `.gba` — components 1, 2, 3.
    GBA,
    /// `.rgba` — components 0, 1, 2, 3.
    RGBA,
    /// Any non-canonical 1-4 component sequence, packed as
    /// `(len << 8) | (c0) | (c1 << 2) | (c2 << 4) | (c3 << 6)` where each
    /// component is a 2-bit index into `x/y/z/w` and `len` (1-4) occupies
    /// bits 8-10.
    Custom(u32),
}

impl SwizzleMask {
    /// Returns the component indices selected by this mask.
    ///
    /// The returned array always has 4 slots; only the first [`SwizzleMask::len`]
    /// entries are meaningful. Component indices are 0 = x/r/s, 1 = y/g/t,
    /// 2 = z/b/p, 3 = w/a/q.
    #[must_use]
    pub fn components(self) -> [u8; 4] {
        if let SwizzleMask::Custom(packed) = self {
            Self::unpack(packed)
        } else {
            self.canonical().0
        }
    }

    /// Returns the number of components selected by this mask (1-4).
    ///
    /// A swizzle mask always selects at least one component, so there is no
    /// meaningful `is_empty` companion; the `len_without_is_empty` lint is
    /// allowed for this reason.
    #[must_use]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(self) -> usize {
        if let SwizzleMask::Custom(packed) = self {
            Self::unpack_len(packed)
        } else {
            self.canonical().1
        }
    }

    /// Returns the component index at `index`, or `None` if `index` is out of
    /// range for this mask.
    #[must_use]
    pub fn component(self, index: usize) -> Option<u8> {
        if index < self.len() {
            Some(self.components()[index])
        } else {
            None
        }
    }

    /// Returns `true` if this mask is one of the canonical enum variants
    /// (not [`SwizzleMask::Custom`]).
    #[must_use]
    pub fn is_canonical(self) -> bool {
        !matches!(self, SwizzleMask::Custom(_))
    }

    /// Returns the canonical spelling of this mask (`"x"`, `"xyz"`, `"rgba"`),
    /// or `None` for [`SwizzleMask::Custom`].
    #[must_use]
    pub fn as_str(self) -> Option<&'static str> {
        Some(match self {
            SwizzleMask::X => "x",
            SwizzleMask::Y => "y",
            SwizzleMask::Z => "z",
            SwizzleMask::W => "w",
            SwizzleMask::XY => "xy",
            SwizzleMask::XZ => "xz",
            SwizzleMask::XW => "xw",
            SwizzleMask::YZ => "yz",
            SwizzleMask::YW => "yw",
            SwizzleMask::ZW => "zw",
            SwizzleMask::XYZ => "xyz",
            SwizzleMask::XYW => "xyw",
            SwizzleMask::XZW => "xzw",
            SwizzleMask::YZW => "yzw",
            SwizzleMask::XYZW => "xyzw",
            SwizzleMask::R => "r",
            SwizzleMask::G => "g",
            SwizzleMask::B => "b",
            SwizzleMask::A => "a",
            SwizzleMask::RG => "rg",
            SwizzleMask::RB => "rb",
            SwizzleMask::RA => "ra",
            SwizzleMask::GB => "gb",
            SwizzleMask::GA => "ga",
            SwizzleMask::BA => "ba",
            SwizzleMask::RGB => "rgb",
            SwizzleMask::RGA => "rga",
            SwizzleMask::RBA => "rba",
            SwizzleMask::GBA => "gba",
            SwizzleMask::RGBA => "rgba",
            SwizzleMask::Custom(_) => return None,
        })
    }

    /// Returns the WGSL swizzle suffix including the leading dot
    /// (for example `".xyz"`, `".rgba"`).
    #[must_use]
    pub fn to_wgsl_string(self) -> String {
        format!(".{self}")
    }

    /// Builds a mask from a slice of component indices (0-3).
    ///
    /// Returns `None` if the slice is empty or longer than 4, or if any
    /// component is greater than 3. Non-canonical sequences are stored in
    /// [`SwizzleMask::Custom`].
    #[must_use]
    pub fn from_components(components: &[u8]) -> Option<Self> {
        if components.is_empty() || components.len() > 4 {
            return None;
        }
        if components.iter().any(|&c| c > 3) {
            return None;
        }
        // Try to match a canonical spelling (xyzw-based first, then rgba).
        let xyz_spelling: String = components
            .iter()
            .map(|&c| match c {
                0 => 'x',
                1 => 'y',
                2 => 'z',
                _ => 'w',
            })
            .collect();
        let canonical = xyz_spelling
            .parse::<Self>()
            .ok()
            .filter(|mask| mask.is_canonical());
        if let Some(mask) = canonical {
            return Some(mask);
        }
        Some(SwizzleMask::Custom(Self::pack(components)))
    }

    /// Returns the canonical `(components, len)` pair for a canonical variant.
    const fn canonical(self) -> ([u8; 4], usize) {
        match self {
            SwizzleMask::X | SwizzleMask::R => ([0, 0, 0, 0], 1),
            SwizzleMask::Y | SwizzleMask::G => ([1, 0, 0, 0], 1),
            SwizzleMask::Z | SwizzleMask::B => ([2, 0, 0, 0], 1),
            SwizzleMask::W | SwizzleMask::A => ([3, 0, 0, 0], 1),
            SwizzleMask::XY | SwizzleMask::RG => ([0, 1, 0, 0], 2),
            SwizzleMask::XZ | SwizzleMask::RB => ([0, 2, 0, 0], 2),
            SwizzleMask::XW | SwizzleMask::RA => ([0, 3, 0, 0], 2),
            SwizzleMask::YZ | SwizzleMask::GB => ([1, 2, 0, 0], 2),
            SwizzleMask::YW | SwizzleMask::GA => ([1, 3, 0, 0], 2),
            SwizzleMask::ZW | SwizzleMask::BA => ([2, 3, 0, 0], 2),
            SwizzleMask::XYZ | SwizzleMask::RGB => ([0, 1, 2, 0], 3),
            SwizzleMask::XYW | SwizzleMask::RGA => ([0, 1, 3, 0], 3),
            SwizzleMask::XZW | SwizzleMask::RBA => ([0, 2, 3, 0], 3),
            SwizzleMask::YZW | SwizzleMask::GBA => ([1, 2, 3, 0], 3),
            SwizzleMask::XYZW | SwizzleMask::RGBA => ([0, 1, 2, 3], 4),
            SwizzleMask::Custom(packed) => (Self::unpack(packed), Self::unpack_len(packed)),
        }
    }

    /// Packs a component slice into the `Custom` representation.
    #[allow(clippy::cast_possible_truncation)]
    fn pack(components: &[u8]) -> u32 {
        let len = components.len() as u32;
        let c0 = u32::from(components.first().copied().unwrap_or(0));
        let c1 = u32::from(components.get(1).copied().unwrap_or(0));
        let c2 = u32::from(components.get(2).copied().unwrap_or(0));
        let c3 = u32::from(components.get(3).copied().unwrap_or(0));
        (len << 8) | c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
    }

    /// Unpacks the component array from the `Custom` representation.
    const fn unpack(packed: u32) -> [u8; 4] {
        [
            (packed & 0x3) as u8,
            ((packed >> 2) & 0x3) as u8,
            ((packed >> 4) & 0x3) as u8,
            ((packed >> 6) & 0x3) as u8,
        ]
    }

    /// Unpacks the component count from the `Custom` representation.
    const fn unpack_len(packed: u32) -> usize {
        ((packed >> 8) & 0x7) as usize
    }
}

impl FromStr for SwizzleMask {
    type Err = SwizzleParseError;

    /// Parses a swizzle spelling such as `"x"`, `"xy"`, `"xyz"`, `"xyzw"`,
    /// `"rgba"`, `"rgb"`, `"stpq"`, `"xg"` or `"rrr"`.
    ///
    /// Accepts every 1-4 character sequence over `x/y/z/w`, `r/g/b/a` and
    /// `s/t/p/q` (the texture-coordinate aliases from `parseSwizzle` in
    /// `src/nodes/tsl/TSLCore.js`). Canonical spellings map to the
    /// corresponding enum variant; everything else is stored in
    /// [`SwizzleMask::Custom`].
    ///
    /// # Errors
    ///
    /// Returns [`SwizzleParseError`] for empty input, input longer than 4
    /// characters, or any character outside the 12 accepted letters.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let chars: Vec<char> = s.chars().collect();
        if chars.is_empty() {
            return Err(SwizzleParseError {
                input: s.to_string(),
                reason: "empty swizzle mask",
            });
        }
        if chars.len() > 4 {
            return Err(SwizzleParseError {
                input: s.to_string(),
                reason: "swizzle mask must have 1-4 components",
            });
        }
        let mut comps = [0u8; 4];
        for (i, &c) in chars.iter().enumerate() {
            comps[i] = match c {
                'x' | 'r' | 's' => 0,
                'y' | 'g' | 't' => 1,
                'z' | 'b' | 'p' => 2,
                'w' | 'a' | 'q' => 3,
                _ => {
                    return Err(SwizzleParseError {
                        input: s.to_string(),
                        reason: "invalid swizzle component character",
                    });
                }
            };
        }
        // Canonical spellings map to enum variants; everything else is Custom.
        let canonical = match s {
            "x" => Some(SwizzleMask::X),
            "y" => Some(SwizzleMask::Y),
            "z" => Some(SwizzleMask::Z),
            "w" => Some(SwizzleMask::W),
            "r" => Some(SwizzleMask::R),
            "g" => Some(SwizzleMask::G),
            "b" => Some(SwizzleMask::B),
            "a" => Some(SwizzleMask::A),
            "xy" => Some(SwizzleMask::XY),
            "xz" => Some(SwizzleMask::XZ),
            "xw" => Some(SwizzleMask::XW),
            "yz" => Some(SwizzleMask::YZ),
            "yw" => Some(SwizzleMask::YW),
            "zw" => Some(SwizzleMask::ZW),
            "xyz" => Some(SwizzleMask::XYZ),
            "xyw" => Some(SwizzleMask::XYW),
            "xzw" => Some(SwizzleMask::XZW),
            "yzw" => Some(SwizzleMask::YZW),
            "xyzw" => Some(SwizzleMask::XYZW),
            "rg" => Some(SwizzleMask::RG),
            "rb" => Some(SwizzleMask::RB),
            "ra" => Some(SwizzleMask::RA),
            "gb" => Some(SwizzleMask::GB),
            "ga" => Some(SwizzleMask::GA),
            "ba" => Some(SwizzleMask::BA),
            "rgb" => Some(SwizzleMask::RGB),
            "rga" => Some(SwizzleMask::RGA),
            "rba" => Some(SwizzleMask::RBA),
            "gba" => Some(SwizzleMask::GBA),
            "rgba" => Some(SwizzleMask::RGBA),
            _ => None,
        };
        if let Some(mask) = canonical {
            return Ok(mask);
        }
        // Pack only the meaningful prefix (chars.len()), not the padded array.
        Ok(SwizzleMask::Custom(Self::pack(&comps[..chars.len()])))
    }
}

impl fmt::Display for SwizzleMask {
    /// Formats the mask using its canonical spelling. Canonical variants
    /// round-trip exactly (`"rgba"` stays `"rgba"`); [`SwizzleMask::Custom`]
    /// masks are emitted in `xyzw` spelling.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(s) = self.as_str() {
            return f.write_str(s);
        }
        let comps = self.components();
        for &comp in &comps[..self.len()] {
            let c = match comp {
                0 => 'x',
                1 => 'y',
                2 => 'z',
                _ => 'w',
            };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

/// Error returned when a [`SwizzleMask`] cannot be parsed.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("invalid swizzle mask '{input}': {reason}")]
pub struct SwizzleParseError {
    /// The input string that failed to parse.
    pub input: String,
    /// A static description of the failure reason.
    pub reason: &'static str,
}

impl SwizzleParseError {
    /// Creates a new parse error with the given input and reason.
    #[must_use]
    pub fn new(input: &str, reason: &'static str) -> Self {
        Self {
            input: input.to_string(),
            reason,
        }
    }
}

/// The WGSL type of a uniform declaration.
///
/// Mirrors the `UniformType` enum from section 9.3 of the contracts
/// (`F32, Vec2, Vec3, Vec4, Mat4, Mat3, I32, U32, Color, Texture2D, Sampler, ...`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UniformType {
    /// Boolean scalar.
    Bool,
    /// 32-bit float scalar.
    F32,
    /// 32-bit signed integer scalar.
    I32,
    /// 32-bit unsigned integer scalar.
    U32,
    /// 2-component float vector.
    Vec2,
    /// 3-component float vector.
    Vec3,
    /// 4-component float vector.
    Vec4,
    /// 2-component signed integer vector.
    Ivec2,
    /// 3-component signed integer vector.
    Ivec3,
    /// 4-component signed integer vector.
    Ivec4,
    /// 2-component unsigned integer vector.
    Uvec2,
    /// 3-component unsigned integer vector.
    Uvec3,
    /// 4-component unsigned integer vector.
    Uvec4,
    /// 2x2 float matrix.
    Mat2,
    /// 3x3 float matrix.
    Mat3,
    /// 4x4 float matrix.
    Mat4,
    /// Three.js `color` type: a `vec3` alias.
    Color,
    /// 2D texture reference.
    Texture2D,
    /// Cube texture reference.
    TextureCube,
    /// 3D texture reference.
    Texture3D,
    /// Depth texture reference.
    DepthTexture,
    /// Storage texture reference.
    StorageTexture,
    /// Sampler reference.
    Sampler,
    /// Comparison sampler reference.
    SamplerComparison,
}

impl UniformType {
    /// Returns the full WGSL type name including generic arguments
    /// (for example `"vec3<f32>"`, `"mat4x4<f32>"`, `"texture_2d<f32>"`).
    ///
    /// Integer vectors use the WGSL 2.0 spelling (`vec2<i32>` / `vec2<u32>`).
    /// The legacy `ivec2` / `uvec2` names were removed from WGSL 2.0 and are
    /// rejected by naga 31 with "no definition in scope".
    #[must_use]
    pub fn wgsl_type(self) -> String {
        match self {
            UniformType::Bool => "bool".to_string(),
            UniformType::F32 => "f32".to_string(),
            UniformType::I32 => "i32".to_string(),
            UniformType::U32 => "u32".to_string(),
            UniformType::Vec2 => "vec2<f32>".to_string(),
            UniformType::Vec3 | UniformType::Color => "vec3<f32>".to_string(),
            UniformType::Vec4 => "vec4<f32>".to_string(),
            UniformType::Ivec2 => "vec2<i32>".to_string(),
            UniformType::Ivec3 => "vec3<i32>".to_string(),
            UniformType::Ivec4 => "vec4<i32>".to_string(),
            UniformType::Uvec2 => "vec2<u32>".to_string(),
            UniformType::Uvec3 => "vec3<u32>".to_string(),
            UniformType::Uvec4 => "vec4<u32>".to_string(),
            UniformType::Mat2 => "mat2x2<f32>".to_string(),
            UniformType::Mat3 => "mat3x3<f32>".to_string(),
            UniformType::Mat4 => "mat4x4<f32>".to_string(),
            UniformType::Texture2D => "texture_2d<f32>".to_string(),
            UniformType::TextureCube => "texture_cube<f32>".to_string(),
            UniformType::Texture3D => "texture_3d<f32>".to_string(),
            UniformType::DepthTexture => "texture_depth_2d".to_string(),
            UniformType::StorageTexture => "texture_storage_2d".to_string(),
            UniformType::Sampler => "sampler".to_string(),
            UniformType::SamplerComparison => "sampler_comparison".to_string(),
        }
    }

    /// Returns the WGSL base type name without generic arguments.
    ///
    /// Integer vectors use the WGSL 2.0 base name (`"vec2"` / `"vec3"` /
    /// `"vec4"`); the legacy `"ivec2"` / `"uvec2"` spellings no longer exist.
    #[must_use]
    pub fn wgsl_base_name(self) -> &'static str {
        match self {
            UniformType::Bool => "bool",
            UniformType::F32 => "f32",
            UniformType::I32 => "i32",
            UniformType::U32 => "u32",
            UniformType::Vec2 => "vec2",
            UniformType::Vec3 | UniformType::Color => "vec3",
            UniformType::Vec4 => "vec4",
            UniformType::Ivec2 | UniformType::Uvec2 => "vec2",
            UniformType::Ivec3 | UniformType::Uvec3 => "vec3",
            UniformType::Ivec4 | UniformType::Uvec4 => "vec4",
            UniformType::Mat2 => "mat2x2",
            UniformType::Mat3 => "mat3x3",
            UniformType::Mat4 => "mat4x4",
            UniformType::Texture2D => "texture_2d",
            UniformType::TextureCube => "texture_cube",
            UniformType::Texture3D => "texture_3d",
            UniformType::DepthTexture => "texture_depth_2d",
            UniformType::StorageTexture => "texture_storage_2d",
            UniformType::Sampler => "sampler",
            UniformType::SamplerComparison => "sampler_comparison",
        }
    }

    /// Converts a [`NodeType`] into a [`UniformType`], if the node type is
    /// representable as a uniform.
    ///
    /// Returns `None` for [`NodeType::Void`] and [`NodeType::Unknown`].
    #[must_use]
    pub fn from_node_type(ty: NodeType) -> Option<Self> {
        Some(match ty {
            NodeType::Bool => Self::Bool,
            NodeType::Float => Self::F32,
            NodeType::Int => Self::I32,
            NodeType::UInt => Self::U32,
            NodeType::Vec2 => Self::Vec2,
            NodeType::Vec3 | NodeType::Color => Self::Vec3,
            NodeType::Vec4 => Self::Vec4,
            NodeType::Ivec2 => Self::Ivec2,
            NodeType::Ivec3 => Self::Ivec3,
            NodeType::Ivec4 => Self::Ivec4,
            NodeType::Uvec2 => Self::Uvec2,
            NodeType::Uvec3 => Self::Uvec3,
            NodeType::Uvec4 => Self::Uvec4,
            NodeType::Mat2 => Self::Mat2,
            NodeType::Mat3 => Self::Mat3,
            NodeType::Mat4 => Self::Mat4,
            NodeType::Texture2D => Self::Texture2D,
            NodeType::TextureCube => Self::TextureCube,
            NodeType::Texture3D => Self::Texture3D,
            NodeType::DepthTexture => Self::DepthTexture,
            NodeType::StorageTexture => Self::StorageTexture,
            NodeType::Sampler => Self::Sampler,
            NodeType::SamplerComparison => Self::SamplerComparison,
            NodeType::Bvec2
            | NodeType::Bvec3
            | NodeType::Bvec4
            | NodeType::Void
            | NodeType::Unknown => return None,
        })
    }

    /// Returns the size in bytes of this uniform type when stored in a
    /// uniform buffer (without alignment padding).
    ///
    /// Reference types (textures, samplers) return 0 since they are bound
    /// separately and do not occupy uniform-buffer space.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            UniformType::Bool | UniformType::F32 | UniformType::I32 | UniformType::U32 => 4,
            UniformType::Vec2 | UniformType::Ivec2 | UniformType::Uvec2 => 8,
            UniformType::Vec3 | UniformType::Ivec3 | UniformType::Uvec3 | UniformType::Color => 12,
            UniformType::Vec4 | UniformType::Ivec4 | UniformType::Uvec4 | UniformType::Mat2 => 16,
            UniformType::Mat3 => 36,
            UniformType::Mat4 => 64,
            UniformType::Texture2D
            | UniformType::TextureCube
            | UniformType::Texture3D
            | UniformType::DepthTexture
            | UniformType::StorageTexture
            | UniformType::Sampler
            | UniformType::SamplerComparison => 0,
        }
    }
}

impl fmt::Display for UniformType {
    /// Formats the type using its full WGSL spelling (for example `"vec3<f32>"`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.wgsl_type())
    }
}

/// A uniform declaration: name, type, and bind-group binding index.
///
/// This is the frozen shape from section 9.3 of the contracts, shared by
/// `Shader` and by `ShaderMaterial` in `three-materials` (which stores
/// `UniformDecl`s without depending on `three-tsl`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniformDecl {
    /// The uniform's name in the WGSL source.
    pub name: String,
    /// The uniform's type.
    pub ty: UniformType,
    /// The binding index within its bind group.
    pub binding: u32,
}

impl UniformDecl {
    /// Creates a new uniform declaration.
    #[must_use]
    pub fn new(name: impl Into<String>, ty: UniformType, binding: u32) -> Self {
        Self {
            name: name.into(),
            ty,
            binding,
        }
    }
}

/// A dense `u32` index into a variable arena owned by the builder context.
///
/// Variables are allocated by `NodeBuilder.getVarFromNode` during code
/// generation; [`VarId`] is the handle used by [`crate::node::Node::Var`].
/// Newtype over `u32` so it cannot be confused with [`crate::node::NodeId`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default)]
#[repr(transparent)]
pub struct VarId(pub u32);

impl VarId {
    /// Creates a new `VarId` from a dense index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the dense index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

impl From<u32> for VarId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<VarId> for u32 {
    fn from(value: VarId) -> Self {
        value.0
    }
}

impl fmt::Display for VarId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VarId({})", self.0)
    }
}

/// A dense `u32` index into a function arena owned by the builder context.
///
/// Functions are allocated by the builder when a TSL `Fn` is defined;
/// [`FunctionId`] is the handle used by [`crate::node::Node::Call`].
/// Newtype over `u32` so it cannot be confused with [`crate::node::NodeId`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default)]
#[repr(transparent)]
pub struct FunctionId(pub u32);

impl FunctionId {
    /// Creates a new `FunctionId` from a dense index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the dense index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

impl From<u32> for FunctionId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<FunctionId> for u32 {
    fn from(value: FunctionId) -> Self {
        value.0
    }
}

impl fmt::Display for FunctionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FunctionId({})", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // === NodeType ===

    #[test]
    fn test_node_type_wgsl_names() {
        assert_eq!(NodeType::Float.wgsl_name(), "f32");
        assert_eq!(NodeType::Int.wgsl_name(), "i32");
        assert_eq!(NodeType::UInt.wgsl_name(), "u32");
        assert_eq!(NodeType::Bool.wgsl_name(), "bool");
        assert_eq!(NodeType::Vec3.wgsl_name(), "vec3");
        assert_eq!(NodeType::Ivec2.wgsl_name(), "ivec2");
        assert_eq!(NodeType::Uvec4.wgsl_name(), "uvec4");
        assert_eq!(NodeType::Bvec3.wgsl_name(), "bvec3");
        assert_eq!(NodeType::Mat4.wgsl_name(), "mat4x4");
        assert_eq!(NodeType::Mat3.wgsl_name(), "mat3x3");
        assert_eq!(NodeType::Mat2.wgsl_name(), "mat2x2");
        assert_eq!(NodeType::Color.wgsl_name(), "vec3");
        assert_eq!(NodeType::Texture2D.wgsl_name(), "texture_2d");
        assert_eq!(NodeType::Sampler.wgsl_name(), "sampler");
        assert_eq!(NodeType::Void.wgsl_name(), "void");
        assert_eq!(NodeType::Unknown.wgsl_name(), "unknown");
    }

    #[test]
    fn test_node_type_from_threejs() {
        assert_eq!(NodeType::from_threejs("float"), Some(NodeType::Float));
        assert_eq!(NodeType::from_threejs("vec3"), Some(NodeType::Vec3));
        assert_eq!(NodeType::from_threejs("mat4"), Some(NodeType::Mat4));
        assert_eq!(NodeType::from_threejs("color"), Some(NodeType::Color));
        assert_eq!(NodeType::from_threejs("bool"), Some(NodeType::Bool));
        assert_eq!(NodeType::from_threejs("int"), Some(NodeType::Int));
        assert_eq!(NodeType::from_threejs("uint"), Some(NodeType::UInt));
        assert_eq!(NodeType::from_threejs("texture"), Some(NodeType::Texture2D));
        assert_eq!(
            NodeType::from_threejs("cubeTexture"),
            Some(NodeType::TextureCube)
        );
        assert_eq!(NodeType::from_threejs("sampler"), Some(NodeType::Sampler));
        assert_eq!(NodeType::from_threejs("void"), Some(NodeType::Void));
        assert_eq!(NodeType::from_threejs("bogus"), None);
        assert_eq!(NodeType::from_threejs(""), None);
    }

    #[test]
    fn test_node_type_from_wgsl() {
        assert_eq!(NodeType::from_wgsl("f32"), Some(NodeType::Float));
        assert_eq!(NodeType::from_wgsl("vec3"), Some(NodeType::Vec3));
        assert_eq!(NodeType::from_wgsl("mat4x4"), Some(NodeType::Mat4));
        assert_eq!(NodeType::from_wgsl("texture_2d"), Some(NodeType::Texture2D));
        assert_eq!(
            NodeType::from_wgsl("sampler_comparison"),
            Some(NodeType::SamplerComparison)
        );
        assert_eq!(NodeType::from_wgsl("vec3<f32>"), None);
        assert_eq!(NodeType::from_wgsl("bogus"), None);
    }

    #[test]
    fn test_node_type_component_element_vector() {
        assert_eq!(NodeType::Float.component_type(), Some(NodeType::Float));
        assert_eq!(NodeType::Vec3.component_type(), Some(NodeType::Float));
        assert_eq!(NodeType::Ivec2.component_type(), Some(NodeType::Int));
        assert_eq!(NodeType::Uvec4.component_type(), Some(NodeType::UInt));
        assert_eq!(NodeType::Bvec3.component_type(), Some(NodeType::Bool));
        assert_eq!(NodeType::Mat4.component_type(), Some(NodeType::Float));
        assert_eq!(NodeType::Color.component_type(), Some(NodeType::Float));
        assert_eq!(NodeType::Texture2D.component_type(), None);
        assert_eq!(NodeType::Unknown.component_type(), None);

        assert_eq!(NodeType::Mat3.element_type(), Some(NodeType::Vec3));
        assert_eq!(NodeType::Mat4.element_type(), Some(NodeType::Vec4));
        assert_eq!(NodeType::Mat2.element_type(), Some(NodeType::Vec2));
        assert_eq!(NodeType::Vec3.element_type(), Some(NodeType::Float));

        assert_eq!(NodeType::Color.vector_type(), NodeType::Vec3);
        assert_eq!(NodeType::Texture2D.vector_type(), NodeType::Vec4);
        assert_eq!(NodeType::Vec3.vector_type(), NodeType::Vec3);
        assert_eq!(NodeType::Float.vector_type(), NodeType::Float);
    }

    #[test]
    fn test_node_type_length() {
        assert_eq!(NodeType::Float.length(), 1);
        assert_eq!(NodeType::Bool.length(), 1);
        assert_eq!(NodeType::Vec2.length(), 2);
        assert_eq!(NodeType::Vec3.length(), 3);
        assert_eq!(NodeType::Vec4.length(), 4);
        assert_eq!(NodeType::Ivec3.length(), 3);
        assert_eq!(NodeType::Uvec2.length(), 2);
        assert_eq!(NodeType::Bvec4.length(), 4);
        assert_eq!(NodeType::Mat2.length(), 4);
        assert_eq!(NodeType::Mat3.length(), 9);
        assert_eq!(NodeType::Mat4.length(), 16);
        assert_eq!(NodeType::Color.length(), 3);
        assert_eq!(NodeType::Texture2D.length(), 0);
        assert_eq!(NodeType::Unknown.length(), 0);
    }

    #[test]
    fn test_node_type_predicates() {
        assert!(NodeType::Float.is_scalar());
        assert!(NodeType::Bool.is_scalar());
        assert!(!NodeType::Vec3.is_scalar());

        assert!(NodeType::Vec3.is_vector());
        assert!(NodeType::Ivec2.is_vector());
        assert!(NodeType::Uvec4.is_vector());
        assert!(NodeType::Bvec3.is_vector());
        assert!(!NodeType::Mat4.is_vector());
        assert!(!NodeType::Color.is_vector());

        assert!(NodeType::Mat4.is_matrix());
        assert!(!NodeType::Vec3.is_matrix());

        assert!(NodeType::Int.is_integer());
        assert!(NodeType::Uvec3.is_integer());
        assert!(!NodeType::Float.is_integer());
        assert!(NodeType::Ivec2.is_integer());

        assert!(NodeType::Void.is_reference());
        assert!(NodeType::Texture2D.is_reference());
        assert!(NodeType::Sampler.is_reference());
        assert!(NodeType::SamplerComparison.is_reference());
        assert!(!NodeType::Float.is_reference());

        assert!(NodeType::Float.is_numeric());
        assert!(NodeType::Vec3.is_numeric());
        assert!(NodeType::Mat4.is_numeric());
        assert!(NodeType::Color.is_numeric());
        assert!(!NodeType::Bool.is_numeric());
        assert!(!NodeType::Void.is_numeric());
        assert!(!NodeType::Unknown.is_numeric());
    }

    #[test]
    fn test_node_type_component_rank() {
        assert_eq!(NodeType::Bool.component_rank(), 0);
        assert_eq!(NodeType::UInt.component_rank(), 1);
        assert_eq!(NodeType::Int.component_rank(), 2);
        assert_eq!(NodeType::Float.component_rank(), 3);
        assert_eq!(NodeType::Vec3.component_rank(), 3);
        assert_eq!(NodeType::Ivec2.component_rank(), 2);
        assert_eq!(NodeType::Uvec4.component_rank(), 1);
        assert_eq!(NodeType::Bvec3.component_rank(), 0);
    }

    #[test]
    fn test_node_type_with_component_type() {
        assert_eq!(
            NodeType::Vec3.with_component_type(NodeType::Int),
            NodeType::Ivec3
        );
        assert_eq!(
            NodeType::Vec2.with_component_type(NodeType::UInt),
            NodeType::Uvec2
        );
        assert_eq!(
            NodeType::Vec4.with_component_type(NodeType::Bool),
            NodeType::Bvec4
        );
        assert_eq!(
            NodeType::Float.with_component_type(NodeType::Int),
            NodeType::Int
        );
        assert_eq!(
            NodeType::Color.with_component_type(NodeType::Int),
            NodeType::Ivec3
        );
        assert_eq!(
            NodeType::Mat4.with_component_type(NodeType::Int),
            NodeType::Mat4
        );
        assert_eq!(
            NodeType::Texture2D.with_component_type(NodeType::Int),
            NodeType::Texture2D
        );
    }

    #[test]
    fn test_node_type_promote() {
        // scalar promotion
        assert_eq!(
            NodeType::promote(NodeType::Float, NodeType::Float),
            NodeType::Float
        );
        assert_eq!(
            NodeType::promote(NodeType::Float, NodeType::Int),
            NodeType::Float
        );
        assert_eq!(
            NodeType::promote(NodeType::Int, NodeType::Float),
            NodeType::Float
        );
        assert_eq!(
            NodeType::promote(NodeType::Int, NodeType::UInt),
            NodeType::Int
        );
        assert_eq!(
            NodeType::promote(NodeType::UInt, NodeType::Int),
            NodeType::Int
        );
        assert_eq!(
            NodeType::promote(NodeType::Bool, NodeType::Float),
            NodeType::Float
        );
        assert_eq!(
            NodeType::promote(NodeType::Bool, NodeType::UInt),
            NodeType::UInt
        );

        // shape promotion (scalar broadcast)
        assert_eq!(
            NodeType::promote(NodeType::Vec3, NodeType::Float),
            NodeType::Vec3
        );
        assert_eq!(
            NodeType::promote(NodeType::Float, NodeType::Vec3),
            NodeType::Vec3
        );
        assert_eq!(
            NodeType::promote(NodeType::Vec3, NodeType::Vec4),
            NodeType::Vec4
        );
        assert_eq!(
            NodeType::promote(NodeType::Mat4, NodeType::Float),
            NodeType::Mat4
        );
        assert_eq!(
            NodeType::promote(NodeType::Vec3, NodeType::Int),
            NodeType::Vec3
        );

        // reference types yield the other operand
        assert_eq!(
            NodeType::promote(NodeType::Void, NodeType::Float),
            NodeType::Float
        );
        assert_eq!(
            NodeType::promote(NodeType::Float, NodeType::Void),
            NodeType::Float
        );

        // component-only promotion
        assert_eq!(
            NodeType::promote_component(NodeType::Int, NodeType::UInt),
            NodeType::Int
        );
        assert_eq!(
            NodeType::promote_component(NodeType::Bool, NodeType::Float),
            NodeType::Float
        );
    }

    #[test]
    fn test_node_type_display() {
        assert_eq!(NodeType::Float.to_string(), "float");
        assert_eq!(NodeType::Vec3.to_string(), "vec3");
        assert_eq!(NodeType::Mat4.to_string(), "mat4");
        assert_eq!(NodeType::Color.to_string(), "color");
        assert_eq!(NodeType::Texture2D.to_string(), "texture");
        assert_eq!(NodeType::Unknown.to_string(), "unknown");
    }

    // === SwizzleMask ===

    #[test]
    fn swizzle_mask_parse() {
        // singles
        assert_eq!("x".parse::<SwizzleMask>(), Ok(SwizzleMask::X));
        assert_eq!("y".parse::<SwizzleMask>(), Ok(SwizzleMask::Y));
        assert_eq!("z".parse::<SwizzleMask>(), Ok(SwizzleMask::Z));
        assert_eq!("w".parse::<SwizzleMask>(), Ok(SwizzleMask::W));
        assert_eq!("r".parse::<SwizzleMask>(), Ok(SwizzleMask::R));
        assert_eq!("g".parse::<SwizzleMask>(), Ok(SwizzleMask::G));
        assert_eq!("b".parse::<SwizzleMask>(), Ok(SwizzleMask::B));
        assert_eq!("a".parse::<SwizzleMask>(), Ok(SwizzleMask::A));

        // pairs
        assert_eq!("xy".parse::<SwizzleMask>(), Ok(SwizzleMask::XY));
        assert_eq!("xz".parse::<SwizzleMask>(), Ok(SwizzleMask::XZ));
        assert_eq!("xw".parse::<SwizzleMask>(), Ok(SwizzleMask::XW));
        assert_eq!("yz".parse::<SwizzleMask>(), Ok(SwizzleMask::YZ));
        assert_eq!("yw".parse::<SwizzleMask>(), Ok(SwizzleMask::YW));
        assert_eq!("zw".parse::<SwizzleMask>(), Ok(SwizzleMask::ZW));
        assert_eq!("rg".parse::<SwizzleMask>(), Ok(SwizzleMask::RG));
        assert_eq!("rb".parse::<SwizzleMask>(), Ok(SwizzleMask::RB));
        assert_eq!("ra".parse::<SwizzleMask>(), Ok(SwizzleMask::RA));
        assert_eq!("gb".parse::<SwizzleMask>(), Ok(SwizzleMask::GB));
        assert_eq!("ga".parse::<SwizzleMask>(), Ok(SwizzleMask::GA));
        assert_eq!("ba".parse::<SwizzleMask>(), Ok(SwizzleMask::BA));

        // triples
        assert_eq!("xyz".parse::<SwizzleMask>(), Ok(SwizzleMask::XYZ));
        assert_eq!("xyw".parse::<SwizzleMask>(), Ok(SwizzleMask::XYW));
        assert_eq!("xzw".parse::<SwizzleMask>(), Ok(SwizzleMask::XZW));
        assert_eq!("yzw".parse::<SwizzleMask>(), Ok(SwizzleMask::YZW));
        assert_eq!("rgb".parse::<SwizzleMask>(), Ok(SwizzleMask::RGB));
        assert_eq!("rga".parse::<SwizzleMask>(), Ok(SwizzleMask::RGA));
        assert_eq!("rba".parse::<SwizzleMask>(), Ok(SwizzleMask::RBA));
        assert_eq!("gba".parse::<SwizzleMask>(), Ok(SwizzleMask::GBA));

        // quads
        assert_eq!("xyzw".parse::<SwizzleMask>(), Ok(SwizzleMask::XYZW));
        assert_eq!("rgba".parse::<SwizzleMask>(), Ok(SwizzleMask::RGBA));

        // non-canonical sequences -> Custom
        let xg = "xg".parse::<SwizzleMask>().unwrap();
        assert!(matches!(xg, SwizzleMask::Custom(_)));
        assert_eq!(xg.components(), [0, 1, 0, 0]);
        assert_eq!(xg.len(), 2);

        let rrr = "rrr".parse::<SwizzleMask>().unwrap();
        assert!(matches!(rrr, SwizzleMask::Custom(_)));
        assert_eq!(rrr.components(), [0, 0, 0, 0]);
        assert_eq!(rrr.len(), 3);

        // stpq texture-coordinate aliases
        let stpq = "stpq".parse::<SwizzleMask>().unwrap();
        assert!(matches!(stpq, SwizzleMask::Custom(_)));
        assert_eq!(stpq.components(), [0, 1, 2, 3]);
        assert_eq!(stpq.len(), 4);

        let s = "s".parse::<SwizzleMask>().unwrap();
        assert_eq!(s.components(), [0, 0, 0, 0]);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn test_swizzle_mask_parse_errors() {
        assert!("".parse::<SwizzleMask>().is_err());
        assert!("xyzwv".parse::<SwizzleMask>().is_err());
        assert!("xyzwxyz".parse::<SwizzleMask>().is_err());
        assert!("x5".parse::<SwizzleMask>().is_err());
        assert!("x y".parse::<SwizzleMask>().is_err());
        assert!("X".parse::<SwizzleMask>().is_err());

        let err = "".parse::<SwizzleMask>().unwrap_err();
        assert_eq!(err.input, "");
        assert!(err.reason.contains("empty"));
    }

    #[test]
    fn test_swizzle_mask_components() {
        assert_eq!(SwizzleMask::X.components(), [0, 0, 0, 0]);
        assert_eq!(SwizzleMask::Y.components(), [1, 0, 0, 0]);
        assert_eq!(SwizzleMask::Z.components(), [2, 0, 0, 0]);
        assert_eq!(SwizzleMask::W.components(), [3, 0, 0, 0]);
        assert_eq!(SwizzleMask::R.components(), [0, 0, 0, 0]);
        assert_eq!(SwizzleMask::G.components(), [1, 0, 0, 0]);
        assert_eq!(SwizzleMask::B.components(), [2, 0, 0, 0]);
        assert_eq!(SwizzleMask::A.components(), [3, 0, 0, 0]);
        assert_eq!(SwizzleMask::XY.components(), [0, 1, 0, 0]);
        assert_eq!(SwizzleMask::XYZ.components(), [0, 1, 2, 0]);
        assert_eq!(SwizzleMask::XYZW.components(), [0, 1, 2, 3]);
        assert_eq!(SwizzleMask::RGBA.components(), [0, 1, 2, 3]);
        assert_eq!(SwizzleMask::RGB.components(), [0, 1, 2, 0]);
    }

    #[test]
    fn test_swizzle_mask_len() {
        assert_eq!(SwizzleMask::X.len(), 1);
        assert_eq!(SwizzleMask::R.len(), 1);
        assert_eq!(SwizzleMask::XY.len(), 2);
        assert_eq!(SwizzleMask::RG.len(), 2);
        assert_eq!(SwizzleMask::XYZ.len(), 3);
        assert_eq!(SwizzleMask::RGB.len(), 3);
        assert_eq!(SwizzleMask::XYZW.len(), 4);
        assert_eq!(SwizzleMask::RGBA.len(), 4);
    }

    #[test]
    fn test_swizzle_mask_component() {
        assert_eq!(SwizzleMask::XYZ.component(0), Some(0));
        assert_eq!(SwizzleMask::XYZ.component(1), Some(1));
        assert_eq!(SwizzleMask::XYZ.component(2), Some(2));
        assert_eq!(SwizzleMask::XYZ.component(3), None);
        assert_eq!(SwizzleMask::X.component(0), Some(0));
        assert_eq!(SwizzleMask::X.component(1), None);
    }

    #[test]
    fn test_swizzle_mask_display() {
        assert_eq!(SwizzleMask::X.to_string(), "x");
        assert_eq!(SwizzleMask::R.to_string(), "r");
        assert_eq!(SwizzleMask::XY.to_string(), "xy");
        assert_eq!(SwizzleMask::XYZ.to_string(), "xyz");
        assert_eq!(SwizzleMask::XYZW.to_string(), "xyzw");
        assert_eq!(SwizzleMask::RGBA.to_string(), "rgba");
        assert_eq!(SwizzleMask::RGB.to_string(), "rgb");

        // Custom masks display in xyzw spelling
        let xg = "xg".parse::<SwizzleMask>().unwrap();
        assert_eq!(xg.to_string(), "xy");
        let rrr = "rrr".parse::<SwizzleMask>().unwrap();
        assert_eq!(rrr.to_string(), "xxx");
        let stpq = "stpq".parse::<SwizzleMask>().unwrap();
        assert_eq!(stpq.to_string(), "xyzw");
    }

    #[test]
    fn test_swizzle_mask_to_wgsl_string() {
        assert_eq!(SwizzleMask::XYZ.to_wgsl_string(), ".xyz");
        assert_eq!(SwizzleMask::RGBA.to_wgsl_string(), ".rgba");
        assert_eq!(SwizzleMask::X.to_wgsl_string(), ".x");
    }

    #[test]
    fn test_swizzle_mask_roundtrip() {
        for spelling in [
            "x", "y", "z", "w", "r", "g", "b", "a", "xy", "xz", "xw", "yz", "yw", "zw", "xyz",
            "xyw", "xzw", "yzw", "xyzw", "rg", "rb", "ra", "gb", "ga", "ba", "rgb", "rga", "rba",
            "gba", "rgba",
        ] {
            let mask = spelling.parse::<SwizzleMask>().unwrap();
            assert_eq!(
                mask.to_string(),
                spelling,
                "roundtrip failed for {spelling}"
            );
            assert_eq!(mask.as_str(), Some(spelling));
        }
    }

    #[test]
    fn test_swizzle_mask_as_str() {
        assert_eq!(SwizzleMask::X.as_str(), Some("x"));
        assert_eq!(SwizzleMask::RGBA.as_str(), Some("rgba"));
        assert_eq!(SwizzleMask::Custom(0).as_str(), None);
        assert!(SwizzleMask::X.is_canonical());
        assert!(!SwizzleMask::Custom(0).is_canonical());
    }

    #[test]
    fn test_swizzle_mask_from_components() {
        assert_eq!(SwizzleMask::from_components(&[0]), Some(SwizzleMask::X));
        assert_eq!(SwizzleMask::from_components(&[0, 1]), Some(SwizzleMask::XY));
        assert_eq!(
            SwizzleMask::from_components(&[0, 1, 2]),
            Some(SwizzleMask::XYZ)
        );
        assert_eq!(
            SwizzleMask::from_components(&[0, 1, 2, 3]),
            Some(SwizzleMask::XYZW)
        );
        assert_eq!(
            SwizzleMask::from_components(&[0, 0, 0]),
            Some(SwizzleMask::Custom(0x0300))
        );
        assert_eq!(SwizzleMask::from_components(&[]), None);
        assert_eq!(SwizzleMask::from_components(&[0, 1, 2, 3, 0]), None);
        assert_eq!(SwizzleMask::from_components(&[4]), None);
    }

    #[test]
    fn test_swizzle_mask_rgba_semantic_equality() {
        // R and X are distinct variants but select the same component.
        assert_ne!(SwizzleMask::R, SwizzleMask::X);
        assert_eq!(SwizzleMask::R.components(), SwizzleMask::X.components());
        assert_eq!(
            SwizzleMask::RGBA.components(),
            SwizzleMask::XYZW.components()
        );
        assert_eq!(SwizzleMask::RGBA.len(), SwizzleMask::XYZW.len());
    }

    // === UniformType / UniformDecl ===

    #[test]
    fn test_uniform_type_wgsl() {
        assert_eq!(UniformType::F32.wgsl_type(), "f32");
        assert_eq!(UniformType::Vec3.wgsl_type(), "vec3<f32>");
        assert_eq!(UniformType::Mat4.wgsl_type(), "mat4x4<f32>");
        assert_eq!(UniformType::Color.wgsl_type(), "vec3<f32>");
        assert_eq!(UniformType::Texture2D.wgsl_type(), "texture_2d<f32>");
        assert_eq!(UniformType::Sampler.wgsl_type(), "sampler");
        assert_eq!(UniformType::Bool.wgsl_type(), "bool");
        assert_eq!(UniformType::I32.wgsl_type(), "i32");
        assert_eq!(UniformType::U32.wgsl_type(), "u32");
        // WGSL 2.0 spelling (naga 31 rejects the legacy `ivec2` / `uvec2`).
        assert_eq!(UniformType::Ivec2.wgsl_type(), "vec2<i32>");
        assert_eq!(UniformType::Ivec3.wgsl_type(), "vec3<i32>");
        assert_eq!(UniformType::Ivec4.wgsl_type(), "vec4<i32>");
        assert_eq!(UniformType::Uvec2.wgsl_type(), "vec2<u32>");
        assert_eq!(UniformType::Uvec3.wgsl_type(), "vec3<u32>");
        assert_eq!(UniformType::Uvec4.wgsl_type(), "vec4<u32>");
        assert_eq!(UniformType::Ivec2.wgsl_base_name(), "vec2");
        assert_eq!(UniformType::Uvec4.wgsl_base_name(), "vec4");
    }

    #[test]
    fn test_uniform_type_from_node_type() {
        assert_eq!(
            UniformType::from_node_type(NodeType::Float),
            Some(UniformType::F32)
        );
        assert_eq!(
            UniformType::from_node_type(NodeType::Vec3),
            Some(UniformType::Vec3)
        );
        assert_eq!(
            UniformType::from_node_type(NodeType::Color),
            Some(UniformType::Vec3)
        );
        assert_eq!(
            UniformType::from_node_type(NodeType::Mat4),
            Some(UniformType::Mat4)
        );
        assert_eq!(
            UniformType::from_node_type(NodeType::Texture2D),
            Some(UniformType::Texture2D)
        );
        assert_eq!(UniformType::from_node_type(NodeType::Void), None);
        assert_eq!(UniformType::from_node_type(NodeType::Unknown), None);
    }

    #[test]
    fn test_uniform_type_size() {
        assert_eq!(UniformType::F32.size(), 4);
        assert_eq!(UniformType::Vec2.size(), 8);
        assert_eq!(UniformType::Vec3.size(), 12);
        assert_eq!(UniformType::Vec4.size(), 16);
        assert_eq!(UniformType::Mat2.size(), 16);
        assert_eq!(UniformType::Mat3.size(), 36);
        assert_eq!(UniformType::Mat4.size(), 64);
        assert_eq!(UniformType::Color.size(), 12);
        assert_eq!(UniformType::Texture2D.size(), 0);
        assert_eq!(UniformType::Sampler.size(), 0);
    }

    #[test]
    fn test_uniform_decl() {
        let decl = UniformDecl::new("u_camera", UniformType::Mat4, 0);
        assert_eq!(decl.name, "u_camera");
        assert_eq!(decl.ty, UniformType::Mat4);
        assert_eq!(decl.binding, 0);

        let decl2 = UniformDecl {
            name: "u_camera".to_string(),
            ty: UniformType::Mat4,
            binding: 0,
        };
        assert_eq!(decl, decl2);
        assert_eq!(decl.clone(), decl);
    }

    // === VarId / FunctionId ===

    #[test]
    fn test_var_id() {
        let id = VarId::new(42);
        assert_eq!(id.index(), 42);
        assert_eq!(id, VarId(42));
        assert_eq!(u32::from(id), 42);
        assert_eq!(VarId::from(42u32), id);
        assert_eq!(id.to_string(), "VarId(42)");
        assert_eq!(VarId::default(), VarId(0));
    }

    #[test]
    fn test_function_id() {
        let id = FunctionId::new(7);
        assert_eq!(id.index(), 7);
        assert_eq!(id, FunctionId(7));
        assert_eq!(u32::from(id), 7);
        assert_eq!(FunctionId::from(7u32), id);
        assert_eq!(id.to_string(), "FunctionId(7)");
        assert_eq!(FunctionId::default(), FunctionId(0));
    }

    #[test]
    fn test_var_function_id_ord_hash() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut ids = vec![VarId::new(3), VarId::new(1), VarId::new(2)];
        ids.sort();
        assert_eq!(ids, vec![VarId::new(1), VarId::new(2), VarId::new(3)]);

        let mut h1 = DefaultHasher::new();
        let mut h2 = DefaultHasher::new();
        VarId::new(5).hash(&mut h1);
        VarId::new(5).hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());

        let mut fids = vec![FunctionId::new(3), FunctionId::new(1)];
        fids.sort();
        assert_eq!(fids, vec![FunctionId::new(1), FunctionId::new(3)]);
    }
}
