//! Accessor nodes: `uv()`, `position()`, `normal()`, `color()`, `time()`, ...
//!
//! 1:1 port of the TSL accessor functions from Three.js r188
//! ([`src/nodes/accessors/`](https://github.com/mrdoob/three.js/tree/dev/src/nodes/accessors)).
//!
//! ## Design
//!
//! In JavaScript, TSL nodes are objects created standalone
//! (`export const uv = (index = 0) => attribute('uv', 'vec2')`). In Rust,
//! nodes live in a [`NodeArena`], so every accessor takes `&mut NodeArena`
//! as its first argument and returns the allocated [`NodeId`]:
//!
//! ```rust
//! use three_tsl::{NodeArena, uv, position, normal};
//!
//! let mut arena = NodeArena::new();
//! let uv = uv(&mut arena);
//! let pos = position(&mut arena);
//! let nrm = normal(&mut arena);
//! ```
//!
//! For ergonomic chaining, the same constructors are exposed as methods on
//! [`NodeArena`] (e.g. `arena.uv()`).
//!
//! ## Contract mapping
//!
//! | Contract (section 9.2) | Rust signature | Upstream |
//! | --- | --- | --- |
//! | `uv() -> NodeId` | `uv(arena: &mut NodeArena) -> NodeId` | `uv()` in `UV.js` |
//! | `uv2() -> NodeId` | `uv2(arena: &mut NodeArena) -> NodeId` | `uv(1)` |
//! | `uv3() -> NodeId` | `uv3(arena: &mut NodeArena) -> NodeId` | `uv(2)` |
//! | `position() -> NodeId` | `position(arena) -> NodeId` | `positionGeometry` |
//! | `position_world() -> NodeId` | `position_world(arena) -> NodeId` | `positionWorld` |
//! | `position_local() -> NodeId` | `position_local(arena) -> NodeId` | `positionLocal` |
//! | `normal() -> NodeId` | `normal(arena) -> NodeId` | `normalGeometry` |
//! | `normal_world() -> NodeId` | `normal_world(arena) -> NodeId` | `normalWorld` |
//! | `normal_view() -> NodeId` | `normal_view(arena) -> NodeId` | `normalView` |
//! | `view_direction() -> NodeId` | `view_direction(arena) -> NodeId` | `positionViewDirection` |
//! | `camera_position() -> NodeId` | `camera_position(arena) -> NodeId` | `cameraPosition` |
//! | `color() -> NodeId` | `color(arena) -> NodeId` | `color()` (ConvertType) |
//! | `alpha() -> NodeId` | `alpha(arena) -> NodeId` | `alpha` |
//! | `vertex_color() -> NodeId` | `vertex_color(arena) -> NodeId` | `vertexColor()` |
//! | `time() -> NodeId` | `time(arena) -> NodeId` | `time` |
//! | `timer() -> NodeId` | `timer(arena) -> NodeId` | `deltaTime` |
//! | `frame_id() -> NodeId` | `frame_id(arena) -> NodeId` | `frameId` |
//! | `instance_index() -> NodeId` | `instance_index(arena) -> NodeId` | `instanceIndex` |
//! | `front_facing() -> NodeId` | `front_facing(arena) -> NodeId` | `frontFacing` |
//! | `model_view_matrix() -> NodeId` | `model_view_matrix(arena) -> NodeId` | `modelViewMatrix` |
//! | `projection_matrix() -> NodeId` | `projection_matrix(arena) -> NodeId` | `cameraProjectionMatrix` |
//! | `normal_matrix() -> NodeId` | `normal_matrix(arena) -> NodeId` | `modelNormalMatrix` |
//! | `model_matrix() -> NodeId` | `model_matrix(arena) -> NodeId` | `modelWorldMatrix` |
//! | `view_matrix() -> NodeId` | `view_matrix(arena) -> NodeId` | `cameraViewMatrix` |

use crate::node::{Node, NodeArena, NodeId};

/// Returns the `uv` vertex attribute at channel 0 (vec2).
///
/// Upstream: `uv()` in `src/nodes/accessors/UV.js` —
/// `attribute('uv', 'vec2')`.
#[must_use]
pub fn uv(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Uv { channel: 0 })
}

/// Returns the `uv` vertex attribute at the given channel (vec2).
///
/// Upstream: `uv(index)` in `src/nodes/accessors/UV.js` —
/// `attribute('uv' + (index > 0 ? index : ''), 'vec2')`.
#[must_use]
pub fn uv_channel(arena: &mut NodeArena, channel: u32) -> NodeId {
    arena.insert(Node::Uv { channel })
}

/// Returns the `uv1` vertex attribute (vec2).
///
/// Upstream: `uv(1)` in `src/nodes/accessors/UV.js`.
#[must_use]
pub fn uv2(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Uv2)
}

/// Returns the `uv2` vertex attribute (vec2).
///
/// Upstream: `uv(2)` in `src/nodes/accessors/UV.js`.
#[must_use]
pub fn uv3(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Uv3)
}

/// Returns the `position` vertex attribute (vec3).
///
/// Upstream: `positionGeometry` in `src/nodes/accessors/Position.js` —
/// `attribute('position', 'vec3')`.
#[must_use]
pub fn position(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Position)
}

/// Returns the vertex position in world space (vec3).
///
/// Upstream: `positionWorld` in `src/nodes/accessors/Position.js` —
/// `modelWorldMatrix.mul(positionLocal).xyz`.
#[must_use]
pub fn position_world(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::PositionWorld)
}

/// Returns the transformed vertex position in local space (vec3).
///
/// Upstream: `positionLocal` in `src/nodes/accessors/Position.js` —
/// `positionGeometry.toVarying('positionLocal')`.
#[must_use]
pub fn position_local(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::PositionLocal)
}

/// Returns the vertex position in view space (vec3).
///
/// Upstream: `positionView` in `src/nodes/accessors/Position.js`.
#[must_use]
pub fn view_position(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ViewPosition)
}

/// Returns the `normal` vertex attribute (vec3).
///
/// Upstream: `normalGeometry` in `src/nodes/accessors/Normal.js` —
/// `attribute('normal', 'vec3')`.
#[must_use]
pub fn normal(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Normal)
}

/// Returns the vertex normal in world space (vec3).
///
/// Upstream: `normalWorld` in `src/nodes/accessors/Normal.js`.
#[must_use]
pub fn normal_world(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::NormalWorld)
}

/// Returns the vertex normal in local space (vec3).
///
/// Upstream: `normalLocal` in `src/nodes/accessors/Normal.js`.
#[must_use]
pub fn normal_local(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::NormalLocal)
}

/// Returns the shading normal in view space (vec3).
///
/// Upstream: `normalView` in `src/nodes/accessors/Normal.js`.
#[must_use]
pub fn normal_view(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::NormalView)
}

/// Returns the normalized direction from the fragment toward the camera in
/// view space (vec3).
///
/// Upstream: `positionViewDirection` in `src/nodes/accessors/Position.js`.
#[must_use]
pub fn view_direction(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ViewDirection)
}

/// Returns the camera position in world space (vec3).
///
/// Upstream: `cameraPosition` in `src/nodes/accessors/Camera.js`.
#[must_use]
pub fn camera_position(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::CameraPosition)
}

/// Returns the default color (vec3).
///
/// Upstream: `color()` in `src/nodes/tsl/TSLCore.js` —
/// `new ConvertType('color')`.
#[must_use]
pub fn color(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ColorConvert { node: None })
}

/// Converts the value of `node` to a color (vec3).
///
/// Upstream: `color(value)` in `src/nodes/tsl/TSLCore.js` —
/// `new ConvertType('color')(value)`.
#[must_use]
pub fn color_from(arena: &mut NodeArena, node: NodeId) -> NodeId {
    arena.insert(Node::ColorConvert { node: Some(node) })
}

/// Returns the fragment alpha (float).
#[must_use]
pub fn alpha(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Alpha)
}

/// Returns the `color` vertex attribute (vec4).
///
/// Upstream: `vertexColor()` in `src/nodes/accessors/VertexColorNode.js`.
#[must_use]
pub fn vertex_color(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::VertexColor)
}

/// Returns the elapsed time in seconds (float).
///
/// Upstream: `time` in `src/nodes/utils/Timer.js` —
/// `uniform(0).onRenderUpdate(frame => frame.time)`.
#[must_use]
pub fn time(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Time)
}

/// Returns the delta time in seconds (float).
///
/// Upstream: `deltaTime` in `src/nodes/utils/Timer.js`.
#[must_use]
pub fn timer(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::Timer)
}

/// Returns the current frame ID (uint).
///
/// Upstream: `frameId` in `src/nodes/utils/Timer.js` —
/// `uniform(0, 'uint').onRenderUpdate(frame => frame.frameId)`.
#[must_use]
pub fn frame_id(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::FrameId)
}

/// Returns the instance index (uint).
///
/// Upstream: `instanceIndex` in `src/nodes/core/IndexNode.js` —
/// `nodeImmutable(IndexNode, IndexNode.INSTANCE)`.
#[must_use]
pub fn instance_index(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::InstanceIndex)
}

/// Returns the draw call index (uint).
///
/// Upstream: `drawIndex` in `src/nodes/core/IndexNode.js` —
/// `nodeImmutable(IndexNode, IndexNode.DRAW)`.
#[must_use]
pub fn draw_id(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::DrawId)
}

/// Returns whether the current fragment is front-facing (bool).
///
/// Upstream: `frontFacing` in `src/nodes/display/FrontFacingNode.js`.
#[must_use]
pub fn front_facing(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::FrontFacing)
}

/// Returns the model-view matrix (mat4).
///
/// Upstream: `modelViewMatrix` in `src/nodes/accessors/ModelNode.js`.
#[must_use]
pub fn model_view_matrix(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ModelViewMatrix)
}

/// Returns the camera projection matrix (mat4).
///
/// Upstream: `cameraProjectionMatrix` in `src/nodes/accessors/Camera.js`.
#[must_use]
pub fn projection_matrix(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ProjectionMatrix)
}

/// Returns the normal matrix (mat3).
///
/// Upstream: `modelNormalMatrix` in `src/nodes/accessors/ModelNode.js`.
#[must_use]
pub fn normal_matrix(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::NormalMatrix)
}

/// Returns the object's world matrix (mat4).
///
/// Upstream: `modelWorldMatrix` in `src/nodes/accessors/ModelNode.js`.
#[must_use]
pub fn model_matrix(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ModelMatrix)
}

/// Returns the camera view matrix (mat4).
///
/// Upstream: `cameraViewMatrix` in `src/nodes/accessors/Camera.js`.
#[must_use]
pub fn view_matrix(arena: &mut NodeArena) -> NodeId {
    arena.insert(Node::ViewMatrix)
}

// ===========================================================================
// Method equivalents on NodeArena for ergonomic chaining.
// ===========================================================================

impl NodeArena {
    /// Method equivalent of [`uv`].
    #[must_use]
    pub fn uv(&mut self) -> NodeId {
        uv(self)
    }

    /// Method equivalent of [`uv_channel`].
    #[must_use]
    pub fn uv_channel(&mut self, channel: u32) -> NodeId {
        uv_channel(self, channel)
    }

    /// Method equivalent of [`uv2`].
    #[must_use]
    pub fn uv2(&mut self) -> NodeId {
        uv2(self)
    }

    /// Method equivalent of [`uv3`].
    #[must_use]
    pub fn uv3(&mut self) -> NodeId {
        uv3(self)
    }

    /// Method equivalent of [`position`].
    #[must_use]
    pub fn position(&mut self) -> NodeId {
        position(self)
    }

    /// Method equivalent of [`position_world`].
    #[must_use]
    pub fn position_world(&mut self) -> NodeId {
        position_world(self)
    }

    /// Method equivalent of [`position_local`].
    #[must_use]
    pub fn position_local(&mut self) -> NodeId {
        position_local(self)
    }

    /// Method equivalent of [`view_position`].
    #[must_use]
    pub fn view_position(&mut self) -> NodeId {
        view_position(self)
    }

    /// Method equivalent of [`normal`].
    #[must_use]
    pub fn normal(&mut self) -> NodeId {
        normal(self)
    }

    /// Method equivalent of [`normal_world`].
    #[must_use]
    pub fn normal_world(&mut self) -> NodeId {
        normal_world(self)
    }

    /// Method equivalent of [`normal_local`].
    #[must_use]
    pub fn normal_local(&mut self) -> NodeId {
        normal_local(self)
    }

    /// Method equivalent of [`normal_view`].
    #[must_use]
    pub fn normal_view(&mut self) -> NodeId {
        normal_view(self)
    }

    /// Method equivalent of [`view_direction`].
    #[must_use]
    pub fn view_direction(&mut self) -> NodeId {
        view_direction(self)
    }

    /// Method equivalent of [`camera_position`].
    #[must_use]
    pub fn camera_position(&mut self) -> NodeId {
        camera_position(self)
    }

    /// Method equivalent of [`color`].
    #[must_use]
    pub fn color(&mut self) -> NodeId {
        color(self)
    }

    /// Method equivalent of [`color_from`].
    #[must_use]
    pub fn color_from(&mut self, node: NodeId) -> NodeId {
        color_from(self, node)
    }

    /// Method equivalent of [`alpha`].
    #[must_use]
    pub fn alpha(&mut self) -> NodeId {
        alpha(self)
    }

    /// Method equivalent of [`vertex_color`].
    #[must_use]
    pub fn vertex_color(&mut self) -> NodeId {
        vertex_color(self)
    }

    /// Method equivalent of [`time`].
    #[must_use]
    pub fn time(&mut self) -> NodeId {
        time(self)
    }

    /// Method equivalent of [`timer`].
    #[must_use]
    pub fn timer(&mut self) -> NodeId {
        timer(self)
    }

    /// Method equivalent of [`frame_id`].
    #[must_use]
    pub fn frame_id(&mut self) -> NodeId {
        frame_id(self)
    }

    /// Method equivalent of [`instance_index`].
    #[must_use]
    pub fn instance_index(&mut self) -> NodeId {
        instance_index(self)
    }

    /// Method equivalent of [`draw_id`].
    #[must_use]
    pub fn draw_id(&mut self) -> NodeId {
        draw_id(self)
    }

    /// Method equivalent of [`front_facing`].
    #[must_use]
    pub fn front_facing(&mut self) -> NodeId {
        front_facing(self)
    }

    /// Method equivalent of [`model_view_matrix`].
    #[must_use]
    pub fn model_view_matrix(&mut self) -> NodeId {
        model_view_matrix(self)
    }

    /// Method equivalent of [`projection_matrix`].
    #[must_use]
    pub fn projection_matrix(&mut self) -> NodeId {
        projection_matrix(self)
    }

    /// Method equivalent of [`normal_matrix`].
    #[must_use]
    pub fn normal_matrix(&mut self) -> NodeId {
        normal_matrix(self)
    }

    /// Method equivalent of [`model_matrix`].
    #[must_use]
    pub fn model_matrix(&mut self) -> NodeId {
        model_matrix(self)
    }

    /// Method equivalent of [`view_matrix`].
    #[must_use]
    pub fn view_matrix(&mut self) -> NodeId {
        view_matrix(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NodeType;

    // === UV accessors ===

    #[test]
    fn accessor_uv_position_normal() {
        let mut arena = NodeArena::new();

        let uv0 = uv(&mut arena);
        let uv1 = uv2(&mut arena);
        let uv2_ = uv3(&mut arena);
        let uv_ch = uv_channel(&mut arena, 3);
        let pos = position(&mut arena);
        let pos_world = position_world(&mut arena);
        let pos_local = position_local(&mut arena);
        let nrm = normal(&mut arena);
        let nrm_world = normal_world(&mut arena);
        let nrm_local = normal_local(&mut arena);
        let nrm_view = normal_view(&mut arena);

        assert_eq!(arena.get(uv0), Some(&Node::Uv { channel: 0 }));
        assert_eq!(arena.get(uv1), Some(&Node::Uv2));
        assert_eq!(arena.get(uv2_), Some(&Node::Uv3));
        assert_eq!(arena.get(uv_ch), Some(&Node::Uv { channel: 3 }));
        assert_eq!(arena.get(pos), Some(&Node::Position));
        assert_eq!(arena.get(pos_world), Some(&Node::PositionWorld));
        assert_eq!(arena.get(pos_local), Some(&Node::PositionLocal));
        assert_eq!(arena.get(nrm), Some(&Node::Normal));
        assert_eq!(arena.get(nrm_world), Some(&Node::NormalWorld));
        assert_eq!(arena.get(nrm_local), Some(&Node::NormalLocal));
        assert_eq!(arena.get(nrm_view), Some(&Node::NormalView));

        assert_eq!(arena.node_type(uv0), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(uv1), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(uv2_), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(uv_ch), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(pos), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(pos_world), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(pos_local), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(nrm), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(nrm_world), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(nrm_local), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(nrm_view), Ok(NodeType::Vec3));
    }

    #[test]
    fn test_accessor_uv_method_equivalents() {
        let mut arena = NodeArena::new();
        let a = arena.uv();
        let b = arena.uv2();
        let c = arena.uv3();
        let d = arena.uv_channel(5);
        assert_eq!(arena.get(a), Some(&Node::Uv { channel: 0 }));
        assert_eq!(arena.get(b), Some(&Node::Uv2));
        assert_eq!(arena.get(c), Some(&Node::Uv3));
        assert_eq!(arena.get(d), Some(&Node::Uv { channel: 5 }));
    }

    // === Matrices ===

    #[test]
    fn accessor_matrices() {
        let mut arena = NodeArena::new();

        let mv = model_view_matrix(&mut arena);
        let proj = projection_matrix(&mut arena);
        let nmat = normal_matrix(&mut arena);
        let model = model_matrix(&mut arena);
        let view = view_matrix(&mut arena);

        assert_eq!(arena.get(mv), Some(&Node::ModelViewMatrix));
        assert_eq!(arena.get(proj), Some(&Node::ProjectionMatrix));
        assert_eq!(arena.get(nmat), Some(&Node::NormalMatrix));
        assert_eq!(arena.get(model), Some(&Node::ModelMatrix));
        assert_eq!(arena.get(view), Some(&Node::ViewMatrix));

        assert_eq!(arena.node_type(mv), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(proj), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(nmat), Ok(NodeType::Mat3));
        assert_eq!(arena.node_type(model), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(view), Ok(NodeType::Mat4));
    }

    #[test]
    fn test_accessor_matrix_method_equivalents() {
        let mut arena = NodeArena::new();
        let _ = arena.model_view_matrix();
        let _ = arena.projection_matrix();
        let _ = arena.normal_matrix();
        let _ = arena.model_matrix();
        let _ = arena.view_matrix();
        assert_eq!(arena.len(), 5);
    }

    // === Time / frame ===

    #[test]
    fn accessor_time_frame() {
        let mut arena = NodeArena::new();

        let t = time(&mut arena);
        let timer = timer(&mut arena);
        let fid = frame_id(&mut arena);
        let ii = instance_index(&mut arena);
        let did = draw_id(&mut arena);
        let ff = front_facing(&mut arena);

        assert_eq!(arena.get(t), Some(&Node::Time));
        assert_eq!(arena.get(timer), Some(&Node::Timer));
        assert_eq!(arena.get(fid), Some(&Node::FrameId));
        assert_eq!(arena.get(ii), Some(&Node::InstanceIndex));
        assert_eq!(arena.get(did), Some(&Node::DrawId));
        assert_eq!(arena.get(ff), Some(&Node::FrontFacing));

        assert_eq!(arena.node_type(t), Ok(NodeType::Float));
        assert_eq!(arena.node_type(timer), Ok(NodeType::Float));
        assert_eq!(arena.node_type(fid), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(ii), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(did), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(ff), Ok(NodeType::Bool));
    }

    #[test]
    fn test_accessor_time_method_equivalents() {
        let mut arena = NodeArena::new();
        let _ = arena.time();
        let _ = arena.timer();
        let _ = arena.frame_id();
        let _ = arena.instance_index();
        let _ = arena.draw_id();
        let _ = arena.front_facing();
        assert_eq!(arena.len(), 6);
    }

    // === Color / alpha / vertex color ===

    #[test]
    fn test_accessor_color_alpha_vertex_color() {
        let mut arena = NodeArena::new();

        let c = color(&mut arena);
        let input = arena.insert(Node::Float(0.5));
        let c2 = color_from(&mut arena, input);
        let a = alpha(&mut arena);
        let vc = vertex_color(&mut arena);

        assert_eq!(arena.get(c), Some(&Node::ColorConvert { node: None }));
        assert_eq!(
            arena.get(c2),
            Some(&Node::ColorConvert { node: Some(input) })
        );
        assert_eq!(arena.get(a), Some(&Node::Alpha));
        assert_eq!(arena.get(vc), Some(&Node::VertexColor));

        assert_eq!(arena.node_type(c), Ok(NodeType::Color));
        assert_eq!(arena.node_type(c2), Ok(NodeType::Color));
        assert_eq!(arena.node_type(a), Ok(NodeType::Float));
        assert_eq!(arena.node_type(vc), Ok(NodeType::Vec4));
    }

    #[test]
    fn test_accessor_color_method_equivalents() {
        let mut arena = NodeArena::new();
        let c = arena.color();
        let input = arena.insert(Node::Float(0.5));
        let c2 = arena.color_from(input);
        let a = arena.alpha();
        let vc = arena.vertex_color();
        assert_eq!(arena.get(c), Some(&Node::ColorConvert { node: None }));
        assert_eq!(
            arena.get(c2),
            Some(&Node::ColorConvert { node: Some(input) })
        );
        assert_eq!(arena.get(a), Some(&Node::Alpha));
        assert_eq!(arena.get(vc), Some(&Node::VertexColor));
    }

    // === View direction / camera position ===

    #[test]
    fn test_accessor_view_direction_camera_position() {
        let mut arena = NodeArena::new();

        let vd = view_direction(&mut arena);
        let cp = camera_position(&mut arena);
        let vp = view_position(&mut arena);

        assert_eq!(arena.get(vd), Some(&Node::ViewDirection));
        assert_eq!(arena.get(cp), Some(&Node::CameraPosition));
        assert_eq!(arena.get(vp), Some(&Node::ViewPosition));

        assert_eq!(arena.node_type(vd), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(cp), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(vp), Ok(NodeType::Vec3));
    }

    #[test]
    fn test_accessor_view_method_equivalents() {
        let mut arena = NodeArena::new();
        let _ = arena.view_direction();
        let _ = arena.camera_position();
        let _ = arena.view_position();
        assert_eq!(arena.len(), 3);
    }

    // === Method equivalents for position / normal ===

    #[test]
    fn test_accessor_position_normal_method_equivalents() {
        let mut arena = NodeArena::new();
        let p = arena.position();
        let pw = arena.position_world();
        let pl = arena.position_local();
        let n = arena.normal();
        let nw = arena.normal_world();
        let nl = arena.normal_local();
        let nv = arena.normal_view();

        assert_eq!(arena.get(p), Some(&Node::Position));
        assert_eq!(arena.get(pw), Some(&Node::PositionWorld));
        assert_eq!(arena.get(pl), Some(&Node::PositionLocal));
        assert_eq!(arena.get(n), Some(&Node::Normal));
        assert_eq!(arena.get(nw), Some(&Node::NormalWorld));
        assert_eq!(arena.get(nl), Some(&Node::NormalLocal));
        assert_eq!(arena.get(nv), Some(&Node::NormalView));
    }

    // === Allocation order ===

    #[test]
    fn test_accessor_allocation_order() {
        let mut arena = NodeArena::new();
        let a = uv(&mut arena);
        let b = position(&mut arena);
        let c = normal(&mut arena);
        assert_eq!(a, NodeId(0));
        assert_eq!(b, NodeId(1));
        assert_eq!(c, NodeId(2));
        assert_eq!(arena.len(), 3);
    }

    #[test]
    fn test_accessor_all_are_leaves() {
        let mut arena = NodeArena::new();
        let ids = [
            uv(&mut arena),
            uv2(&mut arena),
            uv3(&mut arena),
            position(&mut arena),
            position_world(&mut arena),
            position_local(&mut arena),
            view_position(&mut arena),
            normal(&mut arena),
            normal_world(&mut arena),
            normal_local(&mut arena),
            normal_view(&mut arena),
            view_direction(&mut arena),
            camera_position(&mut arena),
            color(&mut arena),
            alpha(&mut arena),
            vertex_color(&mut arena),
            time(&mut arena),
            timer(&mut arena),
            frame_id(&mut arena),
            instance_index(&mut arena),
            draw_id(&mut arena),
            front_facing(&mut arena),
            model_view_matrix(&mut arena),
            projection_matrix(&mut arena),
            normal_matrix(&mut arena),
            model_matrix(&mut arena),
            view_matrix(&mut arena),
        ];
        for id in ids {
            assert!(
                arena.children(id).unwrap().is_empty(),
                "accessor {id:?} should be a leaf"
            );
        }
    }
}
