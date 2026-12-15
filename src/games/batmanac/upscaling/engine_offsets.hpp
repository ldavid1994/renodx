/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace batmanac::upscaling {

// Reads a field of an engine object at a byte offset.
template <typename T>
static T EngineField(const void* object, std::size_t offset) {
  T value;
  std::memcpy(&value, static_cast<const std::byte*>(object) + offset, sizeof(T));
  return value;
}
// Stride of the renderer's FViewInfo array (data at +0x50, count at +0x54).
constexpr std::uintptr_t VIEW_STRIDE = 0x17B0u;

// A pooled mesh particle update, with one instance per pool slot in slot order. Its serial comes from the same counter
// as the pool's slot adds.
// The 64-byte instance records are copied verbatim from the instance stream. Each instance also stores the engine
// particle id (slot +0x4) and the serial of that id's last add before the update.
constexpr std::size_t POOL_INSTANCE_BYTES = 64u;

// The render pass of a DrawMesh call, identified by its caller in the engine.
enum class MeshPass : std::uint8_t {
  BASE,
  BASE_FOG_DENSITY,
  DEPTH_ONLY,
  VELOCITY,
  SHADOW_DEPTH,
  MODULATED_SHADOW,
  DYNAMIC_LIGHT,
  DISTORTION,
  FOG,
  EDITOR,
  COUNT,
};

// Byte sizes of a sprite fill vertex and of its four-vertex quad.
constexpr std::uint32_t SPRITE_VERTEX_BYTES = 0x40u;
constexpr std::size_t SPRITE_QUAD_BYTES = 4u * SPRITE_VERTEX_BYTES;

// Engine globals, as offsets from the exe base.
// - RHI: D3D11 device at +0x44.
// - GSceneRenderTargets: scene color surface at +0x7C, resolved texture at +0x78, depth texture at +0x9C (its D3D11
//   texture at +0x00).
constexpr std::uint32_t GLOBAL_RHI_OFFSET = 0x124B9F8u;
constexpr std::uint32_t SCENE_TARGETS_OFFSET = 0x1290338u;
constexpr std::uint32_t SCENE_COLOR_TEXTURE_OFFSET = 0x12903B0u;
constexpr std::uint32_t SCENE_COLOR_SURFACE_OFFSET = 0x12903B4u;
constexpr std::uint32_t SCENE_DEPTH_TEXTURE_OFFSET = 0x12903D4u;
// The MotionBlur system setting, a 4-byte bool. It is BmEngine.ini [SystemSettings] MotionBlur, or Motion Blur in the
// launcher.
constexpr std::uint32_t SYSTEM_SETTINGS_MOTION_BLUR_OFFSET = 0x1257D14u;
constexpr std::size_t SCENE_DEPTH_TEXTURE_FIELD = 0x0u;
constexpr std::size_t SCENE_DEPTH_SRV_FIELD = 0x4u;
// An object's name is an index into the name table plus a number (0 for none).
constexpr std::size_t OBJECT_NAME_INDEX_FIELD = 0x1Cu;
constexpr std::size_t OBJECT_NAME_NUMBER_FIELD = 0x20u;
constexpr std::size_t OBJECT_OUTER_FIELD = 0x18u;

// Vtables of the material render proxies, and the fields that lead to their material objects. Forwarding proxies reach
// the material through another proxy. The others are the material instance proxies and the material's own proxy.
constexpr std::array<std::uintptr_t, 5> FORWARDING_PROXY_VTABLE_OFFSETS = {0xE52194u, 0xEFCC9Cu, 0xEFCCC4u, 0xF92E8Cu, 0xF95A8Cu};
constexpr std::array<std::uintptr_t, 2> INSTANCE_PROXY_VTABLE_OFFSETS = {0xE7FC88u, 0xE7FEB0u};
constexpr std::uintptr_t MATERIAL_PROXY_VTABLE_OFFSET = 0xE78830u;
constexpr std::size_t FORWARDED_PROXY_FIELD = 0xA8u;
constexpr std::size_t INSTANCE_PROXY_PARENT_FIELD = 0xACu;
constexpr std::size_t INSTANCE_PROXY_INSTANCE_FIELD = 0xB0u;
constexpr std::size_t MATERIAL_PROXY_MATERIAL_FIELD = 0xA8u;

// Uniform expression classes, identified by vtable. Time and RealTime read the view family's times.
// FlipBookTextureParameter reads its texture's frame offset, which the texture tick advances.
// Other classes are identified by their IsConstant function (slot +0x14), which follows the child links. One child is
// at +0x8, two are at +0x8 and +0xC, and three are at +0x8 to +0x10.
constexpr std::uintptr_t TIME_EXPRESSION_VTABLE_OFFSET = 0xE7B6E8u;
constexpr std::uintptr_t REAL_TIME_EXPRESSION_VTABLE_OFFSET = 0xE7B704u;
constexpr std::uintptr_t FLIP_BOOK_EXPRESSION_VTABLE_OFFSET = 0xE7B77Cu;
constexpr std::uintptr_t ONE_CHILD_IS_CONSTANT_OFFSET = 0x16D690u;
constexpr std::uintptr_t TWO_CHILDREN_IS_CONSTANT_OFFSET = 0x16D1B0u;
constexpr std::uintptr_t THREE_CHILDREN_IS_CONSTANT_OFFSET = 0x16D470u;

// Translucency callers of DrawDynamicMesh, by return offset.
// - Scene: the static and dynamic translucent set draws, and a third caller.
// - Tile renderer: MaterialEffect proxies and canvas tiles.
// - Particle upsample composite: the quad that the translucent set's Draw renders onto scene color from the particle
//   downsample surface.
constexpr std::array<std::uint32_t, 3> TRANSLUCENCY_SCENE_RETURN_OFFSETS = {0x5F199Eu, 0x5F1CD2u, 0x5F1DDBu};
constexpr std::uint32_t TRANSLUCENCY_TILE_RETURN_OFFSET = 0x2012ECu;
constexpr std::uint32_t PARTICLE_UPSAMPLE_QUAD_RETURN_OFFSET = 0x5F321Bu;
// Vtable slots of the rain proxy's DrawDynamicElements and the RHI's DrawPrimitiveUP.
constexpr std::uint32_t RAIN_RENDER_SLOT_OFFSET = 0xE915B4u;
constexpr std::uint32_t RHI_DRAW_PRIMITIVE_UP_SLOT_OFFSET = 0xFBD2DCu;
// Vtable slot of the rope proxy's DrawDynamicElements.
constexpr std::uint32_t ROPE_DRAW_SLOT_OFFSET = 0x10BA8BCu;
// The rope proxy's cached-draw flag. The draw sets it after rebuilding the mesh builder from the render data. An update
// command that stores new render data clears it.
constexpr std::size_t ROPE_CACHED_DRAW_FIELD = 0xA5u;

// A skeletal mesh's LOD models (+0xE0, one pointer per LOD). Each LOD model holds the bones its evaluation writes (u16
// list at +0x18, count at +0x1C) and its vertex count (+0x6C).
constexpr std::size_t SKELETAL_MESH_LOD_MODELS_FIELD = 0xE0u;
constexpr std::size_t LOD_MODEL_BONE_LIST_FIELD = 0x18u;
constexpr std::size_t LOD_MODEL_BONE_COUNT_FIELD = 0x1Cu;
constexpr std::size_t LOD_MODEL_VERTEX_COUNT_FIELD = 0x6Cu;
// Fields of a GPU-skin mesh object.
// - Skeletal mesh at +0x28.
// - Per-LOD resources at +0x40, count at +0x44, 0x64 bytes each. The morph delta buffer's RHI handle is at +0x1C in
//   each.
// - Current dynamic data at +0x4C, with its LOD at +0x34.
constexpr std::size_t MESH_OBJECT_SKELETAL_MESH_FIELD = 0x28u;
constexpr std::size_t MESH_OBJECT_LOD_RESOURCES_FIELD = 0x40u;
constexpr std::size_t MESH_OBJECT_LOD_RESOURCES_COUNT_FIELD = 0x44u;
constexpr std::size_t LOD_RESOURCES_STRIDE = 0x64u;
constexpr std::size_t LOD_RESOURCES_MORPH_BUFFER_FIELD = 0x1Cu;
constexpr std::size_t MESH_OBJECT_DYNAMIC_DATA_FIELD = 0x4Cu;
constexpr std::size_t DYNAMIC_DATA_LOD_FIELD = 0x34u;
// A morph target's LOD models are at +0x2C and their count at +0x30. Each is 16 bytes, with its vertices at +0 and the
// vertex count at +4.
// A morph vertex is 20 bytes: position delta, packed tangent delta at +0xC, vertex index at +0x10.
constexpr std::size_t MORPH_TARGET_LOD_MODELS_FIELD = 0x2Cu;
constexpr std::size_t MORPH_TARGET_LOD_COUNT_FIELD = 0x30u;

// Fields of a mesh emitter's render data.
// - Particle copy: active count (+0x8C), stride (+0x90), particles (+0x94), active slots in draw order (TArray<WORD>,
//   data at +0xA0, count at +0xA4).
// - Pool data: the active count is the instance count, and the instance records are at +0x14C. The instance buffer
//   object at +0x140 holds its RHI buffer at +0x14, which the instanced draw creates and fills on its first Render of
//   the data. The instanced vertex factory is at +0x144.
// - +0xCC selects a debug render mode. Modes 1 and 2 call RenderDebug, and any nonzero value bypasses normal rendering.
// - +0x148 bit 0 selects the PhysX pool path.
// - ZOffset (+0x188) is added to the view's PreViewTranslation z around a pool's instanced draw. RenderInstanced
//   (0xA5D2C0) does not add it.
// - Render draws nothing unless bValid (+0x4 bit 1) is set.
constexpr std::size_t MESH_DATA_FLAGS_FIELD = 0x4u;
constexpr std::uint32_t MESH_DATA_VALID_FLAG = 0x2u;
constexpr std::size_t MESH_DATA_ACTIVE_COUNT_FIELD = 0x8Cu;
constexpr std::size_t MESH_DATA_PARTICLE_STRIDE_FIELD = 0x90u;
constexpr std::size_t MESH_DATA_PARTICLES_FIELD = 0x94u;
constexpr std::size_t MESH_DATA_ACTIVE_SLOTS_FIELD = 0xA0u;
constexpr std::size_t MESH_DATA_ACTIVE_SLOTS_COUNT_FIELD = 0xA4u;
constexpr std::size_t MESH_DATA_DEBUG_RENDER_FIELD = 0xCCu;
constexpr std::size_t MESH_DATA_INSTANCE_BUFFER_FIELD = 0x140u;
constexpr std::size_t INSTANCE_BUFFER_RHI_BUFFER_FIELD = 0x14u;
constexpr std::size_t MESH_DATA_INSTANCED_VERTEX_FACTORY_FIELD = 0x144u;
constexpr std::size_t MESH_DATA_USE_NX_FLUID_FIELD = 0x148u;
constexpr std::size_t MESH_DATA_INSTANCE_RECORDS_FIELD = 0x14Cu;
constexpr std::size_t MESH_DATA_Z_OFFSET_FIELD = 0x188u;
// Fields of an emitter instance: template (+0x4), particles (+0x40), stride (+0xD0) and slot count (+0xD8).
constexpr std::size_t EMITTER_INSTANCE_SPRITE_TEMPLATE_FIELD = 0x4u;
constexpr std::size_t EMITTER_INSTANCE_PARTICLES_FIELD = 0x40u;
constexpr std::size_t EMITTER_INSTANCE_PARTICLE_STRIDE_FIELD = 0xD0u;
constexpr std::size_t EMITTER_INSTANCE_MAX_ACTIVE_FIELD = 0xD8u;
// Fields of a particle pool: slot stride (+0x4), slots (+0x8), slot count (+0x10) and owner (+0x44). The owner's
// emitter data is at +0x18. Each slot stores its particle id at +0x4.
constexpr std::size_t POOL_SLOT_STRIDE_FIELD = 0x4u;
constexpr std::size_t POOL_SLOTS_FIELD = 0x8u;
constexpr std::size_t POOL_SLOT_COUNT_FIELD = 0x10u;
constexpr std::size_t POOL_OWNER_FIELD = 0x44u;
constexpr std::size_t POOL_OWNER_DATA_FIELD = 0x18u;
constexpr std::size_t POOL_SLOT_ID_FIELD = 0x4u;
// Return offset of the Init call that builds emitter data from a saved replay frame's particles. It passes the live
// emitter instance, whose slots held other particles in that frame.
constexpr std::uint32_t REPLAY_INIT_RETURN_OFFSET = 0x63A6BCu;
// Return offset of the mesh particle feeder's pool slot add. The sprite feeder adds to sprite pools instead.
constexpr std::uint32_t MESH_POOL_ADD_RETURN_OFFSET = 0x6148CCu;
// Vtables of the mesh and sprite emitter instances. The mesh instance's dynamic data builders are the Init callers that
// copy the instance's spawn serials.
// The sprite instance's GetDynamicData (slot +0xA8) builds the data that the sprite fill draws. The other emitter
// instance classes share PreSpawn.
constexpr std::uintptr_t MESH_EMITTER_INSTANCE_VTABLE_OFFSET = 0xF85D08u;
constexpr std::uintptr_t SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET = 0xF85B48u;
constexpr std::size_t EMITTER_INSTANCE_PRE_SPAWN_SLOT = 0x78u;
constexpr std::size_t EMITTER_INSTANCE_GET_DYNAMIC_DATA_SLOT = 0xA8u;
// Vtables of the sprite and mesh emitter data. The sprite data's fill (slot +0x48) writes the quad vertices.
constexpr std::uintptr_t SPRITE_EMITTER_DATA_VTABLE_OFFSET = 0xF843A8u;
constexpr std::uintptr_t MESH_EMITTER_DATA_VTABLE_OFFSET = 0xF92E48u;
constexpr std::size_t SPRITE_DATA_FILL_SLOT = 0x48u;
// Each class's scalar deleting destructor (vtable slot 0) calls its destructor body. That body calls the base
// destructor body shared by every emitter instance or emitter data.
// The fields are the return offsets of the call in slot 0 and of the base call in the body. The second is 0 when slot 0
// calls the base directly.
struct BaseDestructorCall {
  std::uintptr_t vtable_offset = 0u;
  std::size_t slot_call_return_offset = 0u;
  std::size_t base_call_return_offset = 0u;
};
constexpr std::array<BaseDestructorCall, 2> EMITTER_INSTANCE_BASE_DESTRUCTOR_CALLS = {{
    {.vtable_offset = MESH_EMITTER_INSTANCE_VTABLE_OFFSET, .slot_call_return_offset = 0x8u, .base_call_return_offset = 0x4Au},
    {.vtable_offset = SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET, .slot_call_return_offset = 0xEu, .base_call_return_offset = 0u},
}};
constexpr std::array<BaseDestructorCall, 2> EMITTER_DATA_BASE_DESTRUCTOR_CALLS = {{
    {.vtable_offset = MESH_EMITTER_DATA_VTABLE_OFFSET, .slot_call_return_offset = 0x8u, .base_call_return_offset = 0xE2u},
    {.vtable_offset = SPRITE_EMITTER_DATA_VTABLE_OFFSET, .slot_call_return_offset = 0x8u, .base_call_return_offset = 0xC8u},
}};
// The sprite vertex factory type, as an image offset. It is built only for sprite emitter data whose vertices are
// SPRITE_VERTEX_BYTES, four per quad, written by the sprite fill.
constexpr std::uintptr_t SPRITE_VERTEX_FACTORY_TYPE_OFFSET = 0x129B224u;
// The RHI's draw from CPU data binds its vertices to vertex buffer slot 0. Stream output writes a quad's two triangles
// as six vertices.
constexpr UINT SPRITE_VERTEX_SLOT = 0u;
// Fields of the sprite emitter data: a copy of the instance's particle indices (TArray data at +0xA4), the particle
// count (+0x90) and the maximum quad count (+0xCC, negative for no limit).
// Sort order entries are 8 bytes, with the index position first.
constexpr std::size_t SPRITE_DATA_PARTICLE_INDICES_FIELD = 0xA4u;
constexpr std::size_t SPRITE_DATA_PARTICLE_COUNT_FIELD = 0x90u;
constexpr std::size_t SPRITE_DATA_MAX_DRAWN_FIELD = 0xCCu;
constexpr std::size_t SPRITE_ORDER_ENTRY_BYTES = 8u;
// The emitter data of a DrawMesh element from an emitter's dynamic mesh.
constexpr std::size_t PARTICLE_ELEMENT_DATA_FIELD = 0x88u;
// Vertex factory types, as image offsets, whose shader parameters' Set uploads a bone palette. GPU-skin and GPU-skin
// morph read the factory's palette (+0x218). APEX destructible and clothing read the APEX bone buffer of the factory's
// render resource (+0x21C).
constexpr std::array<std::uintptr_t, 4> SKINNED_VERTEX_FACTORY_TYPE_OFFSETS = {0x124C47Cu, 0x124C4ACu, 0x12A0CD0u, 0x12A0D00u};
// The APEX destructible and clothing skin factory types. Their draws read bones from the APEX bone buffer held by the
// factory's render resource (+0x21C).
constexpr std::array<std::uintptr_t, 2> APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS = {0x12A0CD0u, 0x12A0D00u};
constexpr std::size_t LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD = 0xAu;
constexpr std::size_t LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD = 0x10u;
// Offset of the thunk from the exe base (0xEBD936, jmp dword ptr [0x1205794]).
constexpr std::size_t MATRIX_INVERSE_THUNK_OFFSET = 0xABD936u;
constexpr std::size_t INSTANCED_TRANSLATION_PARAMETER_FIELD = 0x10u;
constexpr std::uint16_t INSTANCED_TRANSLATION_MAX_BYTES = 12u;
// The FShader's vertex shader RHI object. Its +0 field is the ID3D11VertexShader bound by the RHI's bound shader state.
constexpr std::size_t SHADER_VERTEX_SHADER_FIELD = 0x2Cu;

// The mesh element's material render proxy. The translucency DrawDynamicMesh queries it for the material.
constexpr std::size_t MESH_ELEMENT_MATERIAL_PROXY_FIELD = 0x94u;

// Fields of a rope proxy: interpolation scale (+0xB0), mesh builder (+0xB4) and render data (+0xD0). The render data
// holds the point rotations (FQuat array at +0x0) and positions (FVector array at +0xC).
// An engine array stores its count after its data pointer (+0x4).
constexpr std::size_t ROPE_INTERPOLATION_SCALE_FIELD = 0xB0u;
constexpr std::size_t ROPE_BUILDER_FIELD = 0xB4u;
constexpr std::size_t ROPE_RENDER_DATA_FIELD = 0xD0u;
constexpr std::size_t RENDER_DATA_ROTATIONS_FIELD = 0x0u;
constexpr std::size_t RENDER_DATA_POSITIONS_FIELD = 0xCu;
constexpr std::size_t ENGINE_ARRAY_COUNT_FIELD = 0x4u;
// The mesh builder's vertices (array at +0xC) are 32 bytes each, with the world position first. The rope renderer's
// builder is at +0x24.
constexpr std::size_t MESH_BUILDER_VERTICES_FIELD = 0xCu;
constexpr std::size_t MESH_BUILDER_VERTEX_BYTES = 32u;
constexpr std::size_t ROPE_RENDERER_BUILDER_FIELD = 0x24u;
// The proxy and component of a scene info, and the proxy's LocalToWorld.
constexpr std::size_t SCENE_INFO_PROXY_FIELD = 0x4u;
constexpr std::size_t SCENE_INFO_COMPONENT_FIELD = 0x8u;
constexpr std::size_t PROXY_LOCAL_TO_WORLD_FIELD = 0x10u;
// A primitive component's scene info (+0x68). A rope fill frees its render data instead of sending it when the
// component has no scene info or the scene info has no proxy.
constexpr std::size_t COMPONENT_SCENE_INFO_FIELD = 0x68u;
// The rope update command's proxy (+0x4) and the rope proxy's render data (+0xD0). The command's Execute frees and
// replaces the render data.
constexpr std::size_t ROPE_COMMAND_PROXY_FIELD = 0x4u;
constexpr std::size_t ROPE_PROXY_RENDER_DATA_FIELD = 0xD0u;
// Fields of a rope component: physics (+0x218), attach flags (+0x194, 0x2 for end 1 and 0x4 for end 2) and the
// components its ends attach to (+0x1A0, +0x1A4).
// Fields of a rope physics object: type (+0x8, 0 for a leaf tree and 1 for a node array) and component (+0x4).
constexpr std::size_t ROPE_COMPONENT_PHYSICS_FIELD = 0x218u;
constexpr std::size_t ROPE_COMPONENT_ATTACH_FLAGS_FIELD = 0x194u;
constexpr std::array<std::uint32_t, 2> ROPE_END_ATTACHED_FLAGS = {0x2u, 0x4u};
constexpr std::array<std::size_t, 2> ROPE_COMPONENT_ATTACH_COMPONENT_FIELDS = {0x1A0u, 0x1A4u};
constexpr std::size_t ROPE_PHYSICS_TYPE_FIELD = 0x8u;
constexpr std::uint32_t LEAF_TREE_PHYSICS = 0u;
constexpr std::uint32_t NODE_ARRAY_PHYSICS = 1u;
constexpr std::size_t ROPE_PHYSICS_COMPONENT_FIELD = 0x4u;
// A leaf tree's root section (+0x10), and a section's type (+0x4, 0 for a node and 1 for a leaf). +0x1C is the first
// leaf of a node or the next leaf of a leaf.
constexpr std::size_t LEAF_TREE_ROOT_FIELD = 0x10u;
constexpr std::size_t ROPE_SECTION_TYPE_FIELD = 0x4u;
constexpr std::uint32_t NODE_SECTION = 0u;
constexpr std::uint32_t LEAF_SECTION = 1u;
constexpr std::size_t ROPE_NODE_FIRST_LEAF_FIELD = 0x1Cu;
constexpr std::size_t ROPE_LEAF_NEXT_FIELD = 0x1Cu;
// The node array's nodes (pointer array at +0x14).
constexpr std::size_t NODE_ARRAY_NODES_FIELD = 0x14u;
// RRope2's simple and sphere chain node lists, with the first node at +0x14 and +0xC and the next node at +0x50 and
// +0x30.
// The render updater's render points (array at +0x40) are 32 bytes each, position then rotation.
constexpr std::array<std::size_t, 2> CHAIN_FIRST_NODE_FIELDS = {0x14u, 0xCu};
constexpr std::array<std::size_t, 2> CHAIN_NEXT_NODE_FIELDS = {0x50u, 0x30u};
constexpr std::size_t RENDER_UPDATER_POINTS_FIELD = 0x40u;
constexpr std::size_t RENDER_POINT_BYTES = 32u;
// A render point's position (12 bytes at +0x0) and rotation (16 bytes at +0x10). The engine's array writes skip the 4
// bytes between them.
constexpr std::size_t RENDER_POINT_POSITION_BYTES = 12u;
constexpr std::size_t RENDER_POINT_ROTATION_FIELD = 0x10u;
// The render updater's component (+0x2C) and the component's physics updater (+0x1D8).
constexpr std::size_t RENDER_UPDATER_COMPONENT_FIELD = 0x2Cu;
constexpr std::size_t ROPE2_COMPONENT_PHYSICS_UPDATER_FIELD = 0x1D8u;
// Render point appends and inserts, by return offset.
// - The end connection appends for end 1 and end 2.
// - The two points of a rope built from the connections alone.
// - The render offset copies: an append for end 2 and an insert for end 1.
constexpr std::array<std::uint32_t, 2> END_CONNECTION_APPEND_RETURN_OFFSETS = {0xA955C0u, 0xA95723u};
constexpr std::array<std::uint32_t, 2> CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS = {0xA95B5Eu, 0xA95B8Bu};
constexpr std::uint32_t END_2_OFFSET_COPY_RETURN_OFFSET = 0xA95E01u;
constexpr std::uint32_t END_1_OFFSET_COPY_RETURN_OFFSET = 0xA95C4Eu;
// AddSpooledEffect's GetPosition call for a sub-point, by return offset. At GetPosition's entry, AddSpooledEffect's
// locals start 0x18 above the stack pointer. They hold the segment index (+0x30), the segment step (+0x4C) and the
// sub-point's t (+0x90).
constexpr std::uint32_t SPOOLED_SUB_POINT_RETURN_OFFSET = 0xA86BD2u;
constexpr std::size_t SPOOL_LOCALS_STACK_OFFSET = 0x18u;
constexpr std::size_t SPOOL_SEGMENT_FIELD = 0x30u;
constexpr std::size_t SPOOL_STEP_FIELD = 0x4Cu;
constexpr std::size_t SPOOL_T_FIELD = 0x90u;
// The capsules of RRope2's capsule chain (pointer array at +0x8).
constexpr std::size_t CAPSULE_CHAIN_CAPSULES_FIELD = 0x8u;
// Calls in the rope fills, by return offset.
// - Render data constructor: in the leaf tree fill, the node array fill and its spooled replacement.
// - CreateRenderData: in the render updater's Update.
// - Attachment checks: for end 1 and end 2 in the leaf tree fill.
constexpr std::uint32_t LEAF_TREE_RENDER_DATA_RETURN_OFFSET = 0xA77134u;
constexpr std::uint32_t NODE_ARRAY_RENDER_DATA_RETURN_OFFSET = 0xA8A247u;
constexpr std::uint32_t SPOOLED_RENDER_DATA_RETURN_OFFSET = 0xA8632Au;
constexpr std::uint32_t RENDER_UPDATER_RENDER_DATA_RETURN_OFFSET = 0xAA119Cu;
constexpr std::array<std::uint32_t, 2> END_ATTACHMENT_CHECK_RETURN_OFFSETS = {0xA772E8u, 0xA776F5u};
// DrawInternal's AddTransformRope and AddTransformChain calls, by return offset: the ring at point 0, the interpolated
// rings and the ring at point i. At an interpolated call, DrawInternal's t is at +0x7C from the stack pointer at
// AddTransform's entry.
constexpr std::array<std::array<std::uint32_t, 3>, 2> ADD_TRANSFORM_RETURN_OFFSETS = {{{0xA73CFBu, 0xA74588u, 0xA745F9u}, {0xA73CEFu, 0xA74581u, 0xA745F2u}}};
constexpr std::size_t INTERPOLATED_RING_T_STACK_OFFSET = 0x7Cu;
// Vtables of the rope leaf and node. Slot 0 is the deleting destructor.
constexpr std::uint32_t ROPE_LEAF_VTABLE_OFFSET = 0x10BA148u;
constexpr std::uint32_t ROPE_NODE_VTABLE_OFFSET = 0x10BA14Cu;

// BatmanAC.exe's Ocean SetParameters. It is __thiscall on the Waves or Skirt vertex shader with 13 stack arguments, the
// view first.
// Its only callers are in the Ocean proxy's DrawDynamicElements, which calls it once before each of its two draws with
// no other draw in between. The callers keep the proxy in ebx, which the call preserves.
// The proxy's waves vertex buffer (+0x84) holds the grid's point count per side (+0x1C, clamped to 4-100) and side
// length (+0x20).
constexpr std::array<std::uint32_t, 2> OCEAN_PARAMETERS_RETURN_OFFSETS = {0x1BA56Bu, 0x1BA798u};
constexpr std::size_t OCEAN_WAVES_VERTEX_BUFFER_FIELD = 0x84u;
constexpr std::uintptr_t OCEAN_WAVES_VERTEX_BUFFER_VTABLE_OFFSET = 0xE8C2C8u;
constexpr std::size_t OCEAN_GRID_POINTS_FIELD = 0x1Cu;
constexpr std::size_t OCEAN_GRID_SIZE_FIELD = 0x20u;
constexpr std::size_t VIEW_PRE_VIEW_TRANSLATION_FIELD = 0x240u;

// The engine RHI's constant buffer arrays (data, count) for the vertex, hull, domain and pixel stages. Its commits bind
// them with VSSetConstantBuffers, HSSetConstantBuffers, DSSetConstantBuffers and PSSetConstantBuffers.
// Each slot the engine writes holds an object with its D3D buffers (+0x20, count +0x34) and its CPU copy (+0x2C). The
// commit before a draw uploads the CPU copy.
constexpr std::array<std::size_t, 4> RHI_STAGE_BUFFERS = {0x41Cu, 0x428u, 0x434u, 0x440u};
// Allocated size in bytes of the slot object's CPU copy (+0x2C).
constexpr std::size_t RHI_CONSTANT_BUFFER_COPY_BYTES_FIELD = 0x24u;

// Material SetMesh parameters, with the maximum bytes each setter writes. The vertex, hull, domain and pixel stages
// have copies of one SetMesh body that writes them from the same scene info, mesh element and view. With a null scene
// info it writes none.
// Each is a 6-byte FShaderParameters entry from +0x6: buffer index, byte offset, byte count. In order:
// ObjectWorldPositionAndRadius, ObjectOrientation, WindDirectionAndSpeed, FoliageImpulseDirection,
// FoliageNormalizedRotationAxisAndAngle and the LOD fade.
constexpr std::size_t MESH_PARAMETERS_FIELD = 0x6u;
constexpr std::size_t SHADER_PARAMETER_BYTES = 6u;
constexpr std::array<std::uint16_t, 6> MESH_PARAMETER_BYTES = {16u, 12u, 16u, 12u, 16u, 4u};
// WindDirectionAndSpeed, FoliageImpulseDirection and FoliageNormalizedRotationAxisAndAngle, in that order.
constexpr std::array<std::size_t, 3> WIND_AND_FOLIAGE_PARAMETERS = {2u, 3u, 4u};
// Sources of the object parameters.
// - ObjectWorldPositionAndRadius: the scene info's bounds origin (+0x38) and sphere radius (+0x50). Only the scene info
//   constructor and the transform update's changed-bounds branch write them.
// - ObjectOrientation: row 2 of the mesh element's LocalToWorld.
// - LOD fade: 1.0 unless the scene info's ReplacementMassiveLODDistance (+0x5C, written only by its constructor) is
//   above 0. It is then a function of the draw's view origin and the bounds.
constexpr std::size_t OBJECT_POSITION_AND_RADIUS_PARAMETER = 0u;
constexpr std::size_t OBJECT_ORIENTATION_PARAMETER = 1u;
constexpr std::size_t LOD_FADE_PARAMETER = 5u;
constexpr std::size_t SCENE_INFO_BOUNDS_ORIGIN_FIELD = 0x38u;
constexpr std::size_t SCENE_INFO_BOUNDS_EXTENT_FIELD = 0x44u;
constexpr std::size_t SCENE_INFO_BOUNDS_RADIUS_FIELD = 0x50u;
constexpr std::size_t SCENE_INFO_REPLACEMENT_LOD_DISTANCE_FIELD = 0x5Cu;
// A static draw list element is an FStaticMesh: the mesh element, then its draw distances, then its scene info.
constexpr std::size_t MESH_ELEMENT_BYTES = 0xCCu;
constexpr std::size_t STATIC_MESH_SCENE_INFO_FIELD = MESH_ELEMENT_BYTES + 0x8u;
// The material parameters of the hull and domain shaders. The domain shader's SetMesh then writes one more parameter,
// from the mesh element's LocalToWorld alone.
constexpr std::size_t TESSELLATION_MATERIAL_PARAMETERS_FIELD = 0x6Cu;
constexpr std::size_t DOMAIN_LOCAL_TO_WORLD_PARAMETER_FIELD = 0xBCu;
// The parameter that only the vertex stage's SetMesh writes, after the shared body. It is the mesh element's
// LocalToWorld with rows 0-2 normalized by BatmanAC.exe's matrix row normalize.
// That function is __thiscall on the matrix with one float argument (ret 4), and scales each row whose squared length
// exceeds the argument. It reads only the matrix, the argument, constants and its statics. SetMesh passes the float at
// NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET.
constexpr std::size_t VERTEX_NORMALIZED_LOCAL_TO_WORLD_PARAMETER_FIELD = 0x50u;
constexpr std::uintptr_t NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET = 0xE1BADCu;

// The view origin used by the LOD fade. It is the view's ViewOrigin (+0x3E0) when its w (+0x3EC) is above 0. Otherwise
// it is the origin at +0x6F0, which the view's constructor copies from one of its arguments.
constexpr std::size_t VIEW_ORIGIN_FIELD = 0x3E0u;
constexpr std::size_t VIEW_ORIGIN_W_FIELD = 0x3ECu;
constexpr std::size_t VIEW_OTHER_ORIGIN_FIELD = 0x6F0u;
// BatmanAC.exe's 1.0 and 0.5 constants used by the LOD fade.
constexpr std::uintptr_t LOD_FADE_ONE_OFFSET = 0x10F2E3Cu;
constexpr std::uintptr_t LOD_FADE_HALF_OFFSET = 0x10DDED4u;

// Inputs of SetMesh's wind value: the scene info's FScene and the scene's wind-source list (source addresses, then
// their count). The engine's wind function reads WIND_SOURCE_BYTES of each source.
// SetMesh evaluates that function on the list and the scene info's bounds origin, which only the transform update
// command changes. GetFoliageParameters is a slot of the primitive proxy's vtable.
constexpr std::size_t SCENE_INFO_SCENE_FIELD = 0x9Cu;
constexpr std::size_t SCENE_WIND_SOURCES_FIELD = 0x263Cu;
constexpr std::size_t SCENE_WIND_SOURCE_COUNT_FIELD = 0x2640u;
constexpr std::size_t WIND_SOURCE_BYTES = 0x30u;
constexpr std::size_t PROXY_FOLIAGE_PARAMETERS_SLOT = 0x40u;
// The interactive foliage proxy's impulse and rotation (7 floats), returned by its GetFoliageParameters. Only its
// update command overwrites them.
// The engine flag at 0x165680C is set when rendering runs on a separate thread. Without it, the update writes the
// values directly instead of queuing the command.
constexpr std::size_t INTERACTIVE_FOLIAGE_VALUES_FIELD = 0xF4u;
constexpr std::uintptr_t THREADED_RENDERING_OFFSET = 0x125680Cu;

// The MaterialInstance resources that its parameter commands write: +0x88, plus +0x8C and +0x90 when set.
constexpr std::array<std::size_t, 3> MATERIAL_INSTANCE_RESOURCE_FIELDS = {0x88u, 0x8Cu, 0x90u};
// The FMaterial's shader map (+0x5C). GetMaterial requires one on the FMaterial it returns. Its binding entries index
// the proxy's cache.
constexpr std::size_t MATERIAL_SHADER_MAP_FIELD = 0x5Cu;
// The engine's material platform index. GetMaterial uses it to pick a MaterialInstance's static permutation FMaterial
// (+0x80) or a UMaterial's material resource.
// Also the FArchive loading flag and the out shader map argument of FMaterial::Compile.
constexpr std::uintptr_t MATERIAL_PLATFORM_OFFSET = 0x12571BCu;
constexpr std::size_t INSTANCE_STATIC_PERMUTATION_FIELD = 0x80u;
constexpr std::size_t ARCHIVE_LOADING_FIELD = 0x10u;
constexpr std::size_t COMPILE_OUT_SHADER_MAP_ARGUMENT = 3u;
constexpr std::size_t RENDER_CONTEXT_CACHED_FIELD = 0x10u;
// The proxy's expression cache for each stage: packed scalars (+0x4, element count +0x8) and vectors (+0x10, count
// +0x14).
constexpr std::array<std::size_t, 3> MATERIAL_CACHE_FIELDS = {0x30u, 0x58u, 0x80u};
constexpr std::size_t CACHE_SCALARS_FIELD = 0x4u;
constexpr std::size_t CACHE_VECTORS_FIELD = 0x10u;
// Parameter binding entries, scalar (+0x2C, count +0x30) and vector (+0x38, count +0x3C). Each holds an element index
// and the FShaderParameter it uploads to (buffer index, byte offset, byte count).
constexpr std::size_t MATERIAL_SCALAR_ENTRIES_FIELD = 0x2Cu;
constexpr std::size_t MATERIAL_VECTOR_ENTRIES_FIELD = 0x38u;
constexpr std::size_t MATERIAL_ENTRY_BYTES = 12u;
// The render context a Set passes: proxy, world time (+0x4), real time (+0x8), view, cache flag, 0. Player render
// contexts take their times from the player renderer's view family (+0x20, +0x28).
constexpr std::size_t RENDER_CONTEXT_BYTES = 0x18u;
constexpr std::size_t RENDER_CONTEXT_TIME_FIELD = 0x4u;
constexpr std::size_t RENDER_CONTEXT_REAL_TIME_FIELD = 0x8u;
constexpr std::size_t RENDERER_WORLD_TIME_FIELD = 0x20u;
constexpr std::size_t RENDERER_REAL_TIME_FIELD = 0x28u;
// Size of an expression cache (frame stamp, then the scalar, vector and texture arrays) and its textures (+0x1C).
constexpr std::size_t EXPRESSION_CACHE_BYTES = 0x28u;
constexpr std::size_t CACHE_TEXTURES_FIELD = 0x1Cu;
// The proxy's expression cache member. Every material render proxy destructor runs its destructor.
constexpr std::size_t MATERIAL_PROXY_CACHE_FIELD = 0x8u;
// Vertex, hull and domain uniform expression blocks in the material's shader map ([FMaterial + 0x5C]).
constexpr std::array<std::size_t, 3> STAGE_EXPRESSIONS_FIELDS = {0x110u, 0x134u, 0x158u};
constexpr std::size_t MATERIAL_INSTANCE_PARENT_FIELD = 0xACu;
constexpr std::size_t MATERIAL_INSTANCE_SELECTED_FIELD = 0xB8u;
constexpr std::size_t MATERIAL_INSTANCE_HOVERED_FIELD = 0xBCu;
constexpr std::size_t GET_RENDER_PROXY_SLOT = 0x168u;
// The engine's selection-colors switch. While it is set, a UMaterial default instance's color parameter follows the
// view's selection flag. Otherwise it is GEngine's UnselectedMaterialColor (+0x5E8).
constexpr std::uintptr_t SELECTION_COLORS_OFFSET = 0x1199384u;
constexpr std::uintptr_t ENGINE_OFFSET = 0x1261800u;
constexpr std::size_t UNSELECTED_MATERIAL_COLOR_FIELD = 0x5E8u;
// GetMaterial's fallbacks when the FMaterial it tests has no shader map.
// - Default instance: GEngine's default material (+0xD8), or its default decal material (+0xE8) when the FMaterial
//   reports use with decals (vtable +0xB4, __thiscall).
// - MaterialInstance resource: the default material when its MaterialInstance's static permutation flag (bit 0 of
//   +0x74) is set, else its parent.
// A default instance's FMaterial comes from its UMaterial's GetMaterialResource (vtable +0x188, __thiscall, the
// platform index). The instance passes its selected and hovered flags (+0xB0, +0xB4).
constexpr std::size_t ENGINE_DEFAULT_MATERIAL_FIELD = 0xD8u;
constexpr std::size_t ENGINE_DEFAULT_DECAL_MATERIAL_FIELD = 0xE8u;
constexpr std::size_t INSTANCE_STATIC_PERMUTATION_FLAGS_FIELD = 0x74u;
constexpr std::size_t GET_MATERIAL_RESOURCE_SLOT = 0x188u;
constexpr std::size_t MATERIAL_USED_WITH_DECALS_SLOT = 0xB4u;
constexpr std::size_t DEFAULT_INSTANCE_SELECTED_FIELD = 0xB0u;
constexpr std::size_t DEFAULT_INSTANCE_HOVERED_FIELD = 0xB4u;
// The viewport client's two calls of it, by return address: one for the players' family and one for the extra family.
constexpr std::uint32_t PLAYER_FAMILY_RETURN_OFFSET = 0x3CD93Bu;
constexpr std::uint32_t EXTRA_FAMILY_RETURN_OFFSET = 0x3CCD08u;
// Its callers, by return address. BeginRenderingViewFamily calls it for rendered families.
// The renderers from these callers are not recorded: BeginRenderingViewFamily's branch without a Render, the scene
// capture probes' two direct calls and their helper.
constexpr std::uint32_t VIEW_FAMILY_RENDERER_RETURN_OFFSET = 0x5B24F1u;
constexpr std::array<std::uint32_t, 4> UNRECORDED_RENDERER_RETURN_OFFSETS = {0x40ACE2u, 0x40B667u, 0x5B1431u, 0x5B263Du};
// Its callers, by return address: RenderViewFamily_RenderThread after the Render, BeginRenderingViewFamily's branch
// without a Render (inline and its command), and the scene capture probes' three cleanups.
constexpr std::array<std::uint32_t, 6> DESTROY_RENDERER_RETURN_OFFSETS = {0x40AD94u, 0x40B719u, 0x5B13A9u, 0x5B1542u, 0x5B22FDu, 0x5B271Au};
// Its callers, by return address. RenderViewFamily_RenderThread renders the families that BeginRenderingViewFamily
// queued. The other four calls are in the scene capture probes' CaptureScene functions.
constexpr std::uint32_t VIEW_FAMILY_RENDER_RETURN_OFFSET = 0x5B22F0u;
constexpr std::array<std::uint32_t, 4> CAPTURE_RENDER_RETURN_OFFSETS = {0x409D47u, 0x40A1ECu, 0x40AD31u, 0x40B6B6u};

// The material render proxy bound by the drawing policy's pass. The depth-only pass may use the engine's default
// material here instead of the mesh element's.
constexpr std::size_t POLICY_MATERIAL_FIELD = 0x8u;
// The drawing policy's vertex factory. It matched the mesh element's (+0x84) in every logged bracket.
constexpr std::size_t POLICY_VERTEX_FACTORY_FIELD = 0x4u;
// Sprite, beam, trail and lens flare vertex factory types, as image offsets. The CPU builds their vertices. Their
// shader parameters' Set uploads camera vectors and factory scalars but no mesh transform.
constexpr std::array<std::uintptr_t, 8> PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS = {0x129AFB0u, 0x129AFE0u, 0x129B0F4u, 0x129B124u,
                                                                                     0x129B224u, 0x129B254u, 0x129B284u, 0x129B704u};

// Every FMeshDrawingPolicy::DrawMesh call in the exe, by return address, with the pass of the engine function it
// returns to. Static draw lists call it through the drawing policies' shared vtable (call edx). The dynamic mesh
// functions call it directly.
struct DrawMeshCaller {
  std::uint32_t return_offset = 0u;
  MeshPass pass = MeshPass::BASE;
  bool direct = false;
};
constexpr std::array<DrawMeshCaller, 65> DRAW_MESH_CALLERS = {{
    {.return_offset = 0x0D6246u, .pass = MeshPass::DYNAMIC_LIGHT, .direct = true},
    {.return_offset = 0x0D62CAu, .pass = MeshPass::DYNAMIC_LIGHT, .direct = false},
    {.return_offset = 0x10F104u, .pass = MeshPass::DISTORTION, .direct = true},
    {.return_offset = 0x10FF58u, .pass = MeshPass::DISTORTION, .direct = true},
    {.return_offset = 0x1164F6u, .pass = MeshPass::DYNAMIC_LIGHT, .direct = true},
    {.return_offset = 0x11657Au, .pass = MeshPass::DYNAMIC_LIGHT, .direct = false},
    {.return_offset = 0x145670u, .pass = MeshPass::EDITOR, .direct = true},
    {.return_offset = 0x1AD8F6u, .pass = MeshPass::DYNAMIC_LIGHT, .direct = true},
    {.return_offset = 0x1ADAAAu, .pass = MeshPass::DYNAMIC_LIGHT, .direct = false},
    {.return_offset = 0x1F3226u, .pass = MeshPass::DYNAMIC_LIGHT, .direct = true},
    {.return_offset = 0x1F32AAu, .pass = MeshPass::DYNAMIC_LIGHT, .direct = false},
    {.return_offset = 0x54F8EBu, .pass = MeshPass::DEPTH_ONLY, .direct = true},
    {.return_offset = 0x54FA21u, .pass = MeshPass::DEPTH_ONLY, .direct = true},
    {.return_offset = 0x550167u, .pass = MeshPass::FOG, .direct = true},
    {.return_offset = 0x55DC6Du, .pass = MeshPass::FOG, .direct = true},
    {.return_offset = 0x55FF6Cu, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x5601BCu, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x56040Du, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x56065Cu, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x5608ACu, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x560AFCu, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x560D1Au, .pass = MeshPass::BASE, .direct = true},
    {.return_offset = 0x595B9Au, .pass = MeshPass::DEPTH_ONLY, .direct = false},
    {.return_offset = 0x595C2Au, .pass = MeshPass::DEPTH_ONLY, .direct = false},
    {.return_offset = 0x596506u, .pass = MeshPass::EDITOR, .direct = true},
    {.return_offset = 0x598748u, .pass = MeshPass::EDITOR, .direct = false},
    {.return_offset = 0x5A707Au, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A710Au, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A719Au, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A722Au, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A72BAu, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A734Au, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5A73DAu, .pass = MeshPass::BASE, .direct = false},
    {.return_offset = 0x5C1732u, .pass = MeshPass::MODULATED_SHADOW, .direct = true},
    {.return_offset = 0x5C1897u, .pass = MeshPass::MODULATED_SHADOW, .direct = true},
    {.return_offset = 0x5C2C9Au, .pass = MeshPass::SHADOW_DEPTH, .direct = false},
    {.return_offset = 0x5C402Cu, .pass = MeshPass::SHADOW_DEPTH, .direct = true},
    {.return_offset = 0x5C8BCEu, .pass = MeshPass::SHADOW_DEPTH, .direct = true},
    {.return_offset = 0x5C8E2Eu, .pass = MeshPass::SHADOW_DEPTH, .direct = true},
    {.return_offset = 0x5D1E3Eu, .pass = MeshPass::DEPTH_ONLY, .direct = true},
    {.return_offset = 0x5D1F6Fu, .pass = MeshPass::DEPTH_ONLY, .direct = true},
    {.return_offset = 0x5DC527u, .pass = MeshPass::VELOCITY, .direct = false},
    {.return_offset = 0x5ECA45u, .pass = MeshPass::EDITOR, .direct = true},
    {.return_offset = 0x5ECCF5u, .pass = MeshPass::VELOCITY, .direct = true},
    {.return_offset = 0x5ECFB4u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5ED1B4u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5ED3A7u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5ED5A4u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5ED7A4u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5ED997u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EDB94u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EDD94u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EDF87u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EE184u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EE384u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EE577u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EE774u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EE974u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EEB67u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EED3Bu, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EEF1Bu, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EF0EEu, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EF31Cu, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EF54Cu, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
    {.return_offset = 0x5EF772u, .pass = MeshPass::BASE_FOG_DENSITY, .direct = true},
}};
// Their vtable slots, as offsets from the exe base: the scene vtable 0x136C290 at +0xB4, which the release command
// calls, and the GPU-skin mesh object vtable 0x131AC5C.
constexpr std::uint32_t SCENE_DELETE_SLOT_OFFSET = 0xF6C344u;
constexpr std::uint32_t MESH_OBJECT_DELETE_SLOT_OFFSET = 0xF1AC5Cu;

// The RHI constant buffer outside the per-stage arrays (+0x4C), which holds a view's world-space camera. The RHI call
// at 0xB7CA10 fills it whole from a global at SLOT_10_CONSTANTS_OFFSET from the exe base and binds it at VS, DS and PS
// slot 10.
// The global (0x168B870) is written only by 0x996520, whose one caller runs it before that call. The engine writes
// SLOT_10_CONSTANTS_BYTES of it.
// The view matrix is row-vector with an orthonormal rotation, so the camera position is -t * transpose(R).
constexpr std::size_t RHI_SLOT_10_BUFFER = 0x4Cu;
constexpr std::uint32_t SLOT_10_CONSTANTS_OFFSET = 0x128B870u;
constexpr UINT SLOT_10_CONSTANTS_BYTES = 1072u;
// The global that the fill tests first. With any value but 4, the fill returns without writing, and the slot 10 global
// keeps the last fill's values.
constexpr std::uintptr_t SLOT_10_FILL_GATE_OFFSET = 0x12571B4u;
constexpr std::uint32_t SLOT_10_FILL_GATE_VALUE = 4u;
// The DPG begin's ambient occlusion gate (0x9B1B38), which sets the renderer's +0xDC. It requires the slot 10 fill's
// gate global at 4, a nonzero global at HBAO_GATE_GLOBAL_OFFSET, group 1, one view and a false result from
// AMBIENT_OCCLUSION_VETO_PATTERN's function.
// When view 0's float at +0x708 is nonzero, the base pass then calls the RHI's HBAO compute (+0x214) and apply
// (+0x218), and passes that float to the apply.
constexpr std::size_t VIEW_HBAO_TEST_FIELD = 0x708u;
#ifndef NDEBUG
constexpr std::uintptr_t HBAO_GATE_GLOBAL_OFFSET = 0x116C6C4u;
constexpr std::size_t RENDERER_HBAO_FLAG_FIELD = 0xDCu;
#endif
// Return address of the only SetViewParameters caller, the one-argument RHI wrapper. The wrapper's own return address
// is 0x18 bytes above.
constexpr std::uint32_t SET_VIEW_PARAMETERS_WRAPPER_RETURN_OFFSET = 0x783FA6u;
// The SetViewParameters call in the engine's tile draw (0x601100), which has two callers. The MaterialEffect path
// replaces the view-projection (+0x1C0) with the identity for its full-screen triangle and restores it afterwards. The
// other caller keeps the view's matrices.
constexpr std::uint32_t MATERIAL_EFFECT_SET_VIEW_RETURN_OFFSET = 0x201282u;
// The view's FSceneViewState, the engine's per-player object that persists across frames (0 for a view without one).
constexpr std::size_t VIEW_STATE_FIELD = 0x4u;
// Return addresses, as offsets from the exe base: the player Render's ResolveSceneColor call (0x9A1E3B) and group-6
// runner call (0x9A1E45), and RenderDPGEnd's World MaterialEffects runner call (0x9AD693).
constexpr std::uint32_t RESOLVE_SCENE_COLOR_RETURN_OFFSET = 0x5A1E40u;
constexpr std::uint32_t GROUP6_RUNNER_RETURN_OFFSET = 0x5A1E4Au;
constexpr std::uint32_t WORLD_EFFECTS_RUNNER_RETURN_OFFSET = 0x5AD698u;

// The CalcSceneView call in the client's player loop. Only its views are player views and get the jitter.
constexpr std::uint32_t PLAYER_VIEW_RETURN_OFFSET = 0x3CCFB0u;
// CalcSceneView's FSceneView constructor call. The projection local is its 15th argument.
constexpr std::uint32_t SCENE_VIEW_CONSTRUCTOR_RETURN_OFFSET = 0x3CAD40u;
// The FSceneRenderer constructor's call that builds FViewInfo i from family view i.
constexpr std::uint32_t VIEW_INFO_CONSTRUCTOR_RETURN_OFFSET = 0x5B0A6Fu;
// InitViews calls: one from FSceneRenderer::Render and one from another renderer function.
constexpr std::uint32_t RENDER_INIT_VIEWS_RETURN_OFFSET = 0x5B1EAAu;
constexpr std::uint32_t OTHER_INIT_VIEWS_RETURN_OFFSET = 0x5AFE5Au;

constexpr UINT UPSCALING_SHADER_RESOURCES = 9u;
constexpr std::uint32_t MATERIAL_PIXEL_SET_SHADER_OFFSET = 0x507660u;
constexpr std::uint32_t MATERIAL_PIXEL_SET_SHADER_RETURN_OFFSET = 0x508CC5u;
constexpr std::size_t MATERIAL_PIXEL_SET_CALLERS = 21u;

// RHI vtable slot +0x168, the pixel shader texture bind.
constexpr std::uint32_t RHI_SET_PIXEL_TEXTURE_SLOT_OFFSET = 0xFBD1F0u;
// Return addresses of the bind's calls for the material's 2D textures (in SetShader) and cube textures (in Set). The
// bytes before each load and call the RHI's vtable +0x168.
constexpr std::array<std::uint32_t, 2> MATERIAL_TEXTURE_BIND_RETURN_OFFSETS = {0x507A4Cu, 0x508E7Au};
constexpr std::array<std::uint8_t, 12> MATERIAL_2D_TEXTURE_BIND_CALL = {0x8B, 0x83, 0x68, 0x01, 0x00, 0x00, 0x56, 0x57, 0x52, 0x55, 0xFF, 0xD0};
constexpr std::array<std::uint8_t, 9> MATERIAL_CUBE_TEXTURE_BIND_CALL = {0x8B, 0x93, 0x68, 0x01, 0x00, 0x00, 0x57, 0xFF, 0xD2};

// The RHI returns handles to its declarations, vertex shaders and bound shader states as the object's address plus
// this.
constexpr std::size_t RHI_RESOURCE_HANDLE_OFFSET = 0x8u;
// RHICreateVertexDeclaration's input is up to 16 elements of 16 bytes, followed by their count. From each element, the
// declaration's constructor reads the stream, offset, type, usage and usage index bytes, and whether the dword at +8 is
// set.
constexpr std::size_t MAX_VERTEX_ELEMENTS = 16u;
constexpr std::size_t VERTEX_ELEMENT_SIZE = 0x10u;
constexpr std::size_t VERTEX_ELEMENT_READ_BYTES = 5u;
constexpr std::size_t VERTEX_ELEMENT_INSTANCED_FIELD = 0x8u;
constexpr std::size_t VERTEX_ELEMENT_COUNT_FIELD = MAX_VERTEX_ELEMENTS * VERTEX_ELEMENT_SIZE;
// GDynamicRHI vtable slots of the reference count functions for bound shader states and vertex declarations
// (__thiscall, handle on the stack). At zero, the release runs the object's deleting destructor.
constexpr std::size_t RHI_ADD_SHADER_STATE_REFERENCE_SLOT = 0x300u;
constexpr std::size_t RHI_ADD_VERTEX_DECLARATION_REFERENCE_SLOT = 0x318u;
constexpr std::size_t RHI_RELEASE_SHADER_STATE_SLOT = 0x360u;
constexpr std::size_t RHI_RELEASE_VERTEX_DECLARATION_SLOT = 0x378u;

// Engine object fields read by the draws, hooks and resolves.
//
// Skeletal mesh.
constexpr std::size_t SKELETAL_MESH_LOD_MODEL_COUNT_FIELD = 0xE4u;
// Dynamic data (GPU-skin).
constexpr std::size_t DYNAMIC_DATA_MORPH_COUNT_FIELD = 0x44u;
constexpr std::size_t DYNAMIC_DATA_BONES_FIELD = 0x4u;
constexpr std::size_t DYNAMIC_DATA_BONE_COUNT_FIELD = 0x8u;
// LOD model (skeletal mesh).
constexpr std::size_t LOD_MODEL_CHUNKS_FIELD = 0xCu;
constexpr std::size_t LOD_MODEL_CHUNK_COUNT_FIELD = 0x10u;
// LOD model chunk (stride).
constexpr std::size_t LOD_MODEL_CHUNK_BYTES = 0x34u;
// LOD resources.
constexpr std::size_t LOD_RESOURCES_FACTORIES_FIELD = 0x30u;
constexpr std::size_t LOD_RESOURCES_FACTORY_COUNT_FIELD = 0x34u;
constexpr std::size_t LOD_RESOURCES_MORPH_FACTORIES_FIELD = 0x3Cu;
constexpr std::size_t LOD_RESOURCES_MORPH_FACTORY_COUNT_FIELD = 0x40u;
// LOD model chunk.
constexpr std::size_t CHUNK_BONE_MAP_FIELD = 0x1Cu;
constexpr std::size_t CHUNK_BONE_MAP_COUNT_FIELD = 0x20u;
// ActiveMorphs (morph rebuild argument).
constexpr std::size_t ACTIVE_MORPHS_PAIRS_FIELD = 0x0u;
constexpr std::size_t ACTIVE_MORPHS_COUNT_FIELD = 0x4u;
// ActiveMorphs pair (8 bytes).
constexpr std::size_t MORPH_PAIR_TARGET_FIELD = 0x0u;
constexpr std::size_t MORPH_PAIR_WEIGHT_FIELD = 0x4u;
// Any engine object with a vtable (emitter instance, vertex factory, vertex buffer, scene/material/post-process proxies, uniform expressions).
constexpr std::size_t VTABLE_FIELD = 0x0u;
// Mesh emitter Render stack frame.
constexpr std::size_t MESH_PARTICLE_FRAME_ELEMENT_OFFSET = 0x504u;
constexpr std::size_t MESH_PARTICLE_FRAME_PARTICLE_FIELD = 0x38u;
// Mesh element (FMeshElement).
constexpr std::size_t MESH_ELEMENT_VERTEX_FACTORY_FIELD = 0x84u;
constexpr std::size_t MESH_ELEMENT_INDEX_BUFFER_FIELD = 0x80u;
constexpr std::size_t MESH_ELEMENT_FIRST_INDEX_FIELD = 0xA0u;
constexpr std::size_t MESH_ELEMENT_PRIMITIVE_COUNT_FIELD = 0xA4u;
// GPU-skin vertex factory shader parameters.
constexpr std::size_t SKIN_LOCAL_TO_WORLD_PARAMETER_FIELD = 0x4u;
// FShaderParameter record (6 bytes).
constexpr std::size_t SHADER_PARAMETER_BUFFER_INDEX_FIELD = 0x0u;
constexpr std::size_t SHADER_PARAMETER_BYTE_OFFSET_FIELD = 0x2u;
constexpr std::size_t SHADER_PARAMETER_BYTE_COUNT_FIELD = 0x4u;
// Vertex factory vtable.
constexpr std::size_t VERTEX_FACTORY_GET_TYPE_SLOT = 0x20u;
// FShader vertex shader RHI object.
constexpr std::size_t VERTEX_SHADER_RHI_D3D_SHADER_FIELD = 0x0u;
// Engine array (data).
constexpr std::size_t ENGINE_ARRAY_DATA_FIELD = 0x0u;
// Explosive gel resource.
constexpr std::size_t GEL_RESOURCE_FACTORIES_FIELD = 0x4u;
constexpr std::size_t GEL_RESOURCE_FACTORY_COUNT_FIELD = 0x8u;
// GPU-skin vertex factory (stride in the gel resource).
constexpr std::size_t GPU_SKIN_FACTORY_BYTES = 0x234u;
// GPU-skin vertex factory.
constexpr std::size_t GPU_SKIN_FACTORY_PALETTE_FIELD = 0x218u;
// APEX skin vertex factory.
constexpr std::size_t APEX_SKIN_FACTORY_RESOURCE_FIELD = 0x21Cu;
// APEX skin render resource.
constexpr std::size_t APEX_RESOURCE_BONE_BUFFER_FIELD = 0x24u;
constexpr std::size_t APEX_RESOURCE_FIRST_BONE_FIELD = 0x28u;
constexpr std::size_t APEX_RESOURCE_DRAWN_BONE_COUNT_FIELD = 0x2Cu;
// APEX bone buffer.
constexpr std::size_t APEX_BONE_BUFFER_ARRAY_FIELD = 0x4u;
// Interactive foliage update command.
constexpr std::size_t FOLIAGE_UPDATE_COMMAND_PROXY_FIELD = 0x4u;
// MaterialInstance parameter command.
constexpr std::size_t MATERIAL_PARAMETER_COMMAND_INSTANCE_FIELD = 0x4u;
// SetParent command.
constexpr std::size_t SET_PARENT_COMMAND_RESOURCE_FIELD = 0x4u;
// RHI per-stage constant buffer array.
constexpr std::size_t RHI_STAGE_BUFFERS_SLOTS_FIELD = 0x0u;
constexpr std::size_t RHI_STAGE_BUFFERS_COUNT_FIELD = 0x4u;
// RHI constant buffer slot object.
constexpr std::size_t RHI_CONSTANT_BUFFER_D3D_BUFFERS_FIELD = 0x20u;
constexpr std::size_t RHI_CONSTANT_BUFFER_D3D_BUFFER_COUNT_FIELD = 0x34u;
constexpr std::size_t RHI_CONSTANT_BUFFER_COPY_FIELD = 0x2Cu;
// Material render context.
constexpr std::size_t RENDER_CONTEXT_PROXY_FIELD = 0x0u;
// Material render proxy vtable.
constexpr std::size_t MATERIAL_PROXY_GET_MATERIAL_SLOT = 0x0u;
// MaterialInstanceTimeVarying over-time map (TMap).
constexpr std::size_t OVER_TIME_MAP_ELEMENTS_FIELD = 0x0u;
constexpr std::size_t OVER_TIME_MAP_INLINE_BITS_FIELD = 0xCu;
constexpr std::size_t OVER_TIME_MAP_HEAP_BITS_FIELD = 0x1Cu;
constexpr std::size_t OVER_TIME_MAP_COUNT_FIELD = 0x20u;
// Over-time map element.
constexpr std::size_t OVER_TIME_MAP_ENTRY_DATA_FIELD = 0x8u;
// MaterialInstanceTimeVarying resource.
constexpr std::size_t TIME_VARYING_SCALAR_MAP_FIELD = 0x178u;
constexpr std::size_t TIME_VARYING_VECTOR_MAP_FIELD = 0x1B4u;
// MITV scalar map entry (stride).
constexpr std::size_t TIME_VARYING_SCALAR_ENTRY_BYTES = 0x3Cu;
// MITV scalar map entry data.
constexpr std::size_t TIME_VARYING_SCALAR_POINT_COUNT_FIELD = 0x20u;
// MITV vector map entry (stride).
constexpr std::size_t TIME_VARYING_VECTOR_ENTRY_BYTES = 0x48u;
// MITV vector map entry data.
constexpr std::size_t TIME_VARYING_VECTOR_POINT_COUNT_FIELD = 0x2Cu;
// Uniform expression block (in a shader map).
constexpr std::size_t UNIFORM_EXPRESSIONS_VECTORS_FIELD = 0x0u;
constexpr std::size_t UNIFORM_EXPRESSIONS_SCALARS_FIELD = 0xCu;
// Material shader map.
constexpr std::size_t SHADER_MAP_PIXEL_EXPRESSIONS_FIELD = 0xE0u;
// Uniform expression vtable.
constexpr std::size_t UNIFORM_EXPRESSION_IS_CONSTANT_SLOT = 0x14u;
// Uniform expression.
constexpr std::size_t UNIFORM_EXPRESSION_CHILDREN_FIELD = 0x8u;
// Material binding entry (12 bytes).
constexpr std::size_t MATERIAL_ENTRY_ELEMENT_FIELD = 0x0u;
constexpr std::size_t MATERIAL_ENTRY_PARAMETER_FIELD = 0x4u;
// Scene renderer.
constexpr std::size_t RENDERER_VIEWS_FIELD = 0x50u;
constexpr std::size_t RENDERER_VIEW_COUNT_FIELD = 0x54u;
constexpr std::size_t RENDERER_FAMILY_SIZE_X_FIELD = 0xB0u;
constexpr std::size_t RENDERER_FAMILY_SIZE_Y_FIELD = 0xB4u;
constexpr std::size_t RENDERER_FRAME_NUMBER_FIELD = 0xC8u;
// Transform update command.
constexpr std::size_t TRANSFORM_COMMAND_SCENE_INFO_FIELD = 0x0u;
// View.
constexpr std::size_t VIEW_MATRIX_FIELD = 0x60u;
constexpr std::size_t VIEW_PROJECTION_MATRIX_FIELD = 0xA0u;
constexpr std::size_t VIEW_TRANSLATED_VIEW_MATRIX_FIELD = 0x180u;
// ViewMatrix x ProjectionMatrix. FSceneView::Project, and so Canvas.Project, multiply by this matrix.
constexpr std::size_t VIEW_VIEW_PROJECTION_MATRIX_FIELD = 0x250u;
// View (FViewInfo).
constexpr std::size_t VIEW_FLAGS_FIELD = 0x1608u;
constexpr std::size_t VIEW_POST_PROCESS_PROXIES_FIELD = 0x16C0u;
constexpr std::size_t VIEW_POST_PROCESS_PROXY_COUNT_FIELD = 0x16C4u;
// Stack at SetViewParameters entry.
constexpr std::size_t SET_VIEW_WRAPPER_CALLER_STACK_OFFSET = 0x18u;
// FSkeletalMeshSceneProxy.
constexpr std::size_t SKELETAL_MESH_PROXY_MESH_OBJECT_FIELD = 0x8Cu;
// Morph target LOD model (16 bytes).
constexpr std::size_t MORPH_TARGET_LOD_VERTICES_FIELD = 0x0u;
constexpr std::size_t MORPH_TARGET_LOD_VERTEX_COUNT_FIELD = 0x4u;
// Morph target vertex (20 bytes).
constexpr std::size_t MORPH_VERTEX_INDEX_FIELD = 0x10u;
// Post-process proxy.
constexpr std::size_t POST_PROCESS_PROXY_FLAGS_FIELD = 0x4u;
// MaterialEffect post-process proxy.
constexpr std::size_t MATERIAL_EFFECT_PROXY_PATH_FIELD = 0xCu;
// Morph delta rebuild function code (operand).
constexpr std::size_t MORPH_FILL_GUARD_CODE_OFFSET = 0xBu;
constexpr std::size_t MORPH_FILL_ENTRY_CODE_OFFSET = 0x46u;
// Engine RHI.
constexpr std::size_t RHI_D3D11_DEVICE_FIELD = 0x44u;
// Scene color surface.
constexpr std::size_t SCENE_COLOR_SURFACE_RTV_FIELD = 0x0u;
constexpr std::size_t SCENE_COLOR_SURFACE_SRV_FIELD = 0xCu;
constexpr std::size_t SCENE_COLOR_SURFACE_TEXTURE_FIELD = 0x18u;
// View family of a view (+0x0).
constexpr std::size_t VIEW_FAMILY_FIELD = 0x0u;
// History reset bits of the view's flags at +0x1608. InitViews sets bits 0x30 on any of three globals, a renderer flag
// bit or a family show flag bit. With a view state, it also sets bits 0x90 in these cases:
// - The family's time is behind the copy that the state kept from the previous InitViews by more than one limit, or
//   that copy is below the other limit.
// - The view's +0x6A0 bit 0x80 is set.
// - The family's time is past the copy by GEngine's PrimitiveProbablyVisibleTime.
// - The camera turned or moved past GEngine's thresholds since the state's copies of the view matrix and origin.
// Only the last two tests are skipped when bit 0x80 is set. InitViews then overwrites the matrix and origin copies with
// the view's +0x60 and +0x3E0.
constexpr std::uint32_t VIEW_FLAGS_HISTORY_RESET = 0x10u;
constexpr std::uint32_t VIEW_FLAGS_RESET_BY_GLOBALS = 0x20u;
constexpr std::size_t FAMILY_INIT_VIEWS_TIME_FIELD = 0x24u;
constexpr std::size_t VIEW_STATE_INIT_VIEWS_TIME_FIELD = 0x270u;
constexpr std::size_t VIEW_STATE_INIT_VIEWS_VIEW_MATRIX_FIELD = 0x280u;
constexpr std::size_t VIEW_STATE_INIT_VIEWS_ORIGIN_FIELD = 0x2C0u;
constexpr std::uintptr_t INIT_VIEWS_TIME_BEHIND_LIMIT_OFFSET = 0xF1B128u;
constexpr std::uintptr_t INIT_VIEWS_TIME_MIN_OFFSET = 0xE264A0u;
constexpr std::size_t VIEW_SCENE_FLAGS_FIELD = 0x6A0u;
constexpr std::uint32_t VIEW_INSTANT_SWITCH_FLAG = 0x80u;
constexpr std::size_t ENGINE_CAMERA_ROTATION_THRESHOLD_FIELD = 0x538u;
constexpr std::size_t ENGINE_CAMERA_TRANSLATION_THRESHOLD_FIELD = 0x53Cu;
constexpr std::size_t ENGINE_PRIMITIVE_PROBABLY_VISIBLE_TIME_FIELD = 0x540u;
// A LocalPlayer's controller, the controller's camera and the camera's ViewTarget.Target.
constexpr std::size_t LOCAL_PLAYER_CONTROLLER_FIELD = 0x30u;
constexpr std::size_t CONTROLLER_CAMERA_FIELD = 0x358u;
constexpr std::size_t CAMERA_VIEW_TARGET_FIELD = 0x3E8u;

}  // namespace batmanac::upscaling
