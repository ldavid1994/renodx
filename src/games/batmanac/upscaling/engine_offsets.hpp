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

// A field of an engine object at a byte offset.
template <typename T>
static T EngineField(const void* object, std::size_t offset) {
  T value;
  std::memcpy(&value, static_cast<const std::byte*>(object) + offset, sizeof(T));
  return value;
}
// The renderer's FViewInfo array (+0x50, count +0x54) holds its views this many bytes apart.
constexpr std::uintptr_t VIEW_STRIDE = 0x17B0u;

// A pooled mesh particle update (one instance per pool slot, in slot order): its serial, from the counter it shares with
// the pool's slot adds; its instance records, 64 bytes each, the instance stream verbatim; and per instance the engine's
// particle id (slot +0x4) and the serial of that id's last add before the update.
constexpr std::size_t POOL_INSTANCE_BYTES = 64u;

// The pass of a DrawMesh call, read from its caller in the engine.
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

// A sprite fill's vertex and its quad of four.
constexpr std::uint32_t SPRITE_VERTEX_BYTES = 0x40u;
constexpr std::size_t SPRITE_QUAD_BYTES = 4u * SPRITE_VERTEX_BYTES;

// Engine globals as offsets from the exe's base: the RHI (its D3D11 device at +0x44) and GSceneRenderTargets with its
// scene color surface (+0x7C), resolved texture (+0x78) and depth texture (+0x9C, its D3D11 texture at +0x00).
constexpr std::uint32_t GLOBAL_RHI_OFFSET = 0x124B9F8u;
constexpr std::uint32_t SCENE_TARGETS_OFFSET = 0x1290338u;
constexpr std::uint32_t SCENE_COLOR_TEXTURE_OFFSET = 0x12903B0u;
constexpr std::uint32_t SCENE_COLOR_SURFACE_OFFSET = 0x12903B4u;
constexpr std::uint32_t SCENE_DEPTH_TEXTURE_OFFSET = 0x12903D4u;
// The system settings' MotionBlur (BmEngine.ini [SystemSettings] MotionBlur, the launcher's Motion Blur), a 4-byte bool.
constexpr std::uint32_t SYSTEM_SETTINGS_MOTION_BLUR_OFFSET = 0x1257D14u;
constexpr std::size_t SCENE_DEPTH_TEXTURE_FIELD = 0x0u;
constexpr std::size_t SCENE_DEPTH_SRV_FIELD = 0x4u;
// An object's name: its index in the name table and its number (0 for none).
constexpr std::size_t OBJECT_NAME_INDEX_FIELD = 0x1Cu;
constexpr std::size_t OBJECT_NAME_NUMBER_FIELD = 0x20u;
constexpr std::size_t OBJECT_OUTER_FIELD = 0x18u;

// The material render proxies whose material objects are reached through another proxy, the material instance proxies
// and the material's own proxy, by vtable, and the fields that lead to the material objects.
constexpr std::array<std::uintptr_t, 5> FORWARDING_PROXY_VTABLE_OFFSETS = {0xE52194u, 0xEFCC9Cu, 0xEFCCC4u, 0xF92E8Cu, 0xF95A8Cu};
constexpr std::array<std::uintptr_t, 2> INSTANCE_PROXY_VTABLE_OFFSETS = {0xE7FC88u, 0xE7FEB0u};
constexpr std::uintptr_t MATERIAL_PROXY_VTABLE_OFFSET = 0xE78830u;
constexpr std::size_t FORWARDED_PROXY_FIELD = 0xA8u;
constexpr std::size_t INSTANCE_PROXY_PARENT_FIELD = 0xACu;
constexpr std::size_t INSTANCE_PROXY_INSTANCE_FIELD = 0xB0u;
constexpr std::size_t MATERIAL_PROXY_MATERIAL_FIELD = 0xA8u;

// The uniform expression classes, by vtable: Time and RealTime read the view family's times, FlipBookTextureParameter
// its texture's frame offset, which the texture's tick advances; the others are told apart by their IsConstant (slot
// +0x14), which follows the child links at +0x8 (one child), +0x8 and +0xC (two) or +0x8 to +0x10 (three).
constexpr std::uintptr_t TIME_EXPRESSION_VTABLE_OFFSET = 0xE7B6E8u;
constexpr std::uintptr_t REAL_TIME_EXPRESSION_VTABLE_OFFSET = 0xE7B704u;
constexpr std::uintptr_t FLIP_BOOK_EXPRESSION_VTABLE_OFFSET = 0xE7B77Cu;
constexpr std::uintptr_t ONE_CHILD_IS_CONSTANT_OFFSET = 0x16D690u;
constexpr std::uintptr_t TWO_CHILDREN_IS_CONSTANT_OFFSET = 0x16D1B0u;
constexpr std::uintptr_t THREE_CHILDREN_IS_CONSTANT_OFFSET = 0x16D470u;

// The translucency DrawDynamicMesh's scene callers by return offset (the static and dynamic translucent sets' draws and a
// third), its tile renderer caller (MaterialEffect proxies and canvas tiles), and the particle upsample composite: the
// quad the translucent set's Draw draws onto the scene color from the particle downsample surface.
constexpr std::array<std::uint32_t, 3> TRANSLUCENCY_SCENE_RETURN_OFFSETS = {0x5F199Eu, 0x5F1CD2u, 0x5F1DDBu};
constexpr std::uint32_t TRANSLUCENCY_TILE_RETURN_OFFSET = 0x2012ECu;
constexpr std::uint32_t PARTICLE_UPSAMPLE_QUAD_RETURN_OFFSET = 0x5F321Bu;
// The rain proxy's DrawDynamicElements slot in its vtable, and the RHI's DrawPrimitiveUP slot in its vtable.
constexpr std::uint32_t RAIN_RENDER_SLOT_OFFSET = 0xE915B4u;
constexpr std::uint32_t RHI_DRAW_PRIMITIVE_UP_SLOT_OFFSET = 0xFBD2DCu;
// The rope proxy's DrawDynamicElements slot in its vtable.
constexpr std::uint32_t ROPE_DRAW_SLOT_OFFSET = 0x10BA8BCu;
// A rope proxy's cached-draw flag: its draw sets it after rebuilding the proxy's mesh builder from its render data, an
// update command clears it when it stores new render data.
constexpr std::size_t ROPE_CACHED_DRAW_FIELD = 0xA5u;

// A skeletal mesh's LOD models (+0xE0, one pointer per level of detail) and in each the bones its evaluation writes
// (u16 list at +0x18, count at +0x1C) and its vertex count (+0x6C).
constexpr std::size_t SKELETAL_MESH_LOD_MODELS_FIELD = 0xE0u;
constexpr std::size_t LOD_MODEL_BONE_LIST_FIELD = 0x18u;
constexpr std::size_t LOD_MODEL_BONE_COUNT_FIELD = 0x1Cu;
constexpr std::size_t LOD_MODEL_VERTEX_COUNT_FIELD = 0x6Cu;
// A GPU-skin mesh object's skeletal mesh (+0x28), its per-LOD resources (+0x40, count +0x44, 0x64 bytes each, the morph
// delta buffer's RHI handle at +0x1C) and its shown dynamic data (+0x4C, level of detail at +0x34).
constexpr std::size_t MESH_OBJECT_SKELETAL_MESH_FIELD = 0x28u;
constexpr std::size_t MESH_OBJECT_LOD_RESOURCES_FIELD = 0x40u;
constexpr std::size_t MESH_OBJECT_LOD_RESOURCES_COUNT_FIELD = 0x44u;
constexpr std::size_t LOD_RESOURCES_STRIDE = 0x64u;
constexpr std::size_t LOD_RESOURCES_MORPH_BUFFER_FIELD = 0x1Cu;
constexpr std::size_t MESH_OBJECT_DYNAMIC_DATA_FIELD = 0x4Cu;
constexpr std::size_t DYNAMIC_DATA_LOD_FIELD = 0x34u;
// A morph target's LOD models (+0x2C, 16 bytes each: vertices at +0, their count at +4; 20 bytes per vertex: position
// delta, packed tangent delta at +0xC, vertex index at +0x10) and their count (+0x30).
constexpr std::size_t MORPH_TARGET_LOD_MODELS_FIELD = 0x2Cu;
constexpr std::size_t MORPH_TARGET_LOD_COUNT_FIELD = 0x30u;

// A mesh emitter data's particle copy: the active count (+0x8C), the stride (+0x90), the particles (+0x94), and the
// active slots in draw order (TArray<WORD>: data +0xA0, count +0xA4). For a pool's data the count is its instance count
// and the instance records are at +0x14C; the instance buffer object at +0x140 holds its RHI buffer at +0x14, which the
// instanced draw creates and fills on its first Render of the data; the instanced vertex factory is at +0x144. +0xCC
// selects a debug render mode (modes 1 and 2 call RenderDebug; any nonzero value bypasses normal rendering); +0x148 bit 0
// selects the PhysX pool path. ZOffset (+0x188) is added to the view's PreViewTranslation z around a pool's instanced
// draw; RenderInstanced (0xA5D2C0) adds none.
// Render draws nothing for an emitter data without bValid (+0x4 bit 1).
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
// An emitter instance's template (+0x4), its particles (+0x40), its stride (+0xD0) and slot count (+0xD8).
constexpr std::size_t EMITTER_INSTANCE_SPRITE_TEMPLATE_FIELD = 0x4u;
constexpr std::size_t EMITTER_INSTANCE_PARTICLES_FIELD = 0x40u;
constexpr std::size_t EMITTER_INSTANCE_PARTICLE_STRIDE_FIELD = 0xD0u;
constexpr std::size_t EMITTER_INSTANCE_MAX_ACTIVE_FIELD = 0xD8u;
// A particle pool: slot stride (+0x4), slots (+0x8), slot count (+0x10), its owner (+0x44), whose emitter data is at
// +0x18; a slot's particle id is at +0x4.
constexpr std::size_t POOL_SLOT_STRIDE_FIELD = 0x4u;
constexpr std::size_t POOL_SLOTS_FIELD = 0x8u;
constexpr std::size_t POOL_SLOT_COUNT_FIELD = 0x10u;
constexpr std::size_t POOL_OWNER_FIELD = 0x44u;
constexpr std::size_t POOL_OWNER_DATA_FIELD = 0x18u;
constexpr std::size_t POOL_SLOT_ID_FIELD = 0x4u;
// The return offset of the Init call that builds an emitter data from a saved replay frame's particles, with the live
// emitter instance, whose slots then held other particles.
constexpr std::uint32_t REPLAY_INIT_RETURN_OFFSET = 0x63A6BCu;
// The return offset of the mesh particle feeder's pool slot add; the sprite feeder's adds go to sprite pools.
constexpr std::uint32_t MESH_POOL_ADD_RETURN_OFFSET = 0x6148CCu;
// The mesh emitter instance's vtable, whose dynamic data builders are the Init callers that copy an instance's spawn
// serials, and the sprite emitter instance's, whose GetDynamicData (slot +0xA8) builds the sprite emitter data the
// sprite fill draws; PreSpawn is shared by the other emitter instance classes.
constexpr std::uintptr_t MESH_EMITTER_INSTANCE_VTABLE_OFFSET = 0xF85D08u;
constexpr std::uintptr_t SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET = 0xF85B48u;
constexpr std::size_t EMITTER_INSTANCE_PRE_SPAWN_SLOT = 0x78u;
constexpr std::size_t EMITTER_INSTANCE_GET_DYNAMIC_DATA_SLOT = 0xA8u;
// The sprite and mesh emitter datas' vtables; the sprite data's fill (slot +0x48) writes its quads' vertices.
constexpr std::uintptr_t SPRITE_EMITTER_DATA_VTABLE_OFFSET = 0xF843A8u;
constexpr std::uintptr_t MESH_EMITTER_DATA_VTABLE_OFFSET = 0xF92E48u;
constexpr std::size_t SPRITE_DATA_FILL_SLOT = 0x48u;
// Each class's scalar deleting destructor (vtable slot 0) calls its destructor body, which calls the base destructor body
// every emitter instance or emitter data runs: the return offset of slot 0's call, and of the body's call of the base (0:
// slot 0 calls the base itself).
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
// The sprite vertex factory type, as an image offset: built only for sprite emitter datas whose vertices are
// SPRITE_VERTEX_BYTES, four per quad, filled by the sprite fill.
constexpr std::uintptr_t SPRITE_VERTEX_FACTORY_TYPE_OFFSET = 0x129B224u;
// The RHI's draw from CPU data binds its vertices in vertex buffer slot 0; stream-out writes a quad's two triangles as six
// vertices.
constexpr UINT SPRITE_VERTEX_SLOT = 0u;
// A sprite emitter data's copies of its instance's particle indices (TArray data +0xA4), its particle count (+0x90) and
// the most quads it draws (+0xCC, none when negative); the sort's order entries are 8 bytes, the index position first.
constexpr std::size_t SPRITE_DATA_PARTICLE_INDICES_FIELD = 0xA4u;
constexpr std::size_t SPRITE_DATA_PARTICLE_COUNT_FIELD = 0x90u;
constexpr std::size_t SPRITE_DATA_MAX_DRAWN_FIELD = 0xCCu;
constexpr std::size_t SPRITE_ORDER_ENTRY_BYTES = 8u;
// A DrawMesh element of an emitter's dynamic mesh: its emitter data.
constexpr std::size_t PARTICLE_ELEMENT_DATA_FIELD = 0x88u;
// The vertex factory types, as image offsets, whose shader parameters' Set uploads a bone palette: the GPU-skin and
// GPU-skin morph factories' (the factory's palette, +0x218) and the APEX destructible and clothing factories' (the APEX
// bone buffer of the factory's render resource, +0x21C).
constexpr std::array<std::uintptr_t, 4> SKINNED_VERTEX_FACTORY_TYPE_OFFSETS = {0x124C47Cu, 0x124C4ACu, 0x12A0CD0u, 0x12A0D00u};
// The APEX destructible and clothing skin factory types: their draws read bones from the APEX bone buffer their render
// resource (+0x21C) holds.
constexpr std::array<std::uintptr_t, 2> APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS = {0x12A0CD0u, 0x12A0D00u};
constexpr std::size_t LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD = 0xAu;
constexpr std::size_t LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD = 0x10u;
// The thunk's offset from the exe's base (0xEBD936, jmp dword ptr [0x1205794]).
constexpr std::size_t MATRIX_INVERSE_THUNK_OFFSET = 0xABD936u;
constexpr std::size_t INSTANCED_TRANSLATION_PARAMETER_FIELD = 0x10u;
constexpr std::uint16_t INSTANCED_TRANSLATION_MAX_BYTES = 12u;
// An FShader's vertex shader RHI object, whose +0 is the ID3D11VertexShader the RHI's bound shader state binds.
constexpr std::size_t SHADER_VERTEX_SHADER_FIELD = 0x2Cu;

// A mesh element's material render proxy, which the translucency DrawDynamicMesh asks for its material.
constexpr std::size_t MESH_ELEMENT_MATERIAL_PROXY_FIELD = 0x94u;

// A rope proxy's interpolation scale (+0xB0), mesh builder (+0xB4) and render data (+0xD0); the render data's point
// rotations (FQuat array at +0x0) and positions (FVector array at +0xC). An engine array's count follows its data (+0x4).
constexpr std::size_t ROPE_INTERPOLATION_SCALE_FIELD = 0xB0u;
constexpr std::size_t ROPE_BUILDER_FIELD = 0xB4u;
constexpr std::size_t ROPE_RENDER_DATA_FIELD = 0xD0u;
constexpr std::size_t RENDER_DATA_ROTATIONS_FIELD = 0x0u;
constexpr std::size_t RENDER_DATA_POSITIONS_FIELD = 0xCu;
constexpr std::size_t ENGINE_ARRAY_COUNT_FIELD = 0x4u;
// A mesh builder's vertices (array at +0xC), 32 bytes each with the world position first; a rope renderer's builder
// (+0x24).
constexpr std::size_t MESH_BUILDER_VERTICES_FIELD = 0xCu;
constexpr std::size_t MESH_BUILDER_VERTEX_BYTES = 32u;
constexpr std::size_t ROPE_RENDERER_BUILDER_FIELD = 0x24u;
// A scene info's proxy and component, and a proxy's LocalToWorld.
constexpr std::size_t SCENE_INFO_PROXY_FIELD = 0x4u;
constexpr std::size_t SCENE_INFO_COMPONENT_FIELD = 0x8u;
constexpr std::size_t PROXY_LOCAL_TO_WORLD_FIELD = 0x10u;
// A primitive component's scene info (+0x68): a rope fill whose component has no scene info, or a scene info without a
// proxy, frees its render data instead of sending it.
constexpr std::size_t COMPONENT_SCENE_INFO_FIELD = 0x68u;
// The rope update command's proxy (+0x4) and the rope proxy's render data (+0xD0), which the command's Execute frees and
// replaces.
constexpr std::size_t ROPE_COMMAND_PROXY_FIELD = 0x4u;
constexpr std::size_t ROPE_PROXY_RENDER_DATA_FIELD = 0xD0u;
// A rope component's physics (+0x218), attach flags (+0x194: end 1 attached 0x2, end 2 0x4) and the attach components
// its ends follow (+0x1A0, +0x1A4); a rope physics object's type (+0x8: 0 a leaf tree, 1 a node array) and component
// (+0x4).
constexpr std::size_t ROPE_COMPONENT_PHYSICS_FIELD = 0x218u;
constexpr std::size_t ROPE_COMPONENT_ATTACH_FLAGS_FIELD = 0x194u;
constexpr std::array<std::uint32_t, 2> ROPE_END_ATTACHED_FLAGS = {0x2u, 0x4u};
constexpr std::array<std::size_t, 2> ROPE_COMPONENT_ATTACH_COMPONENT_FIELDS = {0x1A0u, 0x1A4u};
constexpr std::size_t ROPE_PHYSICS_TYPE_FIELD = 0x8u;
constexpr std::uint32_t LEAF_TREE_PHYSICS = 0u;
constexpr std::uint32_t NODE_ARRAY_PHYSICS = 1u;
constexpr std::size_t ROPE_PHYSICS_COMPONENT_FIELD = 0x4u;
// A leaf tree's root section (+0x10); a section's type (+0x4: 0 a node, 1 a leaf); a node's first leaf and a leaf's next
// leaf (+0x1C).
constexpr std::size_t LEAF_TREE_ROOT_FIELD = 0x10u;
constexpr std::size_t ROPE_SECTION_TYPE_FIELD = 0x4u;
constexpr std::uint32_t NODE_SECTION = 0u;
constexpr std::uint32_t LEAF_SECTION = 1u;
constexpr std::size_t ROPE_NODE_FIRST_LEAF_FIELD = 0x1Cu;
constexpr std::size_t ROPE_LEAF_NEXT_FIELD = 0x1Cu;
// A node array's nodes (pointer array at +0x14).
constexpr std::size_t NODE_ARRAY_NODES_FIELD = 0x14u;
// RRope2's simple and sphere chain node lists (first node at +0x14 and +0xC, next node at +0x50 and +0x30); a render
// updater's render points (array at +0x40), 32 bytes each (position, rotation).
constexpr std::array<std::size_t, 2> CHAIN_FIRST_NODE_FIELDS = {0x14u, 0xCu};
constexpr std::array<std::size_t, 2> CHAIN_NEXT_NODE_FIELDS = {0x50u, 0x30u};
constexpr std::size_t RENDER_UPDATER_POINTS_FIELD = 0x40u;
constexpr std::size_t RENDER_POINT_BYTES = 32u;
// A render point's position (12 bytes at +0x0) and rotation (16 bytes at +0x10); the 4 bytes between them are not copied
// by the engine's array writes.
constexpr std::size_t RENDER_POINT_POSITION_BYTES = 12u;
constexpr std::size_t RENDER_POINT_ROTATION_FIELD = 0x10u;
// A render updater's component (+0x2C) and the component's physics updater (+0x1D8).
constexpr std::size_t RENDER_UPDATER_COMPONENT_FIELD = 0x2Cu;
constexpr std::size_t ROPE2_COMPONENT_PHYSICS_UPDATER_FIELD = 0x1D8u;
// The render point appends by return offset: the end connections' end 1 and end 2 appends, the two points of a rope from
// the connections alone, and the render offsets' end 2 copy; the render offsets' end 1 copy insert.
constexpr std::array<std::uint32_t, 2> END_CONNECTION_APPEND_RETURN_OFFSETS = {0xA955C0u, 0xA95723u};
constexpr std::array<std::uint32_t, 2> CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS = {0xA95B5Eu, 0xA95B8Bu};
constexpr std::uint32_t END_2_OFFSET_COPY_RETURN_OFFSET = 0xA95E01u;
constexpr std::uint32_t END_1_OFFSET_COPY_RETURN_OFFSET = 0xA95C4Eu;
// AddSpooledEffect's GetPosition call for a sub-point, by return offset; at GetPosition's entry AddSpooledEffect's locals
// start 0x18 above the stack, with the segment index (+0x30), the segment's step (+0x4C) and the sub-point's t (+0x90).
constexpr std::uint32_t SPOOLED_SUB_POINT_RETURN_OFFSET = 0xA86BD2u;
constexpr std::size_t SPOOL_LOCALS_STACK_OFFSET = 0x18u;
constexpr std::size_t SPOOL_SEGMENT_FIELD = 0x30u;
constexpr std::size_t SPOOL_STEP_FIELD = 0x4Cu;
constexpr std::size_t SPOOL_T_FIELD = 0x90u;
// RRope2's capsule chain capsules (pointer array at +0x8).
constexpr std::size_t CAPSULE_CHAIN_CAPSULES_FIELD = 0x8u;
// The fills' render data constructor calls by return offset: the leaf tree's, the node array's and its spooled
// replacement's; the render updater's CreateRenderData call in Update; the leaf tree fill's end 1 and end 2 attachment
// checks.
constexpr std::uint32_t LEAF_TREE_RENDER_DATA_RETURN_OFFSET = 0xA77134u;
constexpr std::uint32_t NODE_ARRAY_RENDER_DATA_RETURN_OFFSET = 0xA8A247u;
constexpr std::uint32_t SPOOLED_RENDER_DATA_RETURN_OFFSET = 0xA8632Au;
constexpr std::uint32_t RENDER_UPDATER_RENDER_DATA_RETURN_OFFSET = 0xAA119Cu;
constexpr std::array<std::uint32_t, 2> END_ATTACHMENT_CHECK_RETURN_OFFSETS = {0xA772E8u, 0xA776F5u};
// DrawInternal's AddTransformRope and AddTransformChain calls by return offset: the ring at point 0, the interpolated
// rings, the ring at point i. At an interpolated call, DrawInternal's t is at +0x7C from AddTransform's entry stack.
constexpr std::array<std::array<std::uint32_t, 3>, 2> ADD_TRANSFORM_RETURN_OFFSETS = {{{0xA73CFBu, 0xA74588u, 0xA745F9u}, {0xA73CEFu, 0xA74581u, 0xA745F2u}}};
constexpr std::size_t INTERPOLATED_RING_T_STACK_OFFSET = 0x7Cu;
// The rope leaf and node vtables, whose slot 0 is their deleting destructor.
constexpr std::uint32_t ROPE_LEAF_VTABLE_OFFSET = 0x10BA148u;
constexpr std::uint32_t ROPE_NODE_VTABLE_OFFSET = 0x10BA14Cu;

// BatmanAC.exe's Ocean SetParameters, __thiscall on the Waves or Skirt vertex shader with 13 stack arguments, the view
// first; its only callers, in the Ocean proxy's DrawDynamicElements, call it once before each of their two draws, with no
// other draw between a call and its draw, and keep the proxy in ebx, which the call preserves. The proxy's waves vertex
// buffer (+0x84) holds the grid's point count per side (+0x1C, clamped to 4-100) and side length (+0x20).
constexpr std::array<std::uint32_t, 2> OCEAN_PARAMETERS_RETURN_OFFSETS = {0x1BA56Bu, 0x1BA798u};
constexpr std::size_t OCEAN_WAVES_VERTEX_BUFFER_FIELD = 0x84u;
constexpr std::uintptr_t OCEAN_WAVES_VERTEX_BUFFER_VTABLE_OFFSET = 0xE8C2C8u;
constexpr std::size_t OCEAN_GRID_POINTS_FIELD = 0x1Cu;
constexpr std::size_t OCEAN_GRID_SIZE_FIELD = 0x20u;
constexpr std::size_t VIEW_PRE_VIEW_TRANSLATION_FIELD = 0x240u;

// The engine RHI's per-stage constant buffer arrays (data, count) of the vertex, hull, domain and pixel shaders, which its
// commits bind with VSSetConstantBuffers, HSSetConstantBuffers, DSSetConstantBuffers and PSSetConstantBuffers. Each slot the
// engine writes in holds an object with its D3D buffers (+0x20, count +0x34) and its CPU copy (+0x2C), which the commit
// before a draw uploads.
constexpr std::array<std::size_t, 4> RHI_STAGE_BUFFERS = {0x41Cu, 0x428u, 0x434u, 0x440u};
// The byte count a slot object's CPU copy (+0x2C) is allocated with.
constexpr std::size_t RHI_CONSTANT_BUFFER_COPY_BYTES_FIELD = 0x24u;

// The material SetMesh parameters the vertex, hull, domain and pixel stages' copies of one SetMesh body write from the
// same scene info, mesh element and view (FShaderParameters of 6 bytes from +0x6: buffer index, byte offset, byte count),
// with the bytes each one's setter writes at most: ObjectWorldPositionAndRadius, ObjectOrientation,
// WindDirectionAndSpeed, FoliageImpulseDirection, FoliageNormalizedRotationAxisAndAngle and the LOD fade. With a null
// scene info the body writes none.
constexpr std::size_t MESH_PARAMETERS_FIELD = 0x6u;
constexpr std::size_t SHADER_PARAMETER_BYTES = 6u;
constexpr std::array<std::uint16_t, 6> MESH_PARAMETER_BYTES = {16u, 12u, 16u, 12u, 16u, 4u};
// WindDirectionAndSpeed, FoliageImpulseDirection and FoliageNormalizedRotationAxisAndAngle, in that order.
constexpr std::array<std::size_t, 3> WIND_AND_FOLIAGE_PARAMETERS = {2u, 3u, 4u};
// ObjectWorldPositionAndRadius, the scene info's bounds origin (+0x38) and sphere radius (+0x50), which only its
// constructor and the transform update's changed-bounds branch write; ObjectOrientation, row 2 of the mesh element's
// LocalToWorld; the LOD fade, 1.0 unless the scene info's ReplacementMassiveLODDistance (+0x5C, written only by its
// constructor) is above 0, else a function of the draw's view origin and the bounds.
constexpr std::size_t OBJECT_POSITION_AND_RADIUS_PARAMETER = 0u;
constexpr std::size_t OBJECT_ORIENTATION_PARAMETER = 1u;
constexpr std::size_t LOD_FADE_PARAMETER = 5u;
constexpr std::size_t SCENE_INFO_BOUNDS_ORIGIN_FIELD = 0x38u;
constexpr std::size_t SCENE_INFO_BOUNDS_EXTENT_FIELD = 0x44u;
constexpr std::size_t SCENE_INFO_BOUNDS_RADIUS_FIELD = 0x50u;
constexpr std::size_t SCENE_INFO_REPLACEMENT_LOD_DISTANCE_FIELD = 0x5Cu;
// A static draw list's element, an FStaticMesh: the mesh element, then its draw distances, then its scene info.
constexpr std::size_t MESH_ELEMENT_BYTES = 0xCCu;
constexpr std::size_t STATIC_MESH_SCENE_INFO_FIELD = MESH_ELEMENT_BYTES + 0x8u;
// The hull and domain shaders' material parameters, and the domain shader's parameter its SetMesh writes after them
// from the mesh element's LocalToWorld (and nothing else).
constexpr std::size_t TESSELLATION_MATERIAL_PARAMETERS_FIELD = 0x6Cu;
constexpr std::size_t DOMAIN_LOCAL_TO_WORLD_PARAMETER_FIELD = 0xBCu;
// The vertex stage's own parameter its SetMesh writes after the body: the mesh element's LocalToWorld with rows 0-2
// normalized by BatmanAC.exe's matrix row normalize (__thiscall on the matrix, one float argument, ret 4), which scales
// each row whose squared length exceeds the argument and reads only the matrix, the argument, constants and its
// statics. The SetMesh passes the float at NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET.
constexpr std::size_t VERTEX_NORMALIZED_LOCAL_TO_WORLD_PARAMETER_FIELD = 0x50u;
constexpr std::uintptr_t NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET = 0xE1BADCu;

// The view origin the LOD fade reads: the view's ViewOrigin (+0x3E0) when its w (+0x3EC) is above 0, else the origin at
// +0x6F0, which the view's constructor copies from one of its arguments.
constexpr std::size_t VIEW_ORIGIN_FIELD = 0x3E0u;
constexpr std::size_t VIEW_ORIGIN_W_FIELD = 0x3ECu;
constexpr std::size_t VIEW_OTHER_ORIGIN_FIELD = 0x6F0u;
// The LOD fade's 1.0 and 0.5, BatmanAC.exe's constants.
constexpr std::uintptr_t LOD_FADE_ONE_OFFSET = 0x10F2E3Cu;
constexpr std::uintptr_t LOD_FADE_HALF_OFFSET = 0x10DDED4u;

// The scene info's FScene, the scene's wind-source list (the sources' addresses, then their count), the bytes of a source
// the engine's wind function reads, and GetFoliageParameters in a primitive proxy's vtable. The SetMesh's wind value is
// that function of the list and the scene info's bounds origin, which only the transform update command changes.
constexpr std::size_t SCENE_INFO_SCENE_FIELD = 0x9Cu;
constexpr std::size_t SCENE_WIND_SOURCES_FIELD = 0x263Cu;
constexpr std::size_t SCENE_WIND_SOURCE_COUNT_FIELD = 0x2640u;
constexpr std::size_t WIND_SOURCE_BYTES = 0x30u;
constexpr std::size_t PROXY_FOLIAGE_PARAMETERS_SLOT = 0x40u;
// The interactive foliage proxy's impulse and rotation (7 floats), which its GetFoliageParameters returns and only its
// update command overwrites, and the engine's flag that rendering runs on a separate thread (0x165680C), without which the
// update writes them without the command.
constexpr std::size_t INTERACTIVE_FOLIAGE_VALUES_FIELD = 0xF4u;
constexpr std::uintptr_t THREADED_RENDERING_OFFSET = 0x125680Cu;

// The MaterialInstance's resources (+0x88, and +0x8C and +0x90 when set) that its parameter commands write.
constexpr std::array<std::size_t, 3> MATERIAL_INSTANCE_RESOURCE_FIELDS = {0x88u, 0x8Cu, 0x90u};
// The shader map of an FMaterial (+0x5C), which GetMaterial requires of the FMaterial it returns and whose binding
// entries index the proxy's cache.
constexpr std::size_t MATERIAL_SHADER_MAP_FIELD = 0x5Cu;
// The engine's material platform index, by which GetMaterial picks a MaterialInstance's static permutation FMaterial
// (+0x80) and a UMaterial's material resource; FArchive's loading flag; FMaterial::Compile's out shader map argument.
constexpr std::uintptr_t MATERIAL_PLATFORM_OFFSET = 0x12571BCu;
constexpr std::size_t INSTANCE_STATIC_PERMUTATION_FIELD = 0x80u;
constexpr std::size_t ARCHIVE_LOADING_FIELD = 0x10u;
constexpr std::size_t COMPILE_OUT_SHADER_MAP_ARGUMENT = 3u;
constexpr std::size_t RENDER_CONTEXT_CACHED_FIELD = 0x10u;
// The proxy's expression cache of each stage: packed scalars (+0x4, element count +0x8) and vectors (+0x10, count +0x14).
constexpr std::array<std::size_t, 3> MATERIAL_CACHE_FIELDS = {0x30u, 0x58u, 0x80u};
constexpr std::size_t CACHE_SCALARS_FIELD = 0x4u;
constexpr std::size_t CACHE_VECTORS_FIELD = 0x10u;
// The parameters' binding entries: scalar (+0x2C, count +0x30) and vector (+0x38, count +0x3C), each an element index
// and the FShaderParameter it uploads to (buffer index, byte offset, byte count).
constexpr std::size_t MATERIAL_SCALAR_ENTRIES_FIELD = 0x2Cu;
constexpr std::size_t MATERIAL_VECTOR_ENTRIES_FIELD = 0x38u;
constexpr std::size_t MATERIAL_ENTRY_BYTES = 12u;
// The render context a Set passes (proxy, world time +0x4, real time +0x8, view, cache flag, 0), and the times the
// player renderer's view family holds (+0x20, +0x28), which player render contexts take.
constexpr std::size_t RENDER_CONTEXT_BYTES = 0x18u;
constexpr std::size_t RENDER_CONTEXT_TIME_FIELD = 0x4u;
constexpr std::size_t RENDER_CONTEXT_REAL_TIME_FIELD = 0x8u;
constexpr std::size_t RENDERER_WORLD_TIME_FIELD = 0x20u;
constexpr std::size_t RENDERER_REAL_TIME_FIELD = 0x28u;
// An expression cache's bytes (frame stamp, then the scalar, vector and texture arrays) and its textures (+0x1C).
constexpr std::size_t EXPRESSION_CACHE_BYTES = 0x28u;
constexpr std::size_t CACHE_TEXTURES_FIELD = 0x1Cu;
// The proxy's expression cache member, whose destructor every material render proxy's destructor runs.
constexpr std::size_t MATERIAL_PROXY_CACHE_FIELD = 0x8u;
// The vertex, hull and domain uniform expression blocks in a material's shader map ([FMaterial + 0x5C]).
constexpr std::array<std::size_t, 3> STAGE_EXPRESSIONS_FIELDS = {0x110u, 0x134u, 0x158u};
constexpr std::size_t MATERIAL_INSTANCE_PARENT_FIELD = 0xACu;
constexpr std::size_t MATERIAL_INSTANCE_SELECTED_FIELD = 0xB8u;
constexpr std::size_t MATERIAL_INSTANCE_HOVERED_FIELD = 0xBCu;
constexpr std::size_t GET_RENDER_PROXY_SLOT = 0x168u;
// The engine's selection-colors switch: while set, a UMaterial default instance's color parameter follows the view's
// selection flag; otherwise it is GEngine's UnselectedMaterialColor (+0x5E8).
constexpr std::uintptr_t SELECTION_COLORS_OFFSET = 0x1199384u;
constexpr std::uintptr_t ENGINE_OFFSET = 0x1261800u;
constexpr std::size_t UNSELECTED_MATERIAL_COLOR_FIELD = 0x5E8u;
// What GetMaterial falls back to when the FMaterial it tests has no shader map: GEngine's default material (+0xD8) or,
// for a default instance whose FMaterial reports use with decals (vtable +0xB4, __thiscall), its default decal material
// (+0xE8); for a MaterialInstance resource, the default material when its MaterialInstance's static permutation flag
// (bit 0 of +0x74) is set, else its parent. A default instance's FMaterial is its UMaterial's GetMaterialResource
// (vtable +0x188, __thiscall, the platform index), and it passes its selected and hovered flags (+0xB0, +0xB4).
constexpr std::size_t ENGINE_DEFAULT_MATERIAL_FIELD = 0xD8u;
constexpr std::size_t ENGINE_DEFAULT_DECAL_MATERIAL_FIELD = 0xE8u;
constexpr std::size_t INSTANCE_STATIC_PERMUTATION_FLAGS_FIELD = 0x74u;
constexpr std::size_t GET_MATERIAL_RESOURCE_SLOT = 0x188u;
constexpr std::size_t MATERIAL_USED_WITH_DECALS_SLOT = 0xB4u;
constexpr std::size_t DEFAULT_INSTANCE_SELECTED_FIELD = 0xB0u;
constexpr std::size_t DEFAULT_INSTANCE_HOVERED_FIELD = 0xB4u;
// The viewport client's two calls of it, by return address: the players' family's and the extra family's.
constexpr std::uint32_t PLAYER_FAMILY_RETURN_OFFSET = 0x3CD93Bu;
constexpr std::uint32_t EXTRA_FAMILY_RETURN_OFFSET = 0x3CCD08u;
// Its callers, by return address: BeginRenderingViewFamily's rendered families; and those whose renderer is not recorded:
// BeginRenderingViewFamily's branch without a Render, the scene capture probes' two direct calls and their helper's.
constexpr std::uint32_t VIEW_FAMILY_RENDERER_RETURN_OFFSET = 0x5B24F1u;
constexpr std::array<std::uint32_t, 4> UNRECORDED_RENDERER_RETURN_OFFSETS = {0x40ACE2u, 0x40B667u, 0x5B1431u, 0x5B263Du};
// Its callers, by return address: RenderViewFamily_RenderThread after the Render, BeginRenderingViewFamily's branch
// without a Render (inline and its command), and the scene capture probes' three cleanups.
constexpr std::array<std::uint32_t, 6> DESTROY_RENDERER_RETURN_OFFSETS = {0x40AD94u, 0x40B719u, 0x5B13A9u, 0x5B1542u, 0x5B22FDu, 0x5B271Au};
// Its callers, by return address: RenderViewFamily_RenderThread, which renders the families BeginRenderingViewFamily
// queued, and the four calls in the scene capture probes' CaptureScene functions.
constexpr std::uint32_t VIEW_FAMILY_RENDER_RETURN_OFFSET = 0x5B22F0u;
constexpr std::array<std::uint32_t, 4> CAPTURE_RENDER_RETURN_OFFSETS = {0x409D47u, 0x40A1ECu, 0x40AD31u, 0x40B6B6u};

// The drawing policy's material render proxy, the one its pass binds: the depth-only pass may hold the engine's
// default material there instead of the mesh element's.
constexpr std::size_t POLICY_MATERIAL_FIELD = 0x8u;
// The drawing policy's vertex factory, the mesh element's (+0x84) in every logged bracket.
constexpr std::size_t POLICY_VERTEX_FACTORY_FIELD = 0x4u;
// The sprite, beam, trail and lens flare vertex factory types, as image offsets: their shader parameters' Set uploads
// camera vectors and factory scalars, no mesh transform; the CPU builds their vertices.
constexpr std::array<std::uintptr_t, 8> PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS = {0x129AFB0u, 0x129AFE0u, 0x129B0F4u, 0x129B124u,
                                                                                     0x129B224u, 0x129B254u, 0x129B284u, 0x129B704u};

// Every call of FMeshDrawingPolicy::DrawMesh in the exe, by return address, with the pass of the engine function it
// returns to: the static draw lists' element draws call it through the drawing policies' shared vtable (call edx), the
// dynamic meshes' functions directly.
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
// Their table slots, as offsets from the exe's base: the scene table 0x136C290's slot +0xB4, which the release command
// calls, and the GPU-skin mesh object's 0x131AC5C.
constexpr std::uint32_t SCENE_DELETE_SLOT_OFFSET = 0xF6C344u;
constexpr std::uint32_t MESH_OBJECT_DELETE_SLOT_OFFSET = 0xF1AC5Cu;

// The world-space camera of a view: row-vector view matrix with an orthonormal rotation, so -t * transpose(R).
// The engine RHI's constant buffer outside those arrays (+0x4C), which its call 0xB7CA10 fills whole from the global at
// this offset from the exe's base (0x168B870, written only by 0x996520, its one caller, before that call) and binds at
// VS, DS and PS slot 10. The engine writes this many bytes of the global.
constexpr std::size_t RHI_SLOT_10_BUFFER = 0x4Cu;
constexpr std::uint32_t SLOT_10_CONSTANTS_OFFSET = 0x128B870u;
constexpr UINT SLOT_10_CONSTANTS_BYTES = 1072u;
// The global the fill tests first: with any value but 4 it returns without writing the slot 10 global, which then keeps
// the last fill's values.
constexpr std::uintptr_t SLOT_10_FILL_GATE_OFFSET = 0x12571B4u;
constexpr std::uint32_t SLOT_10_FILL_GATE_VALUE = 4u;
// DPG begin's ambient occlusion gate (0x9B1B38): with the slot 10 fill gate's global at 4, the global at this offset
// nonzero, group 1, one view and AMBIENT_OCCLUSION_VETO_PATTERN's function false, it sets the renderer's +0xDC; the
// base pass then calls the RHI's HBAO compute (+0x214) and apply (+0x218) when view 0's +0x708 float is nonzero, and
// passes that float to the apply.
constexpr std::size_t VIEW_HBAO_TEST_FIELD = 0x708u;
#ifndef NDEBUG
constexpr std::uintptr_t HBAO_GATE_GLOBAL_OFFSET = 0x116C6C4u;
constexpr std::size_t RENDERER_HBAO_FLAG_FIELD = 0xDCu;
#endif
// The return address of SetViewParameters' only caller, the one-argument RHI wrapper, which leaves its caller's
// return address 0x18 bytes above.
constexpr std::uint32_t SET_VIEW_PARAMETERS_WRAPPER_RETURN_OFFSET = 0x783FA6u;
// The call in the engine's tile draw (0x601100), from two callers: the MaterialEffect path copies the identity over the
// view-projection (+0x1C0) for its full-screen triangle and restores it after; the other keeps the view's matrices.
constexpr std::uint32_t MATERIAL_EFFECT_SET_VIEW_RETURN_OFFSET = 0x201282u;
// The view's FSceneViewState (0: a view without one), the engine's per-player object across frames.
constexpr std::size_t VIEW_STATE_FIELD = 0x4u;
// The return addresses of the player Render's ResolveSceneColor call (0x9A1E3B) and group-6 runner call (0x9A1E45), and
// of RenderDPGEnd's World MaterialEffects runner call (0x9AD693), as offsets from the exe's base.
constexpr std::uint32_t RESOLVE_SCENE_COLOR_RETURN_OFFSET = 0x5A1E40u;
constexpr std::uint32_t GROUP6_RUNNER_RETURN_OFFSET = 0x5A1E4Au;
constexpr std::uint32_t WORLD_EFFECTS_RUNNER_RETURN_OFFSET = 0x5AD698u;

// CalcSceneView's call from the client's player loop: only its views are the player's and get the jitter.
constexpr std::uint32_t PLAYER_VIEW_RETURN_OFFSET = 0x3CCFB0u;
// CalcSceneView's FSceneView constructor call, which hands it the projection local as its 15th argument.
constexpr std::uint32_t SCENE_VIEW_CONSTRUCTOR_RETURN_OFFSET = 0x3CAD40u;
// The FSceneRenderer constructor's call that builds FViewInfo i from family view i.
constexpr std::uint32_t VIEW_INFO_CONSTRUCTOR_RETURN_OFFSET = 0x5B0A6Fu;
// InitViews' calls: from FSceneRenderer::Render, and from another renderer function.
constexpr std::uint32_t RENDER_INIT_VIEWS_RETURN_OFFSET = 0x5B1EAAu;
constexpr std::uint32_t OTHER_INIT_VIEWS_RETURN_OFFSET = 0x5AFE5Au;

constexpr UINT UPSCALING_SHADER_RESOURCES = 9u;
constexpr std::uint32_t MATERIAL_PIXEL_SET_SHADER_OFFSET = 0x507660u;
constexpr std::uint32_t MATERIAL_PIXEL_SET_SHADER_RETURN_OFFSET = 0x508CC5u;
constexpr std::size_t MATERIAL_PIXEL_SET_CALLERS = 21u;

// The RHI's vtable +0x168, which holds its pixel shader texture bind.
constexpr std::uint32_t RHI_SET_PIXEL_TEXTURE_SLOT_OFFSET = 0xFBD1F0u;
// The bind's calls for the material's 2D textures (in SetShader) and cube textures (in Set), by return address, and the
// bytes before each: the RHI's vtable +0x168 loaded and called.
constexpr std::array<std::uint32_t, 2> MATERIAL_TEXTURE_BIND_RETURN_OFFSETS = {0x507A4Cu, 0x508E7Au};
constexpr std::array<std::uint8_t, 12> MATERIAL_2D_TEXTURE_BIND_CALL = {0x8B, 0x83, 0x68, 0x01, 0x00, 0x00, 0x56, 0x57, 0x52, 0x55, 0xFF, 0xD0};
constexpr std::array<std::uint8_t, 9> MATERIAL_CUBE_TEXTURE_BIND_CALL = {0x8B, 0x93, 0x68, 0x01, 0x00, 0x00, 0x57, 0xFF, 0xD2};

// The RHI hands out its declarations, vertex shaders and bound shader states as the object's address plus this.
constexpr std::size_t RHI_RESOURCE_HANDLE_OFFSET = 0x8u;
// RHICreateVertexDeclaration's input: up to 16 elements of 16 bytes, their count after them. The declaration's
// constructor reads an element's stream, offset, type, usage and usage index bytes and whether its dword at +8 is set.
constexpr std::size_t MAX_VERTEX_ELEMENTS = 16u;
constexpr std::size_t VERTEX_ELEMENT_SIZE = 0x10u;
constexpr std::size_t VERTEX_ELEMENT_READ_BYTES = 5u;
constexpr std::size_t VERTEX_ELEMENT_INSTANCED_FIELD = 0x8u;
constexpr std::size_t VERTEX_ELEMENT_COUNT_FIELD = MAX_VERTEX_ELEMENTS * VERTEX_ELEMENT_SIZE;
// GDynamicRHI's table: the reference count functions of bound shader states and vertex declarations (thiscall, the
// handle on the stack). The release runs the object's deleting destructor at zero.
constexpr std::size_t RHI_ADD_SHADER_STATE_REFERENCE_SLOT = 0x300u;
constexpr std::size_t RHI_ADD_VERTEX_DECLARATION_REFERENCE_SLOT = 0x318u;
constexpr std::size_t RHI_RELEASE_SHADER_STATE_SLOT = 0x360u;
constexpr std::size_t RHI_RELEASE_VERTEX_DECLARATION_SLOT = 0x378u;

// Engine object fields the draws, hooks and resolves read.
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
// ViewMatrix x ProjectionMatrix, the matrix FSceneView::Project and so Canvas.Project multiply by.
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
// A view's family (+0x0).
constexpr std::size_t VIEW_FAMILY_FIELD = 0x0u;
// InitViews sets bits 0x30 of the view's +0x1608 on three globals, a renderer flag bit or a family show flag bit, and,
// with a view state, bits 0x90 when: the family's time is behind the state's copy from the previous InitViews by more
// than one limit, or that copy is below the other; the view's +0x6A0 bit 0x80 is set; the family's time is past the copy
// by GEngine's PrimitiveProbablyVisibleTime; or the camera turned or moved past GEngine's thresholds since the state's
// copies of the view matrix and origin. Only the last two tests are skipped when bit 0x80 is set. InitViews then
// overwrites the matrix and origin copies with the view's +0x60 and +0x3E0.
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
// A LocalPlayer's controller, the controller's camera, and the camera's ViewTarget.Target.
constexpr std::size_t LOCAL_PLAYER_CONTROLLER_FIELD = 0x30u;
constexpr std::size_t CONTROLLER_CAMERA_FIELD = 0x358u;
constexpr std::size_t CAMERA_VIEW_TARGET_FIELD = 0x3E8u;

}  // namespace batmanac::upscaling
