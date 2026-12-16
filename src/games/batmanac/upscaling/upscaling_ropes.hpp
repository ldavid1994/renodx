/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_materials.hpp"

namespace batmanac::upscaling {

// The rope proxy draw call running on this thread: its proxy (0 outside one), the build it draws, whether it started
// with the cached-draw flag clear (a rebuild), and whether it draws the player's view of a player render.
struct RopeDrawCall {
  std::uintptr_t proxy = 0u;
  std::uint64_t build = 0u;
  bool rebuild = false;
  bool player_view = false;
};
static thread_local RopeDrawCall rope_draw_call;

// The rope fills, URRopeComponent and URSimpleRopeComponent UpdateRenderThread, on the game thread. __thiscall on the
// component, ret.
using RopeFillFunction = std::uintptr_t(__thiscall*)(void*);
static RopeFillFunction leaf_tree_fill_trampoline = nullptr;
static RopeFillFunction node_array_fill_trampoline = nullptr;
// RopeRenderData's constructor(point count), __thiscall, ret 4. Returns the render data.
using ConstructRopeRenderDataFunction = void*(__thiscall*)(void*, std::int32_t);
static ConstructRopeRenderDataFunction construct_rope_render_data_trampoline = nullptr;
// RRopePhysics CheckEnd1Attachment and CheckEnd2Attachment, __thiscall on the physics, ret. They return non-zero when
// the end follows its attach component.
using CheckEndAttachmentFunction = std::uint32_t(__thiscall*)(void*);
static std::array<CheckEndAttachmentFunction, 2> check_end_attachment_trampolines = {};
// The RRope2 render updater's render point refresh(delta time), __thiscall, ret 4. Returns non-zero when it refreshed
// the points.
using RefreshRenderPointsFunction = std::uint32_t(__thiscall*)(void*, float);
static RefreshRenderPointsFunction refresh_render_points_trampoline = nullptr;
// The RRope2 render updater's Update(delta time), __thiscall, ret 4. Runs the refresh, then CreateRenderData when the
// refresh ran and the component has a scene proxy.
using UpdateRenderUpdaterFunction = std::uint32_t(__thiscall*)(void*, float);
static UpdateRenderUpdaterFunction update_render_updater_trampoline = nullptr;
// The RRope2 render updater's CreateRenderData, __thiscall, ret. Returns render data built from its render points, or
// null when there are none.
using CreateRopeRenderDataFunction = void*(__thiscall*)(void*);
static CreateRopeRenderDataFunction create_rope_render_data_trampoline = nullptr;
// CalculateRenderPoints(render points) of RRope2's simple, sphere and capsule chains and base physics. __thiscall on
// the physics, ret 4.
using CalculateRenderPointsFunction = std::uintptr_t(__thiscall*)(void*, void*);
static std::array<CalculateRenderPointsFunction, 4> calculate_render_points_trampolines = {};
// Finalise of RRope2's base physics, which releases its end anchors. __thiscall, ret.
using FinaliseBasePhysicsFunction = std::uintptr_t(__thiscall*)(void*);
static FinaliseBasePhysicsFunction finalise_base_physics_trampoline = nullptr;
// The render updater's end connections, __thiscall, ret. The render point array's Add(point), ret 4, and Insert(point,
// index), ret 8, are __thiscall on the array and return the index.
using AddEndConnectionsFunction = void(__thiscall*)(void*);
static AddEndConnectionsFunction add_end_connections_trampoline = nullptr;
using AddRenderPointFunction = std::uintptr_t(__thiscall*)(void*, const void*);
static AddRenderPointFunction add_render_point_trampoline = nullptr;
using InsertRenderPointFunction = std::uintptr_t(__thiscall*)(void*, const void*, std::int32_t);
static InsertRenderPointFunction insert_render_point_trampoline = nullptr;
// AddSpooledEffect(render data, stretch ratio, strength, previous size), __thiscall on a SpooledEffect, ret 10h.
// Returns the render data that the fill uses.
// Its GetPosition(out, position, rotation, s, w), __thiscall (this unused), ret 14h. Returns out.
using AddSpooledEffectFunction = void*(__thiscall*)(void*, void*, float, float, std::int32_t*);
static AddSpooledEffectFunction add_spooled_effect_trampoline = nullptr;
using SpoolGetPositionFunction = float*(__thiscall*)(void*, float*, const float*, const float*, float, float);
static SpoolGetPositionFunction spool_get_position_trampoline = nullptr;
// Functions that free rope objects, all __thiscall.
// - The leaf and node deleting destructors(flags) and the node array's RemoveSectionAtIndex(index), ret 4.
// - The simple chain node's unlink (on the node), ret. Both functions that free a node call it first
//   (RemoveControlPointNode and the chain's teardown).
// - The sphere chain's RemoveNode(node), ret 4.
// - The capsule chain's RemoveCapsule(at end 2, update), ret 8.
using RopeDeleteFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t);
static std::array<RopeDeleteFunction, 2> rope_section_delete_trampolines = {};
using RemoveSectionFunction = std::uintptr_t(__thiscall*)(void*, std::int32_t);
static RemoveSectionFunction remove_section_trampoline = nullptr;
using UnlinkChainNodeFunction = std::uintptr_t(__thiscall*)(void*);
static UnlinkChainNodeFunction unlink_chain_node_trampoline = nullptr;
using RemoveSphereNodeFunction = std::uintptr_t(__thiscall*)(void*, void*);
static RemoveSphereNodeFunction remove_sphere_node_trampoline = nullptr;
using RemoveCapsuleFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t, std::uint32_t);
static RemoveCapsuleFunction remove_capsule_trampoline = nullptr;
// RRopePhysics ReverseRopeTree (ret), JoinRope(other physics) (ret 4) and SplitRope(other physics, length, out) (ret
// 0Ch), __thiscall on the physics.
using ReverseRopeTreeFunction = std::uintptr_t(__thiscall*)(void*);
static ReverseRopeTreeFunction reverse_rope_tree_trampoline = nullptr;
using JoinRopeFunction = std::uintptr_t(__thiscall*)(void*, void*);
static JoinRopeFunction join_rope_trampoline = nullptr;
using SplitRopeFunction = std::uintptr_t(__thiscall*)(void*, void*, float, void*);
static SplitRopeFunction split_rope_trampoline = nullptr;
// AddTransformRope and AddTransformChain(rotation, position, V, wire flag), __thiscall on the rope renderer, ret 10h.
using RopeAddTransformFunction = std::uintptr_t(__thiscall*)(void*, const float*, const float*, std::uint32_t, std::uint32_t);
static std::array<RopeAddTransformFunction, 2> rope_add_transform_trampolines = {};
// UE3 SlerpQuat(out, a, b, t), __cdecl, and the FQuatRotationTranslationMatrix constructor(rotation, position),
// __thiscall on the matrix, ret 8.
using SlerpQuatFunction = float*(__cdecl*)(float*, const float*, const float*, float);
static SlerpQuatFunction slerp_quat = nullptr;
using QuatRotationTranslationMatrixFunction = float*(__thiscall*)(float*, const float*, const float*);
static QuatRotationTranslationMatrixFunction quat_rotation_translation_matrix = nullptr;

// The leaf tree or node array fill running on this thread: its record, the render data carried by its command (0 for
// none), and whether each leaf tree end passed its attachment check.
struct OpenRopeFill {
  RopeFill fill;
  std::uintptr_t render_data = 0u;
  std::array<bool, 2> attached = {};
};
static thread_local std::optional<OpenRopeFill> open_rope_fill;

using RenderPoint = std::array<std::byte, RENDER_POINT_BYTES>;

// The RRope2 render point refresh on this thread. It stays open until Update's CreateRenderData copies its points or
// Update returns.
// - Its render updater and record, and whether a hooked calculation wrote its points.
// - The end points at the start of the end connections, which ends the connections appended, and end 1's appended
//   point.
// - The end points before the render offsets are applied.
struct OpenRenderPointRefresh {
  std::uintptr_t updater = 0u;
  RopeFill fill;
  bool calculated = false;
  std::array<RenderPoint, 2> entry_ends = {};
  std::array<bool, 2> appended = {};
  RenderPoint end_1_appended = {};
  std::array<RenderPoint, 2> connected_ends = {};
};
static thread_local std::optional<OpenRenderPointRefresh> open_render_point_refresh;

// The spooled effect running on this thread inside a node array fill. Stores its output render data (0 until
// constructed) and each GetPosition call for a sub-point: the output index it writes, its segment, and the bits of the
// segment step and its t.
struct SpooledSubPoint {
  std::uint32_t output_index = 0u;
  std::int32_t segment = 0;
  std::uint32_t step_bits = 0u;
  std::uint32_t t_bits = 0u;
};
struct OpenSpool {
  std::uintptr_t output = 0u;
  std::vector<SpooledSubPoint> sub_points;
};
static thread_local std::optional<OpenSpool> open_spool;

// Returns the render points of a render updater.
static std::span<const std::byte> UpdaterRenderPoints(const void* updater) {
  const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(updater, RENDER_UPDATER_POINTS_FIELD + ENGINE_ARRAY_COUNT_FIELD), 0));
  return {EngineField<const std::byte*>(updater, RENDER_UPDATER_POINTS_FIELD), count * RENDER_POINT_BYTES};
}

// Returns whether a render point matches the position and rotation of a saved point.
static bool SameRenderPoint(std::span<const std::byte> point, const RenderPoint& kept) {
  return std::ranges::equal(point.first(RENDER_POINT_POSITION_BYTES), std::span(kept).first(RENDER_POINT_POSITION_BYTES))
         && std::ranges::equal(point.subspan(RENDER_POINT_ROTATION_FIELD), std::span(kept).subspan(RENDER_POINT_ROTATION_FIELD));
}

// Stores a fill's record under the render data it built, replacing any record of earlier render data at the same
// address. Adds a leaf tree component's latest restructure. Without a record, rebuilding from the render data finds
// none and its draws keep the mask.
static void KeepRopeFill(std::uintptr_t render_data, std::uintptr_t leaf_tree_component, RopeFill* fill) {
  const std::unique_lock lock(rope_fills.mutex);
  fill->serial = ++rope_fills.serial;
  fill->render = rope_fills.player_render;
  fill->leaf_tree_component = leaf_tree_component;
  if (const auto restructured = rope_fills.restructured.find(leaf_tree_component); leaf_tree_component != 0u && restructured != rope_fills.restructured.end()) {
    const auto& [component, restructure_serial] = *restructured;
    fill->restructure = restructure_serial;
  }
  rope_fills.fills.insert_or_assign(render_data, std::move(*fill));
}

// Erases the fill's record when its render data is destroyed, so later render data at the same address never reads it.
static void ForgetRopeFill(std::uintptr_t render_data) {
  const std::unique_lock lock(rope_fills.mutex);
  rope_fills.fills.erase(render_data);
}

// Execute of the rope update commands (RRope and RSimpleRope, then RRope2), __thiscall on the command, ret. Returns the
// command's size. Runs on the render thread, or inline on the game thread when there is no render thread. Each frees
// the proxy's render data before storing the command's.
static std::array<RenderCommandExecuteFunction, 2> replace_rope_render_data_trampolines = {};

template <std::size_t INDEX>
static std::uintptr_t __fastcall OnReplaceRopeRenderData(void* command, void*) {
  const auto* proxy = EngineField<const void*>(command, ROPE_COMMAND_PROXY_FIELD);
  ForgetRopeFill(EngineField<std::uintptr_t>(proxy, ROPE_PROXY_RENDER_DATA_FIELD));
  return replace_rope_render_data_trampolines[INDEX](command);
}

// The rope proxy's destructor body, __thiscall on the proxy. The remove body runs it on the render thread, and it frees
// the proxy's render data.
static DestroyObjectFunction destroy_rope_proxy_trampoline = nullptr;

static void __fastcall OnDestroyRopeProxy(void* proxy, void*) {
  ForgetRopeFill(EngineField<std::uintptr_t>(proxy, ROPE_PROXY_RENDER_DATA_FIELD));
  destroy_rope_proxy_trampoline(proxy);
}

// Returns whether a rope fill's component had no scene info or proxy, in which case the fill frees its render data.
static bool FillFreesRenderData(const void* component) {
  const auto* scene_info = EngineField<const void*>(component, COMPONENT_SCENE_INFO_FIELD);
  return scene_info == nullptr || EngineField<const void*>(scene_info, SCENE_INFO_PROXY_FIELD) == nullptr;
}

// Records that a leaf, node or capsule was freed. A later object at the same address is not the one that an existing
// build's key refers to.
static void NoteRopeFree(const void* object) {
  const std::unique_lock lock(rope_fills.mutex);
  rope_fills.freed.insert_or_assign(reinterpret_cast<std::uintptr_t>(object), ++rope_fills.serial);
}

// Records that a leaf tree was reversed, joined or split. Later fills of its component store this restructure, and do
// not pair with fills made before it.
static void NoteRopeRestructure(const void* physics) {
  const auto component = EngineField<std::uintptr_t>(physics, ROPE_PHYSICS_COMPONENT_FIELD);
  const std::unique_lock lock(rope_fills.mutex);
  rope_fills.restructured.insert_or_assign(component, ++rope_fills.serial);
}

// Records the leaf tree fill's point keys.
// - Point 0 is the first leaf's end 1, or the end attached to end 1's attach component when its attachment check
//   passes.
// - Point k is leaf k's end 1.
// - The last point is the last leaf's end 2, or the end attached to end 2's attach component.
// The fill reads the leaves in list order without changing them, and only from a leaf tree.
static std::uintptr_t __fastcall OnLeafTreeFill(void* component, void*) {
  const auto* physics = EngineField<const std::byte*>(component, ROPE_COMPONENT_PHYSICS_FIELD);
  if (physics == nullptr || EngineField<std::uint32_t>(physics, ROPE_PHYSICS_TYPE_FIELD) != LEAF_TREE_PHYSICS) return leaf_tree_fill_trampoline(component);
  OpenRopeFill open = {.fill = {.rope_class = RopeClass::LEAF_TREE}};
  const auto* root = EngineField<const std::byte*>(physics, LEAF_TREE_ROOT_FIELD);
  const std::byte* leaf = nullptr;
  if (root != nullptr && EngineField<std::uint32_t>(root, ROPE_SECTION_TYPE_FIELD) == NODE_SECTION) {
    leaf = EngineField<const std::byte*>(root, ROPE_NODE_FIRST_LEAF_FIELD);
  } else if (root != nullptr && EngineField<std::uint32_t>(root, ROPE_SECTION_TYPE_FIELD) == LEAF_SECTION) {
    leaf = root;
  }
  RunAtBoundary("out of memory in the rope fill hooks", [&]() {
    for (; leaf != nullptr; leaf = EngineField<const std::byte*>(leaf, ROPE_LEAF_NEXT_FIELD)) {
      open.fill.keys.push_back({.object = reinterpret_cast<std::uintptr_t>(leaf), .point = RopePointKey::Point::LEAF_END_1});
    }
    if (!open.fill.keys.empty()) {
      open.fill.keys.push_back({.object = open.fill.keys.back().object, .point = RopePointKey::Point::LEAF_END_2});
    }
  });
  open_rope_fill = std::move(open);
  const std::uintptr_t result = leaf_tree_fill_trampoline(component);
  OpenRopeFill filled = std::move(*open_rope_fill);
  open_rope_fill.reset();
  RunAtBoundary("out of memory in the rope fill hooks", [&]() {
    if (filled.render_data == 0u) return;
    // The fill freed the render data it built, so erase the record.
    if (FillFreesRenderData(component)) {
      ForgetRopeFill(filled.render_data);
      return;
    }
    if (!filled.fill.keys.empty()) {
      for (std::size_t end = 0u; end < 2u; ++end) {
        if (!filled.attached[end]) continue;
        RopePointKey& end_key = (end == 0u ? filled.fill.keys.front() : filled.fill.keys.back());
        end_key = {.object = EngineField<std::uintptr_t>(component, ROPE_COMPONENT_ATTACH_COMPONENT_FIELDS[end]),
                   .point = (end == 0u ? RopePointKey::Point::ATTACHED_END_1 : RopePointKey::Point::ATTACHED_END_2)};
      }
    }
    KeepRopeFill(filled.render_data, reinterpret_cast<std::uintptr_t>(component), &filled.fill);
  });
  return result;
}

// Records the node array fill's point keys. Render point j is node j, with the end attached to end 1's attach component
// inserted first when end 1 is attached, and the one for end 2 appended when end 2 is attached.
// The fill reads the nodes without changing them, and only from a node array. It may replace its render data with a
// spooled version, whose points are not mapped here.
static std::uintptr_t __fastcall OnNodeArrayFill(void* component, void*) {
  const auto* physics = EngineField<const std::byte*>(component, ROPE_COMPONENT_PHYSICS_FIELD);
  if (physics == nullptr || EngineField<std::uint32_t>(physics, ROPE_PHYSICS_TYPE_FIELD) != NODE_ARRAY_PHYSICS) return node_array_fill_trampoline(component);
  OpenRopeFill open = {.fill = {.rope_class = RopeClass::NODE_ARRAY}};
  const auto attach_flags = EngineField<std::uint32_t>(component, ROPE_COMPONENT_ATTACH_FLAGS_FIELD);
  const auto* nodes = EngineField<const std::uintptr_t*>(physics, NODE_ARRAY_NODES_FIELD);
  const auto node_count = EngineField<std::int32_t>(physics, NODE_ARRAY_NODES_FIELD + ENGINE_ARRAY_COUNT_FIELD);
  RunAtBoundary("out of memory in the rope fill hooks", [&]() {
    if ((attach_flags & ROPE_END_ATTACHED_FLAGS[0]) != 0u) {
      open.fill.keys.push_back({.object = EngineField<std::uintptr_t>(component, ROPE_COMPONENT_ATTACH_COMPONENT_FIELDS[0]), .point = RopePointKey::Point::ATTACHED_END_1});
    }
    for (std::int32_t node = 0; node < node_count; ++node) {
      open.fill.keys.push_back({.object = nodes[node], .point = RopePointKey::Point::NODE});
    }
    if ((attach_flags & ROPE_END_ATTACHED_FLAGS[1]) != 0u) {
      open.fill.keys.push_back({.object = EngineField<std::uintptr_t>(component, ROPE_COMPONENT_ATTACH_COMPONENT_FIELDS[1]), .point = RopePointKey::Point::ATTACHED_END_2});
    }
  });
  open_rope_fill = std::move(open);
  const std::uintptr_t result = node_array_fill_trampoline(component);
  OpenRopeFill filled = std::move(*open_rope_fill);
  open_rope_fill.reset();
  RunAtBoundary("out of memory in the rope fill hooks", [&]() {
    if (filled.render_data == 0u) return;
    // The fill freed the render data it built, so erase the record.
    if (FillFreesRenderData(component)) {
      ForgetRopeFill(filled.render_data);
      return;
    }
    KeepRopeFill(filled.render_data, 0u, &filled.fill);
  });
  return result;
}

// Captures the render data that a fill builds, from its constructor call. If the node array fill replaces it with a
// spooled version, its command carries the replacement.
static void* __fastcall OnConstructRopeRenderData(void* render_data, void*, std::int32_t points) {
  void* const constructed = construct_rope_render_data_trampoline(render_data, points);
  if (!open_rope_fill.has_value()) return constructed;
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  if (return_offset == LEAF_TREE_RENDER_DATA_RETURN_OFFSET || return_offset == NODE_ARRAY_RENDER_DATA_RETURN_OFFSET) {
    open_rope_fill->render_data = reinterpret_cast<std::uintptr_t>(constructed);
  } else if (return_offset == SPOOLED_RENDER_DATA_RETURN_OFFSET) {
    assert(open_spool.has_value() && "the spooled render data is constructed inside AddSpooledEffect");
    open_rope_fill->render_data = reinterpret_cast<std::uintptr_t>(constructed);
    open_spool->output = reinterpret_cast<std::uintptr_t>(constructed);
  }
  return constructed;
}

// The leaf tree fill's end attachment checks.
template <std::size_t END>
static std::uint32_t __fastcall OnCheckEndAttachment(void* physics, void*) {
  const std::uint32_t attached = check_end_attachment_trampolines[END](physics);
  if (open_rope_fill.has_value() && reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image == END_ATTACHMENT_CHECK_RETURN_OFFSETS[END]) {
    open_rope_fill->attached[END] = attached != 0u;
  }
  return attached;
}

// The RRope2 render updater's refresh. The physics updater's calculation, the end connections and the render offsets
// write the render points. The capacity shrink afterwards does not change them.
// The render offsets' copies take the key of the point they copy (the append and insert hooks). An end point was moved
// by its offset if its bytes differ from before the offsets.
static std::uint32_t __fastcall OnRefreshRenderPoints(void* updater, void*, float delta_time) {
  open_render_point_refresh = OpenRenderPointRefresh{.updater = reinterpret_cast<std::uintptr_t>(updater)};
  const std::uint32_t refreshed = refresh_render_points_trampoline(updater, delta_time);
  if (refreshed == 0u) {
    open_render_point_refresh.reset();
    return refreshed;
  }
  OpenRenderPointRefresh& refresh = *open_render_point_refresh;
  if (refresh.fill.miss.has_value()) return refreshed;
  const std::span<const std::byte> points = UpdaterRenderPoints(updater);
  if (refresh.fill.keys.size() != points.size() / RENDER_POINT_BYTES) {
    refresh.fill.keys.clear();
    refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
    return refreshed;
  }
  if (!points.empty()) {
    refresh.fill.keys.front().offset_moved = !SameRenderPoint(points.first(RENDER_POINT_BYTES), refresh.connected_ends[0]);
    refresh.fill.keys.back().offset_moved = refresh.fill.keys.back().offset_moved || !SameRenderPoint(points.last(RENDER_POINT_BYTES), refresh.connected_ends[1]);
  }
  return refreshed;
}

// The RRope2 render updater's Update. Close a refresh whose render points were not copied by CreateRenderData (no scene
// proxy).
static std::uint32_t __fastcall OnUpdateRenderUpdater(void* updater, void*, float delta_time) {
  const std::uint32_t refreshed = update_render_updater_trampoline(updater, delta_time);
  open_render_point_refresh.reset();
  return refreshed;
}

// CalculateRenderPoints of RRope2's physics updaters inside a refresh. The simple and sphere chains write one render
// point per node in list order. The base physics writes its two end anchors or nothing. The capsule chain's points are
// not mapped.
template <std::size_t CHAIN>
static std::uintptr_t __fastcall OnCalculateRenderPoints(void* physics, void*, void* render_points) {
  const std::uintptr_t result = calculate_render_points_trampolines[CHAIN](physics, render_points);
  if (!open_render_point_refresh.has_value() || reinterpret_cast<std::uintptr_t>(render_points) != open_render_point_refresh->updater + RENDER_UPDATER_POINTS_FIELD) {
    return result;
  }
  constexpr std::array<RopeClass, 4> CHAIN_CLASSES = {RopeClass::SIMPLE_CHAIN, RopeClass::SPHERE_CHAIN, RopeClass::CAPSULE_CHAIN, RopeClass::BASE_ANCHORS};
  OpenRenderPointRefresh& refresh = *open_render_point_refresh;
  refresh.fill.rope_class = CHAIN_CLASSES[CHAIN];
  refresh.calculated = true;
  if constexpr (CHAIN == 2u) {
    refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
    return result;
  }
  RunAtBoundary("out of memory in the rope refresh hooks", [&]() {
    if constexpr (CHAIN == 3u) {
      if (EngineField<std::int32_t>(render_points, ENGINE_ARRAY_COUNT_FIELD) == 2) {
        refresh.fill.keys = {{.object = reinterpret_cast<std::uintptr_t>(physics), .point = RopePointKey::Point::ANCHOR_1},
                             {.object = reinterpret_cast<std::uintptr_t>(physics), .point = RopePointKey::Point::ANCHOR_2}};
      }
    } else {
      for (const auto* node = EngineField<const std::byte*>(physics, CHAIN_FIRST_NODE_FIELDS[CHAIN]); node != nullptr;
           node = EngineField<const std::byte*>(node, CHAIN_NEXT_NODE_FIELDS[CHAIN])) {
        refresh.fill.keys.push_back({.object = reinterpret_cast<std::uintptr_t>(node), .point = RopePointKey::Point::NODE});
      }
    }
  });
  return result;
}

// The base physics' Finalise releases its end anchors, so their keys become invalid.
static std::uintptr_t __fastcall OnFinaliseBasePhysics(void* physics, void*) {
  RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(physics); });
  return finalise_base_physics_trampoline(physics);
}

// The end connections inside a refresh. If no hooked calculation ran, the points are the previous refresh's (no physics
// updater), come from an unhooked calculation (points already exist), or come from the connections alone.
// Each append adds its connection's key (the append hook). An end point was overwritten by its connection if its bytes
// at the exit differ from its bytes after the appends. A single point is both ends.
static void __fastcall OnAddEndConnections(void* updater, void*) {
  if (!open_render_point_refresh.has_value() || open_render_point_refresh->updater != reinterpret_cast<std::uintptr_t>(updater)) {
    add_end_connections_trampoline(updater);
    return;
  }
  OpenRenderPointRefresh& refresh = *open_render_point_refresh;
  const std::span<const std::byte> entry_points = UpdaterRenderPoints(updater);
  const std::size_t entry_count = entry_points.size() / RENDER_POINT_BYTES;
  if (!refresh.calculated) {
    const auto* component = EngineField<const std::byte*>(updater, RENDER_UPDATER_COMPONENT_FIELD);
    if (EngineField<std::uintptr_t>(component, ROPE2_COMPONENT_PHYSICS_UPDATER_FIELD) == 0u) {
      refresh.fill.rope_class = RopeClass::CARRIED_POINTS;
      refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
    } else if (entry_count != 0u) {
      refresh.fill.rope_class = RopeClass::UNHOOKED_CALCULATION;
      refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
    } else {
      refresh.fill.rope_class = RopeClass::CONNECTIONS_ONLY;
    }
  }
  if (refresh.fill.keys.size() != entry_count || entry_count == 1u) {
    refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
  }
  if (!refresh.fill.miss.has_value() && entry_count != 0u) {
    std::ranges::copy(entry_points.first(RENDER_POINT_BYTES), refresh.entry_ends[0].begin());
    std::ranges::copy(entry_points.last(RENDER_POINT_BYTES), refresh.entry_ends[1].begin());
  }
  add_end_connections_trampoline(updater);
  if (refresh.fill.miss.has_value()) return;
  const std::span<const std::byte> points = UpdaterRenderPoints(updater);
  if (refresh.fill.keys.size() != points.size() / RENDER_POINT_BYTES || points.size() == RENDER_POINT_BYTES) {
    refresh.fill.keys.clear();
    refresh.fill.miss = RopeRebuildMiss::UNMAPPED;
    return;
  }
  if (entry_count != 0u) {
    const auto connection_key = [&](RopePointKey::Point point) { return RopePointKey{.object = refresh.updater, .point = point}; };
    if (!refresh.appended[0] && !SameRenderPoint(points.first(RENDER_POINT_BYTES), refresh.entry_ends[0])) {
      refresh.fill.keys.front() = connection_key(RopePointKey::Point::CONNECTION_OVERWRITTEN_1);
    }
    const RenderPoint& end_2_before = (refresh.appended[0] ? refresh.end_1_appended : refresh.entry_ends[1]);
    if (!refresh.appended[1] && !SameRenderPoint(points.last(RENDER_POINT_BYTES), end_2_before)) {
      refresh.fill.keys.back() = connection_key(RopePointKey::Point::CONNECTION_OVERWRITTEN_2);
    }
  }
  if (!points.empty()) {
    std::ranges::copy(points.first(RENDER_POINT_BYTES), refresh.connected_ends[0].begin());
    std::ranges::copy(points.last(RENDER_POINT_BYTES), refresh.connected_ends[1].begin());
  }
}

// A render point appended inside a refresh, identified by its return offset. It is an end connection's point (end 1 or
// 2), one of the two points of a rope from the connections alone, or the render offsets' copy of the last point, which
// keeps that point's key.
static std::uintptr_t __fastcall OnAddRenderPoint(void* render_points, void*, const void* point) {
  const std::uintptr_t index = add_render_point_trampoline(render_points, point);
  if (!open_render_point_refresh.has_value()) return index;
  OpenRenderPointRefresh& refresh = *open_render_point_refresh;
  if (refresh.fill.miss.has_value() || reinterpret_cast<std::uintptr_t>(render_points) != refresh.updater + RENDER_UPDATER_POINTS_FIELD) return index;
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  const auto connection_key = [&](RopePointKey::Point point_kind) { return RopePointKey{.object = refresh.updater, .point = point_kind}; };
  RunAtBoundary("out of memory in the rope refresh hooks", [&]() {
    if (return_offset == END_CONNECTION_APPEND_RETURN_OFFSETS[0]) {
      refresh.fill.keys.push_back(connection_key(RopePointKey::Point::CONNECTION_APPENDED_1));
      refresh.appended[0] = true;
      std::ranges::copy(UpdaterRenderPoints(reinterpret_cast<const void*>(refresh.updater)).last(RENDER_POINT_BYTES), refresh.end_1_appended.begin());
    } else if (return_offset == END_CONNECTION_APPEND_RETURN_OFFSETS[1]) {
      refresh.fill.keys.push_back(connection_key(RopePointKey::Point::CONNECTION_APPENDED_2));
      refresh.appended[1] = true;
    } else if (return_offset == CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS[0]) {
      refresh.fill.keys.push_back(connection_key(RopePointKey::Point::CONNECTION_ONLY_1));
    } else if (return_offset == CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS[1]) {
      refresh.fill.keys.push_back(connection_key(RopePointKey::Point::CONNECTION_ONLY_2));
    } else if (return_offset == END_2_OFFSET_COPY_RETURN_OFFSET) {
      assert(!refresh.fill.keys.empty() && "the render offsets copy an end point only when there are points");
      const RopePointKey copied = refresh.fill.keys.back();
      refresh.fill.keys.push_back(copied);
    }
  });
  return index;
}

// The render offsets' copy of point 0, inserted before it inside a refresh, keeps point 0's key.
static std::uintptr_t __fastcall OnInsertRenderPoint(void* render_points, void*, const void* point, std::int32_t index) {
  const std::uintptr_t inserted = insert_render_point_trampoline(render_points, point, index);
  if (!open_render_point_refresh.has_value()) return inserted;
  OpenRenderPointRefresh& refresh = *open_render_point_refresh;
  if (refresh.fill.miss.has_value() || reinterpret_cast<std::uintptr_t>(render_points) != refresh.updater + RENDER_UPDATER_POINTS_FIELD
      || reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image != END_1_OFFSET_COPY_RETURN_OFFSET) {
    return inserted;
  }
  assert(!refresh.fill.keys.empty() && "the render offsets copy an end point only when there are points");
  RunAtBoundary("out of memory in the rope refresh hooks", [&]() {
    const RopePointKey copied = refresh.fill.keys.front();
    refresh.fill.keys.insert(refresh.fill.keys.begin(), copied);
  });
  return inserted;
}

// AddSpooledEffect's GetPosition for a sub-point. The output point appended next is the sub-point of the loop's segment
// at its t.
static float* __fastcall OnSpoolGetPosition(void* spooled_effect, void*, float* out, const float* position, const float* rotation, float s, float w) {
  if (open_spool.has_value() && open_spool->output != 0u
      && reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image == SPOOLED_SUB_POINT_RETURN_OFFSET) {
    const auto* output = reinterpret_cast<const void*>(open_spool->output);
    // Read these directly in the detour, because the caller's locals are at fixed offsets above this stack frame.
    const SpooledSubPoint sub_point = {.output_index = static_cast<std::uint32_t>(EngineField<std::int32_t>(output, RENDER_DATA_POSITIONS_FIELD + ENGINE_ARRAY_COUNT_FIELD)),
                                       .segment = EngineField<std::int32_t>(_AddressOfReturnAddress(), SPOOL_LOCALS_STACK_OFFSET + SPOOL_SEGMENT_FIELD),
                                       .step_bits = EngineField<std::uint32_t>(_AddressOfReturnAddress(), SPOOL_LOCALS_STACK_OFFSET + SPOOL_STEP_FIELD),
                                       .t_bits = EngineField<std::uint32_t>(_AddressOfReturnAddress(), SPOOL_LOCALS_STACK_OFFSET + SPOOL_T_FIELD)};
    RunAtBoundary("out of memory in the rope fill hooks", [&]() { open_spool->sub_points.push_back(sub_point); });
  }
  return spool_get_position_trampoline(spooled_effect, out, position, rotation, s, w);
}

// AddSpooledEffect inside the node array fill. When it replaces the fill's render data, the output points are input
// point 0, then per segment i its sub-points (the GetPosition records) and input point i, up to the last input point. A
// single input point produces two copies, with the second one tagged.
// Output that does not match the records in that order keeps the mask.
static void* __fastcall OnAddSpooledEffect(void* spooled_effect, void*, void* render_data, float ratio, float strength, std::int32_t* previous_size) {
  // A spooled output replaces the input, which AddSpooledEffect frees.
  auto forget_freed_input = [&](const void* output) {
    if (output != render_data) {
      ForgetRopeFill(reinterpret_cast<std::uintptr_t>(render_data));
    }
  };
  if (!open_rope_fill.has_value()) {
    void* const output = add_spooled_effect_trampoline(spooled_effect, render_data, ratio, strength, previous_size);
    forget_freed_input(output);
    return output;
  }
  const auto input_count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(render_data, RENDER_DATA_POSITIONS_FIELD + ENGINE_ARRAY_COUNT_FIELD), 0));
  open_spool.emplace();
  void* const spooled = add_spooled_effect_trampoline(spooled_effect, render_data, ratio, strength, previous_size);
  const OpenSpool spool = std::move(*open_spool);
  open_spool.reset();
  forget_freed_input(spooled);
  RunAtBoundary("out of memory in the rope fill hooks", [&]() {
    RopeFill& fill = open_rope_fill->fill;
    if (spooled == render_data || fill.miss.has_value()) return;
    fill.rope_class = RopeClass::SPOOLED_NODE_ARRAY;
    const std::vector<RopePointKey> input_keys = std::exchange(fill.keys, {});
    bool named = input_count != 0u && input_keys.size() == input_count;
    if (named && input_count == 1u) {
      RopePointKey end_copy = input_keys.front();
      end_copy.spooled_end_copy = true;
      fill.keys = {input_keys.front(), end_copy};
    } else if (named) {
      fill.keys.push_back(input_keys.front());
      auto sub_point = spool.sub_points.begin();
      for (std::size_t segment = 1u; segment + 1u < input_count; ++segment) {
        for (; sub_point != spool.sub_points.end() && sub_point->segment == static_cast<std::int32_t>(segment); ++sub_point) {
          named = named && sub_point->output_index == fill.keys.size();
          RopePointKey key = input_keys[segment];
          key.segment_start_object = input_keys[segment - 1u].object;
          key.segment_start_point = input_keys[segment - 1u].point;
          key.step_bits = sub_point->step_bits;
          key.t_bits = sub_point->t_bits;
          fill.keys.push_back(key);
        }
        fill.keys.push_back(input_keys[segment]);
      }
      fill.keys.push_back(input_keys.back());
      named = named && sub_point == spool.sub_points.end();
    }
    if (!named || fill.keys.size() != static_cast<std::size_t>(std::max(EngineField<std::int32_t>(spooled, RENDER_DATA_POSITIONS_FIELD + ENGINE_ARRAY_COUNT_FIELD), 0))) {
      fill.keys.clear();
      fill.miss = RopeRebuildMiss::UNMAPPED;
    }
  });
  return spooled;
}

// The RRope2 render updater's CreateRenderData. Update's call after a refresh copies that refresh's render points.
// Other calls (the proxy's constructor) create render data without a record.
static void* __fastcall OnCreateRopeRenderData(void* updater, void*) {
  void* const render_data = create_rope_render_data_trampoline(updater);
  std::optional<OpenRenderPointRefresh> refresh = std::exchange(open_render_point_refresh, std::nullopt);
  if (render_data == nullptr) return render_data;
  if (refresh.has_value() && refresh->updater == reinterpret_cast<std::uintptr_t>(updater)
      && reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image == RENDER_UPDATER_RENDER_DATA_RETURN_OFFSET) {
    RunAtBoundary("out of memory in the rope refresh hooks", [&]() { KeepRopeFill(reinterpret_cast<std::uintptr_t>(render_data), 0u, &refresh->fill); });
  } else {
    const std::unique_lock lock(rope_fills.mutex);
    rope_fills.fills.erase(reinterpret_cast<std::uintptr_t>(render_data));
  }
  return render_data;
}

// The leaf and node deleting destructors, which free the section.
template <std::size_t SECTION>
static std::uintptr_t __fastcall OnDeleteRopeSection(void* section, void*, std::uint32_t flags) {
  RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(section); });
  return rope_section_delete_trampolines[SECTION](section, flags);
}

// The node array's RemoveSectionAtIndex frees the node at the index.
static std::uintptr_t __fastcall OnRemoveSection(void* physics, void*, std::int32_t index) {
  const auto* nodes = EngineField<const std::uintptr_t*>(physics, NODE_ARRAY_NODES_FIELD);
  if (index >= 0 && index < EngineField<std::int32_t>(physics, NODE_ARRAY_NODES_FIELD + ENGINE_ARRAY_COUNT_FIELD) && nodes[index] != 0u) {
    RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(reinterpret_cast<const void*>(nodes[index])); });
  }
  return remove_section_trampoline(physics, index);
}

// The simple chain node's unlink. Both of its callers then free the node.
static std::uintptr_t __fastcall OnUnlinkChainNode(void* node, void*) {
  RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(node); });
  return unlink_chain_node_trampoline(node);
}

// The sphere chain's RemoveNode frees the node passed to it.
static std::uintptr_t __fastcall OnRemoveSphereNode(void* physics, void*, void* node) {
  if (node != nullptr) {
    RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(node); });
  }
  return remove_sphere_node_trampoline(physics, node);
}

// The capsule chain's RemoveCapsule frees its first capsule, or its last one for end 2.
static std::uintptr_t __fastcall OnRemoveCapsule(void* physics, void*, std::uint32_t at_end_2, std::uint32_t update) {
  const auto* capsules = EngineField<const std::uintptr_t*>(physics, CAPSULE_CHAIN_CAPSULES_FIELD);
  if (const auto capsule_count = EngineField<std::int32_t>(physics, CAPSULE_CHAIN_CAPSULES_FIELD + ENGINE_ARRAY_COUNT_FIELD); capsule_count > 0) {
    RunAtBoundary("out of memory in the rope free hooks", [&]() { NoteRopeFree(reinterpret_cast<const void*>(capsules[(at_end_2 == 0u ? 0 : capsule_count - 1)])); });
  }
  return remove_capsule_trampoline(physics, at_end_2, update);
}

static std::uintptr_t __fastcall OnReverseRopeTree(void* physics, void*) {
  RunAtBoundary("out of memory in the rope restructure hooks", [&]() { NoteRopeRestructure(physics); });
  return reverse_rope_tree_trampoline(physics);
}

static std::uintptr_t __fastcall OnJoinRope(void* physics, void*, void* other) {
  RunAtBoundary("out of memory in the rope restructure hooks", [&]() {
    NoteRopeRestructure(physics);
    NoteRopeRestructure(other);
  });
  return join_rope_trampoline(physics, other);
}

static std::uintptr_t __fastcall OnSplitRope(void* physics, void*, void* other, float length, void* out) {
  RunAtBoundary("out of memory in the rope restructure hooks", [&]() {
    NoteRopeRestructure(physics);
    NoteRopeRestructure(other);
  });
  return split_rope_trampoline(physics, other, length, out);
}

// Records a ring built by the rope draw call running on this thread. DrawInternal's call site identifies it as the ring
// at point 0, an interpolated ring between points i - 1 and i, or the ring at point i. Counting the rings at points
// gives i.
template <std::size_t KIND>
static std::uintptr_t __fastcall OnRopeAddTransform(void* renderer, void*, const float* rotation, const float* position, std::uint32_t v, std::uint32_t wire) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  const std::array<std::uint32_t, 3>& sites = ADD_TRANSFORM_RETURN_OFFSETS[KIND];
  const auto* builder = EngineField<const std::byte*>(renderer, ROPE_RENDERER_BUILDER_FIELD);
  RopeRing ring = {.interpolated = return_offset == sites[1],
                   .rotation = EngineField<std::array<float, 4>>(rotation, 0u),
                   .position = EngineField<std::array<float, 3>>(position, 0u),
                   .first_vertex = static_cast<std::uint32_t>(EngineField<std::int32_t>(builder, MESH_BUILDER_VERTICES_FIELD + ENGINE_ARRAY_COUNT_FIELD))};
  if (ring.interpolated) {
    ring.t = EngineField<float>(_AddressOfReturnAddress(), INTERPOLATED_RING_T_STACK_OFFSET);
  }
  const std::uintptr_t result = rope_add_transform_trampolines[KIND](renderer, rotation, position, v, wire);
  if (rope_draw_call.proxy == 0u || !rope_draw_call.rebuild) return result;
  const auto builds = resolve_state.rope_builds.find(rope_draw_call.proxy);
  assert(builds != resolve_state.rope_builds.end() && "a rope draw call keeps its proxy's builds until it returns");
  auto& [proxy, rope_builds] = *builds;
  RopeBuild& build = rope_builds.kept[rope_draw_call.build & 1u];
  assert(build.build == rope_draw_call.build && "a rebuild keeps its build until the next rebuild");
  if (build.miss.has_value()) return result;
  ring.vertex_count = static_cast<std::uint32_t>(EngineField<std::int32_t>(builder, MESH_BUILDER_VERTICES_FIELD + ENGINE_ARRAY_COUNT_FIELD)) - ring.first_vertex;
  ring.point = build.point_rings;
  const bool first_ring = return_offset == sites[0] && build.rings.empty();
  const bool after_point_ring = (return_offset == sites[1] || return_offset == sites[2]) && build.point_rings != 0u;
  if (!first_ring && !after_point_ring) {
    build.miss = RopeRebuildMiss::OTHER;
    return result;
  }
  build.point_rings += (ring.interpolated ? 0u : 1u);
  RunAtBoundary("out of memory in the rope draw hooks", [&]() { build.rings.push_back(ring); });
  return result;
}

// A rope proxy's draw. With the cached-draw flag clear on entry, it rebuilds the proxy's mesh builder from its render
// data (a new build). With the flag set, it draws the builder's last build again. Each draw copies the builder's
// vertices and indices unchanged into new buffers and draws them with the identity LocalToWorld.
// On a rebuild, save the render data's points, take its fill's record, and look up each point in the previous build by
// key.
static void __fastcall OnRopeDrawDynamicElements(void* proxy, void*, void* pdi, void* view, std::uint32_t group, std::uint32_t flags) {
  const bool cached = EngineField<std::uint8_t>(proxy, ROPE_CACHED_DRAW_FIELD) != 0u;
  const bool player_view = render_bracket.render == SceneRender::PLAYER && reinterpret_cast<std::uintptr_t>(view) == resolve_state.player_view;
  // Stays empty when the builds could not be recorded. The draws inside then find no rope draw call.
  RopeDrawCall draw_call = {};
  RunAtBoundary("out of memory in the rope draw hooks", [&]() {
    RopeBuilds& builds = resolve_state.rope_builds[reinterpret_cast<std::uintptr_t>(proxy)];
    builds.build += (cached ? 0u : 1u);
    if (!cached) {
      RopeBuild& current = builds.kept[builds.build & 1u];
      const RopeBuild& previous = builds.kept[(builds.build - 1u) & 1u];
      current.build = builds.build;
      current.interpolation_scale = EngineField<float>(proxy, ROPE_INTERPOLATION_SCALE_FIELD);
      current.rotations.clear();
      current.positions.clear();
      current.fill.reset();
      current.rings.clear();
      current.point_rings = 0u;
      current.previous_points.clear();
      current.miss.reset();
      current.last_frame_vertices.clear();
      const auto* render_data = EngineField<const std::byte*>(proxy, ROPE_RENDER_DATA_FIELD);
      if (render_data != nullptr) {
        const auto* rotations = EngineField<const std::array<float, 4>*>(render_data, RENDER_DATA_ROTATIONS_FIELD);
        const auto* positions = EngineField<const std::array<float, 3>*>(render_data, RENDER_DATA_POSITIONS_FIELD);
        const auto point_count = EngineField<std::int32_t>(render_data, RENDER_DATA_ROTATIONS_FIELD + ENGINE_ARRAY_COUNT_FIELD);
        if (point_count > 0 && point_count == EngineField<std::int32_t>(render_data, RENDER_DATA_POSITIONS_FIELD + ENGINE_ARRAY_COUNT_FIELD)) {
          current.rotations.assign(rotations, rotations + point_count);
          current.positions.assign(positions, positions + point_count);
        }
      }
      const std::unique_lock lock(rope_fills.mutex);
      if (const auto fill = rope_fills.fills.find(reinterpret_cast<std::uintptr_t>(render_data)); fill != rope_fills.fills.end()) {
        auto& [filled_render_data, record] = *fill;
        current.fill = std::move(record);
        rope_fills.fills.erase(fill);
      }
      current.miss = [&]() -> std::optional<RopeRebuildMiss> {
        if (!current.fill.has_value() || current.fill->miss == RopeRebuildMiss::UNMAPPED) return RopeRebuildMiss::UNMAPPED;
        if (current.positions.empty() || current.positions.size() != current.fill->keys.size()) return RopeRebuildMiss::OTHER;
        if (current.fill->miss.has_value()) return current.fill->miss;
        if (previous.build + 1u != current.build) return RopeRebuildMiss::NO_PREVIOUS_BUILD;
        if (!previous.fill.has_value() || previous.fill->miss == RopeRebuildMiss::UNMAPPED) return RopeRebuildMiss::UNMAPPED;
        const RopeFill& before = *previous.fill;
        if (previous.positions.size() != before.keys.size()) return RopeRebuildMiss::OTHER;
        if (before.rope_class == RopeClass::LEAF_TREE && before.restructure != current.fill->restructure) return RopeRebuildMiss::RESTRUCTURED;
        current.previous_points.reserve(current.fill->keys.size());
        for (const RopePointKey& key : current.fill->keys) {
          const auto found = std::ranges::find(before.keys, key);
          if (found == before.keys.end()) return RopeRebuildMiss::NEW_KEY;
          // If an object at the key's address, or at a sub-point's segment start, was freed since the previous fill, it
          // is not the object that the previous fill read.
          for (const std::uintptr_t object : {key.object, key.segment_start_object}) {
            if (const auto freed = rope_fills.freed.find(object); object != 0u && freed != rope_fills.freed.end()) {
              const auto& [address, freed_serial] = *freed;
              if (freed_serial > before.serial) return RopeRebuildMiss::FREED_KEY;
            }
          }
          current.previous_points.push_back(static_cast<std::uint32_t>(found - before.keys.begin()));
        }
        return std::nullopt;
      }();
    }
    if (player_view) {
      const std::uint64_t frame = resolve_state.player_render;
      RopeBuilds::DrawnBuild& drawn = builds.drawn[frame & 1u];
      if (drawn.frame != frame) {
        drawn = {.frame = frame, .build = builds.build};
      } else if (drawn.build != builds.build) {
        drawn.mixed = true;
      }
    }
    draw_call = {.proxy = reinterpret_cast<std::uintptr_t>(proxy), .build = builds.build, .rebuild = !cached, .player_view = player_view};
  });
  const RopeDrawCall outer_call = std::exchange(rope_draw_call, draw_call);
  rope_draw_trampoline(proxy, pdi, view, group, flags);
  rope_draw_call = outer_call;
}

static std::uintptr_t __cdecl OnDrawQuad(std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t a4, std::uint32_t a5, std::uint32_t a6, std::uint32_t a7,
                                         std::uint32_t a8, std::uint32_t a9, std::uint32_t a10, std::uint32_t a11, std::uint32_t a12, std::uint32_t a13) {
  const std::uint32_t outer = quad_return_offset;
  quad_return_offset = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image);
  const std::uintptr_t result = draw_quad_trampoline(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13);
  quad_return_offset = outer;
  return result;
}

// DrawInternal's segment length, |end - start|, using the same x87 steps (dx^2 + (dy^2 + dz^2), fsqrt, stored as a
// float).
__declspec(naked) static void __cdecl RopeSegmentLength(const float*, const float*, float*) {
  __asm {
    mov eax, dword ptr [esp + 4]
    mov ecx, dword ptr [esp + 8]
    fld dword ptr [ecx]
    fsub dword ptr [eax]
    fld dword ptr [ecx + 4]
    fsub dword ptr [eax + 4]
    fld dword ptr [ecx + 8]
    fsub dword ptr [eax + 8]
    fmul st(0), st(0)
    fld st(1)
    fmulp st(2), st(0)
    faddp st(1), st(0)
    fld st(1)
    fmulp st(2), st(0)
    faddp st(1), st(0)
    fsqrt
    mov eax, dword ptr [esp + 12]
    fstp dword ptr [eax]
    ret
  }
}

// Matches a player-view rope draw's build against the one last render drew: cached, rebuilt, or the miss that keeps its
// mask. For a rebuilt draw, returns that build's vertices at last frame's positions. Returns null when there are none.
[[nodiscard]] __declspec(noinline) static const std::vector<std::byte>* RebuiltRopeVertices(MarkedDraw* marked) {
  const auto builds = resolve_state.rope_builds.find(rope_draw_call.proxy);
  assert(builds != resolve_state.rope_builds.end() && "a rope draw call keeps its proxy's builds until it returns");
  auto& [proxy, rope_builds] = *builds;
  const std::uint64_t frame = resolve_state.player_render;
  const RopeBuilds::DrawnBuild& last = rope_builds.drawn[(frame - 1u) & 1u];
  const bool drawn_last_render = last.frame != UINT64_MAX && last.frame + 1u == frame;
  marked->cached_rope_build = drawn_last_render && !last.mixed && last.build == rope_draw_call.build && !LastRenderHistoryLost();
  marked->rope_rebuild_draw = !drawn_last_render || last.build != rope_draw_call.build;
  if (!marked->rope_rebuild_draw) return nullptr;
  RopeBuild& build = rope_builds.kept[rope_draw_call.build & 1u];
  const RopeBuild& previous = rope_builds.kept[(rope_draw_call.build - 1u) & 1u];
  if (build.build != rope_draw_call.build) {
    marked->rope_rebuild_miss = RopeRebuildMiss::OTHER;
  } else if (build.miss.has_value()) {
    marked->rope_rebuild_miss = build.miss;
  } else if (!drawn_last_render || last.mixed || last.build + 1u != build.build) {
    marked->rope_rebuild_miss = RopeRebuildMiss::NO_PREVIOUS_BUILD;
  } else if (LastRenderHistoryLost()) {
    marked->rope_rebuild_miss = RopeRebuildMiss::OTHER;
  } else if (build.last_frame_vertices.empty()) {
    // The rings cover the mesh builder's vertices in order, and each one is at points of the build.
    // Build last frame's ring from the previous build's points, the same way the rebuild made this ring from this
    // build's points. Then move each vertex with it: transform its offset from the ring's position by the inverse of
    // the ring's matrix, then by the rows of last frame's ring.
    assert(previous.build + 1u == build.build && "a build matched by key keeps the build before it");
    const auto* rope_builder = reinterpret_cast<const std::byte*>(rope_draw_call.proxy) + ROPE_BUILDER_FIELD;
    const auto* builder_vertices = EngineField<const std::byte*>(rope_builder, MESH_BUILDER_VERTICES_FIELD);
    const auto builder_vertex_count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(rope_builder, MESH_BUILDER_VERTICES_FIELD + ENGINE_ARRAY_COUNT_FIELD), 0));
    std::size_t covered_vertices = 0u;
    bool rings_cover = !build.rings.empty();
    for (const RopeRing& ring : build.rings) {
      rings_cover = rings_cover && ring.first_vertex == covered_vertices && ring.point < build.previous_points.size() && (!ring.interpolated || ring.point != 0u);
      covered_vertices += ring.vertex_count;
    }
    // An interpolated ring has a matching segment in the previous build only if its points were consecutive there. If a
    // point between them was removed, it has none.
    const bool segments_kept = rings_cover && std::ranges::all_of(build.rings, [&](const RopeRing& ring) {
                                 return !ring.interpolated || build.previous_points[ring.point] == build.previous_points[ring.point - 1u] + 1u;
                               });
    if (!rings_cover || covered_vertices != builder_vertex_count) {
      build.miss = RopeRebuildMiss::OTHER;
    } else if (!segments_kept) {
      build.miss = RopeRebuildMiss::SKIPPED_SEGMENT;
    } else {
      build.last_frame_vertices.assign(builder_vertices, builder_vertices + (builder_vertex_count * MESH_BUILDER_VERTEX_BYTES));
    }
    if (!build.miss.has_value()) {
      for (const RopeRing& ring : build.rings) {
        const std::uint32_t point = build.previous_points[ring.point];
        std::array<float, 3> last_position = previous.positions[point];
        std::array<float, 4> last_rotation = previous.rotations[point];
        if (ring.interpolated) {
          // DrawInternal's float steps, with the previous build's points and interpolation scale.
          // T = scale x |P1 - P0|. The control points are C0 = P0 + Q0 * (0, T, 0) and C1 = P1 - Q1 * (0, T, 0), with
          // their zero terms left out.
          // The ring is at ((P1 - C1) * t + C1 - ((C0 - P0) * t + P0)) * t + (C0 - P0) * t + P0.
          const std::uint32_t start_point = build.previous_points[ring.point - 1u];
          const std::array<float, 3>& start = previous.positions[start_point];
          const std::array<float, 3>& end = previous.positions[point];
          float segment_length = 0.0f;
          RopeSegmentLength(start.data(), end.data(), &segment_length);
          const float tangent_length = previous.interpolation_scale * segment_length;
          const auto [start_x, start_y, start_z, start_w] = previous.rotations[start_point];
          const float start_up = (tangent_length * start_y) * 2.0f;
          const float start_twice_w = start_w * 2.0f;
          const float start_axis_length = (start_w * start_w) - (((start_z * start_z) + (start_x * start_x)) + (start_y * start_y));
          const std::array<float, 3> start_control = {((start_up * start_x) + ((-(tangent_length * start_z)) * start_twice_w)) + start[0],
                                                      ((start_up * start_y) + (tangent_length * start_axis_length)) + start[1],
                                                      ((start_z * start_up) + ((tangent_length * start_x) * start_twice_w)) + start[2]};
          const auto [end_x, end_y, end_z, end_w] = previous.rotations[point];
          const float end_up = (tangent_length * end_y) * 2.0f;
          const float end_twice_w = end_w * 2.0f;
          const float end_axis_length = (end_w * end_w) - (((end_y * end_y) + (end_z * end_z)) + (end_x * end_x));
          const std::array<float, 3> end_control = {end[0] - ((end_up * end_x) + ((-(tangent_length * end_z)) * end_twice_w)),
                                                    end[1] - ((end_y * end_up) + (tangent_length * end_axis_length)),
                                                    end[2] - ((end_z * end_up) + ((tangent_length * end_x) * end_twice_w))};
          for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const float start_side = ((start_control[axis] - start[axis]) * ring.t) + start[axis];
            const float end_side = ((end[axis] - end_control[axis]) * ring.t) + end_control[axis];
            last_position[axis] = ((end_side - start_side) * ring.t) + start_side;
          }
          slerp_quat(last_rotation.data(), previous.rotations[start_point].data(), previous.rotations[point].data(), ring.t);
        }
        std::array<float, 16> ring_matrix = {};
        std::array<float, 16> last_ring_matrix = {};
        quat_rotation_translation_matrix(ring_matrix.data(), ring.rotation.data(), ring.position.data());
        quat_rotation_translation_matrix(last_ring_matrix.data(), last_rotation.data(), last_position.data());
        // Invert the ring's 3x3 rows fully. SlerpQuat's blend of close rotations is not normalized, so the rows may not
        // be orthonormal.
        auto entry = [&](std::size_t row, std::size_t column) { return static_cast<double>(ring_matrix[(row * 4u) + column]); };
        const double determinant = (entry(0u, 0u) * ((entry(1u, 1u) * entry(2u, 2u)) - (entry(1u, 2u) * entry(2u, 1u))))
                                   - (entry(0u, 1u) * ((entry(1u, 0u) * entry(2u, 2u)) - (entry(1u, 2u) * entry(2u, 0u))))
                                   + (entry(0u, 2u) * ((entry(1u, 0u) * entry(2u, 1u)) - (entry(1u, 1u) * entry(2u, 0u))));
        if (determinant == 0.0) {
          build.miss = RopeRebuildMiss::OTHER;
          break;
        }
        const std::array<double, 9> inverse = {((entry(1u, 1u) * entry(2u, 2u)) - (entry(1u, 2u) * entry(2u, 1u))) / determinant,
                                               ((entry(0u, 2u) * entry(2u, 1u)) - (entry(0u, 1u) * entry(2u, 2u))) / determinant,
                                               ((entry(0u, 1u) * entry(1u, 2u)) - (entry(0u, 2u) * entry(1u, 1u))) / determinant,
                                               ((entry(1u, 2u) * entry(2u, 0u)) - (entry(1u, 0u) * entry(2u, 2u))) / determinant,
                                               ((entry(0u, 0u) * entry(2u, 2u)) - (entry(0u, 2u) * entry(2u, 0u))) / determinant,
                                               ((entry(0u, 2u) * entry(1u, 0u)) - (entry(0u, 0u) * entry(1u, 2u))) / determinant,
                                               ((entry(1u, 0u) * entry(2u, 1u)) - (entry(1u, 1u) * entry(2u, 0u))) / determinant,
                                               ((entry(0u, 1u) * entry(2u, 0u)) - (entry(0u, 0u) * entry(2u, 1u))) / determinant,
                                               ((entry(0u, 0u) * entry(1u, 1u)) - (entry(0u, 1u) * entry(1u, 0u))) / determinant};
        for (std::size_t vertex = ring.first_vertex; vertex < ring.first_vertex + ring.vertex_count; ++vertex) {
          std::byte* const vertex_position = build.last_frame_vertices.data() + (vertex * MESH_BUILDER_VERTEX_BYTES);
          std::array<float, 3> position = {};
          std::memcpy(position.data(), vertex_position, sizeof(position));
          std::array<double, 3> local = {};
          for (std::size_t row = 0u; row < 3u; ++row) {
            for (std::size_t column = 0u; column < 3u; ++column) {
              local[column] += (static_cast<double>(position[row]) - ring.position[row]) * inverse[(row * 3u) + column];
            }
          }
          // Compute each coordinate in double and round once, so identical ring frames reproduce the vertex bytes
          // exactly.
          std::array<float, 3> moved = {};
          for (std::size_t axis = 0u; axis < 3u; ++axis) {
            double coordinate = last_position[axis];
            for (std::size_t row = 0u; row < 3u; ++row) {
              coordinate += local[row] * last_ring_matrix[(row * 4u) + axis];
            }
            moved[axis] = static_cast<float>(coordinate);
          }
          std::memcpy(vertex_position, moved.data(), sizeof(moved));
        }
      }
    }
    marked->rope_rebuild_miss = build.miss;
  }
  return (marked->rope_rebuild_miss.has_value() ? nullptr : &build.last_frame_vertices);
}

}  // namespace batmanac::upscaling
