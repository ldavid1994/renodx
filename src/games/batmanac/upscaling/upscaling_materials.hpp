/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"

namespace batmanac::upscaling {

static ProxyMaterialRecords proxy_material_records;

// BatmanAC.exe's render command Execute, __thiscall on the command, returning its size.
using RenderCommandExecuteFunction = std::uintptr_t(__thiscall*)(void*);
// pending is the walk's stack, kept by the caller; growing it throws std::bad_alloc.
static EngineTimeReads ExpressionsReadEngineTime(const std::byte* expressions, std::vector<const void*>* pending) {
  pending->clear();
  for (const std::size_t array_offset : {UNIFORM_EXPRESSIONS_VECTORS_FIELD, UNIFORM_EXPRESSIONS_SCALARS_FIELD}) {
    const auto* first = EngineField<const void* const*>(expressions, array_offset);
    pending->insert(pending->end(), first, first + std::max(EngineField<std::int32_t>(expressions, array_offset + ENGINE_ARRAY_COUNT_FIELD), 0));
  }
  EngineTimeReads reads;
  while (!pending->empty() && !(reads.time && reads.flip_book)) {
    const void* expression = pending->back();
    pending->pop_back();
    const std::uintptr_t vtable = EngineField<std::uintptr_t>(expression, VTABLE_FIELD);
    if (vtable - game_image == TIME_EXPRESSION_VTABLE_OFFSET || vtable - game_image == REAL_TIME_EXPRESSION_VTABLE_OFFSET) {
      reads.time = true;
      continue;
    }
    if (vtable - game_image == FLIP_BOOK_EXPRESSION_VTABLE_OFFSET) {
      reads.flip_book = true;
      continue;
    }
    std::size_t children = 0u;
    switch (EngineField<std::uintptr_t>(reinterpret_cast<const void*>(vtable), UNIFORM_EXPRESSION_IS_CONSTANT_SLOT) - game_image) {
      case ONE_CHILD_IS_CONSTANT_OFFSET:      children = 1u; break;
      case TWO_CHILDREN_IS_CONSTANT_OFFSET:   children = 2u; break;
      case THREE_CHILDREN_IS_CONSTANT_OFFSET: children = 3u; break;
      default:                                break;
    }
    for (std::size_t child = 0u; child < children; ++child) {
      pending->push_back(EngineField<const void*>(expression, UNIFORM_EXPRESSION_CHILDREN_FIELD + (child * sizeof(std::uintptr_t))));
    }
  }
  return reads;
}
constexpr std::size_t PIXEL_STAGE = 3u;
using NormalizeMatrixRowsFunction = void(__thiscall*)(float*, float);
static NormalizeMatrixRowsFunction normalize_matrix_rows = nullptr;
// BatmanAC.exe's box of a bounds' origin and extent (__thiscall on the bounds, the out box as its argument, ret 4; returns
// the box: minimum, maximum, valid flag) and a box's squared distance to a point outside it (__thiscall on the box, the
// point as its argument, ret 4; leaves the sum on the x87 stack).
static void* build_bounds_box = nullptr;
static void* box_squared_distance = nullptr;

// The LOD fade's distance as the SetMesh body takes it (bounds, view origin, out box, out distance): the box, its squared
// distance to the origin, then fsqrt and fstp to a float, the body's precision. Naked, so the engine calls' register and
// x87 stack use stays inside it.
__declspec(naked) static void __cdecl EngineBoundsDistance(const float*, const float*, float*, float*) {
  __asm {
    push dword ptr [esp + 8]
    push dword ptr [esp + 16]
    mov ecx, dword ptr [esp + 12]
    call build_bounds_box
    mov ecx, eax
    call box_squared_distance
    fsqrt
    mov eax, dword ptr [esp + 16]
    fstp dword ptr [eax]
    ret
  }
}

// The LOD fade the SetMesh body writes for a scene info whose ReplacementMassiveLODDistance (+0x5C) is above 0, from a
// view origin and the scene info's bounds (the ones kept before its transform update when given, else its current ones),
// in the body's float steps and branch order.
[[nodiscard]] static float EngineLodFade(const std::array<float, 3>& view_origin, std::uintptr_t scene_info, const ProxyTransform::BoundsBefore* bounds_before) {
  const auto* scene_info_object = reinterpret_cast<const void*>(scene_info);
  const std::array<float, 6> bounds =
      (bounds_before == nullptr ? EngineField<std::array<float, 6>>(scene_info_object, SCENE_INFO_BOUNDS_ORIGIN_FIELD)
                                : std::array{bounds_before->position_and_radius[0], bounds_before->position_and_radius[1], bounds_before->position_and_radius[2],
                                             bounds_before->extent[0], bounds_before->extent[1], bounds_before->extent[2]});
  std::array<float, 7> box = {};
  float distance = 0.f;
  EngineBoundsDistance(bounds.data(), view_origin.data(), box.data(), &distance);
  const float one = EngineField<float>(reinterpret_cast<const void*>(game_image), LOD_FADE_ONE_OFFSET);
  const float replacement_distance = EngineField<float>(scene_info_object, SCENE_INFO_REPLACEMENT_LOD_DISTANCE_FIELD);
  const float half_distance = replacement_distance * EngineField<float>(reinterpret_cast<const void*>(game_image), LOD_FADE_HALF_OFFSET);
  float fade_in = 0.f;
  if (half_distance >= distance) {
    fade_in = one;
  } else if (!(distance >= replacement_distance)) {
    // Also a NaN distance, which the body's comiss and jb send here.
    fade_in = one - ((distance - half_distance) / half_distance);
  }
  const float fade_out = one - fade_in;
  const float fade_out_fourth = ((fade_out * fade_out) * fade_out) * fade_out;
  const float fade = one - fade_out_fourth;
  return fade * fade;
}
// BatmanAC.exe's GetFoliageParameters (__thiscall, two out vectors, ret 8) of the primitive proxy, which returns
// constants, and of the interactive foliage proxy.
static std::uintptr_t constant_foliage_parameters = 0u;
static std::uintptr_t interactive_foliage_parameters = 0u;
// The interactive foliage update command's Execute: copies the command's impulse (+8) and rotation (+0x20) into its
// proxy (+4).
static RenderCommandExecuteFunction interactive_foliage_update_trampoline = nullptr;

// Render thread, outside the scene renders: the proxy's values before its first update since the last player render,
// which that render's draws read.
static std::uintptr_t __fastcall OnInteractiveFoliageUpdate(void* command, void*) {
  RunAtBoundary("out of memory in the foliage update hook", [&]() {
    const auto* proxy = EngineField<const void*>(command, FOLIAGE_UPDATE_COMMAND_PROXY_FIELD);
    if (FoliageBeforeUpdate& before = resolve_state.foliage_before_updates[reinterpret_cast<std::uintptr_t>(proxy)]; before.frame != resolve_state.player_render) {
      before = {.frame = resolve_state.player_render, .values = EngineField<std::array<float, 7>>(proxy, INTERACTIVE_FOLIAGE_VALUES_FIELD)};
    }
  });
  return interactive_foliage_update_trampoline(command);
}
// The MaterialInstance parameter commands' Executes, render thread: clear or set a scalar, vector or texture parameter in
// the resources of the MaterialInstance at +4.
static std::array<RenderCommandExecuteFunction, 10> material_parameter_command_trampolines = {};

template <std::size_t COMMAND>
static std::uintptr_t __fastcall OnMaterialParameterCommand(void* command, void*) {
  const auto* material_instance = EngineField<const void*>(command, MATERIAL_PARAMETER_COMMAND_INSTANCE_FIELD);
  RunAtBoundary("out of memory in the material instance command hooks", [&]() {
    const std::unique_lock lock(proxy_material_records.mutex);
    for (const std::size_t resource_field : MATERIAL_INSTANCE_RESOURCE_FIELDS) {
      if (const auto resource = EngineField<std::uintptr_t>(material_instance, resource_field); resource != 0u) {
        proxy_material_records.written_renders[resource] = resolve_state.player_render;
      }
    }
  });
  return material_parameter_command_trampolines[COMMAND](command);
}

// The SetParent command's Execute, render thread: stores the parent (+8) in the MaterialInstance resource at +4.
static RenderCommandExecuteFunction set_parent_command_trampoline = nullptr;

static std::uintptr_t __fastcall OnSetParentCommand(void* command, void*) {
  RunAtBoundary("out of memory in the material instance command hooks", [&]() {
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.written_renders[EngineField<std::uintptr_t>(command, SET_PARENT_COMMAND_RESOURCE_FIELD)] = resolve_state.player_render;
  });
  return set_parent_command_trampoline(command);
}

// The writers of what a material render proxy resolves to, each __thiscall on the written FMaterial or MaterialInstance
// with its stack arguments, on the thread of their load, compile or destroy caller: FMaterial SetShaderMap,
// FlushShaderMap, CacheShaders, InitShaderMap, Compile and destructor, and MaterialInstance CacheResourceShaders,
// FinishDestroy, Serialize and PostLoad (which clears the static permutation flag). A freed shader map's address can come
// back, so no pointer compare shows their writes.
static std::array<void*, 10> material_resolution_writer_trampolines = {};
constexpr std::size_t SET_SHADER_MAP_WRITER = 0u;
constexpr std::size_t COMPILE_MATERIAL_WRITER = 4u;
constexpr std::size_t DESTROY_MATERIAL_WRITER = 5u;
constexpr std::size_t FIRST_MATERIAL_INSTANCE_WRITER = 6u;
constexpr std::size_t SERIALIZE_INSTANCE_WRITER = 8u;
constexpr std::size_t POST_LOAD_INSTANCE_WRITER = 9u;
// Calls of those writers in flight, published with their stamps under the mutex taken exclusively at each entry and
// return and released before the writer runs. The render thread holds it shared from its first read of a material's
// engine objects through its walk of them or its evaluation, and keeps the mask while a call is in flight, so no writer
// changes what it reads.
struct MaterialWriters {
  std::shared_mutex mutex;
  std::uint32_t in_flight = 0u;
};
static MaterialWriters material_writers;

// Stamps the written object and what GetMaterial reads through it with the player render, at the writer's entry and
// again at its return: an FMaterial's shader map (and SetShaderMap's new map, Compile's out map), a MaterialInstance's
// static permutation FMaterial.
template <std::size_t WRITER, typename... Arguments>
static std::uintptr_t __fastcall OnMaterialResolutionWrite(void* object, void*, Arguments... arguments) {
  const auto writer = reinterpret_cast<std::uintptr_t(__thiscall*)(void*, Arguments...)>(material_resolution_writer_trampolines[WRITER]);
  [[maybe_unused]] const std::array<std::uintptr_t, sizeof...(Arguments)> argument_values = {arguments...};
  // A MaterialInstance Serialize writes what GetMaterial reads only with a loading archive.
  if constexpr (WRITER == SERIALIZE_INSTANCE_WRITER) {
    if (EngineField<std::uint32_t>(reinterpret_cast<const void*>(argument_values[0]), ARCHIVE_LOADING_FIELD) == 0u) return writer(object, arguments...);
  }
  auto publish = [&](bool entering) {
    std::array<std::uintptr_t, 3> written = {reinterpret_cast<std::uintptr_t>(object)};
    if constexpr (WRITER < FIRST_MATERIAL_INSTANCE_WRITER) {
      written[1] = EngineField<std::uintptr_t>(object, MATERIAL_SHADER_MAP_FIELD);
    }
    if constexpr (WRITER == SET_SHADER_MAP_WRITER) {
      written[2] = argument_values[0];
    } else if constexpr (WRITER == COMPILE_MATERIAL_WRITER) {
      written[2] = EngineField<std::uintptr_t>(reinterpret_cast<const void*>(argument_values[COMPILE_OUT_SHADER_MAP_ARGUMENT]), 0u);
    } else if constexpr (WRITER >= FIRST_MATERIAL_INSTANCE_WRITER && WRITER != POST_LOAD_INSTANCE_WRITER) {
      const auto platform = EngineField<std::uint32_t>(reinterpret_cast<const void*>(game_image), MATERIAL_PLATFORM_OFFSET);
      written[1] = EngineField<std::uintptr_t>(object, INSTANCE_STATIC_PERMUTATION_FIELD + (platform * sizeof(std::uintptr_t)));
    }
    const std::unique_lock writers_lock(material_writers.mutex);
    // In flight from before its entry stamps to after its return stamps: stamps cut short by an allocation failure leave
    // the writer counted, never the count short.
    if (entering) {
      ++material_writers.in_flight;
    }
    {
      const std::shared_lock render_lock(shared_player_render.mutex);
      const std::unique_lock lock(proxy_material_records.mutex);
      for (const std::uintptr_t address : written) {
        if (address != 0u) {
          proxy_material_records.resolution_stamps[address] = shared_player_render.value;
        }
      }
    }
    if (!entering) {
      --material_writers.in_flight;
    }
  };
  // The FMaterial's end: the render thread erases its time reads.
  if constexpr (WRITER == DESTROY_MATERIAL_WRITER) {
    RunAtBoundary("out of memory in the material resolution writer hooks", [&]() {
      const std::unique_lock lock(ended_objects.mutex);
      QueueEnd(&ended_objects.materials, object);
    });
  }
  RunAtBoundary("out of memory in the material resolution writer hooks", [&]() { publish(true); });
  const std::uintptr_t result = writer(object, arguments...);
  RunAtBoundary("out of memory in the material resolution writer hooks", [&]() { publish(false); });
  return result;
}

// The player render of the last writer entry or return that stamped the object (UINT64_MAX: none kept); the caller holds
// proxy_material_records.mutex.
[[nodiscard]] static std::uint64_t ResolutionStamp(const void* object) {
  const auto stamp = proxy_material_records.resolution_stamps.find(reinterpret_cast<std::uintptr_t>(object));
  if (stamp == proxy_material_records.resolution_stamps.end()) return UINT64_MAX;
  const auto& [address, stamp_render] = *stamp;
  return stamp_render;
}

// BatmanAC.exe's FMaterialShaderMap destructor body, __thiscall on the map, run when its reference count reaches zero:
// the map's address is stamped as written, so a later map at the address does not read as this one.
static DestroyObjectFunction destroy_shader_map_trampoline = nullptr;

static void __fastcall OnDestroyShaderMap(void* shader_map, void*) {
  RunAtBoundary("out of memory in the material resolution writer hooks", [&]() {
    const std::shared_lock render_lock(shared_player_render.mutex);
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.resolution_stamps[reinterpret_cast<std::uintptr_t>(shader_map)] = shared_player_render.value;
  });
  destroy_shader_map_trampoline(shader_map);
}

// The last material SetMesh of the vertex, hull and domain stages on this thread: the next DrawMesh's, whose parameters
// its draws read.
struct MeshParameterCall {
  const void* parameters = nullptr;
  const void* shader = nullptr;
  std::uintptr_t scene_info = 0u;
  std::uint64_t frame = UINT64_MAX;
};
static thread_local std::array<MeshParameterCall, 3> mesh_parameter_calls;

// Notes a stage's material SetMesh (RHI_STAGE_BUFFERS order) and, in a player render, keeps by scene info the values it
// wrote into the stage's RHI copy for the mesh element, the bytes the draws read; the LOD fade, a function of the view,
// only for the player's view, whose LOD fade origin it keeps once per render for the next render's fades.
static void NoteMeshParameters(std::size_t stage, const void* parameters, const void* shader, const void* scene_info, const void* mesh, const void* view) {
  const std::uint64_t frame = resolve_state.player_render;
  if (stage < mesh_parameter_calls.size()) {
    mesh_parameter_calls[stage] = {.parameters = parameters, .shader = shader, .scene_info = reinterpret_cast<std::uintptr_t>(scene_info), .frame = frame};
  }
  if (!aa_resolving.load() || render_bracket.render != SceneRender::PLAYER || scene_info == nullptr || resolve_state.shader_state_rhi == nullptr) return;
  if (reinterpret_cast<std::uintptr_t>(view) == resolve_state.player_view) {
    const auto origin = EngineField<std::array<float, 3>>(view, (EngineField<float>(view, VIEW_ORIGIN_W_FIELD) > 0.f ? VIEW_ORIGIN_FIELD : VIEW_OTHER_ORIGIN_FIELD));
    ViewOriginAtPlayerRender& kept_origin = resolve_state.lod_fade_origins[frame & 1u];
    if (kept_origin.frame != frame) {
      kept_origin = {.frame = frame, .origin = origin};
    }
  }
  // The scene's wind-source list once per render: a later render's draw of a scene info no draw recorded in this render
  // compares it with its own.
  const auto* scene = EngineField<const void*>(scene_info, SCENE_INFO_SCENE_FIELD);
  if (WindSourceList& wind_sources = resolve_state.wind_source_lists[reinterpret_cast<std::uintptr_t>(scene)][frame & 1u]; wind_sources.frame != frame) {
    const auto* const* sources = EngineField<const std::byte* const*>(scene, SCENE_WIND_SOURCES_FIELD);
    wind_sources.frame = frame;
    wind_sources.bytes.clear();
    for (std::int32_t source = 0; source < EngineField<std::int32_t>(scene, SCENE_WIND_SOURCE_COUNT_FIELD); ++source) {
      const auto* address = reinterpret_cast<const std::byte*>(sources + source);
      wind_sources.bytes.insert(wind_sources.bytes.end(), address, address + sizeof(std::uintptr_t));
      wind_sources.bytes.insert(wind_sources.bytes.end(), sources[source], sources[source] + WIND_SOURCE_BYTES);
    }
  }
  const std::byte* const stage_buffers = static_cast<const std::byte*>(resolve_state.shader_state_rhi) + RHI_STAGE_BUFFERS[stage];
  const auto slot_count = EngineField<std::int32_t>(stage_buffers, RHI_STAGE_BUFFERS_COUNT_FIELD);
  for (std::size_t parameter = 0u; parameter < MESH_PARAMETER_BYTES.size(); ++parameter) {
    const std::byte* const record = static_cast<const std::byte*>(parameters) + MESH_PARAMETERS_FIELD + (parameter * SHADER_PARAMETER_BYTES);
    const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), MESH_PARAMETER_BYTES[parameter]);
    const auto slot = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD);
    // The RHI writes no slot outside its array.
    if (bytes == 0u || static_cast<std::int32_t>(slot) >= slot_count) continue;
    if (parameter == LOD_FADE_PARAMETER && reinterpret_cast<std::uintptr_t>(view) != resolve_state.player_view) continue;
    const void* const constant_buffer = EngineField<const void* const*>(stage_buffers, RHI_STAGE_BUFFERS_SLOTS_FIELD)[slot];
    if (constant_buffer == nullptr) continue;
    const auto offset = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD);
    if (std::size_t{offset} + bytes > EngineField<std::uint32_t>(constant_buffer, RHI_CONSTANT_BUFFER_COPY_BYTES_FIELD)) continue;
    const std::byte* const written = EngineField<const std::byte*>(constant_buffer, RHI_CONSTANT_BUFFER_COPY_FIELD) + offset;
    MeshParameterValue& value = resolve_state.mesh_parameter_values[(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(scene_info)) * 8u) + parameter][frame & 1u];
    // Elements of one scene info that write other values in one render agree only in their common leading floats: a
    // draw takes the value only where its binding lies within them.
    if (value.frame == frame) {
      std::uint16_t common = 0u;
      while (common + sizeof(float) <= std::min(value.agreed_bytes, bytes)
             && std::memcmp(reinterpret_cast<const std::byte*>(value.values.data()) + common, written + common, sizeof(float)) == 0) {
        common = static_cast<std::uint16_t>(common + sizeof(float));
      }
      value.agreed_bytes = common;
      if (value.mesh != reinterpret_cast<std::uintptr_t>(mesh)) {
        value.mesh = 0u;
      }
    } else {
      std::memcpy(value.values.data(), written, bytes);
      value.agreed_bytes = bytes;
      value.frame = frame;
      value.mesh = reinterpret_cast<std::uintptr_t>(mesh);
    }
  }
}

// Last render's value of a scene info's material SetMesh parameter (MESH_PARAMETER_BYTES order) when no draw of it
// recorded one last render: this render's value while none of the engine's inputs of it changed since, the bounds the
// scene info's first transform update since found, the interactive foliage values as their first update since found
// them, or the LOD fade from last render's view origin and bounds, kept for the render. The engine keeps no older copy of
// any. static_mesh is the draw's element when a static draw list draws it (0: otherwise).
struct UnrecordedSetMeshValue {
  const float* values = nullptr;
  SetMeshFallback reason = SetMeshFallback::COUNT;
};

[[nodiscard]] static UnrecordedSetMeshValue UnrecordedSetMeshParameter(std::uintptr_t scene_info, std::uintptr_t static_mesh, std::size_t parameter,
                                                                       const MeshParameterValue& current_value, std::uint16_t bytes, std::uint64_t frame) {
  const auto kept_mask = [](SetMeshFallback reason) { return UnrecordedSetMeshValue{.reason = reason}; };
  if (!RenderingThreadedThroughLastRender(frame)) return kept_mask(SetMeshFallback::RENDERING_NOT_THREADED);
  if (LastRenderHistoryLost()) return kept_mask(SetMeshFallback::HISTORY_LOST);
  if (current_value.frame != frame || current_value.agreed_bytes < bytes) return kept_mask(SetMeshFallback::NO_VALUE_THIS_RENDER);
  if (const auto added = resolve_state.added_scene_infos.find(scene_info); added != resolve_state.added_scene_infos.end()) {
    const auto& [added_scene_info, added_frame] = *added;
    if (added_frame == frame) return kept_mask(SetMeshFallback::ADDED_SINCE_LAST_RENDER);
  }
  const auto* scene_info_object = reinterpret_cast<const void*>(scene_info);
  // The scene info's first transform update since last render, if one ran.
  const ProxyTransform* updated = nullptr;
  if (const auto moved = resolve_state.proxy_transforms.find(scene_info); moved != resolve_state.proxy_transforms.end()) {
    const auto& [moved_scene_info, transform] = *moved;
    if (transform.frame == frame) {
      updated = &transform;
    }
  }
  // Transform updates are recorded only after a resolving player render's start.
  const bool updates_recorded = resolve_state.resolving_renders[(frame & 1u) ^ 1u] + 1u == frame;
  if (!updates_recorded
      && (parameter == OBJECT_POSITION_AND_RADIUS_PARAMETER || parameter == OBJECT_ORIENTATION_PARAMETER || parameter == LOD_FADE_PARAMETER)) {
    return kept_mask(SetMeshFallback::TRANSFORM_UPDATES_NOT_RECORDED);
  }
  switch (parameter) {
    case OBJECT_POSITION_AND_RADIUS_PARAMETER:
      if (updated == nullptr) return {.values = current_value.values.data(), .reason = SetMeshFallback::BOUNDS_NOT_UPDATED};
      if (!updated->bounds_before.has_value()) return kept_mask(SetMeshFallback::TRANSFORM_UPDATED);
      return {.values = updated->bounds_before->position_and_radius.data(), .reason = SetMeshFallback::BOUNDS_BEFORE_UPDATE};
    case OBJECT_ORIENTATION_PARAMETER: {
      // The setter reads the mesh element's LocalToWorld, which the scene info's transform update sets only for its static
      // meshes.
      if (static_mesh == 0u || EngineField<std::uintptr_t>(reinterpret_cast<const void*>(static_mesh), STATIC_MESH_SCENE_INFO_FIELD) != scene_info) {
        return kept_mask(SetMeshFallback::NOT_STATIC_MESH_ELEMENT);
      }
      if (updated != nullptr) return kept_mask(SetMeshFallback::TRANSFORM_UPDATED);
      return {.values = current_value.values.data(), .reason = SetMeshFallback::ORIENTATION_NOT_UPDATED};
    }
    case LOD_FADE_PARAMETER: {
      // 1.0 in both renders unless ReplacementMassiveLODDistance is above 0.
      if (!(EngineField<float>(scene_info_object, SCENE_INFO_REPLACEMENT_LOD_DISTANCE_FIELD) > 0.f)) {
        return {.values = current_value.values.data(), .reason = SetMeshFallback::CONSTANT_LOD_FADE};
      }
      const ViewOriginAtPlayerRender& last_origin = resolve_state.lod_fade_origins[(frame & 1u) ^ 1u];
      if (last_origin.frame + 1u != frame) return kept_mask(SetMeshFallback::LOD_FADE_ORIGIN_NOT_KEPT);
      if (updated != nullptr && !updated->bounds_before.has_value()) return kept_mask(SetMeshFallback::TRANSFORM_UPDATED);
      float& kept_fade = resolve_state.last_render_lod_fades[scene_info];
      kept_fade = EngineLodFade(last_origin.origin, scene_info, (updated != nullptr ? &*updated->bounds_before : nullptr));
      return {.values = &kept_fade, .reason = SetMeshFallback::LOD_FADE_BY_DISTANCE};
    }
    default:
      break;
  }
  if (parameter == WIND_AND_FOLIAGE_PARAMETERS[0]) {
    if (updated != nullptr) return kept_mask(SetMeshFallback::TRANSFORM_UPDATED);
    const auto lists = resolve_state.wind_source_lists.find(EngineField<std::uintptr_t>(scene_info_object, SCENE_INFO_SCENE_FIELD));
    if (lists == resolve_state.wind_source_lists.end()) return kept_mask(SetMeshFallback::WIND_SOURCES_NOT_KEPT);
    const auto& [scene, lists_by_parity] = *lists;
    const WindSourceList& current_list = lists_by_parity[frame & 1u];
    const WindSourceList& last_list = lists_by_parity[(frame & 1u) ^ 1u];
    if (current_list.frame != frame || last_list.frame + 1u != frame) return kept_mask(SetMeshFallback::WIND_SOURCES_NOT_KEPT);
    if (current_list.bytes != last_list.bytes) return kept_mask(SetMeshFallback::WIND_SOURCES_CHANGED);
    return {.values = current_value.values.data(), .reason = SetMeshFallback::WIND_INPUTS_UNCHANGED};
  }
  const auto proxy = EngineField<std::uintptr_t>(scene_info_object, SCENE_INFO_PROXY_FIELD);
  const auto foliage_parameters = EngineField<std::uintptr_t>(EngineField<const void*>(reinterpret_cast<const void*>(proxy), VTABLE_FIELD), PROXY_FOLIAGE_PARAMETERS_SLOT);
  if (foliage_parameters == constant_foliage_parameters) return {.values = current_value.values.data(), .reason = SetMeshFallback::CONSTANT_FOLIAGE};
  if (foliage_parameters != interactive_foliage_parameters) return kept_mask(SetMeshFallback::OTHER_FOLIAGE_FUNCTION);
  if (const auto before = resolve_state.foliage_before_updates.find(proxy); before != resolve_state.foliage_before_updates.end()) {
    const auto& [updated_proxy, before_update] = *before;
    // The impulse is the first three floats, the rotation the last four.
    if (before_update.frame == frame) {
      return {.values = before_update.values.data() + (parameter == WIND_AND_FOLIAGE_PARAMETERS[1] ? 0u : 3u), .reason = SetMeshFallback::FOLIAGE_BEFORE_UPDATE};
    }
  }
  return {.values = current_value.values.data(), .reason = SetMeshFallback::FOLIAGE_NOT_UPDATED};
}

// BatmanAC.exe's mesh material vertex shader parameters' SetMesh(shader, scene info, mesh, view), which every mesh
// drawing policy's SetMeshRenderState reaches before its DrawMesh, static draw lists and dynamic meshes alike: the scene
// info and view of the next DrawMesh on this thread, with the mesh element they were set up for (0: none).
// __thiscall with four stack arguments: the function ends in ret 10h.
using SetMeshMaterialParametersFunction = void(__thiscall*)(void*, void*, void*, void*, void*);
static SetMeshMaterialParametersFunction set_mesh_material_parameters_trampoline = nullptr;

static void __fastcall OnSetMeshMaterialParameters(void* parameters, void*, void* shader, void* scene_info, void* mesh, void* view) {
  set_mesh_material_parameters_trampoline(parameters, shader, scene_info, mesh, view);
  RunAtBoundary("out of memory in the material SetMesh hooks", [&]() {
    next_scene_info = {.scene_info = reinterpret_cast<std::uintptr_t>(scene_info),
                       .view = reinterpret_cast<std::uintptr_t>(view),
                       .mesh = reinterpret_cast<std::uintptr_t>(mesh)};
    NoteMeshParameters(0u, parameters, shader, scene_info, mesh, view);
  });
}

// BatmanAC.exe's material hull and domain shaders' SetMesh(scene info, mesh, view), __thiscall on the shader, ret 0Ch:
// the stage's copy of the SetMesh body on the shader's material parameters (+0x6C), then the stage's own parameters.
using TessellationSetMeshFunction = void(__thiscall*)(void*, void*, void*, void*);
static std::array<TessellationSetMeshFunction, 2> tessellation_set_mesh_trampolines = {};

template <std::size_t STAGE>
static void __fastcall OnTessellationSetMesh(void* shader, void*, void* scene_info, void* mesh, void* view) {
  tessellation_set_mesh_trampolines[STAGE - 1u](shader, scene_info, mesh, view);
  RunAtBoundary("out of memory in the material SetMesh hooks", [&]() {
    NoteMeshParameters(STAGE, static_cast<const std::byte*>(shader) + TESSELLATION_MATERIAL_PARAMETERS_FIELD, shader, scene_info, mesh, view);
  });
}

// BatmanAC.exe's material pixel shader parameters' SetMesh(shader, scene info, mesh, view, backface), __thiscall, ret
// 14h: the pixel stage's copy of the SetMesh body. No replay reads the pixel stage, but its values are the same
// parameters' of the scene info.
using PixelSetMeshFunction = void(__thiscall*)(void*, void*, void*, void*, void*, std::uint32_t);
static PixelSetMeshFunction pixel_set_mesh_trampoline = nullptr;

static void __fastcall OnPixelSetMesh(void* parameters, void*, void* shader, void* scene_info, void* mesh, void* view, std::uint32_t backface) {
  pixel_set_mesh_trampoline(parameters, shader, scene_info, mesh, view, backface);
  RunAtBoundary("out of memory in the material SetMesh hooks", [&]() {
    NoteMeshParameters(PIXEL_STAGE, parameters, shader, scene_info, mesh, view);
  });
}

// BatmanAC.exe's material vertex, hull and domain shader parameters' Set(shader, render context), __thiscall, ret 8: the
// only caller of its stage's SetShader, which evaluates the stage's expression cache of the context's render proxy
// ([context]) and uploads it through the parameters' binding entries. A context without its cache flag (+0x10)
// evaluates into a temporary instead of the proxy's cache.
using MaterialSetFunction = void(__thiscall*)(void*, void*, void*);
static std::array<MaterialSetFunction, 3> material_set_trampolines = {};
using RenderContextWords = std::array<std::uint32_t, RENDER_CONTEXT_BYTES / sizeof(std::uint32_t)>;
// BatmanAC.exe's evaluation of a stage's uniform expressions into an expression cache (__thiscall on the cache:
// expressions, render context, FMaterial, force; ret 10h), which writes only that cache and GMalloc's heap, and GMalloc's
// free (cdecl, the pointer), with which a SetShader frees a temporary cache's arrays after evaluating into it.
using EvaluateExpressionsFunction = void(__thiscall*)(void*, const void*, const void*, const void*, std::uint32_t);
static EvaluateExpressionsFunction evaluate_expressions = nullptr;
using EngineFreeFunction = void(__cdecl*)(void*);
static EngineFreeFunction engine_free = nullptr;

// The float4 elements of an expression cache's scalar or vector array; throws std::bad_alloc.
static std::vector<float> CacheValues(const std::byte* cache, std::size_t array_field) {
  const auto* data = EngineField<const float*>(cache, array_field);
  const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(cache, array_field + ENGINE_ARRAY_COUNT_FIELD), 0));
  return (data == nullptr ? std::vector<float>() : std::vector<float>(data, data + (count * 4u)));
}

// The last material Set of each stage on this thread: the next DrawMesh's, whose binding entries its draws read, and in a
// player render the proxy's cache values it uploaded (null when it evaluated into a temporary).
struct MaterialSetCall {
  std::uintptr_t proxy = 0u;
  const void* parameters = nullptr;
  std::uint64_t frame = UINT64_MAX;
  RenderContextWords context = {};
  std::shared_ptr<const MaterialValues> values;
};
static thread_local std::array<MaterialSetCall, 3> material_set_calls;

// The vtables of the material render proxies whose last render the proxy record keeps: the MaterialInstanceConstant and
// MaterialInstanceTimeVarying resources and the UMaterial default instance, each stored only by its constructor.
static std::array<std::uintptr_t, 3> kept_proxy_vtables = {};

// BatmanAC.exe's FMaterial::MaterialModifiesMeshPosition, __thiscall without stack arguments: 1 when the material's world
// position offset input is connected or the material is used with tessellation, else 0.
using ModifiesMeshPositionFunction = std::uint32_t(__thiscall*)(const void*);
static ModifiesMeshPositionFunction modifies_mesh_position = nullptr;

static bool KeptProxy(std::uintptr_t proxy) {
  return std::ranges::find(kept_proxy_vtables, EngineField<std::uintptr_t>(reinterpret_cast<const void*>(proxy), VTABLE_FIELD)) != kept_proxy_vtables.end();
}

template <std::size_t STAGE>
static void __fastcall OnMaterialSet(void* parameters, void*, void* shader, void* context) {
  material_set_trampolines[STAGE](parameters, shader, context);
  RunAtBoundary("out of memory in the material Set hooks", [&]() {
    const auto proxy = EngineField<std::uintptr_t>(context, RENDER_CONTEXT_PROXY_FIELD);
    const std::uint64_t frame = resolve_state.player_render;
    material_set_calls[STAGE] = {.proxy = proxy, .parameters = parameters, .frame = frame, .context = EngineField<RenderContextWords>(context, 0u)};
    if (!aa_resolving.load() || render_bracket.render != SceneRender::PLAYER) return;
    // The shader map the proxy resolves to, kept with the values: the binding entries index them.
    const auto* proxy_object = reinterpret_cast<const void*>(proxy);
    const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy_object, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
    const void* material = get_material(proxy_object);
    const auto* cache = reinterpret_cast<const std::byte*>(proxy) + MATERIAL_CACHE_FIELDS[STAGE];
    // A Set that evaluated into a temporary keeps no values: the draws after it read the temporary's.
    if (EngineField<std::uint32_t>(context, RENDER_CONTEXT_CACHED_FIELD) != 0u) {
      material_set_calls[STAGE].values = std::make_shared<const MaterialValues>(MaterialValues{
          .frame = frame,
          .shader_map = EngineField<std::uintptr_t>(material, MATERIAL_SHADER_MAP_FIELD),
          .scalars = CacheValues(cache, CACHE_SCALARS_FIELD),
          .vectors = CacheValues(cache, CACHE_VECTORS_FIELD),
      });
    } else {
#ifndef NDEBUG
      ++resolve_state.temporary_material_sets;
#endif
    }
  });
}

// BatmanAC.exe's material render proxy expression cache destructor, __thiscall on the proxy's cache member: the proxy's
// record goes with it, so a later proxy at the same address never reads it, and the render thread erases the proxy's
// entries in the scene infos' records.
static DestroyObjectFunction release_material_proxy_cache_trampoline = nullptr;

static void __fastcall OnReleaseMaterialProxyCache(void* cache, void*) {
  const auto* proxy = static_cast<const std::byte*>(cache) - MATERIAL_PROXY_CACHE_FIELD;
  {
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.records.erase(reinterpret_cast<std::uintptr_t>(proxy));
    proxy_material_records.written_renders.erase(reinterpret_cast<std::uintptr_t>(proxy));
  }
  RunAtBoundary("out of memory in the engine object end hooks", [&]() {
    const std::unique_lock lock(ended_objects.mutex);
    QueueEnd(&ended_objects.material_proxies, proxy);
  });
  release_material_proxy_cache_trampoline(cache);
}

using GetMaterialResourceFunction = const void*(__thiscall*)(const void*, std::uint32_t);
using UsedWithDecalsFunction = std::uint32_t(__thiscall*)(const void*);

// GEngine's UnselectedMaterialColor bytes; a write racing the read only reads as a change.
static std::array<std::uint32_t, 4> UnselectedMaterialColor() {
  const auto* engine = EngineField<const void*>(reinterpret_cast<const void*>(game_image), ENGINE_OFFSET);
  return EngineField<std::array<std::uint32_t, 4>>(engine, UNSELECTED_MATERIAL_COLOR_FIELD);
}

// Whether every input of the proxy's values in the stage held between last player render and this one, or every input
// but the render context's times: the stage reads no flipbook; no writer of what the proxy resolves to is running, and
// along GetMaterial's own chain (each link's FMaterial while it has no shader map, then its fallback's render proxy) no
// MaterialInstance, FMaterial or shader map it reads carries a writer stamp of this render or last render; and along the
// chain the engine's Get*Value calls follow (a MaterialInstance resource, then its parent's render proxy, up to a UMaterial
// default instance) no MaterialInstance resource took a parameter or parent command. A stage reading Time or RealTime, or
// a MaterialInstanceTimeVarying resource of the chain holding an over-time curve, changed in its times only. The caller
// holds material_writers.mutex shared.
[[nodiscard]] static UnchangedMaterial MaterialInputsSinceLastRender(std::uintptr_t proxy, std::size_t stage) {
  if (material_writers.in_flight != 0u) return UnchangedMaterial::RESOLUTION_WRITTEN;
  const std::uint64_t frame = resolve_state.player_render;
  const auto* proxy_object = reinterpret_cast<const void*>(proxy);
  const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy_object, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
  const void* material = get_material(proxy_object);
  const auto time_reads = resolve_state.material_time_reads.find(reinterpret_cast<std::uintptr_t>(material));
  if (time_reads == resolve_state.material_time_reads.end()) return UnchangedMaterial::TIME_READS_UNREAD;
  const auto& [read_material, reads] = *time_reads;
  if (reads.frame != frame || reads.shader_map != EngineField<const void*>(material, MATERIAL_SHADER_MAP_FIELD)) return UnchangedMaterial::TIME_READS_UNREAD;
  if (reads.reads_flip_book[stage]) return UnchangedMaterial::READS_FLIP_BOOK;
  if (!RenderingThreadedThroughLastRender(frame)) return UnchangedMaterial::RENDERING_NOT_THREADED;
  // A MaterialInstanceTimeVarying over-time map (TMap) with an allocated entry whose curve has points: elements at +0x0,
  // allocation bits inline at +0xC or at +0x1C when set, their count at +0x20, each entry's data at +0x8.
  auto holds_curve = [](const std::byte* map, std::size_t entry_bytes, std::size_t point_count_field) {
    const auto* elements = EngineField<const std::byte*>(map, OVER_TIME_MAP_ELEMENTS_FIELD);
    const auto* heap_bits = EngineField<const std::uint32_t*>(map, OVER_TIME_MAP_HEAP_BITS_FIELD);
    const auto* bits = (heap_bits != nullptr ? heap_bits : reinterpret_cast<const std::uint32_t*>(map + OVER_TIME_MAP_INLINE_BITS_FIELD));
    const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(map, OVER_TIME_MAP_COUNT_FIELD), 0));
    for (std::size_t element = 0u; element < count; ++element) {
      if ((bits[element / 32u] & (1u << (element % 32u))) == 0u) continue;
      if (EngineField<std::int32_t>(elements + (element * entry_bytes) + OVER_TIME_MAP_ENTRY_DATA_FIELD, point_count_field) > 0) return true;
    }
    return false;
  };
  auto render_proxy = [](const void* material_interface, std::uint32_t selected, std::uint32_t hovered) {
    const auto get_render_proxy = EngineField<GetRenderProxyFunction>(EngineField<const void*>(material_interface, VTABLE_FIELD), GET_RENDER_PROXY_SLOT);
    return get_render_proxy(material_interface, selected, hovered);
  };
  const auto* engine = EngineField<const void*>(reinterpret_cast<const void*>(game_image), ENGINE_OFFSET);
  const auto platform = EngineField<std::uint32_t>(reinterpret_cast<const void*>(game_image), MATERIAL_PLATFORM_OFFSET);
  const std::shared_lock lock(proxy_material_records.mutex);
  auto stamped_recently = [&](const void* object) {
    const std::uint64_t stamp = ResolutionStamp(object);
    return stamp != UINT64_MAX && stamp + 1u >= frame;
  };
  for (const void* link = proxy_object;;) {
    const auto vtable = EngineField<std::uintptr_t>(link, VTABLE_FIELD);
    const bool default_instance = vtable == kept_proxy_vtables[2];
    if (!default_instance && vtable != kept_proxy_vtables[0] && vtable != kept_proxy_vtables[1]) return UnchangedMaterial::OTHER_PROXY_KIND;
    const void* instance = nullptr;
    const void* link_material = nullptr;
    if (default_instance) {
      const auto* default_material = EngineField<const void*>(link, MATERIAL_PROXY_MATERIAL_FIELD);
      const auto get_material_resource = EngineField<GetMaterialResourceFunction>(EngineField<const void*>(default_material, VTABLE_FIELD), GET_MATERIAL_RESOURCE_SLOT);
      link_material = get_material_resource(default_material, platform);
    } else {
      instance = EngineField<const void*>(link, INSTANCE_PROXY_INSTANCE_FIELD);
      link_material = EngineField<const void*>(instance, INSTANCE_STATIC_PERMUTATION_FIELD + (platform * sizeof(std::uintptr_t)));
    }
    const void* link_shader_map = (link_material != nullptr ? EngineField<const void*>(link_material, MATERIAL_SHADER_MAP_FIELD) : nullptr);
    if (stamped_recently(instance) || stamped_recently(link_material) || stamped_recently(link_shader_map)) return UnchangedMaterial::RESOLUTION_WRITTEN;
    if (link_shader_map != nullptr) break;
    if (default_instance) {
      std::size_t fallback_field = ENGINE_DEFAULT_MATERIAL_FIELD;
      if (link_material != nullptr) {
        const auto used_with_decals = EngineField<UsedWithDecalsFunction>(EngineField<const void*>(link_material, VTABLE_FIELD), MATERIAL_USED_WITH_DECALS_SLOT);
        if (used_with_decals(link_material) != 0u) {
          fallback_field = ENGINE_DEFAULT_DECAL_MATERIAL_FIELD;
        }
      }
      link = render_proxy(EngineField<const void*>(engine, fallback_field), EngineField<std::uint32_t>(link, DEFAULT_INSTANCE_SELECTED_FIELD),
                          EngineField<std::uint32_t>(link, DEFAULT_INSTANCE_HOVERED_FIELD));
    } else {
      const bool static_permutation = (EngineField<std::uint32_t>(instance, INSTANCE_STATIC_PERMUTATION_FLAGS_FIELD) & 1u) != 0u;
      const void* fallback = (static_permutation ? EngineField<const void*>(engine, ENGINE_DEFAULT_MATERIAL_FIELD) : EngineField<const void*>(link, MATERIAL_INSTANCE_PARENT_FIELD));
      link = render_proxy(fallback, EngineField<std::uint32_t>(link, MATERIAL_INSTANCE_SELECTED_FIELD), EngineField<std::uint32_t>(link, MATERIAL_INSTANCE_HOVERED_FIELD));
    }
  }
  bool curve_over_time = false;
  auto inputs_held = [&]() { return (reads.reads_time[stage] || curve_over_time ? UnchangedMaterial::TIME_ONLY : UnchangedMaterial::UNCHANGED); };
  for (const void* link = proxy_object; link != nullptr;) {
    const auto vtable = EngineField<std::uintptr_t>(link, VTABLE_FIELD);
    if (vtable == kept_proxy_vtables[2]) {
      const bool selection_colors = EngineField<std::uint32_t>(reinterpret_cast<const void*>(game_image), SELECTION_COLORS_OFFSET) != 0u;
      const ColorAtPlayerRender& last_color = resolve_state.unselected_material_colors[(frame & 1u) ^ 1u];
      const bool color_changed = last_color.frame + 1u != frame || last_color.color != UnselectedMaterialColor();
      return (selection_colors || color_changed ? UnchangedMaterial::SELECTION_COLORS : inputs_held());
    }
    if (vtable != kept_proxy_vtables[0] && vtable != kept_proxy_vtables[1]) return UnchangedMaterial::OTHER_PROXY_KIND;
    if (const auto written = proxy_material_records.written_renders.find(reinterpret_cast<std::uintptr_t>(link)); written != proxy_material_records.written_renders.end()) {
      const auto& [resource, written_render] = *written;
      if (written_render == frame) return UnchangedMaterial::INSTANCE_WRITTEN;
    }
    const auto* resource_bytes = static_cast<const std::byte*>(link);
    if (vtable == kept_proxy_vtables[1] && (holds_curve(resource_bytes + TIME_VARYING_SCALAR_MAP_FIELD, TIME_VARYING_SCALAR_ENTRY_BYTES, TIME_VARYING_SCALAR_POINT_COUNT_FIELD) || holds_curve(resource_bytes + TIME_VARYING_VECTOR_MAP_FIELD, TIME_VARYING_VECTOR_ENTRY_BYTES, TIME_VARYING_VECTOR_POINT_COUNT_FIELD))) {
      curve_over_time = true;
    }
    const auto* parent = EngineField<const void*>(link, MATERIAL_INSTANCE_PARENT_FIELD);
    if (parent == nullptr) return inputs_held();
    link = render_proxy(parent, EngineField<std::uint32_t>(link, MATERIAL_INSTANCE_SELECTED_FIELD), EngineField<std::uint32_t>(link, MATERIAL_INSTANCE_HOVERED_FIELD));
  }
  return UnchangedMaterial::OTHER_PROXY_KIND;
}

#ifndef NDEBUG
// What this thread's last LastDrawnMaterialValues call found of the inputs of a proxy drawn in no scene info's stage and
// pass last render (COUNT: not tested).
static thread_local UnchangedMaterial unchanged_material_tried = UnchangedMaterial::COUNT;
// Why this thread's last LastDrawnMaterialValues call gave none.
static thread_local LastDrawnMiss last_drawn_miss = LastDrawnMiss::COUNT;
// For NOT_DRAWN_LAST_RENDER: renders between the entry's draw in last render's parity and this render.
static thread_local std::uint64_t last_drawn_gap = 0u;
// The scene info's miss that sent this thread's last LastDrawnMaterialValues call to the proxy's last render (COUNT:
// none did).
static thread_local LastDrawnMiss last_drawn_proxy_tried = LastDrawnMiss::COUNT;
#endif

// Last render's values of a material Set that a draw of the scene info with the proxy read in the stage and pass. Where
// the scene info has none from last render (not recorded, not drawn then, or drawn without running the stage), the
// values a draw of any scene info with the proxy read in the stage and pass last render; where no such draw ran, this
// render's values of the stage's Set (set_call, the draw's) while none of their inputs changed between the two renders,
// or the engine's evaluation of the stage with the Set's render context at last render's times while only the times
// changed. Null without one, where that Set evaluated into a temporary, or where last render's draws read different
// values.
static const MaterialValues* LastDrawnMaterialValues(std::uintptr_t scene_info, std::uintptr_t proxy, std::size_t stage, std::optional<MeshPass> pass,
                                                     const MaterialSetCall& set_call) {
#ifndef NDEBUG
  last_drawn_proxy_tried = LastDrawnMiss::COUNT;
  unchanged_material_tried = UnchangedMaterial::COUNT;
#endif
  auto none = []([[maybe_unused]] LastDrawnMiss miss) -> const MaterialValues* {
#ifndef NDEBUG
    last_drawn_miss = miss;
#endif
    return nullptr;
  };
  if (LastRenderHistoryLost()) return none(LastDrawnMiss::HISTORY_LOST);
  const std::uint64_t frame = resolve_state.player_render;
  const auto previous_parity = static_cast<std::size_t>((frame - 1u) & 1u);
  // The engine's evaluation of the stage into a temporary cache, as a SetShader does for a context without its cache
  // flag, with the Set's context at last render's times; only for a Set at this render's times, once per render for the
  // proxy and stage. The temporary's arrays are freed as the SetShader frees them. The caller holds
  // material_writers.mutex shared since MaterialInputsSinceLastRender found every input but the times unchanged.
  auto at_last_times = [&]() -> std::pair<const MaterialValues*, UnchangedMaterial> {
    const TimesAtPlayerRender& current_times = resolve_state.render_times[frame & 1u];
    const TimesAtPlayerRender& last_times = resolve_state.render_times[(frame & 1u) ^ 1u];
    if (current_times.frame != frame || last_times.frame + 1u != frame) return {nullptr, UnchangedMaterial::LAST_TIMES_NOT_RECORDED};
    RenderContextWords context = set_call.context;
    std::uint32_t& time = context[RENDER_CONTEXT_TIME_FIELD / sizeof(std::uint32_t)];
    std::uint32_t& real_time = context[RENDER_CONTEXT_REAL_TIME_FIELD / sizeof(std::uint32_t)];
    if (time != current_times.times[0] || real_time != current_times.times[1]) return {nullptr, UnchangedMaterial::SET_NOT_AT_RENDER_TIMES};
    time = last_times.times[0];
    real_time = last_times.times[1];
    const auto* proxy_object = reinterpret_cast<const void*>(proxy);
    const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy_object, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
    const void* material = get_material(proxy_object);
    const auto* shader_map = EngineField<const std::byte*>(material, MATERIAL_SHADER_MAP_FIELD);
    std::array<std::uint32_t, EXPRESSION_CACHE_BYTES / sizeof(std::uint32_t)> temporary = {UINT32_MAX};
    LastTimesValues& kept = resolve_state.last_times_values[(static_cast<std::uint64_t>(proxy) * 4u) + stage];
    if (kept.frame != frame || kept.values == nullptr || kept.values->shader_map != reinterpret_cast<std::uintptr_t>(shader_map)) {
      evaluate_expressions(temporary.data(), shader_map + STAGE_EXPRESSIONS_FIELDS[stage], context.data(), material, 1u);
      const auto* temporary_bytes = reinterpret_cast<const std::byte*>(temporary.data());
      kept.values = std::make_shared<const MaterialValues>(MaterialValues{
          .frame = frame,
          .shader_map = reinterpret_cast<std::uintptr_t>(shader_map),
          .scalars = CacheValues(temporary_bytes, CACHE_SCALARS_FIELD),
          .vectors = CacheValues(temporary_bytes, CACHE_VECTORS_FIELD),
      });
      kept.frame = frame;
    }
    for (const std::size_t array_field : {CACHE_TEXTURES_FIELD, CACHE_VECTORS_FIELD, CACHE_SCALARS_FIELD}) {
      if (void* const data = EngineField<void*>(temporary.data(), array_field); data != nullptr) {
        engine_free(data);
      }
    }
    return {kept.values.get(), UnchangedMaterial::EVALUATED_AT_LAST_TIMES};
  };
  auto find_entry = [&](const std::vector<DrawnMaterialValues>& entries) -> const DrawnMaterialValues* {
    const auto entry = std::ranges::find_if(entries, [&](const DrawnMaterialValues& drawn) {
      return drawn.proxy == proxy && drawn.stage == stage && drawn.pass == pass;
    });
    return (entry == entries.end() ? nullptr : &*entry);
  };
  // The proxy's record is erased only by the proxy's release, which the engine does not run while a draw uses the proxy:
  // the values stay valid after the lock.
  auto from_proxy = [&]([[maybe_unused]] LastDrawnMiss scene_info_miss) -> const MaterialValues* {
#ifndef NDEBUG
    last_drawn_proxy_tried = scene_info_miss;
#endif
    if (!KeptProxy(proxy)) return none(LastDrawnMiss::PROXY_KIND_NOT_KEPT);
    const MaterialValues* recorded = nullptr;
    {
      const std::shared_lock lock(proxy_material_records.mutex);
      if (const auto kept = proxy_material_records.records.find(proxy); kept != proxy_material_records.records.end()) {
        const auto& [kept_proxy, proxy_entries] = *kept;
        if (const DrawnMaterialValues* const entry = find_entry(proxy_entries); entry != nullptr && entry->frames[previous_parity] + 1u == frame) {
          if (entry->ambiguous[previous_parity] || entry->values[previous_parity] == nullptr) return none(LastDrawnMiss::PROXY_AMBIGUOUS);
          if (entry->values[previous_parity]->shader_map != set_call.values->shader_map) return none(LastDrawnMiss::SHADER_MAP_CHANGED);
          recorded = entry->values[previous_parity].get();
        }
      }
    }
    if (recorded != nullptr) {
      return recorded;
    }
    const std::shared_lock writers_lock(material_writers.mutex);
    UnchangedMaterial unchanged = MaterialInputsSinceLastRender(proxy, stage);
    const MaterialValues* values = (unchanged == UnchangedMaterial::UNCHANGED ? set_call.values.get() : nullptr);
    if (unchanged == UnchangedMaterial::TIME_ONLY) {
      std::tie(values, unchanged) = at_last_times();
    }
#ifndef NDEBUG
    unchanged_material_tried = unchanged;
#endif
    if (values == nullptr) return none(LastDrawnMiss::PROXY_NOT_DRAWN_LAST_RENDER);
#ifndef NDEBUG
    last_drawn_proxy_tried = LastDrawnMiss::COUNT;
#endif
    return values;
  };
  const auto drawn = resolve_state.drawn_material_values.find(scene_info);
  if (drawn == resolve_state.drawn_material_values.end()) return from_proxy(LastDrawnMiss::SCENE_INFO_NOT_RECORDED);
  const auto& [drawn_scene_info, entries] = *drawn;
  const DrawnMaterialValues* const entry = find_entry(entries);
  if (entry == nullptr) {
    const bool proxy_recorded = std::ranges::any_of(entries, [&](const DrawnMaterialValues& drawn_entry) { return drawn_entry.proxy == proxy; });
    return from_proxy((proxy_recorded ? LastDrawnMiss::PASS_NOT_RECORDED : LastDrawnMiss::PROXY_NOT_RECORDED));
  }
  if (entry->frames[previous_parity] + 1u != frame) {
#ifndef NDEBUG
    last_drawn_gap = (entry->frames[previous_parity] == UINT64_MAX ? 0u : frame - entry->frames[previous_parity]);
#endif
    return from_proxy(LastDrawnMiss::NOT_DRAWN_LAST_RENDER);
  }
  if (entry->ambiguous[previous_parity]) return none(LastDrawnMiss::AMBIGUOUS);
  if (entry->values[previous_parity] == nullptr) return none(LastDrawnMiss::NO_SET_IN_RUN_STAGE);
  if (entry->values[previous_parity]->shader_map != set_call.values->shader_map) return none(LastDrawnMiss::SHADER_MAP_CHANGED);
  return entry->values[previous_parity].get();
}


// Whether the engine animates a material draw's vertices in its shaders: its material modifies mesh positions, and an
// expression of a stage the draw runs (the vertex stage, and the hull and domain stages when tessellated) reads the
// engine's time or a flipbook, a value that stage's binding entries upload this render differs from what last render's draw of the
// scene info in the pass read, or a value the stage's material SetMesh writes for the scene info differs from last
// render's. A stage without both renders' values, or a material whose expressions cannot be read (or a writer of it is
// running), is not known to hold still and counts as animated. mesh is the draw's mesh element (0: not set up for the
// draw), static_element whether a static draw list draws it.
[[nodiscard]] static bool ShaderAnimatedDraw(std::uintptr_t material_proxy, std::uintptr_t scene_info, std::uintptr_t mesh, bool static_element,
                                             std::optional<MeshPass> pass, bool tessellated) {
  auto decided = []([[maybe_unused]] AnimatedReason reason, [[maybe_unused]] std::size_t stage, bool animated) {
    return animated;
  };
  // Held through the expression walk; released before the material history lookups, which take it themselves.
  std::shared_lock writers_lock(material_writers.mutex);
  if (material_writers.in_flight != 0u) return decided(AnimatedReason::EXPRESSIONS_UNREAD, 3u, true);
  const auto* proxy = reinterpret_cast<const void*>(material_proxy);
  const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
  const void* material = get_material(proxy);
  if (modifies_mesh_position(material) == 0u) return decided(AnimatedReason::NO_MESH_POSITION_CHANGE, 3u, false);
  const std::uint64_t frame = resolve_state.player_render;
  const std::size_t stages = (tessellated ? 3u : 1u);
  const auto* shader_map = EngineField<const std::byte*>(material, MATERIAL_SHADER_MAP_FIELD);
  std::array<const void*, 6> arrays = {};
  for (std::size_t stage = 0u; stage < STAGE_EXPRESSIONS_FIELDS.size(); ++stage) {
    arrays[stage * 2u] = EngineField<const void*>(shader_map, STAGE_EXPRESSIONS_FIELDS[stage]);
    arrays[(stage * 2u) + 1u] = EngineField<const void*>(shader_map, STAGE_EXPRESSIONS_FIELDS[stage] + UNIFORM_EXPRESSIONS_SCALARS_FIELD);
  }
  MaterialTimeReads& time_reads = resolve_state.material_time_reads[reinterpret_cast<std::uintptr_t>(material)];
  const std::array<std::uint64_t, 2> stamps = [&]() {
    const std::shared_lock lock(proxy_material_records.mutex);
    return std::array{ResolutionStamp(material), ResolutionStamp(shader_map)};
  }();
  const bool stamped_since_walk = std::ranges::any_of(stamps, [&](std::uint64_t stamp) { return stamp != UINT64_MAX && stamp >= time_reads.walk_frame; });
  // Stamps live two renders: a walk last used before that cannot be compared with the stamps written since.
  const bool walk_outlived_stamps = time_reads.frame == UINT64_MAX || time_reads.frame + 2u < frame;
  if (time_reads.shader_map != shader_map || time_reads.arrays != arrays || time_reads.stamps != stamps || stamped_since_walk || walk_outlived_stamps) {
    // Reused from draw to draw on the render thread.
    static std::vector<const void*> pending(0u);
    time_reads.shader_map = nullptr;
    for (std::size_t stage = 0u; stage < STAGE_EXPRESSIONS_FIELDS.size(); ++stage) {
      const auto [reads_time, reads_flip_book] = ExpressionsReadEngineTime(shader_map + STAGE_EXPRESSIONS_FIELDS[stage], &pending);
      time_reads.reads_time[stage] = reads_time;
      time_reads.reads_flip_book[stage] = reads_flip_book;
    }
    time_reads.shader_map = shader_map;
    time_reads.arrays = arrays;
    time_reads.stamps = stamps;
    time_reads.walk_frame = frame;
  }
  time_reads.frame = frame;
  for (std::size_t stage = 0u; stage < stages; ++stage) {
    if (time_reads.reads_time[stage] || time_reads.reads_flip_book[stage]) return decided(AnimatedReason::READS_TIME, stage, true);
  }
  writers_lock.unlock();
  for (std::size_t stage = 0u; stage < stages; ++stage) {
    const MaterialSetCall& set_call = material_set_calls[stage];
    if (set_call.proxy != material_proxy || set_call.frame != frame || set_call.values == nullptr) return decided(AnimatedReason::NO_SET_THIS_RENDER, stage, true);
    const MaterialValues* const last_values = LastDrawnMaterialValues(scene_info, material_proxy, stage, pass, set_call);
#ifndef NDEBUG
    if (unchanged_material_tried != UnchangedMaterial::COUNT) {
      ++resolve_state.unchanged_materials[static_cast<std::size_t>(unchanged_material_tried)];
    }
#endif
    if (last_values == nullptr) {
      return decided(AnimatedReason::NO_LAST_VALUES, stage, true);
    }
    auto values_changed = [&]() {
#ifndef NDEBUG
      const std::shared_lock check_lock(material_writers.mutex);
      if (last_values != set_call.values.get() && MaterialInputsSinceLastRender(material_proxy, stage) == UnchangedMaterial::UNCHANGED) {
        ++resolve_state.unchanged_material_value_changes;
      }
#endif
      return decided(AnimatedReason::VALUES_CHANGED, stage, true);
    };
    for (const auto& [entries_field, current_elements, last_elements] :
         {std::tuple{MATERIAL_SCALAR_ENTRIES_FIELD, std::span<const float>(set_call.values->scalars), std::span<const float>(last_values->scalars)},
          std::tuple{MATERIAL_VECTOR_ENTRIES_FIELD, std::span<const float>(set_call.values->vectors), std::span<const float>(last_values->vectors)}}) {
      const auto* entries = EngineField<const std::byte*>(set_call.parameters, entries_field);
      const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(set_call.parameters, entries_field + ENGINE_ARRAY_COUNT_FIELD), 0));
      for (std::size_t entry = 0u; entry < count; ++entry) {
        const std::byte* binding = entries + (entry * MATERIAL_ENTRY_BYTES);
        const std::size_t element_float = static_cast<std::size_t>(EngineField<std::uint32_t>(binding, MATERIAL_ENTRY_ELEMENT_FIELD)) * 4u;
        const std::size_t floats = std::min<std::size_t>(EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_COUNT_FIELD), 16u) / sizeof(float);
        if (element_float + floats > current_elements.size() || element_float + floats > last_elements.size()) return values_changed();
        if (floats != 0u && std::memcmp(current_elements.data() + element_float, last_elements.data() + element_float, floats * sizeof(float)) != 0) {
          return values_changed();
        }
      }
    }
  }
  // With a null scene info the SetMesh body writes no parameter.
  if (scene_info == 0u) return decided(AnimatedReason::HOLDS_STILL, 3u, false);
  for (std::size_t stage = 0u; stage < stages; ++stage) {
    const MeshParameterCall& mesh_call = mesh_parameter_calls[stage];
    if (mesh_call.scene_info != scene_info || mesh_call.frame != frame) return decided(AnimatedReason::NO_SET_MESH_THIS_RENDER, stage, true);
    for (std::size_t parameter = 0u; parameter < MESH_PARAMETER_BYTES.size(); ++parameter) {
      const std::byte* const record = static_cast<const std::byte*>(mesh_call.parameters) + MESH_PARAMETERS_FIELD + (parameter * SHADER_PARAMETER_BYTES);
      if (EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD) == 0u) continue;
      const auto value = resolve_state.mesh_parameter_values.find((static_cast<std::uint64_t>(scene_info) * 8u) + parameter);
      if (value == resolve_state.mesh_parameter_values.end()) return decided(AnimatedReason::SET_MESH_CHANGED, stage, true);
      const auto& [value_key, values_by_parity] = *value;
      const MeshParameterValue& current_value = values_by_parity[frame & 1u];
      const MeshParameterValue& last_value = values_by_parity[(frame & 1u) ^ 1u];
      const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), MESH_PARAMETER_BYTES[parameter]);
      // An orientation is the mesh element's: last render's record is taken only for the same static draw-list element.
      const bool recorded_last_render = last_value.frame + 1u == frame
                                        && (parameter != OBJECT_ORIENTATION_PARAMETER || (static_element && mesh != 0u && last_value.mesh == mesh));
      if (current_value.frame != frame || current_value.agreed_bytes < bytes || (recorded_last_render && (LastRenderHistoryLost() || last_value.agreed_bytes < bytes))) {
        return decided(AnimatedReason::SET_MESH_CHANGED, stage, true);
      }
      const float* last_values = (recorded_last_render ? last_value.values.data() : UnrecordedSetMeshParameter(scene_info, (static_element ? mesh : 0u), parameter, current_value, bytes, frame).values);
      if (last_values == nullptr || std::memcmp(current_value.values.data(), last_values, bytes) != 0) return decided(AnimatedReason::SET_MESH_CHANGED, stage, true);
    }
  }
  return decided(AnimatedReason::HOLDS_STILL, 3u, false);
}

// Slots a draw's last frame rebuilds from its material's history: not the per-view buffers (VS b1,
// PER_VIEW_STAGE_SLOTS), the object constants (VS b7), the bones (VS b3) or the slot 10 buffer (its depth priority
// group's fill), which have their own sources.
static bool MaterialHistorySlot(std::size_t stage, UINT slot) {
  if (slot == 10u) return false;
  if (stage == 0u) return slot != 1u && slot != 3u && slot != 7u;
  return std::ranges::find(PER_VIEW_STAGE_SLOTS, std::pair<std::size_t, UINT>(stage, slot)) == PER_VIEW_STAGE_SLOTS.end();
}

// A mesh's LocalToWorld last frame, as the engine holds it: without the engine's transform update or re-attach since
// the last player render, this frame's mesh LocalToWorld; else its proxy's before the update or re-attach, when the
// proxy (+0x10) is this frame's mesh LocalToWorld. None without one, for a primitive shown nowhere last frame, and for
// a mesh particle, whose LocalToWorld is its own. A rope draw replaying a build keeps this frame's: the engine draws
// every rope build with the identity matrix, whatever its proxy's transform.
[[nodiscard]] static std::optional<std::array<float, 16>> PreviousMeshLocalToWorld(const MarkedDraw& marked) {
  if (!marked.material_setup || marked.scene_info == 0u || marked.shown_nowhere_last_frame || marked.particle_setup || !marked.mesh_transform_setup) return std::nullopt;
  std::array<float, 16> local_to_world = next_mesh_transform.local_to_world;
  if (marked.moved_transform != nullptr && !marked.replays_rope_build) {
    const auto* proxy = EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD);
    if (local_to_world != EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD)) return std::nullopt;
    local_to_world = *marked.moved_transform->before;
  }
  return local_to_world;
}

// Last frame's values of a slot the engine sets parameters in (MaterialHistorySlot): the primitive section's own rows
// of last frame when it was drawn with the same shaders; otherwise this frame's RHI copy with the rows the stage's
// material binding entries upload set to last render's values of the draw's material proxy. A skinned draw's
// LocalToWorld keeps this frame's: its palette carries the move. for_draw is false for the Debug rebuild check, which
// tests the material's values and counts nothing.
[[nodiscard]] static std::optional<std::vector<float>> RebuildLastFrameConstants(const MarkedDraw& marked, std::uint64_t primitive_key, std::uint64_t index_lifetime,
                                                                                 std::size_t stage, UINT slot, std::span<const float> current, bool for_draw) {
  const std::uint64_t frame = resolve_state.player_render;
  const std::uint32_t previous_parity = static_cast<std::uint32_t>((frame - 1u) & 1u);
  const auto stage_slot = static_cast<std::uint32_t>(stage * 16u + slot);
  const std::optional<std::vector<float>> rebuilt_rows = [&]() -> std::optional<std::vector<float>> {
    if (const auto own = resolve_state.primitive_constants.find(primitive_key); for_draw && marked.material_setup && marked.scene_info != 0u && !marked.added_since_last_render && own != resolve_state.primitive_constants.end()) {
      const auto& [own_key, own_history] = *own;
      if (const auto last = own_history.rows[previous_parity].find(stage_slot);
          own_history.frames[previous_parity] + 1u == frame && own_history.index_lifetimes[previous_parity] == index_lifetime && last != own_history.rows[previous_parity].end()) {
        const auto& [last_key, last_rows] = *last;
        std::vector<float> rebuilt(current.begin(), current.end());
        std::copy_n(last_rows.begin(), std::min(last_rows.size(), rebuilt.size()), rebuilt.begin());
#ifndef NDEBUG
        ++resolve_state.rebuild_sources[0];
#endif
        return rebuilt;
      }
    }
    auto missing = [&]([[maybe_unused]] std::size_t reason) -> std::optional<std::vector<float>> {
#ifndef NDEBUG
      resolve_state.material_history_misses[reason] += (for_draw ? 1u : 0u);
      if (for_draw && reason == 1u) {
        const LastDrawnMiss last_drawn = (material_set_calls[stage].values == nullptr ? LastDrawnMiss::TEMPORARY_THIS_RENDER : last_drawn_miss);
        ++resolve_state.last_drawn_misses[static_cast<std::size_t>(last_drawn)];
      }
      // The scene info's draws last render, for a draw whose material values of last render are missing after the
      // proxy's last render was tried, or whose SetMesh values are.
      const bool not_drawn = reason == 1u && last_drawn_proxy_tried != LastDrawnMiss::COUNT;
      if (for_draw && marked.scene_info != 0u && (not_drawn || reason == 4u)) {
        NotDrawnLastRenderNote note = {.miss = (not_drawn ? last_drawn_proxy_tried : LastDrawnMiss::COUNT),
                                       .proxy_miss = (not_drawn ? last_drawn_miss : LastDrawnMiss::COUNT),
                                       .renders_since_recorded = static_cast<std::uint8_t>(
                                           (not_drawn && last_drawn_proxy_tried == LastDrawnMiss::NOT_DRAWN_LAST_RENDER ? std::min<std::uint64_t>(last_drawn_gap, 255u) : 0u)),
                                       .pass = static_cast<std::uint16_t>(mesh_bracket.pass.has_value() ? static_cast<std::size_t>(*mesh_bracket.pass) : 15u)};
        if (reason == 4u) {
          const auto* scene_info_object = reinterpret_cast<const void*>(marked.scene_info);
          const auto proxy = EngineField<std::uintptr_t>(scene_info_object, SCENE_INFO_PROXY_FIELD);
          note.foliage_proxy_vtable = EngineField<std::uintptr_t>(reinterpret_cast<const void*>(proxy), VTABLE_FIELD);
          note.foliage_function = EngineField<std::uintptr_t>(reinterpret_cast<const void*>(note.foliage_proxy_vtable), PROXY_FOLIAGE_PARAMETERS_SLOT);
          note.wind_sources = EngineField<std::int32_t>(EngineField<const void*>(scene_info_object, SCENE_INFO_SCENE_FIELD), SCENE_WIND_SOURCE_COUNT_FIELD);
          if (const auto before = resolve_state.foliage_before_updates.find(proxy); before != resolve_state.foliage_before_updates.end()) {
            const auto& [updated_proxy, before_update] = *before;
            note.foliage_updated = before_update.frame == frame;
          }
        }
        if (const auto seen = resolve_state.scene_info_draws.find(marked.scene_info); seen != resolve_state.scene_info_draws.end()) {
          const auto& [seen_scene_info, draws] = *seen;
          if (draws.frames[previous_parity] + 1u == frame) {
            const auto this_pass_bit = static_cast<std::uint16_t>(1u << note.pass);
            if ((draws.recorded_passes[previous_parity] & this_pass_bit) != 0u) {
              note.last_render = 2u;
            } else if (draws.recorded_passes[previous_parity] != 0u) {
              note.last_render = 1u;
            } else {
              note.last_render = 3u;
            }
            note.unrecorded_reasons = draws.unrecorded_reasons[previous_parity];
            note.unrecorded_passes = draws.unrecorded_passes[previous_parity];
            note.last_occlusion = draws.occlusion[previous_parity];
          }
        }
        // The engine's LastVisibilityChangeTime takes the render's world time (family +0x1C) when the primitive was
        // relevant in no render within the last frame's delta.
        if (next_scene_info.view != 0u) {
          const auto* family = EngineField<const void*>(reinterpret_cast<const void*>(next_scene_info.view), VIEW_FAMILY_FIELD);
          note.relevant_after_gap = EngineField<float>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_LAST_VISIBILITY_CHANGE_TIME_FIELD) == EngineField<float>(family, FAMILY_WORLD_TIME_FIELD);
        }
        ++resolve_state.not_drawn_last_render_notes[note];
      }
#endif
      return std::nullopt;
    };
    auto missing_set_mesh = [&]([[maybe_unused]] std::size_t parameter) -> std::optional<std::vector<float>> {
#ifndef NDEBUG
      resolve_state.set_mesh_misses_by_parameter[parameter] += (for_draw ? 1u : 0u);
#endif
      return missing(4u);
    };
    // The stage's last material Set on this thread is the draw's: the engine sets a material's parameters before its
    // DrawMesh. Its binding entries in the slot take the values last render's draw of the scene info read; a stage
    // that binds none in the slot needs none.
    const MaterialSetCall& set_call = material_set_calls[stage];
    if (marked.material == 0u || set_call.proxy != marked.material || set_call.frame != frame) return missing(0u);
    std::vector<float> rebuilt(current.begin(), current.end());
    const MaterialValues* last_values = nullptr;
    for (const auto& [entries_field, scalars] : {std::pair{MATERIAL_SCALAR_ENTRIES_FIELD, true}, std::pair{MATERIAL_VECTOR_ENTRIES_FIELD, false}}) {
      const auto* entries = EngineField<const std::byte*>(set_call.parameters, entries_field);
      const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(set_call.parameters, entries_field + ENGINE_ARRAY_COUNT_FIELD), 0));
      for (std::size_t entry = 0u; entry < count; ++entry) {
        const std::byte* binding = entries + (entry * MATERIAL_ENTRY_BYTES);
        if (EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BUFFER_INDEX_FIELD) != slot) continue;
        // A Set that evaluated into a temporary this render leaves nothing to compare: the draw takes the mask.
        if (last_values == nullptr) {
          last_values = (set_call.values != nullptr ? LastDrawnMaterialValues(marked.scene_info, marked.material, stage, mesh_bracket.pass, set_call) : nullptr);
#ifndef NDEBUG
          // The evaluation outcomes close the UnchangedMaterial order.
          if (for_draw && set_call.values != nullptr && unchanged_material_tried >= UnchangedMaterial::EVALUATED_AT_LAST_TIMES
              && unchanged_material_tried < UnchangedMaterial::COUNT) {
            ++resolve_state.evaluated_stages[static_cast<std::size_t>(unchanged_material_tried)];
          }
#endif
          if (last_values == nullptr) return missing(1u);
#ifndef NDEBUG
          if (for_draw && last_drawn_proxy_tried != LastDrawnMiss::COUNT) {
            ++resolve_state.proxy_fallbacks[static_cast<std::size_t>(last_drawn_proxy_tried)];
          }
#endif
        }
        const std::span<const float> last_elements = (scalars ? std::span<const float>(last_values->scalars) : std::span<const float>(last_values->vectors));
        const std::size_t element_float = static_cast<std::size_t>(EngineField<std::uint32_t>(binding, MATERIAL_ENTRY_ELEMENT_FIELD)) * 4u;
        const std::size_t first_float = EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
        const std::size_t floats = std::min<std::size_t>(EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_COUNT_FIELD), 16u) / sizeof(float);
        if (element_float + floats > last_elements.size() || first_float + floats > rebuilt.size()) return missing(2u);
        std::copy_n(last_elements.begin() + static_cast<std::ptrdiff_t>(element_float), floats, rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
      }
    }
    // The material SetMesh parameters the stage reads in the slot: last render's values of the draw's scene info,
    // whichever stage's SetMesh wrote them. The domain stage's parameter from the mesh element's LocalToWorld keeps
    // this render's bytes, which are last render's while the LocalToWorld is.
    if (marked.scene_info != 0u) {
      const MeshParameterCall& mesh_call = mesh_parameter_calls[stage];
      if (mesh_call.scene_info != marked.scene_info || mesh_call.frame != frame) return missing(3u);
      for (std::size_t parameter = 0u; parameter < MESH_PARAMETER_BYTES.size(); ++parameter) {
        const std::byte* const record = static_cast<const std::byte*>(mesh_call.parameters) + MESH_PARAMETERS_FIELD + (parameter * SHADER_PARAMETER_BYTES);
        const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), MESH_PARAMETER_BYTES[parameter]);
        if (bytes == 0u || EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) != slot) continue;
        const auto value = resolve_state.mesh_parameter_values.find((static_cast<std::uint64_t>(marked.scene_info) * 8u) + parameter);
        if (value == resolve_state.mesh_parameter_values.end()) return missing_set_mesh(parameter);
        const auto& [value_key, values_by_parity] = *value;
        const MeshParameterValue& last_value = values_by_parity[previous_parity];
        const float* last_values = last_value.values.data();
        // An orientation is the mesh element's: last render's record is taken only for the same static draw-list element.
        const std::uintptr_t drawn_mesh = (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.mesh : 0u);
        if (last_value.frame + 1u == frame
            && (parameter != OBJECT_ORIENTATION_PARAMETER || (mesh_bracket.static_element && drawn_mesh != 0u && last_value.mesh == drawn_mesh))) {
          if (LastRenderHistoryLost() || last_value.agreed_bytes < bytes) return missing_set_mesh(parameter);
        } else {
          const UnrecordedSetMeshValue unrecorded =
              UnrecordedSetMeshParameter(marked.scene_info, (SetUpForDrawnMesh(next_scene_info.mesh) && mesh_bracket.static_element ? next_scene_info.mesh : 0u), parameter,
                                         values_by_parity[frame & 1u], bytes, frame);
#ifndef NDEBUG
          resolve_state.set_mesh_fallbacks[static_cast<std::size_t>(unrecorded.reason)] += (for_draw ? 1u : 0u);
#endif
          if (unrecorded.values == nullptr) return missing_set_mesh(parameter);
          last_values = unrecorded.values;
        }
        const std::size_t first_float = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
        const std::size_t floats = bytes / sizeof(float);
        if (first_float + floats > rebuilt.size()) return missing(2u);
        std::copy_n(last_values, floats, rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
      }
      if (stage == 2u) {
        const std::byte* const record = static_cast<const std::byte*>(mesh_call.shader) + DOMAIN_LOCAL_TO_WORLD_PARAMETER_FIELD;
        if (EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD) != 0u && EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == slot) {
          const std::optional<std::array<float, 16>> previous_mesh = PreviousMeshLocalToWorld(marked);
          if (!previous_mesh.has_value() || *previous_mesh != next_mesh_transform.local_to_world) return missing(5u);
        }
      }
      // The vertex stage's own parameter after the SetMesh body: the mesh LocalToWorld with its rows 0-2 normalized
      // by the engine's function, from last render's LocalToWorld.
      if (stage == 0u) {
        const std::byte* const record = static_cast<const std::byte*>(mesh_call.parameters) + VERTEX_NORMALIZED_LOCAL_TO_WORLD_PARAMETER_FIELD;
        if (const std::uint16_t bytes = std::min<std::uint16_t>(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), sizeof(float) * 16u);
            bytes != 0u && EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == slot) {
          std::optional<std::array<float, 16>> previous_mesh = PreviousMeshLocalToWorld(marked);
          if (!previous_mesh.has_value()) return missing(5u);
          normalize_matrix_rows(previous_mesh->data(), *reinterpret_cast<const float*>(game_image + NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET));
          const std::size_t first_float = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
          if (first_float + (bytes / sizeof(float)) > rebuilt.size()) return missing(2u);
          std::copy_n(previous_mesh->begin(), bytes / sizeof(float), rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
        }
      }
    }
#ifndef NDEBUG
    resolve_state.rebuild_sources[1] += (for_draw ? 1u : 0u);
#endif
    return rebuilt;
  }();
  if (!rebuilt_rows.has_value() || !marked.skinned || stage != 0u || slot != next_skinned_draw.transform_slot) return rebuilt_rows;
  std::vector<float> rows = *rebuilt_rows;
  const std::size_t first = next_skinned_draw.transform_offset / sizeof(float);
  const std::size_t last = std::min(rows.size(), first + next_skinned_draw.transform_bytes / sizeof(float));
  for (std::size_t value = first; value < last; ++value) {
    rows[value] = current[value];
  }
  return rows;
}

}  // namespace batmanac::upscaling
