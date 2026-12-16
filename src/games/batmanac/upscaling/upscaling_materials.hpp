/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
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

// Execute of a BatmanAC.exe render command, __thiscall on the command. Returns the command's size.
using RenderCommandExecuteFunction = std::uintptr_t(__thiscall*)(void*);
// pending is the walk's stack, owned by the caller so it can be reused. Growing it throws std::bad_alloc.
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
// BatmanAC.exe functions used by the LOD fade.
// - Box of a bounds' origin and extent: __thiscall on the bounds with the out box as argument, ret 4. Returns the box
//   (minimum, maximum, valid flag).
// - Squared distance from a box to a point outside it: __thiscall on the box with the point as argument, ret 4. Leaves
//   the sum on the x87 stack.
static void* build_bounds_box = nullptr;
static void* box_squared_distance = nullptr;

// Computes the LOD fade's distance like the SetMesh body (bounds, view origin, out box, out distance). It builds the
// box, gets its squared distance to the origin, then uses fsqrt and fstp to a float to match the body's precision.
// The function is naked so the engine calls' register and x87 stack use stays inside it.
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

// Computes the LOD fade that the SetMesh body writes for a scene info whose ReplacementMassiveLODDistance (+0x5C) is
// above 0, using the body's float steps and branch order.
// Inputs are a view origin and the scene info's bounds. Pass the bounds saved before its transform update to use them
// instead of the current ones.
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
    // A NaN distance also takes this branch, as it does in the body's comiss and jb.
    fade_in = one - ((distance - half_distance) / half_distance);
  }
  const float fade_out = one - fade_in;
  const float fade_out_fourth = ((fade_out * fade_out) * fade_out) * fade_out;
  const float fade = one - fade_out_fourth;
  return fade * fade;
}
// BatmanAC.exe's GetFoliageParameters (__thiscall, two out vectors, ret 8). The primitive proxy's version returns
// constants, and the interactive foliage proxy overrides it.
static std::uintptr_t constant_foliage_parameters = 0u;
static std::uintptr_t interactive_foliage_parameters = 0u;
// Execute of the interactive foliage update command. Copies the command's impulse (+8) and rotation (+0x20) into its
// proxy (+4).
static RenderCommandExecuteFunction interactive_foliage_update_trampoline = nullptr;

// Runs on the render thread, outside the scene renders. Saves the proxy's values before its first update since the last
// player render, since that render's draws read them.
static std::uintptr_t __fastcall OnInteractiveFoliageUpdate(void* command, void*) {
  RunAtBoundary("out of memory in the foliage update hook", [&]() {
    const auto* proxy = EngineField<const void*>(command, FOLIAGE_UPDATE_COMMAND_PROXY_FIELD);
    if (FoliageBeforeUpdate& before = resolve_state.foliage_before_updates[reinterpret_cast<std::uintptr_t>(proxy)]; before.frame != resolve_state.player_render) {
      before = {.frame = resolve_state.player_render, .values = EngineField<std::array<float, 7>>(proxy, INTERACTIVE_FOLIAGE_VALUES_FIELD)};
    }
  });
  return interactive_foliage_update_trampoline(command);
}
// Execute of the MaterialInstance parameter commands, on the render thread. They clear or set a scalar, vector or
// texture parameter in the resources of the MaterialInstance at +4.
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

// Execute of the SetParent command, on the render thread. Stores the parent (+8) in the MaterialInstance resource at
// +4.
static RenderCommandExecuteFunction set_parent_command_trampoline = nullptr;

static std::uintptr_t __fastcall OnSetParentCommand(void* command, void*) {
  RunAtBoundary("out of memory in the material instance command hooks", [&]() {
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.written_renders[EngineField<std::uintptr_t>(command, SET_PARENT_COMMAND_RESOURCE_FIELD)] = resolve_state.player_render;
  });
  return set_parent_command_trampoline(command);
}

// Functions that change what a material render proxy resolves to. Each is __thiscall on the written FMaterial or
// MaterialInstance with its stack arguments, and runs on the thread that loads, compiles or destroys it.
// - FMaterial: SetShaderMap, FlushShaderMap, CacheShaders, InitShaderMap, Compile and the destructor.
// - MaterialInstance: CacheResourceShaders, FinishDestroy, Serialize and PostLoad (which clears the static permutation
//   flag).
// A freed shader map's address can be reused, so comparing pointers does not detect these writes.
static std::array<void*, 10> material_resolution_writer_trampolines = {};
constexpr std::size_t SET_SHADER_MAP_WRITER = 0u;
constexpr std::size_t COMPILE_MATERIAL_WRITER = 4u;
constexpr std::size_t DESTROY_MATERIAL_WRITER = 5u;
constexpr std::size_t FIRST_MATERIAL_INSTANCE_WRITER = 6u;
constexpr std::size_t SERIALIZE_INSTANCE_WRITER = 8u;
constexpr std::size_t POST_LOAD_INSTANCE_WRITER = 9u;
// Number of those functions currently running. Each entry and return updates the count and the stamps under the
// exclusive mutex, which is released before the function itself runs.
// The render thread holds the mutex shared from its first read of a material's engine objects until it finishes walking
// or evaluating them, and keeps the mask while a call is in flight. No function can therefore change what it reads.
struct MaterialWriters {
  std::shared_mutex mutex;
  std::uint32_t in_flight = 0u;
  // Incremented at each entry and return, under the mutex. An answer about a material stays valid while it is unchanged.
  std::atomic<std::uint32_t> changes = 0u;
};
static MaterialWriters material_writers;

// An answer of ShaderAnimatedDraw with the material_writers changes read before it.
struct AnimatedAnswer {
  bool animated = false;
  std::uint32_t material_changes = 0u;
};

// Stamps the written object, and what GetMaterial reads through it, with the player render. Runs at the function's
// entry and again at its return.
// The stamped objects are an FMaterial's shader map (also SetShaderMap's new map and Compile's out map) or a
// MaterialInstance's static permutation FMaterial.
template <std::size_t WRITER, typename... Arguments>
static std::uintptr_t __fastcall OnMaterialResolutionWrite(void* object, void*, Arguments... arguments) {
  const auto writer = reinterpret_cast<std::uintptr_t(__thiscall*)(void*, Arguments...)>(material_resolution_writer_trampolines[WRITER]);
  [[maybe_unused]] const std::array<std::uintptr_t, sizeof...(Arguments)> argument_values = {arguments...};
  // MaterialInstance's Serialize changes what GetMaterial reads only with a loading archive.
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
    // Count the function as in flight from before its entry stamps until after its return stamps. If an allocation
    // failure interrupts the stamps, the count stays too high rather than too low.
    if (entering) {
      ++material_writers.in_flight;
      // Count it before the stamps, which an allocation failure can interrupt.
      material_writers.changes.fetch_add(1u, std::memory_order_release);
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
    material_writers.changes.fetch_add(1u, std::memory_order_release);
  };
  // The FMaterial is being destroyed, so the render thread erases its time reads.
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

// Returns the player render of the last function entry or return that stamped the object, or UINT64_MAX when there is
// none. The caller holds proxy_material_records.mutex.
[[nodiscard]] static std::uint64_t ResolutionStamp(const void* object) {
  const auto stamp = proxy_material_records.resolution_stamps.find(reinterpret_cast<std::uintptr_t>(object));
  if (stamp == proxy_material_records.resolution_stamps.end()) return UINT64_MAX;
  const auto& [address, stamp_render] = *stamp;
  return stamp_render;
}

// BatmanAC.exe's FMaterialShaderMap destructor body, __thiscall on the map, run when its reference count reaches zero.
// Stamp the map's address as written, so a later map at the same address is not mistaken for this one.
static DestroyObjectFunction destroy_shader_map_trampoline = nullptr;

static void __fastcall OnDestroyShaderMap(void* shader_map, void*) {
  RunAtBoundary("out of memory in the material resolution writer hooks", [&]() {
    const std::shared_lock render_lock(shared_player_render.mutex);
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.resolution_stamps[reinterpret_cast<std::uintptr_t>(shader_map)] = shared_player_render.value;
  });
  destroy_shader_map_trampoline(shader_map);
}

// The last material SetMesh of the vertex, hull and domain stages on this thread. It belongs to the next DrawMesh,
// whose draws read its parameters.
struct MeshParameterCall {
  const void* parameters = nullptr;
  const void* shader = nullptr;
  std::uintptr_t scene_info = 0u;
  std::uint64_t frame = UINT64_MAX;
};
static thread_local std::array<MeshParameterCall, 3> mesh_parameter_calls;

// Records a stage's material SetMesh (RHI_STAGE_BUFFERS order). In a player render, caches the values it wrote into the
// stage's RHI copy for the mesh element, by scene info. These are the bytes the draws read.
// The LOD fade depends on the view, so it is cached only for the player's view. That view's LOD fade origin is cached
// once per render to compute the next render's fades.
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
  // Cache the scene's wind-source list once per render. If this render records no draw for a scene info, a draw of it
  // in the next render compares that render's list with this one.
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
    // Elements of one scene info that write different values in one render agree only in their common leading floats. A
    // draw uses the value only when its binding lies within those floats.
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

// Last render's value of a scene info's material SetMesh parameter (MESH_PARAMETER_BYTES order), for when no draw
// recorded it last render. The engine keeps no older copy of these values. The sources are:
// - This render's value, when no engine input changed since.
// - The bounds from before the scene info's first transform update since then.
// - The interactive foliage values from before their first update since then.
// - The LOD fade computed from last render's view origin and bounds, cached for the render.
// static_mesh is the draw's element when a static draw list draws it, otherwise 0.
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
  // The scene info's first transform update since last render, if any.
  const ProxyTransform* updated = nullptr;
  if (const auto moved = resolve_state.proxy_transforms.find(scene_info); moved != resolve_state.proxy_transforms.end()) {
    const auto& [moved_scene_info, transform] = *moved;
    if (transform.frame == frame) {
      updated = &transform;
    }
  }
  // Transform updates are recorded only after the start of a resolving player render.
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
      // The setter reads the mesh element's LocalToWorld. The scene info's transform update sets it only for its static
      // meshes.
      if (static_mesh == 0u || EngineField<std::uintptr_t>(reinterpret_cast<const void*>(static_mesh), STATIC_MESH_SCENE_INFO_FIELD) != scene_info) {
        return kept_mask(SetMeshFallback::NOT_STATIC_MESH_ELEMENT);
      }
      if (updated != nullptr) return kept_mask(SetMeshFallback::TRANSFORM_UPDATED);
      return {.values = current_value.values.data(), .reason = SetMeshFallback::ORIENTATION_NOT_UPDATED};
    }
    case LOD_FADE_PARAMETER: {
      // The fade is 1.0 in both renders unless ReplacementMassiveLODDistance is above 0.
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
    // The first three floats are the impulse and the last four are the rotation.
    if (before_update.frame == frame) {
      return {.values = before_update.values.data() + (parameter == WIND_AND_FOLIAGE_PARAMETERS[1] ? 0u : 3u), .reason = SetMeshFallback::FOLIAGE_BEFORE_UPDATE};
    }
  }
  return {.values = current_value.values.data(), .reason = SetMeshFallback::FOLIAGE_NOT_UPDATED};
}

// BatmanAC.exe's mesh material vertex shader parameters SetMesh(shader, scene info, mesh, view), __thiscall with four
// stack arguments (ret 10h). Every mesh drawing policy's SetMeshRenderState reaches it before its DrawMesh, for both
// static draw lists and dynamic meshes.
// Records the scene info and view of the next DrawMesh on this thread, and the mesh element they were set up for (0 for
// none).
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

// BatmanAC.exe's material hull and domain shader SetMesh(scene info, mesh, view), __thiscall on the shader, ret 0Ch.
// Each runs its stage's copy of the SetMesh body on the shader's material parameters (+0x6C), then writes the stage's
// own parameters.
using TessellationSetMeshFunction = void(__thiscall*)(void*, void*, void*, void*);
static std::array<TessellationSetMeshFunction, 2> tessellation_set_mesh_trampolines = {};

template <std::size_t STAGE>
static void __fastcall OnTessellationSetMesh(void* shader, void*, void* scene_info, void* mesh, void* view) {
  tessellation_set_mesh_trampolines[STAGE - 1u](shader, scene_info, mesh, view);
  RunAtBoundary("out of memory in the material SetMesh hooks", [&]() {
    NoteMeshParameters(STAGE, static_cast<const std::byte*>(shader) + TESSELLATION_MATERIAL_PARAMETERS_FIELD, shader, scene_info, mesh, view);
  });
}

// BatmanAC.exe's material pixel shader parameters SetMesh(shader, scene info, mesh, view, backface), __thiscall, ret
// 14h. It is the pixel stage's copy of the SetMesh body. No replay reads the pixel stage, but it writes the same scene
// info parameters with the same values.
using PixelSetMeshFunction = void(__thiscall*)(void*, void*, void*, void*, void*, std::uint32_t);
static PixelSetMeshFunction pixel_set_mesh_trampoline = nullptr;

static void __fastcall OnPixelSetMesh(void* parameters, void*, void* shader, void* scene_info, void* mesh, void* view, std::uint32_t backface) {
  pixel_set_mesh_trampoline(parameters, shader, scene_info, mesh, view, backface);
  RunAtBoundary("out of memory in the material SetMesh hooks", [&]() {
    NoteMeshParameters(PIXEL_STAGE, parameters, shader, scene_info, mesh, view);
  });
}

// BatmanAC.exe's material vertex, hull and domain shader parameters Set(shader, render context), __thiscall, ret 8.
// Each is the only caller of its stage's SetShader.
// SetShader evaluates the stage's expression cache of the context's render proxy ([context]) and uploads it through the
// parameter binding entries. A context without its cache flag (+0x10) evaluates into a temporary instead of the proxy's
// cache.
using MaterialSetFunction = void(__thiscall*)(void*, void*, void*);
static std::array<MaterialSetFunction, 3> material_set_trampolines = {};
using RenderContextWords = std::array<std::uint32_t, RENDER_CONTEXT_BYTES / sizeof(std::uint32_t)>;
// BatmanAC.exe's evaluation of a stage's uniform expressions into an expression cache: __thiscall on the cache
// (expressions, render context, FMaterial, force), ret 10h. It writes only that cache and GMalloc's heap.
// Also GMalloc's free (__cdecl, the pointer). A SetShader uses it to free a temporary cache's arrays after evaluating
// into it.
using EvaluateExpressionsFunction = void(__thiscall*)(void*, const void*, const void*, const void*, std::uint32_t);
static EvaluateExpressionsFunction evaluate_expressions = nullptr;
using EngineFreeFunction = void(__cdecl*)(void*);
static EngineFreeFunction engine_free = nullptr;

// Returns the float4 elements of an expression cache's scalar or vector array. Throws std::bad_alloc.
static std::vector<float> CacheValues(const std::byte* cache, std::size_t array_field) {
  const auto* data = EngineField<const float*>(cache, array_field);
  const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(cache, array_field + ENGINE_ARRAY_COUNT_FIELD), 0));
  return (data == nullptr ? std::vector<float>() : std::vector<float>(data, data + (count * 4u)));
}

// The last material Set of each stage on this thread. It belongs to the next DrawMesh, whose draws read its binding
// entries. In a player render it also stores the proxy's cache values that it uploaded (null when it evaluated into a
// temporary).
struct MaterialSetCall {
  std::uintptr_t proxy = 0u;
  const void* parameters = nullptr;
  std::uint64_t frame = UINT64_MAX;
  RenderContextWords context = {};
  std::shared_ptr<const MaterialValues> values;
};
static thread_local std::array<MaterialSetCall, 3> material_set_calls;

// Vtables of the long-lived material render proxies, whose last render is cached in the proxy record. They are the
// MaterialInstanceConstant and MaterialInstanceTimeVarying resources and the UMaterial default instance. Only each
// class's constructor stores its vtable.
static std::array<std::uintptr_t, 3> kept_proxy_vtables = {};

// BatmanAC.exe's FMaterial::MaterialModifiesMeshPosition, __thiscall with no stack arguments. Returns 1 when the
// material's world position offset input is connected or the material is used with tessellation, else 0.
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
    // The shader map that the proxy resolves to. Store it with the values, because its binding entries index them.
    const auto* proxy_object = reinterpret_cast<const void*>(proxy);
    const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy_object, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
    const void* material = get_material(proxy_object);
    const auto* cache = reinterpret_cast<const std::byte*>(proxy) + MATERIAL_CACHE_FIELDS[STAGE];
    // A Set that evaluated into a temporary stores no values, since the draws after it read the temporary's.
    if (EngineField<std::uint32_t>(context, RENDER_CONTEXT_CACHED_FIELD) != 0u) {
      material_set_calls[STAGE].values = std::make_shared<const MaterialValues>(MaterialValues{
          .frame = frame,
          .shader_map = EngineField<std::uintptr_t>(material, MATERIAL_SHADER_MAP_FIELD),
          .scalars = CacheValues(cache, CACHE_SCALARS_FIELD),
          .vectors = CacheValues(cache, CACHE_VECTORS_FIELD),
      });
    }
  });
}

// BatmanAC.exe's material render proxy expression cache destructor, __thiscall on the proxy's cache member. Erase the
// proxy's record here so that a later proxy at the same address cannot read it. The render thread then erases the
// proxy's entries in the scene infos' records.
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

// Raw bytes of GEngine's UnselectedMaterialColor. A write that races with this read only shows up as a change.
static std::array<std::uint32_t, 4> UnselectedMaterialColor() {
  const auto* engine = EngineField<const void*>(reinterpret_cast<const void*>(game_image), ENGINE_OFFSET);
  return EngineField<std::array<std::uint32_t, 4>>(engine, UNSELECTED_MATERIAL_COLOR_FIELD);
}

// Returns last render's values of a material Set, as a draw of the scene info with the proxy read them in the stage and
// pass. If the scene info has none (not recorded, not drawn then, or drawn without running the stage), tries in order:
// - The values that a draw of any scene info with the proxy read in the stage and pass last render.
// - If no such draw ran, this render's values of the stage's Set (set_call, the draw's), when none of their inputs
//   changed between the two renders.
// - If only the times changed, the engine evaluation of the stage with the Set render context at last render's times.
// Returns null when none applies, when that Set evaluated into a temporary, or when last render's draws read different
// values.
static const MaterialValues* LastDrawnMaterialValues(std::uintptr_t scene_info, std::uintptr_t proxy, std::size_t stage, std::optional<MeshPass> pass,
                                                     const MaterialSetCall& set_call) {
  if (LastRenderHistoryLost()) return nullptr;
  const std::uint64_t frame = resolve_state.player_render;
  const auto previous_parity = static_cast<std::size_t>((frame - 1u) & 1u);
  // Runs the engine evaluation of the stage into a temporary cache, as a SetShader does for a context without its cache
  // flag. It uses the Set's context at last render's times. Runs only for a Set at this render's times, once per render
  // for the proxy and stage.
  // The temporary's arrays are freed the same way the SetShader frees them. The caller has held material_writers.mutex
  // shared since the input check found that only the times changed.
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
  // Only the proxy's release erases its record, and the engine does not release a proxy while a draw uses it. The
  // values therefore stay valid after the lock is released.
  auto from_proxy = [&]() -> const MaterialValues* {
    if (!KeptProxy(proxy)) return nullptr;
    const MaterialValues* recorded = nullptr;
    {
      const std::shared_lock lock(proxy_material_records.mutex);
      if (const auto kept = proxy_material_records.records.find(proxy); kept != proxy_material_records.records.end()) {
        const auto& [kept_proxy, proxy_entries] = *kept;
        if (const DrawnMaterialValues* const entry = find_entry(proxy_entries); entry != nullptr && entry->frames[previous_parity] + 1u == frame) {
          if (entry->ambiguous[previous_parity] || entry->values[previous_parity] == nullptr) return nullptr;
          if (entry->values[previous_parity]->shader_map != set_call.values->shader_map) return nullptr;
          recorded = entry->values[previous_parity].get();
        }
      }
    }
    if (recorded != nullptr) {
      return recorded;
    }
    const std::shared_lock writers_lock(material_writers.mutex);
    // Checks whether every input of the proxy's values in the stage is unchanged between the last player render and
    // this one, or every input except the render context's times. All of these must hold:
    // - The stage reads no flipbook.
    // - No function that changes what the proxy resolves to is running. No MaterialInstance, FMaterial or shader map
    //   read along GetMaterial's chain has a stamp from this render or last render. That chain is each link's FMaterial
    //   while it has no shader map, then its fallback's render proxy.
    // - No MaterialInstance resource received a parameter or parent command along the chain that the Get*Value calls
    //   follow. That chain is a MaterialInstance resource, then its parent's render proxy, up to a UMaterial default
    //   instance.
    // Only the times count as changed when the stage reads Time or RealTime, or a MaterialInstanceTimeVarying resource
    // of the chain has an over-time curve.
    UnchangedMaterial unchanged = [&]() -> UnchangedMaterial {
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
      // Returns whether a MaterialInstanceTimeVarying over-time map (TMap) has an allocated entry whose curve has
      // points. Elements are at +0x0 with each entry's data at +0x8. Allocation bits are inline at +0xC, or at +0x1C
      // when set, and their count is at +0x20.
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
    }();
    const MaterialValues* values = (unchanged == UnchangedMaterial::UNCHANGED ? set_call.values.get() : nullptr);
    if (unchanged == UnchangedMaterial::TIME_ONLY) {
      std::tie(values, unchanged) = at_last_times();
    }
    if (values == nullptr) return nullptr;
    return values;
  };
  const auto drawn = resolve_state.drawn_material_values.find(scene_info);
  if (drawn == resolve_state.drawn_material_values.end()) return from_proxy();
  const auto& [drawn_scene_info, entries] = *drawn;
  const DrawnMaterialValues* const entry = find_entry(entries);
  if (entry == nullptr) return from_proxy();
  if (entry->frames[previous_parity] + 1u != frame) {
    return from_proxy();
  }
  if (entry->ambiguous[previous_parity]) return nullptr;
  if (entry->values[previous_parity] == nullptr) return nullptr;
  if (entry->values[previous_parity]->shader_map != set_call.values->shader_map) return nullptr;
  return entry->values[previous_parity].get();
}


// Returns whether the engine animates a material draw's vertices in its shaders. The material must modify mesh
// positions, and one of these must apply to a stage that the draw runs (vertex, plus hull and domain when tessellated):
// - An expression reads engine time or a flipbook.
// - A value uploaded by the stage's binding entries this render differs from what last render's draw of the scene info
//   in the pass read.
// - A value that the stage's material SetMesh writes for the scene info differs from last render's.
// A draw counts as animated when it cannot be proven still: a stage lacks values from both renders, the material's
// expressions cannot be read, or a function that changes the material is running.
// mesh is the draw's mesh element (0 when not set up for the draw). static_element is whether a static draw list draws
// it.
[[nodiscard]] static bool ShaderAnimatedDraw(std::uintptr_t material_proxy, std::uintptr_t scene_info, std::uintptr_t mesh, bool static_element,
                                             std::optional<MeshPass> pass, bool tessellated) {
  auto decided = []([[maybe_unused]] AnimatedReason reason, [[maybe_unused]] std::size_t stage, bool animated) {
    return animated;
  };
  // Hold the lock through the expression walk. Release it before the material history lookups, which take it
  // themselves.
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
  // Stamps are kept for two renders. An older walk cannot be compared with the stamps written since.
  const bool walk_outlived_stamps = time_reads.frame == UINT64_MAX || time_reads.frame + 2u < frame;
  if (time_reads.shader_map != shader_map || time_reads.arrays != arrays || time_reads.stamps != stamps || stamped_since_walk || walk_outlived_stamps) {
    // Reused between draws on the render thread.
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
    if (last_values == nullptr) {
      return decided(AnimatedReason::NO_LAST_VALUES, stage, true);
    }
    auto values_changed = [&]() {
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
  // With a null scene info, the SetMesh body writes no parameters.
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
      // An orientation belongs to a mesh element, so use last render's record only for the same static draw-list
      // element.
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

// Returns whether a draw's last-frame rebuild takes the slot from its material's history. These slots have separate
// sources instead: the per-view buffers (VS b1, PER_VIEW_STAGE_SLOTS), the object constants (VS b7), the bones (VS b3)
// and the slot 10 buffer (its depth priority group's fill).
static bool MaterialHistorySlot(std::size_t stage, UINT slot) {
  if (slot == 10u) return false;
  if (stage == 0u) return slot != 1u && slot != 3u && slot != 7u;
  return std::ranges::find(PER_VIEW_STAGE_SLOTS, std::pair<std::size_t, UINT>(stage, slot)) == PER_VIEW_STAGE_SLOTS.end();
}

}  // namespace batmanac::upscaling
