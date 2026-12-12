/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <ranges>
#include <span>
#include <utility>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"

namespace batmanac::upscaling {

// A GPU-skin mesh object's chunks at a dynamic data's level of detail (0x34 bytes each: the bone map, palette slot ->
// skeleton bone, at +0x1C and its size at +0x20) and their vertex factories, the morphing ones while morph targets are
// active, as the engine's update pairs them.
struct SkinnedLod {
  const std::byte* chunks = nullptr;
  std::int32_t chunk_count = 0;
  void* const* factories = nullptr;
  std::int32_t factory_count = 0;
  bool morphing = false;
};

static SkinnedLod EngineSkinnedLod(const void* mesh_object, const void* dynamic_data) {
  const auto lod = EngineField<std::int32_t>(dynamic_data, DYNAMIC_DATA_LOD_FIELD);
  const auto* skeletal_mesh = EngineField<const std::byte*>(mesh_object, MESH_OBJECT_SKELETAL_MESH_FIELD);
  assert(lod >= 0 && lod < EngineField<std::int32_t>(skeletal_mesh, SKELETAL_MESH_LOD_MODEL_COUNT_FIELD) && lod < EngineField<std::int32_t>(mesh_object, MESH_OBJECT_LOD_RESOURCES_COUNT_FIELD));
  const std::byte* lod_model = EngineField<const std::byte* const*>(skeletal_mesh, SKELETAL_MESH_LOD_MODELS_FIELD)[lod];
  const std::byte* lod_resources = EngineField<const std::byte*>(mesh_object, MESH_OBJECT_LOD_RESOURCES_FIELD) + static_cast<std::size_t>(lod) * LOD_RESOURCES_STRIDE;
  const bool morphing = EngineField<std::int32_t>(dynamic_data, DYNAMIC_DATA_MORPH_COUNT_FIELD) > 0;
  return {.chunks = EngineField<const std::byte*>(lod_model, LOD_MODEL_CHUNKS_FIELD),
          .chunk_count = EngineField<std::int32_t>(lod_model, LOD_MODEL_CHUNK_COUNT_FIELD),
          .factories = EngineField<void* const*>(lod_resources, (morphing ? LOD_RESOURCES_MORPH_FACTORIES_FIELD : LOD_RESOURCES_FACTORIES_FIELD)),
          .factory_count = EngineField<std::int32_t>(lod_resources, (morphing ? LOD_RESOURCES_MORPH_FACTORY_COUNT_FIELD : LOD_RESOURCES_FACTORY_COUNT_FIELD)),
          .morphing = morphing};
}

// A chunk's bone map (palette slot -> skeleton bone).
static std::span<const std::uint16_t> ChunkBoneMap(const SkinnedLod& lod, std::int32_t chunk) {
  const std::byte* chunk_data = lod.chunks + static_cast<std::size_t>(chunk) * LOD_MODEL_CHUNK_BYTES;
  return {EngineField<const std::uint16_t*>(chunk_data, CHUNK_BONE_MAP_FIELD), static_cast<std::size_t>(std::max(EngineField<std::int32_t>(chunk_data, CHUNK_BONE_MAP_COUNT_FIELD), 0))};
}

// The morph delta buffer (its D3D buffer) of a GPU-skin mesh object's level of detail.
static std::uintptr_t MorphBufferKey(const void* mesh_object, std::int32_t lod) {
  const std::byte* lod_resources = EngineField<const std::byte*>(mesh_object, MESH_OBJECT_LOD_RESOURCES_FIELD) + static_cast<std::size_t>(lod) * LOD_RESOURCES_STRIDE;
  return EngineBufferKey(EngineField<const void*>(lod_resources, LOD_RESOURCES_MORPH_BUFFER_FIELD));
}

static void __fastcall OnUpdateSkinnedMesh(void* mesh_object, void*, void* dynamic_data) {
#ifndef NDEBUG
  ++resolve_state.skinned_mesh_updates;
#endif
  RunAtBoundary("out of memory in the skinned mesh update hook", [&]() {
    // Before the engine's first update of the mesh object this frame, the pose it showed until now.
    if (aa_resolving.load()) {
      const std::uint64_t frame = resolve_state.player_render;
      ReplacedPose& pose = resolve_state.replaced_poses[reinterpret_cast<std::uintptr_t>(mesh_object)];
      // A mesh object without dynamic data is new, even at the address of one updated and destroyed earlier this frame.
      const void* shown = EngineField<const void*>(mesh_object, MESH_OBJECT_DYNAMIC_DATA_FIELD);
      if (pose.frame != frame || shown == nullptr) {
        pose.frame = frame;
        pose.bones.clear();
        pose.lod_bones.clear();
        pose.morphing = false;
        pose.morph_inputs = nullptr;
        if (shown != nullptr) {
          const auto* bones = EngineField<const BoneTransform*>(shown, DYNAMIC_DATA_BONES_FIELD);
          pose.bones.assign(bones, bones + std::max(EngineField<std::int32_t>(shown, DYNAMIC_DATA_BONE_COUNT_FIELD), 0));
          pose.lod_bones.assign(pose.bones.size(), false);
          const auto shown_lod = EngineField<std::int32_t>(shown, DYNAMIC_DATA_LOD_FIELD);
          const auto* skeletal_mesh = EngineField<const std::byte*>(mesh_object, MESH_OBJECT_SKELETAL_MESH_FIELD);
          const std::byte* lod_model = EngineField<const std::byte* const*>(skeletal_mesh, SKELETAL_MESH_LOD_MODELS_FIELD)[shown_lod];
          const auto* lod_bone_list = EngineField<const std::uint16_t*>(lod_model, LOD_MODEL_BONE_LIST_FIELD);
          for (std::int32_t entry = 0; entry < EngineField<std::int32_t>(lod_model, LOD_MODEL_BONE_COUNT_FIELD); ++entry) {
            if (lod_bone_list[entry] < pose.lod_bones.size()) {
              pose.lod_bones[lod_bone_list[entry]] = true;
            }
          }
          pose.morphing = EngineSkinnedLod(mesh_object, shown).morphing;
          // The shown deltas are the version of a level of detail's delta buffer the previous player render drew: a render
          // whose draws read one drew with its deltas, whatever a later update shows. Two read (two levels or two
          // versions, a bind through an input layout not known included) leave them unknown.
          std::uint32_t drawn_delta_buffers = 0u;
          for (std::int32_t lod = 0; lod < EngineField<std::int32_t>(mesh_object, MESH_OBJECT_LOD_RESOURCES_COUNT_FIELD); ++lod) {
            engine_written.if_contains(MorphBufferKey(mesh_object, lod), [&](const auto& entry) {
              const auto& [buffer, written] = entry;
              const DrawnVersion& drawn = written.drawn[(frame - 1u) & 1u];
              const UnknownLayoutBinds& unknown_layout = written.unknown_layout_binds[(frame - 1u) & 1u];
              const bool drawn_known = drawn.frame + 1u == frame;
              const bool bound_unknown = unknown_layout.frame + 1u == frame;
              if (!drawn_known && !bound_unknown) return;
              ++drawn_delta_buffers;
              const bool one_version = drawn_known && !drawn.mixed && (!bound_unknown || (!unknown_layout.mixed && unknown_layout.version == drawn.version));
              pose.morphing = true;
              pose.morph_inputs = ((one_version && drawn_delta_buffers == 1u) ? drawn.morph_inputs : nullptr);
              pose.morph_lifetime = written.lifetime;
              pose.morph_version = drawn.version;
            });
          }
        }
      }
    }
  });
  update_skinned_mesh_trampoline(mesh_object, dynamic_data);
}

// BatmanAC.exe's morph delta buffer rebuild of one level of detail's resources (this, &ActiveMorphs: (target, weight)
// pairs of 8 bytes, count at +4), called only from the skinned mesh update. __thiscall with one stack argument: ret 4.
using UpdateMorphVertexBufferFunction = void(__thiscall*)(void*, const void*);
static UpdateMorphVertexBufferFunction update_morph_vertex_buffer_trampoline = nullptr;
// Its fill entry (16 bytes: zero position delta, packed zero tangent delta) and the guard whose bit 0 says it is set,
// read from the function's code.
static const std::byte* morph_fill_entry = nullptr;
static const std::uint32_t* morph_fill_guard = nullptr;

static void __fastcall OnUpdateMorphVertexBuffer(void* lod_resources, void*, const void* active_morphs) {
  RunAtBoundary("out of memory in the morph rebuild hook", [&]() {
    auto inputs = std::make_shared<MorphInputs>();
    const auto* pairs = EngineField<const std::byte*>(active_morphs, ACTIVE_MORPHS_PAIRS_FIELD);
    for (std::int32_t pair = 0; pair < EngineField<std::int32_t>(active_morphs, ACTIVE_MORPHS_COUNT_FIELD); ++pair) {
      inputs->targets.emplace_back(EngineField<std::uintptr_t>(pairs + static_cast<std::size_t>(pair) * 8u, MORPH_PAIR_TARGET_FIELD), EngineField<float>(pairs + static_cast<std::size_t>(pair) * 8u, MORPH_PAIR_WEIGHT_FIELD));
    }
    rebuilding_morph_inputs = std::move(inputs);
  });
  update_morph_vertex_buffer_trampoline(lod_resources, active_morphs);
  rebuilding_morph_inputs = nullptr;
}

static void __fastcall OnSetSkinMesh(void* parameters, void*, void* shader, void* mesh, void* view) {
  set_skin_mesh_trampoline(parameters, shader, mesh, view);
  NoteMeshTransform(mesh, view);
  NoteSkinnedDraw(parameters, mesh);
}

// An engine palette array's rows; none without its data (an APEX bone buffer in another format keeps only its size).
static std::span<const std::array<float, 12>> PaletteRows(const void* array) {
  const auto* rows = EngineField<const std::array<float, 12>*>(array, ENGINE_ARRAY_DATA_FIELD);
  if (rows == nullptr) return {};
  return {rows, static_cast<std::size_t>(std::max(EngineField<std::int32_t>(array, ENGINE_ARRAY_COUNT_FIELD), 0))};
}

// Keeps the rows a bone palette array of the engine held before its owner's first write of it this frame.
static void KeepReplacedPalette(const void* palette_array) {
  ReplacedPalette& replaced = resolve_state.replaced_palettes[reinterpret_cast<std::uintptr_t>(palette_array)];
  if (replaced.frame == resolve_state.player_render) return;
  replaced.frame = resolve_state.player_render;
  const std::span<const std::array<float, 12>> rows = PaletteRows(palette_array);
  replaced.rows.assign(rows.begin(), rows.end());
}

// BatmanAC.exe's explosive gel palette write, run by a render command (cdecl: the gel's resource, its bones as 4x4
// matrices): it rewrites the palette (+0x218) of each of the resource's GPU-skin vertex factories (0x234 bytes each at
// +4, their count at +8) from its share of the bones, only while the gel moves.
using WriteGelPaletteFunction = void(__cdecl*)(void*, void*);
static WriteGelPaletteFunction write_gel_palette_trampoline = nullptr;

static void __cdecl OnWriteGelPalette(void* resource, void* bones) {
  RunAtBoundary("out of memory in the bone palette write hooks", [&]() {
    if (aa_resolving.load()) {
      const auto* factories = EngineField<const std::byte*>(resource, GEL_RESOURCE_FACTORIES_FIELD);
      for (std::int32_t factory = 0; factory < EngineField<std::int32_t>(resource, GEL_RESOURCE_FACTORY_COUNT_FIELD); ++factory) {
        KeepReplacedPalette(EngineField<const void*>(factories + static_cast<std::size_t>(factory) * GPU_SKIN_FACTORY_BYTES, GPU_SKIN_FACTORY_PALETTE_FIELD));
      }
    }
  });
  write_gel_palette_trampoline(resource, bones);
}

// UE3's APEX bone buffer write(semantic, source, stride, first bone, bone count), which APEX calls to hand over its
// poses (semantic 0): it converts them into the buffer's palette array (+4) in place. APEX Clothing also calls it from
// a game-thread update; those rows are not kept. __thiscall with five stack arguments: ret 14h.
using WriteApexBonesFunction = void(__thiscall*)(void*, std::uint32_t, const void*, std::uint32_t, std::uint32_t, std::uint32_t);
static WriteApexBonesFunction write_apex_bones_trampoline = nullptr;

static void __fastcall OnWriteApexBones(void* bone_buffer, void*, std::uint32_t semantic, const void* source, std::uint32_t stride, std::uint32_t first, std::uint32_t count) {
  RunAtBoundary("out of memory in the bone palette write hooks", [&]() {
    if (semantic == 0u && aa_resolving.load()) {
      const bool render_thread = GetCurrentThreadId() == render_thread_id.load(std::memory_order_relaxed);
      if (render_thread) {
        KeepReplacedPalette(static_cast<const std::byte*>(bone_buffer) + APEX_BONE_BUFFER_ARRAY_FIELD);
      }
#ifndef NDEBUG
      if (!render_thread) {
        const std::unique_lock lock(apex_off_thread_writes.mutex);
        ++apex_off_thread_writes.writes[reinterpret_cast<std::uintptr_t>(bone_buffer) + APEX_BONE_BUFFER_ARRAY_FIELD];
        ++apex_off_thread_writes.window_writes;
        apex_off_thread_writes.last_first = first;
        apex_off_thread_writes.last_count = count;
      }
#endif
    }
  });
  write_apex_bones_trampoline(bone_buffer, semantic, source, stride, first, count);
}

// The bone palette a skinned vertex factory's draws read, in an engine array (3x4 rows per bone at +0, their count at
// +4): a GPU-skin factory's own (+0x218), whole; an APEX skin factory's render resource's (+0x21C) bone buffer's (+0x24;
// its array at +4), from the resource's first bone (+0x28), as many as it draws (+0x2C).
struct FactoryPalette {
  const std::byte* array = nullptr;
  std::size_t first = 0u;
  std::size_t count = 0u;
};

static FactoryPalette EngineFactoryPalette(std::uintptr_t factory) {
  const auto* factory_object = reinterpret_cast<const void*>(factory);
  if (std::ranges::find(APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS, VertexFactoryType(factory_object)) == APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS.end()) {
    const auto* array = EngineField<const std::byte*>(factory_object, GPU_SKIN_FACTORY_PALETTE_FIELD);
    return {.array = array, .count = PaletteRows(array).size()};
  }
  const auto* resource = EngineField<const std::byte*>(factory_object, APEX_SKIN_FACTORY_RESOURCE_FIELD);
  return {.array = EngineField<const std::byte*>(resource, APEX_RESOURCE_BONE_BUFFER_FIELD) + APEX_BONE_BUFFER_ARRAY_FIELD,
          .first = EngineField<std::uint32_t>(resource, APEX_RESOURCE_FIRST_BONE_FIELD),
          .count = EngineField<std::uint32_t>(resource, APEX_RESOURCE_DRAWN_BONE_COUNT_FIELD)};
}

}  // namespace batmanac::upscaling
