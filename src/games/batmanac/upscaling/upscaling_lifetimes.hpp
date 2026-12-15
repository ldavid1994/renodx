/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"

namespace batmanac::upscaling {

// BatmanAC.exe's pooled particle system destructor body, __thiscall, shared with the pooled mesh particle class.
using DestroyObjectFunction = void(__thiscall*)(void*);

// Lists a hashed-key record's key under each engine object that is part of the key. Destroying any of them erases the
// record. Render thread only.
static void ListRecordKey(HashedRecord record, std::uint64_t key, std::span<const KeyedObjectPart> parts) {
  for (const KeyedObjectPart& part : parts) {
    if (part.object == 0u) continue;
    resolve_state.listed_keys[static_cast<std::size_t>(part.kind)][part.object][static_cast<std::size_t>(record)].push_back(key);
  }
}

// Removes an erased record's key from the lists of the engine objects in the key. Objects left without keys are removed
// from the lists. Render thread only.
static void UnlistRecordKey(HashedRecord record, std::uint64_t key, std::span<const KeyedObjectPart> parts) {
  for (const KeyedObjectPart& part : parts) {
    if (part.object == 0u) continue;
    auto& lists = resolve_state.listed_keys[static_cast<std::size_t>(part.kind)];
    const auto listed = lists.find(part.object);
    if (listed == lists.end()) continue;
    auto& [object, keys_by_record] = *listed;
    std::vector<std::uint64_t>& keys = keys_by_record[static_cast<std::size_t>(record)];
    if (const auto found = std::ranges::find(keys, key); found != keys.end()) {
      *found = keys.back();
      keys.pop_back();
    }
    if (std::ranges::all_of(keys_by_record, [](const std::vector<std::uint64_t>& record_keys) { return record_keys.empty(); })) {
      lists.erase(listed);
    }
  }
}

// Handles the destruction of an engine object. Erases the hashed-key records listed under it whose frames are at or
// before ended_render (UINT64_MAX for all), and removes their keys from their other objects' lists.
// A record drawn later belongs to a new object at the same address and stays listed. Render thread only.
static void EraseListedRecords(KeyedObject kind, std::uint64_t object, std::uint64_t ended_render) {
  auto& lists = resolve_state.listed_keys[static_cast<std::size_t>(kind)];
  auto listed = lists.extract(object);
  if (listed.empty()) return;
  auto& keys_by_record = listed.mapped();
  auto ended_with = [&](std::initializer_list<std::uint64_t> frames) {
    return std::ranges::all_of(frames, [&](std::uint64_t frame) { return frame == UINT64_MAX || frame <= ended_render; });
  };
  std::erase_if(keys_by_record[static_cast<std::size_t>(HashedRecord::CAPTURED_CONSTANTS)], [&](std::uint64_t key) {
    const auto found = resolve_state.captured_constants.find(key);
    if (found == resolve_state.captured_constants.end()) return true;
    auto& [captured_key, captured] = *found;
    if (!ended_with({captured.frame})) return false;
    UnlistRecordKey(HashedRecord::CAPTURED_CONSTANTS, key, captured.listed_under);
    ReleaseCapturedConstants(&captured);
    resolve_state.captured_constants.erase(found);
    return true;
  });
  std::erase_if(keys_by_record[static_cast<std::size_t>(HashedRecord::PRIMITIVE_CONSTANTS)], [&](std::uint64_t key) {
    const auto found = resolve_state.primitive_constants.find(key);
    if (found == resolve_state.primitive_constants.end()) return true;
    const auto& [primitive_key, primitive] = *found;
    if (!ended_with({primitive.frames[0], primitive.frames[1]})) return false;
    UnlistRecordKey(HashedRecord::PRIMITIVE_CONSTANTS, key, primitive.listed_under);
    resolve_state.primitive_constants.erase(found);
    return true;
  });
  // Listed under their scene info only.
  std::erase_if(keys_by_record[static_cast<std::size_t>(HashedRecord::PARTICLE_TRANSFORMS)], [&](std::uint64_t key) {
    const auto found = resolve_state.particle_transforms.find(key);
    if (found == resolve_state.particle_transforms.end()) return true;
    const auto& [element, drawn] = *found;
    if (!ended_with({drawn[0].frame, drawn[1].frame})) return false;
    resolve_state.particle_transforms.erase(found);
    return true;
  });
  if (!std::ranges::all_of(keys_by_record, [](const std::vector<std::uint64_t>& record_keys) { return record_keys.empty(); })) {
    lists.insert(std::move(listed));
  }
}

// Marks this player render's history records as incomplete after they were dropped, so the next render rebuilds nothing
// from them.
static void LoseRenderHistory() {
  const std::uint64_t frame = resolve_state.player_render;
  resolve_state.lost_history_renders[frame & 1u] = frame;
}

// Returns whether the last player render's history records are incomplete.
[[nodiscard]] static bool LastRenderHistoryLost() {
  const std::uint64_t frame = resolve_state.player_render;
  const std::uint64_t lost = resolve_state.lost_history_renders[(frame - 1u) & 1u];
  return lost != UINT64_MAX && lost + 1u == frame;
}

// BatmanAC.exe's FSkeletalMeshObjectGPUSkin update(new dynamic data) on the render thread, __thiscall with one stack
// argument (ret 4). It replaces the mesh object's dynamic data (+0x4C, bones at +4, bone count at +8) and rebuilds each
// chunk's bone palette from it.
using UpdateSkinnedMeshFunction = void(__thiscall*)(void*, void*);
static UpdateSkinnedMeshFunction update_skinned_mesh_trampoline = nullptr;

// Vtable of BatmanAC.exe's FSkeletalMeshSceneProxy, read from its constructor when the engine mesh hooks are installed.
// Other proxies (such as the explosive gel's) also draw GPU-skin vertex factories but have no mesh object at +0x8C.
static std::uintptr_t skeletal_mesh_proxy_vtable = 0u;
// Vtable of BatmanAC.exe's APEX scene proxy (static and destructible APEX components), read from its constructor. The
// engine keeps no last-frame copy of its chunks' bone rows, which APEX overwrites in place.
static std::uintptr_t apex_scene_proxy_vtable = 0u;

static std::uintptr_t EngineBufferKey(const void* handle) {
  return (handle == nullptr ? 0u : reinterpret_cast<std::uintptr_t>(handle) - 4u);
}

// Returns whether the engine wrote a buffer after the player render before frame drew it. That is the case when the
// version that render drew, or bound through an unknown input layout, is not the current one, or when it bound two
// versions. If that render did not draw the buffer, any unlock in this render counts.
static bool WrittenSinceDrawn(const EngineWrittenBuffer& record, std::uint64_t frame) {
  const UnknownLayoutBinds& unknown_layout = record.unknown_layout_binds[(frame - 1u) & 1u];
  const bool unknown_layout_rewritten = unknown_layout.frame + 1u == frame && (unknown_layout.mixed || unknown_layout.version != record.version);
  const DrawnVersion& previous = record.drawn[(frame - 1u) & 1u];
  if (previous.frame + 1u == frame) return unknown_layout_rewritten || previous.mixed || previous.version != record.version;
  return unknown_layout_rewritten || record.written_render == frame;
}

// Queues an engine object's destruction so the render thread can erase its records. Call with the queue's lock held.
// Stores the last player render that can still draw what the engine passed to the render thread before the destruction.
// That is the next one, because the engine's frame-end wait keeps the render thread at most one frame behind.
static void QueueEnd(std::vector<EndedObject>* ended, const void* object) {
  const std::shared_lock render_lock(shared_player_render.mutex);
  ended->push_back({.address = reinterpret_cast<std::uintptr_t>(object), .render = shared_player_render.value + 1u});
}

// BatmanAC.exe's render-thread bodies of the scene's primitive remove and add commands, __thiscall on the scene with
// the scene info as argument. A re-attach removes a component's primitive, which deletes its proxy, then adds a new
// scene info and proxy for the same component.
using PrimitiveBodyFunction = void(__thiscall*)(void*, void*);
static PrimitiveBodyFunction remove_primitive_body_trampoline = nullptr;
static PrimitiveBodyFunction add_primitive_body_trampoline = nullptr;
// UObject's FinishDestroy (game thread). For a destroyed component, it runs only after the component's last remove ran
// on the render thread.
using FinishDestroyFunction = void(__thiscall*)(void*);
static FinishDestroyFunction finish_destroy_object_trampoline = nullptr;

static void __fastcall OnRemovePrimitiveBody(void* scene, void*, void* scene_info) {
  RunAtBoundary("out of memory in the primitive remove hook", [&]() {
    const auto* proxy = EngineField<const void*>(scene_info, SCENE_INFO_PROXY_FIELD);
    // Erase the removed primitive's material values, SetMesh values, Ocean draws, rope builds and hashed-key records. A
    // later scene info or proxy at the same address belongs to another primitive.
    resolve_state.drawn_material_values.erase(reinterpret_cast<std::uintptr_t>(scene_info));
    EraseListedRecords(KeyedObject::SCENE_INFO, reinterpret_cast<std::uintptr_t>(scene_info), UINT64_MAX);
    resolve_state.added_scene_infos.erase(reinterpret_cast<std::uintptr_t>(scene_info));
    resolve_state.foliage_before_updates.erase(reinterpret_cast<std::uintptr_t>(proxy));
    resolve_state.rope_builds.erase(reinterpret_cast<std::uintptr_t>(proxy));
    for (std::size_t parameter = 0u; parameter < MESH_PARAMETER_BYTES.size(); ++parameter) {
      resolve_state.mesh_parameter_values.erase((static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(scene_info)) * 8u) + parameter);
    }
    for (std::uint64_t ocean_draw = 0u; ocean_draw < 2u; ++ocean_draw) {
      resolve_state.ocean_draws.erase((static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(proxy)) * 2u) + ocean_draw);
    }
    // Erase the removed scene info's entry, since a later scene info at the same address is another primitive.
    std::optional<ProxyTransform> moved_transform;
    if (const auto moved = resolve_state.proxy_transforms.find(reinterpret_cast<std::uintptr_t>(scene_info)); moved != resolve_state.proxy_transforms.end()) {
      const auto& [moved_primitive, transform] = *moved;
      moved_transform = transform;
      resolve_state.proxy_transforms.erase(moved);
    }
    if (aa_resolving.load() && proxy != nullptr) {
      const auto component = EngineField<std::uintptr_t>(scene_info, SCENE_INFO_COMPONENT_FIELD);
      ProxyTransform shown = {.before = EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD), .frame = resolve_state.player_render};
      // A primitive moved or re-attached since the last player render was last drawn with the LocalToWorld recorded at
      // that time.
      if (moved_transform.has_value() && moved_transform->frame == resolve_state.player_render) {
        shown.before = moved_transform->before;
      }
      // On a second remove before an add, keep the LocalToWorld that last frame was drawn with.
      removed_component_transforms.try_emplace_l(
          component, [&](auto& entry) {
            auto& [removed_component, removed] = entry;
            if (removed.frame != resolve_state.player_render) {
              removed = shown;
            }
          },
          shown);
    }
  });
  remove_primitive_body_trampoline(scene, scene_info);
}

static void __fastcall OnAddPrimitiveBody(void* scene, void*, void* scene_info) {
  add_primitive_body_trampoline(scene, scene_info);
  RunAtBoundary("out of memory in the primitive add hook", [&]() {
    // Last render had no scene info here, so none of its SetMesh inputs apply to this render.
    resolve_state.added_scene_infos.insert_or_assign(reinterpret_cast<std::uintptr_t>(scene_info), resolve_state.player_render);
    const auto component = EngineField<std::uintptr_t>(scene_info, SCENE_INFO_COMPONENT_FIELD);
    std::optional<ProxyTransform> removed;
    removed_component_transforms.erase_if(component, [&](const auto& entry) {
      const auto& [removed_component, transform] = entry;
      removed = transform;
      return true;
    });
    if (aa_resolving.load() && removed.has_value()) {
      // The component was removed before the last player render, so it was not visible last frame.
      const bool removed_since_last_render = removed->frame == resolve_state.player_render;
      resolve_state.proxy_transforms.insert_or_assign(
          reinterpret_cast<std::uintptr_t>(scene_info),
          ProxyTransform{.before = (removed_since_last_render ? removed->before : std::nullopt), .frame = resolve_state.player_render, .added = true});
    }
  });
}

static void __fastcall OnFinishDestroyObject(void* object, void*) {
  removed_component_transforms.erase(reinterpret_cast<std::uintptr_t>(object));
  finish_destroy_object_trampoline(object);
}

// BatmanAC.exe's deleting destructors(flags), __thiscall, ret 4, returning the object.
// - The scene's runs in its release command on the render thread, after every earlier command. Erase its wind-source
//   lists there.
// - The GPU-skin mesh object's runs on an unidentified thread. Queue the removal of the records listed under it.
using DeletingDestructorFunction = void*(__thiscall*)(void*, std::uint32_t);
static DeletingDestructorFunction delete_scene_trampoline = nullptr;
static DeletingDestructorFunction delete_mesh_object_trampoline = nullptr;

static void* __fastcall OnDeleteScene(void* scene, void*, std::uint32_t flags) {
  resolve_state.wind_source_lists.erase(reinterpret_cast<std::uintptr_t>(scene));
  return delete_scene_trampoline(scene, flags);
}

static void* __fastcall OnDeleteMeshObject(void* mesh_object, void*, std::uint32_t flags) {
  RunAtBoundary("out of memory in the engine object end hooks", [&]() {
    const std::unique_lock lock(ended_objects.mutex);
    QueueEnd(&ended_objects.mesh_objects, mesh_object);
  });
  return delete_mesh_object_trampoline(mesh_object, flags);
}

// BatmanAC.exe's FRenderResource::ReleaseResource, __thiscall on the resource, ret (thread not identified). A vertex
// factory's release queues the removal of the records listed under it. No records are listed under other resources.
static DestroyObjectFunction release_render_resource_trampoline = nullptr;

static void __fastcall OnReleaseRenderResource(void* resource, void*) {
  RunAtBoundary("out of memory in the engine object end hooks", [&]() {
    const std::unique_lock lock(ended_objects.mutex);
    QueueEnd(&ended_objects.render_resources, resource);
  });
  release_render_resource_trampoline(resource);
}

}  // namespace batmanac::upscaling
