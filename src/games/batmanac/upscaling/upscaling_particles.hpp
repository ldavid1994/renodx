/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <dxgi.h>
#include <Windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <embed/shaders.h>

#include "./engine_offsets.hpp"
#include "./upscaling_dxbc.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_materials.hpp"
#include "./upscaling_samplers.hpp"

// Translucent effects (glows, light volumes, haze, fog, smoke, fire and the like) take the motion of the surface behind
// them: drawn as usual, and again into the effect color that biases the upscaler toward the current frame. In the later
// post-process groups (the vision modes' overlays) only draws animated by the engine's time go into it. The rain function
// and a few materials that change in place faster than the upscaler follows are held back and replayed at the next
// upscaler entry.
namespace batmanac::upscaling {

// The rain function's draws are held back in world space; a scene caller's translucency draw (the function draws only for
// a translucent blend mode or SoftMasked) and the particle upsample composite are effects.
static EffectDraw EffectDrawOf() {
  if (in_rain_function) return EffectDraw::HELD_BACK_WORLD;
  if (translucency_bracket.held_back != EffectDraw::NONE) return translucency_bracket.held_back;
  if (quad_return_offset == PARTICLE_UPSAMPLE_QUAD_RETURN_OFFSET) return EffectDraw::MASKED;
  if (std::ranges::find(TRANSLUCENCY_SCENE_RETURN_OFFSETS, translucency_bracket.return_offset) != TRANSLUCENCY_SCENE_RETURN_OFFSETS.end()) return EffectDraw::MASKED;
  return EffectDraw::NONE;
}
constexpr UINT SPRITE_QUAD_STREAMED_VERTICES = 6u;

// BatmanAC.exe's mesh emitter data Render(proxy, PDI, view, depth priority group), __thiscall, ret 10h.
using RenderMeshEmitterFunction = void(__thiscall*)(void*, void*, void*, void*, std::uint32_t);
static RenderMeshEmitterFunction render_mesh_emitter_trampoline = nullptr;

static void __fastcall OnRenderMeshEmitter(void* data, void*, void* proxy, void* draw_interface, void* view, std::uint32_t depth_priority_group) {
  RunAtBoundary("out of memory in the mesh emitter render hook", [&]() {
    MeshEmitterPath path = MeshEmitterPath::PER_PARTICLE;
    if (EngineField<std::uintptr_t>(data, MESH_DATA_DEBUG_RENDER_FIELD) != 0u) {
      path = MeshEmitterPath::OTHER;
    } else if ((EngineField<std::uint32_t>(data, MESH_DATA_USE_NX_FLUID_FIELD) & 1u) != 0u) {
      const bool instance_buffers = EngineField<std::uintptr_t>(data, MESH_DATA_INSTANCE_BUFFER_FIELD) != 0u
                                    && EngineField<std::uintptr_t>(data, MESH_DATA_INSTANCED_VERTEX_FACTORY_FIELD) != 0u;
      path = (instance_buffers ? MeshEmitterPath::INSTANCED : MeshEmitterPath::OTHER);
    } else if (EngineField<std::uintptr_t>(data, MESH_DATA_INSTANCED_VERTEX_FACTORY_FIELD) != 0u) {
      path = MeshEmitterPath::INSTANCED_CPU;
    }
    rendering_mesh_emitter = {.data = data, .path = path};
    std::shared_ptr<const PoolUpdate> update;
    {
      const std::shared_lock lock(mesh_particles.mutex);
      if (const auto entry = mesh_particles.emitter_datas.find(reinterpret_cast<std::uintptr_t>(data)); entry != mesh_particles.emitter_datas.end()) {
        const auto& [emitter_data, record] = *entry;
        rendering_mesh_emitter.emitter_template = record.emitter_template;
        rendering_mesh_emitter.emitter_instance = record.emitter_instance;
        rendering_mesh_emitter.spawns = record.spawns;
        rendering_mesh_emitter.pool = record.pool;
        update = record.update;
      }
    }
    // Only the player render's draws replay last frame, so only its frames tell what last frame showed, and only a Render
    // that draws the instances. Every view of the player render draws the update the render thread received for it; its
    // first Render keeps it.
    const bool draws_instances = path == MeshEmitterPath::INSTANCED && (EngineField<std::uint32_t>(data, MESH_DATA_FLAGS_FIELD) & MESH_DATA_VALID_FLAG) != 0u
                                 && EngineField<std::int32_t>(data, MESH_DATA_ACTIVE_COUNT_FIELD) > 0;
    if (update != nullptr && render_bracket.render == SceneRender::PLAYER && draws_instances) {
      const std::uint64_t frame = resolve_state.player_render;
      std::array<ResolveState::DrawnPool, 2>& drawn = resolve_state.drawn_pools[rendering_mesh_emitter.pool];
      if (drawn[0].frame != frame) {
        drawn[1] = std::move(drawn[0]);
        // Pairing reads only the older render's frame, update and ZOffset.
        drawn[1].last_frame = nullptr;
        drawn[0] = {.frame = frame, .update = update, .z_offset = EngineField<float>(data, MESH_DATA_Z_OFFSET_FIELD)};
      }
      const ResolveState::DrawnPool& last = drawn[1];
      if (drawn[0].update == update && drawn[0].last_frame != nullptr) {
        rendering_mesh_emitter.last_frame = drawn[0].last_frame;
      } else if (last.update != nullptr && last.frame + 1u == frame) {
        // Instance k shows last frame's record of the same particle: the same id in the same pool, not added since last
        // frame's update, and held once in both updates.
        auto last_frame = std::make_shared<PoolLastFrame>(
            PoolLastFrame{.records = update->records, .unpaired = std::vector<bool>(update->ids.size(), true), .z_offset = last.z_offset});
        std::unordered_map<std::uint32_t, std::size_t> last_instances;
        for (std::size_t instance = 0u; instance < last.update->ids.size(); ++instance) {
          if (const auto [entry, added] = last_instances.try_emplace(last.update->ids[instance], instance); !added) {
            auto& [last_id, last_instance] = *entry;
            last_instance = SIZE_MAX;
          }
        }
        std::unordered_map<std::uint32_t, std::uint32_t> held;
        for (std::uint32_t id : update->ids) {
          ++held[id];
        }
        for (std::size_t instance = 0u; instance < update->ids.size(); ++instance) {
          const std::uint32_t id = update->ids[instance];
          // Last frame's instance of the id: none when absent, SIZE_MAX when held twice.
          std::optional<std::size_t> last_instance;
          if (const auto found = last_instances.find(id); found != last_instances.end()) {
            const auto& [last_id, held_instance] = *found;
            last_instance = held_instance;
          }
          const bool repeated = held[id] > 1u || last_instance == SIZE_MAX;
          const bool added_since = update->adds[instance] > last.update->serial;
#ifndef NDEBUG
          resolve_state.particle_draws.instances_repeated_id += (repeated ? 1u : 0u);
          resolve_state.particle_draws.instances_added_since += (added_since ? 1u : 0u);
#endif
          if (!last_instance.has_value() || repeated || added_since) continue;
          std::copy_n(last.update->records.begin() + static_cast<std::ptrdiff_t>(*last_instance * POOL_INSTANCE_BYTES), POOL_INSTANCE_BYTES,
                      last_frame->records.begin() + static_cast<std::ptrdiff_t>(instance * POOL_INSTANCE_BYTES));
          last_frame->unpaired[instance] = false;
        }
        rendering_mesh_emitter.last_frame = std::move(last_frame);
        if (drawn[0].update == update) {
          drawn[0].last_frame = rendering_mesh_emitter.last_frame;
        }
      }
    }
#ifndef NDEBUG
    // Without the add-on's Init record: an emitter data without a mesh, which Init skips.
    resolve_state.particle_draws.renders_without_init_record += (rendering_mesh_emitter.emitter_template == 0u ? 1u : 0u);
#endif
  });
  render_mesh_emitter_trampoline(data, proxy, draw_interface, view, depth_priority_group);
  rendering_mesh_emitter = {};
}

// BatmanAC.exe's mesh emitter data Init(selected, emitter instance, mesh, static mesh component, instancing), __thiscall,
// ret 14h, on the game thread. Every mesh emitter data with a mesh runs it before the engine hands the data on (per-particle
// dynamic data, a pool's instanced data, replay data), after the data copied its instance's particles; the instance's
// template (+4) is one per emitter of the particle system, where the mesh may be shared by several emitters.
using InitMeshEmitterDataFunction = void(__thiscall*)(void*, std::uint32_t, void*, void*, void*, std::uint32_t);
static InitMeshEmitterDataFunction init_mesh_emitter_data_trampoline = nullptr;

// The spawn serial of each of an emitter instance's slots now, for an emitter data built from its particles: a slot no
// recorded spawn names holds a particle spawned before the instance's record began. Called with mesh_particles.mutex
// held; throws std::bad_alloc.
static std::shared_ptr<const std::vector<std::uint64_t>> InstanceSpawns(const void* instance) {
  auto spawns = std::make_shared<std::vector<std::uint64_t>>(static_cast<std::size_t>(std::max(EngineField<std::int32_t>(instance, EMITTER_INSTANCE_MAX_ACTIVE_FIELD), 0)));
  if (const auto recorded = mesh_particles.instance_spawns.find(reinterpret_cast<std::uintptr_t>(instance)); recorded != mesh_particles.instance_spawns.end()) {
    const auto& [emitter_instance, recorded_spawns] = *recorded;
    std::copy_n(recorded_spawns.begin(), std::min(recorded_spawns.size(), spawns->size()), spawns->begin());
  }
  return spawns;
}

static void __fastcall OnInitMeshEmitterData(void* data, void*, std::uint32_t selected, void* instance, void* mesh, void* mesh_component, std::uint32_t instancing) {
  // A replay frame's particles sat in slots the live instance's spawn serials do not name.
  const bool replay_frame = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image == REPLAY_INIT_RETURN_OFFSET;
  RunAtBoundary("out of memory in the particle emitter hooks", [&]() {
    const std::unique_lock lock(mesh_particles.mutex);
    MeshParticles::EmitterData& record = mesh_particles.emitter_datas[reinterpret_cast<std::uintptr_t>(data)];
    record.emitter_template = EngineField<std::uintptr_t>(instance, EMITTER_INSTANCE_SPRITE_TEMPLATE_FIELD);
    record.emitter_instance = reinterpret_cast<std::uintptr_t>(instance);
    // Without its instance's spawn serials its particles take the mask. A pool's instanced data pairs its instances by id.
    record.spawns = nullptr;
    if (!replay_frame && instancing == 0u) {
      record.spawns = InstanceSpawns(instance);
    }
  });
  init_mesh_emitter_data_trampoline(data, selected, instance, mesh, mesh_component, instancing);
}

// BatmanAC.exe's sprite emitter instance GetDynamicData(selected), __thiscall, ret 4, on the game thread: a new sprite
// emitter data per call, its copy of the instance's particles and particle indices taken inside; the data holds no
// pointer to its instance. Returns the data (null: none this frame).
using GetDynamicDataFunction = void*(__thiscall*)(void*, std::uint32_t);
static GetDynamicDataFunction get_sprite_dynamic_data_trampoline = nullptr;

static void* __fastcall OnGetSpriteDynamicData(void* instance, void*, std::uint32_t selected) {
  void* const data = get_sprite_dynamic_data_trampoline(instance, selected);
  if (data == nullptr || EngineField<std::uintptr_t>(instance, VTABLE_FIELD) - game_image != SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET) return data;
  RunAtBoundary("out of memory in the particle emitter hooks", [&]() {
    const std::unique_lock lock(mesh_particles.mutex);
    mesh_particles.emitter_datas[reinterpret_cast<std::uintptr_t>(data)] = {
        .emitter_template = EngineField<std::uintptr_t>(instance, EMITTER_INSTANCE_SPRITE_TEMPLATE_FIELD),
        .emitter_instance = reinterpret_cast<std::uintptr_t>(instance),
        .spawns = InstanceSpawns(instance)};
  });
  return data;
}

// BatmanAC.exe's emitter instance PreSpawn(particle), __thiscall, ret 4: every spawn of a particle into an instance's slot
// passes through it, and the slot keeps the particle until the next one.
using PreSpawnFunction = void(__thiscall*)(void*, void*);
static PreSpawnFunction pre_spawn_trampoline = nullptr;

static void __fastcall OnPreSpawn(void* instance, void*, void* particle) {
  pre_spawn_trampoline(instance, particle);
  RunAtBoundary("out of memory in the particle emitter hooks", [&]() {
    const std::uintptr_t vtable_offset = EngineField<std::uintptr_t>(instance, VTABLE_FIELD) - game_image;
    if (vtable_offset != MESH_EMITTER_INSTANCE_VTABLE_OFFSET && vtable_offset != SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET) return;
    const auto* particles = EngineField<const std::byte*>(instance, EMITTER_INSTANCE_PARTICLES_FIELD);
    const auto slot = static_cast<std::size_t>((static_cast<const std::byte*>(particle) - particles) / EngineField<std::int32_t>(instance, EMITTER_INSTANCE_PARTICLE_STRIDE_FIELD));
    const std::unique_lock lock(mesh_particles.mutex);
    std::vector<std::uint64_t>& spawns = mesh_particles.instance_spawns[reinterpret_cast<std::uintptr_t>(instance)];
    if (spawns.size() <= slot) {
      spawns.resize(slot + 1u);
    }
    spawns[slot] = ++mesh_particles.serial;
  });
}

// BatmanAC.exe's particle pool slot add(element, value at +0x18), __thiscall, ret 8, on the game thread: the element,
// its particle id (+0x4) included, goes into the slot after the last one. Only the mesh particle feeder's adds are kept.
using AddPoolSlotFunction = void(__thiscall*)(void*, const void*, std::uint32_t);
static AddPoolSlotFunction add_pool_slot_trampoline = nullptr;

static void __fastcall OnAddPoolSlot(void* pool, void*, const void* element, std::uint32_t value) {
  if (reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image != MESH_POOL_ADD_RETURN_OFFSET) {
    add_pool_slot_trampoline(pool, element, value);
    return;
  }
#ifndef NDEBUG
  bool held = false;
  for (std::int32_t slot = 0; slot < EngineField<std::int32_t>(pool, POOL_SLOT_COUNT_FIELD); ++slot) {
    const std::byte* live = EngineField<const std::byte*>(pool, POOL_SLOTS_FIELD) + static_cast<std::size_t>(slot) * EngineField<std::uint32_t>(pool, POOL_SLOT_STRIDE_FIELD);
    held = held || EngineField<std::uint32_t>(live, POOL_SLOT_ID_FIELD) == EngineField<std::uint32_t>(element, POOL_SLOT_ID_FIELD);
  }
#endif
  add_pool_slot_trampoline(pool, element, value);
  RunAtBoundary("out of memory in the particle emitter hooks", [&]() {
    const std::byte* added = EngineField<const std::byte*>(pool, POOL_SLOTS_FIELD)
                             + static_cast<std::size_t>(EngineField<std::int32_t>(pool, POOL_SLOT_COUNT_FIELD) - 1) * EngineField<std::uint32_t>(pool, POOL_SLOT_STRIDE_FIELD);
    const std::unique_lock lock(mesh_particles.mutex);
#ifndef NDEBUG
    mesh_particles.ids_added_while_live += (held ? 1u : 0u);
#endif
    mesh_particles.pools[reinterpret_cast<std::uintptr_t>(pool)].adds[EngineField<std::uint32_t>(added, POOL_SLOT_ID_FIELD)] = ++mesh_particles.serial;
  });
}

// BatmanAC.exe's pooled mesh particle update(delta time, mode, rate), __thiscall, ret 0Ch, on the game thread. It has its
// owner (+0x44) build a new emitter data (owner +0x18) with one instance record per slot in slot order, before the tick
// removes or reorders any slot.
using UpdateMeshPoolFunction = void(__thiscall*)(void*, float, std::uint32_t, float);
static UpdateMeshPoolFunction update_mesh_pool_trampoline = nullptr;

static void __fastcall OnUpdateMeshPool(void* pool, void*, float delta_time, std::uint32_t mode, float rate) {
#ifndef NDEBUG
  const auto slots_before = EngineField<std::uintptr_t>(pool, POOL_SLOTS_FIELD);
  const auto count_before = EngineField<std::int32_t>(pool, POOL_SLOT_COUNT_FIELD);
#endif
  update_mesh_pool_trampoline(pool, delta_time, mode, rate);
  RunAtBoundary("out of memory in the particle emitter hooks", [&]() {
    const auto data = EngineField<std::uintptr_t>(EngineField<const void*>(pool, POOL_OWNER_FIELD), POOL_OWNER_DATA_FIELD);
    if (data == 0u) return;
    const auto* const emitter_data = reinterpret_cast<const void*>(data);
    const auto count = static_cast<std::size_t>(std::max(EngineField<std::int32_t>(emitter_data, MESH_DATA_ACTIVE_COUNT_FIELD), 0));
    const auto* slots = EngineField<const std::byte*>(pool, POOL_SLOTS_FIELD);
    const auto stride = EngineField<std::uint32_t>(pool, POOL_SLOT_STRIDE_FIELD);
    const std::unique_lock lock(mesh_particles.mutex);
#ifndef NDEBUG
    mesh_particles.updates_moving_slots += (EngineField<std::uintptr_t>(pool, POOL_SLOTS_FIELD) != slots_before || EngineField<std::int32_t>(pool, POOL_SLOT_COUNT_FIELD) != count_before ? 1u : 0u);
#endif
    // The update's Init listed the emitter data it built. An update that built none (an empty pool, or one it skipped)
    // leaves the owner's last one, already taken by its own update.
    const auto entry = mesh_particles.emitter_datas.find(data);
    if (entry == mesh_particles.emitter_datas.end()) return;
    auto& [listed_data, record] = *entry;
    if (record.pool != 0u) return;
    // A data without an update (the engine's records not allocated) is still the pool's: its instanced draw takes the mask.
    record.pool = reinterpret_cast<std::uintptr_t>(pool);
    const auto* written_records = EngineField<const std::byte*>(emitter_data, MESH_DATA_INSTANCE_RECORDS_FIELD);
    // The engine's allocation of the records can fail; the update then exits before it writes any.
    if (written_records == nullptr) return;
    auto update = std::make_shared<PoolUpdate>(PoolUpdate{.serial = ++mesh_particles.serial, .records = {written_records, written_records + count * POOL_INSTANCE_BYTES}});
    update->ids.reserve(count);
    update->adds.reserve(count);
    const MeshParticles::Pool& pool_record = mesh_particles.pools[reinterpret_cast<std::uintptr_t>(pool)];
    for (std::size_t slot = 0u; slot < count; ++slot) {
      const auto id = EngineField<std::uint32_t>(slots + slot * stride, POOL_SLOT_ID_FIELD);
      std::uint64_t last_add = 0u;
      if (const auto add = pool_record.adds.find(id); add != pool_record.adds.end()) {
        const auto& [added_id, add_serial] = *add;
        last_add = add_serial;
      }
      update->ids.push_back(id);
      update->adds.push_back(last_add);
    }
    record.update = std::move(update);
  });
}
static DestroyObjectFunction destroy_mesh_pool_trampoline = nullptr;

static void __fastcall OnDestroyMeshPool(void* pool, void*) {
  RunAtBoundary("out of memory in the engine object end hooks", [&]() {
    const std::unique_lock lock(mesh_particles.mutex);
    mesh_particles.pools.erase(reinterpret_cast<std::uintptr_t>(pool));
    QueueEnd(&mesh_particles.ended_pools, pool);
  });
  destroy_mesh_pool_trampoline(pool);
}

// BatmanAC.exe's emitter data base destructor body, __thiscall, which every emitter data's destructor (mesh and sprite
// included) runs last: its record goes with it, so a later emitter data at the same address never reads it.
static DestroyObjectFunction destroy_emitter_data_trampoline = nullptr;

static void __fastcall OnDestroyEmitterData(void* data, void*) {
  {
    const std::unique_lock lock(mesh_particles.mutex);
    mesh_particles.emitter_datas.erase(reinterpret_cast<std::uintptr_t>(data));
  }
  destroy_emitter_data_trampoline(data);
}

// BatmanAC.exe's emitter instance base destructor body, __thiscall, which every emitter instance's destructor (mesh and
// sprite included) runs: the instance's spawn serials go with it, so a later instance at the same address starts without
// them, and the render thread's records of it are queued to end.
static DestroyObjectFunction destroy_emitter_instance_trampoline = nullptr;

static void __fastcall OnDestroyEmitterInstance(void* instance, void*) {
  RunAtBoundary("out of memory in the engine object end hooks", [&]() {
    const std::unique_lock lock(mesh_particles.mutex);
    mesh_particles.instance_spawns.erase(reinterpret_cast<std::uintptr_t>(instance));
    QueueEnd(&mesh_particles.ended_instances, instance);
  });
  destroy_emitter_instance_trampoline(instance);
}

// BatmanAC.exe's particle instanced mesh vertex factory shader parameters' Set(shader, vertex factory, view), which the
// pools' and the APEX instanced factories share: it writes the view's PreViewTranslation (+0x240) through the
// instanced translation parameter (+0x10: VS constant slot, byte offset, size) into the RHI's copy of that slot, at most
// 12 bytes. __thiscall with three stack arguments: ret 0Ch.
using SetInstancedMeshParametersFunction = void(__thiscall*)(void*, void*, void*, void*);
static SetInstancedMeshParametersFunction set_instanced_mesh_parameters_trampoline = nullptr;

static void __fastcall OnSetInstancedMeshParameters(void* parameters, void*, void* shader, void* vertex_factory, void* view) {
  set_instanced_mesh_parameters_trampoline(parameters, shader, vertex_factory, view);
  RunAtBoundary("out of memory in the instanced mesh Set hook", [&]() {
    // A shader without its RHI object binds no D3D shader, so no draw reads its parameter.
    const void* const vertex_shader_resource = EngineField<const void*>(shader, SHADER_VERTEX_SHADER_FIELD);
    if (vertex_shader_resource == nullptr) return;
    const auto vertex_shader = EngineField<std::uintptr_t>(vertex_shader_resource, VERTEX_SHADER_RHI_D3D_SHADER_FIELD);
    const InstancedTranslationParameter parameter = {
        .slot = EngineField<std::uint16_t>(parameters, INSTANCED_TRANSLATION_PARAMETER_FIELD),
        .offset = EngineField<std::uint16_t>(parameters, INSTANCED_TRANSLATION_PARAMETER_FIELD + 2u),
        .size = std::min(EngineField<std::uint16_t>(parameters, INSTANCED_TRANSLATION_PARAMETER_FIELD + 4u), INSTANCED_TRANSLATION_MAX_BYTES)};
    instanced_translation_parameters.lazy_emplace_l(
        vertex_shader,
        [&](auto& entry) {
          auto& [shader_key, kept] = entry;
          const bool conflicts = !kept.conflicting && (kept.slot != parameter.slot || kept.offset != parameter.offset || kept.size != parameter.size);
          kept.conflicting = kept.conflicting || conflicts;
#ifndef NDEBUG
          instanced_translation_conflicts += (conflicts ? 1u : 0u);
#endif
        },
        [&](const auto& construct) { construct(vertex_shader, parameter); });
  });
}

// The D3D11 RHI's DrawIndexedPrimitiveUP(primitive type, min vertex, vertex count, primitive count, index data, index
// stride, vertex data, vertex stride): it copies the CPU's indices and vertices into the RHI's ring buffers, at new
// offsets each call, and draws them there. __thiscall with eight stack arguments: ret 20h.
using DrawIndexedPrimitiveUpFunction = void(__thiscall*)(void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, const void*, std::uint32_t,
                                                         const void*, std::uint32_t);
static DrawIndexedPrimitiveUpFunction draw_indexed_primitive_up_trampoline = nullptr;

// The sprite fill's last call on this thread, until the RHI draws what it wrote: its emitter data, its vertex block (the
// RHI's scratch buffer the draw from CPU data hands on) and each quad's particle slot in the instance, after the sort.
struct SpriteFill {
  const void* data = nullptr;
  const std::byte* vertices = nullptr;
  std::vector<std::uint16_t> slots;
};
static thread_local SpriteFill sprite_fill;

static void __fastcall OnDrawIndexedPrimitiveUp(void* rhi, void*, std::uint32_t primitive_type, std::uint32_t min_vertex, std::uint32_t vertex_count,
                                                std::uint32_t primitive_count, const void* index_data, std::uint32_t index_stride, const void* vertex_data,
                                                std::uint32_t vertex_stride) {
  cpu_data_draw = {.indices = static_cast<const std::byte*>(index_data), .index_stride = index_stride, .vertex_count = vertex_count,
                   .vertices = static_cast<const std::byte*>(vertex_data), .vertex_stride = vertex_stride};
  draw_indexed_primitive_up_trampoline(rhi, primitive_type, min_vertex, vertex_count, primitive_count, index_data, index_stride, vertex_data, vertex_stride);
  cpu_data_draw = {};
  sprite_fill.data = nullptr;
  sprite_fill.vertices = nullptr;
}

// BatmanAC.exe's sprite emitter data fill(vertices, indices, order), __thiscall, ret 0Ch, on the render thread inside the
// RHI's DrawMesh, before the draw from CPU data: quad i (vertices 4i to 4i + 3) shows the particle in slot
// WORD [[data + 0xA4] + 2k], k the index position of order entry i (i without an order), for the first
// min(data + 0x90, data + 0xCC) particles (all of data + 0x90 when + 0xCC is negative). It returns 1.
using FillSpriteVerticesFunction = std::uint32_t(__thiscall*)(void*, void*, void*, const void*);
static FillSpriteVerticesFunction fill_sprite_vertices_trampoline = nullptr;

static std::uint32_t __fastcall OnFillSpriteVertices(void* data, void*, void* vertices, void* indices, const void* order) {
  const std::uint32_t result = fill_sprite_vertices_trampoline(data, vertices, indices, order);
  sprite_fill.data = nullptr;
  RunAtBoundary("out of memory in the sprite fill hook", [&]() {
    // Only the player render keeps sprite history; other renders' depth-writing sprites take the mask.
    if (!aa_resolving.load() || render_bracket.render != SceneRender::PLAYER) return;
    const auto particle_count = EngineField<std::int32_t>(data, SPRITE_DATA_PARTICLE_COUNT_FIELD);
    const auto max_drawn = EngineField<std::int32_t>(data, SPRITE_DATA_MAX_DRAWN_FIELD);
    const auto quads = static_cast<std::size_t>(std::max((max_drawn >= 0 && max_drawn < particle_count ? max_drawn : particle_count), 0));
    const auto* particle_indices = EngineField<const std::uint16_t*>(data, SPRITE_DATA_PARTICLE_INDICES_FIELD);
    sprite_fill.slots.resize(quads);
    for (std::size_t quad = 0u; quad < quads; ++quad) {
      const std::size_t position = (order != nullptr ? EngineField<std::uint32_t>(order, quad * SPRITE_ORDER_ENTRY_BYTES) : quad);
      sprite_fill.slots[quad] = particle_indices[position];
    }
    sprite_fill.data = data;
    sprite_fill.vertices = static_cast<const std::byte*>(vertices);
  });
  return result;
}

static void __fastcall OnDrawPrimitiveUp(void* rhi, void*, std::uint32_t primitive_type, std::uint32_t primitive_count, const void* vertex_data, std::uint32_t vertex_stride) {
  const PrimitiveUpVertices outer = primitive_up_vertices;
  primitive_up_vertices = {.data = static_cast<const std::byte*>(vertex_data), .stride = vertex_stride};
  draw_primitive_up_trampoline(rhi, primitive_type, primitive_count, vertex_data, vertex_stride);
  primitive_up_vertices = outer;
}

static std::uintptr_t __fastcall OnRainRender(void* proxy, void*, void* a1, void* a2, void* a3, void* a4) {
  const bool outer = in_rain_function;
  in_rain_function = true;
  const std::uintptr_t result = rain_render_trampoline(proxy, a1, a2, a3, a4);
  in_rain_function = outer;
  return result;
}

// Every vertex buffer slot an input layout can be read at.
constexpr UINT RECORDED_VERTEX_BUFFER_SLOTS = CAPTURED_VERTEX_BUFFER_SLOTS;
constexpr UINT RECORDED_RESOURCE_SLOTS = 32u;
constexpr UINT RECORDED_SAMPLER_SLOTS = D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT;
// The vertex and pixel stages of a held-back draw's constants.
constexpr std::size_t RECORDED_CONSTANT_STAGES = 2u;

// The game's state at a held-back draw. Its streams are the engine's buffers, checked against the engine's writes at the
// replay, or DrawPrimitiveUP's vertices as the CPU handed them; its constants are the engine RHI's CPU copies.
struct RecordedDraw {
  // Owned by the slot and reused from frame to frame: the uploads of the CPU's values, made and filled at the draw.
  std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, RECORDED_CONSTANT_STAGES> constant_uploads = {};
  ID3D11Buffer* cpu_vertex_upload = nullptr;
  // Slot 0 was DrawPrimitiveUP's ring buffer: the replay binds cpu_vertex_upload there.
  bool draws_cpu_vertices = false;
  // The constant slots bound at the draw, whose uploads the replay binds.
  std::array<std::bitset<VERTEX_CONSTANT_SLOTS>, RECORDED_CONSTANT_STAGES> constant_slots = {};

  ID3D11InputLayout* input_layout = nullptr;
  D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  std::array<ID3D11Buffer*, RECORDED_VERTEX_BUFFER_SLOTS> vertex_buffers = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> strides = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> offsets = {};
  ID3D11Buffer* index_buffer = nullptr;
  DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
  UINT index_offset = 0u;
  // The engine's write version of each vertex buffer the input layout reads, then the index buffer, at the draw (0: a
  // record without a write yet); none for a slot not compared: unbound, not read, or DrawPrimitiveUP's vertices.
  std::array<std::optional<std::uint64_t>, RECORDED_VERTEX_BUFFER_SLOTS + 1u> buffer_versions = {};
  ID3D11VertexShader* vertex_shader = nullptr;
  ID3D11GeometryShader* geometry_shader = nullptr;
  ID3D11PixelShader* pixel_shader = nullptr;
  std::array<ID3D11ShaderResourceView*, RECORDED_RESOURCE_SLOTS> pixel_resources = {};
  std::array<ID3D11SamplerState*, RECORDED_SAMPLER_SLOTS> pixel_samplers = {};
  // The pixel sampler slots that held twins at the draw, one bit each.
  std::uint32_t twinned_sampler_slots = 0u;
  ID3D11RasterizerState* rasterizer_state = nullptr;
  D3D11_VIEWPORT viewport = {};
  D3D11_RECT scissor = {};
  ID3D11BlendState* blend_state = nullptr;
  std::array<float, 4> blend_factor = {};
  UINT sample_mask = 0u;
  ID3D11DepthStencilState* depth_state = nullptr;
  UINT stencil_ref = 0u;
  ID3D11RenderTargetView* render_target = nullptr;
  ID3D11DepthStencilView* depth_view = nullptr;
  DrawArguments arguments = {};
  bool world_space = false;
  std::uint32_t pixel_shader_hash = 0u;
};

// Draws held back until the upscaler's entry replays them into the scene color surface with their recorded viewports,
// world-space draws after the upscale moved by the jitter; the engine's copy of the surface follows. Render thread only.
struct ParticleRecorder {
  std::vector<RecordedDraw> draws;
  std::size_t count = 0u;
  // The last game depth state (null: the default) an effect-color redraw needed without depth and stencil writes,
  // referenced so that its address names it, and that copy.
  ID3D11DepthStencilState* no_write_source_state = nullptr;
  ID3D11DepthStencilState* no_write_depth_state = nullptr;
};
static ParticleRecorder particle_recorder;

static void ReleaseRecordedReferences(RecordedDraw* draw) {
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&draw->input_layout);
  for (ID3D11Buffer*& buffer : draw->vertex_buffers) {
    release(&buffer);
  }
  release(&draw->index_buffer);
  release(&draw->vertex_shader);
  release(&draw->geometry_shader);
  release(&draw->pixel_shader);
  for (ID3D11ShaderResourceView*& view : draw->pixel_resources) {
    release(&view);
  }
  for (ID3D11SamplerState*& sampler : draw->pixel_samplers) {
    release(&sampler);
  }
  release(&draw->rasterizer_state);
  release(&draw->blend_state);
  release(&draw->depth_state);
  release(&draw->render_target);
  release(&draw->depth_view);
}

// Drops held-back draws that were not replayed and, on teardown, the slots' uploads.
static void ClearRecordedDraws(bool release_uploads) {
  for (std::size_t i = 0u; i < particle_recorder.count; ++i) {
    ReleaseRecordedReferences(&particle_recorder.draws[i]);
  }
  particle_recorder.count = 0u;
  if (!release_uploads) return;
  for (ID3D11DepthStencilState** state : {&particle_recorder.no_write_source_state, &particle_recorder.no_write_depth_state}) {
    if (*state != nullptr) {
      (*state)->Release();
      *state = nullptr;
    }
  }
  for (RecordedDraw& draw : particle_recorder.draws) {
    for (auto& stage_uploads : draw.constant_uploads) {
      for (ID3D11Buffer* upload : stage_uploads) {
        if (upload != nullptr) {
          upload->Release();
        }
      }
    }
    if (draw.cpu_vertex_upload != nullptr) {
      draw.cpu_vertex_upload->Release();
    }
  }
  particle_recorder.draws.clear();
}

// A draw of the player render before the upscaler pass, as the engine's brackets make it: a held-back one is recorded and
// replayed at the next upscaler entry (over the upscaler's output, into the scene after a failed upscale, or before the
// upscale at group 1's effect call); an effect into the engine's scene color surface is drawn again into the effect color.
// In the later groups an effect is a draw whose material's pixel constants follow the engine's time, whatever its
// bracket. True when the draw was recorded, so the original is skipped.
[[nodiscard]] static bool RecordParticleDraw(ID3D11DeviceContext* context, const DrawArguments& draw, std::uint32_t vertex_shader_hash, std::uint32_t pixel_shader_hash, EffectDraw effect_draw,
                                             bool in_later_group, bool time_driven) {
  const bool held_back = (effect_draw == EffectDraw::HELD_BACK_WORLD || effect_draw == EffectDraw::HELD_BACK_SCREEN);
  const bool masked = !held_back && (in_later_group ? time_driven : effect_draw == EffectDraw::MASKED);
  if (!held_back && !masked) return CountSkip(Skip::PARTICLE_OUTSIDE_EFFECTS, pixel_shader_hash);
#ifndef NDEBUG
  if (held_back && particle_replay_test != 0.f) return CountSkip(Skip::PARTICLE_NO_RESOLVE, 0u);
#endif

  RecordedDraw recorded = {};
  recorded.pixel_shader_hash = pixel_shader_hash;
  context->OMGetBlendState(&recorded.blend_state, recorded.blend_factor.data(), &recorded.sample_mask);
  context->OMGetDepthStencilState(&recorded.depth_state, &recorded.stencil_ref);
  context->OMGetRenderTargets(1u, &recorded.render_target, &recorded.depth_view);
  bool into_scene_color = false;
  ID3D11Texture2D* const scene_color_texture = ReadSceneColorSurface().texture;
  if (recorded.render_target != nullptr) {
    ID3D11Resource* target_resource = nullptr;
    recorded.render_target->GetResource(&target_resource);
    target_resource->Release();
    into_scene_color = target_resource == static_cast<ID3D11Resource*>(scene_color_texture);
  }
  if (!into_scene_color) {
    ReleaseRecordedReferences(&recorded);
    return CountSkip(Skip::PARTICLE_NOT_QUALIFYING, pixel_shader_hash);
  }
  // Drawn again over black into the effect color with the game's blend and depth, so that it holds what the effects add
  // to each pixel; the game then draws it as usual.
  if (masked) {
    // The upscaler makes the effect color at the scene color's size; until it remakes it after a resize, no redraw.
    D3D11_TEXTURE2D_DESC scene_color_desc = {};
    scene_color_texture->GetDesc(&scene_color_desc);
    if (scene_color_desc.Width != resolve_state.width || scene_color_desc.Height != resolve_state.height) {
      ReleaseRecordedReferences(&recorded);
      return CountSkip(Skip::PARTICLE_EFFECT_COLOR_SIZE, 0u);
    }
    if (const ComputeTarget& effect_color = resolve_state.outputs[2]; effect_color.rtv.handle != 0u) {
      auto* effect_rtv = reinterpret_cast<ID3D11RenderTargetView*>(effect_color.rtv.handle);
      // A draw that writes depth or stencil is drawn again without those writes: the game's draw follows and must
      // still pass its depth and stencil tests against the values it is about to write.
      CD3D11_DEPTH_STENCIL_DESC no_write_desc{CD3D11_DEFAULT{}};
      if (recorded.depth_state != nullptr) {
        recorded.depth_state->GetDesc(&no_write_desc);
      }
      const bool writes_depth = no_write_desc.DepthEnable && no_write_desc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO;
      const bool writes_stencil = no_write_desc.StencilEnable && no_write_desc.StencilWriteMask != 0u;
      ID3D11DepthStencilState* redraw_depth_state = recorded.depth_state;
      if (writes_depth || writes_stencil) {
        if (particle_recorder.no_write_depth_state == nullptr || recorded.depth_state != particle_recorder.no_write_source_state) {
          for (ID3D11DepthStencilState** state : {&particle_recorder.no_write_source_state, &particle_recorder.no_write_depth_state}) {
            if (*state != nullptr) {
              (*state)->Release();
              *state = nullptr;
            }
          }
          no_write_desc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
          no_write_desc.StencilWriteMask = 0u;
          ID3D11Device* device = nullptr;
          context->GetDevice(&device);
          const HRESULT result = device->CreateDepthStencilState(&no_write_desc, &particle_recorder.no_write_depth_state);
          device->Release();
          if (FAILED(result)) {
            WarnOnce("cannot create a depth state without writes; effects that write depth or stencil get no effect color", result);
            ReleaseRecordedReferences(&recorded);
            return false;
          }
          particle_recorder.no_write_source_state = recorded.depth_state;
          if (recorded.depth_state != nullptr) {
            recorded.depth_state->AddRef();
          }
        }
        redraw_depth_state = particle_recorder.no_write_depth_state;
      }
      if (resolve_state.effect_color_frame != resolve_state.player_render) {
        constexpr std::array<float, 4> BLACK = {};
        context->ClearRenderTargetView(effect_rtv, BLACK.data());
        resolve_state.effect_color_frame = resolve_state.player_render;
      }
      std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> render_targets = {};
      context->OMGetRenderTargets(static_cast<UINT>(render_targets.size()), render_targets.data(), nullptr);
      context->OMSetRenderTargets(1u, &effect_rtv, recorded.depth_view);
      if (redraw_depth_state != recorded.depth_state) {
        context->OMSetDepthStencilState(redraw_depth_state, recorded.stencil_ref);
      }
      IssueDraw(context, draw);
      // A museum glass draw also writes its device depth where it passes the game's depth test, into a target whose MIN
      // blend keeps the nearest pane (a smaller device depth is nearer); the prepare pass gives that pane the camera's
      // motion. Its shader reads SV_Position from the register the game's vertex shader writes it to.
      if (const ComputeTarget& glass_depth = resolve_state.outputs[3]; translucency_bracket.museum_glass && glass_depth.rtv.handle != 0u) {
        ID3D11GeometryShader* geometry_shader = nullptr;
        context->GSGetShader(&geometry_shader, nullptr, nullptr);
        ID3D11HullShader* hull_shader = nullptr;
        context->HSGetShader(&hull_shader, nullptr, nullptr);
        const bool other_stages = geometry_shader != nullptr || hull_shader != nullptr;
        for (IUnknown* stage : std::initializer_list<IUnknown*>{geometry_shader, hull_shader}) {
          if (stage != nullptr) {
            stage->Release();
          }
        }
        const bool less_test = no_write_desc.DepthEnable != FALSE && (no_write_desc.DepthFunc == D3D11_COMPARISON_LESS || no_write_desc.DepthFunc == D3D11_COMPARISON_LESS_EQUAL);
        std::uint32_t position_register = UINT32_MAX;
        if (less_test && !other_stages) {
          const std::shared_lock lock(motion_shaders.mutex);
          if (const auto found = motion_shaders.vertex_shaders.find(vertex_shader_hash); found != motion_shaders.vertex_shaders.end()) {
            const auto& [hash, shader] = *found;
            position_register = shader.position_register;
          }
        }
        ID3D11PixelShader* glass_shader = nullptr;
        if (position_register < resolve_state.glass_depth_shaders.size()) {
          glass_shader = resolve_state.glass_depth_shaders[position_register];
          if (glass_shader == nullptr && !resolve_state.glass_depth_failures.test(position_register)) {
            const std::vector<std::uint8_t> code = dxbc::MovePositionInput(__upscaling_glass_depth, position_register);
            ID3D11Device* device = nullptr;
            context->GetDevice(&device);
            const HRESULT result = device->CreatePixelShader(code.data(), code.size(), nullptr, &glass_shader);
            device->Release();
            if (FAILED(result)) {
              WarnOnce("cannot create the glass depth shader for a vertex shader's position register; its museum glass keeps the motion behind it", result);
              resolve_state.glass_depth_failures.set(position_register);
            }
            resolve_state.glass_depth_shaders[position_register] = glass_shader;
          }
        }
        if (glass_shader != nullptr) {
          auto* glass_rtv = reinterpret_cast<ID3D11RenderTargetView*>(glass_depth.rtv.handle);
          if (resolve_state.glass_depth_frame != resolve_state.player_render) {
            constexpr std::array<float, 4> NOTHING_DRAWN = {1.f, 1.f, 1.f, 1.f};
            context->ClearRenderTargetView(glass_rtv, NOTHING_DRAWN.data());
            resolve_state.glass_depth_frame = resolve_state.player_render;
          }
          ID3D11PixelShader* game_pixel_shader = nullptr;
          context->PSGetShader(&game_pixel_shader, nullptr, nullptr);
          context->OMSetRenderTargets(1u, &glass_rtv, recorded.depth_view);
          context->OMSetBlendState(resolve_state.glass_depth_blend_state, nullptr, 0xFFFFFFFFu);
          context->PSSetShader(glass_shader, nullptr, 0u);
          IssueDraw(context, draw);
          context->PSSetShader(game_pixel_shader, nullptr, 0u);
          context->OMSetBlendState(recorded.blend_state, recorded.blend_factor.data(), recorded.sample_mask);
          if (game_pixel_shader != nullptr) {
            game_pixel_shader->Release();
          }
        }
#ifndef NDEBUG
        std::size_t outcome = 7u;
        if (!less_test) {
          outcome = 5u;
        } else if (other_stages) {
          outcome = 6u;
        } else if (glass_shader != nullptr) {
          outcome = (no_write_desc.DepthFunc == D3D11_COMPARISON_LESS ? 3u : 4u);
        }
        ++resolve_state.draw_bracket.museum_glass[outcome];
#endif
      }
      if (redraw_depth_state != recorded.depth_state) {
        context->OMSetDepthStencilState(recorded.depth_state, recorded.stencil_ref);
      }
      context->OMSetRenderTargets(static_cast<UINT>(render_targets.size()), render_targets.data(), recorded.depth_view);
#ifndef NDEBUG
      if (time_driven) {
        ++resolve_state.draw_bracket.later_group_time_walks[3];
      }
#endif
      for (ID3D11RenderTargetView* render_target : render_targets) {
        if (render_target != nullptr) {
          render_target->Release();
        }
      }
    }
    ReleaseRecordedReferences(&recorded);
    return false;
  }

  if (particle_recorder.count == particle_recorder.draws.size()) {
    particle_recorder.draws.emplace_back();
  }
  RecordedDraw& slot = particle_recorder.draws[particle_recorder.count];
  // The slot keeps its uploads; everything else comes from this draw.
  recorded.constant_uploads = slot.constant_uploads;
  recorded.cpu_vertex_upload = slot.cpu_vertex_upload;
  auto return_uploads = [&]() {
    slot.constant_uploads = recorded.constant_uploads;
    slot.cpu_vertex_upload = recorded.cpu_vertex_upload;
    ReleaseRecordedReferences(&recorded);
  };

  context->IAGetInputLayout(&recorded.input_layout);
  context->IAGetPrimitiveTopology(&recorded.topology);
  context->VSGetShader(&recorded.vertex_shader, nullptr, nullptr);
  context->GSGetShader(&recorded.geometry_shader, nullptr, nullptr);
  context->PSGetShader(&recorded.pixel_shader, nullptr, nullptr);
  context->PSGetShaderResources(0u, RECORDED_RESOURCE_SLOTS, recorded.pixel_resources.data());
  context->PSGetSamplers(0u, RECORDED_SAMPLER_SLOTS, recorded.pixel_samplers.data());
  // Recorded with the game's samplers; a replay binds their twins at the slots that held twins while BindsBiasedSamplers()
  // holds (before the upscale, LOD bias on), else these.
  recorded.twinned_sampler_slots = SwapTwinsForGameSamplers(recorded.pixel_samplers);
  context->RSGetState(&recorded.rasterizer_state);
  UINT viewport_count = 1u;
  context->RSGetViewports(&viewport_count, &recorded.viewport);
  UINT scissor_count = 1u;
  context->RSGetScissorRects(&scissor_count, &recorded.scissor);
  recorded.arguments = draw;
  recorded.world_space = effect_draw == EffectDraw::HELD_BACK_WORLD;

  // The engine's write version of a buffer the draw binds. One without a lock record gets a record at version 0, so that
  // a first engine lock before the replay shows as a rewrite; none for an RHI ring buffer (DYNAMIC without a record).
  auto engine_version = [](ID3D11Buffer* buffer) {
    std::optional<std::uint64_t> version;
    auto read_version = [&]() {
      engine_written.if_contains(reinterpret_cast<std::uintptr_t>(buffer), [&](const auto& entry) {
        const auto& [key, record] = entry;
        version = record.version;
      });
    };
    read_version();
    if (!version.has_value() && RecordDrawnBuffer(buffer) != 0u) {
      read_version();
    }
    return version;
  };
  auto is_dynamic = [](ID3D11Buffer* buffer) {
    D3D11_BUFFER_DESC desc = {};
    buffer->GetDesc(&desc);
    return desc.Usage == D3D11_USAGE_DYNAMIC;
  };
  std::bitset<RECORDED_VERTEX_BUFFER_SLOTS> read_slots;
  // A layout not known reads every slot: each bound buffer is kept.
  [[maybe_unused]] const bool known_layout = ReadVertexSlotsOf(recorded.input_layout, &read_slots);
  // A DYNAMIC buffer no engine lock wrote is an RHI ring buffer, rewritten before the replay: kept only as
  // DrawPrimitiveUP's vertices, which the RHI copies to slot 0 and the slot's upload takes now.
  context->IAGetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, recorded.vertex_buffers.data(), recorded.strides.data(), recorded.offsets.data());
  for (UINT i = 0u; i < RECORDED_VERTEX_BUFFER_SLOTS; ++i) {
    ID3D11Buffer* const buffer = recorded.vertex_buffers[i];
    if (buffer == nullptr || !read_slots.test(i)) continue;
    if (const std::optional<std::uint64_t> version = engine_version(buffer); version.has_value()) {
      recorded.buffer_versions[i] = *version;
      continue;
    }
    if (!is_dynamic(buffer)) {
      return_uploads();
      return false;
    }
    if (i != 0u || draw.indexed || primitive_up_vertices.data == nullptr || primitive_up_vertices.stride != recorded.strides[0]) {
      return_uploads();
      return CountSkip(Skip::PARTICLE_RING_BUFFER, pixel_shader_hash);
    }
    const UINT bytes = draw.count * primitive_up_vertices.stride;
    D3D11_BUFFER_DESC upload_desc = {};
    if (recorded.cpu_vertex_upload != nullptr) {
      recorded.cpu_vertex_upload->GetDesc(&upload_desc);
    }
    if (recorded.cpu_vertex_upload == nullptr || upload_desc.ByteWidth < bytes) {
      if (recorded.cpu_vertex_upload != nullptr) {
        recorded.cpu_vertex_upload->Release();
        recorded.cpu_vertex_upload = nullptr;
      }
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      const D3D11_BUFFER_DESC created_desc = {.ByteWidth = bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
      const HRESULT result = device->CreateBuffer(&created_desc, nullptr, &recorded.cpu_vertex_upload);
      device->Release();
      if (FAILED(result)) {
        WarnOnce("cannot upload a held-back draw's vertices; it is drawn in place, before the upscaler", result);
        return_uploads();
        return false;
      }
    }
    const D3D11_BOX box = {.left = 0u, .top = 0u, .front = 0u, .right = bytes, .bottom = 1u, .back = 1u};
    context->UpdateSubresource(recorded.cpu_vertex_upload, 0u, &box, primitive_up_vertices.data, 0u, 0u);
    recorded.draws_cpu_vertices = true;
  }
  if (draw.indexed) {
    context->IAGetIndexBuffer(&recorded.index_buffer, &recorded.index_format, &recorded.index_offset);
    if (recorded.index_buffer != nullptr) {
      const std::optional<std::uint64_t> version = engine_version(recorded.index_buffer);
      if (!version.has_value()) {
        const bool ring_buffer = is_dynamic(recorded.index_buffer);
        return_uploads();
        if (ring_buffer) return CountSkip(Skip::PARTICLE_RING_BUFFER, pixel_shader_hash);
        return false;
      }
      recorded.buffer_versions[RECORDED_VERTEX_BUFFER_SLOTS] = *version;
    }
  }

  // The values of the constant buffers the draw's shaders declare, as the engine RHI's CPU copies have them, uploaded into
  // the slot's own buffers. A shader not known declares every slot.
  std::array<std::uint16_t, RECORDED_CONSTANT_STAGES> declared_slots = {UINT16_MAX, UINT16_MAX};
  {
    const std::shared_lock lock(motion_shaders.mutex);
    if (const auto shader = motion_shaders.vertex_shaders.find(vertex_shader_hash); shader != motion_shaders.vertex_shaders.end()) {
      const auto& [hash, motion_shader] = *shader;
      declared_slots[0] = motion_shader.constant_slots;
    }
    if (const auto shader = motion_shaders.pixel_constant_slots.find(pixel_shader_hash); shader != motion_shaders.pixel_constant_slots.end()) {
      const auto& [hash, constant_slots] = *shader;
      declared_slots[1] = constant_slots;
    }
  }
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> game_constants = {};
  for (std::size_t stage = 0u; stage < RECORDED_CONSTANT_STAGES; ++stage) {
    if (stage == 0u) {
      context->VSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, game_constants.data());
    } else {
      context->PSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, game_constants.data());
    }
    std::array<std::span<const float>, VERTEX_CONSTANT_SLOTS> engine_bytes = {};
    bool without_engine_bytes = false;
    for (UINT slot_index = 0u; slot_index < VERTEX_CONSTANT_SLOTS; ++slot_index) {
      ID3D11Buffer* const bound = game_constants[slot_index];
      if (bound == nullptr) continue;
      if ((declared_slots[stage] & (1u << slot_index)) != 0u) {
        engine_bytes[slot_index] = EngineConstants((stage == 0u ? 0u : PIXEL_STAGE), slot_index, bound);
        without_engine_bytes = without_engine_bytes || engine_bytes[slot_index].empty();
      }
      bound->Release();
      game_constants[slot_index] = nullptr;
    }
    if (without_engine_bytes) {
      return_uploads();
      return CountSkip(Skip::PARTICLE_NO_ENGINE_CONSTANTS, pixel_shader_hash);
    }
    for (UINT slot_index = 0u; slot_index < VERTEX_CONSTANT_SLOTS; ++slot_index) {
      if (engine_bytes[slot_index].empty()) continue;
      if (!UploadConstants(context, engine_bytes[slot_index], &recorded.constant_uploads[stage][slot_index],
                           "cannot upload a held-back draw's constants; it is drawn in place, before the upscaler")) {
        return_uploads();
        return false;
      }
      recorded.constant_slots[stage].set(slot_index);
    }
  }
  slot = std::move(recorded);
  ++particle_recorder.count;
  ++resolve_state.recorded_particle_draws;
  return true;
}

// A pool's or CPU-instanced emitter's instanced draw replays its instance stream from last frame's records, in the slot
// bound with the engine's instance buffer, which the draw's Render creates on its first draw of the emitter data: that
// slot, whether the engine draws as many instances as its emitter data counts (one per record), the instanced
// translation parameter the engine's Set kept for the draw's vertex shader, and a CPU-instanced emitter's instances
// paired with last frame's.
static void PairPoolInstances(reshade::api::command_list* cmd_list, const DrawArguments& draw,
                              const std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS>& current_vertex_buffers, MarkedDraw* marked) {
  const std::uint64_t frame = resolve_state.player_render;
  const auto* const instance_buffer = EngineField<const void*>(rendering_mesh_emitter.data, MESH_DATA_INSTANCE_BUFFER_FIELD);
  const std::uintptr_t engine_instances = (instance_buffer != nullptr ? EngineBufferKey(EngineField<const void*>(instance_buffer, INSTANCE_BUFFER_RHI_BUFFER_FIELD)) : 0u);
  for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
    if (engine_instances != 0u && reinterpret_cast<std::uintptr_t>(current_vertex_buffers[slot]) == engine_instances) {
      marked->pool_instance_slot = slot;
    }
  }
  marked->pool_instance_stream = marked->pool_instance_slot.has_value()
                                 && draw.instance_count == static_cast<UINT>(std::max(EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_COUNT_FIELD), 0));
  const auto bound_vertex_shader = static_cast<std::uintptr_t>(renodx::utils::state::GetBoundShaderPipeline(cmd_list, reshade::api::pipeline_stage::vertex_shader).handle);
  instanced_translation_parameters.if_contains(bound_vertex_shader, [&](const auto& entry) {
    const auto& [shader_key, parameter] = entry;
    marked->pool_translation = parameter;
  });
  if (marked->cpu_instanced && IsPlayerViewDraw() && marked->pool_instance_stream && rendering_mesh_emitter.cpu_instances != nullptr
      && rendering_mesh_emitter.cpu_instances->count == draw.instance_count) {
    const std::shared_ptr<const CpuInstancedSnapshot>& snapshot = rendering_mesh_emitter.cpu_instances;
    std::array<ResolveState::DrawnInstancedEmitter, 2>& drawn = resolve_state.drawn_instanced_emitters[rendering_mesh_emitter.emitter_instance];
    if (drawn[0].frame != frame) {
      drawn[1] = std::move(drawn[0]);
      drawn[1].last_frame = nullptr;
      drawn[0] = {.frame = frame, .snapshot = snapshot};
    }
    const ResolveState::DrawnInstancedEmitter& last = drawn[1];
    if (drawn[0].snapshot == snapshot && drawn[0].last_frame != nullptr) {
      marked->cpu_last_frame = drawn[0].last_frame;
    } else if (last.snapshot != nullptr && last.frame + 1u == frame) {
      using ParticleKey = std::pair<std::uint16_t, std::uint64_t>;
      std::shared_ptr<PoolLastFrame> last_frame(new PoolLastFrame{
          .records = {snapshot->records.get(), snapshot->records.get() + snapshot->record_bytes},
          .unpaired = std::vector<bool>(snapshot->count, true),
          .z_offset = 0.f});
      std::map<ParticleKey, std::size_t> last_instances;
      for (std::size_t instance = 0u; instance < last.snapshot->count; ++instance) {
        const ParticleKey& key = last.snapshot->keys[instance];
        if (key.second == 0u) continue;
        if (const auto [entry, added] = last_instances.try_emplace(key, instance); !added) {
          auto& [last_key, last_instance] = *entry;
          last_instance = SIZE_MAX;
        }
      }
      std::map<ParticleKey, std::uint32_t> held;
      for (std::size_t instance = 0u; instance < snapshot->count; ++instance) {
        const ParticleKey& key = snapshot->keys[instance];
        if (key.second != 0u) {
          ++held[key];
        }
      }
      for (std::size_t instance = 0u; instance < snapshot->count; ++instance) {
        const ParticleKey& key = snapshot->keys[instance];
        if (key.second == 0u) continue;
        std::optional<std::size_t> last_instance;
        if (const auto found = last_instances.find(key); found != last_instances.end()) {
          const auto& [last_key, held_instance] = *found;
          last_instance = held_instance;
        }
        const bool repeated = held[key] > 1u || last_instance == SIZE_MAX;
#ifndef NDEBUG
        resolve_state.particle_draws.cpu_instances_repeated_key += (repeated ? 1u : 0u);
#endif
        if (!last_instance.has_value() || repeated) continue;
        std::copy_n(last.snapshot->records.get() + *last_instance * POOL_INSTANCE_BYTES, POOL_INSTANCE_BYTES,
                    last_frame->records.begin() + static_cast<std::ptrdiff_t>(instance * POOL_INSTANCE_BYTES));
        last_frame->unpaired[instance] = false;
      }
      marked->cpu_last_frame = std::move(last_frame);
      if (drawn[0].snapshot == snapshot) {
        drawn[0].last_frame = marked->cpu_last_frame;
      }
    }
  }
}

// A sprite draw in the player's view keeps each quad's four vertices by its particle (emitter instance, slot, the slot's
// spawn serial) and the instance's VS b0, from the engine RHI's CPU copy. Its last frame is this render's quads with
// last render's vertices of the same particles and last render's b0 of the instance, staged before the replay changes
// the pipeline; a quad whose particle last render did not draw keeps this render's vertices and is excluded (the mask).
static void PairSpriteQuads(const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& current_constants, MarkedDraw* marked) {
  const std::uint64_t frame = resolve_state.player_render;
  const std::vector<std::uint16_t>& slots = sprite_fill.slots;
  std::uint64_t constants_key = FNV1A_OFFSET_BASIS;
  for (std::uint64_t value : {static_cast<std::uint64_t>(marked->sprite_instance), static_cast<std::uint64_t>(marked->vertex_shader)}) {
    constants_key = Fnv1a(constants_key, value);
  }
  auto particle_key = [&](std::uint16_t slot) {
    const std::uint64_t spawn = (slot < marked->sprite_spawns->size() ? (*marked->sprite_spawns)[slot] : 0u);
    std::uint64_t key = FNV1A_OFFSET_BASIS;
    for (std::uint64_t value : {static_cast<std::uint64_t>(marked->sprite_instance), static_cast<std::uint64_t>(slot), spawn, static_cast<std::uint64_t>(marked->vertex_shader)}) {
      key = Fnv1a(key, value);
    }
    return key;
  };
  ResolveState::DrawnSpriteQuads& now = resolve_state.drawn_sprite_quads[frame & 1u];
  if (now.frame != frame) {
    now.frame = frame;
    now.quads.clear();
    now.constants.clear();
  }
  // b0 by the instance and the shader whose parameters lay it out. Draws of both that read other values in the rows the
  // shader declares leave it invalid.
  const auto [recorded, inserted] = now.constants.try_emplace(constants_key);
  auto& [recorded_key, recorded_constants] = *recorded;
  // Each particle's quad from its first fill of the render; a later fill of other bytes (the fill writes the
  // particle's old position back after its quad) leaves it ambiguous.
  for (std::size_t quad = 0u; quad < slots.size(); ++quad) {
    const std::span<const std::byte> written(cpu_data_draw.vertices + quad * SPRITE_QUAD_BYTES, SPRITE_QUAD_BYTES);
    const auto [kept, kept_inserted] = now.quads.try_emplace(particle_key(slots[quad]));
    auto& [kept_key, kept_quad] = *kept;
    if (kept_inserted) {
      std::ranges::copy(written, kept_quad.vertices.begin());
    } else if (!std::ranges::equal(kept_quad.vertices, written)) {
      kept_quad.ambiguous = true;
    }
  }
  // The whole b0 the shader declares, on every draw.
  const std::span<const float> bound_constants = RhiConstants(0u, 0u, current_constants[0]);
  const std::size_t declared_floats = static_cast<std::size_t>(marked->declared_rows[0][0]) * 4u;
  if (declared_floats == 0u || bound_constants.size() < declared_floats) {
    recorded_constants.invalid = true;
  } else if (inserted) {
    recorded_constants.values.assign(bound_constants.begin(), bound_constants.end());
  } else if (recorded_constants.values.size() < declared_floats
             || !std::ranges::equal(bound_constants.first(declared_floats), std::span<const float>(recorded_constants.values).first(declared_floats))) {
    recorded_constants.invalid = true;
  }
  const ResolveState::DrawnSpriteQuads& last = resolve_state.drawn_sprite_quads[(frame - 1u) & 1u];
  const ResolveState::DrawnSpriteQuads::Constants* last_record = nullptr;
  if (const auto last_constants = last.constants.find(constants_key); last.frame + 1u == frame && last_constants != last.constants.end()) {
    const auto& [last_key, last_found] = *last_constants;
    last_record = &last_found;
  }
  if (last_record != nullptr && !last_record->invalid && !last_record->values.empty() && !LastRenderHistoryLost()) {
    const std::vector<float>& last_values = last_record->values;
    marked->sprite_previous_vertices.assign(cpu_data_draw.vertices, cpu_data_draw.vertices + slots.size() * SPRITE_QUAD_BYTES);
    marked->sprite_unpaired.assign(slots.size(), true);
    std::size_t longest_run = 0u;
    std::size_t run = 0u;
    for (std::size_t quad = 0u; quad < slots.size(); ++quad) {
      if (const auto drawn = last.quads.find(particle_key(slots[quad])); drawn != last.quads.end()) {
        const auto& [particle, drawn_quad] = *drawn;
        if (!drawn_quad.ambiguous) {
          std::ranges::copy(drawn_quad.vertices, marked->sprite_previous_vertices.begin() + static_cast<std::ptrdiff_t>(quad * SPRITE_QUAD_BYTES));
          marked->sprite_unpaired[quad] = false;
        }
      }
      run = (marked->sprite_unpaired[quad] ? run + 1u : 0u);
      longest_run = std::max(longest_run, run);
    }
    marked->unpaired_zeros.resize(longest_run * SPRITE_QUAD_STREAMED_VERTICES * sizeof(float) * 4u);
    marked->sprite_previous_constants = &last_values;
  }
}

}  // namespace batmanac::upscaling
