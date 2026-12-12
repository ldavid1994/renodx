/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <mutex>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/detour.hpp"
#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_skinned.hpp"
#include "./upscaling_materials.hpp"
#include "./upscaling_samplers.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_ropes.hpp"
#include "./upscaling_ocean.hpp"
#include "./upscaling_resolve.hpp"
#include "./upscaling_passes.hpp"

namespace batmanac::upscaling {

#ifndef NDEBUG
// Debug only: engine ticks for the logs. The add-on's frame is the player render.
static void __cdecl OnTickRenderingTickables() {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  RunAtBoundary("out of memory in the engine tick hook", [&]() {
    if (std::ranges::find(RENDER_THREAD_TICK_RETURN_OFFSETS, return_offset) != RENDER_THREAD_TICK_RETURN_OFFSETS.end()) {
      ++resolve_state.draw_bracket.render_thread_ticks;
      return;
    }
    if (std::ranges::find(TICK_START_RETURN_OFFSETS, return_offset) == TICK_START_RETURN_OFFSETS.end()) {
      if (!other_tick_call_logged.exchange(true)) {
        reshade::log::message(reshade::log::level::warning,
                              std::format("batmanac upscaling: TickRenderingTickables called from 0x{:08X}, a call site not read; not counted as an engine tick",
                                          game_image + return_offset)
                                  .c_str());
      }
      return;
    }

    // An engine tick starts.
    ++resolve_state.draw_bracket.ticks_by_start[(return_offset == TICK_START_RETURN_OFFSETS[0] ? 0u : 1u)];
    ++resolve_state.draw_bracket.ticks_by_player_renders[std::min(resolve_state.player_renders_in_tick, 2u)];
    if (resolve_state.player_renders_in_tick > 1u) {
      std::string callers;
      for (const std::uint8_t caller : resolve_state.tick_player_render_callers) {
        callers += std::format("{}{}", (callers.empty() ? "" : ", "), ViewportDrawCallerName(caller));
      }
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac upscaling: engine tick with {} player renders, their FViewport::Draw callers in order: {}", resolve_state.player_renders_in_tick, callers).c_str());
    }
    resolve_state.tick_player_render_callers.clear();
    resolve_state.player_renders_in_tick = 0u;
  });
  tick_rendering_tickables_trampoline();
}

#endif

using CreateVertexDeclarationFunction = std::uintptr_t*(__thiscall*)(void*, std::uintptr_t*, const void*);
static CreateVertexDeclarationFunction create_vertex_declaration_trampoline = nullptr;
using ConstructShaderStateFunction = void*(__thiscall*)(void*, std::uintptr_t, const void*, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, void*);
static ConstructShaderStateFunction construct_shader_state_trampoline = nullptr;
using FindShaderStateFunction = void*(__cdecl*)(std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t);
static FindShaderStateFunction find_shader_state_trampoline = nullptr;
using DestroyVertexShaderFunction = void(__thiscall*)(void*);
static DestroyVertexShaderFunction destroy_vertex_shader_trampoline = nullptr;

#ifndef NDEBUG
// The declaration's D3D11 input elements, to tell a kept declaration changed after its creation.
[[nodiscard]] static std::uint64_t DeclarationContentsHash(std::uintptr_t declaration) {
  const auto* object = reinterpret_cast<const std::byte*>(declaration - RHI_RESOURCE_HANDLE_OFFSET);
  const auto element_count = EngineField<std::uint32_t>(object, VERTEX_DECLARATION_ELEMENT_COUNT_FIELD);
  assert(element_count <= MAX_VERTEX_ELEMENTS);
  std::uint64_t contents_hash = Fnv1a(FNV1A_OFFSET_BASIS, element_count);
  for (std::size_t offset = 0u; offset < element_count * sizeof(D3D11_INPUT_ELEMENT_DESC); offset += sizeof(std::uint32_t)) {
    contents_hash = Fnv1a(contents_hash, EngineField<std::uint32_t>(object, VERTEX_DECLARATION_ELEMENTS_FIELD + offset));
  }
  return contents_hash;
}
#endif

static std::uintptr_t* __fastcall OnCreateVertexDeclaration(void* rhi, void*, std::uintptr_t* declaration, const void* elements) {
  if (GetCurrentThreadId() != render_thread_id.load(std::memory_order_relaxed)) {
    return create_vertex_declaration_trampoline(rhi, declaration, elements);
  }
  VertexLayout layout = {.element_count = EngineField<std::uint32_t>(elements, VERTEX_ELEMENT_COUNT_FIELD)};
  assert(layout.element_count <= MAX_VERTEX_ELEMENTS);
  for (std::uint32_t index = 0u; index < layout.element_count; ++index) {
    const auto* element = static_cast<const std::byte*>(elements) + (index * VERTEX_ELEMENT_SIZE);
    std::uint64_t read_bytes = 0u;
    std::memcpy(&read_bytes, element, VERTEX_ELEMENT_READ_BYTES);
    const bool instanced = EngineField<std::uint32_t>(element, VERTEX_ELEMENT_INSTANCED_FIELD) != 0u;
    layout.elements[index] = read_bytes | (static_cast<std::uint64_t>(instanced) << (8u * VERTEX_ELEMENT_READ_BYTES));
  }
  std::uintptr_t kept = 0u;
  RunAtBoundary("out of memory sharing vertex declarations", [&]() {
    const std::unique_lock lock(shared_shader_states.mutex);
    const auto found = shared_shader_states.declarations.find(layout);
    if (found == shared_shader_states.declarations.end()) return;
    kept = found->second;
    shared_shader_states.add_declaration_reference(shared_shader_states.rhi, kept);
#ifndef NDEBUG
    ++shared_shader_states.window.declarations_shared;
    if (const auto contents = shared_shader_states.kept_contents.find(kept); contents != shared_shader_states.kept_contents.end()) {
      shared_shader_states.window.declarations_changed += (DeclarationContentsHash(kept) != contents->second ? 1u : 0u);
    }
#endif
  });
  if (kept != 0u) {
    *declaration = kept;
    return declaration;
  }
  std::uintptr_t* const created = create_vertex_declaration_trampoline(rhi, declaration, elements);
  if (*created == 0u) return created;
  RunAtBoundary("out of memory sharing vertex declarations", [&]() {
    const std::unique_lock lock(shared_shader_states.mutex);
    if (shared_shader_states.rhi == nullptr) {
      const auto* table = *static_cast<std::byte* const*>(rhi);
      shared_shader_states.rhi = rhi;
      shared_shader_states.add_state_reference = EngineField<RhiReferenceFunction>(table, RHI_ADD_SHADER_STATE_REFERENCE_SLOT);
      shared_shader_states.add_declaration_reference = EngineField<RhiReferenceFunction>(table, RHI_ADD_VERTEX_DECLARATION_REFERENCE_SLOT);
      shared_shader_states.release_state = EngineField<RhiReferenceFunction>(table, RHI_RELEASE_SHADER_STATE_SLOT);
      shared_shader_states.release_declaration = EngineField<RhiReferenceFunction>(table, RHI_RELEASE_VERTEX_DECLARATION_SLOT);
    }
    // The reference first: out of memory below, the declaration then stays alive unshared instead of being released twice.
    shared_shader_states.add_declaration_reference(rhi, *created);
    shared_shader_states.kept_declarations.insert(*created);
    shared_shader_states.declarations.emplace(layout, *created);
#ifndef NDEBUG
    ++shared_shader_states.window.declarations_kept;
    shared_shader_states.kept_contents[*created] = DeclarationContentsHash(*created);
#endif
  });
  return created;
}

static void* __fastcall OnConstructShaderState(void* state, void*, std::uintptr_t declaration, const void* strides, std::uintptr_t vertex_shader, std::uintptr_t hull_shader,
                                               std::uintptr_t domain_shader, std::uintptr_t pixel_shader, std::uintptr_t geometry_shader, void* device) {
  void* const constructed = construct_shader_state_trampoline(state, declaration, strides, vertex_shader, hull_shader, domain_shader, pixel_shader, geometry_shader, device);
  if (GetCurrentThreadId() != render_thread_id.load(std::memory_order_relaxed)) return constructed;
  RunAtBoundary("out of memory holding bound shader states", [&]() {
    const std::unique_lock lock(shared_shader_states.mutex);
    if (!shared_shader_states.kept_declarations.contains(declaration)) return;
    const std::uintptr_t handle = reinterpret_cast<std::uintptr_t>(state) + RHI_RESOURCE_HANDLE_OFFSET;
    shared_shader_states.held_states_by_vertex_shader[vertex_shader].push_back(handle);
    shared_shader_states.add_state_reference(shared_shader_states.rhi, handle);
#ifndef NDEBUG
    ++shared_shader_states.window.states_held;
#endif
  });
  return constructed;
}

// A vertex shader created later at this address would find the held states in the cache: they are released before its
// next lookup.
static void __fastcall OnDestroyVertexShader(void* shader, void*) {
  RunAtBoundary("out of memory releasing held bound shader states", [&]() {
    const std::unique_lock lock(shared_shader_states.mutex);
    const auto held = shared_shader_states.held_states_by_vertex_shader.find(reinterpret_cast<std::uintptr_t>(shader) + RHI_RESOURCE_HANDLE_OFFSET);
    if (held == shared_shader_states.held_states_by_vertex_shader.end()) return;
    shared_shader_states.ended_states.insert(shared_shader_states.ended_states.end(), held->second.begin(), held->second.end());
#ifndef NDEBUG
    shared_shader_states.window.states_ended += static_cast<std::uint32_t>(held->second.size());
#endif
    shared_shader_states.held_states_by_vertex_shader.erase(held);
  });
  destroy_vertex_shader_trampoline(shader);
}

static void* __cdecl OnFindShaderState(std::uintptr_t argument_0, std::uintptr_t argument_1, std::uintptr_t argument_2, std::uintptr_t argument_3, std::uintptr_t argument_4,
                                       std::uintptr_t argument_5, std::uintptr_t argument_6) {
  if (GetCurrentThreadId() == render_thread_id.load(std::memory_order_relaxed)) {
    std::vector<std::uintptr_t> ended_states;
    RhiReferenceFunction release_state = nullptr;
    void* rhi = nullptr;
    {
      const std::unique_lock lock(shared_shader_states.mutex);
      ended_states.swap(shared_shader_states.ended_states);
      release_state = shared_shader_states.release_state;
      rhi = shared_shader_states.rhi;
    }
    // The release can run the state's destructor, which releases D3D11 objects: outside the lock.
    for (const std::uintptr_t state : ended_states) {
      release_state(rhi, state);
    }
  }
  return find_shader_state_trampoline(argument_0, argument_1, argument_2, argument_3, argument_4, argument_5, argument_6);
}

static void UninstallEngineHooks() {
  if (create_vertex_declaration_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&create_vertex_declaration_trampoline), &OnCreateVertexDeclaration),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_shader_state_trampoline), &OnConstructShaderState),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&find_shader_state_trampoline), &OnFindShaderState),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_vertex_shader_trampoline), &OnDestroyVertexShader)});
      create_vertex_declaration_trampoline = nullptr;
      construct_shader_state_trampoline = nullptr;
      find_shader_state_trampoline = nullptr;
      destroy_vertex_shader_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: shared vertex declarations and held bound shader states", error);
    }
  }
  if (hbao_compute_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&hbao_compute_trampoline), &OnHbaoCompute),
                                                  renodx::utils::detour::Function(reinterpret_cast<void**>(&hbao_apply_trampoline), &OnHbaoApply)});
      hbao_compute_trampoline = nullptr;
      hbao_apply_trampoline = nullptr;
      ambient_occlusion_veto = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("CORTAO: HBAO compute and apply", error);
    }
  }
  if (set_instanced_mesh_parameters_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&set_instanced_mesh_parameters_trampoline), &OnSetInstancedMeshParameters)});
      set_instanced_mesh_parameters_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("particle instanced mesh Set", error);
    }
  }
  if (update_skinned_mesh_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&update_skinned_mesh_trampoline), &OnUpdateSkinnedMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_skin_mesh_trampoline), &OnSetSkinMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&update_primitive_transform_trampoline), &OnUpdatePrimitiveTransform),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_mesh_material_parameters_trampoline), &OnSetMeshMaterialParameters),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_local_mesh_trampoline), &OnSetLocalMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&write_gel_palette_trampoline), &OnWriteGelPalette),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&write_apex_bones_trampoline), &OnWriteApexBones),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&lock_vertex_buffer_trampoline), &OnLockVertexBuffer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&lock_index_buffer_trampoline), &OnLockIndexBuffer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&unlock_vertex_buffer_trampoline), &OnUnlockVertexBuffer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&unlock_index_buffer_trampoline), &OnUnlockIndexBuffer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&update_morph_vertex_buffer_trampoline), &OnUpdateMorphVertexBuffer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_indexed_primitive_up_trampoline), &OnDrawIndexedPrimitiveUp),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_view_parameters_trampoline), &OnSetViewParameters),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_mesh_emitter_trampoline), &OnRenderMeshEmitter),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&init_mesh_emitter_data_trampoline), &OnInitMeshEmitterData),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&update_mesh_pool_trampoline), &OnUpdateMeshPool),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&add_pool_slot_trampoline), &OnAddPoolSlot),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&pre_spawn_trampoline), &OnPreSpawn),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_mesh_pool_trampoline), &OnDestroyMeshPool),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_emitter_data_trampoline), &OnDestroyEmitterData),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_emitter_instance_trampoline), &OnDestroyEmitterInstance),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&release_material_proxy_cache_trampoline), &OnReleaseMaterialProxyCache),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&interactive_foliage_update_trampoline), &OnInteractiveFoliageUpdate),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&start_rendering_thread_trampoline), &OnStartRenderingThread),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[0]), &OnMaterialParameterCommand<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[1]), &OnMaterialParameterCommand<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[2]), &OnMaterialParameterCommand<2>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[3]), &OnMaterialParameterCommand<3>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[4]), &OnMaterialParameterCommand<4>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[5]), &OnMaterialParameterCommand<5>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[6]), &OnMaterialParameterCommand<6>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[7]), &OnMaterialParameterCommand<7>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[8]), &OnMaterialParameterCommand<8>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[9]), &OnMaterialParameterCommand<9>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_parent_command_trampoline), &OnSetParentCommand),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[0], &OnMaterialResolutionWrite<0, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[1], &OnMaterialResolutionWrite<1>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[2], &OnMaterialResolutionWrite<2, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[3], &OnMaterialResolutionWrite<3, std::uint32_t, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[4], &OnMaterialResolutionWrite<4, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[5], &OnMaterialResolutionWrite<5>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[6], &OnMaterialResolutionWrite<6, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[7], &OnMaterialResolutionWrite<7>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[8], &OnMaterialResolutionWrite<8, std::uint32_t>),
          renodx::utils::detour::Function(&material_resolution_writer_trampolines[9], &OnMaterialResolutionWrite<9>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&get_sprite_dynamic_data_trampoline), &OnGetSpriteDynamicData),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&fill_sprite_vertices_trampoline), &OnFillSpriteVertices),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_primitive_body_trampoline), &OnRemovePrimitiveBody),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&add_primitive_body_trampoline), &OnAddPrimitiveBody),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&finish_destroy_object_trampoline), &OnFinishDestroyObject),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_view_state_trampoline), &OnDestroyViewState),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&replace_rope_render_data_trampolines[0]), &OnReplaceRopeRenderData<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&replace_rope_render_data_trampolines[1]), &OnReplaceRopeRenderData<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_rope_proxy_trampoline), &OnDestroyRopeProxy),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&delete_scene_trampoline), &OnDeleteScene),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&delete_mesh_object_trampoline), &OnDeleteMeshObject),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&release_render_resource_trampoline), &OnReleaseRenderResource),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_shader_map_trampoline), &OnDestroyShaderMap),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&translucency_draw_trampoline), &OnTranslucencyDraw),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rain_render_trampoline), &OnRainRender),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_draw_trampoline), &OnRopeDrawDynamicElements),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&leaf_tree_fill_trampoline), &OnLeafTreeFill),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&node_array_fill_trampoline), &OnNodeArrayFill),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_rope_render_data_trampoline), &OnConstructRopeRenderData),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&check_end_attachment_trampolines[0]), &OnCheckEndAttachment<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&check_end_attachment_trampolines[1]), &OnCheckEndAttachment<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&refresh_render_points_trampoline), &OnRefreshRenderPoints),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&update_render_updater_trampoline), &OnUpdateRenderUpdater),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&create_rope_render_data_trampoline), &OnCreateRopeRenderData),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[0]), &OnCalculateRenderPoints<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[1]), &OnCalculateRenderPoints<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[2]), &OnCalculateRenderPoints<2>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[3]), &OnCalculateRenderPoints<3>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&finalise_base_physics_trampoline), &OnFinaliseBasePhysics),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&add_end_connections_trampoline), &OnAddEndConnections),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&add_render_point_trampoline), &OnAddRenderPoint),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&insert_render_point_trampoline), &OnInsertRenderPoint),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&add_spooled_effect_trampoline), &OnAddSpooledEffect),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&spool_get_position_trampoline), &OnSpoolGetPosition),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_section_delete_trampolines[0]), &OnDeleteRopeSection<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_section_delete_trampolines[1]), &OnDeleteRopeSection<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_section_trampoline), &OnRemoveSection),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&unlink_chain_node_trampoline), &OnUnlinkChainNode),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_sphere_node_trampoline), &OnRemoveSphereNode),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_capsule_trampoline), &OnRemoveCapsule),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&reverse_rope_tree_trampoline), &OnReverseRopeTree),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&join_rope_trampoline), &OnJoinRope),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&split_rope_trampoline), &OnSplitRope),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_add_transform_trampolines[0]), &OnRopeAddTransform<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_add_transform_trampolines[1]), &OnRopeAddTransform<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_quad_trampoline), &OnDrawQuad),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_primitive_up_trampoline), &OnDrawPrimitiveUp),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[0]), &OnMaterialSet<0>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[1]), &OnMaterialSet<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[2]), &OnMaterialSet<2>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&tessellation_set_mesh_trampolines[0]), &OnTessellationSetMesh<1>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&tessellation_set_mesh_trampolines[1]), &OnTessellationSetMesh<2>),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&pixel_set_mesh_trampoline), &OnPixelSetMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_base_pass_group_trampoline), &OnRenderBasePassGroup),
          renodx::utils::detour::Function(&ocean_parameters_trampoline, &OceanParametersStub)});
      update_skinned_mesh_trampoline = nullptr;
      set_skin_mesh_trampoline = nullptr;
      update_primitive_transform_trampoline = nullptr;
      set_mesh_material_parameters_trampoline = nullptr;
      set_local_mesh_trampoline = nullptr;
      write_gel_palette_trampoline = nullptr;
      write_apex_bones_trampoline = nullptr;
      lock_vertex_buffer_trampoline = nullptr;
    lock_index_buffer_trampoline = nullptr;
    unlock_vertex_buffer_trampoline = nullptr;
    unlock_index_buffer_trampoline = nullptr;
    update_morph_vertex_buffer_trampoline = nullptr;
      draw_indexed_primitive_up_trampoline = nullptr;
      set_view_parameters_trampoline = nullptr;
      render_mesh_emitter_trampoline = nullptr;
      init_mesh_emitter_data_trampoline = nullptr;
      update_mesh_pool_trampoline = nullptr;
      add_pool_slot_trampoline = nullptr;
      pre_spawn_trampoline = nullptr;
      destroy_mesh_pool_trampoline = nullptr;
      destroy_emitter_data_trampoline = nullptr;
      destroy_emitter_instance_trampoline = nullptr;
      release_material_proxy_cache_trampoline = nullptr;
      interactive_foliage_update_trampoline = nullptr;
      start_rendering_thread_trampoline = nullptr;
      material_parameter_command_trampolines = {};
      set_parent_command_trampoline = nullptr;
      material_resolution_writer_trampolines = {};
      {
        // Without the release hook a stamped resource's address would keep its entry, and without the writer hooks a
        // stamp would outlive writes it did not see.
        const std::unique_lock lock(proxy_material_records.mutex);
        proxy_material_records.written_renders.clear();
        proxy_material_records.resolution_stamps.clear();
      }
      constant_foliage_parameters = 0u;
      interactive_foliage_parameters = 0u;
      get_sprite_dynamic_data_trampoline = nullptr;
      fill_sprite_vertices_trampoline = nullptr;
      remove_primitive_body_trampoline = nullptr;
      add_primitive_body_trampoline = nullptr;
      finish_destroy_object_trampoline = nullptr;
      destroy_view_state_trampoline = nullptr;
      replace_rope_render_data_trampolines = {};
      destroy_rope_proxy_trampoline = nullptr;
      delete_scene_trampoline = nullptr;
      delete_mesh_object_trampoline = nullptr;
      release_render_resource_trampoline = nullptr;
      destroy_shader_map_trampoline = nullptr;
      {
        // Instances and data destroyed while unhooked would leave their spawn serials and pairings to a later object at the
        // same address.
        const std::unique_lock lock(mesh_particles.mutex);
        mesh_particles.instance_spawns.clear();
        mesh_particles.emitter_datas.clear();
      }
      translucency_draw_trampoline = nullptr;
      rain_render_trampoline = nullptr;
      rope_draw_trampoline = nullptr;
      leaf_tree_fill_trampoline = nullptr;
      node_array_fill_trampoline = nullptr;
      construct_rope_render_data_trampoline = nullptr;
      check_end_attachment_trampolines = {};
      refresh_render_points_trampoline = nullptr;
      update_render_updater_trampoline = nullptr;
      create_rope_render_data_trampoline = nullptr;
      calculate_render_points_trampolines = {};
      finalise_base_physics_trampoline = nullptr;
      add_end_connections_trampoline = nullptr;
      add_render_point_trampoline = nullptr;
      insert_render_point_trampoline = nullptr;
      add_spooled_effect_trampoline = nullptr;
      spool_get_position_trampoline = nullptr;
      rope_section_delete_trampolines = {};
      remove_section_trampoline = nullptr;
      unlink_chain_node_trampoline = nullptr;
      remove_sphere_node_trampoline = nullptr;
      remove_capsule_trampoline = nullptr;
      reverse_rope_tree_trampoline = nullptr;
      join_rope_trampoline = nullptr;
      split_rope_trampoline = nullptr;
      rope_add_transform_trampolines = {};
      slerp_quat = nullptr;
      quat_rotation_translation_matrix = nullptr;
      {
        // Frees and restructures while unhooked would leave a kept key to a later object at the same address.
        const std::unique_lock lock(rope_fills.mutex);
        rope_fills.fills.clear();
        rope_fills.freed.clear();
        rope_fills.restructured.clear();
      }
      draw_quad_trampoline = nullptr;
      draw_primitive_up_trampoline = nullptr;
      material_set_trampolines = {};
      tessellation_set_mesh_trampolines = {};
      pixel_set_mesh_trampoline = nullptr;
      render_base_pass_group_trampoline = nullptr;
      ocean_parameters_trampoline = nullptr;
      matrix_inverse = nullptr;
      modifies_mesh_position = nullptr;
      normalize_matrix_rows = nullptr;
      evaluate_expressions = nullptr;
      engine_free = nullptr;
      build_bounds_box = nullptr;
      box_squared_distance = nullptr;
      skeletal_mesh_proxy_vtable = 0u;
      apex_scene_proxy_vtable = 0u;
      kept_proxy_vtables = {};
      morph_fill_guard = nullptr;
      morph_fill_entry = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: engine mesh", error);
    }
  }
  if (post_process_runner_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&post_process_runner_trampoline), &OnPostProcessRunner),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_dpg_end_trampoline), &OnRenderDPGEnd),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&group_begin_trampoline), &OnGroupBegin),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&distortion_trampoline), &OnDistortion),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&translucency_trampoline), &OnTranslucency),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&radial_blur_trampoline), &OnRadialBlur),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&light_shafts_trampoline), &OnLightShafts),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&velocities_trampoline), &OnVelocities)});
      post_process_runner_trampoline = nullptr;
      render_dpg_end_trampoline = nullptr;
      group_begin_trampoline = nullptr;
      distortion_trampoline = nullptr;
      translucency_trampoline = nullptr;
      radial_blur_trampoline = nullptr;
      light_shafts_trampoline = nullptr;
      velocities_trampoline = nullptr;
      resolve_scene_color = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: post-process runner and after-fog", error);
    }
  }
#ifndef NDEBUG
  if (tick_rendering_tickables_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&tick_rendering_tickables_trampoline), &OnTickRenderingTickables)});
      tick_rendering_tickables_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: TickRenderingTickables", error);
    }
  }
  if (viewport_draw_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&viewport_draw_trampoline), &OnViewportDraw)});
      viewport_draw_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: FViewport::Draw", error);
    }
  }
#endif
  if (material_pixel_set_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_pixel_set_trampoline), &OnMaterialPixelSet),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_pixel_texture_trampoline), &OnSetPixelTexture)});
      material_pixel_set_trampoline = nullptr;
      set_pixel_texture_trampoline = nullptr;
      name_init = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: material texture bind", error);
    }
  }
  if (init_views_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(&construct_scene_view_trampoline, &SceneViewConstructorStub),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_view_info_trampoline), &OnConstructViewInfo),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&init_views_trampoline), &OnInitViews)});
      construct_scene_view_trampoline = nullptr;
      construct_view_info_trampoline = nullptr;
      init_views_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: view setup", error);
    }
  }
  if (draw_mesh_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&begin_rendering_view_family_trampoline), &OnBeginRenderingViewFamily),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_scene_trampoline), &OnRenderScene),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_mesh_trampoline), &OnDrawMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&mesh_render_state_trampoline), &OnMeshRenderStateHelper),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_scene_renderer_trampoline), &OnConstructSceneRenderer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_scene_renderer_trampoline), &OnDestroySceneRenderer)});
      begin_rendering_view_family_trampoline = nullptr;
      render_scene_trampoline = nullptr;
      draw_mesh_trampoline = nullptr;
      mesh_render_state_trampoline = nullptr;
      construct_scene_renderer_trampoline = nullptr;
      destroy_scene_renderer_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: scene render", error);
    }
  }
  if (scene_view_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(&scene_view_trampoline, &SceneViewAllocationStub)});
      scene_view_trampoline = nullptr;
    } catch (const std::exception& error) {
      LogUnhookFailure("upscaling: scene view allocation", error);
    }
  }
}

// Each hook is installed once; one can outlast a device whose teardown failed to remove it. False when a hook the
// upscaler needs cannot be installed: anti-aliasing is then off and the caller removes the ones installed.
[[nodiscard]] static bool InstallEngineHooks(reshade::api::device* device) {
  if (scene_view_trampoline != nullptr && draw_mesh_trampoline != nullptr && init_views_trampoline != nullptr && post_process_runner_trampoline != nullptr
      && update_skinned_mesh_trampoline != nullptr && material_pixel_set_trampoline != nullptr) return true;

  auto* image = reinterpret_cast<std::byte*>(GetModuleHandleW(nullptr));
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + dos_header->e_lfanew);
  const IMAGE_SECTION_HEADER* sections = IMAGE_FIRST_SECTION(nt_headers);

  if (scene_view_trampoline == nullptr) {
    const auto [match, match_count] = FindCode(CALC_SCENE_VIEW_PATTERN);
    if (match_count != 1u) {
      TurnOffAntiAliasing(std::format("CalcSceneView pattern found {} times; camera jitter unavailable", match_count));
      return false;
    }

    scene_view_trampoline = match;
    try {
      renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(&scene_view_trampoline, &SceneViewAllocationStub)});
    } catch (const std::exception& error) {
      scene_view_trampoline = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook CalcSceneView ({}); camera jitter unavailable", error.what()));
      return false;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: CalcSceneView hooked at 0x{:08X}", reinterpret_cast<std::uintptr_t>(match)).c_str());
  }
  if (draw_mesh_trampoline == nullptr) {
    const auto [draw_mesh, draw_mesh_count] = FindCode(DRAW_MESH_PATTERN);
    const auto [mesh_render_state, mesh_render_state_count] = FindCode(MESH_RENDER_STATE_PATTERN);
    const auto [begin_rendering_view_family, family_count] = FindCode(BEGIN_RENDERING_VIEW_FAMILY_PATTERN);
    const auto [render_scene, render_count] = FindCode(RENDER_SCENE_PATTERN);
    const auto [construct_scene_renderer, construct_count] = FindCode(CONSTRUCT_SCENE_RENDERER_PATTERN);
    const auto [destroy_scene_renderer, destroy_count] = FindCode(DESTROY_SCENE_RENDERER_PATTERN);
    if (draw_mesh_count != 1u || mesh_render_state_count != 1u || family_count != 1u || render_count != 1u || construct_count != 1u || destroy_count != 1u) {
      TurnOffAntiAliasing(std::format("DrawMesh, FMeshDrawingPolicy::SetMeshRenderState, BeginRenderingViewFamily, FSceneRenderer::Render and "
                                      "FSceneRenderer constructor and destructor patterns found {}, {}, {}, {}, {} and {} times; no frame from the engine",
                                      draw_mesh_count, mesh_render_state_count, family_count, render_count, construct_count, destroy_count));
      return false;
    }
    const DWORD image_size = nt_headers->OptionalHeader.SizeOfImage;
    bool callers_read = true;
    std::size_t direct_callers = 0u;
    for (const DrawMeshCaller& caller : DRAW_MESH_CALLERS) {
      const std::byte* return_address = image + caller.return_offset;
      if (caller.return_offset < VTABLE_SLOT_0_CALL.size() || caller.return_offset > image_size) {
        callers_read = false;
      } else if (caller.direct) {
        ++direct_callers;
        callers_read = callers_read && CallsTarget(return_address, draw_mesh);
      } else {
        callers_read = callers_read && std::memcmp(return_address - VTABLE_SLOT_0_CALL.size(), VTABLE_SLOT_0_CALL.data(), VTABLE_SLOT_0_CALL.size()) == 0;
      }
    }
    for (const std::uint32_t return_offset : {PLAYER_FAMILY_RETURN_OFFSET, EXTRA_FAMILY_RETURN_OFFSET}) {
      callers_read = callers_read && return_offset <= image_size && CallsTarget(image + return_offset, begin_rendering_view_family);
    }
    std::array<std::uint32_t, 5> render_return_offsets = {VIEW_FAMILY_RENDER_RETURN_OFFSET};
    std::ranges::copy(CAPTURE_RENDER_RETURN_OFFSETS, render_return_offsets.begin() + 1);
    for (const std::uint32_t return_offset : render_return_offsets) {
      callers_read = callers_read && return_offset <= image_size && CallsTarget(image + return_offset, render_scene);
    }
    std::array<std::uint32_t, 5> construct_return_offsets = {VIEW_FAMILY_RENDERER_RETURN_OFFSET};
    std::ranges::copy(UNRECORDED_RENDERER_RETURN_OFFSETS, construct_return_offsets.begin() + 1);
    for (const std::uint32_t return_offset : construct_return_offsets) {
      callers_read = callers_read && return_offset <= image_size && CallsTarget(image + return_offset, construct_scene_renderer);
    }
    for (const std::uint32_t return_offset : DESTROY_RENDERER_RETURN_OFFSETS) {
      callers_read = callers_read && return_offset <= image_size && CallsTarget(image + return_offset, destroy_scene_renderer);
    }
    std::size_t exe_direct_callers = 0u;
    std::size_t exe_render_state_callers = 0u;
    std::size_t exe_render_callers = 0u;
    std::size_t exe_construct_callers = 0u;
    std::size_t exe_destroy_callers = 0u;
    for (WORD section_index = 0; section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      const std::byte* begin = image + section.VirtualAddress;
      for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
        exe_direct_callers += (CallsTarget(begin + offset, draw_mesh) ? 1u : 0u);
        exe_render_state_callers += (CallsTarget(begin + offset, mesh_render_state) ? 1u : 0u);
        exe_render_callers += (CallsTarget(begin + offset, render_scene) ? 1u : 0u);
        exe_construct_callers += (CallsTarget(begin + offset, construct_scene_renderer) ? 1u : 0u);
        exe_destroy_callers += (CallsTarget(begin + offset, destroy_scene_renderer) ? 1u : 0u);
      }
    }
    if (!callers_read || exe_direct_callers != direct_callers || exe_render_state_callers != MESH_RENDER_STATE_CALLERS || exe_render_callers != render_return_offsets.size()
        || exe_construct_callers != construct_return_offsets.size() || exe_destroy_callers != DESTROY_RENDERER_RETURN_OFFSETS.size()) {
      TurnOffAntiAliasing(std::format("the exe's DrawMesh, FMeshDrawingPolicy::SetMeshRenderState, BeginRenderingViewFamily, Render and FSceneRenderer "
                                      "constructor and destructor calls are not the ones read ({} direct DrawMesh calls, {} read; {} SetMeshRenderState calls, "
                                      "{} read; {} Render calls, {} read; {} constructor calls, {} read; {} destructor calls, {} read); no frame from the engine",
                                      exe_direct_callers, direct_callers, exe_render_state_callers, MESH_RENDER_STATE_CALLERS, exe_render_callers, render_return_offsets.size(),
                                      exe_construct_callers, construct_return_offsets.size(), exe_destroy_callers, DESTROY_RENDERER_RETURN_OFFSETS.size()));
      return false;
    }
    game_image = reinterpret_cast<std::uintptr_t>(image);
    begin_rendering_view_family_trampoline = reinterpret_cast<BeginRenderingViewFamilyFunction>(begin_rendering_view_family);
    render_scene_trampoline = reinterpret_cast<RenderSceneFunction>(render_scene);
    draw_mesh_trampoline = reinterpret_cast<DrawMeshFunction>(draw_mesh);
    mesh_render_state_trampoline = reinterpret_cast<MeshRenderStateFunction>(mesh_render_state);
    construct_scene_renderer_trampoline = reinterpret_cast<ConstructSceneRendererFunction>(construct_scene_renderer);
    destroy_scene_renderer_trampoline = reinterpret_cast<DestroySceneRendererFunction>(destroy_scene_renderer);
    try {
      renodx::utils::detour::Install(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&begin_rendering_view_family_trampoline), &OnBeginRenderingViewFamily),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_scene_trampoline), &OnRenderScene),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_mesh_trampoline), &OnDrawMesh),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&mesh_render_state_trampoline), &OnMeshRenderStateHelper),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_scene_renderer_trampoline), &OnConstructSceneRenderer),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_scene_renderer_trampoline), &OnDestroySceneRenderer)});
    } catch (const std::exception& error) {
      begin_rendering_view_family_trampoline = nullptr;
      render_scene_trampoline = nullptr;
      draw_mesh_trampoline = nullptr;
      mesh_render_state_trampoline = nullptr;
      construct_scene_renderer_trampoline = nullptr;
      destroy_scene_renderer_trampoline = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook the engine's scene render ({}); no frame from the engine", error.what()));
      return false;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: BeginRenderingViewFamily, FSceneRenderer::Render, DrawMesh, FMeshDrawingPolicy::SetMeshRenderState "
                                      "and FSceneRenderer's constructor and destructor hooked at 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X} and 0x{:08X}; "
                                      "{} DrawMesh callers, {} SetMeshRenderState callers, {} Render callers, {} constructor callers and {} destructor callers "
                                      "checked against the exe",
                                      reinterpret_cast<std::uintptr_t>(begin_rendering_view_family), reinterpret_cast<std::uintptr_t>(render_scene),
                                      reinterpret_cast<std::uintptr_t>(draw_mesh), reinterpret_cast<std::uintptr_t>(mesh_render_state),
                                      reinterpret_cast<std::uintptr_t>(construct_scene_renderer), reinterpret_cast<std::uintptr_t>(destroy_scene_renderer),
                                      DRAW_MESH_CALLERS.size(), MESH_RENDER_STATE_CALLERS, render_return_offsets.size(), construct_return_offsets.size(),
                                      DESTROY_RENDERER_RETURN_OFFSETS.size())
                              .c_str());
  }
  if (material_pixel_set_trampoline == nullptr) {
    const auto [material_pixel_set, set_count] = FindCode(MATERIAL_PIXEL_SET_PATTERN);
    const auto [set_pixel_texture, bind_count] = FindCode(SET_PIXEL_TEXTURE_PATTERN);
    const auto [found_name_init, name_init_count] = FindCode(NAME_INIT_PATTERN);
    // Checked against the exe: Set has the callers read and is SetShader's only caller; the RHI's vtable +0x168 holds the
    // bind; the two material texture binds call it there; FName::Init has the callers read.
    const DWORD image_size = nt_headers->OptionalHeader.SizeOfImage;
    const std::byte* set_shader = image + MATERIAL_PIXEL_SET_SHADER_OFFSET;
    if (set_count != 1u || bind_count != 1u || name_init_count != 1u || RHI_SET_PIXEL_TEXTURE_SLOT_OFFSET + 4u > image_size
        || EngineField<const std::byte*>(image + RHI_SET_PIXEL_TEXTURE_SLOT_OFFSET, 0u) != set_pixel_texture
        || !CallsTarget(image + MATERIAL_PIXEL_SET_SHADER_RETURN_OFFSET, set_shader)
        || std::memcmp(image + MATERIAL_TEXTURE_BIND_RETURN_OFFSETS[0] - MATERIAL_2D_TEXTURE_BIND_CALL.size(), MATERIAL_2D_TEXTURE_BIND_CALL.data(), MATERIAL_2D_TEXTURE_BIND_CALL.size()) != 0
        || std::memcmp(image + MATERIAL_TEXTURE_BIND_RETURN_OFFSETS[1] - MATERIAL_CUBE_TEXTURE_BIND_CALL.size(), MATERIAL_CUBE_TEXTURE_BIND_CALL.data(), MATERIAL_CUBE_TEXTURE_BIND_CALL.size()) != 0) {
      TurnOffAntiAliasing(std::format("the material pixel Set, the RHI's pixel texture bind and FName::Init are not the ones read (patterns found {}, {} and {} "
                                      "times, or the bind's vtable slot, SetShader's call or the two material texture bind calls differ); no texture LOD bias",
                                      set_count, bind_count, name_init_count));
      return false;
    }
    std::size_t exe_set_callers = 0u;
    std::size_t exe_set_shader_callers = 0u;
    std::size_t exe_name_init_callers = 0u;
    for (WORD section_index = 0; section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      const std::byte* begin = image + section.VirtualAddress;
      for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
        exe_set_callers += (CallsTarget(begin + offset, material_pixel_set) ? 1u : 0u);
        exe_set_shader_callers += (CallsTarget(begin + offset, set_shader) ? 1u : 0u);
        exe_name_init_callers += (CallsTarget(begin + offset, found_name_init) ? 1u : 0u);
      }
    }
    if (exe_set_callers != MATERIAL_PIXEL_SET_CALLERS || exe_set_shader_callers != 1u || exe_name_init_callers != NAME_INIT_CALLERS) {
      TurnOffAntiAliasing(std::format("the material pixel Set, SetShader and FName::Init callers are not the ones read ({} Set callers of {} read, {} SetShader "
                                      "callers of 1 read, {} FName::Init callers of {} read); no texture LOD bias",
                                      exe_set_callers, MATERIAL_PIXEL_SET_CALLERS, exe_set_shader_callers, exe_name_init_callers, NAME_INIT_CALLERS));
      return false;
    }
    name_init = reinterpret_cast<NameInitFunction>(found_name_init);
    material_pixel_set_trampoline = reinterpret_cast<MaterialPixelSetFunction>(material_pixel_set);
    set_pixel_texture_trampoline = reinterpret_cast<SetPixelTextureFunction>(set_pixel_texture);
    try {
      renodx::utils::detour::Install(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&material_pixel_set_trampoline), &OnMaterialPixelSet),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&set_pixel_texture_trampoline), &OnSetPixelTexture)});
    } catch (const std::exception& error) {
      name_init = nullptr;
      material_pixel_set_trampoline = nullptr;
      set_pixel_texture_trampoline = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook the material pixel Set and the RHI's pixel texture bind ({}); no texture LOD bias", error.what()));
      return false;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: the material pixel Set and the RHI's pixel texture bind hooked at 0x{:08X} and 0x{:08X}, FName::Init found "
                                      "at 0x{:08X}; their callers checked against the exe",
                                      reinterpret_cast<std::uintptr_t>(material_pixel_set), reinterpret_cast<std::uintptr_t>(set_pixel_texture),
                                      reinterpret_cast<std::uintptr_t>(found_name_init))
                              .c_str());
  }
  if (init_views_trampoline == nullptr) {
    const auto [construct_scene_view, scene_view_count] = FindCode(CONSTRUCT_SCENE_VIEW_PATTERN);
    const auto [construct_view_info, view_info_count] = FindCode(CONSTRUCT_VIEW_INFO_PATTERN);
    const auto [init_views, init_views_count] = FindCode(INIT_VIEWS_PATTERN);
    if (scene_view_count != 1u || view_info_count != 1u || init_views_count != 1u) {
      TurnOffAntiAliasing(std::format("FSceneView constructor, FViewInfo constructor and InitViews patterns found {}, {} and {} times; no player view from the engine",
                                      scene_view_count, view_info_count, init_views_count));
      return false;
    }
    // The call sites read from the exe: the FViewInfo constructor and InitViews are called only there, and CalcSceneView
    // constructs its FSceneView at the one read.
    const std::uint32_t image_size = nt_headers->OptionalHeader.SizeOfImage;
    bool callers_read = SCENE_VIEW_CONSTRUCTOR_RETURN_OFFSET <= image_size && CallsTarget(image + SCENE_VIEW_CONSTRUCTOR_RETURN_OFFSET, construct_scene_view)
                        && VIEW_INFO_CONSTRUCTOR_RETURN_OFFSET <= image_size && CallsTarget(image + VIEW_INFO_CONSTRUCTOR_RETURN_OFFSET, construct_view_info);
    for (const std::uint32_t return_offset : INIT_VIEWS_RETURN_OFFSETS) {
      callers_read = callers_read && return_offset <= image_size && CallsTarget(image + return_offset, init_views);
    }
    std::size_t exe_view_info_callers = 0u;
    std::size_t exe_init_views_callers = 0u;
    for (WORD section_index = 0; section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      const std::byte* begin = image + section.VirtualAddress;
      for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
        exe_view_info_callers += (CallsTarget(begin + offset, construct_view_info) ? 1u : 0u);
        exe_init_views_callers += (CallsTarget(begin + offset, init_views) ? 1u : 0u);
      }
    }
    if (!callers_read || exe_view_info_callers != 1u || exe_init_views_callers != INIT_VIEWS_RETURN_OFFSETS.size()) {
      TurnOffAntiAliasing(std::format("the exe's FSceneView constructor, FViewInfo constructor and InitViews calls are not the ones read ({} FViewInfo constructor "
                                      "calls, 1 read; {} InitViews calls, {} read); no player view from the engine",
                                      exe_view_info_callers, exe_init_views_callers, INIT_VIEWS_RETURN_OFFSETS.size()));
      return false;
    }
    construct_scene_view_trampoline = construct_scene_view;
    construct_view_info_trampoline = reinterpret_cast<ConstructViewInfoFunction>(construct_view_info);
    init_views_trampoline = reinterpret_cast<InitViewsFunction>(init_views);
    try {
      renodx::utils::detour::Install(std::array{
          renodx::utils::detour::Function(&construct_scene_view_trampoline, &SceneViewConstructorStub),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_view_info_trampoline), &OnConstructViewInfo),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&init_views_trampoline), &OnInitViews)});
    } catch (const std::exception& error) {
      construct_scene_view_trampoline = nullptr;
      construct_view_info_trampoline = nullptr;
      init_views_trampoline = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook the engine's view setup ({}); no player view from the engine", error.what()));
      return false;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: FSceneView constructor, FViewInfo constructor and InitViews hooked at 0x{:08X}, 0x{:08X} and 0x{:08X}; "
                                      "their call sites checked against the exe",
                                      reinterpret_cast<std::uintptr_t>(construct_scene_view), reinterpret_cast<std::uintptr_t>(construct_view_info),
                                      reinterpret_cast<std::uintptr_t>(init_views))
                              .c_str());
#ifndef NDEBUG
    const auto [viewport_draw, viewport_draw_count] = FindCode(VIEWPORT_DRAW_PATTERN);
    std::string viewport_draw_failure;
    if (viewport_draw_count != 1u) {
      viewport_draw_failure = std::format("FViewport::Draw pattern found {} times", viewport_draw_count);
    } else {
      bool viewport_draw_callers_read = true;
      for (const std::uint32_t return_offset : VIEWPORT_DRAW_RETURN_OFFSETS) {
        viewport_draw_callers_read = viewport_draw_callers_read && return_offset <= image_size && CallsTarget(image + return_offset, viewport_draw);
      }
      std::size_t exe_viewport_draw_callers = 0u;
      for (WORD section_index = 0; section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
        const IMAGE_SECTION_HEADER& section = sections[section_index];
        if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
        const std::byte* begin = image + section.VirtualAddress;
        for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
          exe_viewport_draw_callers += (CallsTarget(begin + offset, viewport_draw) ? 1u : 0u);
        }
      }
      if (!viewport_draw_callers_read || exe_viewport_draw_callers != VIEWPORT_DRAW_RETURN_OFFSETS.size()) {
        viewport_draw_failure = std::format("the exe's FViewport::Draw calls are not the ones read ({} calls, {} read)", exe_viewport_draw_callers, VIEWPORT_DRAW_RETURN_OFFSETS.size());
      }
    }
    if (viewport_draw_failure.empty()) {
      viewport_draw_trampoline = reinterpret_cast<ViewportDrawFunction>(viewport_draw);
      try {
        renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&viewport_draw_trampoline), &OnViewportDraw)});
      } catch (const std::exception& error) {
        viewport_draw_trampoline = nullptr;
        viewport_draw_failure = std::format("cannot hook FViewport::Draw ({})", error.what());
      }
    }
    if (viewport_draw_failure.empty()) {
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac upscaling: FViewport::Draw hooked at 0x{:08X}; {} callers checked against the exe",
                                        reinterpret_cast<std::uintptr_t>(viewport_draw), VIEWPORT_DRAW_RETURN_OFFSETS.size())
                                .c_str());
    } else {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: {}; no count of player renders by FViewport::Draw caller", viewport_draw_failure).c_str());
    }
    const auto [tick_rendering_tickables, tick_count] = FindCode(TICK_RENDERING_TICKABLES_PATTERN);
    std::array<std::uint32_t, 4> tick_return_offsets = {};
    std::ranges::copy(RENDER_THREAD_TICK_RETURN_OFFSETS, std::ranges::copy(TICK_START_RETURN_OFFSETS, tick_return_offsets.begin()).out);
    bool tick_callers_read = tick_count == 1u;
    for (const std::uint32_t return_offset : tick_return_offsets) {
      tick_callers_read = tick_callers_read && return_offset <= image_size && CallsTarget(image + return_offset, tick_rendering_tickables);
    }
    std::size_t exe_tick_callers = 0u;
    for (WORD section_index = 0; tick_callers_read && section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      const std::byte* begin = image + section.VirtualAddress;
      for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
        exe_tick_callers += (CallsTarget(begin + offset, tick_rendering_tickables) ? 1u : 0u);
      }
    }
    if (!tick_callers_read || exe_tick_callers != tick_return_offsets.size()) {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: TickRenderingTickables pattern found {} times, {} calls in the exe, {} read; no engine tick counts in the logs",
                                        tick_count, exe_tick_callers, tick_return_offsets.size())
                                .c_str());
    } else {
      tick_rendering_tickables_trampoline = reinterpret_cast<TickRenderingTickablesFunction>(tick_rendering_tickables);
      try {
        renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&tick_rendering_tickables_trampoline), &OnTickRenderingTickables)});
        reshade::log::message(reshade::log::level::info,
                              std::format("batmanac upscaling: TickRenderingTickables hooked at 0x{:08X}; {} callers checked against the exe",
                                          reinterpret_cast<std::uintptr_t>(tick_rendering_tickables), tick_return_offsets.size())
                                  .c_str());
      } catch (const std::exception& error) {
        tick_rendering_tickables_trampoline = nullptr;
        reshade::log::message(reshade::log::level::warning, std::format("batmanac upscaling: cannot hook TickRenderingTickables ({}); no engine tick counts in the logs", error.what()).c_str());
      }
    }
#endif
  }
  if (create_vertex_declaration_trampoline == nullptr) {
    const auto [declaration_destructor, declaration_destructor_count] = FindCode(VERTEX_DECLARATION_DESTRUCTOR_PATTERN);
    const auto [state_constructor, state_constructor_count] = FindCode(SHADER_STATE_CONSTRUCTOR_PATTERN);
    const auto [state_lookup, state_lookup_count] = FindCode(SHADER_STATE_CACHE_LOOKUP_PATTERN);
    const auto [vertex_shader_destructor, vertex_shader_destructor_count] = FindCode(VERTEX_SHADER_DESTRUCTOR_PATTERN);
    if (declaration_destructor_count != 1u || state_constructor_count != 1u || state_lookup_count != 1u || vertex_shader_destructor_count != 1u) {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: vertex declaration and bound shader state patterns found {}, {}, {} and {} times; the engine keeps "
                                        "rebuilding its bound shader states",
                                        declaration_destructor_count, state_constructor_count, state_lookup_count, vertex_shader_destructor_count)
                                .c_str());
    } else {
      create_vertex_declaration_trampoline = reinterpret_cast<CreateVertexDeclarationFunction>(declaration_destructor + VERTEX_DECLARATION_CREATE_CODE_OFFSET);
      construct_shader_state_trampoline = reinterpret_cast<ConstructShaderStateFunction>(state_constructor);
      find_shader_state_trampoline = reinterpret_cast<FindShaderStateFunction>(state_lookup);
      destroy_vertex_shader_trampoline = reinterpret_cast<DestroyVertexShaderFunction>(vertex_shader_destructor);
      try {
        renodx::utils::detour::Install(std::array{
            renodx::utils::detour::Function(reinterpret_cast<void**>(&create_vertex_declaration_trampoline), &OnCreateVertexDeclaration),
            renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_shader_state_trampoline), &OnConstructShaderState),
            renodx::utils::detour::Function(reinterpret_cast<void**>(&find_shader_state_trampoline), &OnFindShaderState),
            renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_vertex_shader_trampoline), &OnDestroyVertexShader)});
        reshade::log::message(reshade::log::level::info,
                              std::format("batmanac upscaling: RHICreateVertexDeclaration, the bound shader state constructor, its cache lookup and the vertex shader's "
                                          "destructor hooked at 0x{:08X}, 0x{:08X}, 0x{:08X} and 0x{:08X}; one vertex declaration per layout",
                                          reinterpret_cast<std::uintptr_t>(declaration_destructor + VERTEX_DECLARATION_CREATE_CODE_OFFSET),
                                          reinterpret_cast<std::uintptr_t>(state_constructor), reinterpret_cast<std::uintptr_t>(state_lookup),
                                          reinterpret_cast<std::uintptr_t>(vertex_shader_destructor))
                                  .c_str());
      } catch (const std::exception& error) {
        create_vertex_declaration_trampoline = nullptr;
        construct_shader_state_trampoline = nullptr;
        find_shader_state_trampoline = nullptr;
        destroy_vertex_shader_trampoline = nullptr;
        reshade::log::message(reshade::log::level::warning,
                              std::format("batmanac upscaling: cannot hook the vertex declaration and bound shader state functions ({}); the engine keeps rebuilding its "
                                          "bound shader states",
                                          error.what())
                                  .c_str());
      }
    }
  }
  if (post_process_runner_trampoline == nullptr) {
    struct EngineCall {
      const char* name;
      std::uint32_t return_offset;
      std::span<const std::int16_t> pattern;
      std::size_t direct_callers;
      void** trampoline;
      void* detour;
    };
    const std::array<EngineCall, 9> engine_calls = {{
        {.name = "post-process runner", .return_offset = GROUP6_RUNNER_RETURN_OFFSET, .pattern = {}, .direct_callers = 5u,
         .trampoline = reinterpret_cast<void**>(&post_process_runner_trampoline), .detour = reinterpret_cast<void*>(&OnPostProcessRunner)},
        {.name = "RenderDPGEnd", .return_offset = 0x5B217Fu, .pattern = RENDER_DPG_END_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&render_dpg_end_trampoline), .detour = reinterpret_cast<void*>(&OnRenderDPGEnd)},
        {.name = "depth priority group begin", .return_offset = 0x5B2168u, .pattern = GROUP_BEGIN_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&group_begin_trampoline), .detour = reinterpret_cast<void*>(&OnGroupBegin)},
        {.name = "Distortion", .return_offset = 0x5AD558u, .pattern = DISTORTION_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&distortion_trampoline), .detour = reinterpret_cast<void*>(&OnDistortion)},
        {.name = "Translucency", .return_offset = 0x5AD5ACu, .pattern = TRANSLUCENCY_PATTERN, .direct_callers = 2u,
         .trampoline = reinterpret_cast<void**>(&translucency_trampoline), .detour = reinterpret_cast<void*>(&OnTranslucency)},
        {.name = "radial blur", .return_offset = 0x5AD617u, .pattern = RADIAL_BLUR_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&radial_blur_trampoline), .detour = reinterpret_cast<void*>(&OnRadialBlur)},
        {.name = "LightShafts", .return_offset = 0x5AD679u, .pattern = LIGHT_SHAFTS_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&light_shafts_trampoline), .detour = reinterpret_cast<void*>(&OnLightShafts)},
        {.name = "Velocities", .return_offset = 0x5AD68Fu, .pattern = VELOCITIES_PATTERN, .direct_callers = 1u,
         .trampoline = reinterpret_cast<void**>(&velocities_trampoline), .detour = reinterpret_cast<void*>(&OnVelocities)},
        {.name = "ResolveSceneColor", .return_offset = RESOLVE_SCENE_COLOR_RETURN_OFFSET, .pattern = RESOLVE_SCENE_COLOR_PATTERN, .direct_callers = 3u,
         .trampoline = reinterpret_cast<void**>(&resolve_scene_color), .detour = nullptr},
    }};
    const std::uint32_t image_size = nt_headers->OptionalHeader.SizeOfImage;
    std::array<const std::byte*, engine_calls.size()> functions = {};
    std::string failure;
    for (std::size_t index = 0u; index < engine_calls.size() && failure.empty(); ++index) {
      const EngineCall& call = engine_calls[index];
      const std::byte* return_address = image + call.return_offset;
      if (call.return_offset > image_size || return_address[-5] != std::byte{0xE8}) {
        failure = std::format("no call before return offset 0x{:X} for {}", call.return_offset, call.name);
        break;
      }
      functions[index] = return_address + EngineField<std::int32_t>(return_address - 4, 0u);
      const std::span<const std::int16_t> pattern = (call.pattern.empty() ? std::span<const std::int16_t>(RUNNER_PATTERN) : call.pattern);
      if (!std::ranges::equal(pattern, std::span(functions[index], pattern.size()),
                              [](std::int16_t expected, std::byte actual) { return expected < 0 || actual == static_cast<std::byte>(expected); })) {
        failure = std::format("{}'s bytes are not the ones read", call.name);
      }
    }
    // The runner's other two calls read: RenderDPGEnd's lighting-only call (0x9AD52F) and World MaterialEffects call.
    for (const std::uint32_t return_offset : {0x5AD534u, WORLD_EFFECTS_RUNNER_RETURN_OFFSET}) {
      if (failure.empty() && !CallsTarget(image + return_offset, functions[0])) {
        failure = std::format("the call before return offset 0x{:X} is not the runner's", return_offset);
      }
    }
    std::array<std::size_t, engine_calls.size()> exe_callers = {};
    for (WORD section_index = 0; failure.empty() && section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      const std::byte* begin = image + section.VirtualAddress;
      for (std::size_t offset = 5u; offset <= section.Misc.VirtualSize; ++offset) {
        for (std::size_t index = 0u; index < engine_calls.size(); ++index) {
          exe_callers[index] += (CallsTarget(begin + offset, functions[index]) ? 1u : 0u);
        }
      }
    }
    for (std::size_t index = 0u; index < engine_calls.size() && failure.empty(); ++index) {
      if (exe_callers[index] != engine_calls[index].direct_callers) {
        failure = std::format("{} has {} direct calls in the exe, {} read", engine_calls[index].name, exe_callers[index], engine_calls[index].direct_callers);
      }
    }
    if (!failure.empty()) {
      TurnOffAntiAliasing(std::format("{}; no upscaler place or after-fog brackets from the engine", failure));
      return false;
    }
    for (std::size_t index = 0u; index < engine_calls.size(); ++index) {
      *engine_calls[index].trampoline = const_cast<std::byte*>(functions[index]);
    }
    try {
      renodx::utils::detour::Install(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&post_process_runner_trampoline), &OnPostProcessRunner),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&render_dpg_end_trampoline), &OnRenderDPGEnd),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&group_begin_trampoline), &OnGroupBegin),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&distortion_trampoline), &OnDistortion),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&translucency_trampoline), &OnTranslucency),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&radial_blur_trampoline), &OnRadialBlur),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&light_shafts_trampoline), &OnLightShafts),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&velocities_trampoline), &OnVelocities)});
    } catch (const std::exception& error) {
      post_process_runner_trampoline = nullptr;
      render_dpg_end_trampoline = nullptr;
      group_begin_trampoline = nullptr;
      distortion_trampoline = nullptr;
      translucency_trampoline = nullptr;
      radial_blur_trampoline = nullptr;
      light_shafts_trampoline = nullptr;
      velocities_trampoline = nullptr;
      resolve_scene_color = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook the post-process runner and the engine calls after the fog ({}); no upscaler place from the engine", error.what()));
      return false;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: post-process runner, RenderDPGEnd, group begin, Distortion, Translucency, radial blur, LightShafts and "
                                      "Velocities hooked from their calls, ResolveSceneColor taken from its call at 0x{:X}; prologues and direct calls checked against the exe",
                                      RESOLVE_SCENE_COLOR_RETURN_OFFSET)
                              .c_str());
  }
  if (update_skinned_mesh_trampoline != nullptr) return true;

  const auto [update_skinned_mesh, update_count] = FindCode(UPDATE_SKINNED_MESH_PATTERN);
  const auto [set_skin_mesh, mesh_count] = FindCode(SET_SKIN_MESH_PATTERN);
  const auto [update_primitive_transform, transform_count] = FindCode(UPDATE_PRIMITIVE_TRANSFORM_PATTERN);
  const auto [set_mesh_material_parameters, material_count] = FindCode(SET_MESH_MATERIAL_PARAMETERS_PATTERN);
  const auto [skeletal_mesh_proxy_constructor, proxy_count] = FindCode(SKELETAL_MESH_PROXY_PATTERN);
  const auto [apex_scene_proxy_constructor, apex_proxy_count] = FindCode(APEX_SCENE_PROXY_PATTERN);
  const auto [set_local_mesh, local_mesh_count] = FindCode(SET_LOCAL_MESH_PATTERN);
  const auto [write_gel_palette, gel_count] = FindCode(WRITE_GEL_PALETTE_PATTERN);
  const auto [write_apex_bones, apex_bones_count] = FindCode(WRITE_APEX_BONES_PATTERN);
  const auto [lock_vertex_buffer, lock_vertex_count] = FindCode(LOCK_VERTEX_BUFFER_PATTERN);
  const auto [lock_index_buffer, lock_index_count] = FindCode(LOCK_INDEX_BUFFER_PATTERN);
  const auto [unlock_vertex_buffer, unlock_vertex_count] = FindCode(UNLOCK_VERTEX_BUFFER_PATTERN);
  const auto [unlock_index_buffer, unlock_index_count] = FindCode(UNLOCK_INDEX_BUFFER_PATTERN);
  const auto [update_morph_vertex_buffer, morph_count] = FindCode(UPDATE_MORPH_VERTEX_BUFFER_PATTERN);
  const auto [draw_indexed_primitive_up, primitive_up_count] = FindCode(DRAW_INDEXED_PRIMITIVE_UP_PATTERN);
  const auto [set_view_parameters, view_parameters_count] = FindCode(SET_VIEW_PARAMETERS_PATTERN);
  const auto [render_mesh_emitter, render_count] = FindCode(RENDER_MESH_EMITTER_PATTERN);
  const auto [init_mesh_emitter_data, data_init_count] = FindCode(INIT_MESH_EMITTER_DATA_PATTERN);
  const auto [update_mesh_pool, pool_update_count] = FindCode(UPDATE_MESH_POOL_PATTERN);
  const auto [add_pool_slot, pool_add_count] = FindCode(ADD_POOL_SLOT_PATTERN);
  const auto [pre_spawn, pre_spawn_count] = FindCode(PRE_SPAWN_PATTERN);
  const auto [destroy_mesh_pool, pool_destructor_count] = FindCode(DESTROY_MESH_POOL_PATTERN);
  const auto [destroy_emitter_data, data_destructor_count] = FindCode(DESTROY_EMITTER_DATA_PATTERN);
  const auto [destroy_emitter_instance, instance_destructor_count] = FindCode(DESTROY_EMITTER_INSTANCE_PATTERN);
  const auto [release_material_proxy_cache, release_proxy_cache_count] = FindCode(RELEASE_MATERIAL_PROXY_CACHE_PATTERN);
  const auto [constant_resource_constructor, constant_resource_count] = FindCode(MATERIAL_INSTANCE_CONSTANT_RESOURCE_PATTERN);
  const auto [time_varying_resource_constructor, time_varying_resource_count] = FindCode(MATERIAL_INSTANCE_TIME_VARYING_RESOURCE_PATTERN);
  const auto [default_instance_constructor, default_instance_count] = FindCode(DEFAULT_MATERIAL_INSTANCE_PATTERN);
  if (release_proxy_cache_count != 1u || constant_resource_count != 1u || time_varying_resource_count != 1u || default_instance_count != 1u) {
    TurnOffAntiAliasing(std::format("material proxy release and kept proxy constructor patterns found {}, {}, {} and {} times; no motion or mask for moving meshes",
                                    release_proxy_cache_count, constant_resource_count, time_varying_resource_count, default_instance_count));
    return false;
  }
  const auto [found_constant_foliage_parameters, constant_foliage_count] = FindCode(CONSTANT_FOLIAGE_PARAMETERS_PATTERN);
  const auto [found_interactive_foliage_parameters, interactive_foliage_count] = FindCode(INTERACTIVE_FOLIAGE_PARAMETERS_PATTERN);
  const auto [interactive_foliage_update, foliage_update_count] = FindCode(INTERACTIVE_FOLIAGE_UPDATE_PATTERN);
  const auto [start_rendering_thread, start_rendering_thread_count] = FindCode(START_RENDERING_THREAD_PATTERN);
  if (constant_foliage_count != 1u || interactive_foliage_count != 1u || foliage_update_count != 1u || start_rendering_thread_count != 1u) {
    TurnOffAntiAliasing(std::format("foliage parameter, foliage update and rendering thread start patterns found {}, {}, {} and {} times; no motion or mask for moving meshes",
                                    constant_foliage_count, interactive_foliage_count, foliage_update_count, start_rendering_thread_count));
    return false;
  }
  const std::array<std::pair<std::byte*, std::uint32_t>, 10> material_parameter_commands = {
      FindCode(CLEAR_SCALAR_PARAMETERS_PATTERN),
      FindCode(SET_SCALAR_PARAMETER_PATTERN),
      FindCode(CLEAR_VECTOR_PARAMETERS_PATTERN),
      FindCode(SET_VECTOR_PARAMETER_PATTERN),
      FindCode(CLEAR_TEXTURE_PARAMETERS_PATTERN),
      FindCode(SET_TEXTURE_PARAMETER_PATTERN),
      FindCode(CLEAR_SCALAR_CURVES_PATTERN),
      FindCode(CLEAR_VECTOR_CURVES_PATTERN),
      FindCode(SET_SCALAR_CURVE_PATTERN),
      FindCode(SET_VECTOR_CURVE_PATTERN)};
  const auto [set_parent_command, set_parent_command_count] = FindCode(SET_PARENT_COMMAND_PATTERN);
  const std::array<std::pair<std::byte*, std::uint32_t>, 10> material_resolution_writers = {
      FindCode(SET_SHADER_MAP_PATTERN),
      FindCode(FLUSH_SHADER_MAP_PATTERN),
      FindCode(CACHE_SHADERS_PATTERN),
      FindCode(INIT_SHADER_MAP_PATTERN),
      FindCode(COMPILE_MATERIAL_PATTERN),
      FindCode(DESTROY_MATERIAL_PATTERN),
      FindCode(CACHE_INSTANCE_RESOURCE_SHADERS_PATTERN),
      FindCode(FINISH_DESTROY_INSTANCE_PATTERN),
      FindCode(SERIALIZE_INSTANCE_PATTERN),
      FindCode(POST_LOAD_INSTANCE_PATTERN)};
  const auto found_once = [](const std::pair<std::byte*, std::uint32_t>& found) { return found.second == 1u; };
  if (set_parent_command_count != 1u || !std::ranges::all_of(material_parameter_commands, found_once) || !std::ranges::all_of(material_resolution_writers, found_once)) {
    std::string counts;
    for (const auto& [found, count] : material_parameter_commands) {
      counts += std::format("{} ", count);
    }
    counts += std::format("{} /", set_parent_command_count);
    for (const auto& [found, count] : material_resolution_writers) {
      counts += std::format(" {}", count);
    }
    TurnOffAntiAliasing(std::format("material instance command and material writer patterns found {} times (each once expected); no motion or mask for moving meshes", counts));
    return false;
  }
  const auto [get_sprite_dynamic_data, get_dynamic_data_count] = FindCode(GET_SPRITE_DYNAMIC_DATA_PATTERN);
  const auto [fill_sprite_vertices, sprite_fill_count] = FindCode(FILL_SPRITE_VERTICES_PATTERN);
  const auto [remove_primitive_body, remove_body_count] = FindCode(REMOVE_PRIMITIVE_BODY_PATTERN);
  const auto [add_primitive_body, add_body_count] = FindCode(ADD_PRIMITIVE_BODY_PATTERN);
  const auto [finish_destroy_object, finish_destroy_count] = FindCode(FINISH_DESTROY_OBJECT_PATTERN);
  const auto [destroy_view_state, destroy_view_state_count] = FindCode(DESTROY_VIEW_STATE_PATTERN);
  const auto [replace_rope_render_data, replace_rope_render_data_count] = FindCode(REPLACE_ROPE_RENDER_DATA_PATTERN);
  const auto [replace_rope2_render_data, replace_rope2_render_data_count] = FindCode(REPLACE_ROPE2_RENDER_DATA_PATTERN);
  const auto [destroy_rope_proxy, destroy_rope_proxy_count] = FindCode(DESTROY_ROPE_PROXY_PATTERN);
  const auto [delete_scene, delete_scene_count] = FindCode(DELETE_SCENE_PATTERN);
  const auto [delete_mesh_object, delete_mesh_object_count] = FindCode(DELETE_MESH_OBJECT_PATTERN);
  const auto [release_render_resource, release_render_resource_count] = FindCode(RELEASE_RENDER_RESOURCE_PATTERN);
  const auto [destroy_shader_map, destroy_shader_map_count] = FindCode(DESTROY_SHADER_MAP_PATTERN);
  const auto [translucency_draw, translucency_draw_count] = FindCode(TRANSLUCENCY_DRAW_PATTERN);
  const auto [rain_render, rain_render_count] = FindCode(RAIN_RENDER_PATTERN);
  const auto [rope_draw, rope_draw_count] = FindCode(ROPE_DRAW_PATTERN);
  const auto [leaf_tree_fill, leaf_tree_fill_count] = FindCode(LEAF_TREE_FILL_PATTERN);
  const auto [node_array_fill, node_array_fill_count] = FindCode(NODE_ARRAY_FILL_PATTERN);
  const auto [construct_rope_render_data, construct_rope_render_data_count] = FindCode(CONSTRUCT_ROPE_RENDER_DATA_PATTERN);
  const auto [check_end_1_attachment, check_end_1_attachment_count] = FindCode(CHECK_END_1_ATTACHMENT_PATTERN);
  const auto [check_end_2_attachment, check_end_2_attachment_count] = FindCode(CHECK_END_2_ATTACHMENT_PATTERN);
  const auto [refresh_render_points, refresh_render_points_count] = FindCode(REFRESH_RENDER_POINTS_PATTERN);
  const auto [update_render_updater, update_render_updater_count] = FindCode(UPDATE_RENDER_UPDATER_PATTERN);
  const auto [create_rope_render_data, create_rope_render_data_count] = FindCode(CREATE_ROPE_RENDER_DATA_PATTERN);
  const auto [simple_chain_points, simple_chain_points_count] = FindCode(SIMPLE_CHAIN_POINTS_PATTERN);
  const auto [sphere_chain_points, sphere_chain_points_count] = FindCode(SPHERE_CHAIN_POINTS_PATTERN);
  const auto [capsule_chain_points, capsule_chain_points_count] = FindCode(CAPSULE_CHAIN_POINTS_PATTERN);
  const auto [base_render_points, base_render_points_count] = FindCode(BASE_RENDER_POINTS_PATTERN);
  const auto [finalise_base_physics, finalise_base_physics_count] = FindCode(FINALISE_BASE_PHYSICS_PATTERN);
  const auto [add_end_connections, add_end_connections_count] = FindCode(ADD_END_CONNECTIONS_PATTERN);
  const auto [add_render_point, add_render_point_count] = FindCode(ADD_RENDER_POINT_PATTERN);
  const auto [insert_render_point, insert_render_point_count] = FindCode(INSERT_RENDER_POINT_PATTERN);
  const auto [add_spooled_effect, add_spooled_effect_count] = FindCode(ADD_SPOOLED_EFFECT_PATTERN);
  const auto [spool_get_position, spool_get_position_count] = FindCode(SPOOL_GET_POSITION_PATTERN);
  const auto [delete_rope_leaf, delete_rope_leaf_count] = FindCode(DELETE_ROPE_LEAF_PATTERN);
  const auto [delete_rope_node, delete_rope_node_count] = FindCode(DELETE_ROPE_NODE_PATTERN);
  const auto [remove_section, remove_section_count] = FindCode(REMOVE_SECTION_PATTERN);
  const auto [unlink_chain_node, unlink_chain_node_count] = FindCode(UNLINK_CHAIN_NODE_PATTERN);
  const auto [remove_sphere_node, remove_sphere_node_count] = FindCode(REMOVE_SPHERE_NODE_PATTERN);
  const auto [remove_capsule, remove_capsule_count] = FindCode(REMOVE_CAPSULE_PATTERN);
  const auto [reverse_rope_tree, reverse_rope_tree_count] = FindCode(REVERSE_ROPE_TREE_PATTERN);
  const auto [join_rope, join_rope_count] = FindCode(JOIN_ROPE_PATTERN);
  const auto [split_rope, split_rope_count] = FindCode(SPLIT_ROPE_PATTERN);
  const auto [add_transform_rope, add_transform_rope_count] = FindCode(ADD_TRANSFORM_ROPE_PATTERN);
  const auto [add_transform_chain, add_transform_chain_count] = FindCode(ADD_TRANSFORM_CHAIN_PATTERN);
  const auto [found_slerp_quat, slerp_quat_count] = FindCode(SLERP_QUAT_PATTERN);
  const auto [found_quat_rotation_translation_matrix, quat_rotation_translation_matrix_count] = FindCode(QUAT_ROTATION_TRANSLATION_MATRIX_PATTERN);
  const auto [draw_quad, draw_quad_count] = FindCode(DRAW_QUAD_PATTERN);
  const auto [draw_primitive_up, draw_primitive_up_count] = FindCode(DRAW_PRIMITIVE_UP_PATTERN);
  const auto [vertex_material_set, vertex_material_set_count] = FindCode(VERTEX_MATERIAL_SET_PATTERN);
  const auto [hull_material_set, hull_material_set_count] = FindCode(HULL_MATERIAL_SET_PATTERN);
  const auto [domain_material_set, domain_material_set_count] = FindCode(DOMAIN_MATERIAL_SET_PATTERN);
  if (vertex_material_set_count != 1u || hull_material_set_count != 1u || domain_material_set_count != 1u) {
    TurnOffAntiAliasing(std::format("material Set patterns found {}, {} and {} times; no motion or mask for moving meshes", vertex_material_set_count, hull_material_set_count,
                                    domain_material_set_count));
    return false;
  }
  const auto [hull_set_mesh, hull_set_mesh_count] = FindCode(HULL_SET_MESH_PATTERN);
  const auto [domain_set_mesh, domain_set_mesh_count] = FindCode(DOMAIN_SET_MESH_PATTERN);
  const auto [pixel_set_mesh, pixel_set_mesh_count] = FindCode(PIXEL_SET_MESH_PATTERN);
  const auto [render_base_pass_group, base_pass_group_count] = FindCode(RENDER_BASE_PASS_GROUP_PATTERN);
  const auto [found_modifies_mesh_position, modifies_mesh_position_count] = FindCode(MODIFIES_MESH_POSITION_PATTERN);
  const auto [found_normalize_matrix_rows, normalize_matrix_rows_count] = FindCode(NORMALIZE_MATRIX_ROWS_PATTERN);
  const auto [found_evaluate_expressions, evaluate_expressions_count] = FindCode(EVALUATE_EXPRESSIONS_PATTERN);
  const auto [found_engine_free, engine_free_count] = FindCode(ENGINE_FREE_PATTERN);
  const auto [found_bounds_box, bounds_box_count] = FindCode(BOUNDS_BOX_PATTERN);
  const auto [found_box_squared_distance, box_squared_distance_count] = FindCode(BOX_SQUARED_DISTANCE_PATTERN);
  if (hull_set_mesh_count != 1u || domain_set_mesh_count != 1u || pixel_set_mesh_count != 1u || base_pass_group_count != 1u) {
    TurnOffAntiAliasing(std::format("material SetMesh and base pass group patterns found {}, {}, {} and {} times; no motion or mask for moving meshes", hull_set_mesh_count,
                                    domain_set_mesh_count, pixel_set_mesh_count, base_pass_group_count));
    return false;
  }
  if (modifies_mesh_position_count != 1u || normalize_matrix_rows_count != 1u || evaluate_expressions_count != 1u || engine_free_count != 1u) {
    TurnOffAntiAliasing(std::format("FMaterial::MaterialModifiesMeshPosition, matrix row normalize, uniform expression evaluation and GMalloc free patterns found {}, {}, {} and {} "
                                    "times; no motion or mask for moving meshes",
                                    modifies_mesh_position_count, normalize_matrix_rows_count, evaluate_expressions_count, engine_free_count));
    return false;
  }
  if (bounds_box_count != 1u || box_squared_distance_count != 1u) {
    TurnOffAntiAliasing(std::format("bounds box and box squared distance patterns found {} and {} times; no motion or mask for moving meshes", bounds_box_count,
                                    box_squared_distance_count));
    return false;
  }
  const auto [ocean_parameters, ocean_parameters_count] = FindCode(OCEAN_PARAMETERS_PATTERN);
  if (ocean_parameters_count != 1u) {
    TurnOffAntiAliasing(std::format("Ocean SetParameters pattern found {} times; no motion or mask for moving meshes", ocean_parameters_count));
    return false;
  }
  // The engine's D3DXMatrixInverse import thunk: jmp dword ptr [import slot].
  if (MATRIX_INVERSE_THUNK_OFFSET + 6u > nt_headers->OptionalHeader.SizeOfImage || image[MATRIX_INVERSE_THUNK_OFFSET] != std::byte{0xFF}
      || image[MATRIX_INVERSE_THUNK_OFFSET + 1u] != std::byte{0x25}) {
    TurnOffAntiAliasing(std::format("no D3DXMatrixInverse import thunk at offset 0x{:X}; no motion or mask for moving meshes", MATRIX_INVERSE_THUNK_OFFSET));
    return false;
  }
  const auto* const matrix_inverse_slot = EngineField<const std::byte*>(image + MATRIX_INVERSE_THUNK_OFFSET + 2u, 0u);
  if (matrix_inverse_slot < image || matrix_inverse_slot + sizeof(void*) > image + nt_headers->OptionalHeader.SizeOfImage
      || EngineField<MatrixInverseFunction>(matrix_inverse_slot, 0u) == nullptr) {
    TurnOffAntiAliasing(std::format("no D3DXMatrixInverse import slot behind the thunk at offset 0x{:X}; no motion or mask for moving meshes", MATRIX_INVERSE_THUNK_OFFSET));
    return false;
  }
  if (translucency_draw_count != 1u || rain_render_count != 1u || draw_quad_count != 1u || draw_primitive_up_count != 1u) {
    TurnOffAntiAliasing(std::format("translucency patterns found {}, {}, {} and {} times; no effect mask or held-back draws", translucency_draw_count, rain_render_count,
                                    draw_quad_count, draw_primitive_up_count));
    return false;
  }
  if (update_count != 1u || mesh_count != 1u || transform_count != 1u || material_count != 1u || proxy_count != 1u || apex_proxy_count != 1u || local_mesh_count != 1u
      || gel_count != 1u || apex_bones_count != 1u || lock_vertex_count != 1u || lock_index_count != 1u || unlock_vertex_count != 1u || unlock_index_count != 1u
      || morph_count != 1u || primitive_up_count != 1u
      || view_parameters_count != 1u || render_count != 1u || data_init_count != 1u || pool_update_count != 1u || pool_destructor_count != 1u || data_destructor_count != 1u
      || remove_body_count != 1u || add_body_count != 1u || finish_destroy_count != 1u || pool_add_count != 1u || pre_spawn_count != 1u || instance_destructor_count != 1u
      || get_dynamic_data_count != 1u || sprite_fill_count != 1u) {
    TurnOffAntiAliasing(std::format("engine mesh patterns found {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} and {} times; no motion or mask for moving meshes",
                                    update_count, mesh_count, transform_count, material_count, proxy_count, apex_proxy_count, local_mesh_count, gel_count, apex_bones_count,
                                    lock_vertex_count, lock_index_count, unlock_vertex_count, unlock_index_count, morph_count, primitive_up_count, view_parameters_count, render_count, data_init_count, pool_update_count,
                                    pool_destructor_count, data_destructor_count, remove_body_count, add_body_count, finish_destroy_count, pool_add_count, pre_spawn_count, instance_destructor_count,
                                    get_dynamic_data_count, sprite_fill_count));
    return false;
  }
  // The callers the hooks tell by their return offsets: Init's replay frame caller, whose emitter data gets no spawn
  // serials, and the mesh particle feeder's pool slot add.
  for (const auto& [return_offset, target] : {std::pair{REPLAY_INIT_RETURN_OFFSET, init_mesh_emitter_data}, std::pair{MESH_POOL_ADD_RETURN_OFFSET, add_pool_slot},
                                              std::pair{OCEAN_PARAMETERS_RETURN_OFFSETS[0], ocean_parameters}, std::pair{OCEAN_PARAMETERS_RETURN_OFFSETS[1], ocean_parameters}}) {
    if (return_offset > nt_headers->OptionalHeader.SizeOfImage || !CallsTarget(image + return_offset, target)) {
      TurnOffAntiAliasing(std::format("no call of a hooked engine function before return offset 0x{:X}; no motion or mask for moving meshes", return_offset));
      return false;
    }
  }
  // The translucency draw's callers and the upsample composite's quad call, by the return offsets the hooks compare.
  for (const auto& [return_offset, target] : {std::pair{TRANSLUCENCY_SCENE_RETURN_OFFSETS[0], translucency_draw}, std::pair{TRANSLUCENCY_SCENE_RETURN_OFFSETS[1], translucency_draw},
                                              std::pair{TRANSLUCENCY_SCENE_RETURN_OFFSETS[2], translucency_draw}, std::pair{TRANSLUCENCY_TILE_RETURN_OFFSET, translucency_draw},
                                              std::pair{PARTICLE_UPSAMPLE_QUAD_RETURN_OFFSET, draw_quad}}) {
    if (return_offset > nt_headers->OptionalHeader.SizeOfImage || !CallsTarget(image + return_offset, target)) {
      TurnOffAntiAliasing(std::format("no call of a hooked translucency function before return offset 0x{:X}; no effect mask or held-back draws", return_offset));
      return false;
    }
  }
  // The rain proxy's and the RHI's table slots of the hooked functions.
  for (const auto& [slot_offset, target] : {std::pair{RAIN_RENDER_SLOT_OFFSET, rain_render}, std::pair{RHI_DRAW_PRIMITIVE_UP_SLOT_OFFSET, draw_primitive_up}}) {
    if (slot_offset >= nt_headers->OptionalHeader.SizeOfImage || EngineField<const std::byte*>(image + slot_offset, 0u) != target) {
      TurnOffAntiAliasing(std::format("no hooked translucency function in the table slot at offset 0x{:X}; no effect mask or held-back draws", slot_offset));
      return false;
    }
  }
  if (rope_draw_count != 1u || ROPE_DRAW_SLOT_OFFSET >= nt_headers->OptionalHeader.SizeOfImage || EngineField<const std::byte*>(image + ROPE_DRAW_SLOT_OFFSET, 0u) != rope_draw) {
    TurnOffAntiAliasing(std::format("rope proxy DrawDynamicElements pattern found {} times, or not in the vtable slot at offset 0x{:X}; no motion or mask for moving meshes",
                                    rope_draw_count, ROPE_DRAW_SLOT_OFFSET));
    return false;
  }
  if (const std::array<std::uint32_t, 34> rope_counts = {base_render_points_count, finalise_base_physics_count, add_end_connections_count, add_render_point_count,
                                                         insert_render_point_count, add_spooled_effect_count, spool_get_position_count, leaf_tree_fill_count, node_array_fill_count, construct_rope_render_data_count, check_end_1_attachment_count, check_end_2_attachment_count, refresh_render_points_count, update_render_updater_count, create_rope_render_data_count, simple_chain_points_count, sphere_chain_points_count, capsule_chain_points_count, delete_rope_leaf_count, delete_rope_node_count, remove_section_count, unlink_chain_node_count, remove_sphere_node_count, remove_capsule_count, reverse_rope_tree_count, join_rope_count, split_rope_count, add_transform_rope_count, add_transform_chain_count, slerp_quat_count, quat_rotation_translation_matrix_count, replace_rope_render_data_count, replace_rope2_render_data_count, destroy_rope_proxy_count};
      !std::ranges::all_of(rope_counts, [](std::uint32_t count) { return count == 1u; })) {
    std::string found_counts;
    for (const std::uint32_t count : rope_counts) {
      found_counts += std::format("{} ", count);
    }
    TurnOffAntiAliasing(std::format("rope fill, free, restructure, ring, math and render data end patterns found {}times (each once expected); no motion or mask for moving meshes", found_counts));
    return false;
  }
  if (destroy_view_state_count != 1u || delete_scene_count != 1u || delete_mesh_object_count != 1u || release_render_resource_count != 1u || destroy_shader_map_count != 1u) {
    TurnOffAntiAliasing(std::format("view state, scene, mesh object, render resource and shader map end patterns found {}, {}, {}, {} and {} times; no motion or mask for moving meshes",
                                    destroy_view_state_count, delete_scene_count, delete_mesh_object_count, release_render_resource_count, destroy_shader_map_count));
    return false;
  }
  // The scene's and the GPU-skin mesh object's deleting destructors in their table slots.
  for (const auto& [slot_offset, target] : {std::pair{SCENE_DELETE_SLOT_OFFSET, delete_scene}, std::pair{MESH_OBJECT_DELETE_SLOT_OFFSET, delete_mesh_object}}) {
    if (slot_offset >= nt_headers->OptionalHeader.SizeOfImage || EngineField<const std::byte*>(image + slot_offset, 0u) != target) {
      TurnOffAntiAliasing(std::format("no hooked deleting destructor in the table slot at offset 0x{:X}; no motion or mask for moving meshes", slot_offset));
      return false;
    }
  }
  // The rope leaf's and node's deleting destructors in slot 0 of their vtables, and the rope calls the hooks tell by their
  // return offsets.
  for (const auto& [vtable_offset, target] : {std::pair{ROPE_LEAF_VTABLE_OFFSET, delete_rope_leaf}, std::pair{ROPE_NODE_VTABLE_OFFSET, delete_rope_node}}) {
    if (vtable_offset >= nt_headers->OptionalHeader.SizeOfImage || EngineField<const std::byte*>(image + vtable_offset, 0u) != target) {
      TurnOffAntiAliasing(std::format("no rope section deleting destructor in slot 0 of the vtable at offset 0x{:X}; no motion or mask for moving meshes", vtable_offset));
      return false;
    }
  }
  for (const auto& [return_offset, target] :
       {std::pair{LEAF_TREE_RENDER_DATA_RETURN_OFFSET, construct_rope_render_data}, std::pair{NODE_ARRAY_RENDER_DATA_RETURN_OFFSET, construct_rope_render_data},
        std::pair{SPOOLED_RENDER_DATA_RETURN_OFFSET, construct_rope_render_data}, std::pair{RENDER_UPDATER_RENDER_DATA_RETURN_OFFSET, create_rope_render_data},
        std::pair{END_ATTACHMENT_CHECK_RETURN_OFFSETS[0], check_end_1_attachment}, std::pair{END_ATTACHMENT_CHECK_RETURN_OFFSETS[1], check_end_2_attachment},
        std::pair{ADD_TRANSFORM_RETURN_OFFSETS[0][0], add_transform_rope}, std::pair{ADD_TRANSFORM_RETURN_OFFSETS[0][1], add_transform_rope},
        std::pair{ADD_TRANSFORM_RETURN_OFFSETS[0][2], add_transform_rope}, std::pair{ADD_TRANSFORM_RETURN_OFFSETS[1][0], add_transform_chain},
        std::pair{ADD_TRANSFORM_RETURN_OFFSETS[1][1], add_transform_chain}, std::pair{ADD_TRANSFORM_RETURN_OFFSETS[1][2], add_transform_chain},
        std::pair{END_CONNECTION_APPEND_RETURN_OFFSETS[0], add_render_point}, std::pair{END_CONNECTION_APPEND_RETURN_OFFSETS[1], add_render_point},
        std::pair{CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS[0], add_render_point}, std::pair{CONNECTIONS_ONLY_APPEND_RETURN_OFFSETS[1], add_render_point},
        std::pair{END_2_OFFSET_COPY_RETURN_OFFSET, add_render_point}, std::pair{END_1_OFFSET_COPY_RETURN_OFFSET, insert_render_point},
        std::pair{SPOOLED_SUB_POINT_RETURN_OFFSET, spool_get_position}}) {
    if (return_offset > nt_headers->OptionalHeader.SizeOfImage || !CallsTarget(image + return_offset, target)) {
      TurnOffAntiAliasing(std::format("no call of a hooked rope function before return offset 0x{:X}; no motion or mask for moving meshes", return_offset));
      return false;
    }
  }
  // The hooked functions in the mesh and sprite emitter classes' vtables: PreSpawn, the sprite instance's GetDynamicData and
  // the sprite data's fill.
  for (const auto& [vtable_offset, slot, target] : {std::tuple{MESH_EMITTER_INSTANCE_VTABLE_OFFSET, EMITTER_INSTANCE_PRE_SPAWN_SLOT, pre_spawn},
                                                    std::tuple{SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET, EMITTER_INSTANCE_PRE_SPAWN_SLOT, pre_spawn},
                                                    std::tuple{SPRITE_EMITTER_INSTANCE_VTABLE_OFFSET, EMITTER_INSTANCE_GET_DYNAMIC_DATA_SLOT, get_sprite_dynamic_data},
                                                    std::tuple{SPRITE_EMITTER_DATA_VTABLE_OFFSET, SPRITE_DATA_FILL_SLOT, fill_sprite_vertices}}) {
    if (vtable_offset + slot >= nt_headers->OptionalHeader.SizeOfImage || EngineField<const std::byte*>(image + vtable_offset, slot) != target) {
      TurnOffAntiAliasing(std::format("no hooked function in slot 0x{:X} of the emitter vtable at offset 0x{:X}; no motion or mask for moving meshes", slot, vtable_offset));
      return false;
    }
  }
  // Each mesh and sprite emitter class's scalar deleting destructor reaches the hooked base destructor body: directly, or
  // through its body's call.
  const std::byte* const image_end = image + nt_headers->OptionalHeader.SizeOfImage;
  for (const auto& [calls, base] : {std::pair{EMITTER_INSTANCE_BASE_DESTRUCTOR_CALLS, destroy_emitter_instance}, std::pair{EMITTER_DATA_BASE_DESTRUCTOR_CALLS, destroy_emitter_data}}) {
    for (const auto& [vtable_offset, slot_call_return_offset, base_call_return_offset] : calls) {
      const auto* deleting_destructor = (vtable_offset < nt_headers->OptionalHeader.SizeOfImage ? EngineField<const std::byte*>(image + vtable_offset, 0u) : nullptr);
      const std::byte* slot_return = (deleting_destructor != nullptr ? deleting_destructor + slot_call_return_offset : nullptr);
      bool reaches_base = slot_return != nullptr && deleting_destructor >= image && slot_return <= image_end;
      if (reaches_base && base_call_return_offset == 0u) {
        reaches_base = CallsTarget(slot_return, base);
      } else if (reaches_base) {
        const std::byte* const body = slot_return + EngineField<std::int32_t>(slot_return - 4, 0u);
        reaches_base = slot_return[-5] == std::byte{0xE8} && body >= image && body + base_call_return_offset <= image_end && CallsTarget(body + base_call_return_offset, base);
      }
      if (!reaches_base) {
        TurnOffAntiAliasing(std::format("no call of the base destructor body from the slot 0 of the emitter vtable at offset 0x{:X}; no motion or mask for moving meshes", vtable_offset));
        return false;
      }
    }
  }
  skeletal_mesh_proxy_vtable = EngineField<std::uintptr_t>(skeletal_mesh_proxy_constructor, 3u);
  apex_scene_proxy_vtable = EngineField<std::uintptr_t>(apex_scene_proxy_constructor, 8u);
  kept_proxy_vtables = {EngineField<std::uintptr_t>(constant_resource_constructor, 80u), EngineField<std::uintptr_t>(time_varying_resource_constructor, 80u),
                        EngineField<std::uintptr_t>(default_instance_constructor, 46u)};
  morph_fill_guard = EngineField<const std::uint32_t*>(update_morph_vertex_buffer, MORPH_FILL_GUARD_CODE_OFFSET);
  morph_fill_entry = EngineField<const std::byte*>(update_morph_vertex_buffer, MORPH_FILL_ENTRY_CODE_OFFSET);
  update_skinned_mesh_trampoline = reinterpret_cast<UpdateSkinnedMeshFunction>(update_skinned_mesh);
  set_skin_mesh_trampoline = reinterpret_cast<SetSkinMeshFunction>(set_skin_mesh);
  update_primitive_transform_trampoline = reinterpret_cast<UpdatePrimitiveTransformFunction>(update_primitive_transform);
  set_mesh_material_parameters_trampoline = reinterpret_cast<SetMeshMaterialParametersFunction>(set_mesh_material_parameters);
  set_local_mesh_trampoline = reinterpret_cast<SetSkinMeshFunction>(set_local_mesh);
  write_gel_palette_trampoline = reinterpret_cast<WriteGelPaletteFunction>(write_gel_palette);
  write_apex_bones_trampoline = reinterpret_cast<WriteApexBonesFunction>(write_apex_bones);
  lock_vertex_buffer_trampoline = reinterpret_cast<LockVertexBufferFunction>(lock_vertex_buffer);
  lock_index_buffer_trampoline = reinterpret_cast<LockIndexBufferFunction>(lock_index_buffer);
  unlock_vertex_buffer_trampoline = reinterpret_cast<UnlockBufferFunction>(unlock_vertex_buffer);
  unlock_index_buffer_trampoline = reinterpret_cast<UnlockBufferFunction>(unlock_index_buffer);
  update_morph_vertex_buffer_trampoline = reinterpret_cast<UpdateMorphVertexBufferFunction>(update_morph_vertex_buffer);
  draw_indexed_primitive_up_trampoline = reinterpret_cast<DrawIndexedPrimitiveUpFunction>(draw_indexed_primitive_up);
  set_view_parameters_trampoline = reinterpret_cast<SetViewParametersFunction>(set_view_parameters);
  render_mesh_emitter_trampoline = reinterpret_cast<RenderMeshEmitterFunction>(render_mesh_emitter);
  init_mesh_emitter_data_trampoline = reinterpret_cast<InitMeshEmitterDataFunction>(init_mesh_emitter_data);
  update_mesh_pool_trampoline = reinterpret_cast<UpdateMeshPoolFunction>(update_mesh_pool);
  add_pool_slot_trampoline = reinterpret_cast<AddPoolSlotFunction>(add_pool_slot);
  pre_spawn_trampoline = reinterpret_cast<PreSpawnFunction>(pre_spawn);
  destroy_mesh_pool_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_mesh_pool);
  destroy_emitter_data_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_emitter_data);
  destroy_emitter_instance_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_emitter_instance);
  release_material_proxy_cache_trampoline = reinterpret_cast<DestroyObjectFunction>(release_material_proxy_cache);
  interactive_foliage_update_trampoline = reinterpret_cast<RenderCommandExecuteFunction>(interactive_foliage_update);
  start_rendering_thread_trampoline = reinterpret_cast<StartRenderingThreadFunction>(start_rendering_thread);
  for (std::size_t command = 0u; command < material_parameter_commands.size(); ++command) {
    material_parameter_command_trampolines[command] = reinterpret_cast<RenderCommandExecuteFunction>(material_parameter_commands[command].first);
  }
  set_parent_command_trampoline = reinterpret_cast<RenderCommandExecuteFunction>(set_parent_command);
  for (std::size_t writer = 0u; writer < material_resolution_writers.size(); ++writer) {
    material_resolution_writer_trampolines[writer] = material_resolution_writers[writer].first;
  }
  constant_foliage_parameters = reinterpret_cast<std::uintptr_t>(found_constant_foliage_parameters);
  interactive_foliage_parameters = reinterpret_cast<std::uintptr_t>(found_interactive_foliage_parameters);
  get_sprite_dynamic_data_trampoline = reinterpret_cast<GetDynamicDataFunction>(get_sprite_dynamic_data);
  fill_sprite_vertices_trampoline = reinterpret_cast<FillSpriteVerticesFunction>(fill_sprite_vertices);
  remove_primitive_body_trampoline = reinterpret_cast<PrimitiveBodyFunction>(remove_primitive_body);
  add_primitive_body_trampoline = reinterpret_cast<PrimitiveBodyFunction>(add_primitive_body);
  finish_destroy_object_trampoline = reinterpret_cast<FinishDestroyFunction>(finish_destroy_object);
  destroy_view_state_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_view_state);
  replace_rope_render_data_trampolines = {reinterpret_cast<RenderCommandExecuteFunction>(replace_rope_render_data), reinterpret_cast<RenderCommandExecuteFunction>(replace_rope2_render_data)};
  destroy_rope_proxy_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_rope_proxy);
  delete_scene_trampoline = reinterpret_cast<DeletingDestructorFunction>(delete_scene);
  delete_mesh_object_trampoline = reinterpret_cast<DeletingDestructorFunction>(delete_mesh_object);
  release_render_resource_trampoline = reinterpret_cast<DestroyObjectFunction>(release_render_resource);
  destroy_shader_map_trampoline = reinterpret_cast<DestroyObjectFunction>(destroy_shader_map);
  translucency_draw_trampoline = reinterpret_cast<TranslucencyDrawFunction>(translucency_draw);
  rain_render_trampoline = reinterpret_cast<RainRenderFunction>(rain_render);
  rope_draw_trampoline = reinterpret_cast<RopeDrawFunction>(rope_draw);
  leaf_tree_fill_trampoline = reinterpret_cast<RopeFillFunction>(leaf_tree_fill);
  node_array_fill_trampoline = reinterpret_cast<RopeFillFunction>(node_array_fill);
  construct_rope_render_data_trampoline = reinterpret_cast<ConstructRopeRenderDataFunction>(construct_rope_render_data);
  check_end_attachment_trampolines[0] = reinterpret_cast<CheckEndAttachmentFunction>(check_end_1_attachment);
  check_end_attachment_trampolines[1] = reinterpret_cast<CheckEndAttachmentFunction>(check_end_2_attachment);
  refresh_render_points_trampoline = reinterpret_cast<RefreshRenderPointsFunction>(refresh_render_points);
  update_render_updater_trampoline = reinterpret_cast<UpdateRenderUpdaterFunction>(update_render_updater);
  create_rope_render_data_trampoline = reinterpret_cast<CreateRopeRenderDataFunction>(create_rope_render_data);
  calculate_render_points_trampolines[0] = reinterpret_cast<CalculateRenderPointsFunction>(simple_chain_points);
  calculate_render_points_trampolines[1] = reinterpret_cast<CalculateRenderPointsFunction>(sphere_chain_points);
  calculate_render_points_trampolines[2] = reinterpret_cast<CalculateRenderPointsFunction>(capsule_chain_points);
  calculate_render_points_trampolines[3] = reinterpret_cast<CalculateRenderPointsFunction>(base_render_points);
  finalise_base_physics_trampoline = reinterpret_cast<FinaliseBasePhysicsFunction>(finalise_base_physics);
  add_end_connections_trampoline = reinterpret_cast<AddEndConnectionsFunction>(add_end_connections);
  add_render_point_trampoline = reinterpret_cast<AddRenderPointFunction>(add_render_point);
  insert_render_point_trampoline = reinterpret_cast<InsertRenderPointFunction>(insert_render_point);
  add_spooled_effect_trampoline = reinterpret_cast<AddSpooledEffectFunction>(add_spooled_effect);
  spool_get_position_trampoline = reinterpret_cast<SpoolGetPositionFunction>(spool_get_position);
  rope_section_delete_trampolines[0] = reinterpret_cast<RopeDeleteFunction>(delete_rope_leaf);
  rope_section_delete_trampolines[1] = reinterpret_cast<RopeDeleteFunction>(delete_rope_node);
  remove_section_trampoline = reinterpret_cast<RemoveSectionFunction>(remove_section);
  unlink_chain_node_trampoline = reinterpret_cast<UnlinkChainNodeFunction>(unlink_chain_node);
  remove_sphere_node_trampoline = reinterpret_cast<RemoveSphereNodeFunction>(remove_sphere_node);
  remove_capsule_trampoline = reinterpret_cast<RemoveCapsuleFunction>(remove_capsule);
  reverse_rope_tree_trampoline = reinterpret_cast<ReverseRopeTreeFunction>(reverse_rope_tree);
  join_rope_trampoline = reinterpret_cast<JoinRopeFunction>(join_rope);
  split_rope_trampoline = reinterpret_cast<SplitRopeFunction>(split_rope);
  rope_add_transform_trampolines[0] = reinterpret_cast<RopeAddTransformFunction>(add_transform_rope);
  rope_add_transform_trampolines[1] = reinterpret_cast<RopeAddTransformFunction>(add_transform_chain);
  slerp_quat = reinterpret_cast<SlerpQuatFunction>(found_slerp_quat);
  quat_rotation_translation_matrix = reinterpret_cast<QuatRotationTranslationMatrixFunction>(found_quat_rotation_translation_matrix);
  draw_quad_trampoline = reinterpret_cast<DrawQuadFunction>(draw_quad);
  draw_primitive_up_trampoline = reinterpret_cast<DrawPrimitiveUpFunction>(draw_primitive_up);
  material_set_trampolines = {reinterpret_cast<MaterialSetFunction>(vertex_material_set), reinterpret_cast<MaterialSetFunction>(hull_material_set),
                              reinterpret_cast<MaterialSetFunction>(domain_material_set)};
  tessellation_set_mesh_trampolines = {reinterpret_cast<TessellationSetMeshFunction>(hull_set_mesh), reinterpret_cast<TessellationSetMeshFunction>(domain_set_mesh)};
  pixel_set_mesh_trampoline = reinterpret_cast<PixelSetMeshFunction>(pixel_set_mesh);
  render_base_pass_group_trampoline = reinterpret_cast<RenderBasePassGroupFunction>(render_base_pass_group);
  ocean_parameters_trampoline = ocean_parameters;
  matrix_inverse = EngineField<MatrixInverseFunction>(matrix_inverse_slot, 0u);
  modifies_mesh_position = reinterpret_cast<ModifiesMeshPositionFunction>(found_modifies_mesh_position);
  normalize_matrix_rows = reinterpret_cast<NormalizeMatrixRowsFunction>(found_normalize_matrix_rows);
  evaluate_expressions = reinterpret_cast<EvaluateExpressionsFunction>(found_evaluate_expressions);
  engine_free = reinterpret_cast<EngineFreeFunction>(found_engine_free);
  build_bounds_box = found_bounds_box;
  box_squared_distance = found_box_squared_distance;
  try {
    renodx::utils::detour::Install(std::array{
        renodx::utils::detour::Function(reinterpret_cast<void**>(&update_skinned_mesh_trampoline), &OnUpdateSkinnedMesh),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&set_skin_mesh_trampoline), &OnSetSkinMesh),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&update_primitive_transform_trampoline), &OnUpdatePrimitiveTransform),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&set_mesh_material_parameters_trampoline), &OnSetMeshMaterialParameters),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&set_local_mesh_trampoline), &OnSetLocalMesh),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&write_gel_palette_trampoline), &OnWriteGelPalette),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&write_apex_bones_trampoline), &OnWriteApexBones),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&lock_vertex_buffer_trampoline), &OnLockVertexBuffer),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&lock_index_buffer_trampoline), &OnLockIndexBuffer),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&unlock_vertex_buffer_trampoline), &OnUnlockVertexBuffer),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&unlock_index_buffer_trampoline), &OnUnlockIndexBuffer),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&update_morph_vertex_buffer_trampoline), &OnUpdateMorphVertexBuffer),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_indexed_primitive_up_trampoline), &OnDrawIndexedPrimitiveUp),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&set_view_parameters_trampoline), &OnSetViewParameters),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&render_mesh_emitter_trampoline), &OnRenderMeshEmitter),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&init_mesh_emitter_data_trampoline), &OnInitMeshEmitterData),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&update_mesh_pool_trampoline), &OnUpdateMeshPool),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&add_pool_slot_trampoline), &OnAddPoolSlot),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&pre_spawn_trampoline), &OnPreSpawn),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_mesh_pool_trampoline), &OnDestroyMeshPool),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_emitter_data_trampoline), &OnDestroyEmitterData),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_emitter_instance_trampoline), &OnDestroyEmitterInstance),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&release_material_proxy_cache_trampoline), &OnReleaseMaterialProxyCache),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&interactive_foliage_update_trampoline), &OnInteractiveFoliageUpdate),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&start_rendering_thread_trampoline), &OnStartRenderingThread),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[0]), &OnMaterialParameterCommand<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[1]), &OnMaterialParameterCommand<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[2]), &OnMaterialParameterCommand<2>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[3]), &OnMaterialParameterCommand<3>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[4]), &OnMaterialParameterCommand<4>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[5]), &OnMaterialParameterCommand<5>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[6]), &OnMaterialParameterCommand<6>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[7]), &OnMaterialParameterCommand<7>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[8]), &OnMaterialParameterCommand<8>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_parameter_command_trampolines[9]), &OnMaterialParameterCommand<9>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&set_parent_command_trampoline), &OnSetParentCommand),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[0], &OnMaterialResolutionWrite<0, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[1], &OnMaterialResolutionWrite<1>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[2], &OnMaterialResolutionWrite<2, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[3], &OnMaterialResolutionWrite<3, std::uint32_t, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[4], &OnMaterialResolutionWrite<4, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[5], &OnMaterialResolutionWrite<5>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[6], &OnMaterialResolutionWrite<6, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[7], &OnMaterialResolutionWrite<7>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[8], &OnMaterialResolutionWrite<8, std::uint32_t>),
        renodx::utils::detour::Function(&material_resolution_writer_trampolines[9], &OnMaterialResolutionWrite<9>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&get_sprite_dynamic_data_trampoline), &OnGetSpriteDynamicData),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&fill_sprite_vertices_trampoline), &OnFillSpriteVertices),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_primitive_body_trampoline), &OnRemovePrimitiveBody),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&add_primitive_body_trampoline), &OnAddPrimitiveBody),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&finish_destroy_object_trampoline), &OnFinishDestroyObject),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_view_state_trampoline), &OnDestroyViewState),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&replace_rope_render_data_trampolines[0]), &OnReplaceRopeRenderData<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&replace_rope_render_data_trampolines[1]), &OnReplaceRopeRenderData<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_rope_proxy_trampoline), &OnDestroyRopeProxy),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&delete_scene_trampoline), &OnDeleteScene),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&delete_mesh_object_trampoline), &OnDeleteMeshObject),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&release_render_resource_trampoline), &OnReleaseRenderResource),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&destroy_shader_map_trampoline), &OnDestroyShaderMap),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&translucency_draw_trampoline), &OnTranslucencyDraw),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rain_render_trampoline), &OnRainRender),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_draw_trampoline), &OnRopeDrawDynamicElements),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&leaf_tree_fill_trampoline), &OnLeafTreeFill),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&node_array_fill_trampoline), &OnNodeArrayFill),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&construct_rope_render_data_trampoline), &OnConstructRopeRenderData),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&check_end_attachment_trampolines[0]), &OnCheckEndAttachment<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&check_end_attachment_trampolines[1]), &OnCheckEndAttachment<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&refresh_render_points_trampoline), &OnRefreshRenderPoints),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&update_render_updater_trampoline), &OnUpdateRenderUpdater),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&create_rope_render_data_trampoline), &OnCreateRopeRenderData),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[0]), &OnCalculateRenderPoints<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[1]), &OnCalculateRenderPoints<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[2]), &OnCalculateRenderPoints<2>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&calculate_render_points_trampolines[3]), &OnCalculateRenderPoints<3>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&finalise_base_physics_trampoline), &OnFinaliseBasePhysics),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&add_end_connections_trampoline), &OnAddEndConnections),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&add_render_point_trampoline), &OnAddRenderPoint),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&insert_render_point_trampoline), &OnInsertRenderPoint),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&add_spooled_effect_trampoline), &OnAddSpooledEffect),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&spool_get_position_trampoline), &OnSpoolGetPosition),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_section_delete_trampolines[0]), &OnDeleteRopeSection<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_section_delete_trampolines[1]), &OnDeleteRopeSection<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_section_trampoline), &OnRemoveSection),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&unlink_chain_node_trampoline), &OnUnlinkChainNode),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_sphere_node_trampoline), &OnRemoveSphereNode),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&remove_capsule_trampoline), &OnRemoveCapsule),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&reverse_rope_tree_trampoline), &OnReverseRopeTree),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&join_rope_trampoline), &OnJoinRope),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&split_rope_trampoline), &OnSplitRope),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_add_transform_trampolines[0]), &OnRopeAddTransform<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&rope_add_transform_trampolines[1]), &OnRopeAddTransform<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_quad_trampoline), &OnDrawQuad),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&draw_primitive_up_trampoline), &OnDrawPrimitiveUp),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[0]), &OnMaterialSet<0>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[1]), &OnMaterialSet<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&material_set_trampolines[2]), &OnMaterialSet<2>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&tessellation_set_mesh_trampolines[0]), &OnTessellationSetMesh<1>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&tessellation_set_mesh_trampolines[1]), &OnTessellationSetMesh<2>),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&pixel_set_mesh_trampoline), &OnPixelSetMesh),
        renodx::utils::detour::Function(reinterpret_cast<void**>(&render_base_pass_group_trampoline), &OnRenderBasePassGroup),
        renodx::utils::detour::Function(&ocean_parameters_trampoline, &OceanParametersStub)});
  } catch (const std::exception& error) {
    update_skinned_mesh_trampoline = nullptr;
    set_skin_mesh_trampoline = nullptr;
    update_primitive_transform_trampoline = nullptr;
    set_mesh_material_parameters_trampoline = nullptr;
    set_local_mesh_trampoline = nullptr;
    write_gel_palette_trampoline = nullptr;
    write_apex_bones_trampoline = nullptr;
    lock_vertex_buffer_trampoline = nullptr;
    lock_index_buffer_trampoline = nullptr;
    unlock_vertex_buffer_trampoline = nullptr;
    unlock_index_buffer_trampoline = nullptr;
    update_morph_vertex_buffer_trampoline = nullptr;
    draw_indexed_primitive_up_trampoline = nullptr;
    set_view_parameters_trampoline = nullptr;
    render_mesh_emitter_trampoline = nullptr;
    init_mesh_emitter_data_trampoline = nullptr;
    update_mesh_pool_trampoline = nullptr;
    add_pool_slot_trampoline = nullptr;
    pre_spawn_trampoline = nullptr;
    destroy_mesh_pool_trampoline = nullptr;
    destroy_emitter_data_trampoline = nullptr;
    destroy_emitter_instance_trampoline = nullptr;
    release_material_proxy_cache_trampoline = nullptr;
    interactive_foliage_update_trampoline = nullptr;
    start_rendering_thread_trampoline = nullptr;
    material_parameter_command_trampolines = {};
    set_parent_command_trampoline = nullptr;
    material_resolution_writer_trampolines = {};
    constant_foliage_parameters = 0u;
    interactive_foliage_parameters = 0u;
    get_sprite_dynamic_data_trampoline = nullptr;
    fill_sprite_vertices_trampoline = nullptr;
    remove_primitive_body_trampoline = nullptr;
    add_primitive_body_trampoline = nullptr;
    finish_destroy_object_trampoline = nullptr;
    destroy_view_state_trampoline = nullptr;
    replace_rope_render_data_trampolines = {};
    destroy_rope_proxy_trampoline = nullptr;
    delete_scene_trampoline = nullptr;
    delete_mesh_object_trampoline = nullptr;
    release_render_resource_trampoline = nullptr;
    destroy_shader_map_trampoline = nullptr;
    translucency_draw_trampoline = nullptr;
    rain_render_trampoline = nullptr;
    rope_draw_trampoline = nullptr;
    leaf_tree_fill_trampoline = nullptr;
    node_array_fill_trampoline = nullptr;
    construct_rope_render_data_trampoline = nullptr;
    check_end_attachment_trampolines = {};
    refresh_render_points_trampoline = nullptr;
    update_render_updater_trampoline = nullptr;
    create_rope_render_data_trampoline = nullptr;
    calculate_render_points_trampolines = {};
    finalise_base_physics_trampoline = nullptr;
    add_end_connections_trampoline = nullptr;
    add_render_point_trampoline = nullptr;
    insert_render_point_trampoline = nullptr;
    add_spooled_effect_trampoline = nullptr;
    spool_get_position_trampoline = nullptr;
    rope_section_delete_trampolines = {};
    remove_section_trampoline = nullptr;
    unlink_chain_node_trampoline = nullptr;
    remove_sphere_node_trampoline = nullptr;
    remove_capsule_trampoline = nullptr;
    reverse_rope_tree_trampoline = nullptr;
    join_rope_trampoline = nullptr;
    split_rope_trampoline = nullptr;
    rope_add_transform_trampolines = {};
    slerp_quat = nullptr;
    quat_rotation_translation_matrix = nullptr;
    draw_quad_trampoline = nullptr;
    draw_primitive_up_trampoline = nullptr;
    material_set_trampolines = {};
    tessellation_set_mesh_trampolines = {};
    pixel_set_mesh_trampoline = nullptr;
    render_base_pass_group_trampoline = nullptr;
    ocean_parameters_trampoline = nullptr;
    matrix_inverse = nullptr;
    modifies_mesh_position = nullptr;
    normalize_matrix_rows = nullptr;
    evaluate_expressions = nullptr;
    engine_free = nullptr;
    build_bounds_box = nullptr;
    box_squared_distance = nullptr;
    TurnOffAntiAliasing(std::format("cannot hook the engine's mesh code ({}); no motion or mask for moving meshes", error.what()));
    return false;
  }
  reshade::log::message(reshade::log::level::info,
                        std::format("batmanac upscaling: engine mesh hooks at 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, "
                                    "0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X} and 0x{:08X}; skeletal mesh "
                                    "proxy vtable 0x{:08X}; APEX scene proxy vtable 0x{:08X}",
                                    reinterpret_cast<std::uintptr_t>(update_skinned_mesh), reinterpret_cast<std::uintptr_t>(set_skin_mesh),
                                    reinterpret_cast<std::uintptr_t>(update_primitive_transform), reinterpret_cast<std::uintptr_t>(set_mesh_material_parameters),
                                    reinterpret_cast<std::uintptr_t>(set_local_mesh), reinterpret_cast<std::uintptr_t>(write_gel_palette),
                                    reinterpret_cast<std::uintptr_t>(write_apex_bones), reinterpret_cast<std::uintptr_t>(lock_vertex_buffer),
                                    reinterpret_cast<std::uintptr_t>(lock_index_buffer), reinterpret_cast<std::uintptr_t>(unlock_vertex_buffer),
                                    reinterpret_cast<std::uintptr_t>(unlock_index_buffer), reinterpret_cast<std::uintptr_t>(update_morph_vertex_buffer),
                                    reinterpret_cast<std::uintptr_t>(draw_indexed_primitive_up), reinterpret_cast<std::uintptr_t>(set_view_parameters),
                                    reinterpret_cast<std::uintptr_t>(render_mesh_emitter), reinterpret_cast<std::uintptr_t>(init_mesh_emitter_data), reinterpret_cast<std::uintptr_t>(update_mesh_pool),
                                    reinterpret_cast<std::uintptr_t>(add_pool_slot), reinterpret_cast<std::uintptr_t>(pre_spawn),
                                    reinterpret_cast<std::uintptr_t>(destroy_mesh_pool), reinterpret_cast<std::uintptr_t>(destroy_emitter_data),
                                    reinterpret_cast<std::uintptr_t>(destroy_emitter_instance), reinterpret_cast<std::uintptr_t>(get_sprite_dynamic_data),
                                    reinterpret_cast<std::uintptr_t>(fill_sprite_vertices),
                                    reinterpret_cast<std::uintptr_t>(remove_primitive_body), reinterpret_cast<std::uintptr_t>(add_primitive_body),
                                    reinterpret_cast<std::uintptr_t>(finish_destroy_object), skeletal_mesh_proxy_vtable, apex_scene_proxy_vtable)
                            .c_str());
  // Its warnings are formatted without allocating: the mesh hooks are already in.
  std::array<char, 160> warning = {};
  if (const auto [set_instanced_mesh_parameters, match_count] = FindCode(SET_INSTANCED_MESH_PARAMETERS_PATTERN); match_count != 1u) {
    std::snprintf(warning.data(), warning.size(), "batmanac: particle instanced mesh Set pattern found %u times; pooled mesh particles take the mask", static_cast<unsigned int>(match_count));
    reshade::log::message(reshade::log::level::warning, warning.data());
  } else {
    set_instanced_mesh_parameters_trampoline = reinterpret_cast<SetInstancedMeshParametersFunction>(set_instanced_mesh_parameters);
    try {
      renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&set_instanced_mesh_parameters_trampoline), &OnSetInstancedMeshParameters)});
    } catch (const std::exception& error) {
      set_instanced_mesh_parameters_trampoline = nullptr;
      std::snprintf(warning.data(), warning.size(), "batmanac: cannot hook the particle instanced mesh Set (%s); pooled mesh particles take the mask", error.what());
      reshade::log::message(reshade::log::level::warning, warning.data());
    }
  }
  // CORTAO replaces the HBAO calls inside the base pass hook: without these it stays unavailable.
  const auto [hbao_compute, hbao_compute_count] = FindCode(HBAO_COMPUTE_PATTERN);
  const auto [hbao_apply, hbao_apply_count] = FindCode(HBAO_APPLY_PATTERN);
  const auto [veto, veto_count] = FindCode(AMBIENT_OCCLUSION_VETO_PATTERN);
  if (hbao_compute_count != 1u || hbao_apply_count != 1u || veto_count != 1u) {
    std::snprintf(warning.data(), warning.size(), "batmanac: HBAO compute, apply and ambient occlusion veto patterns found %u, %u and %u times; CORTAO unavailable",
                  static_cast<unsigned int>(hbao_compute_count), static_cast<unsigned int>(hbao_apply_count), static_cast<unsigned int>(veto_count));
    reshade::log::message(reshade::log::level::warning, warning.data());
  } else {
    hbao_compute_trampoline = reinterpret_cast<HbaoComputeFunction>(hbao_compute);
    hbao_apply_trampoline = reinterpret_cast<HbaoApplyFunction>(hbao_apply);
    try {
      renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&hbao_compute_trampoline), &OnHbaoCompute),
                                                renodx::utils::detour::Function(reinterpret_cast<void**>(&hbao_apply_trampoline), &OnHbaoApply)});
      ambient_occlusion_veto = reinterpret_cast<AmbientOcclusionVetoFunction>(veto);
      std::snprintf(warning.data(), warning.size(), "batmanac: HBAO compute and apply hooked at 0x%08X and 0x%08X, ambient occlusion veto at 0x%08X",
                    static_cast<unsigned int>(reinterpret_cast<std::uintptr_t>(hbao_compute)), static_cast<unsigned int>(reinterpret_cast<std::uintptr_t>(hbao_apply)),
                    static_cast<unsigned int>(reinterpret_cast<std::uintptr_t>(veto)));
      reshade::log::message(reshade::log::level::info, warning.data());
    } catch (const std::exception& error) {
      hbao_compute_trampoline = nullptr;
      hbao_apply_trampoline = nullptr;
      std::snprintf(warning.data(), warning.size(), "batmanac: cannot hook the HBAO compute and apply (%s); CORTAO unavailable", error.what());
      reshade::log::message(reshade::log::level::warning, warning.data());
    }
  }
  return true;
}

}  // namespace batmanac::upscaling
