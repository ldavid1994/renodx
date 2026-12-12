/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <dxgi.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../../../utils/hash.hpp"
#include "../../../utils/settings.hpp"
#include "../../../utils/state.hpp"
#include "../shared.h"
#include "./engine_offsets.hpp"
#include "./upscaling_dxbc.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_materials.hpp"
#include "./upscaling_samplers.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_ocean.hpp"
#include "./upscaling_motion.hpp"
#include "./upscaling_motion_blur.hpp"
#include "./upscaling_resolve.hpp"
#include "./upscaling_passes.hpp"
#include "./upscaling_hooks.hpp"

// Temporal anti-aliasing (NVIDIA DLAA or AMD FSR at native resolution) for a game without it. The player view's projection matrix is jittered where
// ULocalPlayer::CalcSceneView hands it to the FSceneView constructor: every matrix the renderer derives from it
// (view-projection, its inverse, screen to shadow) stays consistent. At the upscaler's entry (group 3's begin or the
// group-6 post-process call, as UpscalePlace sets out), compute passes write DLSS's inputs from the scene, which
// holds 1 - device depth in alpha, the 64-bit host runs the upscaler and its output replaces the scene.
namespace batmanac::upscaling {

static void OnDestroyPipeline(reshade::api::device* /*device*/, reshade::api::pipeline pipeline) {
  input_layout_elements.erase(pipeline.handle);
  instanced_translation_parameters.erase(static_cast<std::uintptr_t>(pipeline.handle));
}

// At the player's view state's first draw into the main depth before the upscaler pass, records its views: the per-view
// buffers the engine's view setup last wrote and that view's PreViewTranslation. Without the engine's view setup hook
// there are no view state records.
static void CaptureViewBuffer(ID3D11DeviceContext* context, std::uint32_t vertex_shader) {
  if (set_view_parameters_trampoline == nullptr) return;
  const std::uint64_t frame = resolve_state.player_render;
  const std::uint32_t view_slot = static_cast<std::uint32_t>(frame & 1u);
  const bool has_view = engine_view.frame == frame;
  const std::uintptr_t view_state = engine_view.view_state;
  bool wants_view = false;
  if (has_view && view_state != 0u && view_state == resolve_state.player_view_state) {
    const std::shared_lock lock(view_state_views.mutex);
    const auto recorded = view_state_views.views.find(view_state);
    wants_view = recorded == view_state_views.views.end() || recorded->second[view_slot].frame != frame;
  }
#ifndef NDEBUG
  // Every draw with an engine view is tallied against its view state's record.
  const bool tallies_view = has_view;
#else
  constexpr bool tallies_view = false;
#endif
  if (aa_enabled == 0.f || resolve_state.last_resolve_frame == frame || (!wants_view && !tallies_view)) return;
  ID3D11RenderTargetView* target_view = nullptr;
  ID3D11DepthStencilView* depth_view = nullptr;
  // The color target only for the tally.
  context->OMGetRenderTargets((tallies_view ? 1u : 0u), (tallies_view ? &target_view : nullptr), &depth_view);
  D3D11_TEXTURE2D_DESC depth_desc = {};
  D3D11_TEXTURE2D_DESC target_desc = {};
  for (ID3D11View* bound_view : std::initializer_list<ID3D11View*>{depth_view, target_view}) {
    if (bound_view == nullptr) continue;
    ID3D11Resource* bound_resource = nullptr;
    bound_view->GetResource(&bound_resource);
    static_cast<ID3D11Texture2D*>(bound_resource)->GetDesc(bound_view == depth_view ? &depth_desc : &target_desc);
    bound_resource->Release();
    bound_view->Release();
  }
  if (depth_view == nullptr || static_cast<float>(depth_desc.Width) != resolve_state.render_width || static_cast<float>(depth_desc.Height) != resolve_state.render_height
      || depth_desc.SampleDesc.Count != 1u) return;
  if (wants_view) {
    // Only the render thread adds records, and only the view state's end erases one: the record outlives the lock.
    FamilyView* recording = nullptr;
    {
      const std::unique_lock lock(view_state_views.mutex);
      recording = &view_state_views.views[view_state][view_slot];
    }
    if (UploadConstants(context, engine_view.view_rows, &recording->view, "cannot create a view buffer; moving objects keep the camera's motion")) {
      recording->frame = frame;
      recording->translation = engine_view.translation;
#ifndef NDEBUG
      recording->view_values.assign(engine_view.view_rows.begin(), engine_view.view_rows.end());
#endif
    }
    // HS b4 and DS b5 (PER_VIEW_STAGE_SLOTS).
    for (std::size_t copy = 0u; copy < PER_VIEW_STAGE_SLOTS.size(); ++copy) {
      const std::span<const float> rows = (copy == 0u ? std::span<const float>(engine_view.hull_rows) : std::span<const float>(engine_view.domain_rows));
      if (UploadConstants(context, rows, &recording->stage_views[copy], "cannot create a per-view buffer for rebuilds; tessellated draws without their own last frame keep their mask")) {
        recording->stage_frames[copy] = frame;
#ifndef NDEBUG
        recording->stage_values[copy].assign(rows.begin(), rows.end());
#endif
      }
    }
  }
#ifndef NDEBUG
  if (tallies_view) {
    ID3D11Buffer* view_buffer = nullptr;
    context->VSGetConstantBuffers(1u, 1u, &view_buffer);
    ResolveState::ViewFamilyTally& tally = resolve_state.view_families[view_state];
    const FamilyView* record = nullptr;
    {
      const std::shared_lock lock(view_state_views.mutex);
      if (const auto recorded = view_state_views.views.find(view_state); recorded != view_state_views.views.end()) {
        record = &recorded->second[view_slot];
      }
    }
    ++tally.draws;
    if (record != nullptr && record->frame == frame && !std::ranges::equal(record->view_values, engine_view.view_rows)) {
      ++tally.other_view_draws;
      tally.other_view_vertex_shader = vertex_shader;
      tally.other_view_setup = SetUpForDrawnMesh(next_scene_info.mesh);
      tally.other_view_rows = 0u;
      for (std::size_t row = 0u; row < engine_view.view_rows.size() / 4u; ++row) {
        const bool same_row = std::equal(engine_view.view_rows.begin() + row * 4u, engine_view.view_rows.begin() + row * 4u + 4u, record->view_values.begin() + row * 4u);
        tally.other_view_rows |= (same_row ? 0u : 1u << row);
      }
      tally.other_view_translation = engine_view.translation;
    }
    tally.setup_family_mismatches += (SetUpForDrawnMesh(next_scene_info.mesh)
                                              && EngineField<std::uintptr_t>(reinterpret_cast<const void*>(next_scene_info.view), VIEW_STATE_FIELD) != view_state
                                          ? 1u
                                          : 0u);
    if (tally.frame != frame) {
      tally.frame = frame;
      ++tally.frames;
      tally.first_frames += (resolve_state.view_family_frame != frame ? 1u : 0u);
      resolve_state.view_family_frame = frame;
      tally.vertex_shader = vertex_shader;
      tally.translation = engine_view.translation;
      tally.target = target_desc;
    }
    // The record against the engine's upload of the bound VS b1 this frame, at the draw that recorded it.
    if (wants_view && record != nullptr && record->frame == frame && view_buffer != nullptr) {
      if (const auto uploaded = resolve_state.uploaded_constants.find(reinterpret_cast<std::uintptr_t>(view_buffer)); uploaded != resolve_state.uploaded_constants.end()) {
        const auto& [handle, constants] = *uploaded;
        const std::size_t rows = std::min(constants.values.size(), record->view_values.size());
        tally.upload_checks += (constants.frame == frame ? 1u : 0u);
        tally.upload_floats = std::max(tally.upload_floats, constants.values.size());
        tally.upload_mismatches += (constants.frame == frame && !std::equal(record->view_values.begin(), record->view_values.begin() + rows, constants.values.begin()) ? 1u : 0u);
      }
    }
    if (view_buffer != nullptr) {
      view_buffer->Release();
    }
  }
#endif
}

// The CPU's whole uploads of constant buffers.
static bool OnUpdateBufferRegion(reshade::api::device* device, const void* data, reshade::api::resource dest, uint64_t dest_offset, uint64_t size) {
  // The scene render hook prunes these records; without it none are kept.
  if (device != game_device.load() || render_scene_trampoline == nullptr) return false;
  const reshade::api::resource_desc desc = device->get_resource_desc(dest);
  const reshade::api::resource_usage usage = desc.usage;
  // A whole-buffer update reports its size as UINT64_MAX: the buffer's own size bounds the copy.
  // Uploads into vertex and index buffers also come from the engine's other threads, which must not read the settings.
  if ((usage & reshade::api::resource_usage::constant_buffer) != 0 && aa_enabled != 0.f) {
    RunAtBoundary("out of memory at a constant buffer upload", [&]() {
      ForgetDestroyedBuffers();
      if (dest_offset == 0u && desc.buffer.size >= sizeof(float) * 16u && size >= sizeof(float) * 16u) {
        // D3D11 requires the source of an update.
        assert(data != nullptr);
        const auto* uploaded = static_cast<const float*>(data);
        auto& [values, frame] = resolve_state.uploaded_constants[dest.handle];
        values.assign(uploaded, uploaded + std::min(size, desc.buffer.size) / sizeof(float));
        frame = resolve_state.player_render;
      } else {
        // Another update leaves the buffer's last whole upload behind its contents.
        resolve_state.uploaded_constants.erase(dest.handle);
      }
    });
  }
  return false;
}

// The game can destroy resources on any thread: an engine-written buffer's record ends here, before a new buffer can take
// its address; the render thread, which alone touches the upload maps, forgets the rest at the scene render hook;
// without that hook none are queued.
static void OnDestroyResource(reshade::api::device* device, reshade::api::resource resource) {
  if (device != game_device.load()) return;
  const reshade::api::resource_usage usage = device->get_resource_desc(resource).usage;
  if ((usage & (reshade::api::resource_usage::vertex_buffer | reshade::api::resource_usage::index_buffer)) != 0) {
    engine_written.erase(static_cast<std::uintptr_t>(resource.handle));
  }
  if (render_scene_trampoline == nullptr
      || (usage & (reshade::api::resource_usage::constant_buffer | reshade::api::resource_usage::vertex_buffer | reshade::api::resource_usage::index_buffer)) == 0) return;
  RunAtBoundary("out of memory at a buffer's destruction", [&]() {
    const std::unique_lock lock(destroyed_buffers.mutex);
    destroyed_buffers.handles.push_back(resource.handle);
    destroyed_buffers.pending.store(true, std::memory_order_release);
  });
}

// Offers a game draw to held back, motion takeover, then pass detection. True when one recorded or issued it, so the game's
// is skipped; an effect-color redraw draws it again and lets it continue. A game's draw already issued stays skipped when
// the work after it runs out of memory.
[[nodiscard]] static bool DispatchDraw(reshade::api::command_list* cmd_list, const DrawArguments& draw) {
  game_draw_issued = false;
  bool handled = false;
  RunAtBoundary("out of memory at a draw", [&]() {
    if (cmd_list->get_device() != game_device.load()) return;
    // The draw after an Ocean SetParameters is that Ocean draw.
    const std::optional<OceanParametersCall> ocean_call = std::exchange(ocean_parameters_call, std::nullopt);
    // Without anti-aliasing and held-back draws no handler acts.
    if (aa_enabled == 0.f && particle_recorder.count == 0u) return;
    ForgetDestroyedBuffers();
    auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
    renodx::utils::state::CommandListStateCache state_cache;
    const std::uint32_t vertex_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::vertex_shader, &state_cache);
#ifndef NDEBUG
    if (render_bracket.render != SceneRender::NONE && mesh_bracket.mesh == 0u) {
      ++resolve_state.draw_bracket.unbracketed_draws[vertex_shader];
    }
#endif
    CaptureViewBuffer(context, vertex_shader);
#ifndef NDEBUG
    // Each player render's draws of a scene info, recorded into the material values or not, with why not.
    if (render_bracket.render == SceneRender::PLAYER && next_scene_info.scene_info != 0u) {
      const std::uint64_t frame = resolve_state.player_render;
      std::uint8_t reasons = 0u;
      reasons |= (mesh_bracket.material == 0u ? UNRECORDED_NO_MATERIAL : 0u);
      reasons |= (InReplayedPass() ? 0u : UNRECORDED_OTHER_PASS);
      reasons |= (IsPlayerViewDraw() ? 0u : UNRECORDED_NOT_PLAYER_VIEW);
      reasons |= (SetUpForDrawnMesh(next_scene_info.mesh) ? 0u : UNRECORDED_NO_SET_MESH);
      reasons |= (aa_resolving.load() ? 0u : UNRECORDED_NOT_RESOLVING);
      const auto pass_bit = static_cast<std::uint16_t>(1u << (mesh_bracket.pass.has_value() ? static_cast<std::size_t>(*mesh_bracket.pass) : 15u));
      SceneInfoDraws& draws = SceneInfoDrawsThisRender(next_scene_info.scene_info);
      const std::size_t slot = frame & 1u;
      if (reasons == 0u) {
        draws.recorded_passes[slot] |= pass_bit;
      } else {
        draws.unrecorded_passes[slot] |= pass_bit;
        draws.unrecorded_reasons[slot] |= reasons;
      }
    }
#endif
    // At a player-view draw of a tessellated or shader-animated mesh, whatever moves: the rows of the slots the engine sets,
    // from the engine RHI's CPU copies, per primitive section. A draw without its own last frame rebuilds last frame's constants
    // from the material Set's values instead.
    if (aa_resolving.load() && SetUpForDrawnMesh(next_scene_info.mesh) && InReplayedPass()) {
      const std::uint64_t frame = resolve_state.player_render;
      const auto view_slot = static_cast<std::uint32_t>(frame & 1u);
      const std::uint32_t hull_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::hull_shader, &state_cache);
      const std::uint32_t domain_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader, &state_cache);
      // The constant buffer slots each stage's shader declares, and the rows it declares in each.
      std::array<std::uint16_t, 3> declared_slots = {};
      std::array<std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS>, 3> declared_rows = {};
      {
        const std::shared_lock lock(motion_shaders.mutex);
        if (const auto shader = motion_shaders.vertex_shaders.find(vertex_shader); shader != motion_shaders.vertex_shaders.end()) {
          const auto& [hash, motion_shader] = *shader;
          declared_slots[0] = motion_shader.constant_slots;
          declared_rows[0] = motion_shader.constant_rows;
        }
        if (const auto shader = motion_shaders.hull_shaders.find(hull_shader); shader != motion_shaders.hull_shaders.end()) {
          const auto& [hash, motion_shader] = *shader;
          declared_slots[1] = motion_shader.constant_slots;
          declared_rows[1] = motion_shader.constant_rows;
        }
        if (const auto shader = motion_shaders.domain_shaders.find(domain_shader); shader != motion_shaders.domain_shaders.end()) {
          const auto& [hash, motion_shader] = *shader;
          declared_slots[2] = motion_shader.constant_slots;
          declared_rows[2] = motion_shader.constant_rows;
        }
      }
      const bool history_draw = hull_shader != 0u
                                || ShaderAnimatedDraw(mesh_bracket.material, next_scene_info.scene_info, (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.mesh : 0u),
                                                      mesh_bracket.static_element, mesh_bracket.pass, false);
      // The draws of a view family with the player's view this frame only.
      const bool player_view = IsPlayerViewDraw();
      // The material values each stage the draw runs read, from the stage's last Set, which is the draw's: a later Set of the
      // proxy for another draw does not replace what this one read.
      if (player_view && render_bracket.render == SceneRender::PLAYER && mesh_bracket.material != 0u) {
        std::vector<DrawnMaterialValues>& entries = resolve_state.drawn_material_values[next_scene_info.scene_info];
        const bool kept_proxy = KeptProxy(mesh_bracket.material);
        // Draws of a record's entry that read other values in one render leave no single value a later draw could take.
        auto record = [&](std::vector<DrawnMaterialValues>* records, std::size_t stage, const std::shared_ptr<const MaterialValues>& read_values) {
          auto entry = std::ranges::find_if(*records, [&](const DrawnMaterialValues& drawn) {
            return drawn.proxy == mesh_bracket.material && drawn.stage == stage && drawn.pass == mesh_bracket.pass;
          });
          if (entry == records->end()) {
            entry = records->insert(records->end(), DrawnMaterialValues{.proxy = mesh_bracket.material, .stage = stage, .pass = mesh_bracket.pass, .kept_proxy = kept_proxy});
          }
          const std::shared_ptr<const MaterialValues>& recorded = entry->values[view_slot];
          if (entry->frames[view_slot] != frame) {
            entry->ambiguous[view_slot] = false;
          } else if (recorded != read_values) {
            // The cache's bytes, compared as the draws read them.
            auto same_bytes = [](const std::vector<float>& first, const std::vector<float>& second) {
              return first.size() == second.size() && (first.empty() || std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0);
            };
            entry->ambiguous[view_slot] = entry->ambiguous[view_slot] || recorded == nullptr || read_values == nullptr || !same_bytes(recorded->scalars, read_values->scalars)
                                          || !same_bytes(recorded->vectors, read_values->vectors);
          }
          entry->frames[view_slot] = frame;
          entry->values[view_slot] = read_values;
        };
        // Only the stages the draw runs (the vertex stage, and the hull and domain stages when tessellated), each with the
        // stage's last Set before the draw: the Set on this thread just before it, none when that Set was another proxy's.
        // A later draw of the scene info that switches to tessellation finds no hull or domain entry and reads the proxy's
        // record.
        for (std::size_t stage = 0u; stage < material_set_calls.size(); ++stage) {
          if (stage != 0u && hull_shader == 0u) continue;
          const MaterialSetCall& set_call = material_set_calls[stage];
          const bool proxy_set = set_call.proxy == mesh_bracket.material && set_call.frame == frame;
          const std::shared_ptr<const MaterialValues> read_values = (proxy_set ? set_call.values : nullptr);
          record(&entries, stage, read_values);
          // A kept proxy's record takes the draw's stages from the proxy's own Set: the values the engine evaluated into
          // the proxy's cache, which every scene info's draw with the proxy reads.
          if (kept_proxy && proxy_set) {
            const std::unique_lock lock(proxy_material_records.mutex);
            record(&proxy_material_records.records[mesh_bracket.material], stage, read_values);
          }
        }
      }
#ifndef NDEBUG
      if (history_draw && !player_view) {
        const std::array<FamilyView, 2>* const views = DrawViewStateViews();
        const bool viewed_last_frame = views != nullptr && (*views)[1u - view_slot].frame + 1u == frame;
        ++resolve_state.history_skips[(viewed_last_frame ? 0u : 1u)];
        if (!viewed_last_frame && resolve_state.history_notes.size() - resolve_state.position_notes < 8u) {
          resolve_state.history_notes.push_back(std::format("in a view without the player's view state: VS 0x{:08X} view 0x{:08X} view state 0x{:08X}", vertex_shader,
                                                            next_scene_info.view, engine_view.view_state));
        }
      }
      resolve_state.other_translation_history_draws += (history_draw && player_view && !HasFamilyTranslation() ? 1u : 0u);
#endif
      if (history_draw && player_view) {
        const std::size_t stages = (hull_shader == 0u ? 1u : 3u);
        // Each stage's buffers from its first to its last declared slot.
        std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 3> constants = {};
        for (std::size_t stage = 0u; stage < stages; ++stage) {
          if (declared_slots[stage] == 0u) continue;
          const auto first = static_cast<UINT>(std::countr_zero(declared_slots[stage]));
          const auto count = static_cast<UINT>(std::bit_width(declared_slots[stage])) - first;
          ID3D11Buffer** const fetched = constants[stage].data() + first;
          if (stage == 0u) {
            context->VSGetConstantBuffers(first, count, fetched);
          } else if (stage == 1u) {
            context->HSGetConstantBuffers(first, count, fetched);
          } else {
            context->DSGetConstantBuffers(first, count, fetched);
          }
        }
        ID3D11Buffer* index_buffer = nullptr;
        DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
        UINT index_offset = 0u;
        if (draw.indexed) {
          context->IAGetIndexBuffer(&index_buffer, &index_format, &index_offset);
        }
        const std::uint64_t primitive_key = PrimitiveKey(next_scene_info.scene_info, vertex_shader, hull_shader, domain_shader, reinterpret_cast<std::uintptr_t>(index_buffer),
                                                         (index_buffer != nullptr ? index_offset : 0u), draw);
        std::uint64_t index_lifetime = 0u;
        if (index_buffer != nullptr) {
          index_lifetime = RecordDrawnBuffer(index_buffer);
          index_buffer->Release();
        }
        const auto [primitive_entry, primitive_added] = resolve_state.primitive_constants.try_emplace(primitive_key);
        auto& [recorded_key, primitive] = *primitive_entry;
        if (primitive_added) {
          // The key names the index buffer only for a draw from GPU buffers (MeshPlacement).
          primitive.listed_under = {{{.kind = KeyedObject::SCENE_INFO, .object = next_scene_info.scene_info},
                                     {.kind = KeyedObject::INDEX_BUFFER, .object = (cpu_data_draw.indices == nullptr ? reinterpret_cast<std::uintptr_t>(index_buffer) : 0u)}}};
          ListRecordKey(HashedRecord::PRIMITIVE_CONSTANTS, primitive_key, primitive.listed_under);
        }
        const bool first_primitive_draw = primitive.frames[view_slot] != frame || primitive.index_lifetimes[view_slot] != index_lifetime;
        if (first_primitive_draw) {
          primitive.rows[view_slot].clear();
          primitive.frames[view_slot] = frame;
          primitive.index_lifetimes[view_slot] = index_lifetime;
        }
        for (std::size_t stage = 0u; first_primitive_draw && stage < stages; ++stage) {
          for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
            if ((declared_slots[stage] & (1u << slot)) == 0u || !MaterialHistorySlot(stage, slot)) continue;
            const std::span<const float> bound_values = RhiConstants(stage, slot, constants[stage][slot]);
            const std::span<const float> values = bound_values.first(std::min<std::size_t>(bound_values.size(), declared_rows[stage][slot] * 4u));
            if (values.empty()) continue;
            primitive.rows[view_slot][static_cast<std::uint32_t>(stage * 16u + slot)].assign(values.begin(), values.end());
          }
        }
        for (auto& stage_constants : constants) {
          for (ID3D11Buffer* buffer : stage_constants) {
            if (buffer != nullptr) {
              buffer->Release();
            }
          }
        }
      }
    }
    const std::uint32_t pixel_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader, &state_cache);
    // Zero counts: an empty draw, or DrawAuto, whose vertex count is in the stream output. Neither is held back or issued
    // again.
    if (draw.count == 0u || draw.instance_count == 0u) return;

    // After this render's upscale attempt, failed or not: held-back draws would be replayed after the effects drawn since.
    const bool after_upscale_attempt = resolve_state.last_attempt_frame == resolve_state.player_render;
    const bool after_fog = render_bracket.after_fog_calls != 0u;
    // Only the player render draws the upscaled scene: scene captures render their own views into their own targets, and
    // the HUD and other draws are outside FSceneRenderer::Render.
    const bool scene_draw = render_bracket.render == SceneRender::PLAYER;
    // An Ocean draw of the player render draws its motion into the character targets at the draw, tested as the game draws
    // it (no depth write; nearer than or at the scene's depth, with the stencil test bound at the draw): the game's shader
    // position at this render and at last render's grid point of the same world point. Without last render's draw of it,
    // the mask.
    if (ocean_call.has_value() && ocean_call->frame == resolve_state.player_render && scene_draw && aa_resolving.load() && !after_upscale_attempt) {
      const std::uint64_t frame = resolve_state.player_render;
      std::array<ID3D11Buffer*, 2> ocean_buffers = {};
      context->VSGetConstantBuffers(0u, 2u, ocean_buffers.data());
      std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
      ID3D11DepthStencilView* depth_view = nullptr;
      context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &depth_view);
      [[maybe_unused]] const OceanMotion ocean_motion = [&]() {
        // The b0 rows the Waves and Skirt shaders read, as the engine's RHI held them at the draw.
        constexpr std::size_t OCEAN_CONSTANT_FLOATS = 29u * 4u;
        const std::span<const float> constants = RhiConstants(0u, 0u, ocean_buffers[0]);
        if (constants.size() < OCEAN_CONSTANT_FLOATS || ocean_buffers[1] == nullptr) return OceanMotion::NO_ENGINE_CONSTANTS;
        // The character targets of the main depth, made here when no other draw made them first. Remaking them for a new size
        // forgets every Ocean draw, so before this render's is kept.
        bool targets_ready = false;
        if (depth_view != nullptr) {
          ID3D11Resource* depth_resource = nullptr;
          depth_view->GetResource(&depth_resource);
          D3D11_TEXTURE2D_DESC depth_desc = {};
          static_cast<ID3D11Texture2D*>(depth_resource)->GetDesc(&depth_desc);
          depth_resource->Release();
          targets_ready = static_cast<float>(depth_desc.Width) == resolve_state.render_width && static_cast<float>(depth_desc.Height) == resolve_state.render_height
                          && depth_desc.SampleDesc.Count == 1u && EnsureCharacterTargets(context, depth_desc);
        }
        std::array<OceanDraw, 2>& draws = resolve_state.ocean_draws[(static_cast<std::uint64_t>(ocean_call->proxy) * 2u) + ocean_call->draw];
        OceanDraw& recording = draws[frame & 1u];
        recording.frame = UINT64_MAX;
        recording.constants.assign(constants.begin(), constants.begin() + OCEAN_CONSTANT_FLOATS);
        recording.frame = frame;
        recording.translation = ocean_call->translation;
        const OceanDraw* const previous = &draws[(frame - 1u) & 1u];
        if (!targets_ready) return OceanMotion::NO_TARGETS;
        ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, depth_view);
        if (read_only_depth_view == nullptr) return OceanMotion::NO_TARGETS;
        // The draw's view family's views of this render and last render, with the PreViewTranslations SetParameters took.
        std::array<FamilyView, 2>* const view_state_records = DrawViewStateViews();
        const FamilyView* const current_view = (view_state_records != nullptr && (*view_state_records)[frame & 1u].frame == frame ? &(*view_state_records)[frame & 1u] : nullptr);
        const FamilyView* const previous_view = (view_state_records != nullptr && (*view_state_records)[(frame - 1u) & 1u].frame + 1u == frame ? &(*view_state_records)[(frame - 1u) & 1u] : nullptr);
        // The motion's pixel shader reads the jitter buffer, which remaking the targets releases until the next frame's
        // jitter upload; the mask reads none.
        bool has_previous = resolve_state.jitter_buffer != nullptr && previous->frame + 1u == frame && current_view != nullptr && previous_view != nullptr && current_view->translation == ocean_call->translation
                            && previous_view->translation == previous->translation;
        // The map from this render's translated world to last render's grid: the change of PreViewTranslation, the rim
        // fade's slope, and the columns of the inverse of last render's LocalToWorld rows 0-2 (b0 rows 11-13), from the rows'
        // cross products.
        std::array<float, 12> grid = {};
        if (has_previous) {
          auto row = [&](std::size_t index) {
            return std::array<double, 3>{previous->constants[index * 4u], previous->constants[(index * 4u) + 1u], previous->constants[(index * 4u) + 2u]};
          };
          auto cross = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
            return std::array<double, 3>{(u[1] * v[2]) - (u[2] * v[1]), (u[2] * v[0]) - (u[0] * v[2]), (u[0] * v[1]) - (u[1] * v[0])};
          };
          const std::array<double, 3> first = row(11u);
          const std::array<double, 3> second = row(12u);
          const std::array<double, 3> third = row(13u);
          const std::array<double, 3> grid_x = cross(second, third);
          const std::array<double, 3> grid_y = cross(third, first);
          const double determinant = (first[0] * grid_x[0]) + (first[1] * grid_x[1]) + (first[2] * grid_x[2]);
          has_previous = std::isnormal(determinant);
          for (std::size_t axis = 0u; has_previous && axis < 3u; ++axis) {
            grid[axis] = previous->translation[axis] - ocean_call->translation[axis];
            grid[4u + axis] = static_cast<float>(grid_x[axis] / determinant);
            grid[8u + axis] = static_cast<float>(grid_y[axis] / determinant);
          }
          grid[3] = ocean_call->rim_scale;
        }

        ID3D11Device* device = nullptr;
        context->GetDevice(&device);
        ID3D11VertexShader*& ocean_motion_shader = resolve_state.ocean_motion_shaders[ocean_call->draw];
        if (ocean_motion_shader == nullptr) {
          const std::span<const std::uint8_t> code = (ocean_call->draw == 0u ? __upscaling_ocean_waves_motion : __upscaling_ocean_skirt_motion);
          if (const HRESULT result = device->CreateVertexShader(code.data(), code.size(), nullptr, &ocean_motion_shader); FAILED(result)) {
            WarnOnce("cannot create an Ocean motion vertex shader; the Ocean keeps the camera's motion", result);
          }
        }
        // The game's depth and stencil test at the draw, as the engine's Ocean draws set it: depth tested less or equal
        // without a write, and the bound stencil test (its stencil setup runs only for some Ocean proxies) with every
        // stencil operation keeping the value, which the read-only depth view requires.
        ID3D11DepthStencilState* game_depth_state = nullptr;
        UINT game_stencil_ref = 0u;
        context->OMGetDepthStencilState(&game_depth_state, &game_stencil_ref);
        D3D11_DEPTH_STENCIL_DESC ocean_depth_desc = {
            .DepthEnable = TRUE,
            .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO,
            .DepthFunc = D3D11_COMPARISON_LESS,
            .StencilEnable = FALSE,
            .StencilReadMask = D3D11_DEFAULT_STENCIL_READ_MASK,
            .StencilWriteMask = D3D11_DEFAULT_STENCIL_WRITE_MASK,
            .FrontFace = {.StencilFailOp = D3D11_STENCIL_OP_KEEP, .StencilDepthFailOp = D3D11_STENCIL_OP_KEEP, .StencilPassOp = D3D11_STENCIL_OP_KEEP, .StencilFunc = D3D11_COMPARISON_ALWAYS},
            .BackFace = {.StencilFailOp = D3D11_STENCIL_OP_KEEP, .StencilDepthFailOp = D3D11_STENCIL_OP_KEEP, .StencilPassOp = D3D11_STENCIL_OP_KEEP, .StencilFunc = D3D11_COMPARISON_ALWAYS},
        };
        if (game_depth_state != nullptr) {
          game_depth_state->GetDesc(&ocean_depth_desc);
        }
        ocean_depth_desc.DepthEnable = TRUE;
        ocean_depth_desc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        ocean_depth_desc.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        ocean_depth_desc.StencilWriteMask = 0x00u;
        for (D3D11_DEPTH_STENCILOP_DESC* face : {&ocean_depth_desc.FrontFace, &ocean_depth_desc.BackFace}) {
          face->StencilFailOp = D3D11_STENCIL_OP_KEEP;
          face->StencilDepthFailOp = D3D11_STENCIL_OP_KEEP;
          face->StencilPassOp = D3D11_STENCIL_OP_KEEP;
        }
        ID3D11DepthStencilState* ocean_depth_state = nullptr;
        if (const HRESULT result = device->CreateDepthStencilState(&ocean_depth_desc, &ocean_depth_state); FAILED(result)) {
          WarnOnce("cannot create the Ocean motion's depth state; the Ocean keeps the camera's motion", result);
        }
        device->Release();
        if (ocean_motion_shader == nullptr || ocean_depth_state == nullptr) {
          if (game_depth_state != nullptr) {
            game_depth_state->Release();
          }
          if (ocean_depth_state != nullptr) {
            ocean_depth_state->Release();
          }
          return OceanMotion::NO_RESOURCES;
        }
        if (has_previous) {
          has_previous = UploadConstants(context, previous->constants, &resolve_state.previous_ocean_constants, "cannot create the previous Ocean constants buffer; the Ocean draws its mask")
                         && UploadConstants(context, grid, &resolve_state.ocean_grid_constants, "cannot create the Ocean grid constants buffer; the Ocean draws its mask");
        }

        ID3D11VertexShader* saved_vertex_shader = nullptr;
        context->VSGetShader(&saved_vertex_shader, nullptr, nullptr);
        std::array<ID3D11Buffer*, 2> saved_vertex_constants = {};
        context->VSGetConstantBuffers(2u, 2u, saved_vertex_constants.data());
        ID3D11Buffer* saved_previous_view = nullptr;
        context->VSGetConstantBuffers(11u, 1u, &saved_previous_view);
        ID3D11PixelShader* saved_pixel_shader = nullptr;
        context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
        ID3D11Buffer* saved_pixel_jitter = nullptr;
        context->PSGetConstantBuffers(12u, 1u, &saved_pixel_jitter);
        ID3D11BlendState* saved_blend_state = nullptr;
        std::array<float, 4> saved_blend_factor = {};
        UINT saved_sample_mask = 0u;
        context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);

        // The mask reads only this render's position: last render's buffers are this render's.
        const std::array<ID3D11Buffer*, 2> previous_constants = {(has_previous ? resolve_state.previous_ocean_constants : ocean_buffers[0]),
                                                                 (has_previous ? resolve_state.ocean_grid_constants : ocean_buffers[0])};
        context->VSSetConstantBuffers(2u, 2u, previous_constants.data());
        ID3D11Buffer* const previous_view_buffer = (has_previous ? previous_view->view : ocean_buffers[1]);
        context->VSSetConstantBuffers(11u, 1u, &previous_view_buffer);
        context->VSSetShader(ocean_motion_shader, nullptr, 0u);
        context->PSSetShader((has_previous ? resolve_state.velocity_pixel_shader : resolve_state.batched_mask_shader), nullptr, 0u);
        context->PSSetConstantBuffers(12u, 1u, &resolve_state.jitter_buffer);
        const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
        context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), read_only_depth_view);
        context->OMSetDepthStencilState(ocean_depth_state, game_stencil_ref);
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        IssueDraw(context, draw);
        NoteCheckedDepthView(depth_view);

        context->VSSetShader(saved_vertex_shader, nullptr, 0u);
        context->VSSetConstantBuffers(2u, 2u, saved_vertex_constants.data());
        context->VSSetConstantBuffers(11u, 1u, &saved_previous_view);
        context->PSSetShader(saved_pixel_shader, nullptr, 0u);
        context->PSSetConstantBuffers(12u, 1u, &saved_pixel_jitter);
        context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), depth_view);
        context->OMSetDepthStencilState(game_depth_state, game_stencil_ref);
        context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
        for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_vertex_shader, saved_vertex_constants[0], saved_vertex_constants[1], saved_previous_view, saved_pixel_shader,
                                                                saved_pixel_jitter, game_depth_state, ocean_depth_state, saved_blend_state}) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
        return (has_previous ? OceanMotion::DRAWN : OceanMotion::MASKED);
      }();
#ifndef NDEBUG
      ++resolve_state.ocean_motions[ocean_call->draw][static_cast<std::size_t>(ocean_motion)];
#endif
      for (IUnknown* held : std::initializer_list<IUnknown*>{ocean_buffers[0], ocean_buffers[1], depth_view}) {
        if (held != nullptr) {
          held->Release();
        }
      }
      for (ID3D11RenderTargetView* render_target : saved_render_targets) {
        if (render_target != nullptr) {
          render_target->Release();
        }
      }
#ifndef NDEBUG
      if (ocean_motion == OceanMotion::DRAWN || ocean_motion == OceanMotion::MASKED) {
        ++resolve_state.draw_bracket.character_draws[vertex_shader];
      }
#endif
    }
    // A draw of a replayed pass in the player render notes the version of each engine-written buffer it reads, before the
    // particle replay or the after-fog skip can take it, and takes each one's write state.
    DrawnStreams drawn_streams;
    if (scene_draw && aa_resolving.load() && mesh_bracket.mesh != 0u && InReplayedPass()) {
      ID3D11InputLayout* input_layout = nullptr;
      context->IAGetInputLayout(&input_layout);
      drawn_streams.known_layout = ReadVertexSlotsOf(input_layout, &drawn_streams.read_streams);
      drawn_streams.input_layout = reinterpret_cast<std::uintptr_t>(input_layout);
      if (input_layout != nullptr) {
        input_layout->Release();
      }
      const std::uint64_t frame = resolve_state.player_render;
      [[maybe_unused]] bool unwritten_ring = false;
      // A draw through an input layout not known may not read the buffer: it takes the buffer's state and notes only that
      // this render bound it at a binding that may be read. A buffer without a record is an RHI ring buffer: written.
      auto note_drawn = [&](ID3D11Buffer* buffer, bool notes, std::uint32_t offset, std::uint32_t stride, StreamWrite* stream_write) {
        auto note = [&](EngineWrittenBuffer* record) {
          const DrawnVersion& previous = record->drawn[(frame - 1u) & 1u];
          if (previous.frame + 1u == frame) {
            stream_write->previous_drawn = previous;
          }
          stream_write->written = WrittenSinceDrawn(*record, frame);
          stream_write->lifetime = record->lifetime;
          stream_write->version = record->version;
          stream_write->writer = record->writer;
          stream_write->morph_inputs = record->morph_inputs;
          DrawnVersion& drawn = record->drawn[frame & 1u];
          // A draw that may read the buffer at any binding leaves no binding of this render unique.
          if (!notes) {
            UnknownLayoutBinds& unknown_layout = record->unknown_layout_binds[frame & 1u];
            if (unknown_layout.frame != frame) {
              unknown_layout = {.frame = frame, .version = record->version};
            } else if (unknown_layout.version != record->version) {
              unknown_layout.mixed = true;
            }
            drawn.several_bindings = drawn.several_bindings || drawn.frame == frame;
            return;
          }
          if (drawn.frame == frame && drawn.version != record->version) {
            drawn = {.frame = frame, .version = record->version, .mixed = true};
          } else if (drawn.frame != frame) {
            drawn = {.frame = frame,
                     .version = record->version,
                     .bytes = record->bytes,
                     .morph_inputs = record->morph_inputs,
                     .binding = {offset, stride},
                     .several_bindings = record->unknown_layout_binds[frame & 1u].frame == frame};
          } else if (drawn.binding != std::pair{offset, stride}) {
            drawn.several_bindings = true;
          }
        };
        const auto key = reinterpret_cast<std::uintptr_t>(buffer);
        if (engine_written.modify_if(key, [&](auto& entry) { note(&entry.second); })) return;
        if (RecordDrawnBuffer(buffer) == 0u) {
          stream_write->written = true;
          unwritten_ring = true;
          return;
        }
        engine_written.modify_if(key, [&](auto& entry) { note(&entry.second); });
      };
      std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> bound_streams = {};
      std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> bound_strides = {};
      std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> bound_offsets = {};
      context->IAGetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, bound_streams.data(), bound_strides.data(), bound_offsets.data());
      for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
        ID3D11Buffer* const buffer = bound_streams[slot];
        if (buffer == nullptr) continue;
        if (drawn_streams.read_streams.test(slot)) {
          note_drawn(buffer, drawn_streams.known_layout, bound_offsets[slot], bound_strides[slot], &drawn_streams.stream_writes[slot]);
        }
        buffer->Release();
      }
      if (draw.indexed) {
        ID3D11Buffer* index_buffer = nullptr;
        DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
        UINT index_offset = 0u;
        context->IAGetIndexBuffer(&index_buffer, &index_format, &index_offset);
        if (index_buffer != nullptr) {
          note_drawn(index_buffer, true, index_offset, 0u, &drawn_streams.index_write);
          index_buffer->Release();
        }
      }
#ifndef NDEBUG
      const bool sprite_factory = std::ranges::find(PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS, mesh_bracket.vertex_factory_type) != PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS.end();
      if (unwritten_ring && cpu_data_draw.indices == nullptr && !sprite_factory) {
        ++resolve_state.dynamic_streams_without_writes[vertex_shader];
      }
#endif
    }
#ifndef NDEBUG
    if (scene_draw) {
      ResolveState::DrawBracketTally& tally = resolve_state.draw_bracket;
      if (after_fog) {
        ++tally.after_fog_draws[static_cast<std::size_t>(render_bracket.after_fog_bracket)];
      }
      const bool after_fog_draw = resolve_state.fog_draw_render == resolve_state.player_render;
      if (after_fog || after_fog_draw) {
        ++tally.after_fog_against_fog_draw[(after_fog && after_fog_draw ? 0u : (after_fog ? 1u : 2u))];
      }
      if (constexpr std::uint32_t FOG_VS = 0x355E3384u; vertex_shader == FOG_VS) {
        resolve_state.fog_draw_render = resolve_state.player_render;
      }
    }
#endif
    // Held back only while the previous frame resolved, so this frame's upscaler entry is expected to replay them.
    if (after_upscale_attempt || !scene_draw) {
      CountSkip(Skip::PARTICLE_AFTER_RESOLVE, 0u);
#ifndef NDEBUG
      resolve_state.draw_bracket.museum_glass[8] += (translucency_bracket.museum_glass ? 1u : 0u);
#endif
    } else if (aa_enabled == 0.f || resolve_state.last_resolve_frame == UINT64_MAX || resolve_state.last_resolve_frame + 1u != resolve_state.player_render) {
      CountSkip(Skip::PARTICLE_NO_RESOLVE, 0u);
#ifndef NDEBUG
      resolve_state.draw_bracket.museum_glass[8] += (translucency_bracket.museum_glass ? 1u : 0u);
#endif
    } else {
      const bool in_later_group = after_fog
                                  && (render_bracket.after_fog_bracket == AfterFogBracket::GROUP_BEGIN || render_bracket.after_fog_bracket == AfterFogBracket::RENDER_DPG_END);
      // Whether the pixel uniform expressions of the draw's material read the engine's time: the trees of its shader
      // map's pixel vectors and scalars ([FMaterial + 0x5C] + 0xE0, then + 0xEC).
      bool time_driven = false;
      // Held from the material lookup through the walk; with a material writer in flight the stage is not walked.
      std::shared_lock writers_lock(material_writers.mutex, std::defer_lock);
      const bool walks_pixel_stage = in_later_group && SetUpForDrawnMesh(next_scene_info.mesh);
      if (walks_pixel_stage) {
        writers_lock.lock();
      }
      if (walks_pixel_stage && material_writers.in_flight == 0u) {
        const auto* proxy = reinterpret_cast<const void*>(mesh_bracket.material);
        const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
        const auto* expressions = static_cast<const std::byte*>(EngineField<const void*>(get_material(proxy), MATERIAL_SHADER_MAP_FIELD)) + SHADER_MAP_PIXEL_EXPRESSIONS_FIELD;
        // Reused from draw to draw on the render thread.
        static std::vector<const void*> pending(0u);
        const auto [reads_time, reads_flip_book] = ExpressionsReadEngineTime(expressions, &pending);
        time_driven = reads_time || reads_flip_book;
      }
      if (writers_lock.owns_lock()) {
        writers_lock.unlock();
      }
#ifndef NDEBUG
      if (in_later_group) {
        ++resolve_state.draw_bracket.later_group_time_walks[(SetUpForDrawnMesh(next_scene_info.mesh) ? (time_driven ? 2u : 1u) : 0u)];
      }
#endif
      handled = RecordParticleDraw(context, draw, vertex_shader, pixel_shader, EffectDrawOf(), in_later_group, time_driven);
      if (handled) return;
    }
    // Translucent draws (after the fog, or after the upscaler where the fog is missing) carry no motion of their own, and
    // without a resolve at the previous player render no motion is read.
    if (aa_enabled == 0.f || after_fog || after_upscale_attempt || !scene_draw || !aa_resolving.load()) {
      CountSkip(Skip::AFTER_UPSCALER, 0u);
    } else {
      handled = MarkCharacter(cmd_list, draw, vertex_shader, drawn_streams);
    }
  });
  return handled || game_draw_issued;
}

static bool OnDraw(reshade::api::command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance) {
  return DispatchDraw(cmd_list, {.indexed = false, .count = vertex_count, .instance_count = instance_count, .first = first_vertex, .first_instance = first_instance});
}

static bool OnDrawIndexed(reshade::api::command_list* cmd_list, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  return DispatchDraw(cmd_list, {.indexed = true, .count = index_count, .instance_count = instance_count, .first = first_index, .base_vertex = vertex_offset, .first_instance = first_instance});
}

static void OnInitPipeline(
    reshade::api::device* device,
    reshade::api::pipeline_layout layout,
    uint32_t subobject_count,
    const reshade::api::pipeline_subobject* subobjects,
    reshade::api::pipeline pipeline) {
  if (device != game_device.load()) return;
  RunAtBoundary("out of memory at pipeline creation", [&]() {
    for (std::uint32_t i = 0u; i < subobject_count; ++i) {
      if (subobjects[i].type != reshade::api::pipeline_subobject_type::input_layout) continue;
      const std::span elements(static_cast<const reshade::api::input_element*>(subobjects[i].data), subobjects[i].count);
      // The elements, then their copies for last frame's streams, in the same order per slot so that appended offsets match.
      std::vector<D3D11_INPUT_ELEMENT_DESC> descs(2u * elements.size());
      {
        // The game names few semantics: once all are known, a shared lock finds them without allocating.
        auto names_of = [](std::string_view name) -> std::pair<const char*, const char*> {
          {
            const std::shared_lock lock(semantic_names.mutex);
            if (const auto found = semantic_names.previous_names.find(name); found != semantic_names.previous_names.end()) {
              const auto& [game_name, previous_name] = *found;
              return {game_name.c_str(), previous_name.c_str()};
            }
          }
          const std::unique_lock lock(semantic_names.mutex);
          const auto& [game_name, previous_name] = *semantic_names.previous_names.try_emplace(std::string(name), std::string("PREV_").append(name)).first;
          return {game_name.c_str(), previous_name.c_str()};
        };
        for (std::size_t e = 0u; e < elements.size(); ++e) {
          const reshade::api::input_element& element = elements[e];
          const bool per_instance = element.instance_step_rate != 0u;
          const auto [game_name, previous_name] = names_of(element.semantic);
          descs[e] = {
              .SemanticName = game_name,
              .SemanticIndex = element.semantic_index,
              .Format = static_cast<DXGI_FORMAT>(element.format),
              .InputSlot = element.buffer_binding,
              .AlignedByteOffset = element.offset,
              .InputSlotClass = (per_instance ? D3D11_INPUT_PER_INSTANCE_DATA : D3D11_INPUT_PER_VERTEX_DATA),
              .InstanceDataStepRate = element.instance_step_rate,
          };
          descs[elements.size() + e] = descs[e];
          descs[elements.size() + e].SemanticName = previous_name;
          descs[elements.size() + e].InputSlot += PREVIOUS_VERTEX_BUFFER_SLOT;
        }
      }
      input_layout_elements.insert_or_assign(pipeline.handle, std::move(descs));
      // ReShade adds the shader the layout was made for, as the source of its input signature. That shader was looked at
      // when the game created it, and the game builds layouts every frame.
      return;
    }
    for (uint32_t i = 0u; i < subobject_count; ++i) {
      const reshade::api::pipeline_subobject_type type = subobjects[i].type;
      if ((type != reshade::api::pipeline_subobject_type::vertex_shader && type != reshade::api::pipeline_subobject_type::hull_shader
           && type != reshade::api::pipeline_subobject_type::domain_shader && type != reshade::api::pipeline_subobject_type::geometry_shader
           && type != reshade::api::pipeline_subobject_type::pixel_shader)
          || subobjects[i].count == 0u) continue;
      const auto* shader = static_cast<const reshade::api::shader_desc*>(subobjects[i].data);
      if (shader->code == nullptr) continue;
      const std::span<const std::uint32_t> tokens(static_cast<const std::uint32_t*>(shader->code), shader->code_size / sizeof(std::uint32_t));
      const std::span<const std::uint32_t> program = dxbc::FindProgram(tokens);
      // Our velocity copies, created through the device, come back here: their signatures name last frame's registers.
      auto names_previous = [](std::span<const std::uint32_t> chunk) {
        if (chunk.size() < 4u) return false;
        const auto* data_bytes = reinterpret_cast<const char*>(chunk.data() + 2);
        for (std::uint32_t e = 0u; e < chunk[2]; ++e) {
          if (std::string_view(data_bytes + chunk[4u + e * 6u]).starts_with(VELOCITY_SEMANTIC_PREFIX)) return true;
        }
        return false;
      };
      if (program.size() < 4u || names_previous(dxbc::FindChunk(tokens, dxbc::ISGN_FOURCC)) || names_previous(dxbc::FindChunk(tokens, dxbc::OSGN_FOURCC))) continue;
      const auto* code = static_cast<const std::uint8_t*>(shader->code);
      const std::uint32_t hash = renodx::utils::hash::ComputeCRC32(code, shader->code_size);

      // The constant buffer slots it declares and their rows (dcl_constantbuffer cbN[M]).
      std::uint16_t constant_slots = 0u;
      std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
      for (std::size_t t = 0u; t + 3u < tokens.size(); ++t) {
        if ((tokens[t] & 0xFFFFF7FFu) == 0x04000059u && tokens[t + 1u] == 0x00208E46u && tokens[t + 2u] < VERTEX_CONSTANT_SLOTS) {
          constant_slots = static_cast<std::uint16_t>(constant_slots | (1u << tokens[t + 2u]));
          constant_rows[tokens[t + 2u]] = static_cast<std::uint16_t>(std::min<std::uint32_t>(tokens[t + 3u], UINT16_MAX));
        }
      }
      if (type == reshade::api::pipeline_subobject_type::pixel_shader) {
        const std::unique_lock lock(motion_shaders.mutex);
        motion_shaders.pixel_constant_slots.try_emplace(hash, constant_slots);
      } else if (type == reshade::api::pipeline_subobject_type::vertex_shader) {
        // dcl_constantbuffer cb7[N], immediateIndexed, N >= 4: a static mesh's local-to-world rows and more.
        constexpr std::array<std::uint32_t, 3> OBJECT_TRANSFORM_DECLARATION = {0x04000059u, 0x00208E46u, 7u};
        bool reads_object_transform = false;
        for (std::size_t t = 0u; t + OBJECT_TRANSFORM_DECLARATION.size() < tokens.size(); ++t) {
          reads_object_transform = reads_object_transform
                                   || (std::equal(OBJECT_TRANSFORM_DECLARATION.begin(), OBJECT_TRANSFORM_DECLARATION.end(), tokens.begin() + t)
                                       && tokens[t + OBJECT_TRANSFORM_DECLARATION.size()] >= 4u);
        }
        // The register of its SV_Position output, for the mask drawn at its draws; none in a shader that hands its outputs
        // to tessellation.
        const std::span<const std::uint32_t> outputs = dxbc::FindChunk(tokens, dxbc::OSGN_FOURCC);
        std::uint32_t position_register = UINT32_MAX;
        for (std::uint32_t e = 0u; outputs.size() >= 4u && e < outputs[2]; ++e) {
          if (outputs[4u + e * 6u + 2u] == dxbc::POSITION_VALUE) {
            position_register = outputs[4u + e * 6u + 4u];
          }
        }
        const std::unique_lock lock(motion_shaders.mutex);
        motion_shaders.vertex_shaders.try_emplace(hash, MotionVertexShader{.code = {code, code + shader->code_size}, .position_register = position_register, .reads_object_transform = reads_object_transform, .constant_slots = constant_slots, .constant_rows = constant_rows});
      } else if (type == reshade::api::pipeline_subobject_type::geometry_shader) {
        // The register of its SV_Position output, which then reaches the pixel shader; a shader model 5 geometry shader's
        // output signature also names each element's stream (OSG5: seven tokens per element, the stream first).
        const std::span<const std::uint32_t> outputs = dxbc::FindChunk(tokens, dxbc::OSGN_FOURCC);
        const std::span<const std::uint32_t> stream_outputs = dxbc::FindChunk(tokens, dxbc::OSG5_FOURCC);
        const bool streams = outputs.empty();
        const std::span<const std::uint32_t> signature = (streams ? stream_outputs : outputs);
        const std::size_t element_tokens = (streams ? 7u : 6u);
        const std::size_t first_value = (streams ? 1u : 0u);
        for (std::uint32_t e = 0u; signature.size() >= 4u && e < signature[2]; ++e) {
          const std::uint32_t* element = signature.data() + 4u + e * element_tokens + first_value;
          if (element[2] == dxbc::POSITION_VALUE) {
            const std::unique_lock lock(motion_shaders.mutex);
            motion_shaders.geometry_position_registers.try_emplace(hash, element[4]);
          }
        }
      } else if (type == reshade::api::pipeline_subobject_type::hull_shader) {
        const std::unique_lock lock(motion_shaders.mutex);
        motion_shaders.hull_shaders.try_emplace(hash, MotionHullShader{.code = {code, code + shader->code_size}, .constant_slots = constant_slots, .constant_rows = constant_rows});
      } else {
        std::uint32_t position_register = UINT32_MAX;
        const std::span<const std::uint32_t> outputs = dxbc::FindChunk(tokens, dxbc::OSGN_FOURCC);
        for (std::uint32_t e = 0u; outputs.size() >= 4u && e < outputs[2] && 4u + e * 6u + 4u < outputs.size(); ++e) {
          if (outputs[4u + e * 6u + 2u] == dxbc::POSITION_VALUE) {
            position_register = outputs[4u + e * 6u + 4u];
          }
        }
        const std::unique_lock lock(motion_shaders.mutex);
        motion_shaders.domain_shaders.try_emplace(
            hash, MotionDomainShader{.code = {code, code + shader->code_size}, .position_register = position_register, .constant_slots = constant_slots, .constant_rows = constant_rows});
      }
    }
  });
}

static void OnInitDevice(reshade::api::device* device) {
  // The engine's device: the D3D11 device its RHI holds at +0x44, which at init_device is still the native one.
  const auto* exe_image = reinterpret_cast<const std::byte*>(GetModuleHandleW(nullptr));
  const auto rhi = EngineField<std::uintptr_t>(exe_image + GLOBAL_RHI_OFFSET, 0u);
  const std::uintptr_t engine_device = (rhi != 0u ? EngineField<std::uintptr_t>(reinterpret_cast<const void*>(rhi), RHI_D3D11_DEVICE_FIELD) : 0u);
  if (engine_device != device->get_native()) {
    // Formatted on the stack, as the out-of-memory boundary comes later.
    std::array<char, 256> line = {};
    std::snprintf(line.data(), line.size(), "batmanac upscaling: device 0x%08llX is not the engine's (its RHI 0x%08llX holds 0x%08llX); not tracked",
                  static_cast<unsigned long long>(device->get_native()), static_cast<unsigned long long>(rhi), static_cast<unsigned long long>(engine_device));
    reshade::log::message(reshade::log::level::info, line.data());
    return;
  }
  game_device.store(device);
  resolve_state.shader_state_rhi = reinterpret_cast<void*>(rhi);

  // The game's GPU, where the host makes its devices, and whether DLSS can run there (an NVIDIA GPU and nvngx_dlss.dll
  // next to the host): read now, so the menu offers only what can run.
  IDXGIDevice* dxgi_device = nullptr;
  IDXGIAdapter* adapter = nullptr;
  DXGI_ADAPTER_DESC adapter_desc = {};
  HRESULT adapter_result = reinterpret_cast<ID3D11Device*>(device->get_native())->QueryInterface(IID_PPV_ARGS(&dxgi_device));
  if (SUCCEEDED(adapter_result)) {
    adapter_result = dxgi_device->GetAdapter(&adapter);
  }
  if (SUCCEEDED(adapter_result)) {
    adapter_result = adapter->GetDesc(&adapter_desc);
  }
  for (IUnknown* object : std::initializer_list<IUnknown*>{adapter, dxgi_device}) {
    if (object != nullptr) {
      object->Release();
    }
  }
  if (FAILED(adapter_result)) {
    WarnOnce("cannot read the GPU adapter", adapter_result);
    std::array<char, 128> reason = {};
    std::snprintf(reason.data(), reason.size(), "cannot read the GPU adapter (0x%08X); the host finds the game's GPU by it", static_cast<unsigned int>(adapter_result));
    TurnOffAntiAliasing(reason.data());
    UninstallEngineHooks();
    return;
  }
  host_link.adapter_luid = adapter_desc.AdapterLuid;
  HMODULE addon_module = nullptr;
  GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     reinterpret_cast<LPCWSTR>(&OnInitDevice), &addon_module);
  std::array<wchar_t, MAX_PATH> addon_path = {};
  GetModuleFileNameW(addon_module, addon_path.data(), static_cast<DWORD>(addon_path.size()));
  // A failure text that cannot be allocated must still reach the uninstall of the hooks installed so far.
  bool hooks_installed = false;
  RunAtBoundary("out of memory while setting up the host and installing the engine hooks", [&]() {
    const std::filesystem::path addon_folder = std::filesystem::path(addon_path.data()).parent_path();
    host_link.host_path = (addon_folder / HOST_EXECUTABLE).wstring();
    constexpr UINT NVIDIA_VENDOR_ID = 0x10DEu;
    std::error_code exists_error;
    if (adapter_desc.VendorId != NVIDIA_VENDOR_ID) {
      dlss_available = false;
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac upscaling: the GPU (vendor 0x{:04X}) is not an NVIDIA GPU; FSR replaces DLAA", adapter_desc.VendorId).c_str());
    } else if (!std::filesystem::exists(addon_folder / L"nvngx_dlss.dll", exists_error)) {
      dlss_available = false;
      reshade::log::message(reshade::log::level::info, "batmanac upscaling: nvngx_dlss.dll is not next to the add-on; FSR replaces DLAA");
    }
    hooks_installed = InstallEngineHooks(device);
  });
  if (!hooks_installed) {
    UninstallEngineHooks();
  }
}

static void OnInitCommandQueue(reshade::api::command_queue* queue) {
  if (queue->get_device() != game_device.load() || (queue->get_type() & reshade::api::command_queue_type::graphics) == 0) return;
  game_queue.store(queue);
}

static void OnDestroyCommandQueue(reshade::api::command_queue* queue) {
  if (queue != game_queue.load()) return;
  game_queue.store(nullptr);
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (device != game_device.load()) return;
  // First, so that no engine detour on the game's threads fills the state this teardown clears.
  UninstallEngineHooks();
  // The held states and kept declarations hold D3D11 objects of this device: the states first, as each was built from a
  // kept declaration. Released outside the lock, as the state destructors release D3D11 objects.
  RunAtBoundary("out of memory releasing the held bound shader states and kept vertex declarations", [&]() {
    std::unordered_map<std::uintptr_t, std::vector<std::uintptr_t>> held_states;
    std::vector<std::uintptr_t> ended_states;
    std::unordered_set<std::uintptr_t> kept_declarations;
    void* rhi = nullptr;
    RhiReferenceFunction release_state = nullptr;
    RhiReferenceFunction release_declaration = nullptr;
    {
      const std::unique_lock lock(shared_shader_states.mutex);
      held_states.swap(shared_shader_states.held_states_by_vertex_shader);
      ended_states.swap(shared_shader_states.ended_states);
      kept_declarations.swap(shared_shader_states.kept_declarations);
      shared_shader_states.declarations.clear();
      rhi = std::exchange(shared_shader_states.rhi, nullptr);
      release_state = shared_shader_states.release_state;
      release_declaration = shared_shader_states.release_declaration;
#ifndef NDEBUG
      shared_shader_states.kept_contents.clear();
#endif
    }
    std::size_t released_states = ended_states.size();
    for (const auto& [vertex_shader, states] : held_states) {
      for (const std::uintptr_t state : states) {
        release_state(rhi, state);
      }
      released_states += states.size();
    }
    for (const std::uintptr_t state : ended_states) {
      release_state(rhi, state);
    }
    for (const std::uintptr_t declaration : kept_declarations) {
      release_declaration(rhi, declaration);
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: released {} held bound shader states and {} kept vertex declarations before the device's end", released_states,
                                      kept_declarations.size())
                              .c_str());
  });
  DestroyOutputs(device);
  if (resolve_state.prepare_pipeline.handle != 0u) {
    device->destroy_pipeline(resolve_state.prepare_pipeline);
  }
  for (const reshade::api::pipeline pipeline : {motion_blur.tile_max_pipeline, motion_blur.neighbor_max_pipeline, motion_blur.gather_pipeline}) {
    if (pipeline.handle != 0u) {
      device->destroy_pipeline(pipeline);
    }
  }
  // Also ends a creation failure's hold: the next device tries again.
  motion_blur = {};
  DestroyAmbientOcclusion();
  ambient_occlusion = {};
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&resolve_state.composite_vertex_shader);
  release(&resolve_state.composite_pixel_shader);
  release(&resolve_state.glass_depth_blend_state);
  for (ID3D11PixelShader*& glass_shader : resolve_state.glass_depth_shaders) {
    release(&glass_shader);
  }
  resolve_state.glass_depth_failures.reset();
  for (ID3D11Buffer*& buffer : resolve_state.composite_snapshot_alpha) {
    release(&buffer);
  }
  for (ID3D11DepthStencilView*& view : resolve_state.group_one_depth_views) {
    release(&view);
  }
  release(&resolve_state.group_one_depth);
  release(&resolve_state.group_one_scene_srv);
  release(&resolve_state.group_one_scene);
  resolve_state.group_one_copy_render = UINT64_MAX;
  release(&resolve_state.group_three_depth_srv);
  release(&resolve_state.group_three_depth);
  resolve_state.group_three_depth_render = UINT64_MAX;
  if (resolve_state.layout.handle != 0u) {
    device->destroy_pipeline_layout(resolve_state.layout);
  }
  ReleaseCharacterTargets();
  ClearRecordedDraws(true);
  jitter_index.store(0u);
  scene_view_jitters.clear();
  view_info_jitters.clear();
  engine_written.clear();
  instanced_translation_parameters.clear();
  removed_component_transforms.clear();
  input_layout_elements.clear();
  ReleaseTwinBindings();
  {
    std::unordered_map<std::uint64_t, ID3D11SamplerState*> twins;
    {
      const std::unique_lock lock(biased_samplers.mutex);
      twins.swap(biased_samplers.twins);
    }
    for (const auto& [game_sampler, twin_sampler] : twins) {
      twin_sampler->Release();
    }
  }
  {
    decltype(view_state_views.views) views;
    {
      const std::unique_lock lock(view_state_views.mutex);
      views.swap(view_state_views.views);
    }
    for (auto& [view_state, state_views] : views) {
      ReleaseViewStateViews(&state_views);
    }
  }
  {
    const std::unique_lock lock(destroyed_buffers.mutex);
    destroyed_buffers.handles.clear();
    destroyed_buffers.pending.store(false, std::memory_order_relaxed);
  }
#ifndef NDEBUG
  {
    const std::unique_lock lock(apex_off_thread_writes.mutex);
    apex_off_thread_writes.writes.clear();
    apex_off_thread_writes.window_writes = 0u;
  }
#endif
  resolve_state.player_views.clear();
  resolve_state.render_width = 0.f;
  resolve_state.render_height = 0.f;
  for (auto& [draw_key, captured] : resolve_state.captured_constants) {
    ReleaseCapturedConstants(&captured);
  }
  for (const auto& [layout_key, layout] : resolve_state.velocity_input_layouts) {
    if (layout != nullptr) {
      layout->Release();
    }
  }
  for (const auto& [pipeline_key, pipeline] : resolve_state.velocity_pipelines) {
    for (IUnknown* created : std::initializer_list<IUnknown*>{pipeline.vertex_shader, pipeline.hull_shader, pipeline.domain_shader}) {
      if (created != nullptr) {
        created->Release();
      }
    }
  }
  {
    const std::unique_lock lock(motion_shaders.mutex);
    for (auto& [hash, shader] : motion_shaders.vertex_shaders) {
      if (shader.stream_out_shader != nullptr) {
        shader.stream_out_shader->Release();
      }
    }
    motion_shaders.vertex_shaders.clear();
    motion_shaders.hull_shaders.clear();
    motion_shaders.domain_shaders.clear();
    motion_shaders.pixel_constant_slots.clear();
    motion_shaders.geometry_position_registers.clear();
  }
  RunAtBoundary("out of memory while resetting the upscaling state", [&]() { resolve_state = {}; });
  {
    const std::unique_lock lock(shared_player_render.mutex);
    shared_player_render.value = 0u;
  }
  {
    // The player render count starts again: a stamp or an end of the old count would read as one of a later render.
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.resolution_stamps.clear();
  }
  {
    const std::unique_lock lock(mesh_particles.mutex);
    mesh_particles.ended_pools.clear();
    mesh_particles.ended_instances.clear();
  }
  {
    const std::unique_lock lock(ended_objects.mutex);
    ended_objects.materials.clear();
    ended_objects.material_proxies.clear();
    ended_objects.mesh_objects.clear();
    ended_objects.render_resources.clear();
  }
  aa_resolving.store(false);
  dlss_available = true;
  // The last answer is read before the host is ended, which happens whatever the read returns.
  RunAtBoundary("out of memory while ending the host", [&]() { [[maybe_unused]] const bool answered = ReadHostAnswer(1000u); });
  constexpr DWORD TEARDOWN_WAIT_MILLISECONDS = 5000u;
  // The host is ended in any case: after a failure it may still wait for requests from this live process, and a healthy
  // one holds the names a new device's host would use. Its last signal runs first.
  if (const HRESULT signal_result = WaitForFenceValue(host_link.done_value, 5000u); FAILED(signal_result)) {
    WarnOnce("the host's last fence signal was not confirmed; the host is ended anyway", signal_result);
  }
  if (host_link.host_process != nullptr) {
    // An exited host refuses to be ended: only a host still running after the wait is a failure.
    const bool ended = TerminateProcess(host_link.host_process, 1u) != FALSE;
    const DWORD end_error = GetLastError();
    const DWORD exited = WaitForSingleObject(host_link.host_process, TEARDOWN_WAIT_MILLISECONDS);
    if (exited == WAIT_FAILED) {
      WarnOnce("the wait for the ended host failed", HRESULT_FROM_WIN32(GetLastError()));
    } else if (exited != WAIT_OBJECT_0) {
      if (ended) {
        WarnOnce("the host did not exit within 5 s of being ended", HRESULT_FROM_WIN32(WAIT_TIMEOUT));
      } else {
        WarnOnce("cannot end the host", HRESULT_FROM_WIN32(end_error));
      }
    }
  }
  ReleaseSharedTextures();
  if (host_link.block != nullptr) {
    UnmapViewOfFile(host_link.block);
  }
  for (HANDLE handle : {host_link.mapping, host_link.request_event, host_link.done_event, host_link.host_process}) {
    if (handle != nullptr) {
      CloseHandle(handle);
    }
  }
  const bool failed = host_link.failed;
  host_link = {};
  // A failure only held the binding off: once it is cleared, the setting's current value (a preset or Reset All may have
  // changed it) applies again on the next device.
  if (failed && renodx::utils::settings::settings != nullptr) {
    if (auto* setting = renodx::utils::settings::FindSetting(AA_SETTING_KEY); setting != nullptr) {
      setting->Write();
    }
  }
  {
    const std::unique_lock lock(upscaler_status.mutex);
    upscaler_status.text.clear();
  }

  // Cleared after the last boundary above, so no marker of this device reaches the next one's first present.
  out_of_memory_operation.store(nullptr);
  // Released last, so no device starts on this teardown's half-cleared state; one created before this point is left
  // alone, like any device created while the game's device exists.
  game_device.store(nullptr);
}

static void OnPresent(
    reshade::api::command_queue* queue,
    reshade::api::swapchain* swapchain,
    const reshade::api::rect* source_rect,
    const reshade::api::rect* dest_rect,
    uint32_t dirty_rect_count,
    const reshade::api::rect* dirty_rects) {
  if (swapchain->get_device() != game_device.load()) return;
  if (const char* const operation = out_of_memory_operation.exchange(nullptr); operation != nullptr) {
    TurnOffAntiAliasing(operation);
  }
  const reshade::api::resource_desc back_buffer_desc = swapchain->get_device()->get_resource_desc(swapchain->get_current_back_buffer());
#ifndef NDEBUG
  ++resolve_state.draw_bracket.presents;
  // A debug view replaces the finished frame, after the game's post passes and the HUD, at the first Present after a
  // player render that resolved; the count rises when that render returns. The swap chain proxy registers its present
  // event first, so the back buffer already holds its HDR10 output.
  const bool first_present_after_render = (resolve_state.presented_render != resolve_state.player_render);
  resolve_state.presented_render = resolve_state.player_render;
  if (shader_injection->custom_dlaa_debug_view != 0.f && shader_injection->custom_dlaa_debug_view != CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION
      && first_present_after_render && resolve_state.last_resolve_frame != UINT64_MAX
      && resolve_state.last_resolve_frame + 1u == resolve_state.player_render) {
    const ComputeTarget& debug_output = resolve_state.outputs[1];
    if (back_buffer_desc.texture.format == reshade::api::format::r10g10b10a2_unorm) {
      const reshade::api::subresource_box region = {
          .right = std::min(back_buffer_desc.texture.width, resolve_state.width),
          .bottom = std::min(back_buffer_desc.texture.height, resolve_state.height),
          .back = 1u};
      queue->get_immediate_command_list()->copy_texture_region(debug_output.resource, 0u, &region, swapchain->get_current_back_buffer(), 0u, nullptr);
    } else if (!resolve_state.debug_view_format_logged) {
      resolve_state.debug_view_format_logged = true;
      RunAtBoundary("out of memory at a present", [&]() {
        reshade::log::message(reshade::log::level::error,
                              std::format("batmanac upscaling: debug view not shown: the back buffer format is {}, not R10G10B10A2_UNORM",
                                          static_cast<std::uint32_t>(back_buffer_desc.texture.format))
                                  .c_str());
      });
    }
  }
#endif

  resolve_state.render_width = static_cast<float>(back_buffer_desc.texture.width);
  resolve_state.render_height = static_cast<float>(back_buffer_desc.texture.height);
}

static void Use(DWORD fdw_reason, ShaderInjectData* injection) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      shader_injection = injection;
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::init_command_queue>(OnInitCommandQueue);
      reshade::register_event<reshade::addon_event::destroy_command_queue>(OnDestroyCommandQueue);
      reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::register_event<reshade::addon_event::init_sampler>(OnInitSampler);
      reshade::register_event<reshade::addon_event::destroy_sampler>(OnDestroySampler);
      reshade::register_event<reshade::addon_event::push_descriptors>(OnPushDescriptors);
      reshade::register_event<reshade::addon_event::draw>(OnDraw);
      reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::register_event<reshade::addon_event::present>(OnPresent);
      reshade::register_event<reshade::addon_event::update_buffer_region>(OnUpdateBufferRegion);
      reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      reshade::unregister_event<reshade::addon_event::update_buffer_region>(OnUpdateBufferRegion);
      reshade::unregister_event<reshade::addon_event::present>(OnPresent);
      reshade::unregister_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::unregister_event<reshade::addon_event::draw>(OnDraw);
      reshade::unregister_event<reshade::addon_event::push_descriptors>(OnPushDescriptors);
      reshade::unregister_event<reshade::addon_event::destroy_sampler>(OnDestroySampler);
      reshade::unregister_event<reshade::addon_event::init_sampler>(OnInitSampler);
      reshade::unregister_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::unregister_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::unregister_event<reshade::addon_event::destroy_command_queue>(OnDestroyCommandQueue);
      reshade::unregister_event<reshade::addon_event::init_command_queue>(OnInitCommandQueue);
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace batmanac::upscaling
