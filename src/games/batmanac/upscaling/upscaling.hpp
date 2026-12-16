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
#include "./motion_blur/upscaling_motion_blur.hpp"
#include "./upscaling_resolve.hpp"
#include "./upscaling_passes.hpp"
#include "./upscaling_hooks.hpp"

// Temporal anti-aliasing (NVIDIA DLAA or AMD FSR at native resolution) for a game without it.
// The player view's projection matrix is jittered where ULocalPlayer::CalcSceneView passes it to the FSceneView
// constructor. Every matrix the renderer derives from it (view-projection, its inverse, screen to shadow) therefore
// stays consistent.
// When the upscaler runs (group 3 begin or the group-6 post-process call, see UpscalePlace), compute passes write the
// upscaler's inputs from the scene, whose alpha holds 1 - device depth. The 64-bit host runs the upscaler, and its
// output replaces the scene.
namespace batmanac::upscaling {

static void OnDestroyPipeline(reshade::api::device* /*device*/, reshade::api::pipeline pipeline) {
  if (input_layout_elements.erase(pipeline.handle) != 0u) {
    input_layout_changes.Count(pipeline.handle);
  }
  instanced_translation_parameters.erase(static_cast<std::uintptr_t>(pipeline.handle));
}

// Records the player view state's views at its first draw into the main depth before the upscaler pass: the per-view
// buffers that the engine view setup last wrote, and that view's PreViewTranslation. Without the view setup hook there
// are no view state records.
__declspec(noinline) static void CaptureViewBuffer(ID3D11DeviceContext* context) {
  if (set_view_parameters_trampoline == nullptr) return;
  const std::uint64_t frame = resolve_state.player_render;
  const std::uint32_t view_slot = static_cast<std::uint32_t>(frame & 1u);
  const bool has_view = engine_view.frame == frame;
  const std::uintptr_t view_state = engine_view.view_state;
  bool wants_view = false;
  if (has_view && view_state != 0u && view_state == resolve_state.player_view_state) {
    const std::array<FamilyView, 2>* const recorded = DrawViewStateViews();
    wants_view = recorded == nullptr || (*recorded)[view_slot].frame != frame;
  }
  if (aa_enabled == 0.f || resolve_state.last_resolve_frame == frame || !wants_view) return;
  ID3D11DepthStencilView* depth_view = nullptr;
  context->OMGetRenderTargets(0u, nullptr, &depth_view);
  if (depth_view == nullptr) return;
  ID3D11Resource* depth_resource = nullptr;
  depth_view->GetResource(&depth_resource);
  D3D11_TEXTURE2D_DESC depth_desc = {};
  static_cast<ID3D11Texture2D*>(depth_resource)->GetDesc(&depth_desc);
  depth_resource->Release();
  depth_view->Release();
  if (static_cast<float>(depth_desc.Width) != resolve_state.render_width || static_cast<float>(depth_desc.Height) != resolve_state.render_height
      || depth_desc.SampleDesc.Count != 1u) return;
  // Only the render thread adds records, and only the destruction of the view state erases one, so the record stays
  // valid after the lock is released.
  FamilyView* recording = nullptr;
  {
    const std::unique_lock lock(view_state_views.mutex);
    ++view_state_views.generation;
    recording = &view_state_views.views[view_state][view_slot];
  }
  if (UploadConstants(context, engine_view.view_rows, &recording->view, "cannot create a view buffer; moving objects keep the camera's motion")) {
    recording->frame = frame;
    recording->translation = engine_view.translation;
  }
  // HS b4 and DS b5 (PER_VIEW_STAGE_SLOTS).
  for (std::size_t copy = 0u; copy < PER_VIEW_STAGE_SLOTS.size(); ++copy) {
    const std::span<const float> rows = (copy == 0u ? std::span<const float>(engine_view.hull_rows) : std::span<const float>(engine_view.domain_rows));
    if (UploadConstants(context, rows, &recording->stage_views[copy], "cannot create a per-view buffer for rebuilds; tessellated draws without their own last frame keep their mask")) {
      recording->stage_frames[copy] = frame;
    }
  }
}

// Caches full constant buffer uploads by the CPU.
static bool OnUpdateBufferRegion(reshade::api::device* device, const void* data, reshade::api::resource dest, uint64_t dest_offset, uint64_t size) {
  // The scene render hook prunes these records, so record nothing without it.
  if (device != game_device.load() || render_scene_trampoline == nullptr) return false;
  const reshade::api::resource_desc desc = device->get_resource_desc(dest);
  const reshade::api::resource_usage usage = desc.usage;
  // A whole-buffer update reports its size as UINT64_MAX, so limit the copy to the buffer's size. Uploads into vertex
  // and index buffers also come from other engine threads, which must not read the settings.
  if ((usage & reshade::api::resource_usage::constant_buffer) != 0 && aa_enabled != 0.f) {
    RunAtBoundary("out of memory at a constant buffer upload", [&]() {
      ForgetDestroyedBuffers();
      if (dest_offset == 0u && desc.buffer.size >= sizeof(float) * 16u && size >= sizeof(float) * 16u) {
        // D3D11 requires a source pointer for an update.
        assert(data != nullptr);
        const auto* uploaded = static_cast<const float*>(data);
        auto& [values, frame] = resolve_state.uploaded_constants[dest.handle];
        values.assign(uploaded, uploaded + std::min(size, desc.buffer.size) / sizeof(float));
        frame = resolve_state.player_render;
      } else {
        // Any other update makes the buffer's last full upload stale.
        resolve_state.uploaded_constants.erase(dest.handle);
      }
    });
  }
  return false;
}

// The game can destroy resources on any thread. Erase an engine-written buffer's record here, before a new buffer can
// reuse its address.
// Only the render thread accesses the upload maps, so it erases the rest at the scene render hook. Without that hook,
// nothing is queued.
static void OnDestroyResource(reshade::api::device* device, reshade::api::resource resource) {
  if (device != game_device.load()) return;
  const reshade::api::resource_usage usage = device->get_resource_desc(resource).usage;
  if ((usage & (reshade::api::resource_usage::vertex_buffer | reshade::api::resource_usage::index_buffer)) != 0) {
    engine_written.erase(static_cast<std::uintptr_t>(resource.handle));
    // Count it without a record too, because the render thread also remembers buffers that have none.
    engine_written_changes.Count(resource.handle);
  }
  if (render_scene_trampoline == nullptr
      || (usage & (reshade::api::resource_usage::constant_buffer | reshade::api::resource_usage::vertex_buffer | reshade::api::resource_usage::index_buffer)) == 0) return;
  RunAtBoundary("out of memory at a buffer's destruction", [&]() {
    const std::unique_lock lock(destroyed_buffers.mutex);
    destroyed_buffers.handles.push_back(resource.handle);
    destroyed_buffers.pending.store(true, std::memory_order_release);
  });
}

// Cache the material values that each stage of the draw reads. They come from the stage's last Set, which belongs
// to this draw. A later Set of the proxy for another draw does not change what this one read.
__declspec(noinline) static void RecordDrawnMaterialValues(bool tessellated) {
  const std::uint64_t frame = resolve_state.player_render;
  const auto view_slot = static_cast<std::uint32_t>(frame & 1u);
  std::vector<DrawnMaterialValues>& entries = resolve_state.drawn_material_values[next_scene_info.scene_info];
  const bool kept_proxy = KeptProxy(mesh_bracket.material);
  // When draws of one record's entry read different values in one render, no single value applies to a later
  // draw.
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
      // Compare the cache's raw bytes, as the draws read them.
      auto same_bytes = [](const std::vector<float>& first, const std::vector<float>& second) {
        return first.size() == second.size() && (first.empty() || std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0);
      };
      entry->ambiguous[view_slot] = entry->ambiguous[view_slot] || recorded == nullptr || read_values == nullptr || !same_bytes(recorded->scalars, read_values->scalars)
                                    || !same_bytes(recorded->vectors, read_values->vectors);
    }
    entry->frames[view_slot] = frame;
    // Skip the reference counts when the entry already holds these values.
    if (recorded != read_values) {
      entry->values[view_slot] = read_values;
    }
  };
  // Visit only the stages that the draw runs: vertex, plus hull and domain when tessellated. Use the stage's last
  // Set on this thread before the draw, or none when that Set was for another proxy.
  // A later draw of the scene info that switches to tessellation finds no hull or domain entry and reads the
  // proxy's record instead.
  const std::shared_ptr<const MaterialValues> no_values;
  for (std::size_t stage = 0u; stage < material_set_calls.size(); ++stage) {
    if (stage != 0u && !tessellated) continue;
    const MaterialSetCall& set_call = material_set_calls[stage];
    const bool proxy_set = set_call.proxy == mesh_bracket.material && set_call.frame == frame;
    const std::shared_ptr<const MaterialValues>& read_values = (proxy_set ? set_call.values : no_values);
    record(&entries, stage, read_values);
    // A long-lived proxy's record takes the stages of the draw from the Set of that proxy. Those are the values
    // that the engine evaluated into the proxy's cache, and draws of every scene info with the proxy read them.
    if (kept_proxy && proxy_set) {
      const std::unique_lock lock(proxy_material_records.mutex);
      record(&proxy_material_records.records[mesh_bracket.material], stage, read_values);
    }
  }
}

// Caches the rows of the engine-set constant buffer slots that a tessellated or shader-animated draw reads, per primitive
// section, from the engine RHI's CPU copies. index_buffer is the draw's bound index buffer, or null.
__declspec(noinline) static void RecordPrimitiveConstants(ID3D11DeviceContext* context, const DrawArguments& draw, std::uint32_t vertex_shader, std::uint32_t hull_shader,
                                                          std::uint32_t domain_shader, ID3D11Buffer* index_buffer, std::uint32_t index_offset) {
  const std::uint64_t frame = resolve_state.player_render;
  const auto view_slot = static_cast<std::uint32_t>(frame & 1u);
  // Constant buffer slots that each stage's shader declares, and the number of rows in each.
  std::array<std::uint16_t, 3> declared_slots = {};
  std::array<std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS>, 3> declared_rows = {};
  if (const MotionVertexShader* const shader =
          resolve_state.vertex_shader_lookups.Find(vertex_shader, &motion_shaders.vertex_shaders, &motion_shaders.mutex, motion_shaders.inserts);
      shader != nullptr) {
    declared_slots[0] = shader->constant_slots;
    declared_rows[0] = shader->constant_rows;
  }
  if (const MotionHullShader* const shader =
          resolve_state.hull_shader_lookups.Find(hull_shader, &motion_shaders.hull_shaders, &motion_shaders.mutex, motion_shaders.inserts);
      shader != nullptr) {
    declared_slots[1] = shader->constant_slots;
    declared_rows[1] = shader->constant_rows;
  }
  if (const MotionDomainShader* const shader =
          resolve_state.domain_shader_lookups.Find(domain_shader, &motion_shaders.domain_shaders, &motion_shaders.mutex, motion_shaders.inserts);
      shader != nullptr) {
    declared_slots[2] = shader->constant_slots;
    declared_rows[2] = shader->constant_rows;
  }
  const std::size_t stages = (hull_shader == 0u ? 1u : 3u);
  // Get each stage's buffers from its first to its last declared slot.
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
  const std::uint64_t primitive_key = PrimitiveKey(next_scene_info.scene_info, vertex_shader, hull_shader, domain_shader, reinterpret_cast<std::uintptr_t>(index_buffer),
                                                   index_offset, draw);
  std::uint64_t index_lifetime = 0u;
  if (index_buffer != nullptr) {
    const DrawnBuffer* const drawn_indices = RecordDrawnBuffer(&resolve_state.drawn_buffers, index_buffer);
    index_lifetime = (drawn_indices != nullptr ? drawn_indices->lifetime : 0u);
  }
  const auto [primitive_entry, primitive_added] = resolve_state.primitive_constants.try_emplace(primitive_key);
  auto& [recorded_key, primitive] = *primitive_entry;
  if (primitive_added) {
    // The key contains the index buffer only for a draw from GPU buffers (MeshPlacement).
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

// Draws an Ocean draw's motion into the character targets, with the same tests as the stock draw: LESS_EQUAL against
// scene depth without a depth write, plus the bound stencil test.
// The motion goes from the same world point's grid point in last render to the stock shader position in this one.
// If the Ocean draw did not exist last render, write the mask instead.
__declspec(noinline) static void DrawOceanMotion(ID3D11DeviceContext* context, const DrawArguments& draw, const OceanParametersCall& ocean_call) {
  const std::uint64_t frame = resolve_state.player_render;
  std::array<ID3D11Buffer*, 2> ocean_buffers = {};
  context->VSGetConstantBuffers(0u, 2u, ocean_buffers.data());
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* depth_view = nullptr;
  context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &depth_view);
  [&]() {
    // The b0 rows read by the Waves and Skirt shaders, as the engine RHI held them at the draw.
    constexpr std::size_t OCEAN_CONSTANT_FLOATS = 29u * 4u;
    const std::span<const float> constants = RhiConstants(0u, 0u, ocean_buffers[0]);
    if (constants.size() < OCEAN_CONSTANT_FLOATS || ocean_buffers[1] == nullptr) return;
    // The character targets of the main depth, created here when no other draw created them first. Recreating them
    // for a new size erases every Ocean draw record, so do it before recording this render's draw.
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
    std::array<OceanDraw, 2>& draws = resolve_state.ocean_draws[(static_cast<std::uint64_t>(ocean_call.proxy) * 2u) + ocean_call.draw];
    OceanDraw& recording = draws[frame & 1u];
    recording.frame = UINT64_MAX;
    recording.constants.assign(constants.begin(), constants.begin() + OCEAN_CONSTANT_FLOATS);
    recording.frame = frame;
    recording.translation = ocean_call.translation;
    const OceanDraw* const previous = &draws[(frame - 1u) & 1u];
    if (!targets_ready) return;
    ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, depth_view);
    if (read_only_depth_view == nullptr) return;
    // Views of the draw's view family in this render and last render, with the PreViewTranslations passed to
    // SetParameters.
    std::array<FamilyView, 2>* const view_state_records = DrawViewStateViews();
    const FamilyView* const current_view = (view_state_records != nullptr && (*view_state_records)[frame & 1u].frame == frame ? &(*view_state_records)[frame & 1u] : nullptr);
    const FamilyView* const previous_view = (view_state_records != nullptr && (*view_state_records)[(frame - 1u) & 1u].frame + 1u == frame ? &(*view_state_records)[(frame - 1u) & 1u] : nullptr);
    // The motion's pixel shader reads the jitter buffer. Recreating the targets releases it until the next frame's
    // jitter upload. The mask does not read it.
    bool has_previous = resolve_state.jitter_buffer != nullptr && previous->frame + 1u == frame && current_view != nullptr && previous_view != nullptr && current_view->translation == ocean_call.translation
                        && previous_view->translation == previous->translation;
    // Build the map from this render's translated world to last render's grid. It holds the change of
    // PreViewTranslation, the rim fade's slope, and the columns of the inverse of last render's LocalToWorld rows
    // 0-2 (b0 rows 11-13), computed from the rows' cross products.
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
        grid[axis] = previous->translation[axis] - ocean_call.translation[axis];
        grid[4u + axis] = static_cast<float>(grid_x[axis] / determinant);
        grid[8u + axis] = static_cast<float>(grid_y[axis] / determinant);
      }
      grid[3] = ocean_call.rim_scale;
    }

    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    ID3D11VertexShader*& ocean_motion_shader = resolve_state.ocean_motion_shaders[ocean_call.draw];
    if (ocean_motion_shader == nullptr) {
      const std::span<const std::uint8_t> code = (ocean_call.draw == 0u ? __upscaling_ocean_waves_motion : __upscaling_ocean_skirt_motion);
      if (const HRESULT result = device->CreateVertexShader(code.data(), code.size(), nullptr, &ocean_motion_shader); FAILED(result)) {
        WarnOnce("cannot create an Ocean motion vertex shader; the Ocean keeps the camera's motion", result);
      }
    }
    // Reproduce the depth and stencil test of the stock Ocean draws: LESS_EQUAL depth without a write, and the
    // bound stencil test (the engine sets up stencil only for some Ocean proxies). Every stencil operation keeps
    // the value, which the read-only depth view requires.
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
      return;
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

    // The mask reads only this render's position, so bind this render's buffers in the last-render slots.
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
    return;
  }();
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
}

// Whether the pixel uniform expressions of the draw's material read engine time. These are the pixel vector and scalar
// trees of its shader map ([FMaterial + 0x5C] + 0xE0, then + 0xEC).
[[nodiscard]] __declspec(noinline) static bool PixelStageReadsTime() {
  // Hold the lock from the material lookup through the walk. Skip the walk while a function that changes the material is
  // running.
  const std::shared_lock writers_lock(material_writers.mutex);
  if (material_writers.in_flight != 0u) return false;
  const auto* proxy = reinterpret_cast<const void*>(mesh_bracket.material);
  const auto get_material = EngineField<GetMaterialFunction>(EngineField<const void*>(proxy, VTABLE_FIELD), MATERIAL_PROXY_GET_MATERIAL_SLOT);
  const auto* expressions = static_cast<const std::byte*>(EngineField<const void*>(get_material(proxy), MATERIAL_SHADER_MAP_FIELD)) + SHADER_MAP_PIXEL_EXPRESSIONS_FIELD;
  const auto [reads_time, reads_flip_book] = ExpressionsReadEngineTime(expressions, &resolve_state.pending_expressions);
  return reads_time || reads_flip_book;
}

// Passes a game draw through hold-back, motion takeover and pass detection, in that order. Returns true when one of
// them recorded or issued it, so the original draw is skipped. An effect-color redraw draws it again and lets the
// original continue.
// If the original draw has already been issued, it stays skipped even when the work after it runs out of memory.
[[nodiscard]] static bool DispatchDraw(reshade::api::command_list* cmd_list, const DrawArguments& draw) {
  game_draw_issued = false;
  bool handled = false;
  RunAtBoundary("out of memory at a draw", [&]() {
    if (cmd_list->get_device() != game_device.load()) return;
    // The first draw after an Ocean SetParameters is that Ocean draw.
    std::optional<OceanParametersCall> ocean_call;
    if (ocean_parameters_call.has_value()) [[unlikely]] {
      ocean_call = std::exchange(ocean_parameters_call, std::nullopt);
    }
    // Without anti-aliasing or held-back draws, no handler does anything.
    if (aa_enabled == 0.f && particle_recorder.count == 0u) return;
    ForgetDestroyedBuffers();
    auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
    renodx::utils::state::CommandListStateCache state_cache;
    const std::uint32_t vertex_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::vertex_shader, &state_cache);
    CaptureViewBuffer(context);
    // The draw's bound index buffer (held by the context, not referenced here) and its offset, read once.
    std::optional<std::pair<ID3D11Buffer*, UINT>> bound_index_buffer;
    auto read_index_buffer = [&]() {
      if (!bound_index_buffer.has_value()) {
        ID3D11Buffer* index_buffer = nullptr;
        DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
        UINT index_offset = 0u;
        if (draw.indexed) {
          context->IAGetIndexBuffer(&index_buffer, &index_format, &index_offset);
        }
        if (index_buffer != nullptr) {
          index_buffer->Release();
        }
        bound_index_buffer.emplace(index_buffer, (index_buffer != nullptr ? index_offset : 0u));
      }
      return *bound_index_buffer;
    };
    std::optional<AnimatedAnswer> animated_without_tessellation;
    // At a player-view draw of a mesh, moving or not, cache what a later render needs to replay it: the material values,
    // and for a tessellated or shader-animated mesh the engine-set constants.
    if (aa_resolving.load() && SetUpForDrawnMesh(next_scene_info.mesh) && InReplayedPass()) {
      const std::uint32_t hull_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::hull_shader, &state_cache);
      if (hull_shader == 0u) {
        const std::uint32_t material_changes = material_writers.changes.load(std::memory_order_acquire);
        animated_without_tessellation = {.animated = ShaderAnimatedDraw(mesh_bracket.material, next_scene_info.scene_info, next_scene_info.mesh, mesh_bracket.static_element, mesh_bracket.pass, false),
                                         .material_changes = material_changes};
      }
      const bool history_draw = !animated_without_tessellation.has_value() || animated_without_tessellation->animated;
      // Only draws of a view family that contains the player's view this frame.
      const bool player_view = IsPlayerViewDraw();
      if (player_view && render_bracket.render == SceneRender::PLAYER && mesh_bracket.material != 0u) {
        RecordDrawnMaterialValues(hull_shader != 0u);
      }
      // A draw with no cached last frame rebuilds last frame's constants from the material Set's values instead.
      if (history_draw && player_view) {
        const std::uint32_t domain_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader, &state_cache);
        const auto [index_buffer, index_offset] = read_index_buffer();
        RecordPrimitiveConstants(context, draw, vertex_shader, hull_shader, domain_shader, index_buffer, index_offset);
      }
    }
    // A zero count is an empty draw, or DrawAuto, whose vertex count is in the stream output. Neither is held back or
    // issued again.
    if (draw.count == 0u || draw.instance_count == 0u) return;
    const std::uint32_t pixel_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader, &state_cache);

    // Whether this render has already attempted its upscale, successfully or not. Draws held back now would be replayed
    // after effects drawn since.
    const bool after_upscale_attempt = resolve_state.last_attempt_frame == resolve_state.player_render;
    const bool after_fog = render_bracket.after_fog_calls != 0u;
    // Only the player render draws the upscaled scene. Scene captures render other views into other targets. The HUD
    // and other draws are outside FSceneRenderer::Render.
    const bool scene_draw = render_bracket.render == SceneRender::PLAYER;
    // An Ocean draw of the player render writes its motion into the character targets immediately.
    if (ocean_call.has_value() && ocean_call->frame == resolve_state.player_render && scene_draw && aa_resolving.load() && !after_upscale_attempt) {
      DrawOceanMotion(context, draw, *ocean_call);
    }
    // A draw of a replayed pass in the player render records the version of each engine-written buffer it reads, along
    // with the buffer's write state. Do this before the particle replay or the after-fog skip can take the draw.
    DrawnStreams drawn_streams;
    if (scene_draw && aa_resolving.load() && mesh_bracket.mesh != 0u && InReplayedPass()) {
      ID3D11InputLayout* input_layout = nullptr;
      context->IAGetInputLayout(&input_layout);
      const LayoutReads& layout_reads = FindLayoutReads(&resolve_state.layout_lookups, reinterpret_cast<std::uintptr_t>(input_layout));
      drawn_streams.known_layout = layout_reads.known_layout;
      drawn_streams.read_streams = layout_reads.read_slots;
      drawn_streams.input_layout = reinterpret_cast<std::uintptr_t>(input_layout);
      if (input_layout != nullptr) {
        input_layout->Release();
      }
      const std::uint64_t frame = resolve_state.player_render;
      // A buffer without a record is an RHI ring buffer and counts as written.
      auto note_drawn = [&](ID3D11Buffer* buffer, bool known_layout, std::uint32_t offset, std::uint32_t stride, StreamWrite* stream_write) {
        if (DrawnBuffer* const entry = RecordDrawnBuffer(&resolve_state.drawn_buffers, buffer); entry != nullptr) {
          NoteDrawnBuffer(entry, frame, known_layout, {offset, stride}, stream_write);
        } else {
          stream_write->written = true;
        }
      };
      if (const auto read_slots = static_cast<std::uint32_t>(drawn_streams.read_streams.to_ulong()); read_slots != 0u) {
        const auto first_slot = static_cast<UINT>(std::countr_zero(read_slots));
        const UINT end_slot = static_cast<UINT>(std::bit_width(read_slots));
        std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> bound_streams = {};
        std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> bound_strides = {};
        std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> bound_offsets = {};
        context->IAGetVertexBuffers(first_slot, end_slot - first_slot, bound_streams.data() + first_slot, bound_strides.data() + first_slot, bound_offsets.data() + first_slot);
        for (UINT slot = first_slot; slot < end_slot; ++slot) {
          ID3D11Buffer* const buffer = bound_streams[slot];
          if (buffer == nullptr) continue;
          if (drawn_streams.read_streams.test(slot)) {
            note_drawn(buffer, drawn_streams.known_layout, bound_offsets[slot], bound_strides[slot], &drawn_streams.stream_writes[slot]);
          }
          buffer->Release();
        }
      }
      if (const auto [index_buffer, index_offset] = read_index_buffer(); index_buffer != nullptr) {
        drawn_streams.index_buffer = reinterpret_cast<std::uintptr_t>(index_buffer);
        drawn_streams.index_offset = index_offset;
        note_drawn(index_buffer, true, index_offset, 0u, &drawn_streams.index_write);
      }
    }
    // Hold back only while the previous frame resolved, so this frame's upscaler call can be expected to replay the
    // draws.
    if (after_upscale_attempt || !scene_draw) {
      CountSkip(Skip::PARTICLE_AFTER_RESOLVE, 0u);
    } else if (aa_enabled == 0.f || resolve_state.last_resolve_frame == UINT64_MAX || resolve_state.last_resolve_frame + 1u != resolve_state.player_render) {
      CountSkip(Skip::PARTICLE_NO_RESOLVE, 0u);
    } else {
      const bool in_later_group = after_fog
                                  && (render_bracket.after_fog_bracket == AfterFogBracket::GROUP_BEGIN || render_bracket.after_fog_bracket == AfterFogBracket::RENDER_DPG_END);
      const EffectDraw effect_draw = EffectDrawOf();
      const bool held_back = (effect_draw == EffectDraw::HELD_BACK_WORLD || effect_draw == EffectDraw::HELD_BACK_SCREEN);
      // In the later groups, any draw whose material pixel constants follow engine time counts as an effect.
      const bool masked = !held_back && (in_later_group ? SetUpForDrawnMesh(next_scene_info.mesh) && PixelStageReadsTime() : effect_draw == EffectDraw::MASKED);
      if (held_back || masked) {
        handled = RecordParticleDraw(context, draw, vertex_shader, pixel_shader, effect_draw, masked);
        if (handled) return;
      } else {
        CountSkip(Skip::PARTICLE_OUTSIDE_EFFECTS, pixel_shader);
      }
    }
    // Translucent draws (after the fog, or after the upscaler when there is no fog) have no per-object motion. Without
    // a resolve at the previous player render, no motion is read at all.
    if (aa_enabled == 0.f || after_fog || after_upscale_attempt || !scene_draw || !aa_resolving.load()) {
      CountSkip(Skip::AFTER_UPSCALER, 0u);
    } else {
      handled = MarkCharacter(cmd_list, draw, vertex_shader, drawn_streams, animated_without_tessellation, &state_cache);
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
      // The game elements, then their copies for last frame's streams in the same order per slot, so that appended
      // offsets match.
      std::vector<D3D11_INPUT_ELEMENT_DESC> descs(2u * elements.size());
      {
        // The game uses only a few semantic names. Once all are known, a shared lock finds them without allocating.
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
      input_layout_changes.Count(pipeline.handle);
      // ReShade also passes the shader that the layout was created for, as the source of its input signature. That
      // shader was already examined when the game created it, and the game creates layouts every frame.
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
      // Velocity copies are created through the device and also reach this callback. Recognize them by the last-frame
      // registers in their signatures.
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

      // Constant buffer slots it declares and their row counts (dcl_constantbuffer cbN[M]).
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
        // Match dcl_constantbuffer cb7[N], immediateIndexed, N >= 4. It holds a static mesh's local-to-world rows and
        // more.
        constexpr std::array<std::uint32_t, 3> OBJECT_TRANSFORM_DECLARATION = {0x04000059u, 0x00208E46u, 7u};
        bool reads_object_transform = false;
        for (std::size_t t = 0u; t + OBJECT_TRANSFORM_DECLARATION.size() < tokens.size(); ++t) {
          reads_object_transform = reads_object_transform
                                   || (std::equal(OBJECT_TRANSFORM_DECLARATION.begin(), OBJECT_TRANSFORM_DECLARATION.end(), tokens.begin() + t)
                                       && tokens[t + OBJECT_TRANSFORM_DECLARATION.size()] >= 4u);
        }
        // Register of its SV_Position output, for the mask drawn right after its draws. Unset for a shader that feeds
        // tessellation.
        const std::span<const std::uint32_t> outputs = dxbc::FindChunk(tokens, dxbc::OSGN_FOURCC);
        std::uint32_t position_register = UINT32_MAX;
        for (std::uint32_t e = 0u; outputs.size() >= 4u && e < outputs[2]; ++e) {
          if (outputs[4u + e * 6u + 2u] == dxbc::POSITION_VALUE) {
            position_register = outputs[4u + e * 6u + 4u];
          }
        }
        const std::unique_lock lock(motion_shaders.mutex);
        motion_shaders.vertex_shaders.try_emplace(hash, MotionVertexShader{.code = {code, code + shader->code_size}, .position_register = position_register, .reads_object_transform = reads_object_transform, .constant_slots = constant_slots, .constant_rows = constant_rows});
        motion_shaders.inserts.fetch_add(1u, std::memory_order_release);
      } else if (type == reshade::api::pipeline_subobject_type::geometry_shader) {
        // Register of its SV_Position output, which then reaches the pixel shader. A shader model 5 geometry shader's
        // output signature also contains each element's stream (OSG5 has seven tokens per element, the stream first).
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
        motion_shaders.inserts.fetch_add(1u, std::memory_order_release);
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
        motion_shaders.inserts.fetch_add(1u, std::memory_order_release);
      }
    }
  });
}

static void OnInitDevice(reshade::api::device* device) {
  // The D3D11 device held by the engine RHI at +0x44. At init_device it is still the native one.
  const auto* exe_image = reinterpret_cast<const std::byte*>(GetModuleHandleW(nullptr));
  const auto rhi = EngineField<std::uintptr_t>(exe_image + GLOBAL_RHI_OFFSET, 0u);
  const std::uintptr_t engine_device = (rhi != 0u ? EngineField<std::uintptr_t>(reinterpret_cast<const void*>(rhi), RHI_D3D11_DEVICE_FIELD) : 0u);
  if (engine_device != device->get_native()) {
    // Format on the stack, since the out-of-memory boundary starts later.
    std::array<char, 256> line = {};
    std::snprintf(line.data(), line.size(), "batmanac upscaling: device 0x%08llX is not the engine's (its RHI 0x%08llX holds 0x%08llX); not tracked",
                  static_cast<unsigned long long>(device->get_native()), static_cast<unsigned long long>(rhi), static_cast<unsigned long long>(engine_device));
    reshade::log::message(reshade::log::level::info, line.data());
    return;
  }
  game_device.store(device);
  resolve_state.shader_state_rhi = reinterpret_cast<void*>(rhi);

  // Find the game GPU, where the host creates its devices, and whether DLSS can run there (an NVIDIA GPU, and
  // nvngx_dlss.dll next to the host). Check now, so the menu offers only what can run.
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
  // A failure text that cannot be allocated must still lead to uninstalling the hooks installed so far.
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
  // Uninstall first, so that no engine detour on a game thread fills the state cleared below.
  UninstallEngineHooks();
  // The held states and cached declarations hold D3D11 objects of this device. Release the states first, since each was
  // built from a cached declaration. Release them outside the lock, because the state destructors release D3D11
  // objects.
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
      ended_states = ended_shader_states.Take();
      kept_declarations.swap(shared_shader_states.kept_declarations);
      shared_shader_states.declarations.clear();
      rhi = std::exchange(shared_shader_states.rhi, nullptr);
      release_state = shared_shader_states.release_state;
      release_declaration = shared_shader_states.release_declaration;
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
  // Also clears the disabled state left by a creation failure, so the next device tries again.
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
  resolve_state.drawn_buffers.clear();
  instanced_translation_parameters.clear();
  removed_component_transforms.clear();
  input_layout_elements.clear();
  resolve_state.layout_lookups = {};
  ReleaseTwinBindings();
  twin_lookups.Release();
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
      ++view_state_views.generation;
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
  resolve_state.vertex_shader_lookups.Clear();
  resolve_state.hull_shader_lookups.Clear();
  resolve_state.domain_shader_lookups.Clear();
  RunAtBoundary("out of memory while resetting the upscaling state", [&]() { resolve_state = {}; });
  {
    const std::unique_lock lock(shared_player_render.mutex);
    shared_player_render.value = 0u;
  }
  {
    // The player render count restarts. A stamp or queued removal from the old count would look like one from a later
    // render.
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
  // Read the last answer before ending the host. The host is ended regardless of the result.
  RunAtBoundary("out of memory while ending the host", [&]() { [[maybe_unused]] const bool answered = ReadHostAnswer(1000u); });
  constexpr DWORD TEARDOWN_WAIT_MILLISECONDS = 5000u;
  // End the host in every case. After a failure it may still be waiting for requests from this live process, and a
  // healthy one holds the object names that a new device's host would use. Let its last fence signal complete first.
  if (const HRESULT signal_result = WaitForFenceValue(host_link.done_value, 5000u); FAILED(signal_result)) {
    WarnOnce("the host's last fence signal was not confirmed; the host is ended anyway", signal_result);
  }
  if (host_link.host_process != nullptr) {
    // TerminateProcess fails on a host that has already exited, so only a host still running after the wait counts as a
    // failure.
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
  // Clear this before the setting write below, because parsing the setting is blocked while the scene is multisampled.
  const bool multisampled = scene_multisampled.exchange(false);
  // A failure or MSAA only blocked the binding. After it is cleared, the setting's current value (which a preset or
  // Reset All may have changed) applies again on the next device.
  if ((failed || multisampled) && renodx::utils::settings::settings != nullptr) {
    if (auto* setting = renodx::utils::settings::FindSetting(AA_SETTING_KEY); setting != nullptr) {
      setting->Write();
    }
  }
  {
    const std::unique_lock lock(upscaler_status.mutex);
    upscaler_status.text.clear();
  }

  // Clear this after the last boundary above, so this device's marker cannot reach the next device's first present.
  out_of_memory_operation.store(nullptr);
  // Release this last, so no device starts with half-cleared state from this teardown. A device created before this
  // point is ignored, like any device created while the game device exists.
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
  // Show a debug view at the first Present after a player render that resolved. It replaces the finished frame after
  // the stock post passes and the HUD. The render count increases when that render returns.
  // The swap chain proxy registers its present event first, so the back buffer already holds its HDR10 output.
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
