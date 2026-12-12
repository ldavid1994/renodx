/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <dxgi.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../../../utils/state.hpp"
#include "./engine_offsets.hpp"
#include "./upscaling_dxbc.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_skinned.hpp"
#include "./upscaling_materials.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_ropes.hpp"

// Per-object motion: moving draws stream out their positions; one pass per frame draws the batched motion before
// the upscaler reads it, and a tessellated draw draws its own.
namespace batmanac::upscaling {

// Forgets the batched motion: drawn, or dropped with a frame that never reached the upscaler.
static void ResetMotionBatch() {
  for (IUnknown* object : std::initializer_list<IUnknown*>{resolve_state.batch_view, resolve_state.batch_previous_view}) {
    if (object != nullptr) {
      object->Release();
    }
  }
  resolve_state.batch_view = nullptr;
  resolve_state.batch_previous_view = nullptr;
  resolve_state.mask_positions_used = 0u;
  for (const MotionBatch& batch : resolve_state.motion_batches) {
    batch.depth_view->Release();
    if (batch.rasterizer_state != nullptr) {
      batch.rasterizer_state->Release();
    }
    for (const MotionObject& object : batch.objects) {
      object.current->Release();
      if (object.previous != nullptr) {
        object.previous->Release();
      }
    }
  }
  resolve_state.motion_batches.clear();
  if (resolve_state.checked_depth_view != nullptr) {
    resolve_state.checked_depth_view->Release();
    resolve_state.checked_depth_view = nullptr;
  }
}

// A read-only view of the given depth, kept while the depth and its view description stay the same (not referenced);
// null when none can be made. Motion and masks only test depth, and a writable view would unbind the depth wherever the
// game reads it as a texture at the time.
static ID3D11DepthStencilView* ReadOnlyDepthView(ID3D11DeviceContext* context, ID3D11DepthStencilView* depth_view) {
  ID3D11Resource* depth_resource = nullptr;
  depth_view->GetResource(&depth_resource);
  D3D11_DEPTH_STENCIL_VIEW_DESC read_only_desc = {};
  depth_view->GetDesc(&read_only_desc);
  read_only_desc.Flags = D3D11_DSV_READ_ONLY_DEPTH;
  if (read_only_desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || read_only_desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
    read_only_desc.Flags |= D3D11_DSV_READ_ONLY_STENCIL;
  }
  if (resolve_state.read_only_depth_view != nullptr) {
    ID3D11Resource* kept_resource = nullptr;
    resolve_state.read_only_depth_view->GetResource(&kept_resource);
    D3D11_DEPTH_STENCIL_VIEW_DESC kept_desc = {};
    resolve_state.read_only_depth_view->GetDesc(&kept_desc);
    if (kept_resource != depth_resource || std::memcmp(&kept_desc, &read_only_desc, sizeof(kept_desc)) != 0) {
      resolve_state.read_only_depth_view->Release();
      resolve_state.read_only_depth_view = nullptr;
    }
    kept_resource->Release();
  }
  if (resolve_state.read_only_depth_view == nullptr) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    if (const HRESULT result = device->CreateDepthStencilView(depth_resource, &read_only_desc, &resolve_state.read_only_depth_view);
        FAILED(result)) {
      WarnOnce("cannot create a read-only depth view; moving objects drawn into that depth keep the camera's motion", result);
    }
    device->Release();
  }
  depth_resource->Release();
  return resolve_state.read_only_depth_view;
}

// Clears the masks and motion drawn at their draws where a later draw hid them, then draws the frame's batched motion and
// masks into the mask, motion and depth targets wherever a streamed-out triangle is the depth's surface, and restores the
// game's state. Drawn last, a later draw in front of a moving one hides its motion or mask.
static void DrawBatchedMotion(ID3D11DeviceContext* context) {
  if (resolve_state.motion_batches.empty() && resolve_state.checked_depth_view == nullptr) return;
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* saved_depth_view = nullptr;
  context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &saved_depth_view);
  ID3D11DepthStencilState* saved_depth_state = nullptr;
  UINT saved_stencil_ref = 0u;
  context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);
  ID3D11BlendState* saved_blend_state = nullptr;
  std::array<float, 4> saved_blend_factor = {};
  UINT saved_sample_mask = 0u;
  context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
  ID3D11RasterizerState* saved_rasterizer_state = nullptr;
  context->RSGetState(&saved_rasterizer_state);
  std::array<D3D11_VIEWPORT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> saved_viewports = {};
  UINT saved_viewport_count = static_cast<UINT>(saved_viewports.size());
  context->RSGetViewports(&saved_viewport_count, saved_viewports.data());
  ID3D11InputLayout* saved_input_layout = nullptr;
  context->IAGetInputLayout(&saved_input_layout);
  std::array<ID3D11Buffer*, 2> saved_vertex_buffers = {};
  std::array<UINT, 2> saved_strides = {};
  std::array<UINT, 2> saved_offsets = {};
  context->IAGetVertexBuffers(0u, 2u, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  D3D11_PRIMITIVE_TOPOLOGY saved_topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  context->IAGetPrimitiveTopology(&saved_topology);
  ID3D11VertexShader* saved_vertex_shader = nullptr;
  context->VSGetShader(&saved_vertex_shader, nullptr, nullptr);
  ID3D11HullShader* saved_hull_shader = nullptr;
  context->HSGetShader(&saved_hull_shader, nullptr, nullptr);
  ID3D11DomainShader* saved_domain_shader = nullptr;
  context->DSGetShader(&saved_domain_shader, nullptr, nullptr);
  ID3D11GeometryShader* saved_geometry_shader = nullptr;
  context->GSGetShader(&saved_geometry_shader, nullptr, nullptr);
  ID3D11PixelShader* saved_pixel_shader = nullptr;
  context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
  ID3D11Buffer* saved_constants_b1 = nullptr;
  context->VSGetConstantBuffers(1u, 1u, &saved_constants_b1);
  ID3D11Buffer* saved_constants_b11 = nullptr;
  context->VSGetConstantBuffers(11u, 1u, &saved_constants_b11);
  ID3D11Buffer* saved_constants_b12 = nullptr;
  context->VSGetConstantBuffers(12u, 1u, &saved_constants_b12);
  ID3D11ShaderResourceView* saved_pixel_view = nullptr;
  context->PSGetShaderResources(0u, 1u, &saved_pixel_view);

  const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
  // Binds the character targets with a read-only view of the given depth; false when none can be made.
  auto bind_read_only_depth = [&](ID3D11DepthStencilView* depth_view) {
    ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, depth_view);
    if (read_only_depth_view == nullptr) return false;
    context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), read_only_depth_view);
    return true;
  };

  // The check: over the screen at the device depth each pixel's mask and motion were written with, both cleared where the
  // final depth is nearer. The draws made the view it needs; should it fail now, nothing they drew is kept.
  if (resolve_state.checked_depth_view != nullptr) {
    if (ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, resolve_state.checked_depth_view); read_only_depth_view != nullptr) {
      const std::array<ID3D11RenderTargetView*, 2> checked_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv};
      context->OMSetRenderTargets(static_cast<UINT>(checked_targets.size()), checked_targets.data(), read_only_depth_view);
      context->OMSetDepthStencilState(resolve_state.velocity_check_depth_state, 0u);
      context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
      context->RSSetState(nullptr);
      const D3D11_VIEWPORT screen = {.Width = resolve_state.render_width, .Height = resolve_state.render_height, .MaxDepth = 1.f};
      context->RSSetViewports(1u, &screen);
      context->IASetInputLayout(nullptr);
      context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      context->VSSetShader(resolve_state.composite_vertex_shader, nullptr, 0u);
      context->HSSetShader(nullptr, nullptr, 0u);
      context->DSSetShader(nullptr, nullptr, 0u);
      context->GSSetShader(nullptr, nullptr, 0u);
      context->PSSetShader(resolve_state.velocity_check_shader, nullptr, 0u);
      context->PSSetShaderResources(0u, 1u, &resolve_state.character_depth_srv);
      context->Draw(3u, 0u);
      ID3D11ShaderResourceView* const no_view = nullptr;
      context->PSSetShaderResources(0u, 1u, &no_view);
    } else {
      constexpr std::array<float, 4> NO_MASK = {0.f, 0.f, 0.f, 0.f};
      context->ClearRenderTargetView(resolve_state.character_mask_rtv, NO_MASK.data());
      context->ClearRenderTargetView(resolve_state.character_motion_rtv, MOTION_CLEAR_COLOR.data());
      context->ClearRenderTargetView(resolve_state.character_depth_rtv, NO_MASK.data());
    }
  }

  context->OMSetDepthStencilState(resolve_state.character_mask_depth_state, 0u);
  context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
  constexpr std::array<UINT, 2> POSITION_STRIDES = {sizeof(float) * 4u, sizeof(float) * 4u};
  constexpr std::array<UINT, 2> POSITION_OFFSETS = {0u, 0u};
  context->IASetInputLayout(resolve_state.motion_input_layout);
  context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  context->VSSetShader(resolve_state.motion_vertex_shader, nullptr, 0u);
  context->HSSetShader(nullptr, nullptr, 0u);
  context->DSSetShader(nullptr, nullptr, 0u);
  context->GSSetShader(nullptr, nullptr, 0u);
  context->VSSetConstantBuffers(1u, 1u, &resolve_state.batch_view);
  context->VSSetConstantBuffers(11u, 1u, &resolve_state.batch_previous_view);
  context->VSSetConstantBuffers(12u, 1u, &resolve_state.jitter_buffer);
  ID3D11DepthStencilView* bound_depth_view = nullptr;
  // Draws without last frame's positions mark their mask and depth without motion, first, so motion drawn at the same
  // depth wins.
  for (const bool masks : {true, false}) {
    context->PSSetShader(masks ? resolve_state.batched_mask_shader : resolve_state.motion_pixel_shader, nullptr, 0u);
    for (const MotionBatch& batch : resolve_state.motion_batches) {
      if (std::none_of(batch.objects.begin(), batch.objects.end(), [&](const MotionObject& object) { return (object.previous == nullptr) == masks; })) continue;
      if (batch.depth_view != bound_depth_view) {
        if (!bind_read_only_depth(batch.depth_view)) continue;
        bound_depth_view = batch.depth_view;
      }
      context->RSSetState(batch.rasterizer_state);
      context->RSSetViewports(1u, &batch.viewport);
      for (const MotionObject& object : batch.objects) {
        if ((object.previous == nullptr) != masks) continue;
        const std::array<ID3D11Buffer*, 2> positions = {object.current, (masks ? object.current : object.previous)};
        context->IASetVertexBuffers(0u, 2u, positions.data(), POSITION_STRIDES.data(), POSITION_OFFSETS.data());
        // The vertex count is what this frame's stream-out wrote into the buffer in slot 0.
        context->DrawAuto();
#ifndef NDEBUG
        ++resolve_state.draw_bracket.character_draws[object.vertex_shader];
#endif
      }
    }
  }
  context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
  context->PSSetShaderResources(0u, 1u, &saved_pixel_view);
  context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
  context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
  context->RSSetState(saved_rasterizer_state);
  context->RSSetViewports(saved_viewport_count, saved_viewports.data());
  context->IASetInputLayout(saved_input_layout);
  context->IASetVertexBuffers(0u, 2u, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  context->IASetPrimitiveTopology(saved_topology);
  context->VSSetShader(saved_vertex_shader, nullptr, 0u);
  context->HSSetShader(saved_hull_shader, nullptr, 0u);
  context->DSSetShader(saved_domain_shader, nullptr, 0u);
  context->GSSetShader(saved_geometry_shader, nullptr, 0u);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  context->VSSetConstantBuffers(1u, 1u, &saved_constants_b1);
  context->VSSetConstantBuffers(11u, 1u, &saved_constants_b11);
  context->VSSetConstantBuffers(12u, 1u, &saved_constants_b12);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_depth_view, saved_depth_state, saved_blend_state, saved_rasterizer_state, saved_input_layout,
                                                          saved_vertex_buffers[0], saved_vertex_buffers[1], saved_vertex_shader, saved_hull_shader,
                                                          saved_domain_shader, saved_geometry_shader, saved_pixel_shader,
                                                          saved_constants_b1, saved_constants_b11, saved_constants_b12, saved_pixel_view}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  for (ID3D11RenderTargetView* render_target : saved_render_targets) {
    if (render_target != nullptr) {
      render_target->Release();
    }
  }
  ResetMotionBatch();
}

static void ReleaseCharacterTargets() {
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&resolve_state.character_mask_depth_state);
  for (ID3D11PixelShader*& mask_shader : resolve_state.character_mask_shaders) {
    release(&mask_shader);
  }
  resolve_state.character_mask_failures.reset();
  release(&resolve_state.batched_mask_shader);
  release(&resolve_state.character_mask_srv);
  release(&resolve_state.character_mask_rtv);
  release(&resolve_state.character_mask);
  release(&resolve_state.character_motion_srv);
  release(&resolve_state.character_motion_rtv);
  release(&resolve_state.character_motion);
  release(&resolve_state.character_depth_srv);
  release(&resolve_state.character_depth_rtv);
  release(&resolve_state.character_depth);
  release(&resolve_state.motion_vertex_shader);
  release(&resolve_state.jitter_buffer);
  release(&resolve_state.motion_pixel_shader);
  release(&resolve_state.motion_input_layout);
  release(&resolve_state.velocity_pixel_shader);
  release(&resolve_state.velocity_check_shader);
  release(&resolve_state.velocity_check_depth_state);
  release(&resolve_state.previous_palette);
  release(&resolve_state.previous_morph_deltas);
  resolve_state.previous_morph_deltas_source = {};
  release(&resolve_state.previous_rope_vertices);
  resolve_state.previous_rope_vertices_source = {};
  release(&resolve_state.previous_object_transform);
  release(&resolve_state.previous_instances);
  release(&resolve_state.previous_translation_constants);
  release(&resolve_state.previous_sprite_vertices);
  release(&resolve_state.previous_sprite_constants);
  for (ResolveState::DrawnSpriteQuads& drawn : resolve_state.drawn_sprite_quads) {
    drawn.frame = UINT64_MAX;
    drawn.quads.clear();
    drawn.constants.clear();
  }
  // The render's records kept so far are gone: the next render rebuilds from none of them.
  LoseRenderHistory();
  resolve_state.ocean_draws.clear();
  release(&resolve_state.previous_ocean_constants);
  release(&resolve_state.ocean_grid_constants);
  for (ID3D11VertexShader*& ocean_motion_shader : resolve_state.ocean_motion_shaders) {
    release(&ocean_motion_shader);
  }
  resolve_state.drawn_pools.clear();
  resolve_state.drawn_instanced_emitters.clear();
  resolve_state.drawn_material_values.clear();
  {
    const std::unique_lock lock(proxy_material_records.mutex);
    proxy_material_records.records.clear();
  }
#ifndef NDEBUG
  resolve_state.scene_info_draws.clear();
#endif
  resolve_state.material_time_reads.clear();
  resolve_state.mesh_parameter_values.clear();
  resolve_state.group_constants.clear();
  resolve_state.primitive_constants.clear();
  for (auto& lists : resolve_state.listed_keys) {
    for (auto& [object, keys_by_record] : lists) {
      keys_by_record[static_cast<std::size_t>(HashedRecord::PRIMITIVE_CONSTANTS)].clear();
    }
  }
  for (auto& [stage_slot, buffer] : resolve_state.previous_slot_constants) {
    release(&buffer);
  }
  resolve_state.previous_slot_constants.clear();
  release(&resolve_state.previous_group_constants);
  for (auto& [handle, replayed] : resolve_state.replayed_streams) {
    release(&replayed.copy);
  }
  resolve_state.replayed_streams.clear();
  release(&resolve_state.read_only_depth_view);
  {
    const std::unique_lock lock(view_state_views.mutex);
    for (auto& [view_state, views] : view_state_views.views) {
      ReleaseViewStateViews(&views);
    }
    view_state_views.views.clear();
  }
  for (ID3D11Buffer*& positions : resolve_state.mask_positions) {
    release(&positions);
  }
  resolve_state.mask_positions.clear();
#ifndef NDEBUG
  release(&resolve_state.shadow_positions);
  for (auto& samples : resolve_state.shadow_samples) {
    for (ShadowSample& sample : samples) {
      release(&sample.staging);
      sample.frame = UINT64_MAX;
    }
  }
#endif
  ResetMotionBatch();
}

// A buffer a draw of a replayed pass reads: whether the engine wrote it after the previous player render drew it (the
// version it drew is not the current one; without a draw then, an unlock after it), its record's identifier (0: none),
// the version that render drew, the
// return address of its last lock and, for a morph delta buffer, the inputs of the rebuild that wrote it. A DYNAMIC
// buffer no lock wrote is one of the RHI's ring buffers, filled at every draw from CPU data.
struct StreamWrite {
  bool written = false;
  std::uint64_t lifetime = 0u;
  std::uint64_t version = 0u;
  DrawnVersion previous_drawn;
  std::uintptr_t writer = 0u;
  std::shared_ptr<const MorphInputs> morph_inputs;
};

// The vertex streams a draw's input layout reads (all of them when its elements are not known; a buffer an earlier draw
// left bound in another slot is not this draw's), and the write state of each stream read and of the index buffer.
struct DrawnStreams {
  std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS> read_streams;
  bool known_layout = false;
  // The bound input layout, compared only.
  std::uintptr_t input_layout = 0u;
  std::array<StreamWrite, CAPTURED_VERTEX_BUFFER_SLOTS> stream_writes = {};
  StreamWrite index_write;
};

// A mask or motion drawn at a draw is checked before the upscaler against the frame's first such depth.
static void NoteCheckedDepthView(ID3D11DepthStencilView* depth_view) {
  if (resolve_state.checked_depth_view == nullptr) {
    resolve_state.checked_depth_view = depth_view;
    depth_view->AddRef();
    return;
  }
#ifndef NDEBUG
  // Another resource, or another subresource of the same one.
  ID3D11Resource* checked_resource = nullptr;
  resolve_state.checked_depth_view->GetResource(&checked_resource);
  D3D11_DEPTH_STENCIL_VIEW_DESC checked_desc = {};
  resolve_state.checked_depth_view->GetDesc(&checked_desc);
  ID3D11Resource* depth_resource = nullptr;
  depth_view->GetResource(&depth_resource);
  D3D11_DEPTH_STENCIL_VIEW_DESC draw_desc = {};
  depth_view->GetDesc(&draw_desc);
  draw_desc.Flags = checked_desc.Flags;
  resolve_state.other_depth_draws += (checked_resource != depth_resource || std::memcmp(&checked_desc, &draw_desc, sizeof(draw_desc)) != 0 ? 1u : 0u);
  checked_resource->Release();
  depth_resource->Release();
#endif
}

// The character targets, made for the main depth or remade after a resolution change without a new device, and the
// shaders and states that draw into them. False, with anti-aliasing turned off, when they cannot be made.
[[nodiscard]] static bool EnsureCharacterTargets(ID3D11DeviceContext* context, const D3D11_TEXTURE2D_DESC& depth_desc) {
  if (resolve_state.character_mask != nullptr) {
    D3D11_TEXTURE2D_DESC mask_desc = {};
    resolve_state.character_mask->GetDesc(&mask_desc);
    if (mask_desc.Width != depth_desc.Width || mask_desc.Height != depth_desc.Height) {
      ReleaseCharacterTargets();
    }
  }
  if (resolve_state.character_mask == nullptr) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    D3D11_TEXTURE2D_DESC mask_desc = {
        .Width = depth_desc.Width,
        .Height = depth_desc.Height,
        .MipLevels = 1u,
        .ArraySize = 1u,
        .Format = DXGI_FORMAT_R8_UNORM,
        .SampleDesc = {.Count = 1u},
        .Usage = D3D11_USAGE_DEFAULT,
        .BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
    };
    D3D11_TEXTURE2D_DESC motion_desc = mask_desc;
    // Full precision: in NDC, half floats step by about half a pixel once the camera pans.
    motion_desc.Format = DXGI_FORMAT_R32G32_FLOAT;
    D3D11_TEXTURE2D_DESC character_depth_desc = mask_desc;
    character_depth_desc.Format = DXGI_FORMAT_R32_FLOAT;
    const D3D11_DEPTH_STENCIL_DESC depth_state_desc = {
        .DepthEnable = TRUE,
        .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO,
        .DepthFunc = D3D11_COMPARISON_EQUAL,
    };
    const D3D11_DEPTH_STENCIL_DESC velocity_check_depth_desc = {
        .DepthEnable = TRUE,
        .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO,
        .DepthFunc = D3D11_COMPARISON_GREATER,
    };
    const std::array<D3D11_INPUT_ELEMENT_DESC, 2> motion_input_elements = {{
        {.SemanticName = "CURRENT", .Format = DXGI_FORMAT_R32G32B32A32_FLOAT, .InputSlot = 0u, .InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA},
        {.SemanticName = "PREVIOUS", .Format = DXGI_FORMAT_R32G32B32A32_FLOAT, .InputSlot = 1u, .InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA},
    }};
    // WarnOnce keeps the message text, so each creation names its failure with a literal.
    auto created = [](HRESULT result, std::string_view message) {
      if (FAILED(result)) {
        WarnOnce(message, result);
      }
      return SUCCEEDED(result);
    };
    const bool targets_created = created(device->CreateTexture2D(&mask_desc, nullptr, &resolve_state.character_mask), "cannot create the character mask")
                                 && created(device->CreateRenderTargetView(resolve_state.character_mask, nullptr, &resolve_state.character_mask_rtv), "cannot create the character mask's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_mask, nullptr, &resolve_state.character_mask_srv), "cannot create the character mask's shader resource view")
                                 && created(device->CreatePixelShader(__upscaling_batched_mask.data(), __upscaling_batched_mask.size(), nullptr, &resolve_state.batched_mask_shader), "cannot create the batched mask shader")
                                 && created(device->CreateDepthStencilState(&depth_state_desc, &resolve_state.character_mask_depth_state), "cannot create the character mask's depth state")
                                 && created(device->CreateTexture2D(&motion_desc, nullptr, &resolve_state.character_motion), "cannot create the character motion target")
                                 && created(device->CreateRenderTargetView(resolve_state.character_motion, nullptr, &resolve_state.character_motion_rtv), "cannot create the character motion's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_motion, nullptr, &resolve_state.character_motion_srv), "cannot create the character motion's shader resource view")
                                 && created(device->CreateTexture2D(&character_depth_desc, nullptr, &resolve_state.character_depth), "cannot create the character depth target")
                                 && created(device->CreateRenderTargetView(resolve_state.character_depth, nullptr, &resolve_state.character_depth_rtv), "cannot create the character depth's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_depth, nullptr, &resolve_state.character_depth_srv), "cannot create the character depth's shader resource view")
                                 && created(device->CreateVertexShader(__upscaling_motion_vertex.data(), __upscaling_motion_vertex.size(), nullptr, &resolve_state.motion_vertex_shader), "cannot create the motion vertex shader")
                                 && created(device->CreatePixelShader(__upscaling_motion_pixel.data(), __upscaling_motion_pixel.size(), nullptr, &resolve_state.motion_pixel_shader), "cannot create the motion pixel shader")
                                 && created(device->CreateInputLayout(motion_input_elements.data(), static_cast<UINT>(motion_input_elements.size()),
                                                                      __upscaling_motion_vertex.data(), __upscaling_motion_vertex.size(), &resolve_state.motion_input_layout),
                                            "cannot create the motion input layout")
                                 && created(device->CreatePixelShader(__upscaling_velocity_pixel.data(), __upscaling_velocity_pixel.size(), nullptr, &resolve_state.velocity_pixel_shader), "cannot create the velocity pixel shader")
                                 && created(device->CreatePixelShader(__upscaling_velocity_check.data(), __upscaling_velocity_check.size(), nullptr, &resolve_state.velocity_check_shader), "cannot create the velocity check shader")
                                 && created(device->CreateDepthStencilState(&velocity_check_depth_desc, &resolve_state.velocity_check_depth_state), "cannot create the velocity check's depth state");
    device->Release();
    if (!targets_created) {
      ReleaseCharacterTargets();
      TurnOffAntiAliasing("cannot create the character targets");
      return false;
    }
    context->ClearRenderTargetView(resolve_state.character_mask_rtv, CLEAR_COLOR.data());
    context->ClearRenderTargetView(resolve_state.character_depth_rtv, CLEAR_COLOR.data());
    context->ClearRenderTargetView(resolve_state.character_motion_rtv, MOTION_CLEAR_COLOR.data());
  }
  return true;
}

// A tessellated draw's velocity copies of its vertex, hull and domain shaders, built at the first draw of the three
// together; their shaders stay null when the copies do not fit or cannot be created.
[[nodiscard]] static const VelocityPipeline* GetOrCreateVelocityPipeline(ID3D11DeviceContext* context, std::uint32_t vertex_shader, std::uint32_t hull_shader_hash,
                                                                         std::uint32_t domain_shader_hash) {
  std::uint64_t pipeline_key = FNV1A_OFFSET_BASIS;
  for (std::uint64_t hash : {vertex_shader, hull_shader_hash, domain_shader_hash}) {
    pipeline_key = Fnv1a(pipeline_key, hash);
  }
  auto [entry, built] = resolve_state.velocity_pipelines.try_emplace(pipeline_key);
  VelocityPipeline& pipeline = entry->second;
  if (!built) return &pipeline;
  std::array<std::vector<std::uint8_t>, 3> game_codes;
  {
    const std::shared_lock lock(motion_shaders.mutex);
    if (const auto found = motion_shaders.vertex_shaders.find(vertex_shader); found != motion_shaders.vertex_shaders.end()) {
      game_codes[0] = found->second.code;
    }
    if (const auto found = motion_shaders.hull_shaders.find(hull_shader_hash); found != motion_shaders.hull_shaders.end()) {
      game_codes[1] = found->second.code;
    }
    if (const auto found = motion_shaders.domain_shaders.find(domain_shader_hash); found != motion_shaders.domain_shaders.end()) {
      game_codes[2] = found->second.code;
    }
  }
  // The copies: each program's body (each hull shader phase's) runs a second time for last frame, its temps moved past
  // the game's, its constant buffers read from free slots where last frame's copies are bound, and the registers that
  // carry last frame's shape to the position (traced back from the domain shader's SV_Position) moved to registers
  // that neither side of each interface uses. The domain shader copy writes only SV_Position, this frame's clip
  // position and last frame's.
  constexpr std::uint32_t BREAK_OPCODE = 2u;
  constexpr std::uint32_t BREAKC_OPCODE = 3u;
  constexpr std::uint32_t CALL_OPCODE = 4u;
  constexpr std::uint32_t CALLC_OPCODE = 5u;
  constexpr std::uint32_t CASE_OPCODE = 6u;
  constexpr std::uint32_t CONTINUE_OPCODE = 7u;
  constexpr std::uint32_t CONTINUEC_OPCODE = 8u;
  constexpr std::uint32_t DEFAULT_OPCODE = 10u;
  constexpr std::uint32_t ELSE_OPCODE = 18u;
  constexpr std::uint32_t ENDIF_OPCODE = 21u;
  constexpr std::uint32_t ENDLOOP_OPCODE = 22u;
  constexpr std::uint32_t ENDSWITCH_OPCODE = 23u;
  constexpr std::uint32_t IF_OPCODE = 31u;
  constexpr std::uint32_t IMUL_OPCODE = 38u;
  constexpr std::uint32_t LABEL_OPCODE = 44u;
  constexpr std::uint32_t LOOP_OPCODE = 48u;
  constexpr std::uint32_t NOP_OPCODE = 58u;
  constexpr std::uint32_t RET_OPCODE = 62u;
  constexpr std::uint32_t RETC_OPCODE = 63u;
  constexpr std::uint32_t SWITCH_OPCODE = 76u;
  constexpr std::uint32_t SINCOS_OPCODE = 77u;
  constexpr std::uint32_t UDIV_OPCODE = 78u;
  constexpr std::uint32_t UMUL_OPCODE = 81u;
  constexpr std::uint32_t DCL_CONSTANT_BUFFER_OPCODE = 89u;
  constexpr std::uint32_t DCL_INDEX_RANGE_OPCODE = 91u;
  constexpr std::uint32_t DCL_INPUT_OPCODE = 95u;
  constexpr std::uint32_t DCL_INPUT_SGV_OPCODE = 96u;
  constexpr std::uint32_t DCL_INPUT_SIV_OPCODE = 97u;
  constexpr std::uint32_t DCL_OUTPUT_OPCODE = 101u;
  constexpr std::uint32_t DCL_OUTPUT_SIV_OPCODE = 103u;
  constexpr std::uint32_t DCL_TEMPS_OPCODE = 104u;
  constexpr std::uint32_t DCL_INDEXABLE_TEMP_OPCODE = 105u;
  constexpr std::uint32_t HS_DECLS_OPCODE = 113u;
  constexpr std::uint32_t HS_CONTROL_POINT_PHASE_OPCODE = 114u;
  constexpr std::uint32_t HS_FORK_PHASE_OPCODE = 115u;
  constexpr std::uint32_t HS_JOIN_PHASE_OPCODE = 116u;
  constexpr std::uint32_t INTERFACE_CALL_OPCODE = 120u;
  constexpr std::uint32_t UADDC_OPCODE = 132u;
  constexpr std::uint32_t USUBB_OPCODE = 133u;
  constexpr std::uint32_t SWAPC_OPCODE = 142u;
  constexpr std::uint32_t FIRST_UAV_DECLARATION_OPCODE = 156u;
  constexpr std::uint32_t LAST_UAV_DECLARATION_OPCODE = 160u;
  constexpr std::uint32_t POSITION_NAME = 1u;
  constexpr std::uint32_t INTERFACE_REGISTERS = 32u;
  static constexpr std::uint32_t NO_REGISTER = UINT32_MAX;
  auto is_declaration = [](std::uint32_t opcode) {
    return opcode == dxbc::CUSTOMDATA_OPCODE || (opcode >= 88u && opcode <= 106u) || (opcode >= 143u && opcode <= 162u) || opcode == 206u;
  };
  // How many of an instruction's first operands it writes; control flow writes none.
  auto destinations = [](std::uint32_t opcode) -> std::size_t {
    switch (opcode) {
      case BREAK_OPCODE:
      case BREAKC_OPCODE:
      case CASE_OPCODE:
      case CONTINUE_OPCODE:
      case CONTINUEC_OPCODE:
      case DEFAULT_OPCODE:
      case ELSE_OPCODE:
      case ENDIF_OPCODE:
      case ENDLOOP_OPCODE:
      case ENDSWITCH_OPCODE:
      case IF_OPCODE:
      case LOOP_OPCODE:
      case NOP_OPCODE:
      case RET_OPCODE:
      case SWITCH_OPCODE:
        return 0u;
      case IMUL_OPCODE:
      case SINCOS_OPCODE:
      case UDIV_OPCODE:
      case UMUL_OPCODE:
      case UADDC_OPCODE:
      case USUBB_OPCODE:
      case SWAPC_OPCODE:
        return 2u;
      default:
        return 1u;
    }
  };
  struct Instruction {
    std::size_t start;
    std::uint32_t opcode;
    std::uint32_t length;
  };
  // A run of instructions: a vertex or domain shader's program, or a hull shader's declarations or one of its
  // phases. Declarations come first; the body, if any, starts at body and ends in the section's only ret.
  struct Section {
    std::size_t first = 0u;
    std::size_t body = 0u;
    std::size_t end = 0u;
  };
  struct Program {
    std::span<const std::uint32_t> tokens;
    std::span<const std::uint32_t> code;
    std::vector<Instruction> instructions;
    std::vector<Section> sections;
    std::array<bool, VERTEX_CONSTANT_SLOTS> read_slots = {};
    std::bitset<INTERFACE_REGISTERS> system_inputs;
    std::uint32_t position_register = NO_REGISTER;
  };
  bool supported = std::ranges::none_of(game_codes, [](const std::vector<std::uint8_t>& code) { return code.empty(); });
  std::array<Program, 3> programs;
  for (std::size_t stage = 0u; stage < programs.size() && supported; ++stage) {
    Program& program = programs[stage];
    program.tokens = std::span(reinterpret_cast<const std::uint32_t*>(game_codes[stage].data()), game_codes[stage].size() / sizeof(std::uint32_t));
    program.code = dxbc::FindProgram(program.tokens);
    dxbc::ForEachInstruction(program.code, [&](std::size_t t, std::uint32_t opcode, std::uint32_t length) {
      program.instructions.push_back({.start = t, .opcode = opcode, .length = length});
      return true;
    });
    for (const Instruction& instruction : program.instructions) {
      const std::uint32_t operand_register = (instruction.length > 2u ? program.code[instruction.start + 2u] : 0u);
      switch (instruction.opcode) {
        case CALL_OPCODE:
        case CALLC_OPCODE:
        case LABEL_OPCODE:
        case RETC_OPCODE:
        case INTERFACE_CALL_OPCODE:
        case HS_FORK_PHASE_OPCODE:
          supported = false;
          break;
        case DCL_CONSTANT_BUFFER_OPCODE:
          if (operand_register < program.read_slots.size()) {
            program.read_slots[operand_register] = true;
          } else {
            supported = false;
          }
          break;
        case DCL_INPUT_SGV_OPCODE:
        case DCL_INPUT_SIV_OPCODE:
          if (dxbc::OperandType(program.code, instruction.start + 1u) == dxbc::INPUT_OPERAND && operand_register < INTERFACE_REGISTERS) {
            program.system_inputs.set(operand_register);
          }
          break;
        case DCL_OUTPUT_SIV_OPCODE:
          if (program.code[instruction.start + 3u] == POSITION_NAME) {
            program.position_register = operand_register;
          }
          break;
        default:
          supported = supported && !(instruction.opcode >= FIRST_UAV_DECLARATION_OPCODE && instruction.opcode <= LAST_UAV_DECLARATION_OPCODE);
          break;
      }
    }
    for (std::size_t first = 0u; first < program.instructions.size();) {
      Section section = {.first = first, .end = first + 1u};
      while (section.end < program.instructions.size() && program.instructions[section.end].opcode != HS_DECLS_OPCODE
             && program.instructions[section.end].opcode != HS_CONTROL_POINT_PHASE_OPCODE && program.instructions[section.end].opcode != HS_JOIN_PHASE_OPCODE) {
        ++section.end;
      }
      const std::uint32_t first_opcode = program.instructions[first].opcode;
      section.body = first + ((first_opcode == HS_DECLS_OPCODE || first_opcode == HS_CONTROL_POINT_PHASE_OPCODE || first_opcode == HS_JOIN_PHASE_OPCODE) ? 1u : 0u);
      while (section.body < section.end && is_declaration(program.instructions[section.body].opcode)) {
        ++section.body;
      }
      if (first_opcode == HS_DECLS_OPCODE) {
        section.body = section.end;
      }
      if (section.body < section.end) {
        const auto body = std::span(program.instructions).subspan(section.body, section.end - section.body);
        supported = supported && body.back().opcode == RET_OPCODE && std::ranges::none_of(body.first(body.size() - 1u), [&](const Instruction& instruction) {
                      return instruction.opcode == RET_OPCODE || instruction.opcode == dxbc::CUSTOMDATA_OPCODE;
                    });
      }
      program.sections.push_back(section);
      first = section.end;
    }
  }
  Program& vertex = programs[0];
  Program& hull = programs[1];
  Program& domain = programs[2];
  const auto find_section = [](const Program& program, std::uint32_t opcode) -> const Section* {
    const auto found = std::ranges::find_if(program.sections, [&](const Section& section) { return program.instructions[section.first].opcode == opcode; });
    return (found == program.sections.end() ? nullptr : &*found);
  };
  const Section* control_point_phase = (supported ? find_section(hull, HS_CONTROL_POINT_PHASE_OPCODE) : nullptr);
  const Section* join_phase = (supported ? find_section(hull, HS_JOIN_PHASE_OPCODE) : nullptr);
  // A hull shader without its own control point phase hands its inputs on as they are: not one of the game's.
  supported = supported && domain.position_register != NO_REGISTER && control_point_phase != nullptr && vertex.sections.size() == 1u && domain.sections.size() == 1u;

  // A register as the slice tracks it: its kind and index.
  enum class Kind : std::uint32_t { TEMP,
                                    INDEXABLE_TEMP,
                                    INPUT,
                                    CONTROL_POINT_OUTPUT,
                                    PATCH_CONSTANT_INPUT,
                                    OUTPUT,
                                    NONE };
  auto register_key = [](Kind kind, std::uint32_t index) { return (static_cast<std::uint32_t>(kind) << 16u) | (index & 0xFFFFu); };
  auto kind_of = [](std::uint32_t operand_type) {
    switch (operand_type) {
      case dxbc::TEMP_OPERAND:
        return Kind::TEMP;
      case dxbc::INDEXABLE_TEMP_OPERAND:
        return Kind::INDEXABLE_TEMP;
      case dxbc::INPUT_OPERAND:
      case dxbc::INPUT_CONTROL_POINT_OPERAND:
        return Kind::INPUT;
      case dxbc::OUTPUT_CONTROL_POINT_OPERAND:
        return Kind::CONTROL_POINT_OUTPUT;
      case dxbc::INPUT_PATCH_CONSTANT_OPERAND:
        return Kind::PATCH_CONSTANT_INPUT;
      case dxbc::OUTPUT_OPERAND:
        return Kind::OUTPUT;
      default:
        return Kind::NONE;
    }
  };
  // The registers a section's body needs to produce the seed registers: every instruction that writes one of them and
  // all control flow, with the registers they read, until nothing is added. Register writes are not assumed to kill
  // earlier values, so the slice holds every instruction that can matter.
  auto slice = [&](const Program& program, const Section& section, std::unordered_set<std::uint32_t> needed) {
    struct Access {
      std::vector<std::uint32_t> reads;
      std::vector<std::uint32_t> writes;
    };
    std::vector<Access> accesses;
    for (std::size_t i = section.body; i + 1u < section.end; ++i) {
      const Instruction& instruction = program.instructions[i];
      const std::span<const std::uint32_t> code = program.code.subspan(instruction.start, instruction.length);
      Access& access = accesses.emplace_back();
      std::size_t operand_number = 0u;
      for (std::size_t t = dxbc::SkipExtended(code, 0u); t < code.size(); ++operand_number) {
        const std::size_t operand = t;
        const bool destination = operand_number < destinations(instruction.opcode);
        t += dxbc::WalkOperand(code, operand, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
          const std::uint32_t operand_type = dxbc::OperandType(code, position);
          const Kind kind = kind_of(operand_type);
          const std::uint32_t dimension = (code[position] >> 20u) & 3u;
          const bool register_index = (kind == Kind::INDEXABLE_TEMP ? index == 0u : index + 1u == dimension);
          if (kind == Kind::NONE || !register_index) return;
          if (immediate == SIZE_MAX) {
            // A register chosen at run time: only temps' arrays are indexed so.
            supported = false;
            return;
          }
          const std::uint32_t key = register_key(kind, code[immediate]);
          if (destination && position == operand) {
            access.writes.push_back(key);
          } else {
            access.reads.push_back(key);
          }
        });
      }
      // Control flow decides which writes run.
      if (destinations(instruction.opcode) == 0u) {
        access.writes.push_back(register_key(Kind::NONE, 0u));
        needed.insert(register_key(Kind::NONE, 0u));
      }
    }
    for (bool added = true; added;) {
      added = false;
      for (const Access& access : accesses) {
        if (std::ranges::none_of(access.writes, [&](std::uint32_t key) { return needed.contains(key); })) continue;
        for (std::uint32_t key : access.reads) {
          added = needed.insert(key).second || added;
        }
      }
    }
    return needed;
  };
  auto registers_of = [](const std::unordered_set<std::uint32_t>& needed, Kind kind) {
    std::bitset<INTERFACE_REGISTERS> registers;
    for (std::uint32_t key : needed) {
      if ((key >> 16u) == static_cast<std::uint32_t>(kind) && (key & 0xFFFFu) < INTERFACE_REGISTERS) {
        registers.set(key & 0xFFFFu);
      }
    }
    return registers;
  };
  auto seeds_of = [&](const std::bitset<INTERFACE_REGISTERS>& outputs) {
    std::unordered_set<std::uint32_t> seeds;
    for (std::uint32_t index = 0u; index < INTERFACE_REGISTERS; ++index) {
      if (outputs.test(index)) {
        seeds.insert(register_key(Kind::OUTPUT, index));
      }
    }
    return seeds;
  };
  // From the domain shader's position back: its control points and patch constants, the hull shader's join phase and
  // control point phase, then the vertex shader's outputs and inputs.
  std::bitset<INTERFACE_REGISTERS> domain_inputs;
  std::bitset<INTERFACE_REGISTERS> patch_constants;
  std::bitset<INTERFACE_REGISTERS> control_point_outputs;
  std::bitset<INTERFACE_REGISTERS> hull_inputs;
  std::bitset<INTERFACE_REGISTERS> vertex_inputs;
  if (supported) {
    const std::unordered_set<std::uint32_t> domain_needed = slice(domain, domain.sections[0], {register_key(Kind::OUTPUT, domain.position_register)});
    domain_inputs = registers_of(domain_needed, Kind::INPUT);
    patch_constants = registers_of(domain_needed, Kind::PATCH_CONSTANT_INPUT);
    control_point_outputs = domain_inputs;
    if (patch_constants.any()) {
      supported = join_phase != nullptr;
      if (supported) {
        const std::unordered_set<std::uint32_t> join_needed = slice(hull, *join_phase, seeds_of(patch_constants));
        control_point_outputs |= registers_of(join_needed, Kind::CONTROL_POINT_OUTPUT);
        hull_inputs = registers_of(join_needed, Kind::INPUT);
      }
    }
  }
  if (supported) {
    hull_inputs |= registers_of(slice(hull, *control_point_phase, seeds_of(control_point_outputs)), Kind::INPUT);
    vertex_inputs = registers_of(slice(vertex, vertex.sections[0], seeds_of(hull_inputs)), Kind::INPUT) & ~vertex.system_inputs;
  }

  // Last frame's copies of the registers crossing an interface go to registers no signature on either side uses.
  using RegisterMap = std::array<std::uint32_t, INTERFACE_REGISTERS>;
  auto allocate = [&](const std::bitset<INTERFACE_REGISTERS>& registers, std::initializer_list<std::span<const std::uint32_t>> signatures, RegisterMap* map) {
    map->fill(NO_REGISTER);
    std::uint32_t next = 0u;
    for (const std::span<const std::uint32_t> signature : signatures) {
      for (std::uint32_t e = 0u; signature.size() >= 4u && e < signature[2]; ++e) {
        next = std::max(next, signature[4u + e * 6u + 4u] + 1u);
      }
    }
    for (std::uint32_t index = 0u; index < INTERFACE_REGISTERS; ++index) {
      if (!registers.test(index)) continue;
      if (next >= INTERFACE_REGISTERS) {
        supported = false;
        return;
      }
      (*map)[index] = next++;
    }
  };
  RegisterMap vertex_input_map = {};
  RegisterMap vertex_output_map = {};
  RegisterMap control_point_map = {};
  RegisterMap patch_constant_map = {};
  allocate(vertex_inputs, {dxbc::FindChunk(vertex.tokens, dxbc::ISGN_FOURCC)}, &vertex_input_map);
  allocate(hull_inputs, {dxbc::FindChunk(vertex.tokens, dxbc::OSGN_FOURCC), dxbc::FindChunk(hull.tokens, dxbc::ISGN_FOURCC)}, &vertex_output_map);
  allocate(control_point_outputs, {dxbc::FindChunk(hull.tokens, dxbc::OSGN_FOURCC), dxbc::FindChunk(domain.tokens, dxbc::ISGN_FOURCC)}, &control_point_map);
  allocate(patch_constants, {dxbc::FindChunk(hull.tokens, dxbc::PCSG_FOURCC), dxbc::FindChunk(domain.tokens, dxbc::PCSG_FOURCC)}, &patch_constant_map);
  for (std::size_t stage = 0u; stage < programs.size(); ++stage) {
    pipeline.previous_slots[stage].fill(VelocityPipeline::NO_SLOT);
    std::size_t free_slot = 0u;
    for (std::size_t slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
      if (!programs[stage].read_slots[slot]) continue;
      while (free_slot < VERTEX_CONSTANT_SLOTS && programs[stage].read_slots[free_slot]) {
        ++free_slot;
      }
      if (free_slot == VERTEX_CONSTANT_SLOTS) {
        supported = false;
        break;
      }
      pipeline.previous_slots[stage][slot] = static_cast<std::uint8_t>(free_slot++);
    }
  }

  // Each section's registers: inputs, last frame's control point outputs (a join phase's), patch constant inputs and
  // outputs, each by its map (unmapped ones keep their register in last frame's body: nothing needed reads them).
  struct Maps {
    const RegisterMap* inputs = nullptr;
    const RegisterMap* control_point_outputs = nullptr;
    const RegisterMap* patch_constants = nullptr;
    const RegisterMap* outputs = nullptr;
  };
  // How an operand is rewritten: for last frame's body (temps moved, registers mapped, last frame's constant buffer
  // slots, outputs nothing needs written to an unused temp), or for the domain shader's own body (outputs other than
  // the position to the unused temp).
  struct Rewrite {
    bool previous = false;
    std::uint32_t temp_offset = 0u;
    std::uint32_t indexable_offset = 0u;
    std::uint32_t unused_temp = 0u;
    std::uint32_t position_output = 0u;
    Maps maps;
    const std::array<std::uint8_t, VERTEX_CONSTANT_SLOTS>* slots = nullptr;
  };
  auto rewrite_operand = [&](std::vector<std::uint32_t>* code, std::size_t operand, bool domain_stage, const Rewrite& rewrite) {
    return dxbc::WalkOperand(*code, operand, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
      const std::uint32_t dimension = ((*code)[position] >> 20u) & 3u;
      const Kind kind = kind_of(dxbc::OperandType(*code, position));
      const bool register_index = (kind == Kind::INDEXABLE_TEMP ? index == 0u : index + 1u == dimension);
      auto map_register = [&](const RegisterMap* map) {
        if (rewrite.previous && map != nullptr && immediate != SIZE_MAX && (*code)[immediate] < INTERFACE_REGISTERS && (*map)[(*code)[immediate]] != NO_REGISTER) {
          (*code)[immediate] = (*map)[(*code)[immediate]];
        }
      };
      // An output nothing needs (or, in the domain shader, any output but the position) goes to the unused temp.
      auto to_unused_temp = [&]() {
        if (immediate == SIZE_MAX || dimension != 1u) {
          supported = false;
          return;
        }
        (*code)[position] &= ~(0xFFu << 12u);
        (*code)[immediate] = rewrite.unused_temp;
      };
      if (dxbc::OperandType(*code, position) == dxbc::CONSTANT_BUFFER_OPERAND) {
        if (rewrite.previous && index == 0u && immediate != SIZE_MAX && (*code)[immediate] < VERTEX_CONSTANT_SLOTS) {
          (*code)[immediate] = (*rewrite.slots)[(*code)[immediate]];
        }
        return;
      }
      if (!register_index) return;
      switch (kind) {
        case Kind::TEMP:
          if (rewrite.previous && immediate != SIZE_MAX) {
            (*code)[immediate] += rewrite.temp_offset;
          }
          break;
        case Kind::INDEXABLE_TEMP:
          if (rewrite.previous && immediate != SIZE_MAX) {
            (*code)[immediate] += rewrite.indexable_offset;
          }
          break;
        case Kind::INPUT:
          map_register(rewrite.maps.inputs);
          break;
        case Kind::CONTROL_POINT_OUTPUT:
          map_register(rewrite.maps.control_point_outputs);
          break;
        case Kind::PATCH_CONSTANT_INPUT:
          map_register(rewrite.maps.patch_constants);
          break;
        case Kind::OUTPUT:
          if (domain_stage) {
            if (immediate != SIZE_MAX && (*code)[immediate] == domain.position_register) {
              (*code)[immediate] = rewrite.position_output;
            } else {
              to_unused_temp();
            }
          } else if (rewrite.previous) {
            if (immediate != SIZE_MAX && (*code)[immediate] < INTERFACE_REGISTERS && (*rewrite.maps.outputs)[(*code)[immediate]] != NO_REGISTER) {
              (*code)[immediate] = (*rewrite.maps.outputs)[(*code)[immediate]];
            } else {
              to_unused_temp();
            }
          }
          break;
        default:
          break;
      }
    });
  };

  // A signature with a copy of each element whose register the map moves: named with the prefix and its name, at the
  // mapped register, without a system value.
  auto previous_signature = [&](std::span<const std::uint32_t> chunk, const RegisterMap& map) {
    constexpr std::size_t ELEMENT_TOKENS = 6u;
    // Elements and strings are addressed from the chunk's data, after its fourcc and size.
    const std::span<const std::uint32_t> data = chunk.subspan(2u);
    const auto* data_bytes = reinterpret_cast<const char*>(data.data());
    struct Element {
      std::string name;
      std::array<std::uint32_t, ELEMENT_TOKENS> tokens;
    };
    std::vector<Element> elements;
    for (std::uint32_t e = 0u; e < data[0]; ++e) {
      Element& element = elements.emplace_back();
      std::copy_n(data.begin() + 2 + static_cast<std::ptrdiff_t>(e * ELEMENT_TOKENS), ELEMENT_TOKENS, element.tokens.begin());
      element.name = data_bytes + element.tokens[0];
    }
    for (std::size_t e = 0u, count = elements.size(); e < count; ++e) {
      const std::uint32_t index = elements[e].tokens[4];
      if (index >= INTERFACE_REGISTERS || map[index] == NO_REGISTER) continue;
      Element copy = elements[e];
      copy.name = std::string(VELOCITY_SEMANTIC_PREFIX) + copy.name;
      copy.tokens[2] = 0u;
      copy.tokens[4] = map[index];
      elements.push_back(std::move(copy));
    }
    std::vector<std::uint32_t> signature = {chunk[0], 0u, static_cast<std::uint32_t>(elements.size()), 8u};
    std::string strings;
    const std::size_t strings_offset = 8u + elements.size() * ELEMENT_TOKENS * sizeof(std::uint32_t);
    for (Element& element : elements) {
      element.tokens[0] = static_cast<std::uint32_t>(strings_offset + strings.size());
      strings += element.name;
      strings.push_back('\0');
      signature.insert(signature.end(), element.tokens.begin(), element.tokens.end());
    }
    strings.resize((strings.size() + 3u) & ~std::size_t{3u}, '\0');
    const std::size_t strings_start = signature.size();
    signature.resize(strings_start + strings.size() / sizeof(std::uint32_t));
    std::memcpy(signature.data() + strings_start, strings.data(), strings.size());
    signature[1] = static_cast<std::uint32_t>((signature.size() - 2u) * sizeof(std::uint32_t));
    return signature;
  };

  // The copy of a program: per section, its declarations with those of last frame's registers added after the last
  // of their kind, the game's body (the domain shader's with its outputs redirected), then last frame's.
  auto build = [&](std::size_t stage, const std::array<Maps, 3>& section_maps, const std::array<RegisterMap, 3>& signature_maps) {
    const Program& program = programs[stage];
    const bool domain_stage = stage == 2u;
    std::vector<std::uint32_t> emitted = {program.code[2], 0u};
    auto emit = [&](std::span<const std::uint32_t> code) { emitted.insert(emitted.end(), code.begin(), code.end()); };
    auto tokens_of = [&](const Instruction& instruction) {
      const std::span<const std::uint32_t> code = program.code.subspan(instruction.start, instruction.length);
      return std::vector<std::uint32_t>(code.begin(), code.end());
    };
    for (std::size_t s = 0u; s < program.sections.size(); ++s) {
      const Section& section = program.sections[s];
      const std::uint32_t first_opcode = program.instructions[section.first].opcode;
      // The section's maps: a hull shader's control point phase, join phase, or the program itself.
      std::size_t map_index = 0u;
      if (first_opcode == HS_JOIN_PHASE_OPCODE) {
        map_index = 2u;
      } else if (first_opcode == HS_CONTROL_POINT_PHASE_OPCODE) {
        map_index = 1u;
      }
      const Maps& maps = section_maps[map_index];
      // A join phase none of whose patch constants last frame's position needs stays as it is.
      const bool copies_body = section.body < section.end && !(first_opcode == HS_JOIN_PHASE_OPCODE && patch_constants.none());
      std::uint32_t temps = 0u;
      bool declares_temps = false;
      std::uint32_t indexable_temps = 0u;
      for (std::size_t i = section.first; i < section.body; ++i) {
        const Instruction& instruction = program.instructions[i];
        if (instruction.opcode == DCL_TEMPS_OPCODE) {
          temps = program.code[instruction.start + 1u];
          declares_temps = true;
        } else if (instruction.opcode == DCL_INDEXABLE_TEMP_OPCODE) {
          indexable_temps = std::max(indexable_temps, program.code[instruction.start + 1u] + 1u);
        }
      }
      const Rewrite previous = {.previous = true, .temp_offset = temps, .indexable_offset = indexable_temps, .unused_temp = 2u * temps, .position_output = 2u, .maps = maps, .slots = &pipeline.previous_slots[stage]};
      // A declaration's copy for last frame's registers, or nothing for one that declares none of them.
      auto previous_declaration = [&](const Instruction& instruction) -> std::vector<std::uint32_t> {
        std::vector<std::uint32_t> code = tokens_of(instruction);
        switch (instruction.opcode) {
          case DCL_CONSTANT_BUFFER_OPCODE:
            code[2] = pipeline.previous_slots[stage][code[2]];
            return code;
          case DCL_INDEXABLE_TEMP_OPCODE:
            code[1] += indexable_temps;
            return code;
          case DCL_INPUT_OPCODE:
          case DCL_INPUT_SIV_OPCODE:
          case DCL_OUTPUT_OPCODE:
          case DCL_OUTPUT_SIV_OPCODE:
          case DCL_INDEX_RANGE_OPCODE:
            break;
          default:
            return {};
        }
        const Kind kind = kind_of(dxbc::OperandType(code, 1u));
        const RegisterMap* map = nullptr;
        switch (kind) {
          case Kind::INPUT:
            map = maps.inputs;
            break;
          case Kind::CONTROL_POINT_OUTPUT:
            map = maps.control_point_outputs;
            break;
          case Kind::PATCH_CONSTANT_INPUT:
            map = maps.patch_constants;
            break;
          case Kind::OUTPUT:
            map = (domain_stage ? nullptr : maps.outputs);
            break;
          default:
            break;
        }
        std::uint32_t declared = NO_REGISTER;
        dxbc::WalkOperand(code, 1u, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
          if (position == 1u && index + 1u == ((code[1] >> 20u) & 3u) && immediate != SIZE_MAX) {
            declared = code[immediate];
          }
        });
        if (map == nullptr || declared >= INTERFACE_REGISTERS || (*map)[declared] == NO_REGISTER) return {};
        // A range of registers would have to move as a whole.
        if (instruction.opcode == DCL_INDEX_RANGE_OPCODE) {
          supported = false;
          return {};
        }
        const std::size_t operand_length = rewrite_operand(&code, 1u, false, previous);
        // A system value's copy is a plain input or output.
        const std::uint32_t plain = (instruction.opcode <= DCL_INPUT_SIV_OPCODE ? DCL_INPUT_OPCODE : DCL_OUTPUT_OPCODE);
        code.resize(1u + operand_length);
        code[0] = (code[0] & ~(0x7FFu | (0x7Fu << 24u))) | plain | (static_cast<std::uint32_t>(code.size()) << 24u);
        return code;
      };
      // The last declaration of each kind, after which last frame's copies of that kind go.
      auto kind_of_declaration = [](std::uint32_t opcode) -> int {
        if (opcode == DCL_CONSTANT_BUFFER_OPCODE) return 0;
        if (opcode == DCL_INDEXABLE_TEMP_OPCODE) return 1;
        if (opcode >= DCL_INPUT_OPCODE && opcode <= DCL_INPUT_SIV_OPCODE) return 2;
        if (opcode >= DCL_OUTPUT_OPCODE && opcode <= DCL_OUTPUT_SIV_OPCODE) return 3;
        if (opcode == DCL_INDEX_RANGE_OPCODE) return 4;
        return -1;
      };
      std::array<std::size_t, 5> last_of_kind;
      last_of_kind.fill(SIZE_MAX);
      for (std::size_t i = section.first; i < section.body; ++i) {
        if (const int kind = kind_of_declaration(program.instructions[i].opcode); kind >= 0) {
          last_of_kind[static_cast<std::size_t>(kind)] = i;
        }
      }
      if (copies_body && domain_stage && !declares_temps) {
        supported = false;
      }
      for (std::size_t i = section.first; i < section.body; ++i) {
        const Instruction& instruction = program.instructions[i];
        const int kind = kind_of_declaration(instruction.opcode);
        if (instruction.opcode == DCL_TEMPS_OPCODE && copies_body) {
          // The game's temps, last frame's, and the unused one.
          emit(std::array<std::uint32_t, 2>{program.code[instruction.start], 2u * temps + 1u});
        } else if (domain_stage && kind == 3) {
          // dcl_output_siv o0.xyzw, position; dcl_output o1.xyzw; dcl_output o2.xyzw.
          if (i == last_of_kind[3]) {
            emit(std::array<std::uint32_t, 10>{0x04000067u, 0x001020F2u, 0u, POSITION_NAME, 0x03000065u, 0x001020F2u, 1u, 0x03000065u, 0x001020F2u, 2u});
          }
        } else {
          emit(tokens_of(instruction));
        }
        if (kind < 0 || i != last_of_kind[static_cast<std::size_t>(kind)] || (!copies_body && kind != 0)) continue;
        for (std::size_t j = section.first; j <= i; ++j) {
          if (kind_of_declaration(program.instructions[j].opcode) == kind) {
            emit(previous_declaration(program.instructions[j]));
          }
        }
      }
      if (section.body == section.end) continue;
      const auto body = std::span(program.instructions).subspan(section.body, section.end - section.body - 1u);
      for (const Instruction& instruction : body) {
        if (!domain_stage) {
          emit(tokens_of(instruction));
          continue;
        }
        std::vector<std::uint32_t> current = tokens_of(instruction);
        const std::size_t first_operand = dxbc::SkipExtended(current, 0u);
        const bool writes_position = destinations(instruction.opcode) > 0u && dxbc::OperandType(current, first_operand) == dxbc::OUTPUT_OPERAND
                                     && current[dxbc::SkipExtended(current, first_operand)] == domain.position_register;
        for (std::size_t t = first_operand; t < current.size();) {
          t += rewrite_operand(&current, t, true, {.unused_temp = 2u * temps, .position_output = 0u});
        }
        emit(current);
        if (writes_position) {
          // The same value as this frame's clip position; an instruction with two destinations would write its other one
          // twice.
          supported = supported && destinations(instruction.opcode) == 1u;
          std::vector<std::uint32_t> clip = tokens_of(instruction);
          for (std::size_t t = first_operand; t < clip.size();) {
            t += rewrite_operand(&clip, t, true, {.unused_temp = 2u * temps, .position_output = 1u});
          }
          emit(clip);
        }
      }
      if (copies_body) {
        for (const Instruction& instruction : body) {
          std::vector<std::uint32_t> code = tokens_of(instruction);
          for (std::size_t t = dxbc::SkipExtended(code, 0u); t < code.size();) {
            t += rewrite_operand(&code, t, domain_stage, previous);
          }
          emit(code);
        }
      }
      emit(tokens_of(program.instructions[section.end - 1u]));
    }
    emitted[1] = static_cast<std::uint32_t>(emitted.size());
    std::vector<std::uint32_t> program_chunk = {program.code[0], static_cast<std::uint32_t>(emitted.size() * sizeof(std::uint32_t))};
    program_chunk.insert(program_chunk.end(), emitted.begin(), emitted.end());
    std::vector<std::vector<std::uint32_t>> rebuilt;
    // The chunks below point into it.
    rebuilt.reserve(program.tokens[7]);
    std::vector<std::span<const std::uint32_t>> chunks;
    for (std::uint32_t chunk = 0u; chunk < program.tokens[7]; ++chunk) {
      const std::size_t start = program.tokens[8u + chunk] / sizeof(std::uint32_t);
      const std::span<const std::uint32_t> game_chunk = program.tokens.subspan(start, 2u + program.tokens[start + 1u] / sizeof(std::uint32_t));
      switch (game_chunk[0]) {
        case dxbc::SHEX_FOURCC:
        case dxbc::SHDR_FOURCC:
          chunks.emplace_back(program_chunk);
          break;
        case dxbc::ISGN_FOURCC:
          chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[0])));
          break;
        case dxbc::OSGN_FOURCC:
          if (domain_stage) {
            // SV_Position, this frame's clip position and last frame's, as the motion vertex shader writes them.
            chunks.push_back(dxbc::FindChunk(std::span(reinterpret_cast<const std::uint32_t*>(__upscaling_motion_vertex.data()), __upscaling_motion_vertex.size() / sizeof(std::uint32_t)),
                                             dxbc::OSGN_FOURCC));
          } else {
            chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[1])));
          }
          break;
        case dxbc::PCSG_FOURCC:
          chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[2])));
          break;
        default:
          chunks.push_back(game_chunk);
          break;
      }
    }
    return dxbc::BuildContainer(chunks);
  };
  std::array<std::vector<std::uint8_t>, 3> velocity_codes;
  if (supported) {
    const RegisterMap none = [] {
      RegisterMap map = {};
      map.fill(UINT32_MAX);
      return map;
    }();
    velocity_codes[0] = build(0u, {Maps{.inputs = &vertex_input_map, .outputs = &vertex_output_map}, Maps{}, Maps{}}, {vertex_input_map, vertex_output_map, none});
    velocity_codes[1] = build(1u, {Maps{}, Maps{.inputs = &vertex_output_map, .outputs = &control_point_map}, Maps{.inputs = &vertex_output_map, .control_point_outputs = &control_point_map, .outputs = &patch_constant_map}},
                              {vertex_output_map, control_point_map, patch_constant_map});
    velocity_codes[2] = build(2u, {Maps{.inputs = &control_point_map, .patch_constants = &patch_constant_map}, Maps{}, Maps{}}, {control_point_map, none, patch_constant_map});
  }
  if (supported) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    const std::array<HRESULT, 3> results = {
        device->CreateVertexShader(velocity_codes[0].data(), velocity_codes[0].size(), nullptr, &pipeline.vertex_shader),
        device->CreateHullShader(velocity_codes[1].data(), velocity_codes[1].size(), nullptr, &pipeline.hull_shader),
        device->CreateDomainShader(velocity_codes[2].data(), velocity_codes[2].size(), nullptr, &pipeline.domain_shader),
    };
    device->Release();
    for (HRESULT result : results) {
      if (FAILED(result)) {
        WarnOnce("cannot create a velocity copy of a tessellated draw's shaders; its draws keep the camera's motion", result);
      }
    }
    pipeline.vertex_code = std::move(velocity_codes[0]);
  }
#ifndef NDEBUG
  if (!supported) {
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac velocity copies: VS 0x{:08X} HS 0x{:08X} DS 0x{:08X} do not fit; their draws keep the camera's motion", vertex_shader,
                                      hull_shader_hash, domain_shader_hash)
                              .c_str());
  }
#endif
  return &pipeline;
}

// Issues a moving draw (skinned, CPU-animated, a moved or shader-animated static mesh) and streams out its positions for
// its motion or mask. True when it issued the draw, so the original is skipped.
// The pipeline state MarkCharacter bound and kept for a captured draw, and the constants and streams it chose as last
// frame's: what RecordOrDrawMotion binds, draws and gives back.
struct CaptureBindings {
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* depth_view = nullptr;
  int control_points = 0;
  ID3D11HullShader* hull_shader = nullptr;
  ID3D11DomainShader* domain_shader = nullptr;
  bool takes_mask = false;
  UINT instance_vertices = 0u;
#ifndef NDEBUG
  bool cpu_replayed_counted = false;
#endif
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_constants = {};
  // A tessellated draw's hull and domain shader constants, whose last frame's copies its velocity copies read.
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_hull_constants = {};
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_domain_constants = {};
  std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> current_vertex_buffers = {};
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_strides = {};
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_offsets = {};
  CapturedConstants* captured = nullptr;
  bool keeps_data = false;
  UINT required_bytes = 0u;
  bool has_previous = false;
  // A skinned draw without its own last frame streams out last frame's shape from the engine's bones before its own.
  bool replays_previous = false;
#ifndef NDEBUG
  // The shadow replay's source when this draw, with its own last frame, also streams out last frame's shape from
  // engine data, for the comparison at the start of a later player render.
  std::optional<std::size_t> shadow_source;
#endif
  const FamilyView* current_view = nullptr;
  const FamilyView* previous_view = nullptr;
  bool views_kept = false;
  std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_buffers = {};
  std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> replayed_streams = {};
  const std::shared_ptr<const PoolLastFrame>* instanced_last_frame = nullptr;
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_offsets = {};
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_strides = {};
  const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>* previous_vertex_constants = nullptr;
  const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>* previous_hull_constants = nullptr;
  const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>* previous_domain_constants = nullptr;
  // The vertex shader constants a rigid or skinned replay reads as last frame's: a shader-animated draw's material rows,
  // slot 10 of any (null: this frame's).
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> replayed_material_constants = {};
};

// What RecordOrDrawMotion did with a captured draw.
struct RecordedMotion {
  // Its motion or mask joined the batch drawn at the end of the frame.
  bool batched = false;
#ifndef NDEBUG
  // It drew or queued its mask without motion.
  bool masked_without_motion = false;
#endif
};

// Draws a tessellated draw's motion or mask now against the depth it wrote; streams out another captured draw's
// positions and queues its motion or mask in the batch drawn at the end of the frame.
[[nodiscard]] static RecordedMotion RecordOrDrawMotion(reshade::api::command_list* cmd_list, ID3D11DeviceContext* context, ID3D11Device* device, const DrawArguments& draw,
                                                       const StreamWrite& index_write, const MarkedDraw& marked, CaptureBindings* bindings) {
  RecordedMotion recorded = {};
  D3D11_VIEWPORT viewport = {};
  UINT viewport_count = 1u;
  context->RSGetViewports(&viewport_count, &viewport);
  D3D11_RASTERIZER_DESC motion_rasterizer_desc = {.FillMode = D3D11_FILL_SOLID, .CullMode = D3D11_CULL_BACK, .DepthClipEnable = TRUE};
  ID3D11RasterizerState* game_rasterizer_state = nullptr;
  context->RSGetState(&game_rasterizer_state);
  if (game_rasterizer_state != nullptr) {
    game_rasterizer_state->GetDesc(&motion_rasterizer_desc);
    game_rasterizer_state->Release();
  }
  motion_rasterizer_desc.CullMode = D3D11_CULL_NONE;
  motion_rasterizer_desc.ScissorEnable = FALSE;

  // A tessellated draw draws its motion now with its velocity copies, against the depth it just wrote: their SV_Position
  // is the game's, tessellated alike, and last frame's shape comes from last frame's constants and streams, bound where
  // the copies read them. Without last frame's, it marks its mask only. The check before the upscaler clears it where a
  // later draw hid it, against the read-only view made here: without one, nothing is drawn.
  ID3D11DepthStencilView* const read_only_depth_view = (marked.tessellated && (bindings->has_previous || bindings->takes_mask) ? ReadOnlyDepthView(context, bindings->depth_view) : nullptr);
  if (read_only_depth_view != nullptr && resolve_state.composite_vertex_shader != nullptr) {
    ID3D11InputLayout* game_layout = nullptr;
    context->IAGetInputLayout(&game_layout);
    // Velocity input layouts by the game's elements and the vertex shader copy.
    std::uint64_t layout_key = FNV1A_OFFSET_BASIS;
    layout_key = Fnv1a(layout_key, reinterpret_cast<std::uintptr_t>(marked.velocity_pipeline->vertex_shader));
    bool known_layout = false;
    input_layout_elements.if_contains(reinterpret_cast<std::uintptr_t>(game_layout), [&](const auto& entry) {
      const auto& [layout, elements] = entry;
      known_layout = true;
      for (const D3D11_INPUT_ELEMENT_DESC& element : elements) {
        for (std::uint64_t value : {static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(element.SemanticName)), static_cast<std::uint64_t>(element.SemanticIndex),
                                    static_cast<std::uint64_t>(element.Format), static_cast<std::uint64_t>(element.InputSlot), static_cast<std::uint64_t>(element.AlignedByteOffset),
                                    static_cast<std::uint64_t>(element.InputSlotClass), static_cast<std::uint64_t>(element.InstanceDataStepRate)}) {
          layout_key = Fnv1a(layout_key, value);
        }
      }
    });
    ID3D11InputLayout* velocity_layout = nullptr;
    if (const auto found = resolve_state.velocity_input_layouts.find(layout_key); found != resolve_state.velocity_input_layouts.end()) {
      const auto& [key, layout] = *found;
      velocity_layout = layout;
    } else if (known_layout) {
      std::vector<D3D11_INPUT_ELEMENT_DESC> elements;
      input_layout_elements.if_contains(reinterpret_cast<std::uintptr_t>(game_layout), [&](const auto& entry) {
        const auto& [layout, game_elements] = entry;
        elements = game_elements;
      });
      const std::vector<std::uint8_t>& vertex_code = marked.velocity_pipeline->vertex_code;
      if (const HRESULT result = device->CreateInputLayout(elements.data(), static_cast<UINT>(elements.size()), vertex_code.data(), vertex_code.size(), &velocity_layout);
          FAILED(result)) {
        WarnOnce("cannot create a velocity input layout; draws with that layout keep the camera's motion", result);
      }
      // A failed layout is stored as null, not tried again.
      resolve_state.velocity_input_layouts.emplace(layout_key, velocity_layout);
    }
    if (velocity_layout != nullptr) {
      std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> saved_previous_streams = {};
      std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> saved_previous_strides = {};
      std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> saved_previous_offsets = {};
      context->IAGetVertexBuffers(PREVIOUS_VERTEX_BUFFER_SLOT, CAPTURED_VERTEX_BUFFER_SLOTS, saved_previous_streams.data(), saved_previous_strides.data(), saved_previous_offsets.data());
      ID3D11VertexShader* saved_vertex_shader = nullptr;
      context->VSGetShader(&saved_vertex_shader, nullptr, nullptr);
      ID3D11GeometryShader* saved_geometry_shader = nullptr;
      context->GSGetShader(&saved_geometry_shader, nullptr, nullptr);
      ID3D11PixelShader* saved_pixel_shader = nullptr;
      context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
      ID3D11Buffer* saved_pixel_constants_b1 = nullptr;
      context->PSGetConstantBuffers(1u, 1u, &saved_pixel_constants_b1);
      ID3D11Buffer* saved_pixel_constants_b11 = nullptr;
      context->PSGetConstantBuffers(11u, 1u, &saved_pixel_constants_b11);
      ID3D11Buffer* saved_pixel_constants_b12 = nullptr;
      context->PSGetConstantBuffers(12u, 1u, &saved_pixel_constants_b12);
      ID3D11DepthStencilState* saved_depth_state = nullptr;
      UINT saved_stencil_ref = 0u;
      context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);
      ID3D11BlendState* saved_blend_state = nullptr;
      std::array<float, 4> saved_blend_factor = {};
      UINT saved_sample_mask = 0u;
      context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);

      context->IASetInputLayout(velocity_layout);
      context->IASetVertexBuffers(PREVIOUS_VERTEX_BUFFER_SLOT, CAPTURED_VERTEX_BUFFER_SLOTS, bindings->previous_vertex_buffers.data(), bindings->previous_vertex_strides.data(), bindings->previous_vertex_offsets.data());
      // Each stage's constant buffers, with last frame's copies (this frame's for a mask) at the copy's slots.
      auto bind_constants = [&](std::size_t stage, const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& current,
                                const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& previous, auto set_constant_buffers) {
        std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> bound = current;
        for (std::size_t slot = 0u; slot < bound.size(); ++slot) {
          if (const std::uint8_t previous_slot = marked.velocity_pipeline->previous_slots[stage][slot]; previous_slot != VelocityPipeline::NO_SLOT) {
            bound[previous_slot] = (bindings->has_previous ? previous[slot] : current[slot]);
          }
        }
        (context->*set_constant_buffers)(0u, VERTEX_CONSTANT_SLOTS, bound.data());
      };
      bind_constants(0u, bindings->current_constants, *bindings->previous_vertex_constants, &ID3D11DeviceContext::VSSetConstantBuffers);
      bind_constants(1u, bindings->current_hull_constants, *bindings->previous_hull_constants, &ID3D11DeviceContext::HSSetConstantBuffers);
      bind_constants(2u, bindings->current_domain_constants, *bindings->previous_domain_constants, &ID3D11DeviceContext::DSSetConstantBuffers);
      context->VSSetShader(marked.velocity_pipeline->vertex_shader, nullptr, 0u);
      context->HSSetShader(marked.velocity_pipeline->hull_shader, nullptr, 0u);
      context->DSSetShader(marked.velocity_pipeline->domain_shader, nullptr, 0u);
      context->GSSetShader(nullptr, nullptr, 0u);
      context->PSSetShader((bindings->has_previous ? resolve_state.velocity_pixel_shader : resolve_state.batched_mask_shader), nullptr, 0u);
      // Each frame's view buffer of the draw's family and both frames' jitter (a mask reads none).
      ID3D11Buffer* const pass_view = (bindings->views_kept ? bindings->current_view->view : nullptr);
      ID3D11Buffer* const pass_previous_view = (bindings->views_kept ? bindings->previous_view->view : nullptr);
      context->PSSetConstantBuffers(1u, 1u, &pass_view);
      context->PSSetConstantBuffers(11u, 1u, &pass_previous_view);
      context->PSSetConstantBuffers(12u, 1u, &resolve_state.jitter_buffer);
      const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
      context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), read_only_depth_view);
      context->OMSetDepthStencilState(resolve_state.character_mask_depth_state, 0u);
      context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
      IssueDraw(context, draw);
#ifndef NDEBUG
      ++resolve_state.draw_bracket.character_draws[marked.vertex_shader];
#endif

      context->IASetInputLayout(game_layout);
      context->IASetVertexBuffers(PREVIOUS_VERTEX_BUFFER_SLOT, CAPTURED_VERTEX_BUFFER_SLOTS, saved_previous_streams.data(), saved_previous_strides.data(), saved_previous_offsets.data());
      context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings->current_constants.data());
      context->HSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings->current_hull_constants.data());
      context->DSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings->current_domain_constants.data());
      context->VSSetShader(saved_vertex_shader, nullptr, 0u);
      context->HSSetShader(bindings->hull_shader, nullptr, 0u);
      context->DSSetShader(bindings->domain_shader, nullptr, 0u);
      context->GSSetShader(saved_geometry_shader, nullptr, 0u);
      context->PSSetShader(saved_pixel_shader, nullptr, 0u);
      context->PSSetConstantBuffers(1u, 1u, &saved_pixel_constants_b1);
      context->PSSetConstantBuffers(11u, 1u, &saved_pixel_constants_b11);
      context->PSSetConstantBuffers(12u, 1u, &saved_pixel_constants_b12);
      context->OMSetRenderTargets(static_cast<UINT>(bindings->saved_render_targets.size()), bindings->saved_render_targets.data(), bindings->depth_view);
      context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
      context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
      for (ID3D11Buffer* saved : saved_previous_streams) {
        if (saved != nullptr) {
          saved->Release();
        }
      }
      for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_vertex_shader, saved_geometry_shader, saved_pixel_shader, saved_pixel_constants_b1,
                                                              saved_pixel_constants_b11, saved_pixel_constants_b12, saved_depth_state, saved_blend_state}) {
        if (saved != nullptr) {
          saved->Release();
        }
      }
      NoteCheckedDepthView(bindings->depth_view);
      if (bindings->has_previous) {
        ++resolve_state.motion_draws;
      } else {
        ++resolve_state.motion_fallbacks;
#ifndef NDEBUG
        recorded.masked_without_motion = true;
#endif
      }
    }
    if (game_layout != nullptr) {
      game_layout->Release();
    }
#ifndef NDEBUG
    ++resolve_state.tessellated_captures;
    ++resolve_state.tessellated_frame_captures;
    const std::uint32_t pixel_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader);
    std::uint64_t shaders_key = FNV1A_OFFSET_BASIS;
    for (std::uint64_t hash : {marked.vertex_shader, marked.hull_shader_hash, marked.domain_shader_hash, pixel_shader}) {
      shaders_key = Fnv1a(shaders_key, hash);
    }
    TessellatedDrawLog& logged = resolve_state.tessellated_draws[shaders_key];
    logged.vertex_shader = marked.vertex_shader;
    logged.hull_shader = marked.hull_shader_hash;
    logged.domain_shader = marked.domain_shader_hash;
    logged.pixel_shader = pixel_shader;
    if (marked.skinned) {
      logged.moves = "skinned";
    } else if (marked.cpu_built) {
      logged.moves = "CPU-built";
    } else if (marked.mesh_route != MeshRoute::ANIMATED_IN_ORDER) {
      logged.moves = "moved static mesh";
    } else {
      logged.moves = "shader-animated material";
    }
    ++logged.captures;
    logged.with_motion += (velocity_layout != nullptr && bindings->has_previous ? 1u : 0u);
    logged.max_patches = std::max(logged.max_patches, draw.count / static_cast<UINT>(bindings->control_points));
    if (std::vector<UINT>& counts = logged.draw_counts[draw.indexed ? 1u : 0u]; std::ranges::find(counts, draw.count) == counts.end()) {
      counts.push_back(draw.count);
    }
#endif
  }

  // A draw keeping its data streams this frame's positions into the buffer that does not hold last frame's.
  ID3D11Buffer** current_positions = &bindings->captured->positions[1u - bindings->captured->latest_positions];
  if (!marked.tessellated && bindings->keeps_data) {
    D3D11_BUFFER_DESC positions_desc = {};
    if (*current_positions != nullptr) {
      (*current_positions)->GetDesc(&positions_desc);
    }
    if (*current_positions != nullptr && positions_desc.ByteWidth != bindings->required_bytes) {
      (*current_positions)->Release();
      *current_positions = nullptr;
    }
    if (*current_positions == nullptr) {
      const D3D11_BUFFER_DESC kept_desc = {
          .ByteWidth = bindings->required_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
      if (const HRESULT result = device->CreateBuffer(&kept_desc, nullptr, current_positions); FAILED(result)) {
        WarnOnce("cannot create a moving object's position buffer; it keeps the camera's motion, or takes the mask where its draws take one", result);
      }
    }
  }
  // A draw keeping nothing that takes the mask streams this frame's positions into a buffer of the frame's pool, so its
  // mask joins the batch.
  bool pooled = false;
  if (!marked.tessellated && !bindings->keeps_data && bindings->takes_mask) {
    // The smallest free buffer that fits, else the next free one remade larger: a large mesh's buffer follows it through
    // the draw order.
    constexpr UINT MIN_POOL_BYTES = 16u << 10u;
    std::vector<ID3D11Buffer*>& pool = resolve_state.mask_positions;
    const std::size_t taken = resolve_state.mask_positions_used;
    std::size_t fitting = pool.size();
    UINT fitting_bytes = UINT_MAX;
    for (std::size_t slot = taken; slot < pool.size(); ++slot) {
      if (pool[slot] == nullptr) continue;
      D3D11_BUFFER_DESC positions_desc = {};
      pool[slot]->GetDesc(&positions_desc);
      if (positions_desc.ByteWidth >= bindings->required_bytes && positions_desc.ByteWidth < fitting_bytes) {
        fitting = slot;
        fitting_bytes = positions_desc.ByteWidth;
        // No buffer is smaller than the pool's minimum.
        if (fitting_bytes == std::max(bindings->required_bytes, MIN_POOL_BYTES)) break;
      }
    }
    if (fitting == pool.size()) {
      if (taken == pool.size()) {
        pool.push_back(nullptr);
      }
      fitting = taken;
      if (pool[taken] != nullptr) {
        pool[taken]->Release();
        pool[taken] = nullptr;
      }
      const D3D11_BUFFER_DESC pool_desc = {
          .ByteWidth = std::max(bindings->required_bytes, MIN_POOL_BYTES), .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
      if (const HRESULT result = device->CreateBuffer(&pool_desc, nullptr, &pool[taken]); FAILED(result)) {
        WarnOnce("cannot create a position buffer for a moving mesh's mask; on its first frame its mask is drawn at the draw", result);
      }
    }
    std::swap(pool[taken], pool[fitting]);
    if (pool[taken] != nullptr) {
      current_positions = &pool[taken];
      pooled = true;
      ++resolve_state.mask_positions_used;
    }
  }

  const bool streams = !marked.tessellated && (bindings->keeps_data || pooled) && *current_positions != nullptr;
  if (streams) {
    ID3D11GeometryShader* saved_geometry_shader = nullptr;
    context->GSGetShader(&saved_geometry_shader, nullptr, nullptr);
    std::array<ID3D11Buffer*, D3D11_SO_BUFFER_SLOT_COUNT> saved_stream_out = {};
    context->SOGetTargets(D3D11_SO_BUFFER_SLOT_COUNT, saved_stream_out.data());
    constexpr UINT STREAM_OUT_OFFSET = 0u;
    context->GSSetShader(marked.stream_out_shader, nullptr, 0u);
    // Streams out last frame's shape from engine data into target: last frame's view at b1, the rebuilt material
    // constants, last frame's palette (b3) or object constants (b7), over the replayed streams.
    auto replay_previous = [&](ID3D11Buffer* const* target) {
      std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> previous_constants = bindings->current_constants;
      for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
        previous_constants[slot] = (bindings->replayed_material_constants[slot] != nullptr ? bindings->replayed_material_constants[slot] : previous_constants[slot]);
      }
      previous_constants[1] = bindings->previous_view->view;
      if (marked.skinned) {
        previous_constants[3] = resolve_state.previous_palette;
      } else if (marked.reads_object_transform) {
        previous_constants[7] = resolve_state.previous_object_transform;
      }
      context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, previous_constants.data());
      auto bind_streams = [&](const std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS>& streams) {
        for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
          if (bindings->replayed_streams[slot] != bindings->current_vertex_buffers[slot]) {
            context->IASetVertexBuffers(slot, 1u, &streams[slot], &bindings->vertex_strides[slot], &bindings->vertex_offsets[slot]);
          }
        }
      };
      bind_streams(bindings->replayed_streams);
      context->SOSetTargets(1u, target, &STREAM_OUT_OFFSET);
      IssueDraw(context, draw);
      bind_streams(bindings->current_vertex_buffers);
      context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings->current_constants.data());
    };
    if (bindings->replays_previous) {
      // Into the buffer that becomes last frame's once this frame's positions are in.
      ID3D11Buffer** replayed_positions = &bindings->captured->positions[bindings->captured->latest_positions];
      D3D11_BUFFER_DESC replayed_desc = {};
      if (*replayed_positions != nullptr) {
        (*replayed_positions)->GetDesc(&replayed_desc);
      }
      if (*replayed_positions != nullptr && replayed_desc.ByteWidth != bindings->required_bytes) {
        (*replayed_positions)->Release();
        *replayed_positions = nullptr;
      }
      if (*replayed_positions == nullptr) {
        const D3D11_BUFFER_DESC kept_desc = {
            .ByteWidth = bindings->required_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&kept_desc, nullptr, replayed_positions); FAILED(result)) {
          WarnOnce("cannot create a skinned mesh's previous position buffer; it keeps its mask", result);
        }
      }
      if (*replayed_positions != nullptr) {
        replay_previous(replayed_positions);
        bindings->has_previous = true;
#ifndef NDEBUG
        ++(marked.skinned ? resolve_state.skinned_replays : resolve_state.static_replays);
        resolve_state.rope_draws[0] += (marked.cached_rope_build ? 1u : 0u);
        if (marked.rope_rebuild_draw) {
          ++resolve_state.rope_rebuild_draws[static_cast<std::size_t>(marked.rope_rebuild_class)][0];
        }
#endif
      }
    }
#ifndef NDEBUG
    if (bindings->shadow_source.has_value()) {
      // Remade larger when a draw needs more; the comparison reads only the draw's bytes.
      auto fit = [&](const D3D11_BUFFER_DESC& desc, ID3D11Buffer** buffer) {
        if (*buffer != nullptr) {
          D3D11_BUFFER_DESC fitted_desc = {};
          (*buffer)->GetDesc(&fitted_desc);
          if (fitted_desc.ByteWidth >= desc.ByteWidth) return true;
          (*buffer)->Release();
          *buffer = nullptr;
        }
        if (const HRESULT result = device->CreateBuffer(&desc, nullptr, buffer); FAILED(result)) {
          WarnOnce("cannot create a shadow replay buffer; its draws are not compared", result);
          return false;
        }
        return true;
      };
      ShadowSample& sample = resolve_state.shadow_samples[resolve_state.player_render % 3u][*bindings->shadow_source];
      if (fit({.ByteWidth = bindings->required_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT}, &resolve_state.shadow_positions)
          && fit({.ByteWidth = bindings->required_bytes * 2u, .Usage = D3D11_USAGE_STAGING, .CPUAccessFlags = D3D11_CPU_ACCESS_READ}, &sample.staging)) {
        replay_previous(&resolve_state.shadow_positions);
        const D3D11_BOX positions_box = {.left = 0u, .top = 0u, .front = 0u, .right = bindings->required_bytes, .bottom = 1u, .back = 1u};
        context->CopySubresourceRegion(sample.staging, 0u, 0u, 0u, 0u, bindings->captured->positions[bindings->captured->latest_positions], 0u, &positions_box);
        context->CopySubresourceRegion(sample.staging, 0u, bindings->required_bytes, 0u, 0u, resolve_state.shadow_positions, 0u, &positions_box);
        sample.bytes = bindings->required_bytes;
        sample.frame = resolve_state.player_render;
        sample.vertex_shader = marked.vertex_shader;
        sample.scene_info = marked.scene_info;
      }
    }
#endif
    if ((marked.pool_instanced || marked.sprite_quads) && bindings->has_previous) {
      // Instances, or a sprite draw's quads, without last frame's record of their particle were replayed from this frame's:
      // their previous positions are zeroed (w = 0, the mask).
      ID3D11Buffer* const previous_positions = bindings->captured->positions[bindings->captured->latest_positions];
      const UINT unit_vertices = (marked.sprite_quads ? SPRITE_QUAD_STREAMED_VERTICES : bindings->instance_vertices);
      const UINT unit_bytes = unit_vertices * static_cast<UINT>(sizeof(float) * 4u);
      // The replay drew the engine's instance count, which is this draw's, or this draw's quads.
      const std::vector<bool>& unpaired = (marked.sprite_quads ? marked.sprite_unpaired : (*bindings->instanced_last_frame)->unpaired);
      const auto units = static_cast<UINT>(unpaired.size());
      assert(bindings->replays_previous && units == (marked.sprite_quads ? draw.count / SPRITE_QUAD_STREAMED_VERTICES : draw.instance_count)
             && "an instanced emitter's or a sprite draw's last frame comes only from its paired records");
      for (UINT first = 0u; first < units;) {
        if (!unpaired[first]) {
          ++first;
          continue;
        }
        UINT end = first + 1u;
        while (end < units && unpaired[end]) {
          ++end;
        }
        const D3D11_BOX zeroed_box = {.left = first * unit_bytes, .top = 0u, .front = 0u, .right = end * unit_bytes, .bottom = 1u, .back = 1u};
        context->UpdateSubresource(previous_positions, 0u, &zeroed_box, marked.unpaired_zeros.data(), 0u, 0u);
        first = end;
      }
#ifndef NDEBUG
      const auto excluded = static_cast<UINT>(std::ranges::count(unpaired, true));
      if (marked.sprite_quads) {
        ++resolve_state.particle_draws.sprite_draws_replayed;
        resolve_state.particle_draws.sprite_quads_excluded += excluded;
        resolve_state.particle_draws.sprite_quads_replayed += units - excluded;
      } else if (marked.cpu_instanced) {
        resolve_state.particle_draws.cpu_instances_excluded += excluded;
        resolve_state.particle_draws.cpu_instances_replayed += units - excluded;
        bindings->cpu_replayed_counted = true;
      } else {
        resolve_state.particle_draws.instances_excluded += excluded;
        resolve_state.particle_draws.instances_replayed += units - excluded;
      }
#endif
    }
    context->SOSetTargets(1u, current_positions, &STREAM_OUT_OFFSET);
    IssueDraw(context, draw);
    // An offset of -1 appends where each restored target left off.
    constexpr std::array<UINT, D3D11_SO_BUFFER_SLOT_COUNT> APPEND_OFFSETS = {UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX};
    context->SOSetTargets(D3D11_SO_BUFFER_SLOT_COUNT, saved_stream_out.data(), APPEND_OFFSETS.data());
    context->GSSetShader(saved_geometry_shader, nullptr, 0u);
    context->DSSetShader(bindings->domain_shader, nullptr, 0u);
    for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_geometry_shader, saved_stream_out[0], saved_stream_out[1], saved_stream_out[2], saved_stream_out[3]}) {
      if (saved != nullptr) {
        saved->Release();
      }
    }
    if (bindings->keeps_data) {
      // This frame's positions become next frame's previous ones.
      bindings->captured->latest_positions = 1u - bindings->captured->latest_positions;
      bindings->captured->positions_frame = resolve_state.player_render;
      bindings->captured->positions_index_lifetime = index_write.lifetime;
    }
    // A draw without last frame's positions marks its mask and depth without motion, batched with the motion so that
    // later draws in front hide it as they hide motion.
    recorded.batched = bindings->has_previous || bindings->takes_mask;
    if (recorded.batched) {
      // The batch's view pair, from its first draw with motion: masks need none.
      if (bindings->has_previous && resolve_state.batch_view == nullptr) {
        resolve_state.batch_view = bindings->current_view->view;
        resolve_state.batch_previous_view = bindings->previous_view->view;
        for (IUnknown* object : std::initializer_list<IUnknown*>{resolve_state.batch_view, resolve_state.batch_previous_view}) {
          if (object != nullptr) {
            object->AddRef();
          }
        }
      }
      auto batch = std::find_if(resolve_state.motion_batches.begin(), resolve_state.motion_batches.end(), [&](const MotionBatch& candidate) {
        return candidate.depth_view == bindings->depth_view && std::memcmp(&candidate.viewport, &viewport, sizeof(viewport)) == 0
               && std::memcmp(&candidate.rasterizer_desc, &motion_rasterizer_desc, sizeof(motion_rasterizer_desc)) == 0;
      });
      if (batch == resolve_state.motion_batches.end()) {
        MotionBatch& added = resolve_state.motion_batches.emplace_back(
            MotionBatch{.depth_view = bindings->depth_view, .viewport = viewport, .rasterizer_desc = motion_rasterizer_desc});
        bindings->depth_view->AddRef();
        if (const HRESULT result = device->CreateRasterizerState(&motion_rasterizer_desc, &added.rasterizer_state); FAILED(result)) {
          WarnOnce("cannot create a motion batch's rasterizer state; its motion is drawn with the default rasterizer state (back-face culling, no depth bias)", result);
        }
        batch = std::prev(resolve_state.motion_batches.end());
      }
      ID3D11Buffer* previous_buffer = nullptr;
      if (bindings->has_previous) {
        previous_buffer = bindings->captured->positions[1u - bindings->captured->latest_positions];
      }
      MotionObject& object = batch->objects.emplace_back(MotionObject{.current = *current_positions, .previous = previous_buffer});
#ifndef NDEBUG
      object.vertex_shader = marked.vertex_shader;
#endif
      object.current->AddRef();
      if (object.previous != nullptr) {
        object.previous->AddRef();
        ++resolve_state.motion_draws;
      } else {
        ++resolve_state.motion_fallbacks;
#ifndef NDEBUG
        recorded.masked_without_motion = true;
#endif
      }
    }
  }
  return recorded;
}

[[nodiscard]] static bool MarkCharacter(reshade::api::command_list* cmd_list, const DrawArguments& draw, std::uint32_t vertex_shader, const DrawnStreams& drawn_streams) {
  MarkedDraw marked = {.vertex_shader = vertex_shader};
  // A mesh element draw whose material setup did not reach its DrawMesh gets no motion.
  // Only the engine's mesh draw names the mesh a draw belongs to; a draw whose material setup did not reach it gets none.
  if (mesh_bracket.mesh == 0u) return CountSkip(Skip::OUTSIDE_MESH_DRAW, marked.vertex_shader);
  if (!InReplayedPass()) return CountSkip(Skip::OTHER_PASS, marked.vertex_shader);
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  const std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS>& read_streams = drawn_streams.read_streams;
  const bool known_layout = drawn_streams.known_layout;
  const std::array<StreamWrite, CAPTURED_VERTEX_BUFFER_SLOTS>& stream_writes = drawn_streams.stream_writes;
  const StreamWrite& index_write = drawn_streams.index_write;
  if (!mesh_bracket.back_face.has_value()) return CountSkip(Skip::MESH_WITHOUT_SETUP, marked.vertex_shader);
  if (!SetUpForDrawnMesh(next_scene_info.mesh)) return CountSkip(Skip::MESH_WITHOUT_SETUP, marked.vertex_shader);
  // A mesh particle's element. With its emitter's spawn serials: its emitter's slot and the particle the slot holds, named
  // by the slot's last PreSpawn; without them it takes the mask.
  marked.mesh_particle = SetUpForDrawnMesh(next_mesh_transform.mesh) && next_mesh_transform.mesh_particle;
  marked.particle_setup = marked.mesh_particle && next_mesh_transform.particle_emitter_template != 0u;
  if (marked.particle_setup) {
    marked.particle_slot = FNV1A_OFFSET_BASIS;
    for (std::uint64_t value : {static_cast<std::uint64_t>(next_scene_info.scene_info), static_cast<std::uint64_t>(next_mesh_transform.particle_emitter_template),
                                static_cast<std::uint64_t>(next_mesh_transform.particle_slot)}) {
      marked.particle_slot = Fnv1a(marked.particle_slot, value);
    }
    marked.particle_element = Fnv1a(marked.particle_slot, next_mesh_transform.particle_spawn);
  }
  // A mesh particle's LocalToWorld as the engine's vertex factory uploaded it, in the view whose records the replays read
  // (the player's family's, with its PreViewTranslation).
  if (SetUpForDrawnMesh(next_mesh_transform.mesh) && next_scene_info.scene_info != 0u && IsPlayerViewDraw() && HasFamilyTranslation()) {
    if (marked.particle_setup) {
      const auto [drawn_entry, drawn_added] = resolve_state.particle_transforms.try_emplace(marked.particle_slot);
      auto& [slot_key, drawn] = *drawn_entry;
      if (drawn_added) {
        ListRecordKey(HashedRecord::PARTICLE_TRANSFORMS, marked.particle_slot, std::array{KeyedObjectPart{.kind = KeyedObject::SCENE_INFO, .object = next_scene_info.scene_info}});
      }
      drawn[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .spawn = next_mesh_transform.particle_spawn, .uploaded = next_mesh_transform.uploaded};
    }
#ifndef NDEBUG
    TransformTrace& trace = FrameTransformTrace(next_scene_info.scene_info);
    if (std::ranges::find(trace.elements, next_mesh_transform.mesh) == trace.elements.end()) {
      trace.elements.push_back(next_mesh_transform.mesh);
    }
    if (std::ranges::find(trace.local_to_worlds, next_mesh_transform.uploaded) == trace.local_to_worlds.end()) {
      trace.local_to_worlds.push_back(next_mesh_transform.uploaded);
    }
#endif
  }
  marked.skinned = std::ranges::find(SKINNED_VERTEX_FACTORY_TYPE_OFFSETS, mesh_bracket.vertex_factory_type) != SKINNED_VERTEX_FACTORY_TYPE_OFFSETS.end();
  // A sprite, beam, trail or lens flare draw writing depth takes the mask directly (translucent draws are covered by the
  // translucency effect mask), without the shader-animated and static mesh paths; only the sprite fill's quads with
  // their particles named (below) stream out their positions and replay last render's quads.
  marked.particle_sprites = std::ranges::find(PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS, mesh_bracket.vertex_factory_type)
                            != PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS.end();
  // A draw of the sprite fill's quads: the fill on this thread wrote the element's emitter data into the vertices the
  // draw from CPU data hands on, one quad per slot it noted. With the data's record (its GetDynamicData) its emitter
  // instance and the spawn serial each slot held when the data was built name each quad's particle; without one its
  // sprites take the mask.
  if (marked.particle_sprites && mesh_bracket.vertex_factory_type == SPRITE_VERTEX_FACTORY_TYPE_OFFSET && sprite_fill.data != nullptr
      && sprite_fill.data == EngineField<const void*>(reinterpret_cast<const void*>(mesh_bracket.mesh), PARTICLE_ELEMENT_DATA_FIELD)
      && sprite_fill.vertices == cpu_data_draw.vertices && cpu_data_draw.vertex_stride == SPRITE_VERTEX_BYTES && draw.indexed && draw.instance_count == 1u
      && cpu_data_draw.vertex_count == sprite_fill.slots.size() * 4u && draw.count == sprite_fill.slots.size() * 6u) {
    const std::shared_lock lock(mesh_particles.mutex);
    if (const auto entry = mesh_particles.emitter_datas.find(reinterpret_cast<std::uintptr_t>(sprite_fill.data)); entry != mesh_particles.emitter_datas.end()) {
      const auto& [emitter_data, record] = *entry;
      if (record.spawns != nullptr) {
        marked.sprite_instance = record.emitter_instance;
        marked.sprite_spawns = record.spawns;
      }
    }
  }
  marked.sprite_quads = marked.sprite_instance != 0u;
  marked.instanced_emitter = rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED || rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED_CPU;
  marked.hull_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::hull_shader);
  marked.domain_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader);
  marked.tessellated = marked.hull_shader_hash != 0u;
  bool stream_out_pending = false;
  {
    const std::shared_lock lock(motion_shaders.mutex);
    const auto found = motion_shaders.vertex_shaders.find(marked.vertex_shader);
    if (found == motion_shaders.vertex_shaders.end()) return CountSkip(Skip::NOT_MOTION_SHADER, marked.vertex_shader);
    const auto& [hash, shader] = *found;
    marked.reads_object_transform = shader.reads_object_transform;
    marked.vertex_constant_slots = shader.constant_slots;
    marked.declared_rows[0] = shader.constant_rows;
    marked.stream_out_shader = shader.stream_out_shader;
    // A shader that hands its outputs to tessellation keeps its bytecode for velocity copies; it streams out nothing.
    stream_out_pending = !shader.code.empty() && shader.position_register != UINT32_MAX;
    marked.position_register = shader.position_register;
    if (const auto domain = motion_shaders.domain_shaders.find(marked.domain_shader_hash); domain != motion_shaders.domain_shaders.end()) {
      const auto& [domain_hash, domain_shader] = *domain;
      marked.domain_position_register = domain_shader.position_register;
      marked.declared_rows[2] = domain_shader.constant_rows;
    }
#ifndef NDEBUG
    if (const auto hull = motion_shaders.hull_shaders.find(marked.hull_shader_hash); hull != motion_shaders.hull_shaders.end()) {
      const auto& [hull_hash, hull_shader] = *hull;
      marked.declared_rows[1] = hull_shader.constant_rows;
    }
#endif
  }
  // The engine animates the draw's vertices in its shaders. Sprite, beam, trail and lens flare draws do not take this
  // path: their depth-writing sprite quads replay last render's quads, and the others take the mask.
  marked.shader_animated = !marked.particle_sprites
                           && ShaderAnimatedDraw(mesh_bracket.material, next_scene_info.scene_info, (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.mesh : 0u),
                                                 mesh_bracket.static_element, mesh_bracket.pass, marked.tessellated);
  // The bound index buffer's address and offset, which identify an indexed draw's mesh; a non-indexed draw ignores the
  // binding the previous draw left.
  auto bound_index_buffer = [&]() {
    std::pair<std::uint64_t, std::uint64_t> bound = {};
    if (draw.indexed) {
      ID3D11Buffer* index_buffer = nullptr;
      DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
      UINT index_offset = 0u;
      context->IAGetIndexBuffer(&index_buffer, &index_format, &index_offset);
      if (index_buffer != nullptr) {
        bound = {reinterpret_cast<std::uintptr_t>(index_buffer), index_offset};
        index_buffer->Release();
      }
    }
    return bound;
  };
  // The draw's primitive's transform update or re-attach since the last player render, if any.
  const auto moved = resolve_state.proxy_transforms.find(SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.scene_info : 0u);
  marked.moved_transform = (moved == resolve_state.proxy_transforms.end() ? nullptr : &moved->second);
  // A scene info a re-attach added since the last player render may sit where another primitive drew last frame: its
  // draws take no history kept under its address, and the mask when the replay from its record fails.
  marked.added_since_last_render = (marked.moved_transform != nullptr && marked.moved_transform->added);
  // A re-attach whose component was removed before the last player render showed nowhere last frame: its draws take
  // the mask, without replay.
  marked.shown_nowhere_last_frame = (marked.moved_transform != nullptr && !marked.moved_transform->before.has_value());
  // An APEX scene proxy's draw keeps its own last frame; without one it takes the mask, without a rebuild.
  marked.apex_chunks = SetUpForDrawnMesh(next_scene_info.mesh) && next_scene_info.scene_info != 0u
                       && EngineField<std::uintptr_t>(EngineField<const void*>(reinterpret_cast<const void*>(next_scene_info.scene_info), SCENE_INFO_PROXY_FIELD), VTABLE_FIELD)
                              == apex_scene_proxy_vtable;
  // A draw of the mesh element of the rope proxy whose draw call in the player's view is in progress on this thread.
  marked.player_view_rope_draw = rope_draw_call.player_view && SetUpForDrawnMesh(next_scene_info.mesh) && next_scene_info.scene_info != 0u
                                 && EngineField<std::uintptr_t>(reinterpret_cast<const void*>(next_scene_info.scene_info), SCENE_INFO_PROXY_FIELD) == rope_draw_call.proxy;
  if (marked.player_view_rope_draw) {
    marked.rebuilt_rope_vertices = RebuiltRopeVertices(&marked);
  }
  // A rope draw replaying a build: the engine draws every rope build with the identity LocalToWorld, from that build's
  // indices.
  marked.replays_rope_build = marked.cached_rope_build || marked.rebuilt_rope_vertices != nullptr;
  if (!marked.skinned) {
    // Motion and masks are found in the depth by equal depth.
    auto writes_depth = [&]() {
      ID3D11DepthStencilState* depth_state = nullptr;
      context->OMGetDepthStencilState(&depth_state, nullptr);
      // A null state is the default, which tests and writes depth.
      D3D11_DEPTH_STENCIL_DESC depth_state_desc = {.DepthEnable = TRUE, .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL};
      if (depth_state != nullptr) {
        depth_state->GetDesc(&depth_state_desc);
        depth_state->Release();
      }
      return depth_state_desc.DepthEnable != FALSE && depth_state_desc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO;
    };
    std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_buffers = {};
    context->IAGetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, vertex_buffers.data(), nullptr, nullptr);
    // A CPU-built mesh: the engine wrote one of the vertex buffers it reads or its index buffer after the previous player
    // render, or it draws from CPU data (the ring buffers the call fills, a sprite, beam, trail or flare factory's
    // vertices, or an instanced mesh emitter whose instance stream the CPU fills). A buffer not written since then holds
    // the vertices or indices last frame drew.
    marked.cpu_built = marked.particle_sprites || marked.instanced_emitter || cpu_data_draw.indices != nullptr || index_write.written;
    for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
      ID3D11Buffer* buffer = vertex_buffers[slot];
      if (buffer == nullptr) continue;
      marked.cpu_built = marked.cpu_built || (read_streams.test(slot) && stream_writes[slot].written);
      buffer->Release();
    }
    if (!marked.cpu_built) {
#ifndef NDEBUG
      // Every draw of a primitive here notes its proxy's LocalToWorld once per player render, routed or not.
      if (const std::uintptr_t routed_scene_info = next_scene_info.scene_info; routed_scene_info != 0u) {
        const auto* proxy = EngineField<const void*>(reinterpret_cast<const void*>(routed_scene_info), SCENE_INFO_PROXY_FIELD);
        ResolveState::RigidRouting::SeenTransform& seen = resolve_state.rigid_routing.proxy_transforms_seen[routed_scene_info][resolve_state.player_render & 1u];
        if (seen.frame != resolve_state.player_render) {
          seen = {.frame = resolve_state.player_render, .local_to_world = EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD)};
        }
      } else {
        ++resolve_state.rigid_routing.without_scene_info;
      }
#endif
      if (!marked.reads_object_transform && !marked.shader_animated) {
#ifndef NDEBUG
        resolve_state.reattach_shown_nowhere.unrouted += (marked.shown_nowhere_last_frame ? 1u : 0u);
#endif
        return CountSkip(Skip::STATIC_SHADER, marked.vertex_shader);
      }
      ID3D11DepthStencilView* object_depth_view = nullptr;
      context->OMGetRenderTargets(0u, nullptr, &object_depth_view);
      if (object_depth_view == nullptr) return CountSkip(Skip::NO_DEPTH, marked.vertex_shader);
      if (resolve_state.static_depth_frame != resolve_state.player_render || resolve_state.static_depth_view != object_depth_view) {
        ID3D11Resource* object_depth = nullptr;
        object_depth_view->GetResource(&object_depth);
        D3D11_TEXTURE2D_DESC object_depth_desc = {};
        static_cast<ID3D11Texture2D*>(object_depth)->GetDesc(&object_depth_desc);
        object_depth->Release();
        resolve_state.static_depth_view = object_depth_view;
        resolve_state.static_depth_view_main = static_cast<float>(object_depth_desc.Width) == resolve_state.render_width
                                               && static_cast<float>(object_depth_desc.Height) == resolve_state.render_height && object_depth_desc.SampleDesc.Count == 1u;
        resolve_state.static_depth_frame = resolve_state.player_render;
      }
      object_depth_view->Release();
      if (!resolve_state.static_depth_view_main) return CountSkip(Skip::OTHER_DEPTH, marked.vertex_shader);
      // A rigid mesh that writes no depth (a decal) would mark only where it happens to match, and keeps the camera's
      // motion.
      if (!writes_depth()) return CountSkip(Skip::NO_DEPTH_WRITES, marked.vertex_shader);
      const UploadedConstants* rows = nullptr;
      if (marked.reads_object_transform) {
        ID3D11Buffer* object_constants = nullptr;
        context->VSGetConstantBuffers(7u, 1u, &object_constants);
        if (object_constants != nullptr) {
          if (const auto found = resolve_state.uploaded_constants.find(reinterpret_cast<std::uintptr_t>(object_constants));
              found != resolve_state.uploaded_constants.end()) {
            const auto& [handle, uploaded_rows] = *found;
            if (uploaded_rows.frame == resolve_state.player_render) {
              rows = &uploaded_rows;
            }
          }
          object_constants->Release();
        }
      }
      if (rows == nullptr) {
        if (!marked.shader_animated) {
#ifndef NDEBUG
          resolve_state.reattach_shown_nowhere.unrouted += (marked.shown_nowhere_last_frame ? 1u : 0u);
#endif
          return CountSkip(Skip::NO_TRANSFORM, marked.vertex_shader);
        }
        marked.mesh_route = MeshRoute::ANIMATED_IN_ORDER;
      } else {
        // The engine's transform update or re-attach since the last player render, a mesh particle's own LocalToWorld
        // and shader animation give a draw a last frame of its own, and an APEX scene proxy's draw keeps its own or takes
        // the mask; any other rigid mesh drew last frame where it draws now.
        if (!marked.shader_animated && !marked.mesh_particle && !marked.apex_chunks && marked.moved_transform == nullptr) {
#ifndef NDEBUG
          ResolveState::RigidRouting& routing = resolve_state.rigid_routing;
          ++routing.not_moving;
          if (const std::uintptr_t routed_scene_info = next_scene_info.scene_info; routed_scene_info != 0u) {
            const auto* proxy = EngineField<const void*>(reinterpret_cast<const void*>(routed_scene_info), SCENE_INFO_PROXY_FIELD);
            const auto proxy_vtable = EngineField<std::uintptr_t>(proxy, VTABLE_FIELD);
            const auto proxy_local_to_world = EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD);
            const ResolveState::RigidRouting::SeenTransform& previous =
                routing.proxy_transforms_seen[routed_scene_info][(resolve_state.player_render - 1u) & 1u];
            if (previous.frame + 1u == resolve_state.player_render && previous.local_to_world != proxy_local_to_world) {
              auto& [count, first_scene_info] = routing.changed_without_record[proxy_vtable];
              first_scene_info = (count == 0u ? routed_scene_info : first_scene_info);
              ++count;
            }
            if (EngineField<std::array<float, 16>>(reinterpret_cast<const void*>(next_scene_info.mesh), MESH_ELEMENT_LOCAL_TO_WORLD_FIELD) != proxy_local_to_world) {
              auto& [count, first_scene_info] = routing.element_not_proxy[proxy_vtable];
              first_scene_info = (count == 0u ? routed_scene_info : first_scene_info);
              ++count;
            }
          }
#endif
          return CountSkip(Skip::NOT_MOVING, marked.vertex_shader);
        }
        marked.mesh_route = MeshRoute::WITH_OBJECT_ROWS;
      }
#ifndef NDEBUG
      ResolveState::RigidRouting& routing = resolve_state.rigid_routing;
      if (marked.moved_transform != nullptr) {
        ++routing.routed_by_record;
      } else if (marked.mesh_particle) {
        ++routing.routed_particles;
      } else if (marked.apex_chunks && !marked.shader_animated) {
        ++routing.routed_apex;
      } else {
        ++routing.routed_animated;
      }
#endif
    }
    if (marked.cpu_built) {
      // A CPU-built mesh's passes without depth writes keep their place in its draw order. One that writes neither color
      // nor depth leaves nothing in the image: the occlusion tests' boxes, rebuilt every frame, would each get a mask.
      ID3D11PixelShader* pixel_shader = nullptr;
      context->PSGetShader(&pixel_shader, nullptr, nullptr);
      bool writes_color = pixel_shader != nullptr;
      if (pixel_shader != nullptr) {
        pixel_shader->Release();
      }
      ID3D11BlendState* blend_state = nullptr;
      context->OMGetBlendState(&blend_state, nullptr, nullptr);
      if (writes_color && blend_state != nullptr) {
        D3D11_BLEND_DESC blend_desc = {};
        blend_state->GetDesc(&blend_desc);
        const std::size_t blended_targets = (blend_desc.IndependentBlendEnable ? std::size(blend_desc.RenderTarget) : 1u);
        writes_color = std::any_of(blend_desc.RenderTarget, blend_desc.RenderTarget + blended_targets,
                                   [](const D3D11_RENDER_TARGET_BLEND_DESC& target) { return target.RenderTargetWriteMask != 0u; });
      }
      if (blend_state != nullptr) {
        blend_state->Release();
      }
      marked.draws_depth = writes_depth();
      if (!writes_color && !marked.draws_depth) return CountSkip(Skip::NO_OUTPUT, marked.vertex_shader);
    }
  }
  // A shader's bytecode can stand in for a geometry shader that only streams out its outputs: the clip position.
  constexpr UINT POSITION_STRIDE = sizeof(float) * 4u;
  constexpr D3D11_SO_DECLARATION_ENTRY POSITION_ENTRY = {.Stream = 0u, .SemanticName = "SV_Position", .SemanticIndex = 0u, .StartComponent = 0u, .ComponentCount = 4u, .OutputSlot = 0u};
  // A tessellated draw draws its motion with velocity copies of its vertex, hull and domain shaders instead.
  if (marked.tessellated && !marked.particle_sprites) {
    marked.velocity_pipeline = GetOrCreateVelocityPipeline(context, marked.vertex_shader, marked.hull_shader_hash, marked.domain_shader_hash);
  }
  if (!marked.tessellated && (!marked.particle_sprites || (marked.sprite_quads && marked.draws_depth)) && stream_out_pending) {
    std::vector<std::uint8_t> vertex_code;
    {
      const std::unique_lock lock(motion_shaders.mutex);
      MotionVertexShader& shader = motion_shaders.vertex_shaders[marked.vertex_shader];
      vertex_code = std::exchange(shader.code, {});
      marked.stream_out_shader = shader.stream_out_shader;
    }
    if (!vertex_code.empty()) {
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      if (const HRESULT result = device->CreateGeometryShaderWithStreamOutput(vertex_code.data(), vertex_code.size(), &POSITION_ENTRY, 1u, &POSITION_STRIDE, 1u,
                                                                              D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &marked.stream_out_shader);
          FAILED(result)) {
        WarnOnce("a moving mesh's vertex shader cannot stream out its positions; its draws keep the camera's motion, or take the mask where they have no last frame of their own", result);
      }
      device->Release();
      const std::unique_lock lock(motion_shaders.mutex);
      motion_shaders.vertex_shaders[marked.vertex_shader].stream_out_shader = marked.stream_out_shader;
    }
  }
  marked.draws_velocity = marked.velocity_pipeline != nullptr && marked.velocity_pipeline->vertex_shader != nullptr && marked.velocity_pipeline->hull_shader != nullptr
                          && marked.velocity_pipeline->domain_shader != nullptr;
  // Without its motion, a CPU-animated mesh keeps the camera motion of static geometry; the draws that take the mask
  // without a last frame of their own go on to it.
  if (!marked.skinned && marked.mesh_route == MeshRoute::NONE && !marked.added_since_last_render && !marked.particle_sprites && !marked.apex_chunks
      && !marked.instanced_emitter && (marked.tessellated ? !marked.draws_velocity : marked.stream_out_shader == nullptr)) {
    return CountSkip(Skip::NO_STREAM_OUT, marked.vertex_shader);
  }
  CaptureBindings bindings = {};
  context->OMGetRenderTargets(static_cast<UINT>(bindings.saved_render_targets.size()), bindings.saved_render_targets.data(), &bindings.depth_view);
  auto release_render_targets = [&]() {
    for (ID3D11RenderTargetView* render_target : bindings.saved_render_targets) {
      if (render_target != nullptr) {
        render_target->Release();
      }
    }
    if (bindings.depth_view != nullptr) {
      bindings.depth_view->Release();
    }
  };
  if (bindings.depth_view == nullptr) {
    release_render_targets();
    return CountSkip(Skip::NO_DEPTH, marked.vertex_shader);
  }
  ID3D11Resource* depth_resource = nullptr;
  bindings.depth_view->GetResource(&depth_resource);
  D3D11_TEXTURE2D_DESC depth_desc = {};
  static_cast<ID3D11Texture2D*>(depth_resource)->GetDesc(&depth_desc);
  depth_resource->Release();
  // Only the main view's depth: shadow maps, the velocity pass and other targets have other sizes.
  if (static_cast<float>(depth_desc.Width) != resolve_state.render_width || static_cast<float>(depth_desc.Height) != resolve_state.render_height
      || depth_desc.SampleDesc.Count != 1u) {
    release_render_targets();
    return CountSkip(Skip::OTHER_DEPTH, marked.vertex_shader);
  }
#ifndef NDEBUG
  resolve_state.reattach_shown_nowhere.tessellated += (marked.tessellated && marked.shown_nowhere_last_frame ? 1u : 0u);
#endif

  if (!EnsureCharacterTargets(context, depth_desc)) {
    release_render_targets();
    return false;
  }

  IssueDraw(context, draw);
  game_draw_issued = true;

  // Stream-out writes triangles as a list: a list or patch list keeps its count, a strip of n indices yields n - 2; a
  // nine or twelve point patch adds its neighbors' corners, triangles that lie on the same mesh.
  D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  context->IAGetPrimitiveTopology(&topology);
  bindings.control_points = static_cast<int>(topology) - static_cast<int>(D3D11_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST) + 1;
  const bool triangle_patches = topology >= D3D11_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST && topology <= D3D11_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST
                                && bindings.control_points % 3 == 0;
  UINT streamed_vertices = 0u;
  if (topology == D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST || triangle_patches) {
    streamed_vertices = draw.count;
  } else if (topology == D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP && draw.count > 2u) {
    streamed_vertices = (draw.count - 2u) * 3u;
  }
  context->HSGetShader(&bindings.hull_shader, nullptr, nullptr);
  context->DSGetShader(&bindings.domain_shader, nullptr, nullptr);

  // A mesh particle's own LocalToWorld as drawn last frame; none for a particle new in its slot since, which showed nowhere
  // last frame: it keeps no motion from its own positions either.
  std::optional<std::array<float, 16>> particle_last_local_to_world;
  if (marked.particle_setup) {
    if (const auto drawn = resolve_state.particle_transforms.find(marked.particle_slot); drawn != resolve_state.particle_transforms.end()) {
      const auto& [slot_key, frames] = *drawn;
      if (const DrawnTransform& last = frames[(resolve_state.player_render - 1u) & 1u];
          last.frame + 1u == resolve_state.player_render && last.spawn == next_mesh_transform.particle_spawn) {
        particle_last_local_to_world = last.uploaded;
      }
    }
  }
  // Without motion it takes the mask, except a static mesh moved only by its transform: it keeps the camera's motion, which
  // held until it began to move. A captured draw whose shape the engine rewrote takes it too (set below).
  bindings.takes_mask = marked.mesh_route == MeshRoute::NONE || marked.shader_animated || marked.added_since_last_render || marked.apex_chunks || marked.particle_sprites
                        || (marked.mesh_particle && !particle_last_local_to_world.has_value());
  // Its motion or mask joined the batch drawn at the end of the frame.
  bool batched = false;
  // Gives back what the draw holds before it returns without its mask.
  auto release_draw_state = [&]() {
    for (IUnknown* saved : std::initializer_list<IUnknown*>{bindings.hull_shader, bindings.domain_shader}) {
      if (saved != nullptr) {
        saved->Release();
      }
    }
    release_render_targets();
  };
  // A pool or CPU-instanced mesh emitter draw streams out all its instances, one after another.
  marked.physx_pool = !marked.tessellated && rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED && rendering_mesh_emitter.pool != 0u;
  marked.cpu_instanced = !marked.tessellated && rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED_CPU && rendering_mesh_emitter.emitter_instance != 0u;
  marked.pool_instanced = marked.physx_pool || marked.cpu_instanced;
  bindings.instance_vertices = streamed_vertices;
  if (marked.pool_instanced) {
    // A pool whose positions exceed the size every D3D11 buffer may have is not captured.
    const std::uint64_t pool_vertices = std::uint64_t{streamed_vertices} * draw.instance_count;
    constexpr std::uint64_t MAX_STREAMED_VERTICES = std::uint64_t{D3D11_REQ_RESOURCE_SIZE_IN_MEGABYTES_EXPRESSION_A_TERM} * 1024u * 1024u / (sizeof(float) * 4u);
    streamed_vertices = (pool_vertices <= MAX_STREAMED_VERTICES ? static_cast<UINT>(pool_vertices) : 0u);
  }
  // The engine's instanced path replays only a pool or CPU-instanced emitter's draw, from its paired records.
  // Non-mesh particle VFs (sprites, beams, trails, lens flares) mask directly at the draw without stream-out capture, apart
  // from the sprite fill's quads with their particles named, which replay last render's quads.
  marked.captures = (!marked.particle_sprites || (marked.sprite_quads && marked.draws_depth)) && (marked.tessellated ? marked.draws_velocity && triangle_patches : marked.stream_out_shader != nullptr)
                    && (marked.pool_instanced || (draw.instance_count == 1u && !marked.instanced_emitter)) && streamed_vertices != 0u;
#ifndef NDEBUG
  if (rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED) {
    ResolveState::ParticleDraws& instanced_draws = resolve_state.particle_draws;
    ++instanced_draws.instanced;
    instanced_draws.instanced_without_pool += (rendering_mesh_emitter.pool == 0u ? 1u : 0u);
    instanced_draws.instanced_without_last_frame += (rendering_mesh_emitter.pool != 0u && rendering_mesh_emitter.last_frame == nullptr ? 1u : 0u);
    instanced_draws.instances += draw.instance_count;
  }
  resolve_state.particle_draws.other_path += (rendering_mesh_emitter.path == MeshEmitterPath::OTHER ? 1u : 0u);
  resolve_state.particle_draws.per_particle += (marked.mesh_particle ? 1u : 0u);
#endif
#ifndef NDEBUG
  // A moving draw's mask drawn or queued without motion, by kind: tessellated, skinned, moved static, shader-animated, other;
  // and noted by what the draw was.
  auto count_mask_kind = [&](bool masked_at_draw) {
    std::size_t kind = 4u;
    if (marked.tessellated) {
      kind = 0u;
    } else if (marked.skinned) {
      kind = 1u;
    } else if (marked.shader_animated) {
      kind = 3u;
    } else if (marked.mesh_route != MeshRoute::NONE) {
      kind = 2u;
    }
    ++resolve_state.masks_without_motion[kind];
    if (marked.player_view_rope_draw) {
      ++resolve_state.rope_draws[1];
      resolve_state.rope_draws[2] += (marked.cached_rope_build ? 1u : 0u);
    }
    if (marked.rope_rebuild_draw) {
      ++resolve_state.rope_rebuild_draws[static_cast<std::size_t>(marked.rope_rebuild_class)][1u + static_cast<std::size_t>(marked.rope_rebuild_miss.value_or(RopeRebuildMiss::OTHER))];
    }
    resolve_state.reattach_shown_nowhere.tessellated_masked += (marked.tessellated && marked.shown_nowhere_last_frame ? 1u : 0u);
    const std::uintptr_t noted_scene_info = (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.scene_info : 0u);
    const std::uintptr_t proxy_vtable = (noted_scene_info == 0u ? 0u : EngineField<std::uintptr_t>(EngineField<const void*>(reinterpret_cast<const void*>(noted_scene_info), SCENE_INFO_PROXY_FIELD), VTABLE_FIELD));
    const bool index_written = index_write.written;
    constexpr std::array<std::string_view, 5> KIND_NAMES = {"tessellated", "skinned", "moved static", "shader-animated", "other"};
    constexpr std::array<std::string_view, 5> EMITTER_PATH_NAMES = {"none", "per-particle", "instanced", "instanced-cpu", "other"};
    ++resolve_state.mask_notes[std::format(
        "{}, {} (stream-out {}, streamed vertices {}), VS 0x{:08X}, {} instances, {} {}, CPU-built draw {}, index buffer written this frame {}, "
        "scene info {} (proxy vtable 0x{:08X}), mesh emitter path {}, engine draw from CPU data {}",
        KIND_NAMES[kind], (masked_at_draw ? (marked.captures ? "masked at the draw after a capture" : "masked at the draw without a capture") : "captured without its own last frame"),
        (marked.stream_out_shader != nullptr ? "yes" : "no"), streamed_vertices, marked.vertex_shader, draw.instance_count, draw.count, (draw.indexed ? "indices" : "vertices"),
        (marked.cpu_built ? "yes" : "no"), (index_written ? "yes" : "no"), (noted_scene_info != 0u ? "yes" : "no"), proxy_vtable,
        EMITTER_PATH_NAMES[static_cast<std::size_t>(rendering_mesh_emitter.path)], (cpu_data_draw.indices != nullptr ? "yes" : "no"))];
  };
#endif
  // Tested with equal depth, a pass without depth writes would mark only where it happens to match (a decal's outline);
  // one that streams out still takes its place in the draw order below.
  if (!marked.draws_depth && !marked.captures) {
    release_draw_state();
    CountSkip(Skip::NO_DEPTH_WRITES, marked.vertex_shader);
    // The game's draw was issued above.
    return true;
  }
#ifndef NDEBUG
  if (marked.particle_sprites && marked.draws_depth) {
    ++resolve_state.particle_sprite_depth_draws[{mesh_bracket.vertex_factory_type, marked.vertex_shader}];
    if (mesh_bracket.vertex_factory_type == SPRITE_VERTEX_FACTORY_TYPE_OFFSET) {
      ++resolve_state.particle_draws.sprite_depth_draws;
      resolve_state.particle_draws.sprite_depth_draws_named += (marked.sprite_quads ? 1u : 0u);
    }
  }
  bool cpu_paired = false;
  if (rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED_CPU && marked.draws_depth) {
    ++resolve_state.particle_draws.cpu_instanced;
    resolve_state.particle_draws.cpu_instances += draw.instance_count;
  }
#endif
  if (marked.captures) {
    const std::uint64_t frame = resolve_state.player_render;
    // The draw's scene info, material and view, as the engine set up its mesh element's material parameters.
    marked.material_setup = SetUpForDrawnMesh(next_scene_info.mesh);
    // The draw's mesh LocalToWorld, as its vertex factory set it up for its mesh element.
    marked.mesh_transform_setup = SetUpForDrawnMesh(next_mesh_transform.mesh);
    marked.scene_info = (marked.material_setup ? next_scene_info.scene_info : 0u);
    marked.material = (marked.material_setup ? mesh_bracket.material : 0u);
    // A skinned draw the engine set up for its mesh element: its mesh object (the scene info's proxy holds it at +0x8C) and the
    // chunk whose vertex factory it draws at the mesh object's current level of detail, which give last frame's palette
    // to a draw without its own last frame (another level of detail, or the first frame on screen). The other proxies
    // drawing skinned factories (the explosive gel's, APEX actors') hold no mesh object: the factory's palette serves.
    const bool skinned_setup = marked.skinned && SetUpForDrawnMesh(next_skinned_draw.mesh);
    std::uintptr_t skinned_mesh_object = 0u;
    std::span<const std::uint16_t> bone_map;
    bool morphing_chunk = false;
    bool factory_palette_draw = false;
#ifndef NDEBUG
    // An APEX draw whose bone buffer the game thread wrote since the buffer's last draw.
    bool apex_written_off_thread = false;
#endif
    if (skinned_setup) {
      const void* mesh_object = nullptr;
      if (marked.material_setup && marked.scene_info != 0u) {
        if (const void* proxy = EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD);
            EngineField<std::uintptr_t>(proxy, VTABLE_FIELD) == skeletal_mesh_proxy_vtable) {
          mesh_object = EngineField<const void*>(proxy, SKELETAL_MESH_PROXY_MESH_OBJECT_FIELD);
        } else {
          factory_palette_draw = true;
        }
      }
      if (const void* dynamic_data = (mesh_object == nullptr ? nullptr : EngineField<const void*>(mesh_object, MESH_OBJECT_DYNAMIC_DATA_FIELD)); dynamic_data != nullptr) {
        const SkinnedLod lod = EngineSkinnedLod(mesh_object, dynamic_data);
        for (std::int32_t chunk = 0; chunk < std::min(lod.chunk_count, lod.factory_count); ++chunk) {
          if (reinterpret_cast<std::uintptr_t>(lod.factories[chunk]) != next_skinned_draw.factory) continue;
          skinned_mesh_object = reinterpret_cast<std::uintptr_t>(mesh_object);
          bone_map = ChunkBoneMap(lod, chunk);
          morphing_chunk = lod.morphing;
          break;
        }
      }
    }
    const auto [index_buffer, index_offset] = bound_index_buffer();
    // FNV-1a over what identifies the draw's mesh, not its vertex buffers, which cloth alternates between frames, its
    // scene object (none for CPU cloth and debris), a skinned draw's mesh object, and its hull and domain shaders, which
    // last frame's constants must fit; then the mesh element's +0x80, +0xA0 and +0xA4, the pass of its DrawMesh, its
    // back-face index and its vertex factory (+0x84) tell apart the draws of one mesh in a render. A pool's draw leaves the
    // vertex factory out: it belongs to the emitter data, rebuilt every frame.
    // A mesh whose index buffer the engine wrote this frame took a buffer built for this frame; a stable index buffer
    // still tells identical CPU cloth and debris apart. The engine's draw from CPU data is placed by its indices and vertex
    // count instead (MeshPlacement).
    // A mesh particle adds its element, rebuilt at another address every frame. A pool's instanced draw adds its pool, which
    // owns the slots its instances are: pools of one emitter never pair. A sprite draw adds its emitter instance, whose
    // slots its quads show, and leaves out its vertex factory, which its emitter data takes from a pool.
    const bool index_buffer_written = !marked.skinned && index_write.written;
    const auto [mesh_buffer, mesh_offset, mesh_first, mesh_base_vertex] = MeshPlacement((index_buffer_written ? 0u : index_buffer), index_offset, draw);
    std::uintptr_t instanced_owner = 0u;
    KeyedObject instanced_owner_kind = KeyedObject::EMITTER_INSTANCE;
    if (marked.cpu_instanced) {
      instanced_owner = rendering_mesh_emitter.emitter_instance;
    } else if (marked.pool_instanced) {
      instanced_owner = rendering_mesh_emitter.pool;
      instanced_owner_kind = KeyedObject::POOL;
    } else if (marked.sprite_quads) {
      instanced_owner = marked.sprite_instance;
    }
    const auto* element = reinterpret_cast<const void*>(mesh_bracket.mesh);
    const std::uint64_t vertex_factory = EngineField<std::uint32_t>(element, MESH_ELEMENT_VERTEX_FACTORY_FIELD);
    const DrawKeyParts key_parts = {static_cast<std::uint64_t>(marked.vertex_shader), static_cast<std::uint64_t>(draw.indexed), mesh_buffer, mesh_offset,
                                    static_cast<std::uint64_t>(draw.count), mesh_first, mesh_base_vertex,
                                    static_cast<std::uint64_t>(marked.scene_info),
                                    static_cast<std::uint64_t>(skinned_mesh_object),
                                    static_cast<std::uint64_t>(marked.hull_shader_hash), static_cast<std::uint64_t>(marked.domain_shader_hash),
                                    (marked.particle_setup ? marked.particle_element : 0u),
                                    static_cast<std::uint64_t>(instanced_owner),
                                    static_cast<std::uint64_t>(EngineField<std::uint32_t>(element, MESH_ELEMENT_INDEX_BUFFER_FIELD)),
                                    static_cast<std::uint64_t>(EngineField<std::uint32_t>(element, MESH_ELEMENT_FIRST_INDEX_FIELD)), static_cast<std::uint64_t>(EngineField<std::uint32_t>(element, MESH_ELEMENT_PRIMITIVE_COUNT_FIELD)),
                                    static_cast<std::uint64_t>(*mesh_bracket.pass), static_cast<std::uint64_t>(*mesh_bracket.back_face),
                                    ((marked.pool_instanced || marked.sprite_quads) ? 0u : vertex_factory)};
    const std::uint64_t draw_key = BuildDrawKey(key_parts);
#ifndef NDEBUG
    // Earlier draws of this frame with this draw's key; a draw whose key repeats gets no last frame.
    const std::uint32_t occurrence = resolve_state.draw_occurrences[draw_key]++;
    resolve_state.repeated_key_draws.all += (occurrence != 0u ? 1u : 0u);
    {
      DrawKeyParts factory_free_parts = key_parts;
      factory_free_parts.back() = 0u;
      const std::uint64_t factory_free_key = BuildDrawKey(factory_free_parts);
      resolve_state.factory_free_keys.insert(factory_free_key);
      if (!resolve_state.previous_draw_occurrences.contains(draw_key)) {
        const std::size_t path = (marked.physx_pool ? 0u : (marked.particle_setup ? 1u : 2u));
        const auto pass = static_cast<std::size_t>(*mesh_bracket.pass);
        ++resolve_state.key_continuity.new_keys[path][pass];
        resolve_state.key_continuity.factory_only[path][pass] += (resolve_state.previous_factory_free_keys.contains(factory_free_key) ? 1u : 0u);
        // A pool's draw with a new key: the parts that differ from the closest of last frame's draws of that pool.
        if (marked.physx_pool) {
          ResolveState::PoolKeyChanges& changes = resolve_state.pool_key_changes;
          const auto last_frame = resolve_state.previous_pool_key_parts.find(instanced_owner);
          if (last_frame == resolve_state.previous_pool_key_parts.end()) {
            ++changes.pool_not_drawn;
          } else {
            const DrawKeyParts* closest = nullptr;
            std::size_t closest_differences = SIZE_MAX;
            for (const DrawKeyParts& parts : last_frame->second) {
              const auto differences = static_cast<std::size_t>(std::ranges::count_if(std::views::iota(std::size_t{0}, parts.size()), [&](std::size_t part) {
                return parts[part] != key_parts[part];
              }));
              if (differences < closest_differences) {
                closest = &parts;
                closest_differences = differences;
              }
            }
            ++changes.compared;
            for (std::size_t part = 0u; part < key_parts.size(); ++part) {
              changes.parts[part] += ((*closest)[part] != key_parts[part] ? 1u : 0u);
            }
          }
        }
      }
      if (marked.physx_pool) {
        resolve_state.pool_key_parts[instanced_owner].push_back(key_parts);
      }
    }
    ResolveState::ParticleDraws& particle_draws = resolve_state.particle_draws;
    particle_draws.repeated_key += (marked.particle_setup && occurrence != 0u ? 1u : 0u);
    particle_draws.instanced_repeated_key += (marked.physx_pool && occurrence != 0u ? 1u : 0u);
#endif
    if (!marked.draws_depth) {
      release_draw_state();
      CountSkip(Skip::NO_DEPTH_WRITES, marked.vertex_shader);
      return true;
    }

    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    context->VSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings.current_constants.data());
    if (marked.tessellated) {
      context->HSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings.current_hull_constants.data());
      context->DSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings.current_domain_constants.data());
    }
    context->IAGetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, bindings.current_vertex_buffers.data(), bindings.vertex_strides.data(), bindings.vertex_offsets.data());
    for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
      if (bindings.current_vertex_buffers[slot] != nullptr && !read_streams.test(slot)) {
        bindings.current_vertex_buffers[slot]->Release();
        bindings.current_vertex_buffers[slot] = nullptr;
      }
    }
    const auto [captured_entry, captured_added] = resolve_state.captured_constants.try_emplace(draw_key);
    bindings.captured = &captured_entry->second;
    if (captured_added) {
      // The key names the index buffer only for a draw from GPU buffers (MeshPlacement).
      bindings.captured->listed_under = {{{.kind = KeyedObject::SCENE_INFO, .object = marked.scene_info},
                                          {.kind = KeyedObject::MESH_OBJECT, .object = skinned_mesh_object},
                                          {.kind = instanced_owner_kind, .object = instanced_owner},
                                          {.kind = KeyedObject::VERTEX_FACTORY, .object = key_parts.back()},
                                          {.kind = KeyedObject::INDEX_BUFFER, .object = (cpu_data_draw.indices == nullptr ? mesh_buffer : 0u)}}};
      ListRecordKey(HashedRecord::CAPTURED_CONSTANTS, draw_key, bindings.captured->listed_under);
    }
    const std::uint32_t previous_set = bindings.captured->latest;
    const std::uint32_t current_set = 1u - bindings.captured->latest;
    // A draw keeps its data from its second frame in a row and gets motion from its third: draws seen only once, such as
    // those reading a ring buffer at new offsets every frame, keep nothing. One with a lasting identity (an engine scene
    // object or mesh object) and a tessellated one, which keeps only constant buffers, keep it from
    // their first frame.
    const bool seen_last_frame = bindings.captured->frame != UINT64_MAX && bindings.captured->frame + 1u == resolve_state.player_render;
    // A draw whose key an earlier draw of this player render took keeps nothing and gets no last frame, no rebuild and no
    // replay: it would write into the buffers that draw's queued motion reads. Nor does a routed draw without a scene
    // info, or a mesh particle without its spawn serial: without the engine's identity its key may be another draw's of
    // last frame; it leaves the key to that draw.
    const bool without_identity = (marked.scene_info == 0u && marked.mesh_route != MeshRoute::NONE) || (marked.mesh_particle && !marked.particle_setup);
    const bool keeps_no_history = bindings.captured->frame == resolve_state.player_render || without_identity;
    bindings.keeps_data = !keeps_no_history
                          && (marked.tessellated || seen_last_frame || marked.scene_info != 0u || skinned_mesh_object != 0u
                              || marked.mesh_route == MeshRoute::WITH_OBJECT_ROWS);
    bindings.required_bytes = streamed_vertices * static_cast<UINT>(sizeof(float) * 4u);
#ifndef NDEBUG
    // A draw whose key came before in the frame, once its own last frame is known.
    auto count_repeated_key = [&] {
      if (occurrence == 0u) return;
      if (bindings.has_previous) {
        ++resolve_state.repeated_key_draws.with_own;
      } else {
        ++resolve_state.repeated_key_draws.without_own;
      }
    };
#endif

    // The engine rewrites a chunk's palette and morph deltas only in its mesh object's update: without one this frame,
    // the factory's palette is last frame's; with one, the pose it replaced gives it. A factory palette draw's palette is
    // last frame's unless its owner rewrote it this frame, which kept the rows it replaced.
    const ReplacedPose* replaced_pose = nullptr;
    if (const auto pose = resolve_state.replaced_poses.find(skinned_mesh_object); skinned_mesh_object != 0u && pose != resolve_state.replaced_poses.end()) {
      const auto& [mesh_object, found_pose] = *pose;
      replaced_pose = (found_pose.frame == frame ? &found_pose : nullptr);
    }
    const bool idle_skinned_mesh = skinned_mesh_object != 0u && replaced_pose == nullptr;
    std::span<const std::array<float, 12>> factory_palette;
    std::size_t palette_slots = bone_map.size();
    if (idle_skinned_mesh || factory_palette_draw) {
      const FactoryPalette palette = EngineFactoryPalette(next_skinned_draw.factory);
      std::span<const std::array<float, 12>> rows = PaletteRows(palette.array);
      if (factory_palette_draw) {
        palette_slots = palette.count;
#ifndef NDEBUG
        std::optional<std::uint32_t> off_thread_writes;
        {
          const std::shared_lock lock(apex_off_thread_writes.mutex);
          if (const auto written = apex_off_thread_writes.writes.find(reinterpret_cast<std::uintptr_t>(palette.array)); written != apex_off_thread_writes.writes.end()) {
            const auto& [array, writes] = *written;
            off_thread_writes = writes;
          }
        }
        if (off_thread_writes.has_value()) {
          ++resolve_state.apex_off_thread_draws.over;
          std::uint32_t& seen_writes = resolve_state.apex_seen_writes[reinterpret_cast<std::uintptr_t>(palette.array)];
          apex_written_off_thread = seen_writes != *off_thread_writes;
          seen_writes = *off_thread_writes;
          resolve_state.apex_off_thread_draws.written += (apex_written_off_thread ? 1u : 0u);
        }
#endif
        if (const auto replaced = resolve_state.replaced_palettes.find(reinterpret_cast<std::uintptr_t>(palette.array)); replaced != resolve_state.replaced_palettes.end()) {
          const auto& [array, replaced_palette] = *replaced;
          if (replaced_palette.frame == frame) {
            rows = replaced_palette.rows;
          }
        }
      }
      if (palette.first + palette.count <= rows.size()) {
        factory_palette = rows.subspan(palette.first, palette.count);
      }
    }
    // Three rows of an affine transform acting on column vectors, as the engine's palette holds a bone.
    using Affine = std::array<double, 12>;
    auto multiply = [](const Affine& left, const Affine& right) {
      Affine product = {};
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) {
          double value = (column == 3u ? left[row * 4u + 3u] : 0.0);
          for (std::size_t k = 0u; k < 3u; ++k) {
            value += left[row * 4u + k] * right[k * 4u + column];
          }
          product[row * 4u + column] = value;
        }
      }
      return product;
    };
    auto invert = [](const Affine& transform) -> std::optional<Affine> {
      const std::array<double, 3> a = {transform[0], transform[1], transform[2]};
      const std::array<double, 3> b = {transform[4], transform[5], transform[6]};
      const std::array<double, 3> c = {transform[8], transform[9], transform[10]};
      const double determinant = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
      if (determinant == 0.0) return std::nullopt;
      Affine inverse = {(b[1] * c[2] - b[2] * c[1]) / determinant, (a[2] * c[1] - a[1] * c[2]) / determinant, (a[1] * b[2] - a[2] * b[1]) / determinant, 0.0,
                        (b[2] * c[0] - b[0] * c[2]) / determinant, (a[0] * c[2] - a[2] * c[0]) / determinant, (a[2] * b[0] - a[0] * b[2]) / determinant, 0.0,
                        (b[0] * c[1] - b[1] * c[0]) / determinant, (a[1] * c[0] - a[0] * c[1]) / determinant, (a[0] * b[1] - a[1] * b[0]) / determinant, 0.0};
      for (std::size_t row = 0u; row < 3u; ++row) {
        inverse[row * 4u + 3u] = -(inverse[row * 4u] * transform[3] + inverse[row * 4u + 1u] * transform[7] + inverse[row * 4u + 2u] * transform[11]);
      }
      return inverse;
    };
    auto widen = [](const std::array<float, 12>& rows) {
      Affine wide = {};
      std::copy(rows.begin(), rows.end(), wide.begin());
      return wide;
    };
    // A LocalToWorld (rows acting on row vectors, the translation last) as palette rows.
    auto affine_of = [](const std::array<float, 16>& local_to_world) {
      Affine affine = {};
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 3u; ++column) {
          affine[row * 4u + column] = local_to_world[column * 4u + row];
        }
        affine[row * 4u + 3u] = local_to_world[12u + row];
      }
      return affine;
    };
    // The engine's quaternion, translation and scale to palette rows, in its arithmetic.
    auto bone_rows = [](const BoneTransform& bone) {
      const auto [x, y, z, w] = bone.rotation;
      const auto [tx, ty, tz, scale] = bone.translation_scale;
      const float x2 = (x + x) * scale;
      const float y2 = (y + y) * scale;
      const float z2 = (z + z) * scale;
      const float xx = x * x2;
      const float yy = y * y2;
      const float zz = z * z2;
      const float xy = x * y2;
      const float yz = y * z2;
      const float xz = x * z2;
      const float wx = w * x2;
      const float wy = w * y2;
      const float wz = w * z2;
      return std::array<float, 12>{scale - (zz + yy), xy - wz, xz + wy, tx,
                                   xy + wz, scale - (zz + xx), yz - wx, ty,
                                   xz - wy, yz + wx, scale - (yy + xx), tz};
    };
    // Why last frame's palette of the draw's chunk is unknown: a replaced pose serves only if its level of detail wrote
    // every bone of the chunk, and it drew morph deltas only if this draw reads them too.
    auto palette_unknown = [&]() -> std::optional<PreviousMiss> {
      if (idle_skinned_mesh || factory_palette_draw) {
        return (palette_slots != 0u && factory_palette.size() == palette_slots ? std::nullopt : std::optional(PreviousMiss::NO_BONES));
      }
      if (replaced_pose == nullptr) return PreviousMiss::NO_BONES;
      // Last frame's deltas without a morph stream this frame cannot be replayed.
      if (!morphing_chunk && replaced_pose->morphing) return PreviousMiss::MORPHING;
      // A bone outside last frame's level of detail's bone list holds no pose of last frame.
      if (!std::ranges::all_of(bone_map, [&](std::uint16_t bone) { return bone < replaced_pose->lod_bones.size() && replaced_pose->lod_bones[bone]; })) return PreviousMiss::NO_BONES;
      return std::nullopt;
    };
    // Uploads last frame's palette of the draw's chunk, as a buffer the size of the game's bone buffer, with fold applied
    // after each bone when given; why it could not, else none.
    auto upload_previous_palette = [&](const Affine* fold) -> std::optional<PreviousMiss> {
      if (const std::optional<PreviousMiss> unknown = palette_unknown(); unknown.has_value()) return unknown;
      ID3D11Buffer* const game_palette = bindings.current_constants[3];
      if (game_palette == nullptr) return PreviousMiss::NO_UPLOAD;
      D3D11_BUFFER_DESC palette_desc = {};
      game_palette->GetDesc(&palette_desc);
      std::vector<float> palette(palette_desc.ByteWidth / sizeof(float));
      if (palette_slots * 12u > palette.size()) return PreviousMiss::NO_UPLOAD;
      for (std::size_t slot = 0u; slot < palette_slots; ++slot) {
        std::array<float, 12> rows = {};
        if (replaced_pose == nullptr) {
          rows = factory_palette[slot];
        } else {
          rows = bone_rows(replaced_pose->bones[bone_map[slot]]);
        }
        float* const written = palette.data() + slot * 12u;
        if (fold == nullptr) {
          std::copy(rows.begin(), rows.end(), written);
          continue;
        }
        const Affine folded = multiply(*fold, widen(rows));
        std::transform(folded.begin(), folded.end(), written, [](double value) { return static_cast<float>(value); });
      }
      if (!UploadConstants(context, palette, &resolve_state.previous_palette,
                           "cannot create the previous bone palette buffer; skinned draws without last frame's positions keep their mask")) {
        return PreviousMiss::NO_UPLOAD;
      }
      return std::nullopt;
    };

    // The draw's view family's views of this frame and last frame (null without a record), and last frame's
    // PreViewTranslation, of the view whose buffers last frame's record holds.
    std::array<FamilyView, 2>* const view_state_records = DrawViewStateViews();
    const std::uint32_t previous_parity = static_cast<std::uint32_t>((frame - 1u) & 1u);
    bindings.current_view = (view_state_records != nullptr && (*view_state_records)[1u - previous_parity].frame == frame ? &(*view_state_records)[1u - previous_parity] : nullptr);
    bindings.previous_view = (view_state_records != nullptr && (*view_state_records)[previous_parity].frame + 1u == frame ? &(*view_state_records)[previous_parity] : nullptr);
    const std::array<float, 3>* previous_translation = (bindings.previous_view != nullptr ? &bindings.previous_view->translation : nullptr);
    // The draw's LocalToWorld as uploaded last frame (translated by that frame's PreViewTranslation): a mesh particle's as
    // drawn last frame, else the mesh's.
    auto previous_uploaded_local_to_world = [&]() -> std::optional<std::array<float, 16>> {
      if (marked.particle_setup) {
        if (!marked.material_setup || marked.scene_info == 0u || marked.shown_nowhere_last_frame || marked.added_since_last_render) return std::nullopt;
        return particle_last_local_to_world;
      }
      if (previous_translation == nullptr) return std::nullopt;
      std::optional<std::array<float, 16>> local_to_world = PreviousMeshLocalToWorld(marked);
      if (!local_to_world.has_value()) return std::nullopt;
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        (*local_to_world)[12u + axis] += (*previous_translation)[axis];
      }
      return local_to_world;
    };
    // A skinned draw's fold: last frame's LocalToWorld after this frame's inverse, applied after each bone so that this
    // frame's LocalToWorld (b0) places last frame's shape.
    // Why there is none, else none.
    auto skinned_fold = [&](Affine* fold) -> std::optional<PreviousMiss> {
      const std::optional<std::array<float, 16>> previous_local_to_world = previous_uploaded_local_to_world();
      if (!previous_local_to_world.has_value()) return (previous_translation == nullptr ? PreviousMiss::NO_VIEW_TRANSLATION : PreviousMiss::NO_LAST_TRANSFORM);
      const std::optional<Affine> current_inverse = invert(affine_of(next_mesh_transform.uploaded));
      if (!current_inverse.has_value()) return PreviousMiss::SINGULAR_TRANSFORM;
      *fold = multiply(*current_inverse, affine_of(*previous_local_to_world));
      return std::nullopt;
    };
    // The draw's object constants (VS b7) as the game uploaded them whole into the bound buffer, with last frame's
    // LocalToWorld rows (0-3) in place of this frame's, into rows; why there are none, else none.
    auto previous_object_rows = [&](std::vector<float>* rows) -> std::optional<PreviousMiss> {
      ID3D11Buffer* const object_constants = bindings.current_constants[7];
      const std::optional<std::array<float, 16>> previous_local_to_world = previous_uploaded_local_to_world();
      if (!previous_local_to_world.has_value()) return (previous_translation == nullptr ? PreviousMiss::NO_VIEW_TRANSLATION : PreviousMiss::NO_LAST_TRANSFORM);
      if (object_constants == nullptr) return PreviousMiss::NO_OBJECT_TRANSFORM;
      const auto uploaded = resolve_state.uploaded_constants.find(reinterpret_cast<std::uintptr_t>(object_constants));
      if (uploaded == resolve_state.uploaded_constants.end()) return PreviousMiss::NO_OBJECT_TRANSFORM;
      const auto& [handle, uploaded_rows] = *uploaded;
      D3D11_BUFFER_DESC object_desc = {};
      object_constants->GetDesc(&object_desc);
      // Only an upload of the whole buffer holds every value the shader reads.
      if (uploaded_rows.values.size() * sizeof(float) != object_desc.ByteWidth || uploaded_rows.values.size() % 4u != 0u) return PreviousMiss::NO_OBJECT_TRANSFORM;
      *rows = uploaded_rows.values;
      std::copy(previous_local_to_world->begin(), previous_local_to_world->end(), rows->begin());
      // The local vertex factory's determinant sign and WorldToLocal, from last frame's LocalToWorld as the engine computes
      // them; the other factories' draws keep this frame's rows.
      if (marked.particle_setup || !marked.mesh_transform_setup || next_mesh_transform.local_parameters == nullptr) return std::nullopt;
      const std::optional<std::array<float, 16>> previous_mesh = PreviousMeshLocalToWorld(marked);
      if (!previous_mesh.has_value()) return PreviousMiss::NO_LAST_TRANSFORM;
      const auto* local_parameters = static_cast<const std::byte*>(next_mesh_transform.local_parameters);
      // A bound parameter's first float and float count in the object constants, at most max_bytes; none when unbound.
      auto object_parameter = [&](std::size_t field, std::uint16_t max_bytes) -> std::optional<std::pair<std::size_t, std::size_t>> {
        const std::byte* const record = local_parameters + field;
        const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), max_bytes);
        if (bytes == 0u) return std::nullopt;
        return std::pair<std::size_t, std::size_t>{EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float), bytes / sizeof(float)};
      };
      auto in_object_constants = [&](std::size_t field, std::size_t first, std::size_t count) {
        return EngineField<std::uint16_t>(local_parameters + field, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == 7u && first + count <= rows->size();
      };
      if (const auto sign = object_parameter(LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD, sizeof(float)); sign.has_value()) {
        const auto& [first, count] = *sign;
        if (!in_object_constants(LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD, first, count)) return PreviousMiss::NO_OBJECT_TRANSFORM;
        // The engine's determinant down the first column, one binary32 operation per statement in its order, so that a
        // nearly singular matrix gets the engine's sign.
        const std::array<float, 16>& m = *previous_mesh;
        const std::array<float, 6> column_products = {m[5] * m[10], m[6] * m[9], m[1] * m[10], m[2] * m[9], m[1] * m[6], m[2] * m[5]};
        const std::array<float, 3> minors = {column_products[0] - column_products[1], column_products[2] - column_products[3], column_products[4] - column_products[5]};
        const std::array<float, 3> terms = {minors[0] * m[0], minors[1] * m[4], minors[2] * m[8]};
        const float leading = terms[0] - terms[1];
        const float determinant = leading + terms[2];
        (*rows)[first] = (determinant >= 0.f ? 1.f : -1.f);
      }
      if (const auto inverse_rows = object_parameter(LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD, sizeof(float) * 16u); inverse_rows.has_value()) {
        const auto& [first, count] = *inverse_rows;
        if (!in_object_constants(LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD, first, count)) return PreviousMiss::NO_OBJECT_TRANSFORM;
        assert(matrix_inverse != nullptr && "the local vertex factory's SetMesh is hooked without the engine's matrix inverse");
        std::array<float, 16> world_to_local = {};
        if (matrix_inverse(world_to_local.data(), nullptr, previous_mesh->data()) == nullptr) return PreviousMiss::SINGULAR_TRANSFORM;
        std::copy_n(world_to_local.begin(), count, rows->begin() + static_cast<std::ptrdiff_t>(first));
      }
      return std::nullopt;
    };
    // Uploads previous_object_rows into the add-on's object constants; why it could not, else none.
    auto upload_previous_object_transform = [&]() -> std::optional<PreviousMiss> {
      std::vector<float> rows;
      if (const std::optional<PreviousMiss> miss = previous_object_rows(&rows); miss.has_value()) return miss;
      if (!UploadConstants(context, rows, &resolve_state.previous_object_transform,
                           "cannot create the previous object constants buffer; moved static meshes and tessellated draws without their own last frame keep their mask")) {
        return PreviousMiss::NO_UPLOAD;
      }
      return std::nullopt;
    };

    const std::uint32_t view_slot = static_cast<std::uint32_t>(resolve_state.player_render & 1u);
    bindings.views_kept = bindings.current_view != nullptr && bindings.previous_view != nullptr;

    // Streams the engine rewrote this frame hold this frame's shape: a tessellated draw's velocity copies read last frame's
    // bytes in their place.
    bindings.previous_vertex_buffers = bindings.current_vertex_buffers;
    // The streams last frame's shape replays from: this frame's, with each stream the engine rewrote this frame replaced by
    // its bytes as the previous player render drew them. False when a rewritten stream has none.
    bindings.replayed_streams = bindings.current_vertex_buffers;
    bool streams_replayable = true;
    if (marked.pool_instanced) {
      PairPoolInstances(cmd_list, draw, bindings.current_vertex_buffers, &marked);
#ifndef NDEBUG
      if (marked.cpu_instanced) {
        cpu_paired = marked.cpu_last_frame != nullptr;
      }
#endif
    }
    bindings.instanced_last_frame = (marked.cpu_instanced ? &marked.cpu_last_frame : &rendering_mesh_emitter.last_frame);
    if (marked.sprite_quads && IsPlayerViewDraw()) {
      PairSpriteQuads(bindings.current_constants, &marked);
    }
    // The morph delta buffer of the draw's chunk at this frame's level of detail, whose last frame the engine's inputs
    // rebuild; without one, or written this frame and not bound, its last frame cannot be replayed.
    std::uintptr_t morph_buffer = 0u;
    if (skinned_mesh_object != 0u && morphing_chunk) {
      const auto* mesh_object = reinterpret_cast<const void*>(skinned_mesh_object);
      morph_buffer = MorphBufferKey(mesh_object, EngineField<std::int32_t>(EngineField<const void*>(mesh_object, MESH_OBJECT_DYNAMIC_DATA_FIELD), DYNAMIC_DATA_LOD_FIELD));
    }
    bool morph_deltas_unknown = skinned_mesh_object != 0u && morphing_chunk && morph_buffer == 0u;
    // An engine-written vertex buffer's bytes as the previous player render drew them, uploaded once per version into an
    // add-on copy; null without them (not drawn then, drawn in two versions, or not kept).
    auto previous_bytes = [&](std::uintptr_t buffer_key, const DrawnVersion& drawn) -> ID3D11Buffer* {
      if (drawn.frame + 1u != frame || drawn.bytes == nullptr) return nullptr;
      ReplayedStream& replayed = resolve_state.replayed_streams[buffer_key];
      if (replayed.copy != nullptr && replayed.version == drawn.version) return replayed.copy;
      const auto byte_width = static_cast<UINT>(drawn.bytes->size());
      if (replayed.copy != nullptr) {
        D3D11_BUFFER_DESC copy_desc = {};
        replayed.copy->GetDesc(&copy_desc);
        if (copy_desc.ByteWidth != byte_width) {
          replayed.copy->Release();
          replayed.copy = nullptr;
        }
      }
      if (replayed.copy == nullptr) {
        const D3D11_BUFFER_DESC copy_desc = {.ByteWidth = byte_width, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&copy_desc, nullptr, &replayed.copy); FAILED(result)) {
          WarnOnce("cannot create a copy of an engine-written vertex buffer; its draws without their own last frame keep their mask", result);
          return nullptr;
        }
      }
      context->UpdateSubresource(replayed.copy, 0u, nullptr, drawn.bytes->data(), 0u, 0u);
      replayed.version = drawn.version;
      return replayed.copy;
    };
    std::optional<UINT> morph_slot;
    // Whether a stream of a rebuilt rope draw took its last frame vertices.
    bool rope_vertices_bound = false;
    for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
      ID3D11Buffer* const buffer = bindings.current_vertex_buffers[slot];
      const StreamWrite& stream_write = stream_writes[slot];
      // A rope draw of last render's build replays this render's buffer, which holds that build's vertices.
      if (buffer == nullptr || !stream_write.written || marked.cached_rope_build) continue;
      // A rope draw rebuilt from its proxy's previous build replays the add-on's upload of the mesh builder's vertices at
      // last frame's positions, laid out as the engine copied the builder's vertices into this buffer.
      if (marked.rebuilt_rope_vertices != nullptr) {
        const RopeVerticesSource source = {.frame = frame, .proxy = rope_draw_call.proxy, .build = rope_draw_call.build};
        ID3D11Buffer*& uploaded = resolve_state.previous_rope_vertices;
        if (uploaded == nullptr || resolve_state.previous_rope_vertices_source != source) {
          resolve_state.previous_rope_vertices_source = {};
          const auto byte_width = static_cast<UINT>(marked.rebuilt_rope_vertices->size());
          if (uploaded != nullptr) {
            D3D11_BUFFER_DESC uploaded_desc = {};
            uploaded->GetDesc(&uploaded_desc);
            if (uploaded_desc.ByteWidth < byte_width) {
              uploaded->Release();
              uploaded = nullptr;
            }
          }
          if (uploaded == nullptr) {
            const D3D11_BUFFER_DESC uploaded_desc = {.ByteWidth = byte_width, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
            if (const HRESULT result = device->CreateBuffer(&uploaded_desc, nullptr, &uploaded); FAILED(result)) {
              WarnOnce("cannot create the buffer for a rope's last frame vertices; rebuilt rope draws keep their mask", result);
              streams_replayable = false;
              continue;
            }
          }
          const D3D11_BOX written_bytes = {.left = 0u, .top = 0u, .front = 0u, .right = byte_width, .bottom = 1u, .back = 1u};
          context->UpdateSubresource(uploaded, 0u, &written_bytes, marked.rebuilt_rope_vertices->data(), 0u, 0u);
          resolve_state.previous_rope_vertices_source = source;
        }
        bindings.replayed_streams[slot] = uploaded;
        rope_vertices_bound = true;
        continue;
      }
      const auto buffer_key = reinterpret_cast<std::uintptr_t>(buffer);
      if (marked.pool_instance_slot == slot || (marked.sprite_quads && slot == SPRITE_VERTEX_SLOT)) continue;
      // Bound in two slots, the slot its deltas are read from is not known.
      if (buffer_key == morph_buffer) {
        morph_deltas_unknown = morph_deltas_unknown || morph_slot.has_value();
        morph_slot = slot;
        continue;
      }
      // Without its own last frame, the draw's range is known in last frame's bytes only where that render drew the buffer at
      // one binding, this draw's.
      const DrawnVersion& previous_drawn = stream_write.previous_drawn;
      const bool same_range = !previous_drawn.several_bindings && previous_drawn.binding == std::pair<std::uint32_t, std::uint32_t>{bindings.vertex_offsets[slot], bindings.vertex_strides[slot]};
      ID3D11Buffer* const replayed = (same_range ? previous_bytes(buffer_key, previous_drawn) : nullptr);
      if (replayed == nullptr) {
        streams_replayable = false;
#ifndef NDEBUG
        ++resolve_state.unreplayed_stream_writers[stream_write.writer];
#endif
        continue;
      }
      bindings.replayed_streams[slot] = replayed;
    }
    // A rebuilt rope draw none of whose streams the engine wrote this frame would replay this build's positions.
    if (marked.rebuilt_rope_vertices != nullptr && !rope_vertices_bound) {
      streams_replayable = false;
    }
    // A morph delta buffer the engine rewrote this frame that the draw does not bind where the replay could replace it.
    if (morph_buffer != 0u && !morph_slot.has_value()) {
      engine_written.if_contains(morph_buffer, [&](const auto& entry) {
        const auto& [key, record] = entry;
        morph_deltas_unknown = WrittenSinceDrawn(record, frame);
      });
    }
    // An index buffer the engine wrote after the previous player render drew it holds no indices of last frame's shape. The
    // sprite fill's indices of quad i are 4i, 4i + 2, 4i + 3, 4i, 4i + 1, 4i + 2 in every render: this render's indices draw
    // last render's quads, replayed in this render's quad order. A rope draw replaying a build draws that build's indices.
    if (index_write.written && !marked.sprite_quads && !marked.replays_rope_build) {
      streams_replayable = false;
#ifndef NDEBUG
      ++resolve_state.unreplayed_stream_writers[index_write.writer];
#endif
    }
    // A stream or index buffer rewritten without last frame's bytes changed the mesh's shape: the camera's motion would not
    // hold for it.
    bindings.takes_mask = bindings.takes_mask || !streams_replayable;
    // Last frame's morph deltas of a morphing chunk whose buffer the engine rebuilt this frame: the engine's rebuild of
    // the targets and weights the replaced pose drew with (none: no deltas) at this frame's level of detail, with its
    // per-level filter; bound in place of the draw's delta stream. A target this frame's rebuild did not read may be gone.
    auto upload_previous_morph_deltas = [&]() -> std::optional<PreviousMiss> {
      if (morph_deltas_unknown) return PreviousMiss::MORPHING;
      if (!morph_slot.has_value()) return std::nullopt;
      const std::shared_ptr<const MorphInputs>& current = stream_writes[*morph_slot].morph_inputs;
      if (replaced_pose == nullptr || (replaced_pose->morphing && replaced_pose->morph_inputs == nullptr) || current == nullptr) return PreviousMiss::MORPHING;
      if (morph_fill_guard == nullptr || (*morph_fill_guard & 1u) == 0u) return PreviousMiss::MORPHING;
      const auto* mesh_object = reinterpret_cast<const void*>(skinned_mesh_object);
      const auto lod = EngineField<std::int32_t>(EngineField<const void*>(mesh_object, MESH_OBJECT_DYNAMIC_DATA_FIELD), DYNAMIC_DATA_LOD_FIELD);
      const auto* skeletal_mesh = EngineField<const std::byte*>(mesh_object, MESH_OBJECT_SKELETAL_MESH_FIELD);
      const std::byte* lod_model = EngineField<const std::byte* const*>(skeletal_mesh, SKELETAL_MESH_LOD_MODELS_FIELD)[lod];
      const auto vertex_count = EngineField<std::uint32_t>(lod_model, LOD_MODEL_VERTEX_COUNT_FIELD);
      // The chunks of one mesh replay the same deltas.
      MorphDeltasSource source = {.frame = frame,
                                  .mesh_object = skinned_mesh_object,
                                  .lod = lod,
                                  .drawn = (replaced_pose->morphing ? replaced_pose->morph_inputs : nullptr),
                                  .current = current};
      if (resolve_state.previous_morph_deltas != nullptr && resolve_state.previous_morph_deltas_source == source) {
        bindings.replayed_streams[*morph_slot] = resolve_state.previous_morph_deltas;
        return std::nullopt;
      }
      resolve_state.previous_morph_deltas_source = {};
      static const MorphInputs NO_MORPHS = {};
      const MorphInputs& drawn = (replaced_pose->morphing ? *replaced_pose->morph_inputs : NO_MORPHS);
      for (const auto& [target, weight] : drawn.targets) {
        if (std::ranges::none_of(current->targets, [&](const auto& pair) { return pair.first == target; })) return PreviousMiss::MORPHING;
      }
      std::vector<std::byte> deltas;
      deltas.resize(static_cast<std::size_t>(vertex_count) * 16u);
      for (std::size_t vertex = 0u; vertex < vertex_count; ++vertex) {
        std::copy(morph_fill_entry, morph_fill_entry + 16u, deltas.begin() + static_cast<std::ptrdiff_t>(vertex * 16u));
      }
      // The engine's packed tangent delta bytes: byte / 127.5 - 1 unpacked, x * 127.5 + 128 truncated and clamped packed.
      auto unpack = [](std::uint8_t packed) { return static_cast<float>(packed) * std::bit_cast<float>(0x3C008081u) + -1.0f; };
      auto pack = [](float unpacked) { return static_cast<std::byte>(std::clamp(static_cast<int>(unpacked * 127.5f + 128.0f), 0, 255)); };
      for (const auto& [target, weight] : drawn.targets) {
        const auto* target_object = reinterpret_cast<const void*>(target);
        if (target == 0u || lod >= EngineField<std::int32_t>(target_object, MORPH_TARGET_LOD_COUNT_FIELD)) continue;
        const std::byte* target_lod = EngineField<const std::byte*>(target_object, MORPH_TARGET_LOD_MODELS_FIELD) + static_cast<std::size_t>(lod) * 16u;
        const auto* target_vertices = EngineField<const std::byte*>(target_lod, MORPH_TARGET_LOD_VERTICES_FIELD);
        const float tangent_weight = (1.0f < weight ? 1.0f : weight);
        for (std::int32_t vertex = 0; vertex < EngineField<std::int32_t>(target_lod, MORPH_TARGET_LOD_VERTEX_COUNT_FIELD); ++vertex) {
          const std::byte* source = target_vertices + static_cast<std::size_t>(vertex) * 20u;
          const auto index = EngineField<std::uint16_t>(source, MORPH_VERTEX_INDEX_FIELD);
          if (index >= vertex_count) continue;
          std::byte* written = deltas.data() + static_cast<std::size_t>(index) * 16u;
          for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const float position = EngineField<float>(written, axis * 4u) + EngineField<float>(source, axis * 4u) * weight;
            std::memcpy(written + axis * 4u, &position, sizeof(float));
          }
          for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const float tangent = unpack(EngineField<std::uint8_t>(written, 12u + axis)) + unpack(EngineField<std::uint8_t>(source, 12u + axis)) * tangent_weight;
            written[12u + axis] = pack(tangent);
          }
          written[15] = std::byte{0x80};
        }
      }
      const auto byte_width = static_cast<UINT>(deltas.size());
      if (resolve_state.previous_morph_deltas != nullptr) {
        D3D11_BUFFER_DESC deltas_desc = {};
        resolve_state.previous_morph_deltas->GetDesc(&deltas_desc);
        if (deltas_desc.ByteWidth != byte_width) {
          resolve_state.previous_morph_deltas->Release();
          resolve_state.previous_morph_deltas = nullptr;
        }
      }
      if (resolve_state.previous_morph_deltas == nullptr) {
        const D3D11_BUFFER_DESC deltas_desc = {.ByteWidth = byte_width, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&deltas_desc, nullptr, &resolve_state.previous_morph_deltas); FAILED(result)) {
          WarnOnce("cannot create the previous morph delta buffer; morphing draws without their own last frame keep their mask", result);
          return PreviousMiss::NO_UPLOAD;
        }
      }
      context->UpdateSubresource(resolve_state.previous_morph_deltas, 0u, nullptr, deltas.data(), 0u, 0u);
      resolve_state.previous_morph_deltas_source = std::move(source);
      bindings.replayed_streams[*morph_slot] = resolve_state.previous_morph_deltas;
      return std::nullopt;
    };

    // The constant buffers a tessellated draw's velocity copies read as last frame's, by stage: its own kept engine bytes,
    // uploaded, or rebuilt from engine data.
    bindings.previous_vertex_offsets = bindings.vertex_offsets;
    bindings.previous_vertex_strides = bindings.vertex_strides;
    std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 3> own_constants = {};
    bindings.previous_vertex_constants = &own_constants[0];
    bindings.previous_hull_constants = &own_constants[1];
    bindings.previous_domain_constants = &own_constants[2];
    // Last frame's constants of a tessellated draw without its own, rebuilt from engine data.
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_vertex_constants = {};
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_hull_constants = {};
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_domain_constants = {};
    const std::uint64_t primitive_key = PrimitiveKey(marked.scene_info, marked.vertex_shader, marked.hull_shader_hash, marked.domain_shader_hash, index_buffer, index_offset, draw);
    // The slot 10 constants (vertex and domain stages) as last render's fill of the depth priority group whose fill the draw
    // reads: this thread's last base pass group, filled in this player render. None without both.
    auto last_group_fill_constants = [&]() -> const GroupConstants* {
      if (!last_group_fill.player || last_group_fill.frame != frame || LastRenderHistoryLost()) return nullptr;
      const auto group = resolve_state.group_constants.find(last_group_fill.group);
      if (group == resolve_state.group_constants.end()) return nullptr;
      const auto& [group_key, fills] = *group;
      return (fills[previous_parity].frame + 1u == frame && !fills[previous_parity].ambiguous ? &fills[previous_parity] : nullptr);
    };
    // Uploads that fill into the add-on's slot 10 buffer; why it could not, else none.
    auto upload_previous_group_constants = [&]() -> std::optional<PreviousMiss> {
      const GroupConstants* const last_fill = last_group_fill_constants();
      if (last_fill == nullptr) return PreviousMiss::NO_GROUP_CONSTANTS;
      if (!UploadConstants(context, last_fill->values, &resolve_state.previous_group_constants,
                           "cannot create a buffer for last frame's slot 10 constants; draws without their own last frame keep their mask")) {
        return PreviousMiss::NO_UPLOAD;
      }
      return std::nullopt;
    };
    // Rebuilds last frame's values of every engine-set slot of a stage the draw reads, into previous (the stage's bound
    // buffers); a slot the engine binds whole keeps this frame's. Why it could not, else none.
    auto rebuild_material_slots = [&](std::size_t stage, const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& bound,
                                      const auto& reads, std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>* previous) -> std::optional<PreviousMiss> {
      if (resolve_state.shader_state_rhi == nullptr) return PreviousMiss::NO_MATERIAL_COPY;
      for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
        if (!MaterialHistorySlot(stage, slot) || !reads(slot)) continue;
        const std::span<const float> current = RhiConstants(stage, slot, bound[slot]);
        if (current.empty()) continue;
        // A shadow replay tests the material's history, as the rebuild check does, and counts nothing.
        const std::optional<std::vector<float>> rows = RebuildLastFrameConstants(marked, primitive_key, index_write.lifetime, stage, slot, current, !bindings.has_previous);
        if (!rows.has_value()) return PreviousMiss::NO_MATERIAL_COPY;
        // Into the add-on's buffer for the stage's slot.
        ID3D11Buffer*& previous_slot = resolve_state.previous_slot_constants[static_cast<std::uint32_t>(stage * 16u + slot)];
        if (!UploadConstants(context, *rows, &previous_slot,
                             "cannot create a buffer for last frame's material constants; draws without their own last frame keep their mask")) {
          return PreviousMiss::NO_UPLOAD;
        }
        (*previous)[slot] = previous_slot;
      }
      return std::nullopt;
    };
#ifndef NDEBUG
    // Rebuild check: a constant buffer's values as the CPU last uploaded them, or null.
    auto uploaded_values = [&](ID3D11Buffer* buffer) -> const std::vector<float>* {
      if (buffer == nullptr) return nullptr;
      const auto found = resolve_state.uploaded_constants.find(reinterpret_cast<std::uintptr_t>(buffer));
      if (found == resolve_state.uploaded_constants.end()) return nullptr;
      const auto& [handle, uploaded] = *found;
      return &uploaded.values;
    };
    // Compares rebuilt values with the draw's own last frame's, row by row from first_row up to row_end. The check of the
    // engine-set slots tests the material's history: the primitive's own would compare a buffer with its own copy.
    auto check_rebuilt = [&](std::uint32_t stage_slot, const std::vector<float>* rebuilt, const std::vector<float>* own, std::size_t first_row, std::size_t row_end) {
      RebuildCheck& check = resolve_state.rebuild_checks[stage_slot];
      if (rebuilt == nullptr || own == nullptr || rebuilt->empty() || rebuilt->size() < row_end * 4u || own->size() < row_end * 4u) {
        ++check.unshadowed;
        return;
      }
      ++check.compared;
      bool differs = false;
      const std::size_t rows = std::min({rebuilt->size(), own->size(), row_end * 4u}) / 4u;
      for (std::size_t row = first_row; row < rows; ++row) {
        for (std::size_t component = 0u; component < 4u; ++component) {
          const float rebuilt_value = (*rebuilt)[row * 4u + component];
          const float own_value = (*own)[row * 4u + component];
          if (std::abs(rebuilt_value - own_value) > 1e-4f * std::max(1.f, std::abs(own_value))) {
            differs = true;
            if (row < check.rows.size()) {
              check.rows.set(row);
            }
            break;
          }
        }
      }
      check.differing += (differs ? 1u : 0u);
    };
#endif
    if (marked.tessellated) {
      const bool captured_last_frame = !keeps_no_history && !marked.added_since_last_render && bindings.captured->copied_frame != UINT64_MAX && bindings.captured->copied_frame + 1u == resolve_state.player_render;
      bindings.has_previous = captured_last_frame && bindings.views_kept && (!marked.mesh_particle || particle_last_local_to_world.has_value());
      // A slot its velocity copies read had no engine bytes at last frame's capture: last frame's shape is unknown, and no
      // rebuild stands in for it.
      if (captured_last_frame && bindings.captured->constants_without_engine_bytes[previous_set]) {
        bindings.has_previous = false;
        streams_replayable = false;
        bindings.takes_mask = true;
      }
#ifndef NDEBUG
      // A draw keeping no history is counted with the repeats or the draws without a scene info, not as a separate miss.
      if (!keeps_no_history) {
        if (!seen_last_frame) {
          ++resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::NOT_DRAWN)];
        } else if (bindings.captured->copied_frame == UINT64_MAX || bindings.captured->copied_frame + 1u != resolve_state.player_render) {
          ++resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::NO_COPIES)];
        } else if (captured_last_frame && bindings.captured->constants_without_engine_bytes[previous_set]) {
          ++resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::NO_ENGINE_CONSTANTS)];
        } else if (!bindings.views_kept) {
          ++resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::NO_VIEWS)];
        }
      }
#endif
      auto reads_previous = [&](std::size_t stage, UINT slot) { return marked.draws_velocity && marked.velocity_pipeline->previous_slots[stage][slot] != VelocityPipeline::NO_SLOT; };
      auto stage_constants = [&](std::size_t stage) -> const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& {
        if (stage == 0u) return bindings.current_constants;
        return (stage == 1u ? bindings.current_hull_constants : bindings.current_domain_constants);
      };
      // The engine's bytes of each constant buffer the velocity copies read, as large as the bound buffer: the RHI's CPU
      // copy of a slot its draw commits, or for its slot 10 buffer the global that buffer is filled from. A slot read without
      // them marks the capture.
      if (bindings.keeps_data) {
        bool without_engine_bytes = false;
        std::vector<float>& kept = bindings.captured->constants[current_set];
        std::vector<KeptConstantRange>& kept_ranges = bindings.captured->constant_ranges[current_set];
        kept.clear();
        kept_ranges.assign(3u * VERTEX_CONSTANT_SLOTS, {});
#ifndef NDEBUG
        ID3D11Buffer* const slot_10_buffer = (resolve_state.shader_state_rhi != nullptr ? EngineField<ID3D11Buffer*>(resolve_state.shader_state_rhi, RHI_SLOT_10_BUFFER) : nullptr);
        if (slot_10_buffer != nullptr && bindings.current_domain_constants[10] != nullptr && bindings.current_domain_constants[10] != slot_10_buffer) {
          ++resolve_state.other_domain_slot_10_buffers[marked.vertex_shader];
        }
        if (slot_10_buffer != nullptr && resolve_state.slot_10_buffer_bytes == 0u) {
          D3D11_BUFFER_DESC slot_10_desc = {};
          slot_10_buffer->GetDesc(&slot_10_desc);
          resolve_state.slot_10_buffer_bytes = slot_10_desc.ByteWidth;
        }
#endif
        for (std::size_t stage = 0u; stage < 3u; ++stage) {
          for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
            ID3D11Buffer* const bound = stage_constants(stage)[slot];
            if (!reads_previous(stage, slot) || bound == nullptr) continue;
            const std::span<const float> engine_bytes = EngineConstants(stage, slot, bound);
            if (engine_bytes.empty()) {
              without_engine_bytes = true;
#ifndef NDEBUG
              ++resolve_state.constant_slots_without_engine_bytes[{stage, slot, marked.vertex_shader}];
#endif
              continue;
            }
            const auto offset = static_cast<std::uint32_t>(kept.size());
            kept.insert(kept.end(), engine_bytes.begin(), engine_bytes.end());
            kept_ranges[stage * VERTEX_CONSTANT_SLOTS + slot] = {.offset = offset, .count = static_cast<std::uint32_t>(engine_bytes.size())};
#ifndef NDEBUG
            const std::vector<float>* const uploaded = uploaded_values(bound);
            std::size_t outcome = 2u;
            if (uploaded != nullptr) {
              const std::span<const std::byte> kept_bytes = std::as_bytes(std::span<const float>(kept).subspan(offset, engine_bytes.size()));
              const std::span<const std::byte> uploaded_bytes = std::as_bytes(std::span(*uploaded));
              const auto [kept_differing, uploaded_differing] = std::ranges::mismatch(kept_bytes, uploaded_bytes);
              const bool equal = kept_differing == kept_bytes.end() && uploaded_differing == uploaded_bytes.end();
              outcome = (equal ? 0u : 1u);
              if (!equal && resolve_state.kept_constants_notes.size() < 8u) {
                constexpr std::array<const char*, 3> STAGES = {"VS", "HS", "DS"};
                resolve_state.kept_constants_notes.push_back(std::format("VS 0x{:08X} {} b{}: {} bytes kept, {} uploaded, first differing row {}", marked.vertex_shader, STAGES[stage], slot,
                                                                         kept_bytes.size(), uploaded_bytes.size(), (kept_differing - kept_bytes.begin()) / 16));
              }
            }
            ++resolve_state.kept_constants_against_upload[static_cast<std::uint32_t>(stage * 16u + slot)][outcome];
#endif
          }
        }
        bindings.captured->constants_without_engine_bytes[current_set] = without_engine_bytes;
      }
      // Each stream as the draw bound it last frame: the same buffer (by its record), unwritten since, at last frame's
      // binding; else the engine's bytes of the buffer it bound then as the previous player render drew them, at that
      // binding. A slot neither gives holds last frame's shape nowhere: no rebuild replays it either.
      bool rebuilds_morph_slot = false;
      std::optional<PreviousMiss> history_morph_miss;
      bool other_streams_moved = false;
      const bool own_history = bindings.has_previous;
      for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
        const auto current_stream = reinterpret_cast<std::uintptr_t>(bindings.current_vertex_buffers[slot]);
        const std::uint64_t current_lifetime = stream_writes[slot].lifetime;
        if (bindings.keeps_data) {
          bindings.captured->vertex_streams[current_set][slot] = current_stream;
          bindings.captured->vertex_stream_lifetimes[current_set][slot] = current_lifetime;
          bindings.captured->vertex_stream_versions[current_set][slot] = stream_writes[slot].version;
          bindings.captured->vertex_offsets[current_set][slot] = bindings.vertex_offsets[slot];
          bindings.captured->vertex_strides[current_set][slot] = bindings.vertex_strides[slot];
        }
        if (!own_history) continue;
        const std::uintptr_t previous_stream = bindings.captured->vertex_streams[previous_set][slot];
        const std::uint64_t previous_lifetime = bindings.captured->vertex_stream_lifetimes[previous_set][slot];
        bindings.previous_vertex_offsets[slot] = bindings.captured->vertex_offsets[previous_set][slot];
        bindings.previous_vertex_strides[slot] = bindings.captured->vertex_strides[previous_set][slot];
        other_streams_moved = other_streams_moved
                              || (morph_slot != slot && (previous_stream != 0u || current_stream != 0u)
                                  && (previous_stream != current_stream || previous_lifetime != current_lifetime || bindings.previous_vertex_offsets[slot] != bindings.vertex_offsets[slot]
                                      || bindings.previous_vertex_strides[slot] != bindings.vertex_strides[slot]));
        // A slot the draw left unbound last frame is read unbound again.
        if (previous_stream == 0u) {
          bindings.previous_vertex_buffers[slot] = nullptr;
          continue;
        }
        if (previous_stream == current_stream && previous_lifetime != 0u && previous_lifetime == current_lifetime
            && stream_writes[slot].version == bindings.captured->vertex_stream_versions[previous_set][slot]) continue;
        // A morph delta buffer's last frame is the engine-data rebuild's at this frame's level of detail: it joins this
        // history only when the draw bound the same buffer last frame, else the whole draw is rebuilt. The other slots are
        // checked either way: one this history cannot reproduce blocks the rebuild too.
        if (morph_slot == slot) {
          rebuilds_morph_slot = previous_lifetime != 0u && previous_stream == current_stream && previous_lifetime == current_lifetime;
          // Inputs of another buffer or version than the one this draw read leave its last frame's deltas unknown.
          if (rebuilds_morph_slot
              && (replaced_pose == nullptr || !replaced_pose->morphing || replaced_pose->morph_lifetime != previous_lifetime
                  || replaced_pose->morph_version != bindings.captured->vertex_stream_versions[previous_set][slot])) {
            rebuilds_morph_slot = false;
            morph_deltas_unknown = true;
          }
          bindings.has_previous = bindings.has_previous && rebuilds_morph_slot;
          continue;
        }
        // The version the previous player render drew, when it is the one this draw read.
        DrawnVersion previous_drawn;
        engine_written.if_contains(previous_stream, [&](const auto& entry) {
          const auto& [buffer, record] = entry;
          const DrawnVersion& drawn = record.drawn[(frame - 1u) & 1u];
          if (previous_lifetime != 0u && record.lifetime == previous_lifetime && drawn.version == bindings.captured->vertex_stream_versions[previous_set][slot]) {
            previous_drawn = drawn;
          }
        });
        if (ID3D11Buffer* const replayed = previous_bytes(previous_stream, previous_drawn); replayed != nullptr) {
          bindings.previous_vertex_buffers[slot] = replayed;
          continue;
        }
#ifndef NDEBUG
        resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::REWRITTEN_STREAM)] += (bindings.has_previous ? 1u : 0u);
#endif
        bindings.has_previous = false;
        streams_replayable = false;
        bindings.takes_mask = true;
      }
      // Nor do indices the engine rewrote this frame, or another index buffer at last frame's address, hold last frame's
      // shape; nor are last frame's streams read through another input layout's elements.
      const std::uint64_t previous_index_lifetime = bindings.captured->index_lifetimes[previous_set];
      const bool input_layout_changed = drawn_streams.input_layout != bindings.captured->input_layouts[previous_set];
      if (bindings.keeps_data) {
        bindings.captured->index_lifetimes[current_set] = index_write.lifetime;
        bindings.captured->input_layouts[current_set] = drawn_streams.input_layout;
      }
      if (index_write.written || index_write.lifetime != previous_index_lifetime || input_layout_changed) {
#ifndef NDEBUG
        resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::REWRITTEN_STREAM)] += (bindings.has_previous ? 1u : 0u);
#endif
        bindings.has_previous = false;
      }
      // The morph slot's rebuilt deltas, bound at this frame's binding; without them, the whole draw is rebuilt, with the
      // same miss.
      if (bindings.has_previous && rebuilds_morph_slot) {
        history_morph_miss = upload_previous_morph_deltas();
        if (history_morph_miss.has_value()) {
          bindings.has_previous = false;
        } else {
          bindings.previous_vertex_buffers[*morph_slot] = bindings.replayed_streams[*morph_slot];
          bindings.previous_vertex_offsets[*morph_slot] = bindings.vertex_offsets[*morph_slot];
          bindings.previous_vertex_strides[*morph_slot] = bindings.vertex_strides[*morph_slot];
        }
      }
      // Last frame's constants: the engine's bytes the draw kept, uploaded into the add-on's buffer for each slot. A failed
      // upload leaves last frame's shape unknown: the draw takes the mask.
      if (bindings.has_previous) {
        bool uploaded = true;
        const std::span<const float> kept = bindings.captured->constants[previous_set];
        const std::vector<KeptConstantRange>& kept_ranges = bindings.captured->constant_ranges[previous_set];
        for (std::size_t stage = 0u; stage < 3u && uploaded && !kept_ranges.empty(); ++stage) {
          for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS && uploaded; ++slot) {
            const KeptConstantRange& range = kept_ranges[stage * VERTEX_CONSTANT_SLOTS + slot];
            if (range.count == 0u) continue;
            ID3D11Buffer*& previous_slot = resolve_state.previous_slot_constants[static_cast<std::uint32_t>(stage * 16u + slot)];
            uploaded = UploadConstants(context, kept.subspan(range.offset, range.count), &previous_slot,
                                       "cannot create a buffer for last frame's constants; tessellated draws with their own last frame keep their mask");
            own_constants[stage][slot] = previous_slot;
          }
        }
        if (!uploaded) {
#ifndef NDEBUG
          ++resolve_state.history_misses[static_cast<std::size_t>(HistoryMiss::NO_ENGINE_CONSTANTS)];
#endif
          bindings.has_previous = false;
          streams_replayable = false;
          bindings.takes_mask = true;
        }
      }
      // The rebuild this history falls back to replays this frame's streams at this frame's bindings, through this frame's
      // input layout: not last frame's when this history shows a stream bound otherwise or another layout then.
      if (own_history && !bindings.has_previous && (other_streams_moved || input_layout_changed)) {
        streams_replayable = false;
        bindings.takes_mask = true;
      }
#ifndef NDEBUG
      count_repeated_key();
#endif
      if (bindings.keeps_data) {
        bindings.captured->latest = current_set;
        bindings.captured->copied_frame = resolve_state.player_render;
      }

      // A draw of the player view, whose per-view buffers and material history the frame keeps.
      const bool player_view_draw = IsPlayerViewDraw();
#ifndef NDEBUG
      // Rebuild check: a draw with its own last frame compares what the rebuild would bind with its own copies' values.
      if (bindings.has_previous && player_view_draw && marked.scene_info != 0u) {
        if (const auto own_entry = resolve_state.draw_constants.find(draw_key); own_entry != resolve_state.draw_constants.end()) {
          const auto& [own_key, own_frames] = *own_entry;
          const DrawConstants& own = own_frames[previous_parity];
          for (std::size_t stage = 0u; stage < 3u && own.frame + 1u == frame; ++stage) {
            for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
              if (!reads_previous(stage, slot) || (marked.skinned && stage == 0u && slot == 3u)) continue;
              const std::uint32_t stage_slot = static_cast<std::uint32_t>(stage * 16u + slot);
              const auto own_values = own.values.find(stage_slot);
              const std::vector<float>* own_slot_values = nullptr;
              if (own_values != own.values.end()) {
                const auto& [key, values] = *own_values;
                own_slot_values = &values;
              }
              const std::vector<float>* rebuilt = uploaded_values(stage_constants(stage)[slot]);
              std::vector<float> rebuilt_values;
              const auto per_view = std::ranges::find(PER_VIEW_STAGE_SLOTS, std::pair<std::size_t, UINT>(stage, slot));
              if (per_view != PER_VIEW_STAGE_SLOTS.end()) {
                const auto copy = static_cast<std::size_t>(per_view - PER_VIEW_STAGE_SLOTS.begin());
                rebuilt = (bindings.previous_view != nullptr && bindings.previous_view->stage_frames[copy] + 1u == frame ? &bindings.previous_view->stage_values[copy] : nullptr);
              } else if (slot == 10u) {
                const GroupConstants* const last_fill = last_group_fill_constants();
                rebuilt = (last_fill != nullptr ? &last_fill->values : nullptr);
              } else if (MaterialHistorySlot(stage, slot) && !RhiConstants(stage, slot, stage_constants(stage)[slot]).empty()) {
                const std::optional<std::vector<float>> material_rows = RebuildLastFrameConstants(marked, primitive_key, index_write.lifetime, stage, slot, RhiConstants(stage, slot, stage_constants(stage)[slot]),
                                                                                                  false);
                rebuilt_values = material_rows.value_or(std::vector<float>());
                rebuilt = (material_rows.has_value() ? &rebuilt_values : nullptr);
                // A skinned draw keeps this frame's LocalToWorld by design: only the other rows are compared.
                if (marked.skinned && stage == 0u && slot == next_skinned_draw.transform_slot && rebuilt != nullptr && own_slot_values != nullptr) {
                  const std::size_t first = next_skinned_draw.transform_offset / sizeof(float);
                  const std::size_t last = std::min({rebuilt_values.size(), own_slot_values->size(), first + next_skinned_draw.transform_bytes / sizeof(float)});
                  for (std::size_t value = first; value < last; ++value) {
                    rebuilt_values[value] = (*own_slot_values)[value];
                  }
                }
              } else if (stage == 0u && slot == 1u) {
                rebuilt = (bindings.previous_view != nullptr ? &bindings.previous_view->view_values : nullptr);
              } else if (stage == 0u && slot == 7u && rebuilt != nullptr) {
                rebuilt = (previous_object_rows(&rebuilt_values).has_value() ? nullptr : &rebuilt_values);
              }
              check_rebuilt(stage_slot, rebuilt, own_slot_values, 0u, marked.declared_rows[stage][slot]);
            }
          }
        }
      }
      // The first draw of a key keeps the snapshot its history belongs to.
      if (marked.draws_velocity && !keeps_no_history) {
        DrawConstants& own = resolve_state.draw_constants[draw_key][view_slot];
        own.frame = frame;
        own.values.clear();
        for (std::size_t stage = 0u; stage < 3u; ++stage) {
          for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
            if (const std::vector<float>* values = uploaded_values(stage_constants(stage)[slot]); reads_previous(stage, slot) && values != nullptr) {
              own.values[static_cast<std::uint32_t>(stage * 16u + slot)] = *values;
            }
          }
        }
      }
#endif

      // Without its own, a draw rebuilds last frame's constants from engine data, over last frame's streams: the per-view buffers from last frame's copies, the material's
      // from its last frame's draw, the transform from the primitive's before this frame's update (a skinned draw's folded
      // into last frame's palette); the rest are this frame's.
      if (!bindings.has_previous && !keeps_no_history && bindings.views_kept && marked.draws_velocity && streams_replayable) {
        rebuilt_vertex_constants = bindings.current_constants;
        rebuilt_hull_constants = bindings.current_hull_constants;
        rebuilt_domain_constants = bindings.current_domain_constants;
        std::optional<PreviousMiss> miss;
        if (marked.apex_chunks) {
          miss = PreviousMiss::APEX_CHUNKS;
        } else if (!player_view_draw || marked.scene_info == 0u || (marked.skinned && skinned_mesh_object == 0u && !factory_palette_draw)) {
          miss = PreviousMiss::NO_SETUP;
        } else if (marked.shown_nowhere_last_frame) {
          miss = PreviousMiss::NO_LAST_TRANSFORM;
        }
        for (std::size_t copy = 0u; copy < PER_VIEW_STAGE_SLOTS.size() && !miss.has_value(); ++copy) {
          const auto& [stage, slot] = PER_VIEW_STAGE_SLOTS[copy];
          if (!reads_previous(stage, slot)) continue;
          if (bindings.previous_view == nullptr || bindings.previous_view->stage_frames[copy] + 1u != frame || bindings.previous_view->stage_views[copy] == nullptr) {
            miss = PreviousMiss::NO_VIEW_COPIES;
          } else {
            (stage == 1u ? rebuilt_hull_constants : rebuilt_domain_constants)[slot] = bindings.previous_view->stage_views[copy];
          }
        }
        if (!miss.has_value() && reads_previous(0u, 1u)) {
          if (bindings.previous_view != nullptr) {
            rebuilt_vertex_constants[1] = bindings.previous_view->view;
          } else {
            miss = PreviousMiss::NO_VIEW_COPIES;
          }
        }
        for (std::size_t stage = 0u; stage < 3u && !miss.has_value(); ++stage) {
          std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& rebuilt = (stage == 0u ? rebuilt_vertex_constants : (stage == 1u ? rebuilt_hull_constants : rebuilt_domain_constants));
          miss = rebuild_material_slots(stage, stage_constants(stage), [&](UINT slot) { return reads_previous(stage, slot); }, &rebuilt);
        }
        if (!miss.has_value() && (reads_previous(0u, 10u) || reads_previous(2u, 10u))) {
          miss = upload_previous_group_constants();
          if (!miss.has_value()) {
            rebuilt_vertex_constants[10] = resolve_state.previous_group_constants;
            rebuilt_domain_constants[10] = resolve_state.previous_group_constants;
          }
        }
        if (!miss.has_value() && marked.skinned) {
          Affine fold = {};
          miss = skinned_fold(&fold);
          if (!miss.has_value()) {
            miss = upload_previous_palette(&fold);
            rebuilt_vertex_constants[3] = resolve_state.previous_palette;
          }
          if (!miss.has_value()) {
            miss = (history_morph_miss.has_value() ? history_morph_miss : upload_previous_morph_deltas());
          }
        } else if (!miss.has_value() && reads_previous(0u, 7u)) {
          miss = upload_previous_object_transform();
          rebuilt_vertex_constants[7] = resolve_state.previous_object_transform;
        }
        if (!miss.has_value()) {
          bindings.previous_vertex_constants = &rebuilt_vertex_constants;
          bindings.previous_hull_constants = &rebuilt_hull_constants;
          bindings.previous_domain_constants = &rebuilt_domain_constants;
          bindings.previous_vertex_buffers = bindings.replayed_streams;
          bindings.previous_vertex_offsets = bindings.vertex_offsets;
          bindings.previous_vertex_strides = bindings.vertex_strides;
          bindings.has_previous = true;
        }
#ifndef NDEBUG
        if (miss.has_value()) {
          ++resolve_state.previous_misses[static_cast<std::size_t>(*miss)];
        } else {
          ++resolve_state.tessellated_rebuilds;
        }
#endif
      }
    } else {
      ID3D11Buffer* previous_positions = bindings.captured->positions[bindings.captured->latest_positions];
      D3D11_BUFFER_DESC positions_desc = {};
      if (previous_positions != nullptr) {
        previous_positions->GetDesc(&positions_desc);
      }
      const bool positions_kept = previous_positions != nullptr && bindings.captured->positions_frame + 1u == resolve_state.player_render;
      // Positions streamed out in last frame's index order pair with this frame's only while the indices are last frame's,
      // which an index buffer the engine wrote since does not show; the engine's draw from CPU data keys its indices' bytes.
      // A pool's instance k is not last frame's instance k: it always rebuilds last frame from the paired records.
      const bool same_vertex_count = positions_desc.ByteWidth == bindings.required_bytes;
      bindings.has_previous = !keeps_no_history && !marked.added_since_last_render && positions_kept && same_vertex_count && bindings.views_kept && !marked.pool_instanced && !marked.sprite_quads
                              && (!marked.mesh_particle || particle_last_local_to_world.has_value())
                              && (cpu_data_draw.indices != nullptr || (!index_write.written && index_write.lifetime == bindings.captured->positions_index_lifetime));
#ifndef NDEBUG
      if (marked.physx_pool) {
        ResolveState::ParticleDraws& pool_draws = resolve_state.particle_draws;
        pool_draws.instanced_without_stream += (marked.pool_instance_stream ? 0u : 1u);
        if (!marked.pool_translation.has_value()) {
          ++pool_draws.instanced_without_parameter;
        } else {
          const auto& [slot, offset, size, conflicting] = *marked.pool_translation;
          ++pool_draws.instanced_with_parameter;
          pool_draws.translation_parameters.try_emplace(marked.vertex_shader, std::array<std::uint16_t, 4>{slot, offset, size, conflicting});
          const std::span<const float> constants = RhiConstants(0u, slot, (slot < VERTEX_CONSTANT_SLOTS ? bindings.current_constants[slot] : nullptr));
          const std::span<const std::byte> constant_bytes = std::as_bytes(constants);
          if (conflicting) {
            ++pool_draws.instanced_conflicting_parameter;
          } else if (size == 0u) {
            ++pool_draws.instanced_unwritten_parameter;
          } else if (std::size_t{offset} + size > constant_bytes.size()) {
            ++pool_draws.instanced_unreadable_translation;
          } else {
            std::array<float, 3> expected = engine_view.translation;
            expected[2] += EngineField<float>(rendering_mesh_emitter.data, MESH_DATA_Z_OFFSET_FIELD);
            std::array<float, 3> written = {};
            std::memcpy(written.data(), constant_bytes.data() + offset, size);
            const bool view_translation = std::memcmp(written.data(), expected.data(), size) == 0;
            pool_draws.instanced_other_translation += (view_translation ? 0u : 1u);
            if (!view_translation && pool_draws.translation_sample.empty()) {
              std::string written_text;
              for (const float value : std::span(written).first(size / sizeof(float))) {
                written_text += std::format("{}{}", (written_text.empty() ? "" : ", "), value);
              }
              pool_draws.translation_sample = std::format(
                  "VS 0x{:08X}, {} instances, slot {} offset {} size {} of {} bytes: ({}), view plus ZOffset ({}, {}, {}) of view state 0x{:08X}, "
                  "player view draw {}, family translation {}, view set up this frame {}, last frame's records paired {}",
                  marked.vertex_shader, draw.instance_count, slot, offset, size, constant_bytes.size(), written_text,
                  expected[0], expected[1], expected[2], engine_view.view_state, IsPlayerViewDraw(), HasFamilyTranslation(), engine_view.frame == resolve_state.player_render,
                  *bindings.instanced_last_frame != nullptr);
            }
          }
        }
      } else if (marked.cpu_instanced) {
        ResolveState::ParticleDraws& cpu_draws = resolve_state.particle_draws;
        cpu_draws.cpu_instanced_without_stream += (marked.pool_instance_stream ? 0u : 1u);
        if (!marked.pool_translation.has_value() || marked.pool_translation->conflicting) {
          ++cpu_draws.cpu_instanced_without_parameter;
        } else if (marked.pool_translation->size != 0u) {
          const auto& [slot, offset, size, conflicting] = *marked.pool_translation;
          const std::span<const float> constants = RhiConstants(0u, slot, (slot < VERTEX_CONSTANT_SLOTS ? bindings.current_constants[slot] : nullptr));
          const std::span<const std::byte> constant_bytes = std::as_bytes(constants);
          if (std::size_t{offset} + size <= constant_bytes.size()) {
            std::array<float, 3> written = {};
            std::memcpy(written.data(), constant_bytes.data() + offset, size);
            cpu_draws.cpu_instanced_other_translation += (std::memcmp(written.data(), engine_view.translation.data(), size) == 0 ? 0u : 1u);
          }
        }
      }
#endif
#ifndef NDEBUG
      count_repeated_key();
      if (apex_written_off_thread && bindings.has_previous) {
        ++resolve_state.apex_off_thread_draws.with_own;
      } else if (apex_written_off_thread) {
        ++resolve_state.apex_off_thread_draws.without_own;
      }
      // Rebuild check: a moved static mesh with its own last frame compares the object constants a replay would upload,
      // up to the rows its shader declares, with its own of last frame.
      if (!marked.skinned && marked.mesh_route == MeshRoute::WITH_OBJECT_ROWS && marked.reads_object_transform) {
        constexpr std::uint32_t STATIC_OBJECT = 3u * 16u + 7u;
        auto& own_frames = resolve_state.draw_constants[draw_key];
        const DrawConstants& own = own_frames[previous_parity];
        if (bindings.has_previous && marked.material_setup && marked.scene_info != 0u && own.frame + 1u == frame) {
          std::vector<float> rebuilt;
          const bool rebuilds = !previous_object_rows(&rebuilt).has_value();
          const auto own_values = own.values.find(STATIC_OBJECT);
          const std::vector<float>* own_slot_values = nullptr;
          if (own_values != own.values.end()) {
            const auto& [key, values] = *own_values;
            own_slot_values = &values;
          }
          check_rebuilt(STATIC_OBJECT, (rebuilds ? &rebuilt : nullptr), own_slot_values, 0u, marked.declared_rows[0][7]);
          // Transform note: rows 0-3 of what the replay would upload against its own of last frame, and what the traces show.
          auto local_to_world_differs = [](std::span<const float> first, std::span<const float> second) {
            for (std::size_t value = 0u; value < 16u; ++value) {
              if (std::abs(first[value] - second[value]) > 1e-4f * std::max(1.f, std::abs(second[value]))) return true;
            }
            return false;
          };
          auto translated = [](std::array<float, 16> local_to_world, const std::array<float, 3>& translation) {
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
              local_to_world[12u + axis] += translation[axis];
            }
            return local_to_world;
          };
          std::array<std::uint32_t, TRANSFORM_NOTE_NAMES.size()>& note = resolve_state.transform_note;
          if (rebuilds && own_slot_values != nullptr && own_slot_values->size() >= 16u) {
            ++note[0];
            if (local_to_world_differs(rebuilt, *own_slot_values)) {
              ++note[1];
              const TransformTrace* now_trace = nullptr;
              const TransformTrace* last_trace = nullptr;
              if (const auto traces = resolve_state.transform_traces.find(marked.scene_info); traces != resolve_state.transform_traces.end()) {
                const auto& [traced_scene_info, frames] = *traces;
                now_trace = (frames[frame & 1u].frame == frame ? &frames[frame & 1u] : nullptr);
                last_trace = (frames[previous_parity].frame + 1u == frame ? &frames[previous_parity] : nullptr);
              }
              const std::array<float, 16> proxy_now = EngineField<std::array<float, 16>>(EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD), PROXY_LOCAL_TO_WORLD_FIELD);
              const std::vector<float>* uploaded_now = uploaded_values(bindings.current_constants[7]);
              const bool updated_now = now_trace != nullptr && now_trace->updates != 0u;
              const bool updated_last = last_trace != nullptr && last_trace->updates != 0u;
              const bool upload_readable = uploaded_now != nullptr && uploaded_now->size() >= 16u;
              const std::span<const float> rhi_now = RhiConstants(0u, 7u, bindings.current_constants[7]);
              const bool rhi_readable = rhi_now.size() >= 16u;
              const NT_TIB* const thread_block = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
              const bool element_on_stack = marked.mesh_transform_setup && next_mesh_transform.mesh >= reinterpret_cast<std::uintptr_t>(thread_block->StackLimit)
                                            && next_mesh_transform.mesh < reinterpret_cast<std::uintptr_t>(thread_block->StackBase);
              const bool static_mesh_element = marked.mesh_transform_setup && !element_on_stack
                                               && EngineField<std::uintptr_t>(reinterpret_cast<const void*>(next_mesh_transform.mesh), STATIC_MESH_SCENE_INFO_FIELD) == marked.scene_info;
              const std::array<bool, TRANSFORM_NOTE_NAMES.size() - 2u> flags = {
                  updated_now, updated_last, last_trace != nullptr && last_trace->updates_after_draw != 0u, last_trace != nullptr && last_trace->updates >= 2u,
                  !updated_now && !updated_last,
                  upload_readable && local_to_world_differs(*uploaded_now, translated(proxy_now, bindings.current_view->translation)),
                  last_trace != nullptr && last_trace->drawn_frame + 1u == frame && !local_to_world_differs(translated(last_trace->drawn, *previous_translation), *own_slot_values),
                  marked.mesh_transform_setup, rhi_readable,
                  upload_readable && rhi_readable && !local_to_world_differs(*uploaded_now, rhi_now),
                  upload_readable && marked.mesh_transform_setup && !local_to_world_differs(*uploaded_now, next_mesh_transform.uploaded),
                  rhi_readable && marked.mesh_transform_setup && !local_to_world_differs(rhi_now, next_mesh_transform.uploaded),
                  element_on_stack, static_mesh_element, marked.mesh_transform_setup && !element_on_stack && !static_mesh_element,
                  last_trace != nullptr && last_trace->elements.size() > 1u, last_trace != nullptr && last_trace->local_to_worlds.size() > 1u,
                  last_trace != nullptr && std::ranges::any_of(last_trace->local_to_worlds, [&](const std::array<float, 16>& drawn) { return !local_to_world_differs(drawn, *own_slot_values); }),
                  marked.mesh_transform_setup && last_trace != nullptr && std::ranges::find(last_trace->elements, next_mesh_transform.mesh) != last_trace->elements.end(),
                  occurrence != 0u};
              const auto proxy_vtable = EngineField<std::uintptr_t>(EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD), VTABLE_FIELD);
              ++resolve_state.transform_proxy_vtables[proxy_vtable];
              std::string sample = std::format("VS 0x{:08X} scene info 0x{:08X} proxy vtable 0x{:08X} element 0x{:08X}, last frame {} elements {} LocalToWorlds:", marked.vertex_shader,
                                               marked.scene_info, proxy_vtable, (marked.mesh_transform_setup ? next_mesh_transform.mesh : 0u),
                                               (last_trace != nullptr ? last_trace->elements.size() : 0u), (last_trace != nullptr ? last_trace->local_to_worlds.size() : 0u));
              for (std::size_t flag = 0u; flag < flags.size(); ++flag) {
                note[2u + flag] += (flags[flag] ? 1u : 0u);
                if (flags[flag]) {
                  sample += std::format(" {};", TRANSFORM_NOTE_NAMES[2u + flag]);
                }
              }
              if (resolve_state.transform_samples.size() < 4u) {
                resolve_state.transform_samples.push_back(std::move(sample));
              }
            }
          }
        }
        if (marked.material_setup && marked.scene_info != 0u) {
          TransformTrace& trace = FrameTransformTrace(marked.scene_info);
          trace.drawn_frame = frame;
          trace.drawn = EngineField<std::array<float, 16>>(EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD), PROXY_LOCAL_TO_WORLD_FIELD);
        }
        if (!keeps_no_history) {
          DrawConstants& now = own_frames[view_slot];
          now.frame = frame;
          now.values.clear();
          if (const std::vector<float>* values = uploaded_values(bindings.current_constants[7]); values != nullptr) {
            now.values[STATIC_OBJECT] = *values;
          }
        }
      }
#endif
#ifndef NDEBUG
      if (marked.cpu_built) {
        ++resolve_state.cpu_built_captures;
        resolve_state.cpu_built_with_history += (bindings.has_previous ? 1u : 0u);
      }
#endif
      // A draw keeping no history is counted with the repeats or the draws without a scene info, not as a separate miss.
      if (!keeps_no_history) {
        if (!positions_kept) {
#ifndef NDEBUG
          if (marked.shader_animated && resolve_state.position_notes < 8u) {
            ++resolve_state.position_notes;
            const auto last_frame_occurrences = resolve_state.previous_draw_occurrences.find(draw_key);
            const std::uint32_t last_frame_draws = (last_frame_occurrences == resolve_state.previous_draw_occurrences.end() ? 0u : last_frame_occurrences->second);
            resolve_state.history_notes.push_back(std::format(
                "no positions from last frame: VS 0x{:08X} scene info 0x{:08X} material 0x{:08X} index buffer 0x{:X} at {} (written this frame {}) "
                "count {} first {} base vertex {} occurrence {}; this draw key drawn {} times last frame; draw key seen last frame {}, positions of frame {}",
                marked.vertex_shader, marked.scene_info, marked.material, index_buffer, index_offset, index_write.written, draw.count, draw.first, draw.base_vertex,
                occurrence, last_frame_draws, seen_last_frame, (bindings.captured->positions_frame == UINT64_MAX ? -1 : static_cast<std::int64_t>(frame - bindings.captured->positions_frame))));
          }
#endif
          CountSkip(Skip::HISTORY_NOT_LAST_FRAME, marked.vertex_shader);
        } else if (!same_vertex_count) {
          CountSkip(Skip::HISTORY_VERTEX_COUNT, marked.vertex_shader);
        } else if (!bindings.views_kept) {
          CountSkip(Skip::HISTORY_NO_VIEW_COPY, marked.vertex_shader);
        } else if (cpu_data_draw.indices == nullptr && (index_write.written || index_write.lifetime != bindings.captured->positions_index_lifetime)) {
          CountSkip(Skip::HISTORY_INDICES_CHANGED, marked.vertex_shader);
        }
      }
      // Without its own, a skinned or moved static draw streams out last frame's shape below, with last frame's view at
      // b1: a skinned one with last frame's palette of its chunk and last frame's LocalToWorld folded in after this
      // frame's inverse (b3), so this frame's b0 places it; a static one with last frame's LocalToWorld rows in its object
      // constants (b7); a CPU-built one with this frame's. Over last frame's streams: vertex streams the CPU wrote this
      // frame hold this frame's shape, so each needs its copy from before the write (the engine writes a skinned mesh's
      // morph deltas only when it updates the mesh object).
      const bool replays_engine_data = marked.skinned || marked.cpu_built || (marked.mesh_route == MeshRoute::WITH_OBJECT_ROWS && marked.reads_object_transform);
      // A sampled draw with its own last frame runs the chain too, for the shadow replay.
      bool shadowed = false;
#ifndef NDEBUG
      std::size_t candidate_source = 3u;
      if (marked.skinned) {
        candidate_source = 0u;
      } else if (marked.cpu_built) {
        candidate_source = 1u;
      } else if (marked.shader_animated) {
        candidate_source = 2u;
      }
      if (bindings.has_previous && replays_engine_data) {
        const std::uint32_t last_frame_candidates = resolve_state.previous_shadow_candidates[candidate_source];
        const std::uint32_t sampled_candidate = (last_frame_candidates == 0u ? 0u : resolve_state.shadow_cursor % last_frame_candidates);
        shadowed = resolve_state.shadow_candidates[candidate_source]++ == sampled_candidate;
        resolve_state.shadow_tallies[candidate_source].sampled += (shadowed ? 1u : 0u);
      }
#endif
      std::optional<PreviousMiss> miss;
      if ((!bindings.has_previous || shadowed) && replays_engine_data) {
        if (marked.apex_chunks) {
          miss = PreviousMiss::APEX_CHUNKS;
        } else if (!IsPlayerViewDraw()) {
          miss = PreviousMiss::NO_SETUP;
        } else if (!bindings.keeps_data) {
          miss = PreviousMiss::NOT_KEPT;
        } else if (!bindings.views_kept) {
          miss = PreviousMiss::NO_VIEW_COPIES;
        } else if (!streams_replayable) {
          miss = PreviousMiss::REWRITTEN_STREAM;
        } else if (!marked.material_setup || marked.scene_info == 0u || (marked.skinned && !skinned_setup)) {
          miss = PreviousMiss::NO_SETUP;
        } else if (marked.skinned && skinned_mesh_object == 0u && !factory_palette_draw) {
          miss = PreviousMiss::NO_CHUNK;
        } else if (marked.shown_nowhere_last_frame) {
          miss = PreviousMiss::NO_LAST_TRANSFORM;
        } else if (previous_translation == nullptr) {
          miss = PreviousMiss::NO_VIEW_TRANSLATION;
        } else if (marked.pool_instanced) {
          // Last frame's records of this frame's instances in the instance stream, at the offset the engine bound it, and the
          // VS slot of the shader's instanced translation parameter with last frame's PreViewTranslation plus that frame's
          // ZOffset at the parameter's offset, which the vertex factory adds to every instance's translation. At size 0 the
          // engine writes no translation, and neither does the replay.
          const bool writes_translation = marked.pool_translation.has_value() && marked.pool_translation->size != 0u;
          const UINT translation_slot = (marked.pool_translation.has_value() ? marked.pool_translation->slot : 0u);
          const std::span<const float> translation_constants =
              ((writes_translation && translation_slot < VERTEX_CONSTANT_SLOTS) ? RhiConstants(0u, translation_slot, bindings.current_constants[translation_slot]) : std::span<const float>{});
          if (!marked.pool_instance_stream) {
            miss = PreviousMiss::NO_INSTANCE_STREAM;
          } else if (*bindings.instanced_last_frame == nullptr) {
            miss = PreviousMiss::NO_PAIRED_INSTANCE_RECORDS;
          } else if (!marked.pool_translation.has_value() || marked.pool_translation->conflicting) {
            miss = PreviousMiss::NO_TRANSLATION_PARAMETER;
          } else if (writes_translation
                     && (translation_slot == 1u || (marked.skinned && translation_slot == 3u) || (!marked.skinned && marked.reads_object_transform && translation_slot == 7u))) {
            // The replay binds last frame's view at b1, and its palette or object constants, over any other copy of those slots.
            miss = PreviousMiss::NO_TRANSLATION_PARAMETER;
          } else if (writes_translation && std::size_t{marked.pool_translation->offset} + marked.pool_translation->size > translation_constants.size_bytes()) {
            miss = PreviousMiss::NO_MATERIAL_COPY;
          } else {
            const PoolLastFrame& last_frame = **bindings.instanced_last_frame;
            std::vector<float> previous_translation_constants(translation_constants.begin(), translation_constants.end());
            std::size_t longest_run = 0u;
            std::size_t run = 0u;
            for (const bool unpaired : last_frame.unpaired) {
              run = (unpaired ? run + 1u : 0u);
              longest_run = std::max(longest_run, run);
            }
            marked.unpaired_zeros.resize(longest_run * bindings.instance_vertices * sizeof(float) * 4u);
            if (writes_translation) {
              std::array<float, 3> previous_instanced_translation = *previous_translation;
              previous_instanced_translation[2] += last_frame.z_offset;
              std::memcpy(reinterpret_cast<std::byte*>(previous_translation_constants.data()) + marked.pool_translation->offset, previous_instanced_translation.data(), marked.pool_translation->size);
            }
            const UINT records_offset = bindings.vertex_offsets[*marked.pool_instance_slot];
            const auto record_bytes = static_cast<UINT>(last_frame.records.size());
            D3D11_BUFFER_DESC instances_desc = {};
            if (resolve_state.previous_instances != nullptr) {
              resolve_state.previous_instances->GetDesc(&instances_desc);
            }
            if (resolve_state.previous_instances != nullptr && instances_desc.ByteWidth < records_offset + record_bytes) {
              resolve_state.previous_instances->Release();
              resolve_state.previous_instances = nullptr;
            }
            if (resolve_state.previous_instances == nullptr) {
              const D3D11_BUFFER_DESC created_desc = {.ByteWidth = records_offset + record_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
              if (const HRESULT result = device->CreateBuffer(&created_desc, nullptr, &resolve_state.previous_instances); FAILED(result)) {
                WarnOnce("cannot create the previous instance buffer; pooled mesh particles keep their mask", result);
              }
            }
            if (resolve_state.previous_instances == nullptr
                || (writes_translation
                    && !UploadConstants(context, previous_translation_constants, &resolve_state.previous_translation_constants,
                                        "cannot create the previous instanced translation buffer; pooled mesh particles keep their mask"))) {
              miss = PreviousMiss::NO_UPLOAD;
            } else {
              const D3D11_BOX records_box = {.left = records_offset, .top = 0u, .front = 0u, .right = records_offset + record_bytes, .bottom = 1u, .back = 1u};
              context->UpdateSubresource(resolve_state.previous_instances, 0u, &records_box, last_frame.records.data(), 0u, 0u);
              bindings.replayed_streams[*marked.pool_instance_slot] = resolve_state.previous_instances;
              if (writes_translation) {
                bindings.replayed_material_constants[translation_slot] = resolve_state.previous_translation_constants;
              }
            }
          }
        } else if (marked.sprite_quads) {
          // Last render's quads of this render's particles in the sprite vertex slot, where this draw reads its vertices,
          // and last render's VS b0 of the instance; the replay binds last render's view at b1.
          const UINT placement = bindings.vertex_offsets[SPRITE_VERTEX_SLOT] + static_cast<UINT>(draw.base_vertex) * SPRITE_VERTEX_BYTES;
          const auto vertex_bytes = static_cast<UINT>(marked.sprite_previous_vertices.size());
          assert(draw.base_vertex >= 0 && bindings.vertex_strides[SPRITE_VERTEX_SLOT] == SPRITE_VERTEX_BYTES && "the draw from CPU data reads its vertices from the slot's base");
          D3D11_BUFFER_DESC vertices_desc = {};
          if (resolve_state.previous_sprite_vertices != nullptr) {
            resolve_state.previous_sprite_vertices->GetDesc(&vertices_desc);
          }
          // The replay supplies last render's b0 of the instance, last render's view at b1 and last render's slot 10 fill of
          // the draw's group; a shader that reads another constant buffer would read this render's.
          constexpr std::uint16_t SPRITE_REPLAYED_SLOTS = (1u << 0u) | (1u << 1u) | (1u << 10u);
          if (marked.sprite_previous_constants == nullptr) {
            miss = PreviousMiss::NO_PAIRED_INSTANCE_RECORDS;
          } else if ((marked.vertex_constant_slots & ~SPRITE_REPLAYED_SLOTS) != 0u) {
            miss = PreviousMiss::NO_MATERIAL_COPY;
          } else {
            if (resolve_state.previous_sprite_vertices != nullptr && vertices_desc.ByteWidth < placement + vertex_bytes) {
              resolve_state.previous_sprite_vertices->Release();
              resolve_state.previous_sprite_vertices = nullptr;
            }
            if (resolve_state.previous_sprite_vertices == nullptr) {
              const D3D11_BUFFER_DESC created_desc = {.ByteWidth = placement + vertex_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_VERTEX_BUFFER};
              if (const HRESULT result = device->CreateBuffer(&created_desc, nullptr, &resolve_state.previous_sprite_vertices); FAILED(result)) {
                WarnOnce("cannot create the previous sprite vertex buffer; depth-writing sprites keep their mask", result);
              }
            }
            if (resolve_state.previous_sprite_vertices == nullptr
                || !UploadConstants(context, *marked.sprite_previous_constants, &resolve_state.previous_sprite_constants,
                                    "cannot create the previous sprite constant buffer; depth-writing sprites keep their mask")) {
              miss = PreviousMiss::NO_UPLOAD;
            } else {
              const D3D11_BOX vertices_box = {.left = placement, .top = 0u, .front = 0u, .right = placement + vertex_bytes, .bottom = 1u, .back = 1u};
              context->UpdateSubresource(resolve_state.previous_sprite_vertices, 0u, &vertices_box, marked.sprite_previous_vertices.data(), 0u, 0u);
              bindings.replayed_streams[SPRITE_VERTEX_SLOT] = resolve_state.previous_sprite_vertices;
              bindings.replayed_material_constants[0] = resolve_state.previous_sprite_constants;
              if ((marked.vertex_constant_slots & (1u << 10u)) != 0u) {
                miss = upload_previous_group_constants();
                bindings.replayed_material_constants[10] = resolve_state.previous_group_constants;
              }
            }
          }
        } else {
          if (marked.skinned) {
            Affine fold = {};
            miss = skinned_fold(&fold);
            if (!miss.has_value()) {
              miss = upload_previous_palette(&fold);
            }
            if (!miss.has_value()) {
              miss = upload_previous_morph_deltas();
            }
          } else if (marked.reads_object_transform) {
            miss = upload_previous_object_transform();
          }
          // A shader-animated draw's material rows as last render's, skinned or not (a skinned draw's LocalToWorld keeps this
          // render's, its palette carries the move).
          if (!miss.has_value() && marked.shader_animated) {
            bindings.replayed_material_constants = bindings.current_constants;
            miss = rebuild_material_slots(0u, bindings.current_constants, [&](UINT slot) { return (marked.vertex_constant_slots & (1u << slot)) != 0u; }, &bindings.replayed_material_constants);
          }
          // Every rigid or skinned replay whose shader reads slot 10 takes its group's fill of last render.
          if (!miss.has_value() && (marked.vertex_constant_slots & (1u << 10u)) != 0u) {
            miss = upload_previous_group_constants();
            bindings.replayed_material_constants[10] = resolve_state.previous_group_constants;
          }
        }
      }
      bindings.replays_previous = !bindings.has_previous && !keeps_no_history && replays_engine_data && !miss.has_value();
#ifndef NDEBUG
      if (shadowed && miss.has_value()) {
        ++resolve_state.shadow_tallies[candidate_source].misses[static_cast<std::size_t>(*miss)];
      } else if (shadowed) {
        bindings.shadow_source = candidate_source;
      } else if (miss.has_value() && !keeps_no_history) {
        ++resolve_state.previous_misses[static_cast<std::size_t>(*miss)];
      }
#endif
    }
#ifndef NDEBUG
    resolve_state.apex_chunk_draws_with_own += (marked.apex_chunks && bindings.has_previous ? 1u : 0u);
#endif
    if (!without_identity) {
      bindings.captured->frame = resolve_state.player_render;
    }

    const RecordedMotion recorded = RecordOrDrawMotion(cmd_list, context, device, draw, index_write, marked, &bindings);
    batched = recorded.batched;
#ifndef NDEBUG
    if (recorded.masked_without_motion) {
      count_mask_kind(false);
    }
#endif
    device->Release();
    for (const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& buffers : {bindings.current_constants, bindings.current_hull_constants, bindings.current_domain_constants}) {
      for (ID3D11Buffer* buffer : buffers) {
        if (buffer != nullptr) {
          buffer->Release();
        }
      }
    }
    for (ID3D11Buffer* buffer : bindings.current_vertex_buffers) {
      if (buffer != nullptr) {
        buffer->Release();
      }
    }
  }
#ifndef NDEBUG
  if (rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED_CPU && marked.draws_depth) {
    resolve_state.particle_draws.cpu_instanced_without_last_frame += (cpu_paired ? 0u : 1u);
    if (!bindings.cpu_replayed_counted) {
      resolve_state.particle_draws.cpu_instances_excluded += draw.instance_count;
    }
  }
#endif

  // Batched and tessellated draws are done; a mesh the stream-out path cannot take is masked at the draw, except a
  // tessellated one without its copies, which keeps the camera's motion. Depth-writing non-mesh particle VFs skip
  // captures and mask directly here even if tessellated.
  if (batched || (marked.tessellated && !marked.particle_sprites) || (marked.captures && !bindings.takes_mask)) {
    release_draw_state();
    return true;
  }
  ID3D11DepthStencilState* saved_depth_state = nullptr;
  UINT saved_stencil_ref = 0u;
  context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);
  ID3D11BlendState* saved_blend_state = nullptr;
  std::array<float, 4> saved_blend_factor = {};
  UINT saved_sample_mask = 0u;
  context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
  ID3D11PixelShader* saved_pixel_shader = nullptr;
  context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
  // The mask records the depth it was drawn at, so that the check before the upscaler clears it where a later draw hid it.
  // Its shader reads SV_Position from the register the game's vertex shader writes it to; without the read-only view the
  // check needs, nothing is drawn.
  ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, bindings.depth_view);
  ID3D11PixelShader* mask_shader = nullptr;
  // With a geometry or domain shader bound, the position reaches the pixel shader in the last active stage's output register.
  std::uint32_t mask_register = (marked.tessellated ? marked.domain_position_register : marked.position_register);
  if (const std::uint32_t geometry_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::geometry_shader); geometry_shader != 0u) {
    const std::shared_lock lock(motion_shaders.mutex);
    const auto found = motion_shaders.geometry_position_registers.find(geometry_shader);
    mask_register = (found == motion_shaders.geometry_position_registers.end() ? UINT32_MAX : found->second);
  }
  if (read_only_depth_view != nullptr && resolve_state.composite_vertex_shader != nullptr && mask_register < resolve_state.character_mask_shaders.size()) {
    mask_shader = resolve_state.character_mask_shaders[mask_register];
    if (mask_shader == nullptr && !resolve_state.character_mask_failures.test(mask_register)) {
      const std::vector<std::uint8_t> code = dxbc::MovePositionInput(__upscaling_character_mask, mask_register);
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      const HRESULT result = device->CreatePixelShader(code.data(), code.size(), nullptr, &mask_shader);
      device->Release();
      if (FAILED(result)) {
        WarnOnce("cannot create the character mask shader for a vertex shader's position register; its draws keep the camera's motion", result);
        resolve_state.character_mask_failures.set(mask_register);
      }
      resolve_state.character_mask_shaders[mask_register] = mask_shader;
    }
  }
  if (mask_shader != nullptr) {
    const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
    context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), read_only_depth_view);
    context->OMSetDepthStencilState(resolve_state.character_mask_depth_state, 0u);
    context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    context->PSSetShader(mask_shader, nullptr, 0u);
    IssueDraw(context, draw);
#ifndef NDEBUG
    ++resolve_state.draw_bracket.character_draws[marked.vertex_shader];
#endif
    NoteCheckedDepthView(bindings.depth_view);
    ++resolve_state.motion_fallbacks;
#ifndef NDEBUG
    count_mask_kind(true);
#endif
  }

  context->OMSetRenderTargets(static_cast<UINT>(bindings.saved_render_targets.size()), bindings.saved_render_targets.data(), bindings.depth_view);
  context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
  context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_depth_state, saved_blend_state, saved_pixel_shader}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  release_draw_state();
  return true;
}

}  // namespace batmanac::upscaling
