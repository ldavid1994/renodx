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
#include <bit>
#include <bitset>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <unordered_map>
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
#include "./upscaling_velocity_pipeline.hpp"

// Per-object motion: moving draws stream out their positions; one pass per frame draws the batched motion before the
// upscaler reads it; a tessellated draw draws its motion directly.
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

// Clears the masks and motion drawn at their draws where a later draw hid them, then draws the frame batched motion and
// masks into the mask, motion and depth targets wherever a streamed-out triangle is the depth surface, and restores the
// game state. Drawn last, a later draw in front of a moving one hides its motion or mask.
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

  // The check: over the screen at the device depth the mask and motion of each pixel were written with, both cleared
  // where the final depth is nearer. The draws made the view it needs; should it fail now, nothing they drew is kept.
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
  // Draws without last-frame positions mark their mask and depth without motion, first, so motion drawn at the same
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
        // The vertex count is what the current-frame stream-out wrote into the buffer in slot 0.
        context->DrawAuto();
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
  // The render records kept so far are gone: the next render rebuilds from none of them.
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
    ++view_state_views.generation;
    for (auto& [view_state, views] : view_state_views.views) {
      ReleaseViewStateViews(&views);
    }
    view_state_views.views.clear();
  }
  for (ID3D11Buffer*& positions : resolve_state.mask_positions) {
    release(&positions);
  }
  resolve_state.mask_positions.clear();
  ResetMotionBatch();
}

// A buffer a draw of a replayed pass reads: whether the engine wrote it after the previous player render drew it (the
// version it drew is not the current one; without a draw then, an unlock after it), its record identifier (0: none),
// the version that render drew, the return address of its last lock and, for a morph delta buffer, the inputs of the
// rebuild that wrote it. A DYNAMIC buffer no lock wrote is one of the RHI ring buffers, filled at every draw from CPU
// data.
struct StreamWrite {
  bool written = false;
  std::uint64_t lifetime = 0u;
  std::uint64_t version = 0u;
  DrawnVersion previous_drawn;
  std::uintptr_t writer = 0u;
  std::shared_ptr<const MorphInputs> morph_inputs;
};

// The vertex streams a draw input layout reads (all of them when its elements are not known; a buffer an earlier draw
// left bound in another slot does not belong to this draw), and the write state of each stream read and of the index
// buffer.
struct DrawnStreams {
  std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS> read_streams;
  bool known_layout = false;
  // The bound input layout, compared only.
  std::uintptr_t input_layout = 0u;
  std::array<StreamWrite, CAPTURED_VERTEX_BUFFER_SLOTS> stream_writes = {};
  StreamWrite index_write;
};

// A mask or motion drawn at a draw is checked before the upscaler against the first such depth of the frame.
static void NoteCheckedDepthView(ID3D11DepthStencilView* depth_view) {
  if (resolve_state.checked_depth_view == nullptr) {
    resolve_state.checked_depth_view = depth_view;
    depth_view->AddRef();
    return;
  }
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

// Issues a moving draw (skinned, CPU-animated, a moved or shader-animated static mesh) and streams out its positions
// for its motion or mask. True when it issued the draw, so the original is skipped.
// The pipeline state MarkCharacter bound and kept for a captured draw, and the constants and streams it chose for last
// frame: what RecordOrDrawMotion binds, draws and gives back.
struct CaptureBindings {
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* depth_view = nullptr;
  int control_points = 0;
  ID3D11HullShader* hull_shader = nullptr;
  ID3D11DomainShader* domain_shader = nullptr;
  bool takes_mask = false;
  UINT instance_vertices = 0u;
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_constants = {};
  // Hull and domain shader constants of a tessellated draw, whose last-frame copies its velocity copies read.
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_hull_constants = {};
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_domain_constants = {};
  std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> current_vertex_buffers = {};
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_strides = {};
  std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_offsets = {};
  CapturedConstants* captured = nullptr;
  bool keeps_data = false;
  UINT required_bytes = 0u;
  bool has_previous = false;
  // A skinned draw without kept last-frame positions streams out the last-frame shape from engine bones before the
  // current one.
  bool replays_previous = false;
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
  // The last-frame vertex shader constants a rigid or skinned replay reads: the material rows of a shader-animated
  // draw, slot 10 of any (null: those of this frame).
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> replayed_material_constants = {};
};

// What RecordOrDrawMotion did with a captured draw.
struct RecordedMotion {
  // Its motion or mask joined the batch drawn at the end of the frame.
  bool batched = false;
};

// Draws the motion or mask of a tessellated draw now against the depth it wrote; streams out the positions of any other
// captured draw and queues its motion or mask in the batch drawn at the end of the frame.
[[nodiscard]] static RecordedMotion RecordOrDrawMotion(ID3D11DeviceContext* context, ID3D11Device* device, const DrawArguments& draw,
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

  // A tessellated draw draws its motion now with its velocity copies, against the depth it just wrote: their
  // SV_Position is the game SV_Position, tessellated alike, and the last-frame shape comes from the last-frame
  // constants and streams, bound where the copies read them. Without those, it marks its mask only. The check before
  // the upscaler clears it where a later draw hid it, against the read-only view made here: without one, nothing is
  // drawn.
  ID3D11DepthStencilView* const read_only_depth_view = (marked.tessellated && (bindings->has_previous || bindings->takes_mask) ? ReadOnlyDepthView(context, bindings->depth_view) : nullptr);
  if (read_only_depth_view != nullptr && resolve_state.composite_vertex_shader != nullptr) {
    ID3D11InputLayout* game_layout = nullptr;
    context->IAGetInputLayout(&game_layout);
    // Velocity input layouts by the game elements and the vertex shader copy.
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
      // The constant buffers of each stage, with the last-frame copies (current copies for a mask) at the copy slots.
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
      // The view buffer of the draw family in each frame and the jitter of both frames (a mask reads none).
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
      }
    }
    if (game_layout != nullptr) {
      game_layout->Release();
    }
  }

  // A draw keeping its data streams the current-frame positions into the buffer that does not hold last-frame
  // positions.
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
  // A draw keeping nothing that takes the mask streams the current-frame positions into a buffer of the frame pool, so
  // its mask joins the batch.
  bool pooled = false;
  if (!marked.tessellated && !bindings->keeps_data && bindings->takes_mask) {
    // The smallest free buffer that fits, else the next free one remade larger: the buffer of a large mesh follows it
    // through the draw order.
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
        // No buffer is smaller than the pool minimum.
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
    if (bindings->replays_previous) {
      // Into the buffer that becomes the last-frame one once the current ones are in.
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
        // Streams out the last-frame shape from engine data into the kept buffer: the last-frame view at b1, the
        // rebuilt material constants, the last-frame palette (b3) or object constants (b7), over the replayed streams.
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
        context->SOSetTargets(1u, replayed_positions, &STREAM_OUT_OFFSET);
        IssueDraw(context, draw);
        bind_streams(bindings->current_vertex_buffers);
        context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, bindings->current_constants.data());
        bindings->has_previous = true;
      }
    }
    if ((marked.pool_instanced || marked.sprite_quads) && bindings->has_previous) {
      // Instances, or sprite draw quads, without a last-frame record of their particle were replayed from the current
      // record: their previous positions are zeroed (w = 0, the mask).
      ID3D11Buffer* const previous_positions = bindings->captured->positions[bindings->captured->latest_positions];
      const UINT unit_vertices = (marked.sprite_quads ? SPRITE_QUAD_STREAMED_VERTICES : bindings->instance_vertices);
      const UINT unit_bytes = unit_vertices * static_cast<UINT>(sizeof(float) * 4u);
      // The replay drew the engine instance count, which is that of this draw, or the quads of this draw.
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
      // The current positions become the previous ones of the next frame.
      bindings->captured->latest_positions = 1u - bindings->captured->latest_positions;
      bindings->captured->positions_frame = resolve_state.player_render;
      bindings->captured->positions_index_lifetime = index_write.lifetime;
    }
    // A draw without last-frame positions marks its mask and depth without motion, batched with the motion so that
    // later draws in front hide it as they hide motion.
    recorded.batched = bindings->has_previous || bindings->takes_mask;
    if (recorded.batched) {
      // The batch view pair, from its first draw with motion: masks need none.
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
      object.current->AddRef();
      if (object.previous != nullptr) {
        object.previous->AddRef();
        ++resolve_state.motion_draws;
      } else {
        ++resolve_state.motion_fallbacks;
      }
    }
  }
  return recorded;
}

[[nodiscard]] static bool MarkCharacter(reshade::api::command_list* cmd_list, const DrawArguments& draw, std::uint32_t vertex_shader, const DrawnStreams& drawn_streams,
                                        renodx::utils::state::CommandListStateCache* state_cache) {
  MarkedDraw marked = {.vertex_shader = vertex_shader};
  // Only the engine mesh draw names the mesh a draw belongs to: a mesh element draw whose material setup did not reach
  // its DrawMesh gets no motion.
  if (mesh_bracket.mesh == 0u) return CountSkip(Skip::OUTSIDE_MESH_DRAW, marked.vertex_shader);
  if (!InReplayedPass()) return CountSkip(Skip::OTHER_PASS, marked.vertex_shader);
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  const std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS>& read_streams = drawn_streams.read_streams;
  const bool known_layout = drawn_streams.known_layout;
  const std::array<StreamWrite, CAPTURED_VERTEX_BUFFER_SLOTS>& stream_writes = drawn_streams.stream_writes;
  const StreamWrite& index_write = drawn_streams.index_write;
  if (!mesh_bracket.back_face.has_value()) return CountSkip(Skip::MESH_WITHOUT_SETUP, marked.vertex_shader);
  if (!SetUpForDrawnMesh(next_scene_info.mesh)) return CountSkip(Skip::MESH_WITHOUT_SETUP, marked.vertex_shader);
  // Mesh particle element. With emitter spawn serials: the emitter slot and the particle it holds, named by the last
  // PreSpawn in the slot; without them it takes the mask.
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
  // Mesh particle LocalToWorld as the engine vertex factory uploaded it, in the view whose records the replays read
  // (that of the player view family, with its PreViewTranslation).
  if (SetUpForDrawnMesh(next_mesh_transform.mesh) && next_scene_info.scene_info != 0u && IsPlayerViewDraw()) {
    // Only when the draw view also has the recorded PreViewTranslation of its family: its view buffers are then the
    // ones a rebuild pairs with the recorded family views and translation.
    const std::array<FamilyView, 2>* const view_state_records = DrawViewStateViews();
    if (view_state_records != nullptr && engine_view.translation == (*view_state_records)[resolve_state.player_render & 1u].translation && marked.particle_setup) {
      const auto [drawn_entry, drawn_added] = resolve_state.particle_transforms.try_emplace(marked.particle_slot);
      auto& [slot_key, drawn] = *drawn_entry;
      if (drawn_added) {
        ListRecordKey(HashedRecord::PARTICLE_TRANSFORMS, marked.particle_slot, std::array{KeyedObjectPart{.kind = KeyedObject::SCENE_INFO, .object = next_scene_info.scene_info}});
      }
      drawn[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .spawn = next_mesh_transform.particle_spawn, .uploaded = next_mesh_transform.uploaded};
    }
  }
  marked.skinned = std::ranges::find(SKINNED_VERTEX_FACTORY_TYPE_OFFSETS, mesh_bracket.vertex_factory_type) != SKINNED_VERTEX_FACTORY_TYPE_OFFSETS.end();
  // A sprite, beam, trail or lens flare draw writing depth takes the mask directly (translucent draws are covered by
  // the translucency effect mask), without the shader-animated and static mesh paths; only the sprite fill quads with
  // their particles named (below) stream out their positions and replay the last-render quads.
  marked.particle_sprites = std::ranges::find(PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS, mesh_bracket.vertex_factory_type)
                            != PARTICLE_SPRITE_VERTEX_FACTORY_TYPE_OFFSETS.end();
  // A draw of the sprite fill quads: the fill on this thread wrote the element emitter data into the vertices the draw
  // from CPU data hands on, one quad per slot it noted. With the data record (its GetDynamicData), the emitter instance
  // and the spawn serial each slot held when the data was built name the particle of each quad; without one its sprites
  // take the mask.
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
  marked.hull_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::hull_shader, state_cache);
  marked.domain_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader, state_cache);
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
  }
  // The engine animates the draw vertices in its shaders. Sprite, beam, trail and lens flare draws do not take this
  // path: their depth-writing sprite quads replay the last-render quads, and the others take the mask.
  marked.shader_animated = !marked.particle_sprites
                           && ShaderAnimatedDraw(mesh_bracket.material, next_scene_info.scene_info, (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.mesh : 0u),
                                                 mesh_bracket.static_element, mesh_bracket.pass, marked.tessellated);
  // The bound index buffer address and offset, which identify the mesh of an indexed draw; a non-indexed draw ignores
  // the binding the previous draw left.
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
  // The transform update or re-attach of the draw primitive since the last player render, if any.
  const auto moved = resolve_state.proxy_transforms.find(SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.scene_info : 0u);
  marked.moved_transform = (moved == resolve_state.proxy_transforms.end() ? nullptr : &moved->second);
  // A scene info a re-attach added since the last player render may sit where another primitive drew last frame: its
  // draws take no history kept under its address, and the mask when the replay from its record fails.
  marked.added_since_last_render = (marked.moved_transform != nullptr && marked.moved_transform->added);
  // A re-attach whose component was removed before the last player render showed nowhere last frame: its draws take
  // the mask, without replay.
  marked.shown_nowhere_last_frame = (marked.moved_transform != nullptr && !marked.moved_transform->before.has_value());
  // An APEX scene proxy draw uses the last-frame data it kept; without any it takes the mask, without a rebuild.
  marked.apex_chunks = SetUpForDrawnMesh(next_scene_info.mesh) && next_scene_info.scene_info != 0u
                       && EngineField<std::uintptr_t>(EngineField<const void*>(reinterpret_cast<const void*>(next_scene_info.scene_info), SCENE_INFO_PROXY_FIELD), VTABLE_FIELD)
                              == apex_scene_proxy_vtable;
  // A draw of the mesh element of the rope proxy whose draw call in the player view is in progress on this thread.
  marked.player_view_rope_draw = rope_draw_call.player_view && SetUpForDrawnMesh(next_scene_info.mesh) && next_scene_info.scene_info != 0u
                                 && EngineField<std::uintptr_t>(reinterpret_cast<const void*>(next_scene_info.scene_info), SCENE_INFO_PROXY_FIELD) == rope_draw_call.proxy;
  if (marked.player_view_rope_draw) {
    marked.rebuilt_rope_vertices = RebuiltRopeVertices(&marked);
  }
  // A rope draw replaying a build: the engine draws every rope build with the identity LocalToWorld, from the indices
  // of that build.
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
    // A CPU-built mesh: the engine wrote one of the vertex buffers it reads or its index buffer after the previous
    // player render, or it draws from CPU data (the ring buffers the call fills, the vertices of a sprite, beam, trail
    // or flare factory, or an instanced mesh emitter whose instance stream the CPU fills). A buffer not written since
    // then holds the vertices or indices last frame drew.
    marked.cpu_built = marked.particle_sprites || marked.instanced_emitter || cpu_data_draw.indices != nullptr || index_write.written;
    // The write states of the streams this draw binds, as DispatchDraw noted them; an empty slot has none.
    for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
      marked.cpu_built = marked.cpu_built || (read_streams.test(slot) && stream_writes[slot].written);
    }
    if (!marked.cpu_built) {
      if (!marked.reads_object_transform && !marked.shader_animated) {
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
      // A rigid mesh that writes no depth (a decal) would mark only where it happens to match, and keeps the camera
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
          return CountSkip(Skip::NO_TRANSFORM, marked.vertex_shader);
        }
        marked.mesh_route = MeshRoute::ANIMATED_IN_ORDER;
      } else {
        // These give a draw a separate last frame: the engine transform update or re-attach since the last player
        // render, the LocalToWorld of a mesh particle, and shader animation. An APEX scene proxy draw uses the last
        // frame it kept or takes the mask. Any other rigid mesh drew last frame where it draws now.
        if (!marked.shader_animated && !marked.mesh_particle && !marked.apex_chunks && marked.moved_transform == nullptr) {
          return CountSkip(Skip::NOT_MOVING, marked.vertex_shader);
        }
        marked.mesh_route = MeshRoute::WITH_OBJECT_ROWS;
      }
    }
    if (marked.cpu_built) {
      // Passes of a CPU-built mesh without depth writes keep their place in its draw order. One that writes neither
      // color nor depth leaves nothing in the image: the occlusion test boxes, rebuilt every frame, would each get a
      // mask.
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
  // Shader bytecode can stand in for a geometry shader that only streams out its outputs: the clip position.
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
  // when they kept no last frame go on to it.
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
  // Only the main view depth: shadow maps, the velocity pass and other targets have other sizes.
  if (static_cast<float>(depth_desc.Width) != resolve_state.render_width || static_cast<float>(depth_desc.Height) != resolve_state.render_height
      || depth_desc.SampleDesc.Count != 1u) {
    release_render_targets();
    return CountSkip(Skip::OTHER_DEPTH, marked.vertex_shader);
  }

  if (!EnsureCharacterTargets(context, depth_desc)) {
    release_render_targets();
    return false;
  }

  IssueDraw(context, draw);
  game_draw_issued = true;

  // Stream-out writes triangles as a list: a list or patch list keeps its count, a strip of n indices yields n - 2; a
  // nine or twelve point patch adds neighbor corners, triangles that lie on the same mesh.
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

  // The LocalToWorld of a mesh particle as drawn last frame; none for a particle new in its slot since, which showed
  // nowhere last frame: it keeps no motion from its kept positions either.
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
  // Without motion it takes the mask, except a static mesh moved only by its transform: it keeps the camera motion,
  // which held until it began to move. A captured draw whose shape the engine rewrote takes it too (set below).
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
  // The engine instanced path replays only a pool or CPU-instanced emitter draw, from its paired records. Non-mesh
  // particle VFs (sprites, beams, trails, lens flares) mask directly at the draw without stream-out capture, apart from
  // the sprite fill quads with their particles named, which replay the last-render quads.
  marked.captures = (!marked.particle_sprites || (marked.sprite_quads && marked.draws_depth)) && (marked.tessellated ? marked.draws_velocity && triangle_patches : marked.stream_out_shader != nullptr)
                    && (marked.pool_instanced || (draw.instance_count == 1u && !marked.instanced_emitter)) && streamed_vertices != 0u;
  // Tested with equal depth, a pass without depth writes would mark only where it happens to match (a decal outline);
  // one that streams out still takes its place in the draw order below.
  if (!marked.draws_depth && !marked.captures) {
    release_draw_state();
    CountSkip(Skip::NO_DEPTH_WRITES, marked.vertex_shader);
    // The game draw was issued above.
    return true;
  }
  if (marked.captures) {
    const std::uint64_t frame = resolve_state.player_render;
    // The draw scene info, material and view, as the engine set up its mesh element material parameters.
    marked.material_setup = SetUpForDrawnMesh(next_scene_info.mesh);
    // The draw mesh LocalToWorld, as its vertex factory set it up for its mesh element.
    marked.mesh_transform_setup = SetUpForDrawnMesh(next_mesh_transform.mesh);
    marked.scene_info = (marked.material_setup ? next_scene_info.scene_info : 0u);
    marked.material = (marked.material_setup ? mesh_bracket.material : 0u);
    // A skinned draw the engine set up for its mesh element: its mesh object (the scene info proxy holds it at +0x8C)
    // and the chunk whose vertex factory it draws at the current level of detail of the mesh object, which give the
    // last-frame palette to a draw without kept positions (another level of detail, or the first frame on screen). The
    // other proxies drawing skinned factories (explosive gel, APEX actors) hold no mesh object: the factory palette
    // serves.
    const bool skinned_setup = marked.skinned && SetUpForDrawnMesh(next_skinned_draw.mesh);
    std::uintptr_t skinned_mesh_object = 0u;
    std::span<const std::uint16_t> bone_map;
    bool morphing_chunk = false;
    bool factory_palette_draw = false;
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
    // FNV-1a over what identifies the draw mesh, not its vertex buffers, which cloth alternates between frames, its
    // scene object (none for CPU cloth and debris), the mesh object of a skinned draw, and its hull and domain shaders,
    // which last-frame constants must fit; then the mesh element +0x80, +0xA0 and +0xA4, the pass of its DrawMesh, its
    // back-face index and its vertex factory (+0x84) tell apart the draws of one mesh in a render. A pool draw leaves
    // the vertex factory out: it belongs to the emitter data, rebuilt every frame.
    // A mesh whose index buffer the engine wrote this frame took a buffer built for this frame; a stable index buffer
    // still tells identical CPU cloth and debris apart. The engine draw from CPU data is placed by its indices and
    // vertex count instead (MeshPlacement).
    // A mesh particle adds its element, rebuilt at another address every frame. A pool instanced draw adds its pool,
    // which owns the slots its instances are: pools of one emitter never pair. A sprite draw adds its emitter instance,
    // whose slots its quads show, and leaves out its vertex factory, which its emitter data takes from a pool.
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
    std::uint64_t draw_key = FNV1A_OFFSET_BASIS;
    for (std::uint64_t value : key_parts) {
      draw_key = Fnv1a(draw_key, value);
    }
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
    // A draw whose key an earlier draw of this player render took keeps nothing and gets no last frame, no rebuild and
    // no replay: it would write into the buffers read by the queued motion of that draw. Nor does a routed draw without
    // a scene info, or a mesh particle without its spawn serial: without the engine identity its key may belong to
    // another draw of last frame; it leaves the key to that draw.
    const bool without_identity = (marked.scene_info == 0u && marked.mesh_route != MeshRoute::NONE) || (marked.mesh_particle && !marked.particle_setup);
    const bool keeps_no_history = bindings.captured->frame == resolve_state.player_render || without_identity;
    bindings.keeps_data = !keeps_no_history
                          && (marked.tessellated || seen_last_frame || marked.scene_info != 0u || skinned_mesh_object != 0u
                              || marked.mesh_route == MeshRoute::WITH_OBJECT_ROWS);
    bindings.required_bytes = streamed_vertices * static_cast<UINT>(sizeof(float) * 4u);

    // The engine rewrites a chunk palette and its morph deltas only in the mesh object update: without one this frame,
    // the factory palette is the last-frame one; with one, the pose it replaced gives it. A factory palette is the
    // last-frame one unless its owner rewrote it this frame, which kept the rows it replaced.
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
    // Three rows of an affine transform acting on column vectors, as the engine palette holds a bone.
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
    // The engine quaternion, translation and scale to palette rows, in its arithmetic.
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
    // Why the last-frame palette of the draw chunk is unknown: a replaced pose serves only if its level of detail wrote
    // every bone of the chunk, and it drew morph deltas only if this draw reads them too.
    auto palette_unknown = [&]() -> std::optional<PreviousMiss> {
      if (idle_skinned_mesh || factory_palette_draw) {
        return (palette_slots != 0u && factory_palette.size() == palette_slots ? std::nullopt : std::optional(PreviousMiss::NO_BONES));
      }
      if (replaced_pose == nullptr) return PreviousMiss::NO_BONES;
      // The last-frame deltas without a morph stream this frame cannot be replayed.
      if (!morphing_chunk && replaced_pose->morphing) return PreviousMiss::MORPHING;
      // A bone outside the bone list of the last-frame level of detail holds no pose of last frame.
      if (!std::ranges::all_of(bone_map, [&](std::uint16_t bone) { return bone < replaced_pose->lod_bones.size() && replaced_pose->lod_bones[bone]; })) return PreviousMiss::NO_BONES;
      return std::nullopt;
    };
    // Uploads the last-frame palette of the draw chunk, as a buffer the size of the game bone buffer, with fold applied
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

    // The views of the draw view family in this frame and last frame (null without a record), and the last-frame
    // PreViewTranslation, of the view whose buffers the last-frame record holds.
    std::array<FamilyView, 2>* const view_state_records = DrawViewStateViews();
    const std::uint32_t previous_parity = static_cast<std::uint32_t>((frame - 1u) & 1u);
    bindings.current_view = (view_state_records != nullptr && (*view_state_records)[1u - previous_parity].frame == frame ? &(*view_state_records)[1u - previous_parity] : nullptr);
    bindings.previous_view = (view_state_records != nullptr && (*view_state_records)[previous_parity].frame + 1u == frame ? &(*view_state_records)[previous_parity] : nullptr);
    const std::array<float, 3>* previous_translation = (bindings.previous_view != nullptr ? &bindings.previous_view->translation : nullptr);
    // Mesh LocalToWorld last frame, as the engine holds it: without an engine transform update or re-attach since the
    // last player render, the current mesh LocalToWorld; else that of its proxy before the update or re-attach, when
    // the proxy (+0x10) holds the current mesh LocalToWorld. None without one, for a primitive shown nowhere last
    // frame, and for a mesh particle, which has a separate LocalToWorld. A rope draw replaying a build keeps the
    // current one: the engine draws every rope build with the identity matrix, whatever the proxy transform.
    auto previous_mesh_local_to_world = [&]() -> std::optional<std::array<float, 16>> {
      if (!marked.material_setup || marked.scene_info == 0u || marked.shown_nowhere_last_frame || marked.particle_setup || !marked.mesh_transform_setup) return std::nullopt;
      std::array<float, 16> local_to_world = next_mesh_transform.local_to_world;
      if (marked.moved_transform != nullptr && !marked.replays_rope_build) {
        const auto* proxy = EngineField<const void*>(reinterpret_cast<const void*>(marked.scene_info), SCENE_INFO_PROXY_FIELD);
        if (local_to_world != EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD)) return std::nullopt;
        local_to_world = *marked.moved_transform->before;
      }
      return local_to_world;
    };
    // The draw LocalToWorld as uploaded last frame (translated by the PreViewTranslation of that frame): for a mesh
    // particle as drawn last frame, else that of the mesh.
    auto previous_uploaded_local_to_world = [&]() -> std::optional<std::array<float, 16>> {
      if (marked.particle_setup) {
        if (!marked.material_setup || marked.scene_info == 0u || marked.shown_nowhere_last_frame || marked.added_since_last_render) return std::nullopt;
        return particle_last_local_to_world;
      }
      if (previous_translation == nullptr) return std::nullopt;
      std::optional<std::array<float, 16>> local_to_world = previous_mesh_local_to_world();
      if (!local_to_world.has_value()) return std::nullopt;
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        (*local_to_world)[12u + axis] += (*previous_translation)[axis];
      }
      return local_to_world;
    };
    // Skinned draw fold: the last-frame LocalToWorld after the current-frame inverse, applied after each bone so that
    // the current-frame LocalToWorld (b0) places the last-frame shape.
    // Why there is none, else none.
    auto skinned_fold = [&](Affine* fold) -> std::optional<PreviousMiss> {
      const std::optional<std::array<float, 16>> previous_local_to_world = previous_uploaded_local_to_world();
      if (!previous_local_to_world.has_value()) return (previous_translation == nullptr ? PreviousMiss::NO_VIEW_TRANSLATION : PreviousMiss::NO_LAST_TRANSFORM);
      const std::optional<Affine> current_inverse = invert(affine_of(next_mesh_transform.uploaded));
      if (!current_inverse.has_value()) return PreviousMiss::SINGULAR_TRANSFORM;
      *fold = multiply(*current_inverse, affine_of(*previous_local_to_world));
      return std::nullopt;
    };
    // Uploads the draw object constants (VS b7) as the game uploaded them whole into the bound buffer, with the
    // last-frame LocalToWorld rows (0-3) in place of the current ones, into the add-on object constants; why it could
    // not, else none.
    auto upload_previous_object_transform = [&]() -> std::optional<PreviousMiss> {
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
      std::vector<float> rows = uploaded_rows.values;
      std::copy(previous_local_to_world->begin(), previous_local_to_world->end(), rows.begin());
      // The local vertex factory determinant sign and WorldToLocal, from the last-frame LocalToWorld as the engine
      // computes them; the other factory draws keep the current-frame rows.
      if (!marked.particle_setup && marked.mesh_transform_setup && next_mesh_transform.local_parameters != nullptr) {
        const std::optional<std::array<float, 16>> previous_mesh = previous_mesh_local_to_world();
        if (!previous_mesh.has_value()) return PreviousMiss::NO_LAST_TRANSFORM;
        const auto* local_parameters = static_cast<const std::byte*>(next_mesh_transform.local_parameters);
        // First float and float count of a bound parameter in the object constants, at most max_bytes; none when
        // unbound.
        auto object_parameter = [&](std::size_t field, std::uint16_t max_bytes) -> std::optional<std::pair<std::size_t, std::size_t>> {
          const std::byte* const record = local_parameters + field;
          const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), max_bytes);
          if (bytes == 0u) return std::nullopt;
          return std::pair<std::size_t, std::size_t>{EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float), bytes / sizeof(float)};
        };
        auto in_object_constants = [&](std::size_t field, std::size_t first, std::size_t count) {
          return EngineField<std::uint16_t>(local_parameters + field, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == 7u && first + count <= rows.size();
        };
        if (const auto sign = object_parameter(LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD, sizeof(float)); sign.has_value()) {
          const auto& [first, count] = *sign;
          if (!in_object_constants(LOCAL_DETERMINANT_SIGN_PARAMETER_FIELD, first, count)) return PreviousMiss::NO_OBJECT_TRANSFORM;
          // The engine determinant down the first column, one binary32 operation per statement in its order, so that a
          // nearly singular matrix gets the engine sign.
          const std::array<float, 16>& m = *previous_mesh;
          const std::array<float, 6> column_products = {m[5] * m[10], m[6] * m[9], m[1] * m[10], m[2] * m[9], m[1] * m[6], m[2] * m[5]};
          const std::array<float, 3> minors = {column_products[0] - column_products[1], column_products[2] - column_products[3], column_products[4] - column_products[5]};
          const std::array<float, 3> terms = {minors[0] * m[0], minors[1] * m[4], minors[2] * m[8]};
          const float leading = terms[0] - terms[1];
          const float determinant = leading + terms[2];
          rows[first] = (determinant >= 0.f ? 1.f : -1.f);
        }
        if (const auto inverse_rows = object_parameter(LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD, sizeof(float) * 16u); inverse_rows.has_value()) {
          const auto& [first, count] = *inverse_rows;
          if (!in_object_constants(LOCAL_WORLD_TO_LOCAL_PARAMETER_FIELD, first, count)) return PreviousMiss::NO_OBJECT_TRANSFORM;
          assert(matrix_inverse != nullptr && "the local vertex factory's SetMesh is hooked without the engine's matrix inverse");
          std::array<float, 16> world_to_local = {};
          if (matrix_inverse(world_to_local.data(), nullptr, previous_mesh->data()) == nullptr) return PreviousMiss::SINGULAR_TRANSFORM;
          std::copy_n(world_to_local.begin(), count, rows.begin() + static_cast<std::ptrdiff_t>(first));
        }
      }
      if (!UploadConstants(context, rows, &resolve_state.previous_object_transform,
                           "cannot create the previous object constants buffer; moved static meshes and tessellated draws without their own last frame keep their mask")) {
        return PreviousMiss::NO_UPLOAD;
      }
      return std::nullopt;
    };

    bindings.views_kept = bindings.current_view != nullptr && bindings.previous_view != nullptr;

    // Streams the engine rewrote this frame hold the current-frame shape: the velocity copies of a tessellated draw
    // read the last-frame bytes in their place.
    bindings.previous_vertex_buffers = bindings.current_vertex_buffers;
    // The streams the last-frame shape replays from: the current ones, with each stream the engine rewrote this frame
    // replaced by its bytes as the previous player render drew them. False when a rewritten stream has none.
    bindings.replayed_streams = bindings.current_vertex_buffers;
    bool streams_replayable = true;
    if (marked.pool_instanced) {
      PairPoolInstances(cmd_list, draw, bindings.current_vertex_buffers, &marked);
    }
    bindings.instanced_last_frame = (marked.cpu_instanced ? &marked.cpu_last_frame : &rendering_mesh_emitter.last_frame);
    if (marked.sprite_quads && IsPlayerViewDraw()) {
      PairSpriteQuads(bindings.current_constants, &marked);
    }
    // The morph delta buffer of the draw chunk at the current-frame level of detail, whose last frame the engine inputs
    // rebuild; without one, or written this frame and not bound, its last frame cannot be replayed.
    std::uintptr_t morph_buffer = 0u;
    if (skinned_mesh_object != 0u && morphing_chunk) {
      const auto* mesh_object = reinterpret_cast<const void*>(skinned_mesh_object);
      morph_buffer = MorphBufferKey(mesh_object, EngineField<std::int32_t>(EngineField<const void*>(mesh_object, MESH_OBJECT_DYNAMIC_DATA_FIELD), DYNAMIC_DATA_LOD_FIELD));
    }
    bool morph_deltas_unknown = skinned_mesh_object != 0u && morphing_chunk && morph_buffer == 0u;
    // Bytes of an engine-written vertex buffer as the previous player render drew them, uploaded once per version into
    // an add-on copy; null without them (not drawn then, drawn in two versions, or not kept).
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
      // A rope draw of the last-render build replays the buffer of this render, which holds the vertices of that build.
      if (buffer == nullptr || !stream_write.written || marked.cached_rope_build) continue;
      // A rope draw rebuilt from the previous build of its proxy replays the add-on upload of the mesh builder vertices
      // at the last-frame positions, laid out as the engine copied the builder vertices into this buffer.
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
      // Without kept positions, the draw range is known in the last-frame bytes only where that render drew the buffer
      // at one binding, that of this draw.
      const DrawnVersion& previous_drawn = stream_write.previous_drawn;
      const bool same_range = !previous_drawn.several_bindings && previous_drawn.binding == std::pair<std::uint32_t, std::uint32_t>{bindings.vertex_offsets[slot], bindings.vertex_strides[slot]};
      ID3D11Buffer* const replayed = (same_range ? previous_bytes(buffer_key, previous_drawn) : nullptr);
      if (replayed == nullptr) {
        streams_replayable = false;
        continue;
      }
      bindings.replayed_streams[slot] = replayed;
    }
    // A rebuilt rope draw none of whose streams the engine wrote this frame would replay the positions of this build.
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
    // An index buffer the engine wrote after the previous player render drew it holds no indices of the last-frame
    // shape. The sprite fill indices of quad i are 4i, 4i + 2, 4i + 3, 4i, 4i + 1, 4i + 2 in every render: the indices
    // of this render draw the last-render quads, replayed in the quad order of this render. A rope draw replaying a
    // build draws the indices of that build.
    if (index_write.written && !marked.sprite_quads && !marked.replays_rope_build) {
      streams_replayable = false;
    }
    // A stream or index buffer rewritten without last-frame bytes changed the mesh shape: the camera motion would not
    // hold for it.
    bindings.takes_mask = bindings.takes_mask || !streams_replayable;
    // The last-frame morph deltas of a morphing chunk whose buffer the engine rebuilt this frame: the engine rebuild of
    // the targets and weights the replaced pose drew with (none: no deltas) at the current-frame level of detail, with
    // its per-level filter; bound in place of the draw delta stream. A target the current-frame rebuild did not read
    // may be gone.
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
      // The engine packed tangent delta bytes: byte / 127.5 - 1 unpacked, x * 127.5 + 128 truncated and clamped packed.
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

    // The last-frame constant buffers the velocity copies of a tessellated draw read, by stage: the engine bytes the
    // draw kept, uploaded, or rebuilt from engine data.
    bindings.previous_vertex_offsets = bindings.vertex_offsets;
    bindings.previous_vertex_strides = bindings.vertex_strides;
    std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 3> own_constants = {};
    bindings.previous_vertex_constants = &own_constants[0];
    bindings.previous_hull_constants = &own_constants[1];
    bindings.previous_domain_constants = &own_constants[2];
    // The last-frame constants of a tessellated draw that kept none, rebuilt from engine data.
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_vertex_constants = {};
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_hull_constants = {};
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> rebuilt_domain_constants = {};
    const std::uint64_t primitive_key = PrimitiveKey(marked.scene_info, marked.vertex_shader, marked.hull_shader_hash, marked.domain_shader_hash, index_buffer, index_offset, draw);
    // Uploads the slot 10 constants (vertex and domain stages) as the last-render fill of the depth priority group
    // whose fill the draw reads (the last base pass group on this thread, filled in this player render) into the add-on
    // slot 10 buffer; why it could not, else none.
    auto upload_previous_group_constants = [&]() -> std::optional<PreviousMiss> {
      if (!last_group_fill.player || last_group_fill.frame != frame || LastRenderHistoryLost()) return PreviousMiss::NO_GROUP_CONSTANTS;
      const auto group = resolve_state.group_constants.find(last_group_fill.group);
      if (group == resolve_state.group_constants.end()) return PreviousMiss::NO_GROUP_CONSTANTS;
      const auto& [group_key, fills] = *group;
      const GroupConstants& last_fill = fills[previous_parity];
      if (last_fill.frame + 1u != frame || last_fill.ambiguous) return PreviousMiss::NO_GROUP_CONSTANTS;
      if (!UploadConstants(context, last_fill.values, &resolve_state.previous_group_constants,
                           "cannot create a buffer for last frame's slot 10 constants; draws without their own last frame keep their mask")) {
        return PreviousMiss::NO_UPLOAD;
      }
      return std::nullopt;
    };
    // Rebuilds the last-frame values of every engine-set slot of a stage the draw reads, into previous (the bound
    // buffers of the stage); a slot the engine binds whole keeps the current values. Why it could not, else none.
    auto rebuild_material_slots = [&](std::size_t stage, const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& bound,
                                      const auto& reads, std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>* previous) -> std::optional<PreviousMiss> {
      if (resolve_state.shader_state_rhi == nullptr) return PreviousMiss::NO_MATERIAL_COPY;
      for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
        if (!MaterialHistorySlot(stage, slot) || !reads(slot)) continue;
        const std::span<const float> current = RhiConstants(stage, slot, bound[slot]);
        if (current.empty()) continue;
        // The last-frame values of the slot: the last-frame rows of the primitive section when it was drawn with the
        // same shaders; otherwise the current RHI copy with the rows the stage material binding entries upload set to
        // the last-render values of the draw material proxy.
        const auto stage_slot = static_cast<std::uint32_t>(stage * 16u + slot);
        std::optional<std::vector<float>> rows = [&]() -> std::optional<std::vector<float>> {
          if (const auto own = resolve_state.primitive_constants.find(primitive_key); marked.material_setup && marked.scene_info != 0u && !marked.added_since_last_render && own != resolve_state.primitive_constants.end()) {
            const auto& [own_key, own_history] = *own;
            if (const auto last = own_history.rows[previous_parity].find(stage_slot);
                own_history.frames[previous_parity] + 1u == frame && own_history.index_lifetimes[previous_parity] == index_write.lifetime && last != own_history.rows[previous_parity].end()) {
              const auto& [last_key, last_rows] = *last;
              std::vector<float> rebuilt(current.begin(), current.end());
              std::copy_n(last_rows.begin(), std::min(last_rows.size(), rebuilt.size()), rebuilt.begin());
              return rebuilt;
            }
          }
          // The last material Set of the stage on this thread belongs to the draw: the engine sets material parameters
          // before DrawMesh. Its binding entries in the slot take the values the last-render draw of the scene info
          // read; a stage that binds none in the slot needs none.
          const MaterialSetCall& set_call = material_set_calls[stage];
          if (marked.material == 0u || set_call.proxy != marked.material || set_call.frame != frame) return std::nullopt;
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
                if (last_values == nullptr) return std::nullopt;
              }
              const std::span<const float> last_elements = (scalars ? std::span<const float>(last_values->scalars) : std::span<const float>(last_values->vectors));
              const std::size_t element_float = static_cast<std::size_t>(EngineField<std::uint32_t>(binding, MATERIAL_ENTRY_ELEMENT_FIELD)) * 4u;
              const std::size_t first_float = EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
              const std::size_t floats = std::min<std::size_t>(EngineField<std::uint16_t>(binding, MATERIAL_ENTRY_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_COUNT_FIELD), 16u) / sizeof(float);
              if (element_float + floats > last_elements.size() || first_float + floats > rebuilt.size()) return std::nullopt;
              std::copy_n(last_elements.begin() + static_cast<std::ptrdiff_t>(element_float), floats, rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
            }
          }
          // The material SetMesh parameters the stage reads in the slot: last-render values of the draw scene info,
          // whichever stage SetMesh wrote them. The domain stage parameter from the mesh element LocalToWorld keeps the
          // bytes of this render, which equal the last-render ones while the LocalToWorld does.
          if (marked.scene_info != 0u) {
            const MeshParameterCall& mesh_call = mesh_parameter_calls[stage];
            if (mesh_call.scene_info != marked.scene_info || mesh_call.frame != frame) return std::nullopt;
            for (std::size_t parameter = 0u; parameter < MESH_PARAMETER_BYTES.size(); ++parameter) {
              const std::byte* const record = static_cast<const std::byte*>(mesh_call.parameters) + MESH_PARAMETERS_FIELD + (parameter * SHADER_PARAMETER_BYTES);
              const std::uint16_t bytes = std::min(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), MESH_PARAMETER_BYTES[parameter]);
              if (bytes == 0u || EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) != slot) continue;
              const auto value = resolve_state.mesh_parameter_values.find((static_cast<std::uint64_t>(marked.scene_info) * 8u) + parameter);
              if (value == resolve_state.mesh_parameter_values.end()) return std::nullopt;
              const auto& [value_key, values_by_parity] = *value;
              const MeshParameterValue& last_value = values_by_parity[previous_parity];
              const float* last_values = last_value.values.data();
              // An orientation belongs to the mesh element: the last-render record is taken only for the same static
              // draw-list element.
              const std::uintptr_t drawn_mesh = (SetUpForDrawnMesh(next_scene_info.mesh) ? next_scene_info.mesh : 0u);
              if (last_value.frame + 1u == frame
                  && (parameter != OBJECT_ORIENTATION_PARAMETER || (mesh_bracket.static_element && drawn_mesh != 0u && last_value.mesh == drawn_mesh))) {
                if (LastRenderHistoryLost() || last_value.agreed_bytes < bytes) return std::nullopt;
              } else {
                const UnrecordedSetMeshValue unrecorded =
                    UnrecordedSetMeshParameter(marked.scene_info, (SetUpForDrawnMesh(next_scene_info.mesh) && mesh_bracket.static_element ? next_scene_info.mesh : 0u), parameter,
                                               values_by_parity[frame & 1u], bytes, frame);
                if (unrecorded.values == nullptr) return std::nullopt;
                last_values = unrecorded.values;
              }
              const std::size_t first_float = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
              const std::size_t floats = bytes / sizeof(float);
              if (first_float + floats > rebuilt.size()) return std::nullopt;
              std::copy_n(last_values, floats, rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
            }
            if (stage == 2u) {
              const std::byte* const record = static_cast<const std::byte*>(mesh_call.shader) + DOMAIN_LOCAL_TO_WORLD_PARAMETER_FIELD;
              if (EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD) != 0u && EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == slot) {
                const std::optional<std::array<float, 16>> previous_mesh = previous_mesh_local_to_world();
                if (!previous_mesh.has_value() || *previous_mesh != next_mesh_transform.local_to_world) return std::nullopt;
              }
            }
            // The extra vertex stage parameter after the SetMesh body: the mesh LocalToWorld with its rows 0-2
            // normalized by the engine function, from the last-render LocalToWorld.
            if (stage == 0u) {
              const std::byte* const record = static_cast<const std::byte*>(mesh_call.parameters) + VERTEX_NORMALIZED_LOCAL_TO_WORLD_PARAMETER_FIELD;
              if (const std::uint16_t bytes = std::min<std::uint16_t>(EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_COUNT_FIELD), sizeof(float) * 16u);
                  bytes != 0u && EngineField<std::uint16_t>(record, SHADER_PARAMETER_BUFFER_INDEX_FIELD) == slot) {
                std::optional<std::array<float, 16>> previous_mesh = previous_mesh_local_to_world();
                if (!previous_mesh.has_value()) return std::nullopt;
                normalize_matrix_rows(previous_mesh->data(), *reinterpret_cast<const float*>(game_image + NORMALIZED_LOCAL_TO_WORLD_TOLERANCE_OFFSET));
                const std::size_t first_float = EngineField<std::uint16_t>(record, SHADER_PARAMETER_BYTE_OFFSET_FIELD) / sizeof(float);
                if (first_float + (bytes / sizeof(float)) > rebuilt.size()) return std::nullopt;
                std::copy_n(previous_mesh->begin(), bytes / sizeof(float), rebuilt.begin() + static_cast<std::ptrdiff_t>(first_float));
              }
            }
          }
          return rebuilt;
        }();
        if (!rows.has_value()) return PreviousMiss::NO_MATERIAL_COPY;
        // A skinned draw keeps the current LocalToWorld: its palette carries the move.
        if (marked.skinned && stage == 0u && slot == next_skinned_draw.transform_slot) {
          const std::size_t first = next_skinned_draw.transform_offset / sizeof(float);
          const std::size_t last = std::min(rows->size(), first + next_skinned_draw.transform_bytes / sizeof(float));
          for (std::size_t value = first; value < last; ++value) {
            (*rows)[value] = current[value];
          }
        }
        // Into the add-on buffer for the stage slot.
        ID3D11Buffer*& previous_slot = resolve_state.previous_slot_constants[stage_slot];
        if (!UploadConstants(context, *rows, &previous_slot,
                             "cannot create a buffer for last frame's material constants; draws without their own last frame keep their mask")) {
          return PreviousMiss::NO_UPLOAD;
        }
        (*previous)[slot] = previous_slot;
      }
      return std::nullopt;
    };
    if (marked.tessellated) {
      const bool captured_last_frame = !keeps_no_history && !marked.added_since_last_render && bindings.captured->copied_frame != UINT64_MAX && bindings.captured->copied_frame + 1u == resolve_state.player_render;
      bindings.has_previous = captured_last_frame && bindings.views_kept && (!marked.mesh_particle || particle_last_local_to_world.has_value());
      // A slot its velocity copies read had no engine bytes at the last-frame capture: the last-frame shape is unknown,
      // and no rebuild stands in for it.
      if (captured_last_frame && bindings.captured->constants_without_engine_bytes[previous_set]) {
        bindings.has_previous = false;
        streams_replayable = false;
        bindings.takes_mask = true;
      }
      auto reads_previous = [&](std::size_t stage, UINT slot) { return marked.draws_velocity && marked.velocity_pipeline->previous_slots[stage][slot] != VelocityPipeline::NO_SLOT; };
      auto stage_constants = [&](std::size_t stage) -> const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& {
        if (stage == 0u) return bindings.current_constants;
        return (stage == 1u ? bindings.current_hull_constants : bindings.current_domain_constants);
      };
      // The engine bytes of each constant buffer the velocity copies read, as large as the bound buffer: the RHI CPU
      // copy of a slot its draw commits, or for its slot 10 buffer the global that buffer is filled from. A slot read
      // without them marks the capture.
      if (bindings.keeps_data) {
        bool without_engine_bytes = false;
        std::vector<float>& kept = bindings.captured->constants[current_set];
        std::vector<KeptConstantRange>& kept_ranges = bindings.captured->constant_ranges[current_set];
        kept.clear();
        kept_ranges.assign(3u * VERTEX_CONSTANT_SLOTS, {});
        for (std::size_t stage = 0u; stage < 3u; ++stage) {
          for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
            ID3D11Buffer* const bound = stage_constants(stage)[slot];
            if (!reads_previous(stage, slot) || bound == nullptr) continue;
            const std::span<const float> engine_bytes = EngineConstants(stage, slot, bound);
            if (engine_bytes.empty()) {
              without_engine_bytes = true;
              continue;
            }
            const auto offset = static_cast<std::uint32_t>(kept.size());
            kept.insert(kept.end(), engine_bytes.begin(), engine_bytes.end());
            kept_ranges[stage * VERTEX_CONSTANT_SLOTS + slot] = {.offset = offset, .count = static_cast<std::uint32_t>(engine_bytes.size())};
          }
        }
        bindings.captured->constants_without_engine_bytes[current_set] = without_engine_bytes;
      }
      // Each stream as the draw bound it last frame: the same buffer (by its record), unwritten since, at the
      // last-frame binding; else the engine bytes of the buffer it bound then as the previous player render drew them,
      // at that binding. A slot neither gives holds the last-frame shape nowhere: no rebuild replays it either.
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
        // The last frame of a morph delta buffer is the engine-data rebuild at the current level of detail: it joins
        // this history only when the draw bound the same buffer last frame, else the whole draw is rebuilt. The other
        // slots are checked either way: one this history cannot reproduce blocks the rebuild too.
        if (morph_slot == slot) {
          rebuilds_morph_slot = previous_lifetime != 0u && previous_stream == current_stream && previous_lifetime == current_lifetime;
          // Inputs of another buffer or version than the one this draw read leave its last-frame deltas unknown.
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
        bindings.has_previous = false;
        streams_replayable = false;
        bindings.takes_mask = true;
      }
      // Nor do indices the engine rewrote this frame, or another index buffer at the last-frame address, hold the
      // last-frame shape; nor are the last-frame streams read through the elements of another input layout.
      const std::uint64_t previous_index_lifetime = bindings.captured->index_lifetimes[previous_set];
      const bool input_layout_changed = drawn_streams.input_layout != bindings.captured->input_layouts[previous_set];
      if (bindings.keeps_data) {
        bindings.captured->index_lifetimes[current_set] = index_write.lifetime;
        bindings.captured->input_layouts[current_set] = drawn_streams.input_layout;
      }
      if (index_write.written || index_write.lifetime != previous_index_lifetime || input_layout_changed) {
        bindings.has_previous = false;
      }
      // The rebuilt deltas of the morph slot, bound at the current-frame binding; without them, the whole draw is
      // rebuilt, with the same miss.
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
      // The last-frame constants: the engine bytes the draw kept, uploaded into the add-on buffer for each slot. A
      // failed upload leaves the last-frame shape unknown: the draw takes the mask.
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
          bindings.has_previous = false;
          streams_replayable = false;
          bindings.takes_mask = true;
        }
      }
      // The rebuild this history falls back to replays the current streams at the current bindings, through the current
      // input layout: not those of last frame when this history shows a stream bound otherwise or another layout then.
      if (own_history && !bindings.has_previous && (other_streams_moved || input_layout_changed)) {
        streams_replayable = false;
        bindings.takes_mask = true;
      }
      if (bindings.keeps_data) {
        bindings.captured->latest = current_set;
        bindings.captured->copied_frame = resolve_state.player_render;
      }

      // A draw of the player view, whose per-view buffers and material history the frame keeps.
      const bool player_view_draw = IsPlayerViewDraw();

      // A draw that kept no last-frame constants rebuilds them from engine data, over the last-frame streams: the
      // per-view buffers from their last-frame copies, the material ones from its last-frame draw, the transform from
      // that of the primitive before the current update (folded into the last-frame palette for a skinned draw); the
      // rest are those of this frame.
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
      }
    } else {
      ID3D11Buffer* previous_positions = bindings.captured->positions[bindings.captured->latest_positions];
      D3D11_BUFFER_DESC positions_desc = {};
      if (previous_positions != nullptr) {
        previous_positions->GetDesc(&positions_desc);
      }
      const bool positions_kept = previous_positions != nullptr && bindings.captured->positions_frame + 1u == resolve_state.player_render;
      // Positions streamed out in the last-frame index order pair with the current ones only while the indices are the
      // last-frame ones, which an index buffer the engine wrote since does not show; the engine draw from CPU data keys
      // its index bytes. Pool instance k is not the last-frame instance k: it always rebuilds last frame from the
      // paired records.
      const bool same_vertex_count = positions_desc.ByteWidth == bindings.required_bytes;
      bindings.has_previous = !keeps_no_history && !marked.added_since_last_render && positions_kept && same_vertex_count && bindings.views_kept && !marked.pool_instanced && !marked.sprite_quads
                              && (!marked.mesh_particle || particle_last_local_to_world.has_value())
                              && (cpu_data_draw.indices != nullptr || (!index_write.written && index_write.lifetime == bindings.captured->positions_index_lifetime));
      // A draw keeping no history is counted with the repeats or the draws without a scene info, not as a separate miss.
      if (!keeps_no_history) {
        if (!positions_kept) {
          CountSkip(Skip::HISTORY_NOT_LAST_FRAME, marked.vertex_shader);
        } else if (!same_vertex_count) {
          CountSkip(Skip::HISTORY_VERTEX_COUNT, marked.vertex_shader);
        } else if (!bindings.views_kept) {
          CountSkip(Skip::HISTORY_NO_VIEW_COPY, marked.vertex_shader);
        } else if (cpu_data_draw.indices == nullptr && (index_write.written || index_write.lifetime != bindings.captured->positions_index_lifetime)) {
          CountSkip(Skip::HISTORY_INDICES_CHANGED, marked.vertex_shader);
        }
      }
      // A skinned or moved static draw that kept no last-frame positions streams out the last-frame shape below, with
      // the last-frame view at b1: a skinned one with the last-frame palette of its chunk and the last-frame
      // LocalToWorld folded in after the current inverse (b3), so the current b0 places it; a static one with the
      // last-frame LocalToWorld rows in its object constants (b7); a CPU-built one with the current ones. Over the
      // last-frame streams: vertex streams the CPU wrote this frame hold the current shape, so each needs its copy from
      // before the write (the engine writes skinned mesh morph deltas only when it updates the mesh object).
      const bool replays_engine_data = marked.skinned || marked.cpu_built || (marked.mesh_route == MeshRoute::WITH_OBJECT_ROWS && marked.reads_object_transform);
      std::optional<PreviousMiss> miss;
      if (!bindings.has_previous && replays_engine_data) {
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
          // The last-frame records of the current-frame instances in the instance stream, at the offset the engine
          // bound it, and the VS slot of the shader instanced translation parameter with the last-frame
          // PreViewTranslation plus the ZOffset of that frame at the parameter offset, which the vertex factory adds to
          // the translation of every instance. At size 0 the engine writes no translation, and neither does the replay.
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
            // The replay binds the last-frame view at b1, and its palette or object constants, over any other copy of
            // those slots.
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
          // The last-render quads of the particles in this render, in the sprite vertex slot where this draw reads its
          // vertices, and the last-render VS b0 of the instance; the replay binds the last-render view at b1.
          const UINT placement = bindings.vertex_offsets[SPRITE_VERTEX_SLOT] + static_cast<UINT>(draw.base_vertex) * SPRITE_VERTEX_BYTES;
          const auto vertex_bytes = static_cast<UINT>(marked.sprite_previous_vertices.size());
          assert(draw.base_vertex >= 0 && bindings.vertex_strides[SPRITE_VERTEX_SLOT] == SPRITE_VERTEX_BYTES && "the draw from CPU data reads its vertices from the slot's base");
          D3D11_BUFFER_DESC vertices_desc = {};
          if (resolve_state.previous_sprite_vertices != nullptr) {
            resolve_state.previous_sprite_vertices->GetDesc(&vertices_desc);
          }
          // The replay supplies the last-render b0 of the instance, view at b1 and slot 10 fill of the draw group; a
          // shader that reads another constant buffer would read current values.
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
          // The last-render material rows of a shader-animated draw, skinned or not (a skinned draw keeps the current
          // LocalToWorld, its palette carries the move).
          if (!miss.has_value() && marked.shader_animated) {
            bindings.replayed_material_constants = bindings.current_constants;
            miss = rebuild_material_slots(0u, bindings.current_constants, [&](UINT slot) { return (marked.vertex_constant_slots & (1u << slot)) != 0u; }, &bindings.replayed_material_constants);
          }
          // Every rigid or skinned replay whose shader reads slot 10 takes the last-render fill of its group.
          if (!miss.has_value() && (marked.vertex_constant_slots & (1u << 10u)) != 0u) {
            miss = upload_previous_group_constants();
            bindings.replayed_material_constants[10] = resolve_state.previous_group_constants;
          }
        }
      }
      bindings.replays_previous = !bindings.has_previous && !keeps_no_history && replays_engine_data && !miss.has_value();
    }
    if (!without_identity) {
      bindings.captured->frame = resolve_state.player_render;
    }

    const RecordedMotion recorded = RecordOrDrawMotion(context, device, draw, index_write, marked, &bindings);
    batched = recorded.batched;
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

  // Batched and tessellated draws are done; a mesh the stream-out path cannot take is masked at the draw, except a
  // tessellated one without its copies, which keeps the camera motion. Depth-writing non-mesh particle VFs skip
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
  // The mask records the depth it was drawn at, so that the check before the upscaler clears it where a later draw hid
  // it. Its shader reads SV_Position from the register the game vertex shader writes it to; without the read-only view
  // the check needs, nothing is drawn.
  ID3D11DepthStencilView* const read_only_depth_view = ReadOnlyDepthView(context, bindings.depth_view);
  ID3D11PixelShader* mask_shader = nullptr;
  // With a geometry or domain shader bound, the position reaches the pixel shader in the output register of the last
  // active stage.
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
    NoteCheckedDepthView(bindings.depth_view);
    ++resolve_state.motion_fallbacks;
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
