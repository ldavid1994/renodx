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
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <mutex>
#include <new>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../shared.h"
#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_samplers.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_motion.hpp"

namespace batmanac::upscaling {

// ResolveSceneColor(rect {x1, y1, x2, y2}), __thiscall on GSceneRenderTargets, ret 4: copies the scene color surface into
// its resolved texture. Called, not hooked.
using ResolveSceneColorFunction = void(__thiscall*)(void*, const std::array<std::int32_t, 4>*);
static ResolveSceneColorFunction resolve_scene_color = nullptr;
// DLSS's guideline: 8 Halton phases times (output / render size)^2, and the jitter here is at native resolution.
constexpr std::uint32_t JITTER_PHASE_COUNT = 8u;

static void DestroyOutputs(reshade::api::device* device) {
  for (const std::span<ComputeTarget> targets : {std::span<ComputeTarget>(resolve_state.outputs), std::span<ComputeTarget>(resolve_state.depth_history),
                                                 std::span<ComputeTarget>(resolve_state.color_history)}) {
    for (auto& item : targets) {
      if (item.srv.handle != 0u) {
        device->destroy_resource_view(item.srv);
      }
      if (item.uav.handle != 0u) {
        device->destroy_resource_view(item.uav);
      }
      if (item.rtv.handle != 0u) {
        device->destroy_resource_view(item.rtv);
      }
      if (item.resource.handle != 0u) {
        device->destroy_resource(item.resource);
      }
      item = {};
    }
  }
  resolve_state.effect_color_frame = UINT64_MAX;
  resolve_state.glass_depth_frame = UINT64_MAX;
  resolve_state.width = 0u;
  resolve_state.height = 0u;
}
constexpr UINT UPSCALING_UNORDERED_ACCESSES = 8u;

// A shader input bound in one stage's slot, referenced.
struct BoundShaderResource {
  std::size_t stage = 0u;
  UINT slot = 0u;
  ID3D11ShaderResourceView* view = nullptr;
};

struct ShaderResourceStage {
  void (STDMETHODCALLTYPE ID3D11DeviceContext::*get)(UINT, UINT, ID3D11ShaderResourceView**) = nullptr;
  void (STDMETHODCALLTYPE ID3D11DeviceContext::*set)(UINT, UINT, ID3D11ShaderResourceView* const*) = nullptr;
};
constexpr std::array<ShaderResourceStage, 6> SHADER_RESOURCE_STAGES = {{
    {.get = &ID3D11DeviceContext::VSGetShaderResources, .set = &ID3D11DeviceContext::VSSetShaderResources},
    {.get = &ID3D11DeviceContext::HSGetShaderResources, .set = &ID3D11DeviceContext::HSSetShaderResources},
    {.get = &ID3D11DeviceContext::DSGetShaderResources, .set = &ID3D11DeviceContext::DSSetShaderResources},
    {.get = &ID3D11DeviceContext::GSGetShaderResources, .set = &ID3D11DeviceContext::GSSetShaderResources},
    {.get = &ID3D11DeviceContext::PSGetShaderResources, .set = &ID3D11DeviceContext::PSSetShaderResources},
    {.get = &ID3D11DeviceContext::CSGetShaderResources, .set = &ID3D11DeviceContext::CSSetShaderResources},
}};

// Fixed storage, collected inside engine calls, where an allocation failure must not throw.
struct BoundShaderResources {
  std::array<BoundShaderResource, SHADER_RESOURCE_STAGES.size() * D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> views = {};
  std::size_t count = 0u;
};
// Render thread only, kept off the stack. Resolve's composite and the particle replay each collect and rebind within
// one call.
static BoundShaderResources scene_input_views;

// Collects into found the shader inputs of every stage that view resource. Binding resource as a render target unbinds
// them all; RebindViews puts them back once the render targets are restored.
static void CollectViewsOf(ID3D11DeviceContext* context, ID3D11Resource* resource, BoundShaderResources* found) {
  found->count = 0u;
  for (std::size_t stage = 0u; stage < SHADER_RESOURCE_STAGES.size(); ++stage) {
    std::array<ID3D11ShaderResourceView*, D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> views = {};
    (context->*SHADER_RESOURCE_STAGES[stage].get)(0u, static_cast<UINT>(views.size()), views.data());
    for (UINT slot = 0u; slot < views.size(); ++slot) {
      if (views[slot] == nullptr) continue;
      ID3D11Resource* viewed = nullptr;
      views[slot]->GetResource(&viewed);
      viewed->Release();
      if (viewed == resource) {
        found->views[found->count++] = {.stage = stage, .slot = slot, .view = views[slot]};
      } else {
        views[slot]->Release();
      }
    }
  }
}

// Binds the views CollectViewsOf found again, releases them and empties views.
static void RebindViews(ID3D11DeviceContext* context, BoundShaderResources* views) {
  for (const BoundShaderResource& bound : std::span(views->views).first(views->count)) {
    (context->*SHADER_RESOURCE_STAGES[bound.stage].set)(bound.slot, 1u, &bound.view);
    bound.view->Release();
  }
  views->count = 0u;
}

// Upscales the scene color surface in place: the composite draws into its render target view.
[[nodiscard]] static bool Resolve(reshade::api::command_list* cmd_list, const SceneColorSurface& surface) {
  auto* device = cmd_list->get_device();
  const reshade::api::resource scene = {reinterpret_cast<std::uintptr_t>(surface.texture)};
  const reshade::api::resource_view scene_srv = {reinterpret_cast<std::uintptr_t>(surface.srv)};
  const reshade::api::resource_desc scene_desc = device->get_resource_desc(scene);
  if (scene_desc.texture.samples != 1u || scene_desc.texture.format != reshade::api::format::r16g16b16a16_float) {
    TurnOffAntiAliasing(std::format("the scene color surface is format {} with {} samples; the upscaler reads a 1-sample RGBA16F scene",
                                    static_cast<std::uint32_t>(scene_desc.texture.format), scene_desc.texture.samples));
    return false;
  }
  // The scene depth the base passes wrote: copied at group 3's begin in a render it cleared, else the engine's.
  const bool reads_group_three_depth = (resolve_state.group_three_depth_render == resolve_state.player_render);
  ID3D11ShaderResourceView* const scene_depth_srv = (reads_group_three_depth ? resolve_state.group_three_depth_srv : ReadSceneDepthTexture().srv);
  if (scene_depth_srv == nullptr) {
    TurnOffAntiAliasing("the engine's scene depth has no texture or no shader resource view of it");
    return false;
  }
  // Drawn once the scene is accepted: a skipped scene can be followed by the real one, with more draws in front.
  DrawBatchedMotion(reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native()));

  resolve_state.last_attempt_frame = resolve_state.player_render;
  // This render's view and the previous player render's of the same view state, as InitViews left them.
  const auto player_views = resolve_state.player_views.find(resolve_state.player_view_state);
  if (player_views == resolve_state.player_views.end() || player_views->second[0].render != resolve_state.player_render) {
    return CountSkip(Skip::NO_PLAYER_VIEW, 0u);
  }
  const auto& [latest_view, earlier_view] = player_views->second;
  const ViewMatrices current_view = latest_view.view;
  const bool has_previous_view = earlier_view.render + 1u == resolve_state.player_render;
  const ViewMatrices previous_view = (has_previous_view ? earlier_view.view : current_view);
#ifndef NDEBUG
  resolve_state.draw_bracket.group_three_depth_upscales += (reads_group_three_depth ? 1u : 0u);
  {
    const auto family = EngineField<std::uintptr_t>(reinterpret_cast<const void*>(resolve_state.player_view), VIEW_FAMILY_FIELD);
    const auto show_flags = EngineField<std::uint32_t>(reinterpret_cast<const void*>(family), FAMILY_SHOW_FLAGS_FIELD);
    resolve_state.draw_bracket.upscales_without_base_pass_depth += ((show_flags & SHOW_FLAG_BASE_PASS_WITHOUT_DEPTH) != 0u ? 1u : 0u);
  }
#endif

  if (resolve_state.layout.handle == 0u) {
    const std::array<reshade::api::pipeline_layout_param, 4> params = {
        reshade::api::pipeline_layout_param(reshade::api::descriptor_range{
            .dx_register_index = 0u, .count = UPSCALING_SHADER_RESOURCES, .visibility = reshade::api::shader_stage::compute, .type = reshade::api::descriptor_type::shader_resource_view}),
        reshade::api::pipeline_layout_param(reshade::api::descriptor_range{
            .dx_register_index = 0u, .count = UPSCALING_UNORDERED_ACCESSES, .visibility = reshade::api::shader_stage::compute, .type = reshade::api::descriptor_type::unordered_access_view}),
        reshade::api::pipeline_layout_param(reshade::api::constant_range{
            .dx_register_index = 0u, .count = sizeof(UpscalingConstants) / sizeof(std::uint32_t), .visibility = reshade::api::shader_stage::compute}),
        reshade::api::pipeline_layout_param(reshade::api::constant_range{
            .dx_register_index = 13u, .count = sizeof(ShaderInjectData) / sizeof(std::uint32_t), .visibility = reshade::api::shader_stage::compute}),
    };
    const reshade::api::shader_desc prepare_shader = {.code = __upscaling_prepare.data(), .code_size = __upscaling_prepare.size()};
    const reshade::api::pipeline_subobject prepare_subobject = {
        .type = reshade::api::pipeline_subobject_type::compute_shader, .count = 1u, .data = const_cast<reshade::api::shader_desc*>(&prepare_shader)};
    if (!device->create_pipeline_layout(static_cast<std::uint32_t>(params.size()), params.data(), &resolve_state.layout)
        || !device->create_pipeline(resolve_state.layout, 1u, &prepare_subobject, &resolve_state.prepare_pipeline)) {
      TurnOffAntiAliasing("cannot create the input pass pipeline");
      return false;
    }
    auto* native_device = reinterpret_cast<ID3D11Device*>(device->get_native());
    if (const HRESULT result = native_device->CreateVertexShader(__upscaling_composite_vertex.data(), __upscaling_composite_vertex.size(), nullptr, &resolve_state.composite_vertex_shader);
        FAILED(result)) {
      WarnOnce("cannot create the composite vertex shader", result);
      TurnOffAntiAliasing("cannot create the composite shaders");
      return false;
    }
    if (const HRESULT result = native_device->CreatePixelShader(__upscaling_composite_pixel.data(), __upscaling_composite_pixel.size(), nullptr, &resolve_state.composite_pixel_shader);
        FAILED(result)) {
      WarnOnce("cannot create the composite pixel shader", result);
      TurnOffAntiAliasing("cannot create the composite shaders");
      return false;
    }
    for (std::size_t source = 0u; source < resolve_state.composite_snapshot_alpha.size(); ++source) {
      const std::array<float, 4> constants = {static_cast<float>(source), 0.f, 0.f, 0.f};
      const D3D11_BUFFER_DESC buffer_desc = {.ByteWidth = sizeof(constants), .Usage = D3D11_USAGE_IMMUTABLE, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
      const D3D11_SUBRESOURCE_DATA initial_data = {.pSysMem = constants.data()};
      if (const HRESULT result = native_device->CreateBuffer(&buffer_desc, &initial_data, &resolve_state.composite_snapshot_alpha[source]); FAILED(result)) {
        WarnOnce("cannot create the composite pixel shader's constant buffers", result);
        TurnOffAntiAliasing("cannot create the composite shaders");
        return false;
      }
    }
    // The glass depth keeps the nearest pane by MIN blending its single channel.
    UINT glass_depth_support = 0u;
    if (const HRESULT result = native_device->CheckFormatSupport(DXGI_FORMAT_R32_FLOAT, &glass_depth_support);
        FAILED(result) || (glass_depth_support & D3D11_FORMAT_SUPPORT_BLENDABLE) == 0u) {
      WarnOnce("cannot blend R32_FLOAT render targets for the glass depth", result);
      TurnOffAntiAliasing("cannot create the glass depth blend");
      return false;
    }
    D3D11_BLEND_DESC glass_depth_blend = {};
    glass_depth_blend.RenderTarget[0] = {.BlendEnable = TRUE,
                                         .SrcBlend = D3D11_BLEND_ONE,
                                         .DestBlend = D3D11_BLEND_ONE,
                                         .BlendOp = D3D11_BLEND_OP_MIN,
                                         .SrcBlendAlpha = D3D11_BLEND_ONE,
                                         .DestBlendAlpha = D3D11_BLEND_ONE,
                                         .BlendOpAlpha = D3D11_BLEND_OP_MIN,
                                         .RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED};
    if (const HRESULT result = native_device->CreateBlendState(&glass_depth_blend, &resolve_state.glass_depth_blend_state); FAILED(result)) {
      WarnOnce("cannot create the glass depth blend state", result);
      TurnOffAntiAliasing("cannot create the glass depth blend");
      return false;
    }
  }

  // With one view per player render, a resolve at the previous player render and that render's view of the same view
  // state are the history of this view state.
  const bool resolved_previous_render = resolve_state.last_resolve_frame + 1u == resolve_state.player_render;
  bool history_valid = has_previous_view && resolved_previous_render && !latest_view.engine_history_reset;
#ifndef NDEBUG
  // The upscaler's history built from motion without the camera's does not hold for the full motion, nor the other way.
  if (const bool upscaler_gets_tracked_motion = (shader_injection->custom_dlaa_debug_view == CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION);
      upscaler_gets_tracked_motion != resolve_state.upscaler_got_tracked_motion) {
    resolve_state.upscaler_got_tracked_motion = upscaler_gets_tracked_motion;
    history_valid = false;
  }
#endif
  const bool size_changed = (resolve_state.width != scene_desc.texture.width || resolve_state.height != scene_desc.texture.height);
  if (size_changed) {
    DestroyOutputs(device);
    // write_usage: unordered_access for compute passes, render_target for draws.
    auto create_targets = [&](std::span<ComputeTarget> targets, reshade::api::format format, reshade::api::resource_usage write_usage) {
      const reshade::api::resource_desc target_desc(
          scene_desc.texture.width, scene_desc.texture.height, 1u, 1u, format, 1u,
          reshade::api::memory_heap::gpu_only,
          reshade::api::resource_usage::shader_resource | write_usage | reshade::api::resource_usage::copy_source | reshade::api::resource_usage::copy_dest);
      for (auto& item : targets) {
        reshade::api::resource_view* write_view = (write_usage == reshade::api::resource_usage::render_target ? &item.rtv : &item.uav);
        if (!device->create_resource(target_desc, nullptr, reshade::api::resource_usage::shader_resource, &item.resource)
            || !device->create_resource_view(item.resource, reshade::api::resource_usage::shader_resource, reshade::api::resource_view_desc(format), &item.srv)
            || !device->create_resource_view(item.resource, write_usage, reshade::api::resource_view_desc(format), write_view)) {
          return false;
        }
      }
      return true;
    };
    if (!create_targets(std::span(resolve_state.outputs).first(1u), scene_desc.texture.format, reshade::api::resource_usage::render_target)
        || !create_targets(std::span(resolve_state.outputs).subspan(2u, 1u), scene_desc.texture.format, reshade::api::resource_usage::render_target)
        || !create_targets(std::span(resolve_state.outputs).subspan(3u, 1u), reshade::api::format::r32_float, reshade::api::resource_usage::render_target)) {
      DestroyOutputs(device);
      TurnOffAntiAliasing("cannot create the output textures");
      return false;
    }
    // Half precision, as the scene's alpha is; the second channel counts the frames the average holds.
    if (!create_targets(resolve_state.depth_history, reshade::api::format::r16g16_float, reshade::api::resource_usage::unordered_access)) {
      DestroyOutputs(device);
      TurnOffAntiAliasing("cannot create the depth history textures");
      return false;
    }
#ifndef NDEBUG
    if (!create_targets(resolve_state.color_history, scene_desc.texture.format, reshade::api::resource_usage::unordered_access)) {
      DestroyOutputs(device);
      TurnOffAntiAliasing("cannot create the color history textures");
      return false;
    }
    // In the swap chain's encoding, copied over the finished frame at present.
    if (!create_targets(std::span(resolve_state.outputs).subspan(1u, 1u), reshade::api::format::r10g10b10a2_unorm, reshade::api::resource_usage::unordered_access)) {
      DestroyOutputs(device);
      TurnOffAntiAliasing("cannot create the debug view texture");
      return false;
    }
#endif
    resolve_state.width = scene_desc.texture.width;
    resolve_state.height = scene_desc.texture.height;
    history_valid = false;
  }

  using Matrix4d = std::array<double, 16>;
  auto multiply = [](const auto& a, const auto& b) {
    Matrix4d result = {};
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) {
        for (int k = 0; k < 4; ++k) {
          result[row * 4 + column] += static_cast<double>(a[row * 4 + k]) * static_cast<double>(b[k * 4 + column]);
        }
      }
    }
    return result;
  };
  // The shader rebuilds each pixel as a camera-relative point of the current view and maps it with
  // inverse(view) * previous view * previous projection (unjittered, in double): only the camera's relative motion
  // enters the float math, so distant surfaces keep precise motion.
  const Matrix4d previous_view_projection = multiply(previous_view.view_matrix.m, previous_view.projection_matrix.m);
  const std::array<float, 16> current_projection = current_view.projection_matrix.m;
  resolve_state.previous_view = current_view;

  // Gauss-Jordan inverse with partial pivoting.
  Matrix4d inverse_current = {};
  {
    Matrix4d work = {};
    std::ranges::copy(current_view.view_matrix.m, work.begin());
    for (int i = 0; i < 4; ++i) {
      inverse_current[i * 4 + i] = 1.0;
    }
    for (int column = 0; column < 4; ++column) {
      int pivot = column;
      for (int row = column + 1; row < 4; ++row) {
        if (std::abs(work[row * 4 + column]) > std::abs(work[pivot * 4 + column])) {
          pivot = row;
        }
      }
      // The engine inverts this view's view-projection itself: its view matrix is a rigid transform.
      assert(std::abs(work[pivot * 4 + column]) >= 1e-12);
      for (int k = 0; k < 4; ++k) {
        std::swap(work[column * 4 + k], work[pivot * 4 + k]);
        std::swap(inverse_current[column * 4 + k], inverse_current[pivot * 4 + k]);
      }
      const double scale = 1.0 / work[column * 4 + column];
      for (int k = 0; k < 4; ++k) {
        work[column * 4 + k] *= scale;
        inverse_current[column * 4 + k] *= scale;
      }
      for (int row = 0; row < 4; ++row) {
        if (row == column) continue;
        const double factor = work[row * 4 + column];
        for (int k = 0; k < 4; ++k) {
          work[row * 4 + k] -= factor * work[column * 4 + k];
          inverse_current[row * 4 + k] -= factor * inverse_current[column * 4 + k];
        }
      }
    }
  }
  const Matrix4d view_to_previous = multiply(inverse_current, previous_view_projection);
  // 1/P[0][0], 1/P[1][1], 1 - P[2][2], 1/P[3][2]: with device depth d, a pixel's view point is
  // (ndc.x / P[0][0], ndc.y / P[1][1], 1, (d - P[2][2]) / P[3][2]) up to scale.
  const std::array<float, 4> projection_terms = {
      1.f / current_projection[0], 1.f / current_projection[5], 1.f - current_projection[10], 1.f / current_projection[14]};

  UpscalingConstants constants = {
      .projection_terms = projection_terms,
      // The mask exists once a skinned draw was marked; it is cleared after every present.
      .character_mask_valid = (resolve_state.character_mask_srv != nullptr ? 1.f : 0.f),
      .jitter_pixels = current_view.jitter_pixels,
      .depth_history_valid = (history_valid ? 1.f : 0.f),
      .previous_jitter_pixels = previous_view.jitter_pixels,
      .jitter_phase_count = static_cast<float>(JITTER_PHASE_COUNT),
      .jitter_sampled = (latest_view.jittered ? 1.f : 0.f),
      .glass_depth_valid = (resolve_state.glass_depth_frame == resolve_state.player_render ? 1.f : 0.f),
  };
  for (int i = 0; i < 16; ++i) {
    constants.view_to_previous_clip[i] = static_cast<float>(view_to_previous[i]);
  }

  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  if (!StartHost(context, scene_desc.texture.width, scene_desc.texture.height)) return false;
  constants.fsr_masks = (host_link.upscaler == static_cast<float>(Upscaler::FSR) ? 1.f : 0.f);

  // The dispatches run inside an engine call: save the compute bindings they overwrite and put them back.
  ID3D11ComputeShader* saved_shader = nullptr;
  context->CSGetShader(&saved_shader, nullptr, nullptr);
  std::array<ID3D11ShaderResourceView*, UPSCALING_SHADER_RESOURCES> saved_srvs = {};
  context->CSGetShaderResources(0u, static_cast<UINT>(saved_srvs.size()), saved_srvs.data());
  std::array<ID3D11UnorderedAccessView*, UPSCALING_UNORDERED_ACCESSES> saved_uavs = {};
  context->CSGetUnorderedAccessViews(0u, static_cast<UINT>(saved_uavs.size()), saved_uavs.data());
  ID3D11Buffer* saved_constants_b0 = nullptr;
  context->CSGetConstantBuffers(0u, 1u, &saved_constants_b0);
  ID3D11Buffer* saved_constants_b13 = nullptr;
  context->CSGetConstantBuffers(13u, 1u, &saved_constants_b13);

  const ComputeTarget& particle_snapshot = resolve_state.outputs[0];
  const ComputeTarget& debug_output = resolve_state.outputs[1];
  const ComputeTarget& depth_history_input = resolve_state.depth_history[resolve_state.history_index ^ 1u];
  const ComputeTarget& depth_history_output = resolve_state.depth_history[resolve_state.history_index];
  const ComputeTarget& color_history_input = resolve_state.color_history[resolve_state.history_index ^ 1u];
  const ComputeTarget& color_history_output = resolve_state.color_history[resolve_state.history_index];
  auto native_view = [](IUnknown* view) { return reshade::api::resource_view{reinterpret_cast<std::uintptr_t>(view)}; };
  // Soft particles waiting for their replay read the scene they draw into: the composite also writes their copy.
  const bool writes_particle_snapshot = (particle_recorder.count != 0u);

  const bool resolved = RunUpscaler(
      current_view, history_valid,
      [&]() {
        // The engine still has the scene bound as a render target here, and D3D11 binds no input view of a bound output:
        // its targets are released for the dispatch and put back after.
        std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
        ID3D11DepthStencilView* saved_depth_view = nullptr;
        context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &saved_depth_view);
        context->OMSetRenderTargets(0u, nullptr, nullptr);
        const std::array<reshade::api::resource_view, UPSCALING_SHADER_RESOURCES> shader_resources = {
            scene_srv, native_view(resolve_state.character_mask_srv), native_view(resolve_state.character_motion_srv),
            native_view(resolve_state.character_depth_srv), depth_history_input.srv, color_history_input.srv,
            (resolve_state.effect_color_frame == resolve_state.player_render ? resolve_state.outputs[2].srv : reshade::api::resource_view{0u}),
            native_view(scene_depth_srv),
            (resolve_state.glass_depth_frame == resolve_state.player_render ? resolve_state.outputs[3].srv : reshade::api::resource_view{0u})};
        const std::array<reshade::api::resource_view, UPSCALING_UNORDERED_ACCESSES> unordered_accesses = {
            native_view(host_link.depth_uav), native_view(host_link.motion_vector_uav), native_view(host_link.bias_mask_uav),
            native_view(host_link.color_uav), debug_output.uav, depth_history_output.uav, color_history_output.uav,
            native_view(host_link.transparency_composition_uav)};
        cmd_list->bind_pipeline(reshade::api::pipeline_stage::all_compute, resolve_state.prepare_pipeline);
        cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 0u,
                                   {.count = UPSCALING_SHADER_RESOURCES, .type = reshade::api::descriptor_type::shader_resource_view, .descriptors = shader_resources.data()});
        cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 1u,
                                   {.count = UPSCALING_UNORDERED_ACCESSES, .type = reshade::api::descriptor_type::unordered_access_view, .descriptors = unordered_accesses.data()});
        cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 2u, 0u,
                                 sizeof(UpscalingConstants) / sizeof(std::uint32_t), &constants);
        cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 3u, 0u,
                                 sizeof(ShaderInjectData) / sizeof(std::uint32_t), shader_injection);
#ifndef NDEBUG
        {
          ID3D11ShaderResourceView* bound_scene = nullptr;
          context->CSGetShaderResources(0u, 1u, &bound_scene);
          ++resolve_state.draw_bracket.prepare_scene_slot[bound_scene == surface.srv ? 0u : (bound_scene == nullptr ? 1u : 2u)];
          if (bound_scene != nullptr) {
            bound_scene->Release();
          }
        }
#endif
        cmd_list->dispatch((resolve_state.width + 7u) / 8u, (resolve_state.height + 7u) / 8u, 1u);
        // The host reads and writes the shared textures: they must not stay bound here.
        const std::array<ID3D11ShaderResourceView*, UPSCALING_SHADER_RESOURCES> no_shader_resources = {};
        const std::array<ID3D11UnorderedAccessView*, UPSCALING_UNORDERED_ACCESSES> no_unordered_accesses = {};
        context->CSSetShaderResources(0u, static_cast<UINT>(no_shader_resources.size()), no_shader_resources.data());
        context->CSSetUnorderedAccessViews(0u, static_cast<UINT>(no_unordered_accesses.size()), no_unordered_accesses.data(), nullptr);
        context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
        if (saved_depth_view != nullptr) {
          saved_depth_view->Release();
        }
        for (IUnknown* saved : saved_render_targets) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
      },
      [&]() {
        // The engine's state is saved and put back. Binding the scene as a render target unbinds it wherever it is bound as
        // an input, so the render targets are put back before the shader inputs.
        std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
        ID3D11DepthStencilView* saved_depth_view = nullptr;
        context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &saved_depth_view);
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
        // The slots the composite binds; every other view of the scene is rebound after the draw.
        std::array<ID3D11ShaderResourceView*, 3> saved_pixel_resources = {};
        context->PSGetShaderResources(0u, static_cast<UINT>(saved_pixel_resources.size()), saved_pixel_resources.data());
        ID3D11Buffer* saved_pixel_constants_b0 = nullptr;
        context->PSGetConstantBuffers(0u, 1u, &saved_pixel_constants_b0);
        CollectViewsOf(context, surface.texture, &scene_input_views);

        const std::array<ID3D11RenderTargetView*, 2> composite_targets = {
            surface.rtv, (writes_particle_snapshot ? reinterpret_cast<ID3D11RenderTargetView*>(particle_snapshot.rtv.handle) : nullptr)};
        context->OMSetRenderTargets(static_cast<UINT>(composite_targets.size()), composite_targets.data(), nullptr);
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        context->RSSetState(nullptr);
        const D3D11_VIEWPORT viewport = {.Width = static_cast<float>(resolve_state.width), .Height = static_cast<float>(resolve_state.height), .MaxDepth = 1.f};
        context->RSSetViewports(1u, &viewport);
        context->IASetInputLayout(nullptr);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context->VSSetShader(resolve_state.composite_vertex_shader, nullptr, 0u);
        context->HSSetShader(nullptr, nullptr, 0u);
        context->DSSetShader(nullptr, nullptr, 0u);
        context->GSSetShader(nullptr, nullptr, 0u);
        context->PSSetShader(resolve_state.composite_pixel_shader, nullptr, 0u);
        const bool snapshot_takes_group_one_alpha = (writes_particle_snapshot && resolve_state.group_one_copy_render == resolve_state.player_render);
        const std::array<ID3D11ShaderResourceView*, 3> composite_resources = {
            host_link.output_srv, reinterpret_cast<ID3D11ShaderResourceView*>(depth_history_output.srv.handle),
            (snapshot_takes_group_one_alpha ? resolve_state.group_one_scene_srv : nullptr)};
        context->PSSetShaderResources(0u, static_cast<UINT>(composite_resources.size()), composite_resources.data());
        context->PSSetConstantBuffers(0u, 1u, &resolve_state.composite_snapshot_alpha[snapshot_takes_group_one_alpha ? 1u : 0u]);
        context->Draw(3u, 0u);

        context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
        context->PSSetShaderResources(0u, static_cast<UINT>(saved_pixel_resources.size()), saved_pixel_resources.data());
        context->PSSetConstantBuffers(0u, 1u, &saved_pixel_constants_b0);
        RebindViews(context, &scene_input_views);
        context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
        context->RSSetState(saved_rasterizer_state);
        context->RSSetViewports(saved_viewport_count, saved_viewports.data());
        context->IASetInputLayout(saved_input_layout);
        context->IASetPrimitiveTopology(saved_topology);
        context->VSSetShader(saved_vertex_shader, nullptr, 0u);
        context->HSSetShader(saved_hull_shader, nullptr, 0u);
        context->DSSetShader(saved_domain_shader, nullptr, 0u);
        context->GSSetShader(saved_geometry_shader, nullptr, 0u);
        context->PSSetShader(saved_pixel_shader, nullptr, 0u);
        for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_depth_view, saved_blend_state, saved_rasterizer_state, saved_input_layout, saved_vertex_shader,
                                                                saved_hull_shader, saved_domain_shader, saved_geometry_shader, saved_pixel_shader,
                                                                saved_pixel_constants_b0}) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
        for (IUnknown* saved : saved_render_targets) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
        for (IUnknown* saved : saved_pixel_resources) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
      });

  context->CSSetShader(saved_shader, nullptr, 0u);
  context->CSSetShaderResources(0u, static_cast<UINT>(saved_srvs.size()), saved_srvs.data());
  std::array<UINT, UPSCALING_UNORDERED_ACCESSES> keep_counters = {};
  keep_counters.fill(UINT_MAX);
  context->CSSetUnorderedAccessViews(0u, static_cast<UINT>(saved_uavs.size()), saved_uavs.data(), keep_counters.data());
  context->CSSetConstantBuffers(0u, 1u, &saved_constants_b0);
  context->CSSetConstantBuffers(13u, 1u, &saved_constants_b13);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_shader, saved_constants_b0, saved_constants_b13}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  for (IUnknown* saved : saved_uavs) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  for (IUnknown* saved : saved_srvs) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  // A failed exchange was logged where it failed; otherwise DLSS could not evaluate the frame and FSR takes over.
  if (!resolved) {
    if (!host_link.failed) {
      CountSkip(Skip::NO_UPSCALER_FRAME, 0u);
    }
    return false;
  }

  if (writes_particle_snapshot) {
    resolve_state.composite_output_frame = resolve_state.player_render;
  }
  resolve_state.history_index ^= 1u;
  resolve_state.last_resolve_frame = resolve_state.player_render;
  ++resolve_state.resolves;
  return true;
}

// Where a player render enters the upscaler. When a view holds a group-1, lighting-only-0 effect (x-ray and filter views),
// group 1's World MaterialEffects runner call replays the held-back draws without upscaling, so that those effects and
// depth priority group 2 draw into the jittered scene against group 1's jittered depth; the upscale follows at the entry
// of group 3's begin if group 3 begins, before it clears the depth. The group-6 call upscales any render without an
// attempt by then.
enum class UpscalePlace : std::uint8_t {
  GROUP_ONE_EFFECTS,
  GROUP_THREE_BEGIN,
  GROUP6
};

// At the entry of a post-process runner call or of group 3's begin in a player render (renderer: the scene renderer):
// upscales the scene color surface (not at group 1's effect call), replays the held-back draws into it, and has the engine
// copy it into its resolved texture, which the effects and post passes read, as the player Render does before its
// group-6 call; with nothing to replay, the copy follows only an upscale. One upscale attempt per render: an entry after
// it finds nothing held back.
static void OnUpscalerEntry(void* renderer, UpscalePlace place) {
  reshade::api::command_queue* queue = game_queue.load();
  // ReShade fires init_command_queue for the immediate context right after the device's init_device.
  assert(queue != nullptr);
  reshade::api::command_list* cmd_list = queue->get_immediate_command_list();
  const SceneColorSurface surface = ReadSceneColorSurface();
  auto copy_to_resolved_texture = [&]() {
    const std::array<std::int32_t, 4> rect = {0, 0, EngineField<std::int32_t>(renderer, RENDERER_FAMILY_SIZE_X_FIELD), EngineField<std::int32_t>(renderer, RENDERER_FAMILY_SIZE_Y_FIELD)};
    resolve_scene_color(reinterpret_cast<void*>(game_image + SCENE_TARGETS_OFFSET), &rect);
  };
  bool resolved = false;
#ifndef NDEBUG
  {
    auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
    std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> bound_targets = {};
    context->OMGetRenderTargets(static_cast<UINT>(bound_targets.size()), bound_targets.data(), nullptr);
    ++resolve_state.draw_bracket.entries_by_surface_bound[std::ranges::find(bound_targets, surface.rtv) != bound_targets.end() ? 0u : 1u];
    for (ID3D11RenderTargetView* target : bound_targets) {
      if (target != nullptr) {
        target->Release();
      }
    }
  }
#endif
  if (aa_enabled != 0.f) {
    resolve_state.runner_entries += (place == UpscalePlace::GROUP6 ? 1u : 0u);
    D3D11_TEXTURE2D_DESC scene_desc = {};
    surface.texture->GetDesc(&scene_desc);
    // With MSAA on, the upscaler would run without the moving objects' motion, on top of MSAA's cost.
    if (scene_desc.SampleDesc.Count != 1u) {
      TurnOffAntiAliasing("the scene is multisampled; turn MSAA off in the game's launcher to use anti-aliasing");
    } else if (place != UpscalePlace::GROUP_ONE_EFFECTS && resolve_state.last_attempt_frame != resolve_state.player_render) {
      resolved = Resolve(cmd_list, surface);
    }
  }
  // The twins end with the upscale attempt.
  if (!BindsBiasedSamplers()) {
    RestoreGameSamplers(reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native()));
  }
#ifndef NDEBUG
  resolve_state.draw_bracket.upscales_by_place[static_cast<std::size_t>(place)] += (resolved ? 1u : 0u);
  const bool group6_upscale_after_effect_entry =
      resolved && place == UpscalePlace::GROUP6 && resolve_state.group_three_upscale_render == resolve_state.player_render;
  resolve_state.draw_bracket.group6_upscales_after_effect_entry += (group6_upscale_after_effect_entry ? 1u : 0u);
#endif
  if (particle_recorder.count == 0u) {
    if (resolved) {
      copy_to_resolved_texture();
    }
    return;
  }

  // Replays the held-back particle draws into the scene, then restores the engine's state. Soft particles read the
  // upscaler's composite (same scene, whether or not a debug view was shown; group 1's alpha when it was copied at group 2's
  // begin, the accumulated alpha otherwise) in place of either scene texture. Without this frame's composite (before the
  // upscale at group 1's effect call, or after a failed upscale) they keep the resolved texture and read nothing in place
  // of the surface.
  ID3D11ShaderResourceView* composite_copy = nullptr;
  if (resolve_state.composite_output_frame == resolve_state.player_render) {
    composite_copy = reinterpret_cast<ID3D11ShaderResourceView*>(resolve_state.outputs[0].srv.handle);
  }
  const auto* resolved_texture_reference = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(reinterpret_cast<const void*>(game_image + SCENE_COLOR_TEXTURE_OFFSET), 0u));
  auto* resolved_texture = EngineField<ID3D11Resource*>(resolved_texture_reference, 0u);

  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  ID3D11InputLayout* saved_input_layout = nullptr;
  context->IAGetInputLayout(&saved_input_layout);
  D3D11_PRIMITIVE_TOPOLOGY saved_topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  context->IAGetPrimitiveTopology(&saved_topology);
  std::array<ID3D11Buffer*, RECORDED_VERTEX_BUFFER_SLOTS> saved_vertex_buffers = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> saved_strides = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> saved_offsets = {};
  context->IAGetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  ID3D11Buffer* saved_index_buffer = nullptr;
  DXGI_FORMAT saved_index_format = DXGI_FORMAT_UNKNOWN;
  UINT saved_index_offset = 0u;
  context->IAGetIndexBuffer(&saved_index_buffer, &saved_index_format, &saved_index_offset);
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
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> saved_vertex_constants = {};
  context->VSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_vertex_constants.data());
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> saved_pixel_constants = {};
  context->PSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_pixel_constants.data());
  std::array<ID3D11ShaderResourceView*, RECORDED_RESOURCE_SLOTS> saved_pixel_resources = {};
  context->PSGetShaderResources(0u, RECORDED_RESOURCE_SLOTS, saved_pixel_resources.data());
  std::array<ID3D11SamplerState*, RECORDED_SAMPLER_SLOTS> saved_pixel_samplers = {};
  context->PSGetSamplers(0u, RECORDED_SAMPLER_SLOTS, saved_pixel_samplers.data());
  ID3D11RasterizerState* saved_rasterizer_state = nullptr;
  context->RSGetState(&saved_rasterizer_state);
  std::array<D3D11_VIEWPORT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> saved_viewports = {};
  UINT saved_viewport_count = static_cast<UINT>(saved_viewports.size());
  context->RSGetViewports(&saved_viewport_count, saved_viewports.data());
  std::array<D3D11_RECT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> saved_scissors = {};
  UINT saved_scissor_count = static_cast<UINT>(saved_scissors.size());
  context->RSGetScissorRects(&saved_scissor_count, saved_scissors.data());
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* saved_depth_view = nullptr;
  context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &saved_depth_view);
  ID3D11BlendState* saved_blend_state = nullptr;
  std::array<float, 4> saved_blend_factor = {};
  UINT saved_sample_mask = 0u;
  context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
  ID3D11DepthStencilState* saved_depth_state = nullptr;
  UINT saved_stencil_ref = 0u;
  context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);

  CollectViewsOf(context, surface.texture, &scene_input_views);
  // While BindsBiasedSamplers() holds (before the upscale, LOD bias on), the replayed draws get the twins of their
  // recorded game samplers at the slots that held twins when recorded.
  const bool binds_biased_samplers = BindsBiasedSamplers();
  const bool group_one_copied = (resolve_state.group_one_copy_render == resolve_state.player_render);
  ID3D11Texture2D* scene_depth_texture = ReadSceneDepthTexture().texture;

  // The recorded draws ran without tessellation.
  context->HSSetShader(nullptr, nullptr, 0u);
  context->DSSetShader(nullptr, nullptr, 0u);
  for (std::size_t i = 0u; i < particle_recorder.count; ++i) {
    RecordedDraw& draw = particle_recorder.draws[i];
    // An engine lock that wrote one of its buffers since the draw leaves it without the bytes it drew.
    bool written_since = false;
    for (std::size_t buffer_slot = 0u; buffer_slot < draw.buffer_versions.size(); ++buffer_slot) {
      if (!draw.buffer_versions[buffer_slot].has_value()) continue;
      ID3D11Buffer* const buffer = (buffer_slot < RECORDED_VERTEX_BUFFER_SLOTS ? draw.vertex_buffers[buffer_slot] : draw.index_buffer);
      std::uint64_t version = 0u;
      engine_written.if_contains(reinterpret_cast<std::uintptr_t>(buffer), [&](const auto& entry) {
        const auto& [key, record] = entry;
        version = record.version;
      });
      written_since = written_since || version != *draw.buffer_versions[buffer_slot];
    }
    if (written_since) {
      CountSkip(Skip::PARTICLE_WRITTEN_BEFORE_REPLAY, draw.pixel_shader_hash);
      continue;
    }
    // The CPU's values, in the slot's own buffers since the draw.
    std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, RECORDED_CONSTANT_STAGES> stage_constants = {};
    for (std::size_t stage = 0u; stage < RECORDED_CONSTANT_STAGES; ++stage) {
      for (std::size_t slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
        if (draw.constant_slots[stage].test(slot)) {
          stage_constants[stage][slot] = draw.constant_uploads[stage][slot];
        }
      }
    }
    std::array<ID3D11Buffer*, RECORDED_VERTEX_BUFFER_SLOTS> vertex_buffers = draw.vertex_buffers;
    std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> offsets = draw.offsets;
    DrawArguments arguments = draw.arguments;
    if (draw.draws_cpu_vertices) {
      // The CPU's vertices start the upload at byte 0, in place of the ring buffer and its offset at slot 0.
      vertex_buffers[0] = draw.cpu_vertex_upload;
      offsets[0] = 0u;
      arguments.first = 0u;
    }
    // A draw that tested against the engine's depth texture tests against group 1's copy of it.
    ID3D11DepthStencilView* depth_view = draw.depth_view;
    if (group_one_copied && depth_view != nullptr) {
      ID3D11Resource* depth_resource = nullptr;
      depth_view->GetResource(&depth_resource);
      depth_resource->Release();
      if (depth_resource == static_cast<ID3D11Resource*>(scene_depth_texture)) {
        D3D11_DEPTH_STENCIL_VIEW_DESC view_desc = {};
        depth_view->GetDesc(&view_desc);
        ID3D11DepthStencilView*& copy_view = resolve_state.group_one_depth_views[view_desc.Flags & 0x3u];
        if (copy_view == nullptr) {
          ID3D11Device* device = nullptr;
          depth_view->GetDevice(&device);
          const HRESULT result = device->CreateDepthStencilView(resolve_state.group_one_depth, &view_desc, &copy_view);
          device->Release();
          if (FAILED(result)) {
            WarnOnce("cannot create a depth view of depth priority group 1's depth copy; the replay tests against the engine's depth texture", result);
          }
        }
        if (copy_view != nullptr) {
#ifndef NDEBUG
          D3D11_DEPTH_STENCIL_VIEW_DESC copy_desc = {};
          copy_view->GetDesc(&copy_desc);
          assert(copy_desc.Format == view_desc.Format && copy_desc.ViewDimension == view_desc.ViewDimension);
#endif
          depth_view = copy_view;
        }
      }
    }
#ifndef NDEBUG
    if (group_one_copied) {
      ++resolve_state.draw_bracket.replayed_depth_views[(draw.depth_view == nullptr ? 2u : (depth_view != draw.depth_view ? 0u : 1u))];
    }
#endif
    std::array<ID3D11ShaderResourceView*, RECORDED_RESOURCE_SLOTS> pixel_resources = draw.pixel_resources;
    for (ID3D11ShaderResourceView*& view : pixel_resources) {
      if (view == nullptr) continue;
      ID3D11Resource* resource = nullptr;
      view->GetResource(&resource);
      resource->Release();
      if (resource == static_cast<ID3D11Resource*>(surface.texture) || (resource == resolved_texture && composite_copy != nullptr)) {
        view = composite_copy;
      }
    }
    // Render target first: binding the scene as a target unbinds it from the pixel shader inputs.
    context->OMSetRenderTargets(1u, &surface.rtv, depth_view);
    context->OMSetBlendState(draw.blend_state, draw.blend_factor.data(), draw.sample_mask);
    context->OMSetDepthStencilState(draw.depth_state, draw.stencil_ref);
    context->IASetInputLayout(draw.input_layout);
    context->IASetPrimitiveTopology(draw.topology);
    context->IASetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, vertex_buffers.data(), draw.strides.data(), offsets.data());
    context->IASetIndexBuffer(draw.index_buffer, draw.index_format, draw.index_offset);
    context->VSSetShader(draw.vertex_shader, nullptr, 0u);
    context->GSSetShader(draw.geometry_shader, nullptr, 0u);
    context->PSSetShader(draw.pixel_shader, nullptr, 0u);
    context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, stage_constants[0].data());
    context->PSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, stage_constants[1].data());
    context->PSSetShaderResources(0u, RECORDED_RESOURCE_SLOTS, pixel_resources.data());
    if (binds_biased_samplers && draw.twinned_sampler_slots != 0u) {
      std::array<ID3D11SamplerState*, RECORDED_SAMPLER_SLOTS> pixel_samplers = draw.pixel_samplers;
      // Referenced while bound: the map can drop a twin once the lock is released.
      {
        const std::shared_lock lock(biased_samplers.mutex);
        for (std::size_t slot = 0u; slot < pixel_samplers.size(); ++slot) {
          ID3D11SamplerState*& sampler = pixel_samplers[slot];
          if (sampler == nullptr) continue;
          if ((draw.twinned_sampler_slots & (1u << slot)) != 0u) {
            if (auto twin = biased_samplers.twins.find(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sampler))); twin != biased_samplers.twins.end()) {
              const auto& [game_sampler, twin_sampler] = *twin;
              sampler = twin_sampler;
            }
          }
          sampler->AddRef();
        }
      }
      context->PSSetSamplers(0u, RECORDED_SAMPLER_SLOTS, pixel_samplers.data());
      for (ID3D11SamplerState* sampler : pixel_samplers) {
        if (sampler != nullptr) {
          sampler->Release();
        }
      }
    } else {
      context->PSSetSamplers(0u, RECORDED_SAMPLER_SLOTS, draw.pixel_samplers.data());
    }
    context->RSSetState(draw.rasterizer_state);
    D3D11_VIEWPORT viewport = draw.viewport;
    if (draw.world_space && resolve_state.last_resolve_frame == resolve_state.player_render) {
      // The jittered projection moved the scene right and down by jitter_pixels.
      viewport.TopLeftX -= resolve_state.previous_view.jitter_pixels[0];
      viewport.TopLeftY -= resolve_state.previous_view.jitter_pixels[1];
    }
    context->RSSetViewports(1u, &viewport);
    context->RSSetScissorRects(1u, &draw.scissor);
    IssueDraw(context, arguments);
#ifndef NDEBUG
    ++resolve_state.draw_bracket.replayed_draws_by_place[static_cast<std::size_t>(place)];
#endif
  }
  ClearRecordedDraws(false);

  // Render targets first again, so the restored pixel shader inputs (the scene) stay bound.
  context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
  context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
  context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
  context->IASetInputLayout(saved_input_layout);
  context->IASetPrimitiveTopology(saved_topology);
  context->IASetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  context->IASetIndexBuffer(saved_index_buffer, saved_index_format, saved_index_offset);
  context->VSSetShader(saved_vertex_shader, nullptr, 0u);
  context->HSSetShader(saved_hull_shader, nullptr, 0u);
  context->DSSetShader(saved_domain_shader, nullptr, 0u);
  context->GSSetShader(saved_geometry_shader, nullptr, 0u);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_vertex_constants.data());
  context->PSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_pixel_constants.data());
  context->PSSetShaderResources(0u, RECORDED_RESOURCE_SLOTS, saved_pixel_resources.data());
  RebindViews(context, &scene_input_views);
  context->PSSetSamplers(0u, RECORDED_SAMPLER_SLOTS, saved_pixel_samplers.data());
  context->RSSetState(saved_rasterizer_state);
  context->RSSetViewports(saved_viewport_count, saved_viewports.data());
  context->RSSetScissorRects(saved_scissor_count, saved_scissors.data());

  auto release = [](IUnknown* object) {
    if (object != nullptr) {
      object->Release();
    }
  };
  release(saved_input_layout);
  for (IUnknown* object : saved_vertex_buffers) {
    release(object);
  }
  release(saved_index_buffer);
  release(saved_vertex_shader);
  release(saved_hull_shader);
  release(saved_domain_shader);
  release(saved_geometry_shader);
  release(saved_pixel_shader);
  for (IUnknown* object : saved_vertex_constants) {
    release(object);
  }
  for (IUnknown* object : saved_pixel_constants) {
    release(object);
  }
  for (IUnknown* object : saved_pixel_resources) {
    release(object);
  }
  for (IUnknown* object : saved_pixel_samplers) {
    release(object);
  }
  release(saved_rasterizer_state);
  for (IUnknown* object : saved_render_targets) {
    release(object);
  }
  release(saved_depth_view);
  release(saved_blend_state);
  release(saved_depth_state);
  copy_to_resolved_texture();
}

// A destroyed constant buffer's uploads, a destroyed vertex buffer's replay copy and the records listed under a destroyed
// index buffer go with it: a new buffer at its address starts without values or a last frame. Render thread only.
static void ForgetDestroyedBuffers() {
  if (!destroyed_buffers.pending.load(std::memory_order_acquire)) return;
  const std::unique_lock lock(destroyed_buffers.mutex);
  for (const std::uint64_t handle : destroyed_buffers.handles) {
    resolve_state.uploaded_constants.erase(handle);
    EraseListedRecords(KeyedObject::INDEX_BUFFER, handle, UINT64_MAX);
    if (const auto replayed = resolve_state.replayed_streams.find(handle); replayed != resolve_state.replayed_streams.end()) {
      auto& [replayed_handle, replayed_stream] = *replayed;
      if (replayed_stream.copy != nullptr) {
        replayed_stream.copy->Release();
      }
      resolve_state.replayed_streams.erase(replayed);
    }
  }
  destroyed_buffers.handles.clear();
  destroyed_buffers.pending.store(false, std::memory_order_relaxed);
}

}  // namespace batmanac::upscaling
