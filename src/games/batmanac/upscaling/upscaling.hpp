/*
 * Copyright (C) 2026 RenoDX contributors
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
#include <bitset>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../../../utils/detour.hpp"
#include "../../../utils/hash.hpp"
#include "../../../utils/settings.hpp"
#include "../../../utils/state.hpp"
#include "../shared.h"
#include "./host_link.hpp"
#include "./upscaling_motion.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_state.hpp"

// Temporal anti-aliasing (NVIDIA DLAA or AMD FSR at native resolution) for a game without it. The player view's projection matrix is jittered where
// ULocalPlayer::CalcSceneView hands it to the FSceneView constructor: every matrix the renderer derives from it
// (view-projection, its inverse, screen to shadow) stays consistent. Before the first post pass, which reads the scene
// with 1 - device depth in alpha, compute passes write DLSS's inputs, the 64-bit host runs the upscaler and its output replaces
// the scene.
namespace batmanac::upscaling {

static void* scene_view_trampoline = nullptr;
// The game's device: the first one created while none is tracked. Other devices leave the upscaler alone.
static std::atomic<reshade::api::device*> game_device = nullptr;

static void __cdecl OnCalcSceneView(const Matrix4* view_matrix, Matrix4* projection_matrix) {
  const std::unique_lock lock(view_queue.mutex);
  // Present sets the render size and device teardown clears it: no views queue in between.
  if (view_queue.render_width == 0.f || view_queue.render_height == 0.f) return;
  ViewMatrices& view = view_queue.pending_views.emplace_back(ViewMatrices{.view_matrix = *view_matrix, .projection_matrix = *projection_matrix});
  while (view_queue.pending_views.size() > 4u) {
    view_queue.pending_views.pop_front();
  }

  if (!aa_resolving.load()) return;

  auto halton = [](std::uint32_t index, std::uint32_t base) {
    float fraction = 1.f;
    float result = 0.f;
    while (index > 0u) {
      fraction /= static_cast<float>(base);
      result += fraction * static_cast<float>(index % base);
      index /= base;
    }
    return result;
  };
  // DLSS's guideline: 8 Halton phases times (output / render size)^2, and the jitter here is at native resolution.
  constexpr std::uint32_t PHASE_COUNT = 8u;
  const std::uint32_t sample = (view_queue.jitter_index++ % PHASE_COUNT) + 1u;
  const float jitter_x_pixels = halton(sample, 2u) - 0.5f;
  const float jitter_y_pixels = halton(sample, 3u) - 0.5f;
  view.jitter_pixels = {jitter_x_pixels, jitter_y_pixels};
  // M[2][3] is 1, so clip w is view depth: adding to M[2][0..1] shifts the image by a constant NDC offset.
  // NDC y points up, pixel rows go down.
  projection_matrix->m[8] += 2.f * jitter_x_pixels / view_queue.render_width;
  projection_matrix->m[9] -= 2.f * jitter_y_pixels / view_queue.render_height;
}

// Patched over CalcSceneView's `push 8; push 0x710` before `appMalloc(sizeof(FSceneView))`. There, esp points
// at the function's locals: ViewMatrix at +0x114 and ProjectionMatrix at +0x194. pushad and pushfd add 36 bytes.
__declspec(naked) static void SceneViewAllocationStub() {
  __asm {
    pushad
    pushfd
    lea eax, [esp + 36 + 0x194]
    push eax
    lea eax, [esp + 40 + 0x114]
    push eax
    call OnCalcSceneView
    add esp, 8
    popfd
    popad
    jmp scene_view_trampoline
  }
}

static void DestroyOutputs(reshade::api::device* device) {
  for (auto* targets : {&resolve_state.outputs, &resolve_state.depth_history, &resolve_state.color_history}) {
    for (auto& item : *targets) {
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
  resolve_state.width = 0u;
  resolve_state.height = 0u;
}

constexpr UINT UPSCALING_SHADER_RESOURCES = 6u;
constexpr UINT UPSCALING_UNORDERED_ACCESSES = 7u;

// The render target view of the first post pass's input (post_input: the texture it reads in slot 0), created when the
// game hands another texture. Null when it cannot be created.
[[nodiscard]] static ID3D11RenderTargetView* PostInputRenderTarget(ID3D11DeviceContext* context, ID3D11Resource* post_input) {
  if (post_input == resolve_state.post_input) return resolve_state.post_input_rtv;
  if (resolve_state.post_input_rtv != nullptr) {
    resolve_state.post_input_rtv->Release();
    resolve_state.post_input_rtv = nullptr;
  }
  resolve_state.post_input = nullptr;
  ID3D11Device* device = nullptr;
  context->GetDevice(&device);
  const HRESULT result = device->CreateRenderTargetView(post_input, nullptr, &resolve_state.post_input_rtv);
  device->Release();
  if (FAILED(result)) {
    WarnOnce("cannot create a render target view of the first post pass's input", result);
    return nullptr;
  }
  resolve_state.post_input = post_input;
  return resolve_state.post_input_rtv;
}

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

// Fixed storage, collected inside the game's draw where an allocation failure must not throw.
struct BoundShaderResources {
  std::array<BoundShaderResource, SHADER_RESOURCE_STAGES.size() * D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> views = {};
  std::size_t count = 0u;
};
// Render thread only, kept off the draw callbacks' stack. The composite collects and rebinds within Resolve, before the
// particle replay later in the same draw.
static BoundShaderResources post_input_views;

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

// scene_srv: the first post pass's view of the scene.
static bool Resolve(reshade::api::command_list* cmd_list, reshade::api::resource scene, reshade::api::resource_view scene_srv) {
  auto* device = cmd_list->get_device();
  const reshade::api::resource_desc scene_desc = device->get_resource_desc(scene);
  if (scene_desc.texture.samples != 1u || scene_desc.texture.format != reshade::api::format::r16g16b16a16_float) {
    ++resolve_state.scene_skips;
    return false;
  }
  // Drawn once the scene is accepted: a skipped scene can be followed by the real one, with more draws in front.
  DrawBatchedMotion(reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native()));

  ViewMatrices current_view;
  std::array<std::array<float, 2>, VIEW_CANDIDATES> candidate_jitter = {};
  std::uint32_t candidate_count = 0u;
  std::uint32_t used_position = 0u;
  resolve_state.last_attempt_frame = resolve_state.frame_index;
  {
    const std::unique_lock lock(view_queue.mutex);
    resolve_state.max_queue_size = std::max(resolve_state.max_queue_size, view_queue.pending_views.size());
    if (view_queue.pending_views.empty()) {
      // The game drew a frame without building a new view: the camera has not moved. Before its first view there is none.
      if (!resolve_state.view_received) return CountSkip(Skip::NO_VIEW_YET, 0u);
      ++resolve_state.empty_queue_reuses;
      current_view = resolve_state.previous_view;
    } else {
      candidate_count = std::min<std::uint32_t>(static_cast<std::uint32_t>(view_queue.pending_views.size()), VIEW_CANDIDATES);
      for (std::uint32_t i = 0u; i < candidate_count; ++i) {
        candidate_jitter[i] = view_queue.pending_views[i].jitter_pixels;
      }
      used_position = std::min(view_pairing.position, candidate_count - 1u);
      current_view = view_queue.pending_views[used_position];
      resolve_state.view_received = true;
      view_queue.pending_views.pop_front();
    }
  }
  // Static meshes were placed with the camera taken at their draws: under another view this frame their records would
  // compare wrong positions, so they are dropped.
  if (resolve_state.static_camera_frame == resolve_state.frame_index && CameraPosition(current_view) != resolve_state.static_camera) {
    resolve_state.static_objects.clear();
  }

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
  }

  bool history_valid = resolve_state.last_resolve_frame + 1u == resolve_state.frame_index;
#ifndef NDEBUG
  // The upscaler's history built from motion without the camera's does not hold for the full motion, nor the other way.
  if (const bool upscaler_gets_tracked_motion = (shader_injection->custom_dlaa_debug_view == CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION);
      upscaler_gets_tracked_motion != resolve_state.upscaler_got_tracked_motion) {
    resolve_state.upscaler_got_tracked_motion = upscaler_gets_tracked_motion;
    history_valid = false;
  }
#endif
  if (resolve_state.width != scene_desc.texture.width || resolve_state.height != scene_desc.texture.height) {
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
    if (!create_targets(std::span(resolve_state.outputs).first(1u), scene_desc.texture.format, reshade::api::resource_usage::render_target)) {
      DestroyOutputs(device);
      TurnOffAntiAliasing("cannot create the output textures");
      return false;
    }
    // Half precision, as the scene's alpha is.
    if (!create_targets(resolve_state.depth_history, reshade::api::format::r16_float, reshade::api::resource_usage::unordered_access)) {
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
    if (!create_targets(std::span(resolve_state.outputs).last(1u), reshade::api::format::r10g10b10a2_unorm, reshade::api::resource_usage::unordered_access)) {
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
  const Matrix4d previous_view_projection = multiply(resolve_state.previous_view.view_matrix.m, resolve_state.previous_view.projection_matrix.m);
  const std::array<float, 16> current_projection = current_view.projection_matrix.m;
  const std::array<float, 2> previous_jitter_pixels = resolve_state.previous_view.jitter_pixels;
  resolve_state.previous_view = current_view;

  // Gauss-Jordan inverse with partial pivoting.
  Matrix4d inverse_current = {};
  {
    Matrix4d work = {};
    for (int i = 0; i < 16; ++i) work[i] = static_cast<double>(current_view.view_matrix.m[i]);
    for (int i = 0; i < 4; ++i) inverse_current[i * 4 + i] = 1.0;
    for (int column = 0; column < 4; ++column) {
      int pivot = column;
      for (int row = column + 1; row < 4; ++row) {
        if (std::abs(work[row * 4 + column]) > std::abs(work[pivot * 4 + column])) {
          pivot = row;
        }
      }
      if (std::abs(work[pivot * 4 + column]) < 1e-12) {
        // The game's view matrix is a rigid transform: a singular one breaks the reprojection.
        WarnOnce("the view matrix cannot be inverted; that frame stays as the game drew it", E_UNEXPECTED);
        return false;
      }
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
  // 1/P[0][0], 1/P[1][1], 1 - P[2][2], 1/P[3][2]: with the scene alpha (1 - device depth), a pixel's view point is
  // (ndc.x / P[0][0], ndc.y / P[1][1], 1, (1 - P[2][2] - alpha) / P[3][2]) up to scale.
  const std::array<float, 4> projection_terms = {
      1.f / current_projection[0], 1.f / current_projection[5], 1.f - current_projection[10], 1.f / current_projection[14]};
  // Screen-center motion at a mid-range depth (scene alpha 0.01): a camera cut moves it by a large part of the screen, or
  // behind the previous camera.
  const std::array<double, 4> center_point = {0.0, 0.0, 1.0, (static_cast<double>(projection_terms[2]) - 0.01) * projection_terms[3]};
  std::array<double, 4> previous_center_clip = {};
  for (int column = 0; column < 4; ++column) {
    for (int k = 0; k < 4; ++k) previous_center_clip[column] += center_point[k] * view_to_previous[k * 4 + column];
  }
  const double center_motion_x = previous_center_clip[0] / previous_center_clip[3] * 0.5 * resolve_state.width;
  const double center_motion_y = previous_center_clip[1] / previous_center_clip[3] * 0.5 * resolve_state.height;
  const double center_motion_pixels = std::sqrt(center_motion_x * center_motion_x + center_motion_y * center_motion_y);
  if (!(previous_center_clip[3] > 0.0) || !(center_motion_pixels < 0.25 * resolve_state.width)) {
    history_valid = false;
  }

  UpscalingConstants constants = {
      .projection_terms = projection_terms,
      // The mask exists once a skinned draw was marked; it is cleared after every present.
      .character_mask_valid = (resolve_state.character_mask_srv != nullptr ? 1.f : 0.f),
      .jitter_pixels = current_view.jitter_pixels,
      .depth_history_valid = (history_valid ? 1.f : 0.f),
      .previous_jitter_pixels = previous_jitter_pixels,
  };
  for (int i = 0; i < 16; ++i) {
    constants.view_to_previous_clip[i] = static_cast<float>(view_to_previous[i]);
  }

  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  ID3D11RenderTargetView* post_input_rtv = PostInputRenderTarget(context, reinterpret_cast<ID3D11Resource*>(scene.handle));
  if (post_input_rtv == nullptr) {
    TurnOffAntiAliasing("cannot draw into the first post pass's input");
    return false;
  }
  if (!StartHost(context, scene_desc.texture.width, scene_desc.texture.height)) return false;

  // The dispatches run inside the game's draw: save the compute bindings they overwrite and put them back.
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

  if (const std::uint32_t check_slot = static_cast<std::uint32_t>(resolve_state.frame_index % ViewPairing::SLOTS);
      view_pairing.copied_frame[check_slot] == resolve_state.frame_index) {
    view_pairing.candidate_jitter[check_slot] = candidate_jitter;
    view_pairing.candidate_count[check_slot] = candidate_count;
    view_pairing.used_position[check_slot] = used_position;
    view_pairing.resolved[check_slot] = true;
  }
  const bool resolved = RunUpscaler(
      current_view, history_valid,
      [&]() {
        const std::array<reshade::api::resource_view, UPSCALING_SHADER_RESOURCES> shader_resources = {
            scene_srv, native_view(resolve_state.character_mask_srv), native_view(resolve_state.character_motion_srv),
            native_view(resolve_state.character_depth_srv), depth_history_input.srv, color_history_input.srv};
        const std::array<reshade::api::resource_view, UPSCALING_UNORDERED_ACCESSES> unordered_accesses = {
            native_view(host_link.depth_uav), native_view(host_link.motion_vector_uav), native_view(host_link.bias_mask_uav),
            native_view(host_link.color_uav), debug_output.uav, depth_history_output.uav, color_history_output.uav};
        cmd_list->bind_pipeline(reshade::api::pipeline_stage::all_compute, resolve_state.prepare_pipeline);
        cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 0u,
                                   {.count = UPSCALING_SHADER_RESOURCES, .type = reshade::api::descriptor_type::shader_resource_view, .descriptors = shader_resources.data()});
        cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 1u,
                                   {.count = UPSCALING_UNORDERED_ACCESSES, .type = reshade::api::descriptor_type::unordered_access_view, .descriptors = unordered_accesses.data()});
        cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 2u, 0u,
                                 sizeof(UpscalingConstants) / sizeof(std::uint32_t), &constants);
        cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 3u, 0u,
                                 sizeof(ShaderInjectData) / sizeof(std::uint32_t), shader_injection);
        cmd_list->dispatch((resolve_state.width + 7u) / 8u, (resolve_state.height + 7u) / 8u, 1u);
        // The host reads and writes the shared textures: they must not stay bound here.
        const std::array<ID3D11ShaderResourceView*, UPSCALING_SHADER_RESOURCES> no_shader_resources = {};
        const std::array<ID3D11UnorderedAccessView*, UPSCALING_UNORDERED_ACCESSES> no_unordered_accesses = {};
        context->CSSetShaderResources(0u, static_cast<UINT>(no_shader_resources.size()), no_shader_resources.data());
        context->CSSetUnorderedAccessViews(0u, static_cast<UINT>(no_unordered_accesses.size()), no_unordered_accesses.data(), nullptr);
      },
      [&]() {
        // Drawn inside the first post pass's draw: its state is saved and put back. Binding its input as a render target
        // unbinds that input wherever it is bound, so the render targets are put back before the shader inputs.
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
        std::array<ID3D11ShaderResourceView*, 2> saved_pixel_resources = {};
        context->PSGetShaderResources(0u, static_cast<UINT>(saved_pixel_resources.size()), saved_pixel_resources.data());
        CollectViewsOf(context, reinterpret_cast<ID3D11Resource*>(scene.handle), &post_input_views);

        const std::array<ID3D11RenderTargetView*, 2> composite_targets = {
            post_input_rtv, (writes_particle_snapshot ? reinterpret_cast<ID3D11RenderTargetView*>(particle_snapshot.rtv.handle) : nullptr)};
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
        const std::array<ID3D11ShaderResourceView*, 2> composite_resources = {
            host_link.output_srv, reinterpret_cast<ID3D11ShaderResourceView*>(depth_history_output.srv.handle)};
        context->PSSetShaderResources(0u, static_cast<UINT>(composite_resources.size()), composite_resources.data());
        context->Draw(3u, 0u);

        context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
        context->PSSetShaderResources(0u, static_cast<UINT>(saved_pixel_resources.size()), saved_pixel_resources.data());
        RebindViews(context, &post_input_views);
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
                                                                saved_hull_shader, saved_domain_shader, saved_geometry_shader, saved_pixel_shader}) {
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
    resolve_state.composite_output_frame = resolve_state.frame_index;
  }
  resolve_state.history_index ^= 1u;
  resolve_state.last_resolve_frame = resolve_state.frame_index;
  ++resolve_state.resolves;
  return true;
}

[[nodiscard]] static bool OnDrawCall(reshade::api::command_list* cmd_list) {
  if (aa_enabled == 0.f && particle_recorder.count == 0u) return false;
  const std::uint32_t pixel_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader);
  if (pixel_shader == PAUSE_FILTER_PS) {
    resolve_state.last_pause_filter_frame = resolve_state.frame_index;
    return false;
  }
  if (renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::vertex_shader) == SCENE_FOG_VS) {
    resolve_state.last_fog_frame = resolve_state.frame_index;
    if (aa_enabled != 0.f) {
      // With MSAA on, the scene the fog draws into and the main depth are multisampled, and the first post pass reads the
      // game's resolved copy: the upscaler would run there without the moving objects' motion, on top of MSAA's cost.
      ID3D11RenderTargetView* scene_target = nullptr;
      reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native())->OMGetRenderTargets(1u, &scene_target, nullptr);
      if (scene_target != nullptr) {
        ID3D11Resource* scene = nullptr;
        scene_target->GetResource(&scene);
        scene_target->Release();
        const reshade::api::resource_desc scene_desc = cmd_list->get_device()->get_resource_desc({reinterpret_cast<std::uintptr_t>(scene)});
        scene->Release();
        if (scene_desc.texture.samples != 1u && static_cast<float>(scene_desc.texture.width) == view_queue.render_width
            && static_cast<float>(scene_desc.texture.height) == view_queue.render_height) {
          TurnOffAntiAliasing("the scene is multisampled; turn MSAA off in the game's launcher to use anti-aliasing");
        }
      }
    }
    return false;
  }
  if (pixel_shader != SCENE_DEPTH_TO_VIEW_DISTANCE_PS) return false;
  if (aa_enabled != 0.f) {
    ++resolve_state.pass_draws;
    if (resolve_state.last_attempt_frame != resolve_state.frame_index) {
      if (const reshade::api::resource_view scene_srv = renodx::utils::state::GetBoundResourceView(
              cmd_list, reshade::api::shader_stage::pixel, reshade::api::descriptor_type::shader_resource_view, 0u);
          scene_srv.handle != 0u) {
        Resolve(cmd_list, cmd_list->get_device()->get_resource_from_view(scene_srv), scene_srv);
      } else {
        // The scene-depth pass reads the scene in slot 0.
        WarnOnce("the scene-depth pass has no scene view; that frame stays as the game drew it", E_UNEXPECTED);
      }
    }
  }
  if (particle_recorder.count == 0u) return false;

  // Replays the held-back particle draws into this pass's input, then restores the draw's state. Soft particles read
  // The upscaler's composite (same scene, alpha kept, whether or not a debug view was shown) in place of the texture they now
  // draw into; without this frame's composite they read nothing.
  ID3D11ShaderResourceView* post_input_snapshot = nullptr;
  if (resolve_state.composite_output_frame == resolve_state.frame_index) {
    post_input_snapshot = reinterpret_cast<ID3D11ShaderResourceView*>(resolve_state.outputs[0].srv.handle);
  }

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

  ID3D11Resource* post_input = nullptr;
  if (saved_pixel_resources[0] != nullptr) {
    saved_pixel_resources[0]->GetResource(&post_input);
    post_input->Release();
  }
  ID3D11RenderTargetView* post_input_rtv = nullptr;
  if (post_input != nullptr) {
    post_input_rtv = PostInputRenderTarget(context, post_input);
    if (post_input_rtv == nullptr) {
      reshade::log::message(reshade::log::level::error, "batmanac upscaling: cannot draw into the post pass input; particles are drawn normally from the next frame");
      particle_replay = false;
    }
  }
  const bool replays = (post_input_rtv != nullptr);
  if (replays) {
    CollectViewsOf(context, post_input, &post_input_views);
  }

  for (std::size_t i = 0u; i < particle_recorder.count && replays; ++i) {
    RecordedDraw& draw = particle_recorder.draws[i];
    std::array<ID3D11ShaderResourceView*, RECORDED_RESOURCE_SLOTS> pixel_resources = draw.pixel_resources;
    for (ID3D11ShaderResourceView*& view : pixel_resources) {
      if (view == nullptr) continue;
      ID3D11Resource* resource = nullptr;
      view->GetResource(&resource);
      resource->Release();
      if (resource == post_input) {
        view = post_input_snapshot;
      }
    }
    // Render target first: binding the post pass input as a target unbinds it from the pixel shader inputs.
    context->OMSetRenderTargets(1u, &post_input_rtv, draw.depth_view);
    context->OMSetBlendState(draw.blend_state, draw.blend_factor.data(), draw.sample_mask);
    context->OMSetDepthStencilState(draw.depth_state, draw.stencil_ref);
    context->IASetInputLayout(draw.input_layout);
    context->IASetPrimitiveTopology(draw.topology);
    context->IASetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, draw.vertex_buffers.data(), draw.strides.data(), draw.offsets.data());
    context->IASetIndexBuffer(draw.index_buffer, draw.index_format, draw.index_offset);
    context->VSSetShader(draw.vertex_shader, nullptr, 0u);
    context->GSSetShader(draw.geometry_shader, nullptr, 0u);
    context->PSSetShader(draw.pixel_shader, nullptr, 0u);
    context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, draw.vertex_constants.data());
    context->PSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, draw.pixel_constants.data());
    context->PSSetShaderResources(0u, RECORDED_RESOURCE_SLOTS, pixel_resources.data());
    context->PSSetSamplers(0u, RECORDED_SAMPLER_SLOTS, draw.pixel_samplers.data());
    context->RSSetState(draw.rasterizer_state);
    D3D11_VIEWPORT viewport = draw.viewport;
    if (draw.world_space && resolve_state.last_resolve_frame == resolve_state.frame_index) {
      // The jittered projection moved the scene right and down by jitter_pixels.
      viewport.TopLeftX -= resolve_state.previous_view.jitter_pixels[0];
      viewport.TopLeftY -= resolve_state.previous_view.jitter_pixels[1];
    }
    context->RSSetViewports(1u, &viewport);
    context->RSSetScissorRects(1u, &draw.scissor);
    if (draw.indexed) {
      context->DrawIndexedInstanced(draw.count, draw.instance_count, draw.first, draw.base_vertex, draw.first_instance);
    } else {
      context->DrawInstanced(draw.count, draw.instance_count, draw.first, draw.first_instance);
    }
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
  context->GSSetShader(saved_geometry_shader, nullptr, 0u);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_vertex_constants.data());
  context->PSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, saved_pixel_constants.data());
  context->PSSetShaderResources(0u, RECORDED_RESOURCE_SLOTS, saved_pixel_resources.data());
  RebindViews(context, &post_input_views);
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
  return false;
}

static void OnInitSampler(reshade::api::device* device, const reshade::api::sampler_desc& desc, reshade::api::sampler sampler) {
  if (device != game_device.load()) return;
  auto* game_sampler = reinterpret_cast<ID3D11SamplerState*>(sampler.handle);
  if (game_sampler == nullptr) return;
  D3D11_SAMPLER_DESC sampler_desc = {};
  game_sampler->GetDesc(&sampler_desc);
  // Only samplers with linear mip filtering (bit 0; anisotropic filters set it too): point-mip samplers are the post passes'.
  if ((sampler_desc.Filter & 0x1) == 0 || sampler_desc.MaxLOD <= 0.f) return;
  ID3D11Device* native_device = nullptr;
  game_sampler->GetDevice(&native_device);
  D3D11_SAMPLER_DESC twin_desc = sampler_desc;
  twin_desc.MipLODBias = sampler_desc.MipLODBias - 1.f;
  ID3D11SamplerState* twin_sampler = nullptr;
  const HRESULT twin_result = native_device->CreateSamplerState(&twin_desc, &twin_sampler);
  native_device->Release();
  if (FAILED(twin_result)) {
    WarnOnce("cannot create a biased sampler; the sampler keeps its earlier mapping (the game's mip bias if it has none)", twin_result);
    return;
  }
  // D3D11 hands out the same object for identical descriptions, so the same game sampler can arrive again; its earlier
  // twin reference is given back. Releases happen outside the lock: a twin can be another game sampler, and its last
  // release runs this add-on's destroy callback.
  ID3D11SamplerState* replaced_twin = nullptr;
  {
    const std::unique_lock lock(biased_samplers.mutex);
    ID3D11SamplerState*& stored_twin = biased_samplers.twins[sampler.handle];
    replaced_twin = stored_twin;
    stored_twin = twin_sampler;
    // An identical description gives back the same twin.
    if (replaced_twin != nullptr && replaced_twin != twin_sampler) {
      biased_samplers.game_samplers.erase(reinterpret_cast<std::uint64_t>(replaced_twin));
    }
    biased_samplers.game_samplers[reinterpret_cast<std::uint64_t>(twin_sampler)] = game_sampler;
  }
  if (replaced_twin != nullptr) {
    replaced_twin->Release();
  }
}

static void OnDestroyPipeline(reshade::api::device* /*device*/, reshade::api::pipeline pipeline) {
  input_layout_extents.erase(pipeline.handle);
}

static void OnDestroySampler(reshade::api::device* device, reshade::api::sampler sampler) {
  ID3D11SamplerState* released_twin = nullptr;
  {
    const std::unique_lock lock(biased_samplers.mutex);
    if (auto twin = biased_samplers.twins.find(sampler.handle); twin != biased_samplers.twins.end()) {
      const auto& [game_sampler, twin_sampler] = *twin;
      released_twin = twin_sampler;
      biased_samplers.game_samplers.erase(reinterpret_cast<std::uint64_t>(twin_sampler));
      biased_samplers.twins.erase(twin);
    }
  }
  if (released_twin != nullptr) {
    released_twin->Release();
  }
}

// The twins are bound only while the upscaler accumulates: anti-aliasing on, before the frame's resolve. Draws after the
// resolve go straight to the output with the game's own LOD.
[[nodiscard]] static bool BindsBiasedSamplers() {
  if (aa_enabled == 0.f || !aa_resolving.load() || resolve_state.last_resolve_frame == resolve_state.frame_index) return false;
#ifndef NDEBUG
  if (texture_lod_bias_test != 0.f) return false;
#endif
  return true;
}

static void OnPushDescriptors(
    reshade::api::command_list* cmd_list,
    reshade::api::shader_stage stages,
    reshade::api::pipeline_layout layout,
    uint32_t layout_param,
    const reshade::api::descriptor_table_update& update) {
  if (cmd_list->get_device() != game_device.load()) return;
  if (!BindsBiasedSamplers() || update.type != reshade::api::descriptor_type::sampler
      || (stages & reshade::api::shader_stage::pixel) != reshade::api::shader_stage::pixel || update.count == 0u
      || update.count > D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) return;
  const auto* game_samplers = static_cast<const reshade::api::sampler*>(update.descriptors);
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> bound = {};
  // The twins are referenced while bound: the map can drop one once the lock is released.
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> referenced_twins = {};
  bool replaced = false;
  {
    const std::shared_lock lock(biased_samplers.mutex);
    for (std::uint32_t i = 0u; i < update.count; ++i) {
      bound[i] = reinterpret_cast<ID3D11SamplerState*>(game_samplers[i].handle);
      if (auto twin = biased_samplers.twins.find(game_samplers[i].handle); twin != biased_samplers.twins.end()) {
        const auto& [game_sampler, twin_sampler] = *twin;
        twin_sampler->AddRef();
        bound[i] = twin_sampler;
        referenced_twins[i] = twin_sampler;
        replaced = true;
      }
    }
  }
  if (!replaced) return;
  reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native())->PSSetSamplers(update.binding + update.array_offset, update.count, bound.data());
  for (ID3D11SamplerState* twin_sampler : referenced_twins) {
    if (twin_sampler != nullptr) {
      twin_sampler->Release();
    }
  }
}

// Materials with fine repeating patterns that show moire at a negative LOD bias keep the game's mip selection.
constexpr std::array<std::uint32_t, 3> UNBIASED_PIXEL_SHADERS = {
    0x453A8264u,  // museum display window glass with wire mesh
    0x679CA77Fu,  // museum display window glass with wire mesh, side panel
    0x335E24A2u,  // museum display window glass with wire mesh, facing wall
};

// route: the draw's usual path, true when it issued or skipped the draw itself. Listed materials run it with the game's
// samplers and get their twins back afterwards, as the game does not rebind samplers it believes are still bound.
template <typename IssueDraw, typename Route>
[[nodiscard]] static bool RouteDraw(reshade::api::command_list* cmd_list, ID3D11DeviceContext* context, const IssueDraw& issue_draw, const Route& route) {
  if (!BindsBiasedSamplers()) return route();
  const std::uint32_t pixel_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader);
  if (std::ranges::find(UNBIASED_PIXEL_SHADERS, pixel_shader_hash) == UNBIASED_PIXEL_SHADERS.end()) return route();
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> bound = {};
  context->PSGetSamplers(0u, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT, bound.data());
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> unbiased = bound;
  bool replaced = false;
  {
    const std::shared_lock lock(biased_samplers.mutex);
    for (ID3D11SamplerState*& sampler : unbiased) {
      if (sampler == nullptr) continue;
      if (auto game = biased_samplers.game_samplers.find(reinterpret_cast<std::uint64_t>(sampler)); game != biased_samplers.game_samplers.end()) {
        const auto& [twin_handle, game_sampler] = *game;
        // The map does not own the game's sampler, and its destroy callback can drop it once the lock is released.
        game_sampler->AddRef();
        sampler = game_sampler;
        replaced = true;
      }
    }
  }
  bool handled = true;
  if (replaced) {
    context->PSSetSamplers(0u, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT, unbiased.data());
    if (!route()) {
      issue_draw();
    }
    context->PSSetSamplers(0u, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT, bound.data());
  } else {
    handled = route();
  }
  for (std::uint32_t i = 0u; i < D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT; ++i) {
    if (unbiased[i] != bound[i]) {
      unbiased[i]->Release();
    }
    // PSGetSamplers referenced each bound sampler; the twins stay alive through the draw.
    if (bound[i] != nullptr) {
      bound[i]->Release();
    }
  }
  return handled;
}

// Copies the view constant buffer (VS b1) of the frame's first draw into the main depth before the upscaler pass into the
// frame's staging slot, for the view pairing readback.
static void CaptureViewBuffer(ID3D11DeviceContext* context) {
  const std::uint32_t slot = static_cast<std::uint32_t>(resolve_state.frame_index % ViewPairing::SLOTS);
  if (aa_enabled == 0.f || view_pairing.copied_frame[slot] == resolve_state.frame_index
      || resolve_state.last_resolve_frame == resolve_state.frame_index) return;
  ID3D11DepthStencilView* depth_view = nullptr;
  context->OMGetRenderTargets(0u, nullptr, &depth_view);
  if (depth_view == nullptr) return;
  ID3D11Resource* depth_resource = nullptr;
  depth_view->GetResource(&depth_resource);
  depth_view->Release();
  D3D11_TEXTURE2D_DESC depth_desc = {};
  static_cast<ID3D11Texture2D*>(depth_resource)->GetDesc(&depth_desc);
  depth_resource->Release();
  if (static_cast<float>(depth_desc.Width) != view_queue.render_width || static_cast<float>(depth_desc.Height) != view_queue.render_height
      || depth_desc.SampleDesc.Count != 1u) return;
  ID3D11Buffer* view_buffer = nullptr;
  context->VSGetConstantBuffers(1u, 1u, &view_buffer);
  if (view_buffer == nullptr) return;
  D3D11_BUFFER_DESC view_desc = {};
  view_buffer->GetDesc(&view_desc);
  // The readback reads the view-projection's first three rows.
  if (view_desc.ByteWidth < sizeof(float) * 12u) {
    view_buffer->Release();
    return;
  }
  ID3D11Buffer*& staging = view_pairing.staging[slot];
  if (staging != nullptr) {
    D3D11_BUFFER_DESC staging_desc = {};
    staging->GetDesc(&staging_desc);
    if (staging_desc.ByteWidth != view_desc.ByteWidth) {
      staging->Release();
      staging = nullptr;
    }
  }
  if (staging == nullptr) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    const D3D11_BUFFER_DESC staging_desc = {.ByteWidth = view_desc.ByteWidth, .Usage = D3D11_USAGE_STAGING, .CPUAccessFlags = D3D11_CPU_ACCESS_READ};
    if (const HRESULT result = device->CreateBuffer(&staging_desc, nullptr, &staging); FAILED(result)) {
      WarnOnce("cannot create the view pairing readback buffer; the view pairing keeps its last position", result);
    }
    device->Release();
  }
  if (staging != nullptr) {
    context->CopyResource(staging, view_buffer);
    view_pairing.copied_frame[slot] = resolve_state.frame_index;
    view_pairing.resolved[slot] = false;
  }
  view_buffer->Release();
}

// Cloth simulated on the CPU uploads its vertices into default-usage vertex buffers every frame; CPU-built meshes also
// upload their indices.
static bool OnUpdateBufferRegion(reshade::api::device* device, const void* data, reshade::api::resource dest, uint64_t dest_offset, uint64_t size) {
  if (device != game_device.load()) return false;
  const reshade::api::resource_desc desc = device->get_resource_desc(dest);
  const reshade::api::resource_usage usage = desc.usage;
  if ((usage & (reshade::api::resource_usage::vertex_buffer | reshade::api::resource_usage::index_buffer)) != 0) {
    auto& [last, earlier] = resolve_state.buffer_uploads[dest.handle];
    if (last != resolve_state.frame_index) {
      earlier = last;
      last = resolve_state.frame_index;
    }
  }
  // A whole-buffer update reports its size as UINT64_MAX: the buffer's own size bounds the copy.
  if (aa_enabled != 0.f && (usage & reshade::api::resource_usage::constant_buffer) != 0 && dest_offset == 0u && desc.buffer.size >= sizeof(float) * 16u
      && size >= sizeof(float) * 16u) {
    // D3D11 requires the source of an update.
    assert(data != nullptr);
    auto& [rows, frame] = resolve_state.uploaded_constant_rows[dest.handle];
    std::memcpy(rows.data(), data, sizeof(float) * 16u);
    frame = resolve_state.frame_index;
  }
  return false;
}

static bool OnDraw(reshade::api::command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance) {
  if (cmd_list->get_device() != game_device.load()) return false;
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  CaptureViewBuffer(context);
  // Zero counts: an empty draw, or DrawAuto, whose vertex count is in the stream output. Neither is held back or issued
  // again from here.
  if (vertex_count == 0u || instance_count == 0u) return OnDrawCall(cmd_list);
  auto issue_draw = [&]() { context->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance); };
  return RouteDraw(cmd_list, context, issue_draw, [&]() {
    return RecordParticleDraw(cmd_list, false, vertex_count, instance_count, first_vertex, 0, first_instance)
           || MarkCharacter(cmd_list, false, {vertex_count, instance_count, first_vertex, 0u}, issue_draw) || OnDrawCall(cmd_list);
  });
}

static bool OnDrawIndexed(reshade::api::command_list* cmd_list, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  if (cmd_list->get_device() != game_device.load()) return false;
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  CaptureViewBuffer(context);
  // An empty draw reads nothing, so there is nothing to hold back or issue again.
  if (index_count == 0u || instance_count == 0u) return OnDrawCall(cmd_list);
  auto issue_draw = [&]() { context->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance); };
  return RouteDraw(cmd_list, context, issue_draw, [&]() {
    return RecordParticleDraw(cmd_list, true, index_count, instance_count, first_index, vertex_offset, first_instance)
           || MarkCharacter(cmd_list, true, {index_count, instance_count, first_index, static_cast<std::uint32_t>(vertex_offset)}, issue_draw)
           || OnDrawCall(cmd_list);
  });
}

static void OnInitPipeline(
    reshade::api::device* device,
    reshade::api::pipeline_layout layout,
    uint32_t subobject_count,
    const reshade::api::pipeline_subobject* subobjects,
    reshade::api::pipeline pipeline) {
  if (device != game_device.load()) return;
  for (std::uint32_t i = 0u; i < subobject_count; ++i) {
    if (subobjects[i].type != reshade::api::pipeline_subobject_type::input_layout) continue;
    std::array<UINT, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> extents = {};
    // Where an appended element starts: after the slot's previous one, rounded up to 4 bytes so it never starts too
    // early.
    std::array<std::uint64_t, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> appended = {};
    for (const std::span elements(static_cast<const reshade::api::input_element*>(subobjects[i].data), subobjects[i].count);
         const reshade::api::input_element& element : elements) {
      const std::uint32_t slot = element.buffer_binding;
      const std::uint64_t size = reshade::api::format_row_pitch(element.format, 1u);
      const std::uint64_t appended_offset = (appended[slot] + 3u) & ~std::uint64_t{3u};
      const std::uint64_t offset = (element.offset == D3D11_APPEND_ALIGNED_ELEMENT ? appended_offset : element.offset);
      const std::uint64_t end = offset + size;
      appended[slot] = end;
      // An unknown size, or an end past 32 bits, leaves the slot's extent unknown, so it is copied whole.
      if (size == 0u || end >= UINT_MAX || extents[slot] == UINT_MAX) {
        extents[slot] = UINT_MAX;
      } else {
        extents[slot] = std::max(extents[slot], static_cast<UINT>(end));
      }
    }
    input_layout_extents.insert_or_assign(pipeline.handle, extents);
  }
  constexpr std::uint32_t DXBC_MAGIC = 0x43425844u;
  constexpr std::uint32_t SHEX_FOURCC = 0x58454853u;
  constexpr std::uint32_t SHDR_FOURCC = 0x52444853u;
  constexpr std::uint32_t ISGN_FOURCC = 0x4E475349u;
  constexpr std::uint32_t OSGN_FOURCC = 0x4E47534Fu;
  constexpr std::uint32_t PCSG_FOURCC = 0x47534350u;
  // A DXBC container's chunk with its header (fourcc, size in bytes); empty when there is none.
  auto find_chunk = [](std::span<const std::uint32_t> container, std::uint32_t fourcc) -> std::span<const std::uint32_t> {
    if (container.size() <= 8u || container[0] != DXBC_MAGIC) return {};
    for (std::uint32_t chunk = 0u; chunk < container[7] && 8u + chunk < container.size(); ++chunk) {
      const std::size_t start = container[8u + chunk] / sizeof(std::uint32_t);
      if (start + 2u > container.size() || container[start] != fourcc) continue;
      const std::size_t chunk_tokens = 2u + container[start + 1u] / sizeof(std::uint32_t);
      if (start + chunk_tokens > container.size()) return {};
      return container.subspan(start, chunk_tokens);
    }
    return {};
  };
  // Visits a program chunk's instructions (index of the opcode token in the chunk, opcode, length in tokens) while visit
  // returns true. The chunk header is followed by the program's version and its length in tokens.
  auto for_each_instruction = [](std::span<const std::uint32_t> program, const auto& visit) {
    constexpr std::uint32_t CUSTOMDATA_OPCODE = 53u;
    if (program.size() < 4u) return;
    const std::size_t program_end = std::min<std::size_t>(program.size(), 2u + program[3]);
    for (std::size_t t = 4u; t < program_end;) {
      const std::uint32_t opcode = program[t] & 0x7FFu;
      std::uint32_t length = (program[t] >> 24u) & 0x7Fu;
      if (opcode == CUSTOMDATA_OPCODE && t + 1u < program_end) {
        length = program[t + 1u];
      }
      if (length == 0u || t + length > program_end || !visit(t, opcode, length)) return;
      t += length;
    }
  };
  // A container of the given chunks in order. The runtime checks its checksum: MD5's block function over everything after
  // the checksum, with the length in bits at the start of the last block and (bits >> 2) | 1 at its end.
  auto build_container = [](const std::vector<std::span<const std::uint32_t>>& chunks) {
    std::vector<std::uint32_t> container = {DXBC_MAGIC, 0u, 0u, 0u, 0u, 1u, 0u, static_cast<std::uint32_t>(chunks.size())};
    std::size_t chunk_offset = container.size() + chunks.size();
    for (const std::span<const std::uint32_t>& chunk : chunks) {
      container.push_back(static_cast<std::uint32_t>(chunk_offset * sizeof(std::uint32_t)));
      chunk_offset += chunk.size();
    }
    for (const std::span<const std::uint32_t>& chunk : chunks) {
      container.insert(container.end(), chunk.begin(), chunk.end());
    }
    container[6] = static_cast<std::uint32_t>(container.size() * sizeof(std::uint32_t));

    constexpr std::array<std::uint32_t, 64> SINES = {
        0xD76AA478u, 0xE8C7B756u, 0x242070DBu, 0xC1BDCEEEu, 0xF57C0FAFu, 0x4787C62Au, 0xA8304613u, 0xFD469501u,
        0x698098D8u, 0x8B44F7AFu, 0xFFFF5BB1u, 0x895CD7BEu, 0x6B901122u, 0xFD987193u, 0xA679438Eu, 0x49B40821u,
        0xF61E2562u, 0xC040B340u, 0x265E5A51u, 0xE9B6C7AAu, 0xD62F105Du, 0x02441453u, 0xD8A1E681u, 0xE7D3FBC8u,
        0x21E1CDE6u, 0xC33707D6u, 0xF4D50D87u, 0x455A14EDu, 0xA9E3E905u, 0xFCEFA3F8u, 0x676F02D9u, 0x8D2A4C8Au,
        0xFFFA3942u, 0x8771F681u, 0x6D9D6122u, 0xFDE5380Cu, 0xA4BEEA44u, 0x4BDECFA9u, 0xF6BB4B60u, 0xBEBFBC70u,
        0x289B7EC6u, 0xEAA127FAu, 0xD4EF3085u, 0x04881D05u, 0xD9D4D039u, 0xE6DB99E5u, 0x1FA27CF8u, 0xC4AC5665u,
        0xF4292244u, 0x432AFF97u, 0xAB9423A7u, 0xFC93A039u, 0x655B59C3u, 0x8F0CCC92u, 0xFFEFF47Du, 0x85845DD1u,
        0x6FA87E4Fu, 0xFE2CE6E0u, 0xA3014314u, 0x4E0811A1u, 0xF7537E82u, 0xBD3AF235u, 0x2AD7D2BBu, 0xEB86D391u};
    constexpr std::array<std::array<int, 4>, 4> SHIFTS = {{{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}}};
    std::array<std::uint32_t, 4> state = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u};
    auto transform = [&](const std::array<std::uint32_t, 16>& block) {
      auto [a, b, c, d] = state;
      for (std::uint32_t i = 0u; i < 64u; ++i) {
        std::uint32_t mixed = 0u;
        std::uint32_t word = 0u;
        switch (i / 16u) {
          case 0u:
            mixed = (b & c) | (~b & d);
            word = i;
            break;
          case 1u:
            mixed = (d & b) | (~d & c);
            word = (5u * i + 1u) % 16u;
            break;
          case 2u:
            mixed = b ^ c ^ d;
            word = (3u * i + 5u) % 16u;
            break;
          default:
            mixed = c ^ (b | ~d);
            word = (7u * i) % 16u;
            break;
        }
        const std::uint32_t rotated = std::rotl(mixed + a + SINES[i] + block[word], SHIFTS[i / 16u][i % 4u]);
        a = d;
        d = c;
        c = b;
        b += rotated;
      }
      state = {state[0] + a, state[1] + b, state[2] + c, state[3] + d};
    };
    const std::span<const std::uint32_t> hashed = std::span<const std::uint32_t>(container).subspan(5u);
    const auto bits = static_cast<std::uint32_t>(hashed.size() * 32u);
    const std::size_t full_blocks_end = hashed.size() - hashed.size() % 16u;
    const std::size_t remainder = hashed.size() - full_blocks_end;
    std::array<std::uint32_t, 16> block = {};
    for (std::size_t t = 0u; t < full_blocks_end; t += 16u) {
      std::copy_n(hashed.begin() + t, 16u, block.begin());
      transform(block);
    }
    block = {};
    if (remainder >= 14u) {
      std::copy_n(hashed.begin() + full_blocks_end, remainder, block.begin());
      if (remainder < 16u) {
        block[remainder] = 0x80u;
      }
      transform(block);
      block = {};
      block[0] = bits;
    } else {
      block[0] = bits;
      std::copy_n(hashed.begin() + full_blocks_end, remainder, block.begin() + 1);
      block[1u + remainder] = 0x80u;
    }
    block[15] = (bits >> 2u) | 1u;
    transform(block);
    std::copy(state.begin(), state.end(), container.begin() + 1);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(container.data());
    return std::vector<std::uint8_t>(bytes, bytes + container.size() * sizeof(std::uint32_t));
  };

  for (uint32_t i = 0u; i < subobject_count; ++i) {
    const reshade::api::pipeline_subobject_type type = subobjects[i].type;
    if ((type != reshade::api::pipeline_subobject_type::vertex_shader && type != reshade::api::pipeline_subobject_type::hull_shader
         && type != reshade::api::pipeline_subobject_type::domain_shader)
        || subobjects[i].count == 0u) continue;
    const auto* shader = static_cast<const reshade::api::shader_desc*>(subobjects[i].data);
    if (shader->code == nullptr) continue;
    const std::span<const std::uint32_t> tokens(static_cast<const std::uint32_t*>(shader->code), shader->code_size / sizeof(std::uint32_t));
    std::span<const std::uint32_t> program = find_chunk(tokens, SHEX_FOURCC);
    if (program.empty()) {
      program = find_chunk(tokens, SHDR_FOURCC);
    }
    const auto* code = static_cast<const std::uint8_t*>(shader->code);
    const std::uint32_t hash = renodx::utils::hash::ComputeCRC32(code, shader->code_size);

    if (type == reshade::api::pipeline_subobject_type::vertex_shader) {
      // dcl_constantbuffer cb3[N], dynamicIndexed: the bone palette of skinned meshes, sized by the mesh's bone count.
      constexpr std::array<std::uint32_t, 3> BONE_PALETTE_DECLARATION = {0x04000859u, 0x00208E46u, 3u};
      // dcl_constantbuffer cb7[N], immediateIndexed, N >= 4: a static mesh's local-to-world rows and more.
      constexpr std::array<std::uint32_t, 3> OBJECT_TRANSFORM_DECLARATION = {0x04000059u, 0x00208E46u, 7u};
      bool skinned = false;
      bool reads_object_transform = false;
      for (std::size_t t = 0u; t + BONE_PALETTE_DECLARATION.size() < tokens.size(); ++t) {
        skinned = skinned || std::equal(BONE_PALETTE_DECLARATION.begin(), BONE_PALETTE_DECLARATION.end(), tokens.begin() + t);
        reads_object_transform = reads_object_transform
                                 || (std::equal(OBJECT_TRANSFORM_DECLARATION.begin(), OBJECT_TRANSFORM_DECLARATION.end(), tokens.begin() + t)
                                     && tokens[t + OBJECT_TRANSFORM_DECLARATION.size()] >= 4u);
      }
      // sincos animates the vertices over time.
      constexpr std::uint32_t SINCOS_OPCODE = 77u;
      bool animates_vertices = false;
      for_each_instruction(program, [&](std::size_t, std::uint32_t opcode, std::uint32_t) {
        animates_vertices = opcode == SINCOS_OPCODE;
        return !animates_vertices;
      });
      const std::unique_lock lock(motion_shaders.mutex);
      motion_shaders.vertex_shaders.try_emplace(hash, MotionVertexShader{.code = {code, code + shader->code_size}, .skinned = skinned, .reads_object_transform = reads_object_transform, .animates_vertices = animates_vertices});
    } else if (type == reshade::api::pipeline_subobject_type::hull_shader) {
      // The copy loads the four factors at the end of the join phase. The game's hull shaders have no fork phase and one
      // join phase that declares the four factor outputs and its temps and ends in its only ret.
      constexpr std::uint32_t RET_OPCODE = 62u;
      constexpr std::uint32_t DCL_RESOURCE_OPCODE = 88u;
      constexpr std::uint32_t DCL_INPUT_OPCODE = 95u;
      constexpr std::uint32_t DCL_OUTPUT_SIV_OPCODE = 103u;
      constexpr std::uint32_t DCL_TEMPS_OPCODE = 104u;
      constexpr std::uint32_t CONTROL_POINT_PHASE_OPCODE = 114u;
      constexpr std::uint32_t FORK_PHASE_OPCODE = 115u;
      constexpr std::uint32_t JOIN_PHASE_OPCODE = 116u;
      // vPrim, and the system values of the three edge factors and the inside factor of a triangle patch.
      constexpr std::uint32_t PRIMITIVE_ID_OPERAND = 0x0000B000u;
      constexpr std::uint32_t FIRST_FACTOR_VALUE = 0x11u;
      constexpr std::uint32_t LAST_FACTOR_VALUE = 0x14u;
      std::size_t first_phase = 0u;
      std::size_t join_phase = 0u;
      std::size_t join_temps = 0u;
      std::size_t join_ret = 0u;
      std::uint32_t join_phases = 0u;
      std::uint32_t fork_phases = 0u;
      std::uint32_t factor_outputs = 0u;
      std::uint32_t temp_declarations = 0u;
      std::uint32_t rets = 0u;
      bool join_reads_primitive = false;
      // Our own copy, created through the device, comes back here.
      bool declares_factor_slot = false;
      for_each_instruction(program, [&](std::size_t t, std::uint32_t opcode, std::uint32_t) {
        if (first_phase == 0u && (opcode == CONTROL_POINT_PHASE_OPCODE || opcode == FORK_PHASE_OPCODE || opcode == JOIN_PHASE_OPCODE)) {
          first_phase = t;
        }
        switch (opcode) {
          case FORK_PHASE_OPCODE:
            ++fork_phases;
            break;
          case JOIN_PHASE_OPCODE:
            ++join_phases;
            join_phase = t;
            break;
          case DCL_RESOURCE_OPCODE:
            declares_factor_slot = declares_factor_slot || program[t + 2u] == TESSELLATION_FACTOR_SLOT;
            break;
          default:
            break;
        }
        if (join_phase == 0u) return true;
        switch (opcode) {
          case DCL_INPUT_OPCODE:
            join_reads_primitive = join_reads_primitive || program[t + 1u] == PRIMITIVE_ID_OPERAND;
            break;
          case DCL_OUTPUT_SIV_OPCODE:
            factor_outputs += (program[t + 3u] >= FIRST_FACTOR_VALUE && program[t + 3u] <= LAST_FACTOR_VALUE ? 1u : 0u);
            break;
          case DCL_TEMPS_OPCODE:
            ++temp_declarations;
            join_temps = t;
            break;
          case RET_OPCODE:
            ++rets;
            join_ret = t;
            break;
          default:
            break;
        }
        return true;
      });
      if (declares_factor_slot) continue;
      std::vector<std::uint8_t> factor_code;
      if (join_phases == 1u && fork_phases == 0u && factor_outputs == 4u && temp_declarations == 1u && rets == 1u) {
        std::vector<std::uint32_t> patched(program.begin(), program.end());
        const std::uint32_t temp = program[join_temps + 1u];
        // r.x = vPrim & (width - 1), r.y = vPrim >> log2(width), r = t127.Load(r), then o0.x to o3.x = r.xyzw.
        std::vector<std::uint32_t> load_factors = {
            0x06000001u, 0x00100012u, temp, 0x0000B001u, 0x00004001u, TESSELLATION_FACTOR_TARGET_WIDTH - 1u,
            0x06000055u, 0x00100022u, temp, 0x0000B001u, 0x00004001u, static_cast<std::uint32_t>(std::countr_zero(static_cast<std::uint32_t>(TESSELLATION_FACTOR_TARGET_WIDTH))),
            0x08000036u, 0x001000C2u, temp, 0x00004002u, 0u, 0u, 0u, 0u,
            0x8900002Du, 0x800000C2u, 0x00155543u, 0x001000F2u, temp, 0x00100E46u, temp, 0x00107E46u, TESSELLATION_FACTOR_SLOT};
        for (std::uint32_t factor = 0u; factor < 4u; ++factor) {
          load_factors.insert(load_factors.end(), {0x05000036u, 0x00102012u, factor, 0x0010000Au | (factor << 4u), temp});
        }
        // From the back, so the earlier positions hold.
        patched.insert(patched.begin() + static_cast<std::ptrdiff_t>(join_ret), load_factors.begin(), load_factors.end());
        patched[join_temps + 1u] = temp + 1u;
        if (!join_reads_primitive) {
          patched.insert(patched.begin() + static_cast<std::ptrdiff_t>(join_phase + 1u), {DCL_INPUT_OPCODE | (2u << 24u), PRIMITIVE_ID_OPERAND});
        }
        // dcl_resource_texture2d (float, float, float, float) t127.
        patched.insert(patched.begin() + static_cast<std::ptrdiff_t>(first_phase), {0x04001858u, 0x00107000u, TESSELLATION_FACTOR_SLOT, 0x00005555u});
        patched[1] = static_cast<std::uint32_t>((patched.size() - 2u) * sizeof(std::uint32_t));
        patched[3] = static_cast<std::uint32_t>(patched.size() - 2u);
        std::vector<std::span<const std::uint32_t>> chunks;
        for (std::uint32_t chunk = 0u; chunk < tokens[7]; ++chunk) {
          const std::span<const std::uint32_t> original = find_chunk(tokens, tokens[tokens[8u + chunk] / sizeof(std::uint32_t)]);
          if (original.data() == program.data()) {
            chunks.emplace_back(patched);
          } else {
            chunks.push_back(original);
          }
        }
        factor_code = build_container(chunks);
      }
      const std::unique_lock lock(motion_shaders.mutex);
      motion_shaders.hull_shaders.try_emplace(hash, MotionHullShader{.code = std::move(factor_code)});
    } else {
      // The factor pass's domain shader takes the game's input signatures, which match what the game's hull shader hands it.
      std::vector<std::uint32_t> factor_domain(__upscaling_factor_domain.size() / sizeof(std::uint32_t));
      std::memcpy(factor_domain.data(), __upscaling_factor_domain.data(), factor_domain.size() * sizeof(std::uint32_t));
      // Our own factor domain shaders, created through the device, come back here.
      if (std::ranges::equal(program, find_chunk(factor_domain, SHEX_FOURCC))) continue;
      const std::span<const std::uint32_t> input_signature = find_chunk(tokens, ISGN_FOURCC);
      const std::span<const std::uint32_t> patch_signature = find_chunk(tokens, PCSG_FOURCC);
      std::vector<std::uint8_t> factor_code;
      if (!input_signature.empty() && !patch_signature.empty()) {
        factor_code = build_container({input_signature, patch_signature, find_chunk(factor_domain, OSGN_FOURCC), find_chunk(factor_domain, SHEX_FOURCC)});
      }

      // A displacement that scrolls: a cb0 constant added into a temp that then addresses a texture sample.
      constexpr std::uint32_t ADD_OPCODE = 0u;
      constexpr std::array<std::uint32_t, 6> SAMPLE_OPCODES = {69u, 70u, 71u, 72u, 73u, 74u};
      constexpr std::uint32_t TEMP_OPERAND = 0u;
      constexpr std::uint32_t IMMEDIATE32_OPERAND = 4u;
      constexpr std::uint32_t IMMEDIATE64_OPERAND = 5u;
      constexpr std::uint32_t CONSTANT_BUFFER_OPERAND = 8u;
      // The first token after a token and its extended tokens.
      auto skip_extended = [&](std::size_t t) {
        while ((program[t] >> 31u) != 0u) {
          ++t;
        }
        return t + 1u;
      };
      // An operand's length in tokens: its token and extended tokens, its index tokens (a relative index is an operand) and
      // its immediate values.
      auto operand_length = [&](const auto& self, std::size_t t) -> std::size_t {
        const std::uint32_t token = program[t];
        std::size_t length = skip_extended(t) - t;
        for (std::uint32_t index = 0u; index < ((token >> 20u) & 3u); ++index) {
          const std::uint32_t representation = (token >> (22u + 3u * index)) & 7u;
          if (representation == 0u || representation == 3u) {
            length += 1u;
          } else if (representation == 1u || representation == 4u) {
            length += 2u;
          }
          if (representation >= 2u) {
            length += self(self, t + length);
          }
        }
        const std::uint32_t operand_type = (token >> 12u) & 0xFFu;
        if (operand_type == IMMEDIATE32_OPERAND || operand_type == IMMEDIATE64_OPERAND) {
          const std::uint32_t components = ((token & 3u) == 2u ? 4u : (token & 3u));
          length += components * (operand_type == IMMEDIATE32_OPERAND ? 1u : 2u);
        }
        return length;
      };
      auto operand_type = [&](std::size_t t) { return (program[t] >> 12u) & 0xFFu; };
      std::bitset<256> scrolled_temps;
      bool scrolls_displacement = false;
      for_each_instruction(program, [&](std::size_t t, std::uint32_t opcode, std::uint32_t length) {
        const bool samples = std::find(SAMPLE_OPCODES.begin(), SAMPLE_OPCODES.end(), opcode) != SAMPLE_OPCODES.end();
        if (opcode != ADD_OPCODE && !samples) return true;
        std::array<std::size_t, 3> operands = {};
        std::size_t operand_count = 0u;
        for (std::size_t position = skip_extended(t); position < t + length && operand_count < operands.size(); position += operand_length(operand_length, position)) {
          operands[operand_count++] = position;
        }
        if (operand_count < 2u) return true;
        if (samples) {
          const std::uint32_t address = program[skip_extended(operands[1])];
          scrolls_displacement = operand_type(operands[1]) == TEMP_OPERAND && address < scrolled_temps.size() && scrolled_temps.test(address);
          return !scrolls_displacement;
        }
        const bool adds_constant = std::any_of(operands.begin() + 1, operands.begin() + static_cast<std::ptrdiff_t>(operand_count), [&](std::size_t operand) {
          return operand_type(operand) == CONSTANT_BUFFER_OPERAND && program[skip_extended(operand)] == 0u;
        });
        const std::uint32_t destination = program[skip_extended(operands[0])];
        if (adds_constant && operand_type(operands[0]) == TEMP_OPERAND && destination < scrolled_temps.size()) {
          scrolled_temps.set(destination);
        }
        return true;
      });
      const std::unique_lock lock(motion_shaders.mutex);
      motion_shaders.domain_shaders.try_emplace(hash, MotionDomainShader{.code = {code, code + shader->code_size}, .factor_code = std::move(factor_code), .scrolls_displacement = scrolls_displacement});
    }
  }
}

static void OnInitDevice(reshade::api::device* device) {
  if (reshade::api::device* tracked = nullptr; !game_device.compare_exchange_strong(tracked, device)) return;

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
  if (FAILED(adapter_result)) {
    WarnOnce("cannot read the GPU adapter; the NVIDIA check is skipped and the host may not find the game's GPU", adapter_result);
  }
  for (IUnknown* object : std::initializer_list<IUnknown*>{adapter, dxgi_device}) {
    if (object != nullptr) {
      object->Release();
    }
  }
  host_link.adapter_luid = adapter_desc.AdapterLuid;
  HMODULE addon_module = nullptr;
  GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     reinterpret_cast<LPCWSTR>(&OnInitDevice), &addon_module);
  std::array<wchar_t, MAX_PATH> addon_path = {};
  GetModuleFileNameW(addon_module, addon_path.data(), static_cast<DWORD>(addon_path.size()));
  const std::filesystem::path addon_folder = std::filesystem::path(addon_path.data()).parent_path();
  host_link.host_path = (addon_folder / HOST_EXECUTABLE).wstring();
  constexpr UINT NVIDIA_VENDOR_ID = 0x10DEu;
  std::error_code exists_error;
  if (adapter_desc.VendorId != 0u && adapter_desc.VendorId != NVIDIA_VENDOR_ID) {
    dlss_available = false;
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: the GPU (vendor 0x{:04X}) is not an NVIDIA GPU; FSR replaces DLAA", adapter_desc.VendorId).c_str());
  } else if (!std::filesystem::exists(addon_folder / L"nvngx_dlss.dll", exists_error)) {
    dlss_available = false;
    reshade::log::message(reshade::log::level::info, "batmanac upscaling: nvngx_dlss.dll is not next to the add-on; FSR replaces DLAA");
  }
  // Each hook is installed once; one can outlast a device whose teardown failed to remove it.
  if (scene_view_trampoline != nullptr && draw_rich_mesh_trampoline != nullptr) return;

  auto* image = reinterpret_cast<std::byte*>(GetModuleHandleW(nullptr));
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + dos_header->e_lfanew);
  const IMAGE_SECTION_HEADER* sections = IMAGE_FIRST_SECTION(nt_headers);

  auto find_unique = [&](std::span<const std::int16_t> pattern) {
    std::byte* match = nullptr;
    std::uint32_t match_count = 0u;
    for (WORD section_index = 0; section_index < nt_headers->FileHeader.NumberOfSections; ++section_index) {
      const IMAGE_SECTION_HEADER& section = sections[section_index];
      if ((section.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
      std::byte* begin = image + section.VirtualAddress;
      const std::size_t size = section.Misc.VirtualSize;
      for (std::size_t offset = 0u; offset + pattern.size() <= size; ++offset) {
        bool equal = true;
        for (std::size_t i = 0u; i < pattern.size(); ++i) {
          if (pattern[i] >= 0 && begin[offset + i] != static_cast<std::byte>(pattern[i])) {
            equal = false;
            break;
          }
        }
        if (equal) {
          match = begin + offset;
          ++match_count;
        }
      }
    }
    return std::pair{match, match_count};
  };

  if (scene_view_trampoline == nullptr) {
    // push 8; push 0x710; call appMalloc; mov esi, eax; add esp, 8; mov [esp+0x80], esi (call target masked).
    constexpr std::array<std::int16_t, 24> PATTERN = {
        0x6A, 0x08, 0x68, 0x10, 0x07, 0x00, 0x00, 0xE8, -1, -1, -1, -1,
        0x8B, 0xF0, 0x83, 0xC4, 0x08, 0x89, 0xB4, 0x24, 0x80, 0x00, 0x00, 0x00};
    const auto [match, match_count] = find_unique(PATTERN);
    if (match_count != 1u) {
      TurnOffAntiAliasing(std::format("CalcSceneView pattern found {} times; camera jitter unavailable", match_count));
      return;
    }

    scene_view_trampoline = match;
    try {
      renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(&scene_view_trampoline, &SceneViewAllocationStub)});
    } catch (const std::exception& error) {
      scene_view_trampoline = nullptr;
      TurnOffAntiAliasing(std::format("cannot hook CalcSceneView ({}); camera jitter unavailable", error.what()));
      return;
    }
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac upscaling: CalcSceneView hooked at 0x{:08X}", reinterpret_cast<std::uintptr_t>(match)).c_str());
  }
  if (draw_rich_mesh_trampoline != nullptr) return;

  // DrawRichMesh's prologue: push ebp; mov ebp, esp; and esp, -16; SEH frame; sub esp, 0x3D8; the security cookie
  // (handler and cookie addresses masked).
  constexpr std::array<std::int16_t, 44> DRAW_RICH_MESH_PATTERN = {
      0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0, 0x6A, 0xFF, 0x68, -1, -1, -1, -1, 0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x50, 0x81, 0xEC,
      0xD8, 0x03, 0x00, 0x00, 0x53, 0x56, 0x57, 0xA1, -1, -1, -1, -1, 0x33, 0xC4, 0x50, 0x8D, 0x84, 0x24, 0xE8, 0x03, 0x00, 0x00};
  const auto [draw_rich_mesh, draw_rich_mesh_count] = find_unique(DRAW_RICH_MESH_PATTERN);
  if (draw_rich_mesh_count != 1u) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac upscaling: DrawRichMesh pattern found {} times; moving meshes are matched by draw order", draw_rich_mesh_count).c_str());
    return;
  }
  draw_rich_mesh_trampoline = reinterpret_cast<DrawRichMeshFunction>(draw_rich_mesh);
  try {
    renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(&draw_rich_mesh_trampoline, &OnDrawRichMesh)});
  } catch (const std::exception& error) {
    draw_rich_mesh_trampoline = nullptr;
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac upscaling: cannot hook DrawRichMesh ({}); moving meshes are matched by draw order", error.what()).c_str());
    return;
  }
  reshade::log::message(reshade::log::level::info,
                        std::format("batmanac upscaling: DrawRichMesh hooked at 0x{:08X}", reinterpret_cast<std::uintptr_t>(draw_rich_mesh)).c_str());
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (device != game_device.load()) return;
  DestroyOutputs(device);
  if (resolve_state.prepare_pipeline.handle != 0u) {
    device->destroy_pipeline(resolve_state.prepare_pipeline);
  }
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&resolve_state.composite_vertex_shader);
  release(&resolve_state.composite_pixel_shader);
  release(&resolve_state.post_input_rtv);
  resolve_state.post_input = nullptr;
  if (resolve_state.layout.handle != 0u) {
    device->destroy_pipeline_layout(resolve_state.layout);
  }
  ReleaseCharacterTargets();
  ClearRecordedDraws(true);
  for (ID3D11Buffer*& staging : view_pairing.staging) {
    if (staging != nullptr) {
      staging->Release();
    }
    staging = nullptr;
  }
  view_pairing = {};
  {
    // Views queued for this device would pair with the next device's first frames.
    const std::unique_lock lock(view_queue.mutex);
    view_queue.pending_views.clear();
    view_queue.jitter_index = 0u;
    view_queue.render_width = 0.f;
    view_queue.render_height = 0.f;
  }
  for (auto& [draw_key, captured] : resolve_state.captured_constants) {
    ReleaseCapturedConstants(&captured);
  }
  {
    const std::unique_lock lock(motion_shaders.mutex);
    for (auto& [hash, shader] : motion_shaders.vertex_shaders) {
      if (shader.stream_out_shader != nullptr) {
        shader.stream_out_shader->Release();
      }
    }
    for (auto& [hash, shader] : motion_shaders.hull_shaders) {
      if (shader.factor_hull_shader != nullptr) {
        shader.factor_hull_shader->Release();
      }
    }
    for (auto& [hash, shader] : motion_shaders.domain_shaders) {
      for (IUnknown* created : std::initializer_list<IUnknown*>{shader.stream_out_shader, shader.factor_domain_shader}) {
        if (created != nullptr) {
          created->Release();
        }
      }
    }
    motion_shaders.vertex_shaders.clear();
    motion_shaders.hull_shaders.clear();
    motion_shaders.domain_shaders.clear();
  }
  resolve_state = {};
  aa_resolving.store(false);
  dlss_available = true;
  particle_replay = true;
  // The last answer is read while the watcher can still free the GPU from a host that does not give it; a host ended
  // for it has exited before the watcher is stopped, so the watcher sees the exit.
  ReadHostAnswer(1000u);
  constexpr DWORD TEARDOWN_WAIT_MILLISECONDS = 5000u;
  // The host is ended in any case: after a failure it may still wait for requests from this live process, and a healthy
  // one holds the names a new device's host would use. Its last signal runs first; if it never does, the watcher frees
  // the game's GPU once the host has exited.
  if (const HRESULT signal_result = WaitForFenceValue(host_link.done_value, 5000u); FAILED(signal_result)) {
    WarnOnce("the host's last fence signal was not confirmed; the host is ended anyway", signal_result);
  }
  if (host_link.host_process != nullptr) {
    // A fence already past the game's last GPU wait needs no rescue once the host is ended.
    if (host_link.fence == nullptr || host_link.fence->GetCompletedValue() >= host_link.gpu_waited_value) {
      const std::unique_lock lock(host_watch.mutex);
      host_watch.awaited_value = 0u;
    }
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
  if (host_link.watcher != nullptr) {
    // The game's GPU may wait on a newer request than the last answer: the watcher rescues it now that the host has
    // exited, so it is stopped only once the fence reached that value (at most 15 s).
    if (const HRESULT rescue_result = WaitForFenceValue(host_link.gpu_waited_value, 15000u); FAILED(rescue_result)) {
      WarnOnce("the game's last request was not answered before the watcher stopped", rescue_result);
    }
    if (SetEvent(host_link.watcher_stop) == FALSE) {
      WarnOnce("cannot stop the host watcher", HRESULT_FROM_WIN32(GetLastError()));
    }
    const DWORD stopped = WaitForSingleObject(host_link.watcher, TEARDOWN_WAIT_MILLISECONDS);
    if (stopped != WAIT_OBJECT_0) {
      if (stopped == WAIT_FAILED) {
        WarnOnce("the wait for the host watcher failed", HRESULT_FROM_WIN32(GetLastError()));
      } else {
        WarnOnce("the host watcher did not stop within 5 s; the add-on, its handles and the shared block stay", HRESULT_FROM_WIN32(WAIT_TIMEOUT));
      }
      // The watcher may still run: it keeps running this module's code and reading its block view and its process and
      // stop handles, so the module stays loaded for good and those stay open.
      HMODULE module = nullptr;
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(&WatchHost), &module) == FALSE) {
        WarnOnce("cannot keep the add-on loaded for its host watcher", HRESULT_FROM_WIN32(GetLastError()));
      }
      host_link.block = nullptr;
      host_link.host_process = nullptr;
      host_link.watcher_stop = nullptr;
    }
  }
  ReleaseSharedTextures();
  if (host_link.block != nullptr) {
    UnmapViewOfFile(host_link.block);
  }
  for (HANDLE handle : {host_link.mapping, host_link.request_event, host_link.done_event, host_link.host_process, host_link.watcher, host_link.watcher_stop}) {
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
  {
    const std::unique_lock lock(host_watch.mutex);
    host_watch.awaited_value = 0u;
  }

  if (draw_rich_mesh_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(&draw_rich_mesh_trampoline, &OnDrawRichMesh)});
      draw_rich_mesh_trampoline = nullptr;
    } catch (const std::exception& error) {
      reshade::log::message(reshade::log::level::error, std::format("batmanac upscaling: DrawRichMesh unhook failed: {}", error.what()).c_str());
    }
  }
  if (scene_view_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(&scene_view_trampoline, &SceneViewAllocationStub)});
      scene_view_trampoline = nullptr;
    } catch (const std::exception& error) {
      reshade::log::message(reshade::log::level::error, std::format("batmanac upscaling: unhook failed: {}", error.what()).c_str());
    }
  }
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
  const reshade::api::resource_desc back_buffer_desc = swapchain->get_device()->get_resource_desc(swapchain->get_current_back_buffer());
#ifndef NDEBUG
  // A debug view replaces the finished frame, after the game's post passes and the HUD. The swap chain proxy registers its
  // present event first, so the back buffer already holds its HDR10 output.
  if (shader_injection->custom_dlaa_debug_view != 0.f && shader_injection->custom_dlaa_debug_view != CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION
      && resolve_state.last_resolve_frame == resolve_state.frame_index) {
    const ComputeTarget& debug_output = resolve_state.outputs[1];
    if (back_buffer_desc.texture.format == reshade::api::format::r10g10b10a2_unorm) {
      const reshade::api::subresource_box region = {
          .right = std::min(back_buffer_desc.texture.width, resolve_state.width),
          .bottom = std::min(back_buffer_desc.texture.height, resolve_state.height),
          .back = 1u};
      queue->get_immediate_command_list()->copy_texture_region(debug_output.resource, 0u, &region, swapchain->get_current_back_buffer(), 0u, nullptr);
    } else if (!resolve_state.debug_view_format_logged) {
      resolve_state.debug_view_format_logged = true;
      reshade::log::message(reshade::log::level::error,
                            std::format("batmanac upscaling: debug view not shown: the back buffer format is {}, not R10G10B10A2_UNORM",
                                        static_cast<std::uint32_t>(back_buffer_desc.texture.format))
                                .c_str());
    }
  }
#endif
  ++resolve_state.frame_index;
  aa_resolving.store(aa_enabled != 0.f && resolve_state.last_resolve_frame != UINT64_MAX && resolve_state.last_resolve_frame + 2u >= resolve_state.frame_index);
  auto* immediate_context = reinterpret_cast<ID3D11DeviceContext*>(queue->get_immediate_command_list()->get_native());
  if (resolve_state.frame_index >= 3u) {
    const std::uint64_t checked_frame = resolve_state.frame_index - 3u;
    const std::uint32_t check_slot = static_cast<std::uint32_t>(checked_frame % ViewPairing::SLOTS);
    if (view_pairing.copied_frame[check_slot] == checked_frame && view_pairing.resolved[check_slot]) {
      D3D11_MAPPED_SUBRESOURCE mapped = {};
      const HRESULT map_result = immediate_context->Map(view_pairing.staging[check_slot], 0u, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
      if (map_result == S_OK) {
        const auto* rows = static_cast<const float*>(mapped.pData);
        auto dot3 = [&](int a, int b) { return rows[a] * rows[b] + rows[4 + a] * rows[4 + b] + rows[8 + a] * rows[8 + b]; };
        const float w_length = dot3(3, 3);
        const float rendered_x = dot3(0, 3) / w_length * view_queue.render_width * 0.5f;
        const float rendered_y = -dot3(1, 3) / w_length * view_queue.render_height * 0.5f;
        immediate_context->Unmap(view_pairing.staging[check_slot], 0u);
        std::uint32_t rendered_position = VIEW_CANDIDATES;
        for (std::uint32_t i = 0u; i < view_pairing.candidate_count[check_slot] && rendered_position == VIEW_CANDIDATES; ++i) {
          const std::array<float, 2>& jitter = view_pairing.candidate_jitter[check_slot][i];
          if (std::abs(jitter[0] - rendered_x) < 0.02f && std::abs(jitter[1] - rendered_y) < 0.02f) {
            rendered_position = i;
          }
        }
        // Another view that reuses the scene depth without jitter can draw into it first; no Halton offset comes this
        // close to (0, 0), so its readback says nothing about the pairing.
        if (!std::isfinite(rendered_x) || !std::isfinite(rendered_y)
            || (std::abs(rendered_x) < 0.005f && std::abs(rendered_y) < 0.005f)) {
          ++view_pairing.unread;
        } else {
          if (rendered_position == view_pairing.used_position[check_slot]) {
            ++view_pairing.matches;
          } else {
            ++view_pairing.mismatches;
          }
          if (rendered_position != VIEW_CANDIDATES && rendered_position != view_pairing.position) {
            view_pairing.position = rendered_position;
            ++view_pairing.position_changes;
          }
        }
      } else {
        ++view_pairing.unread;
        if (map_result != DXGI_ERROR_WAS_STILL_DRAWING) {
          WarnOnce("cannot read back the view pairing sample; the view pairing keeps its last position", map_result);
        }
      }
      view_pairing.resolved[check_slot] = false;
    }
  }
  ResetMotionBatch();
  constexpr std::array<float, 4> CLEAR_COLOR = {0.f, 0.f, 0.f, 0.f};
  for (ID3D11RenderTargetView* mask : {resolve_state.character_mask_rtv, resolve_state.character_depth_rtv}) {
    if (mask != nullptr) {
      immediate_context->ClearRenderTargetView(mask, CLEAR_COLOR.data());
    }
  }
  if (resolve_state.character_motion_rtv != nullptr) {
    constexpr std::array<float, 4> MOTION_CLEAR_COLOR = {CHARACTER_MOTION_UNKNOWN, CHARACTER_MOTION_UNKNOWN, 0.f, 0.f};
    immediate_context->ClearRenderTargetView(resolve_state.character_motion_rtv, MOTION_CLEAR_COLOR.data());
  }
  resolve_state.draw_occurrences.clear();
  std::erase_if(resolve_state.buffer_uploads, [](const auto& entry) {
    const auto& [handle, uploads] = entry;
    return uploads.last + REWRITE_WINDOW < resolve_state.frame_index;
  });
  // This frame's static meshes become last frame's; the older records are emptied for reuse, and meshes they held
  // nothing for are dropped.
  std::swap(resolve_state.previous_static_objects, resolve_state.static_objects);
  for (auto entry = resolve_state.static_objects.begin(); entry != resolve_state.static_objects.end();) {
    auto& [mesh_key, objects] = *entry;
    if (objects.empty()) {
      entry = resolve_state.static_objects.erase(entry);
    } else {
      objects.clear();
      ++entry;
    }
  }
  // Constant rows not uploaded in the frame just drawn are dropped.
  std::erase_if(resolve_state.uploaded_constant_rows, [](const auto& entry) {
    const auto& [handle, constant_rows] = entry;
    return constant_rows.frame + 1u < resolve_state.frame_index;
  });
  // Draws held back in a frame without the first post pass are dropped.
  ClearRecordedDraws(false);
  // Draws not seen for two frames (meshes out of view, unloaded) give back their constant copies.
  for (auto entry = resolve_state.captured_constants.begin(); entry != resolve_state.captured_constants.end();) {
    auto& [draw_key, captured] = *entry;
    if (captured.frame == UINT64_MAX || captured.frame + 2u < resolve_state.frame_index) {
      ReleaseCapturedConstants(&captured);
      entry = resolve_state.captured_constants.erase(entry);
    } else {
      ++entry;
    }
  }
#ifndef NDEBUG
  // The counters cover 120 presents; with anti-aliasing off they are dropped unlogged.
  if (resolve_state.frame_index - resolve_state.last_logged_frame >= 120u) {
    resolve_state.last_logged_frame = resolve_state.frame_index;
    if (aa_enabled != 0.f) {
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac upscaling: last 120 frames: {} pass draws, {} resolves, host wait {:.2f} ms per resolve (max {:.2f}), {} empty-queue reuses, {} scene skips, "
                                        "max queue {} (at present {}), {} moving draws with motion, {} without, {} captured draws, {} particle draws replayed after the upscaler, view pairing {} match / {} mismatch / {} position changes (now {}) / {} unread",
                                        resolve_state.pass_draws, resolve_state.resolves,
                                        resolve_state.host_wait_milliseconds / std::max(resolve_state.resolves, 1u), resolve_state.host_wait_max_milliseconds,
                                        resolve_state.empty_queue_reuses, resolve_state.scene_skips,
                                        resolve_state.max_queue_size, resolve_state.max_present_queue_size,
                                        resolve_state.motion_draws, resolve_state.motion_fallbacks, resolve_state.captured_constants.size(), resolve_state.recorded_particle_draws,
                                        view_pairing.matches, view_pairing.mismatches, view_pairing.position_changes, view_pairing.position, view_pairing.unread)
                                .c_str());
      std::string skips;
      for (std::size_t index = 0u; index < resolve_state.skips.size(); ++index) {
        if (resolve_state.skips[index] != 0u) {
          skips += std::format("{}{} {}", (skips.empty() ? "" : "; "), resolve_state.skips[index], SKIP_INFO[index].text);
        }
      }
      reshade::log::message(reshade::log::level::info, std::format("batmanac skips, last 120 frames: {}", (skips.empty() ? "none" : skips)).c_str());
      const double camera_distance = std::sqrt(resolve_state.static_camera[0] * resolve_state.static_camera[0] + resolve_state.static_camera[1] * resolve_state.static_camera[1]
                                               + resolve_state.static_camera[2] * resolve_state.static_camera[2]);
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac static meshes, last 120 frames: {} seen moved ({} moved twice in a row), distance mean {:.4f} max {:.4f}, still within {:.4f}, camera {:.0f} from the origin; "
                                        "non-tessellated CPU-built draws: {} reaching capture, {} with last frame's positions",
                                        resolve_state.static_moves, resolve_state.static_routes,
                                        resolve_state.static_move_sum / std::max(resolve_state.static_moves, 1u), resolve_state.static_move_max,
                                        resolve_state.static_same_position, camera_distance, resolve_state.cpu_built_captures, resolve_state.cpu_built_with_history)
                                .c_str());
      std::size_t tessellated_pairs = 0u;
      std::uint64_t tessellated_bytes = 0u;
      std::uint64_t largest_pair_bytes = 0u;
      for (const auto& [draw_key, captured] : resolve_state.captured_constants) {
        if (captured.tessellated_positions[0] == nullptr) continue;
        const std::uint64_t pair_bytes = 2u * static_cast<std::uint64_t>(captured.tessellated_bytes);
        ++tessellated_pairs;
        tessellated_bytes += pair_bytes;
        largest_pair_bytes = std::max(largest_pair_bytes, pair_bytes);
      }
      constexpr double MIB = 1024.0 * 1024.0;
      const std::string fill = (resolve_state.tessellated_measures == 0u
                                    ? std::string("none read")
                                    : std::format("{} read, needed {:.0f}-{:.0f}% of a buffer", resolve_state.tessellated_measures,
                                                  resolve_state.tessellated_fill_min * 100.0, resolve_state.tessellated_fill_max * 100.0));
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac tessellated positions: {} pairs, {:.1f} MiB, largest pair {:.1f} MiB; statistics in the last 120 frames: {}",
                                        tessellated_pairs, tessellated_bytes / MIB, largest_pair_bytes / MIB, fill)
                                .c_str());
    }
    resolve_state.pass_draws = 0u;
    resolve_state.resolves = 0u;
    resolve_state.host_wait_milliseconds = 0.0;
    resolve_state.host_wait_max_milliseconds = 0.0;
    resolve_state.empty_queue_reuses = 0u;
    resolve_state.scene_skips = 0u;
    resolve_state.max_queue_size = 0u;
    view_pairing.matches = 0u;
    view_pairing.mismatches = 0u;
    view_pairing.position_changes = 0u;
    view_pairing.unread = 0u;
    resolve_state.max_present_queue_size = 0u;
    resolve_state.motion_draws = 0u;
    resolve_state.motion_fallbacks = 0u;
    resolve_state.recorded_particle_draws = 0u;
    resolve_state.skips = {};
    resolve_state.static_moves = 0u;
    resolve_state.static_routes = 0u;
    resolve_state.static_move_sum = 0.0;
    resolve_state.static_move_max = 0.0;
    resolve_state.cpu_built_captures = 0u;
    resolve_state.cpu_built_with_history = 0u;
    resolve_state.tessellated_measures = 0u;
    resolve_state.tessellated_fill_min = 0.0;
    resolve_state.tessellated_fill_max = 0.0;
  }
#endif

  const std::unique_lock lock(view_queue.mutex);
  view_queue.render_width = static_cast<float>(back_buffer_desc.texture.width);
  view_queue.render_height = static_cast<float>(back_buffer_desc.texture.height);
  resolve_state.max_present_queue_size = std::max(resolve_state.max_present_queue_size, view_queue.pending_views.size());
  // Frames without a resolve (menus, anti-aliasing off) leave views behind; keep at most a frame of lead.
  while (view_queue.pending_views.size() > 2u) {
    view_queue.pending_views.pop_front();
  }
}

static void Use(DWORD fdw_reason, ShaderInjectData* injection) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      shader_injection = injection;
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::register_event<reshade::addon_event::init_sampler>(OnInitSampler);
      reshade::register_event<reshade::addon_event::destroy_sampler>(OnDestroySampler);
      reshade::register_event<reshade::addon_event::push_descriptors>(OnPushDescriptors);
      reshade::register_event<reshade::addon_event::draw>(OnDraw);
      reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::register_event<reshade::addon_event::present>(OnPresent);
      reshade::register_event<reshade::addon_event::update_buffer_region>(OnUpdateBufferRegion);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::update_buffer_region>(OnUpdateBufferRegion);
      reshade::unregister_event<reshade::addon_event::present>(OnPresent);
      reshade::unregister_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::unregister_event<reshade::addon_event::draw>(OnDraw);
      reshade::unregister_event<reshade::addon_event::push_descriptors>(OnPushDescriptors);
      reshade::unregister_event<reshade::addon_event::destroy_sampler>(OnDestroySampler);
      reshade::unregister_event<reshade::addon_event::init_sampler>(OnInitSampler);
      reshade::unregister_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::unregister_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace batmanac::upscaling
