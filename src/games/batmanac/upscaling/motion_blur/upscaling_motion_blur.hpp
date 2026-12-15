/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string_view>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../../shared.h"
#include "../engine_offsets.hpp"
#include "../upscaling_types.hpp"
#include "../upscaling_state.hpp"
#include "../host_link.hpp"

namespace batmanac::upscaling {

// State of the motion blur that runs after the upscale: its three passes and their targets, created at the first
// blurred frame.
struct MotionBlurState {
  reshade::api::pipeline tile_max_pipeline = {0};
  reshade::api::pipeline neighbor_max_pipeline = {0};
  reshade::api::pipeline gather_pipeline = {0};
  // The longest blur half-vector of each tile and of each tile's 3x3 neighborhood, and the blurred upscaler output.
  ComputeTarget tile_max = {};
  ComputeTarget neighbor_max = {};
  ComputeTarget blurred = {};
  // Scene size that the targets were created for, 0 without targets.
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  // Wall-clock time when the previous resolve reached the composite. Empty before the device's first resolve.
  std::optional<std::chrono::steady_clock::time_point> previous_resolve_time;
  // Set when creating the passes or targets failed. Motion blur then stays off until the device is destroyed.
  bool failed = false;
};

static MotionBlurState motion_blur;

// Returns whether the game's motion blur is on (its launcher setting). Running the add-on's on top of it would blur the
// frame twice. Returns false before the engine hooks are installed.
[[nodiscard]] static bool GameMotionBlurOn() {
  return game_image != 0u && EngineField<std::uint32_t>(reinterpret_cast<const void*>(game_image), SYSTEM_SETTINGS_MOTION_BLUR_OFFSET) != 0u;
}

static void DestroyMotionBlurTargets(reshade::api::device* device) {
  for (ComputeTarget* target : {&motion_blur.tile_max, &motion_blur.neighbor_max, &motion_blur.blurred}) {
    DestroyComputeTarget(device, target);
  }
  motion_blur.width = 0u;
  motion_blur.height = 0u;
}

// Returns the upscaler output that the composite draws. Runs between the wait for the host's output and the composite.
// While Motion Blur is on and the history is valid (no blur across a camera cut), the output is blurred by the motion
// passed to the upscaler. Otherwise returns host_link.output_srv. Turning it off, or the game's motion blur being on,
// releases the targets.
// The passes use the input pass's layout and compute slots, which Resolve saves and restores.
[[nodiscard]] static ID3D11ShaderResourceView* MotionBlurredOutput(reshade::api::command_list* cmd_list, const UpscalingConstants& constants, bool history_valid) {
  auto* device = cmd_list->get_device();
  // Use the wall clock instead of the game's time. Slow motion then keeps its short streaks, and a hitch's long frame
  // is scaled down.
  const auto resolve_time = std::chrono::steady_clock::now();
  const double frame_seconds = (motion_blur.previous_resolve_time.has_value() ? std::chrono::duration<double>(resolve_time - *motion_blur.previous_resolve_time).count() : 0.0);
  motion_blur.previous_resolve_time = resolve_time;
  if (shader_injection->custom_motion_blur == 0.f || GameMotionBlurOn()) {
    if (motion_blur.blurred.resource.handle != 0u) {
      DestroyMotionBlurTargets(device);
    }
    return host_link.output_srv;
  }
  if (motion_blur.failed || !history_valid) return host_link.output_srv;
#ifndef NDEBUG
  // The debug views show the upscaler's inputs, so leave the image unblurred.
  if (shader_injection->custom_dlaa_debug_view != 0.f) return host_link.output_srv;
#endif

  auto turn_off = [&](std::string_view reason) {
    motion_blur.failed = true;
    DestroyMotionBlurTargets(device);
    reshade::log::message(reshade::log::level::warning, std::format("batmanac motion blur: {}; motion blur off until the device is recreated", reason).c_str());
    return host_link.output_srv;
  };
  if (motion_blur.gather_pipeline.handle == 0u) {
    auto create_pipeline = [&](const auto& code, reshade::api::pipeline* pipeline) {
      const reshade::api::shader_desc shader = {.code = code.data(), .code_size = code.size()};
      const reshade::api::pipeline_subobject subobject = {
          .type = reshade::api::pipeline_subobject_type::compute_shader, .count = 1u, .data = const_cast<reshade::api::shader_desc*>(&shader)};
      return device->create_pipeline(resolve_state.layout, 1u, &subobject, pipeline);
    };
    if (!create_pipeline(__upscaling_motion_blur_tile_max, &motion_blur.tile_max_pipeline)
        || !create_pipeline(__upscaling_motion_blur_neighbor_max, &motion_blur.neighbor_max_pipeline)
        || !create_pipeline(__upscaling_motion_blur_gather, &motion_blur.gather_pipeline)) {
      return turn_off("cannot create the motion blur passes");
    }
  }

  // Scale with the height to keep the same blur reach at every resolution.
  const auto tile_size = std::clamp(static_cast<std::uint32_t>(std::lround(static_cast<double>(resolve_state.height) / 54.0)), 8u, 80u);
  const std::uint32_t tiles_x = (resolve_state.width + tile_size - 1u) / tile_size;
  const std::uint32_t tiles_y = (resolve_state.height + tile_size - 1u) / tile_size;
  if (motion_blur.width != resolve_state.width || motion_blur.height != resolve_state.height) {
    DestroyMotionBlurTargets(device);
    auto create_target = [&](ComputeTarget* target, std::uint32_t width, std::uint32_t height, reshade::api::format format) {
      const reshade::api::resource_desc target_desc(width, height, 1u, 1u, format, 1u, reshade::api::memory_heap::gpu_only,
                                                    reshade::api::resource_usage::shader_resource | reshade::api::resource_usage::unordered_access);
      return device->create_resource(target_desc, nullptr, reshade::api::resource_usage::shader_resource, &target->resource)
             && device->create_resource_view(target->resource, reshade::api::resource_usage::shader_resource, reshade::api::resource_view_desc(format), &target->srv)
             && device->create_resource_view(target->resource, reshade::api::resource_usage::unordered_access, reshade::api::resource_view_desc(format), &target->uav);
    };
    if (!create_target(&motion_blur.tile_max, tiles_x, tiles_y, reshade::api::format::r16g16_float)
        || !create_target(&motion_blur.neighbor_max, tiles_x, tiles_y, reshade::api::format::r16g16_float)
        || !create_target(&motion_blur.blurred, resolve_state.width, resolve_state.height, reshade::api::format::r16g16b16a16_float)) {
      return turn_off("cannot create the motion blur textures");
    }
    motion_blur.width = resolve_state.width;
    motion_blur.height = resolve_state.height;
  }

  UpscalingConstants blur_constants = constants;
  blur_constants.motion_blur_tile_size = static_cast<float>(tile_size);
  blur_constants.motion_blur_fps_scale = static_cast<float>(frame_seconds > 0.0 ? std::clamp((1.0 / 30.0) / frame_seconds, 0.5, 5.0) : 1.0);
  cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 2u, 0u, sizeof(UpscalingConstants) / sizeof(std::uint32_t), &blur_constants);
  cmd_list->push_constants(reshade::api::shader_stage::compute, resolve_state.layout, 3u, 0u, sizeof(ShaderInjectData) / sizeof(std::uint32_t), shader_injection);
  // Bind the output before the inputs. D3D11 does not bind an input view of a texture that is still bound as an output.
  auto run_pass = [&](reshade::api::pipeline pipeline, std::span<const reshade::api::resource_view> inputs, const ComputeTarget& output, std::uint32_t groups_x, std::uint32_t groups_y) {
    cmd_list->bind_pipeline(reshade::api::pipeline_stage::all_compute, pipeline);
    cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 1u,
                               {.count = 1u, .type = reshade::api::descriptor_type::unordered_access_view, .descriptors = &output.uav});
    cmd_list->push_descriptors(reshade::api::shader_stage::compute, resolve_state.layout, 0u,
                               {.count = static_cast<std::uint32_t>(inputs.size()), .type = reshade::api::descriptor_type::shader_resource_view, .descriptors = inputs.data()});
    cmd_list->dispatch(groups_x, groups_y, 1u);
  };
  const reshade::api::resource_view motion_vectors = {reinterpret_cast<std::uintptr_t>(host_link.motion_vector_srv)};
  const reshade::api::resource_view depth = {reinterpret_cast<std::uintptr_t>(host_link.depth_srv)};
  run_pass(motion_blur.tile_max_pipeline, std::array{reshade::api::resource_view{0u}, motion_vectors, depth}, motion_blur.tile_max, tiles_x, tiles_y);
  run_pass(motion_blur.neighbor_max_pipeline, std::array{motion_blur.tile_max.srv}, motion_blur.neighbor_max, (tiles_x + 7u) / 8u, (tiles_y + 7u) / 8u);
  run_pass(motion_blur.gather_pipeline, std::array{reshade::api::resource_view{reinterpret_cast<std::uintptr_t>(host_link.output_srv)}, motion_vectors, depth, motion_blur.neighbor_max.srv},
           motion_blur.blurred, (resolve_state.width + 7u) / 8u, (resolve_state.height + 7u) / 8u);
  // Unbind the output, because the composite reads the blurred target as a pixel shader input.
  ID3D11UnorderedAccessView* const no_unordered_access = nullptr;
  reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native())->CSSetUnorderedAccessViews(0u, 1u, &no_unordered_access, nullptr);
  return reinterpret_cast<ID3D11ShaderResourceView*>(motion_blur.blurred.srv.handle);
}

}  // namespace batmanac::upscaling
