/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <d3d11_1.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../shared.h"

namespace batmanac::depth_of_field {

using Microsoft::WRL::ComPtr;

// Same as the shaders' BOKEH_TILE_SIZE and BOKEH_MIP_COUNT.
constexpr UINT TILE_SIZE = 16u;
constexpr UINT MIP_COUNT = 4u;
// Compute slots that the passes bind. They are saved and restored around them.
constexpr UINT RESOURCE_SLOTS = 4u;
constexpr UINT UNORDERED_ACCESS_SLOTS = MIP_COUNT * 2u;
// Pixel shader slots that the stock tonemap pass leaves unused. They hold the far layer, the near layer, the tiles and
// their sampler.
constexpr UINT TONEMAP_RESOURCE_SLOT = 4u;
constexpr UINT TONEMAP_RESOURCE_COUNT = 3u;
constexpr UINT TONEMAP_SAMPLER_SLOT = 4u;
// DispatchIndirect's group counts in x, y and z.
constexpr UINT DISPATCH_ARGUMENT_COUNT = 3u;
// ShaderInjectData padded to whole constant buffer rows.
constexpr UINT INJECTION_BYTES = (sizeof(ShaderInjectData) + 15u) & ~15u;

// A texture that one pass writes and later ones read. The views keep it alive.
struct Target {
  ComPtr<ID3D11ShaderResourceView> srv;
  std::array<ComPtr<ID3D11UnorderedAccessView>, MIP_COUNT> mip_uavs;
};

// Everything that the passes create, at the first draw with the bokeh on.
struct Objects {
  ComPtr<ID3D11ComputeShader> tiles_shader;
  ComPtr<ID3D11ComputeShader> dilate_horizontal_shader;
  ComPtr<ID3D11ComputeShader> dilate_vertical_shader;
  ComPtr<ID3D11ComputeShader> prefilter_far_shader;
  ComPtr<ID3D11ComputeShader> prefilter_near_shader;
  ComPtr<ID3D11ComputeShader> far_shader;
  ComPtr<ID3D11ComputeShader> near_shader;
  ComPtr<ID3D11ComputeShader> smooth_shader;
  ComPtr<ID3D11SamplerState> clamp_sampler;
  ComPtr<ID3D11Buffer> injection_constants;
  // Group counts of the half-resolution passes. The tile pass sets them when any tile is blurred.
  ComPtr<ID3D11Buffer> dispatch_arguments;
  ComPtr<ID3D11UnorderedAccessView> dispatch_arguments_uav;
  // Range marker that Nsight shows around the passes. Null when the context does not support it.
  ComPtr<ID3DUserDefinedAnnotation> annotation;

  // Largest and smallest near and far radius per tile. The dilation writes to the other target and back.
  Target tiles;
  Target dilated_tiles;
  // Half-resolution layers: prefiltered with their mips, the squared blur of those, and blurred. The smoothing pass
  // writes the final layers over mip 0 of the prefiltered ones, which nothing reads after the gathers.
  Target near_prefiltered;
  Target far_prefiltered;
  Target near_squared_blur;
  Target far_squared_blur;
  Target near_blurred;
  Target far_blurred;
  // Scene size that the targets were created for, 0 without targets.
  UINT width = 0u;
  UINT height = 0u;
};

// Render thread only, except failed, which the settings read.
struct State {
  Objects objects;
  // Device that the objects, or the failure, belong to. Only compared.
  ID3D11Device* device = nullptr;
  // Pixel shader bindings that the bokeh inputs replace during the tonemap draw.
  std::array<ComPtr<ID3D11ShaderResourceView>, TONEMAP_RESOURCE_COUNT> saved_tonemap_resources;
  ComPtr<ID3D11SamplerState> saved_tonemap_sampler;
  // Set when creating an object failed. The stock depth of field is then used until the device is destroyed.
  std::atomic<bool> failed = false;
};

static State state;
static ShaderInjectData* shader_injection = nullptr;

// Returns whether Mode is Bokeh and nothing forces the stock depth of field.
[[nodiscard]] static bool IsBokehSelected() {
  return shader_injection->custom_dof_mode != 0.f && shader_injection->tone_map_type != 0.f && !state.failed.load();
}

// Releases the objects and leaves the stock depth of field on until the device is recreated. Returns false.
static bool TurnOff(const char* reason, HRESULT result) {
  state.objects = {};
  state.failed = true;
  reshade::log::message(
      reshade::log::level::warning,
      std::format("batmanac depth of field: {} (0x{:08X}); the game's depth of field until the device is recreated", reason, static_cast<std::uint32_t>(result)).c_str());
  return false;
}

// Creates the missing objects, and the targets when the scene size changed. Turns the bokeh off on a failure.
[[nodiscard]] static bool CreateObjects(ID3D11Device* device, ID3D11DeviceContext* context, UINT width, UINT height) {
  Objects& objects = state.objects;
  if (objects.width == width && objects.height == height) return true;

  // Store the first failed creation. Later creations are skipped.
  HRESULT result = S_OK;
  const char* failed_object = nullptr;
  auto created = [&](HRESULT creation, const char* object) {
    if (SUCCEEDED(creation)) return true;
    result = creation;
    failed_object = object;
    return false;
  };
  auto create_shader = [&](std::span<const std::uint8_t> code, ComPtr<ID3D11ComputeShader>* shader, const char* object) {
    return created(device->CreateComputeShader(code.data(), code.size(), nullptr, shader->ReleaseAndGetAddressOf()), object);
  };
  auto create_target = [&](Target* target, UINT target_width, UINT target_height, UINT mips, DXGI_FORMAT format, const char* object) {
    const D3D11_TEXTURE2D_DESC texture_desc = {.Width = target_width,
                                               .Height = target_height,
                                               .MipLevels = mips,
                                               .ArraySize = 1u,
                                               .Format = format,
                                               .SampleDesc = {.Count = 1u},
                                               .Usage = D3D11_USAGE_DEFAULT,
                                               .BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS};
    ComPtr<ID3D11Texture2D> texture;
    if (!created(device->CreateTexture2D(&texture_desc, nullptr, &texture), object)) return false;
    if (!created(device->CreateShaderResourceView(texture.Get(), nullptr, target->srv.ReleaseAndGetAddressOf()), object)) return false;
    for (UINT mip = 0u; mip < mips; ++mip) {
      const D3D11_UNORDERED_ACCESS_VIEW_DESC uav_desc = {.Format = format, .ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D, .Texture2D = {.MipSlice = mip}};
      if (!created(device->CreateUnorderedAccessView(texture.Get(), &uav_desc, target->mip_uavs[mip].ReleaseAndGetAddressOf()), object)) return false;
    }
    return true;
  };
  auto create_shared_objects = [&]() {
    if (!create_shader(__bokeh_dof_tiles, &objects.tiles_shader, "tile shader")) return false;
    if (!create_shader(__bokeh_dof_dilate_horizontal, &objects.dilate_horizontal_shader, "horizontal dilation shader")) return false;
    if (!create_shader(__bokeh_dof_dilate_vertical, &objects.dilate_vertical_shader, "vertical dilation shader")) return false;
    if (!create_shader(__bokeh_dof_prefilter_far, &objects.prefilter_far_shader, "far prefilter shader")) return false;
    if (!create_shader(__bokeh_dof_prefilter_near, &objects.prefilter_near_shader, "near prefilter shader")) return false;
    if (!create_shader(__bokeh_dof_far, &objects.far_shader, "far gather shader")) return false;
    if (!create_shader(__bokeh_dof_near, &objects.near_shader, "near gather shader")) return false;
    if (!create_shader(__bokeh_dof_smooth, &objects.smooth_shader, "smoothing shader")) return false;
    const D3D11_SAMPLER_DESC sampler_desc = {.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                                             .AddressU = D3D11_TEXTURE_ADDRESS_CLAMP,
                                             .AddressV = D3D11_TEXTURE_ADDRESS_CLAMP,
                                             .AddressW = D3D11_TEXTURE_ADDRESS_CLAMP,
                                             .ComparisonFunc = D3D11_COMPARISON_NEVER,
                                             .MaxLOD = D3D11_FLOAT32_MAX};
    if (!created(device->CreateSamplerState(&sampler_desc, objects.clamp_sampler.ReleaseAndGetAddressOf()), "sampler")) return false;
    const D3D11_BUFFER_DESC constants_desc = {.ByteWidth = INJECTION_BYTES, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
    if (!created(device->CreateBuffer(&constants_desc, nullptr, objects.injection_constants.ReleaseAndGetAddressOf()), "settings buffer")) return false;
    const D3D11_BUFFER_DESC arguments_desc = {.ByteWidth = DISPATCH_ARGUMENT_COUNT * sizeof(UINT),
                                              .Usage = D3D11_USAGE_DEFAULT,
                                              .BindFlags = D3D11_BIND_UNORDERED_ACCESS,
                                              .MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS};
    if (!created(device->CreateBuffer(&arguments_desc, nullptr, objects.dispatch_arguments.ReleaseAndGetAddressOf()), "indirect argument buffer")) return false;
    const D3D11_UNORDERED_ACCESS_VIEW_DESC arguments_uav_desc = {.Format = DXGI_FORMAT_R32_UINT,
                                                                 .ViewDimension = D3D11_UAV_DIMENSION_BUFFER,
                                                                 .Buffer = {.NumElements = DISPATCH_ARGUMENT_COUNT}};
    if (!created(device->CreateUnorderedAccessView(objects.dispatch_arguments.Get(), &arguments_uav_desc, objects.dispatch_arguments_uav.ReleaseAndGetAddressOf()),
                 "indirect argument view")) return false;
    if (FAILED(context->QueryInterface(IID_PPV_ARGS(objects.annotation.ReleaseAndGetAddressOf())))) {
      reshade::log::message(reshade::log::level::info, "batmanac depth of field: the device context has no annotation interface; no Nsight range");
    }
    return true;
  };
  auto create_targets = [&]() {
    const UINT tiles_x = (width + TILE_SIZE - 1u) / TILE_SIZE;
    const UINT tiles_y = (height + TILE_SIZE - 1u) / TILE_SIZE;
    // Whole tiles, so that every mip divides evenly. Past the scene's border, the passes repeat its last pixels.
    const UINT half_width = tiles_x * TILE_SIZE / 2u;
    const UINT half_height = tiles_y * TILE_SIZE / 2u;
    return create_target(&objects.tiles, tiles_x, tiles_y, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, "tile texture")
           && create_target(&objects.dilated_tiles, tiles_x, tiles_y, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, "dilated tile texture")
           && create_target(&objects.near_prefiltered, half_width, half_height, MIP_COUNT, DXGI_FORMAT_R16G16B16A16_FLOAT, "near prefilter texture")
           && create_target(&objects.far_prefiltered, half_width, half_height, MIP_COUNT, DXGI_FORMAT_R16G16B16A16_FLOAT, "far prefilter texture")
           && create_target(&objects.near_squared_blur, half_width, half_height, MIP_COUNT, DXGI_FORMAT_R16_FLOAT, "near squared blur texture")
           && create_target(&objects.far_squared_blur, half_width, half_height, MIP_COUNT, DXGI_FORMAT_R16_FLOAT, "far squared blur texture")
           && create_target(&objects.near_blurred, half_width, half_height, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, "near layer texture")
           && create_target(&objects.far_blurred, half_width, half_height, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, "far layer texture");
  };

  if ((objects.tiles_shader != nullptr || create_shared_objects()) && create_targets()) {
    objects.width = width;
    objects.height = height;
    return true;
  }
  return TurnOff(std::format("cannot create the {}", failed_object).c_str(), result);
}

// Runs the bokeh passes on the scene and constant buffers bound for the tonemap draw, then binds their output for it.
// Returns whether the draw composites the bokeh.
[[nodiscard]] static bool RenderBokeh(ID3D11DeviceContext* context) {
  ComPtr<ID3D11Device> device;
  context->GetDevice(&device);
  state.device = device.Get();
  ComPtr<ID3D11ShaderResourceView> scene_srv;
  context->PSGetShaderResources(0u, 1u, &scene_srv);
  if (scene_srv == nullptr) return TurnOff("the tonemap pass has no scene texture", S_OK);
  ComPtr<ID3D11Resource> scene_resource;
  scene_srv->GetResource(&scene_resource);
  ComPtr<ID3D11Texture2D> scene_texture;
  if (const HRESULT result = scene_resource.As(&scene_texture); FAILED(result)) return TurnOff("the tonemap pass's scene is not a 2D texture", result);
  D3D11_TEXTURE2D_DESC scene_desc = {};
  scene_texture->GetDesc(&scene_desc);
  // With a screen percentage below 100, the game draws only a corner of the scene texture.
  UINT viewport_count = 1u;
  D3D11_VIEWPORT viewport = {};
  context->RSGetViewports(&viewport_count, &viewport);
  const bool covers_scene = viewport.TopLeftX == 0.f && viewport.TopLeftY == 0.f && viewport.Width == static_cast<float>(scene_desc.Width)
                            && viewport.Height == static_cast<float>(scene_desc.Height);
  if (!covers_scene) return false;
  if (!CreateObjects(device.Get(), context, scene_desc.Width, scene_desc.Height)) return false;
  const Objects& objects = state.objects;

  std::array<std::byte, INJECTION_BYTES> injection = {};
  std::memcpy(injection.data(), shader_injection, sizeof(ShaderInjectData));
  context->UpdateSubresource(objects.injection_constants.Get(), 0u, nullptr, injection.data(), 0u, 0u);
  const UINT tiles_x = (scene_desc.Width + TILE_SIZE - 1u) / TILE_SIZE;
  const UINT tiles_y = (scene_desc.Height + TILE_SIZE - 1u) / TILE_SIZE;
  // One group per tile. The tile pass replaces the 0 with the tiles per row when any tile is blurred.
  const std::array<UINT, DISPATCH_ARGUMENT_COUNT> no_groups = {0u, tiles_y, 1u};
  context->UpdateSubresource(objects.dispatch_arguments.Get(), 0u, nullptr, no_groups.data(), 0u, 0u);

  ComPtr<ID3D11ComputeShader> saved_shader;
  context->CSGetShader(&saved_shader, nullptr, nullptr);
  std::array<ComPtr<ID3D11ShaderResourceView>, RESOURCE_SLOTS> saved_resources;
  context->CSGetShaderResources(0u, RESOURCE_SLOTS, saved_resources.front().GetAddressOf());
  std::array<ComPtr<ID3D11UnorderedAccessView>, UNORDERED_ACCESS_SLOTS> saved_unordered_accesses;
  context->CSGetUnorderedAccessViews(0u, UNORDERED_ACCESS_SLOTS, saved_unordered_accesses.front().GetAddressOf());
  // The stock buffers with the focus (b0) and the depth terms (b2), and the settings (b13).
  constexpr std::array<UINT, 3> CONSTANT_SLOTS = {0u, 2u, 13u};
  std::array<ComPtr<ID3D11Buffer>, CONSTANT_SLOTS.size()> saved_constants;
  std::array<ComPtr<ID3D11Buffer>, CONSTANT_SLOTS.size()> constants;
  context->PSGetConstantBuffers(0u, 1u, &constants[0]);
  context->PSGetConstantBuffers(2u, 1u, &constants[1]);
  constants[2] = objects.injection_constants;
  for (std::size_t index = 0u; index < CONSTANT_SLOTS.size(); ++index) {
    context->CSGetConstantBuffers(CONSTANT_SLOTS[index], 1u, &saved_constants[index]);
    context->CSSetConstantBuffers(CONSTANT_SLOTS[index], 1u, constants[index].GetAddressOf());
  }
  ComPtr<ID3D11SamplerState> saved_sampler;
  context->CSGetSamplers(0u, 1u, &saved_sampler);
  context->CSSetSamplers(0u, 1u, objects.clamp_sampler.GetAddressOf());

  // Unbinds the last pass's inputs before binding the outputs, since one target can be both. D3D11 does not bind a
  // texture as an input while it is bound as an output.
  auto set_pass = [&](const ComPtr<ID3D11ComputeShader>& shader, const std::array<ID3D11ShaderResourceView*, RESOURCE_SLOTS>& inputs,
                      const std::array<ID3D11UnorderedAccessView*, UNORDERED_ACCESS_SLOTS>& outputs) {
    constexpr std::array<ID3D11ShaderResourceView*, RESOURCE_SLOTS> NO_INPUTS = {};
    context->CSSetShaderResources(0u, RESOURCE_SLOTS, NO_INPUTS.data());
    context->CSSetUnorderedAccessViews(0u, UNORDERED_ACCESS_SLOTS, outputs.data(), nullptr);
    context->CSSetShaderResources(0u, RESOURCE_SLOTS, inputs.data());
    context->CSSetShader(shader.Get(), nullptr, 0u);
  };
  if (objects.annotation != nullptr) {
    objects.annotation->BeginEvent(L"Bokeh Depth of Field");
  }
  ID3D11ShaderResourceView* const tiles_srv = objects.tiles.srv.Get();
  set_pass(objects.tiles_shader, {scene_srv.Get()}, {objects.tiles.mip_uavs[0].Get(), objects.dispatch_arguments_uav.Get()});
  context->Dispatch((tiles_x + 7u) / 8u, (tiles_y + 7u) / 8u, 1u);
  set_pass(objects.dilate_horizontal_shader, {tiles_srv}, {objects.dilated_tiles.mip_uavs[0].Get()});
  context->Dispatch((tiles_x + 7u) / 8u, (tiles_y + 7u) / 8u, 1u);
  set_pass(objects.dilate_vertical_shader, {objects.dilated_tiles.srv.Get()}, {objects.tiles.mip_uavs[0].Get()});
  context->Dispatch((tiles_x + 7u) / 8u, (tiles_y + 7u) / 8u, 1u);

  ID3D11Buffer* const arguments = objects.dispatch_arguments.Get();
  std::array<ID3D11UnorderedAccessView*, UNORDERED_ACCESS_SLOTS> far_outputs = {};
  std::array<ID3D11UnorderedAccessView*, UNORDERED_ACCESS_SLOTS> near_outputs = {};
  for (std::size_t mip = 0u; mip < MIP_COUNT; ++mip) {
    far_outputs[mip] = objects.far_prefiltered.mip_uavs[mip].Get();
    far_outputs[MIP_COUNT + mip] = objects.far_squared_blur.mip_uavs[mip].Get();
    near_outputs[mip] = objects.near_prefiltered.mip_uavs[mip].Get();
    near_outputs[MIP_COUNT + mip] = objects.near_squared_blur.mip_uavs[mip].Get();
  }
  set_pass(objects.prefilter_far_shader, {scene_srv.Get(), tiles_srv}, far_outputs);
  context->DispatchIndirect(arguments, 0u);
  set_pass(objects.prefilter_near_shader, {scene_srv.Get(), tiles_srv}, near_outputs);
  context->DispatchIndirect(arguments, 0u);
  set_pass(objects.far_shader, {scene_srv.Get(), objects.far_prefiltered.srv.Get(), tiles_srv, objects.far_squared_blur.srv.Get()}, {objects.far_blurred.mip_uavs[0].Get()});
  context->DispatchIndirect(arguments, 0u);
  set_pass(objects.near_shader, {scene_srv.Get(), objects.near_prefiltered.srv.Get(), tiles_srv, objects.near_squared_blur.srv.Get()}, {objects.near_blurred.mip_uavs[0].Get()});
  context->DispatchIndirect(arguments, 0u);
  set_pass(objects.smooth_shader, {scene_srv.Get(), objects.far_blurred.srv.Get(), tiles_srv, objects.near_blurred.srv.Get()},
           {objects.far_prefiltered.mip_uavs[0].Get(), objects.near_prefiltered.mip_uavs[0].Get()});
  context->DispatchIndirect(arguments, 0u);
  set_pass(saved_shader, {}, {});
  if (objects.annotation != nullptr) {
    objects.annotation->EndEvent();
  }

  std::array<UINT, UNORDERED_ACCESS_SLOTS> keep_counters = {};
  keep_counters.fill(UINT_MAX);
  context->CSSetUnorderedAccessViews(0u, UNORDERED_ACCESS_SLOTS, saved_unordered_accesses.front().GetAddressOf(), keep_counters.data());
  context->CSSetShaderResources(0u, RESOURCE_SLOTS, saved_resources.front().GetAddressOf());
  for (std::size_t index = 0u; index < CONSTANT_SLOTS.size(); ++index) {
    context->CSSetConstantBuffers(CONSTANT_SLOTS[index], 1u, saved_constants[index].GetAddressOf());
  }
  context->CSSetSamplers(0u, 1u, saved_sampler.GetAddressOf());

  context->PSGetShaderResources(TONEMAP_RESOURCE_SLOT, TONEMAP_RESOURCE_COUNT, state.saved_tonemap_resources.front().GetAddressOf());
  context->PSGetSamplers(TONEMAP_SAMPLER_SLOT, 1u, state.saved_tonemap_sampler.GetAddressOf());
  const std::array<ID3D11ShaderResourceView*, TONEMAP_RESOURCE_COUNT> tonemap_resources = {objects.far_prefiltered.srv.Get(), objects.near_prefiltered.srv.Get(), tiles_srv};
  context->PSSetShaderResources(TONEMAP_RESOURCE_SLOT, TONEMAP_RESOURCE_COUNT, tonemap_resources.data());
  context->PSSetSamplers(TONEMAP_SAMPLER_SLOT, 1u, objects.clamp_sampler.GetAddressOf());
  return true;
}

// Before the stock blur's last pass. Its alpha then leaves the depth of field to the tonemap pass.
static bool OnBlurDraw([[maybe_unused]] reshade::api::command_list* cmd_list) {
  shader_injection->custom_dof_bokeh = (IsBokehSelected() ? 1.f : 0.f);
  return true;
}

// Runs before the settings are pushed for the draw, so the tonemap shader reads the custom_dof_bokeh set here.
static bool OnTonemapDraw(reshade::api::command_list* cmd_list) {
  shader_injection->custom_dof_bokeh = 0.f;
  if (IsBokehSelected()) {
    if (RenderBokeh(reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native()))) {
      shader_injection->custom_dof_bokeh = 1.f;
    }
  } else if (state.objects.tiles_shader != nullptr) {
    state.objects = {};
  }
  return true;
}

// Restores the pixel shader bindings that the bokeh inputs replaced.
static void OnTonemapDrawn(reshade::api::command_list* cmd_list) {
  if (shader_injection->custom_dof_bokeh == 0.f) return;
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  context->PSSetShaderResources(TONEMAP_RESOURCE_SLOT, TONEMAP_RESOURCE_COUNT, state.saved_tonemap_resources.front().GetAddressOf());
  context->PSSetSamplers(TONEMAP_SAMPLER_SLOT, 1u, state.saved_tonemap_sampler.GetAddressOf());
  state.saved_tonemap_resources = {};
  state.saved_tonemap_sampler.Reset();
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (reinterpret_cast<ID3D11Device*>(device->get_native()) != state.device) return;
  state.objects = {};
  state.device = nullptr;
  // The next device tries again.
  state.failed = false;
}

static void Use(DWORD fdw_reason, ShaderInjectData* injection) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      shader_injection = injection;
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      break;
  }
}

}  // namespace batmanac::depth_of_field
