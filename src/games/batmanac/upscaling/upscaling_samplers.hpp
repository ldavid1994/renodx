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
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <mutex>
#include <ranges>
#include <shared_mutex>
#include <span>

#include <include/reshade.hpp>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_mesh_draws.hpp"

namespace batmanac::upscaling {

// The tracked device's immediate context as a queue, from its init_command_queue.
static std::atomic<reshade::api::command_queue*> game_queue = nullptr;
// The game device, which is the one held by the engine RHI when ReShade reports it. The upscaler ignores other devices.
static std::atomic<reshade::api::device*> game_device = nullptr;

static void ReleaseTwinBindings() {
  for (TwinBinding& binding : twin_bindings) {
    if (binding.game_sampler != nullptr) {
      binding.game_sampler->Release();
    }
    binding = {};
  }
}

// Replaces the twins that the add-on bound with the game samplers they stand for, slot by slot from slot 0. The
// samplers are referenced on input and output. Returns the swapped slots, one bit each.
[[nodiscard]] static std::uint32_t SwapTwinsForGameSamplers(std::span<ID3D11SamplerState*> samplers) {
  std::uint32_t swapped_slots = 0u;
  for (std::size_t slot = 0u; slot < samplers.size(); ++slot) {
    const TwinBinding& binding = twin_bindings[slot];
    if (samplers[slot] == nullptr || samplers[slot] != binding.twin) continue;
    binding.game_sampler->AddRef();
    samplers[slot]->Release();
    samplers[slot] = binding.game_sampler;
    swapped_slots |= 1u << slot;
  }
  return swapped_slots;
}

// Twins are bound only while the upscaler accumulates: anti-aliasing is on, a scene render is running and the frame has
// not attempted its upscale yet. Draws after the attempt, successful or not, keep the stock LOD. So do the HUD and
// other draws outside FSceneRenderer::Render.
[[nodiscard]] static bool BindsBiasedSamplers() {
  if (aa_enabled == 0.f || !aa_resolving.load() || render_bracket.render == SceneRender::NONE
      || resolve_state.last_attempt_frame == resolve_state.player_render) return false;
  return true;
}

// Restores the game samplers in slots that the engine does not set again after the twins are no longer needed.
static void RestoreGameSamplers(ID3D11DeviceContext* context) {
  if (std::ranges::all_of(twin_bindings, [](const TwinBinding& binding) { return binding.game_sampler == nullptr; })) return;
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> bound = {};
  context->PSGetSamplers(0u, static_cast<UINT>(bound.size()), bound.data());
  if (SwapTwinsForGameSamplers(bound) != 0u) {
    context->PSSetSamplers(0u, static_cast<UINT>(bound.size()), bound.data());
  }
  for (ID3D11SamplerState* sampler : bound) {
    if (sampler != nullptr) {
      sampler->Release();
    }
  }
  ReleaseTwinBindings();
}

// BatmanAC.exe's FMaterialPixelShaderParameters::Set(shader, material render context, view), __thiscall, ret 0Ch. It
// binds the material's textures and sets its constants. The 2D textures are bound in SetShader, which only Set calls.
// The context's first field is the material render proxy.
using MaterialPixelSetFunction = std::uintptr_t(__fastcall*)(void*, void*, void*, void*, void*);
static MaterialPixelSetFunction material_pixel_set_trampoline = nullptr;
// The Set running on this thread: none (or outside BindsBiasedSamplers()), a material whose textures get the twins, or
// a material named in UNBIASED_MATERIAL_NAMES.
enum class MaterialPixelSet : std::uint8_t {
  NONE,
  BIASED,
  UNBIASED_MATERIAL
};
static thread_local MaterialPixelSet material_pixel_set = MaterialPixelSet::NONE;
static std::atomic<bool> forwarding_chain_logged = false;

// Returns whether a material render proxy draws the museum display glass. It looks for an unnumbered object named in
// UNBIASED_MATERIAL_NAMES among the proxy's material objects. For an instance, it also walks up the parents through
// each parent's render proxy, which the engine gets with the instance resource's selected and hovered flags.
// A chain of MAX_FORWARDING_PROXIES forwards or instances is logged once and matches nothing.
[[nodiscard]] static bool DrawsMuseumGlass(const void* proxy) {
  for (std::size_t instance_level = 0u; instance_level < MAX_FORWARDING_PROXIES; ++instance_level) {
    const ProxyMaterialObjects material = MaterialObjectsOf(proxy);
    if (material.forwards_exhausted) break;
    for (const void* object : material.objects) {
      if (object == nullptr || EngineField<std::int32_t>(object, OBJECT_NAME_NUMBER_FIELD) != 0) continue;
      const auto name_index = EngineField<std::int32_t>(object, OBJECT_NAME_INDEX_FIELD);
      if (std::ranges::any_of(UNBIASED_MATERIAL_NAMES, [&](std::size_t name) { return matched_name_indices[name].load() == name_index; })) return true;
    }
    // A material, or another kind of proxy, ends the chain.
    const auto& [parent, instance] = material.objects;
    if (parent == nullptr || instance == nullptr) return false;
    const auto get_render_proxy = EngineField<GetRenderProxyFunction>(EngineField<const void*>(parent, VTABLE_FIELD), GET_RENDER_PROXY_SLOT);
    proxy = get_render_proxy(parent, EngineField<std::uint32_t>(material.instance_proxy, MATERIAL_INSTANCE_SELECTED_FIELD),
                             EngineField<std::uint32_t>(material.instance_proxy, MATERIAL_INSTANCE_HOVERED_FIELD));
  }
  if (!forwarding_chain_logged.exchange(true)) {
    RunAtBoundary("out of memory in the material chain walk", [&]() {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: a material proxy chain reaches {} forwarding proxies or instances; its material keeps the texture LOD "
                                        "bias and gets no glass depth",
                                        MAX_FORWARDING_PROXIES)
                                .c_str());
    });
    // The chain is longer than any known one.
    assert(false && "material proxy chain longer than the ones read, see ReShade.log");
  }
  return false;
}

static std::uintptr_t __fastcall OnMaterialPixelSet(void* parameters, void* edx, void* shader, void* context, void* view) {
  MaterialPixelSet set = MaterialPixelSet::NONE;
  if (BindsBiasedSamplers()) {
    set = (DrawsMuseumGlass(EngineField<const void*>(context, RENDER_CONTEXT_PROXY_FIELD)) ? MaterialPixelSet::UNBIASED_MATERIAL : MaterialPixelSet::BIASED);
  }
  const MaterialPixelSet outer_set = material_pixel_set;
  material_pixel_set = set;
  const std::uintptr_t result = material_pixel_set_trampoline(parameters, edx, shader, context, view);
  material_pixel_set = outer_set;
  return result;
}
// Set while a material texture bind that gets the twins runs on this thread. OnPushDescriptors runs inside it.
static thread_local bool binding_biased_material_texture = false;

static std::uintptr_t __fastcall OnSetPixelTexture(void* rhi, void* edx, void* shader, void* texture_index, void* sampler_index, void* sampler, void* texture,
                                                   void* mip_bias, void* largest_mip, void* smallest_mip, void* force_linear_min_filter) {
  const std::uint32_t return_offset = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image);
  const bool material_texture = std::ranges::find(MATERIAL_TEXTURE_BIND_RETURN_OFFSETS, return_offset) != MATERIAL_TEXTURE_BIND_RETURN_OFFSETS.end();
  binding_biased_material_texture = material_texture && material_pixel_set == MaterialPixelSet::BIASED;
  const std::uintptr_t result = set_pixel_texture_trampoline(rhi, edx, shader, texture_index, sampler_index, sampler, texture, mip_bias, largest_mip, smallest_mip,
                                                             force_linear_min_filter);
  binding_biased_material_texture = false;
  return result;
}

static void OnInitSampler(reshade::api::device* device, const reshade::api::sampler_desc& desc, reshade::api::sampler sampler) {
  // Without the material texture bind hooks, no bind uses a twin.
  if (device != game_device.load() || set_pixel_texture_trampoline == nullptr) return;
  auto* game_sampler = reinterpret_cast<ID3D11SamplerState*>(sampler.handle);
  if (game_sampler == nullptr) return;
  D3D11_SAMPLER_DESC sampler_desc = {};
  game_sampler->GetDesc(&sampler_desc);
  D3D11_SAMPLER_DESC twin_desc = sampler_desc;
  // D3D11 rejects a bias below D3D11_MIP_LOD_BIAS_MIN. A sampler already at that limit has no biased twin, because
  // D3D11 would return the original sampler for the same description.
  twin_desc.MipLODBias = std::max(sampler_desc.MipLODBias - 1.f, D3D11_MIP_LOD_BIAS_MIN);
  if (twin_desc.MipLODBias == sampler_desc.MipLODBias) return;
  ID3D11Device* native_device = nullptr;
  game_sampler->GetDevice(&native_device);
  ID3D11SamplerState* twin_sampler = nullptr;
  const HRESULT twin_result = native_device->CreateSamplerState(&twin_desc, &twin_sampler);
  native_device->Release();
  if (FAILED(twin_result)) {
    WarnOnce("cannot create a biased sampler; the sampler keeps its earlier mapping (the game's mip bias if it has none)", twin_result);
    return;
  }
  // D3D11 returns the same object for identical descriptions, so the same game sampler can arrive again. Release the
  // reference to its earlier twin in that case.
  // Release outside the lock. A twin can also be another game sampler, and its last release runs the sampler destroy
  // callback.
  ID3D11SamplerState* replaced_twin = nullptr;
  RunAtBoundary("out of memory at sampler creation", [&]() {
    const std::unique_lock lock(biased_samplers.mutex);
    ID3D11SamplerState*& stored_twin = biased_samplers.twins[sampler.handle];
    replaced_twin = stored_twin;
    stored_twin = twin_sampler;
    if (replaced_twin != twin_sampler) {
      biased_samplers.changes.fetch_add(1u, std::memory_order_release);
    }
  });
  if (replaced_twin != nullptr) {
    replaced_twin->Release();
  }
}

static void OnDestroySampler(reshade::api::device* device, reshade::api::sampler sampler) {
  ID3D11SamplerState* released_twin = nullptr;
  {
    const std::unique_lock lock(biased_samplers.mutex);
    if (auto twin = biased_samplers.twins.find(sampler.handle); twin != biased_samplers.twins.end()) {
      const auto& [game_sampler, twin_sampler] = *twin;
      released_twin = twin_sampler;
      biased_samplers.twins.erase(twin);
      biased_samplers.changes.fetch_add(1u, std::memory_order_release);
    }
  }
  if (released_twin != nullptr) {
    released_twin->Release();
  }
}

static void OnPushDescriptors(
    reshade::api::command_list* cmd_list,
    reshade::api::shader_stage stages,
    reshade::api::pipeline_layout layout,
    uint32_t layout_param,
    const reshade::api::descriptor_table_update& update) {
  if (cmd_list->get_device() != game_device.load() || update.type != reshade::api::descriptor_type::sampler
      || (stages & reshade::api::shader_stage::pixel) != reshade::api::shader_stage::pixel || update.count == 0u
      || static_cast<std::uint64_t>(update.binding) + update.array_offset + update.count > D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) return;
  const std::uint32_t first_slot = update.binding + update.array_offset;
  const auto* game_samplers = static_cast<const reshade::api::sampler*>(update.descriptors);
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> bound = {};
  // The lookups hold a reference to each twin. Release the ones they displace after the bind.
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> twins = {};
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> displaced_twins = {};
  bool replaced = false;
  if (binding_biased_material_texture) {
    twin_lookups.Refresh(biased_samplers.changes);
    for (std::uint32_t i = 0u; i < update.count; ++i) {
      twins[i] = twin_lookups.Find(game_samplers[i].handle, biased_samplers.twins, &biased_samplers.mutex, &displaced_twins[i]);
      bound[i] = (twins[i] != nullptr ? twins[i] : reinterpret_cast<ID3D11SamplerState*>(game_samplers[i].handle));
      replaced = replaced || twins[i] != nullptr;
    }
  }
  // Every push to the immediate context updates its slots' record. The upscaler uses that record to restore the game
  // samplers.
  if (reshade::api::command_queue* queue = game_queue.load(); queue != nullptr && cmd_list == queue->get_immediate_command_list()) {
    for (std::uint32_t i = 0u; i < update.count; ++i) {
      TwinBinding& binding = twin_bindings[first_slot + i];
      auto* game_sampler = reinterpret_cast<ID3D11SamplerState*>(game_samplers[i].handle);
      // For the same twin and game sampler, keep the existing record and its reference.
      if (twins[i] != nullptr && binding.twin == twins[i] && binding.game_sampler == game_sampler) continue;
      if (binding.game_sampler != nullptr) {
        binding.game_sampler->Release();
      }
      binding = {};
      if (twins[i] != nullptr) {
        game_sampler->AddRef();
        binding = {.twin = twins[i], .game_sampler = game_sampler};
      }
    }
  }
  if (replaced) {
    reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native())->PSSetSamplers(first_slot, update.count, bound.data());
  }
  for (ID3D11SamplerState* twin_sampler : displaced_twins) {
    if (twin_sampler != nullptr) {
      twin_sampler->Release();
    }
  }
}

}  // namespace batmanac::upscaling
