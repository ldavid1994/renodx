/*
 * Copyright (C) 2026 RenoDX contributors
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
// The game's device: the one the engine's RHI holds when ReShade reports it. Other devices leave the upscaler alone.
static std::atomic<reshade::api::device*> game_device = nullptr;

static void ReleaseTwinBindings() {
  for (TwinBinding& binding : twin_bindings) {
    if (binding.game_sampler != nullptr) {
      binding.game_sampler->Release();
    }
    binding = {};
  }
}

// Swaps, slot by slot from slot 0, the referenced samplers the add-on bound as twins for the game samplers they stand
// for, referenced in turn. Returns the swapped slots, one bit each.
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

// The twins are bound only while the upscaler accumulates: anti-aliasing on, inside a scene render, before the frame's
// upscale attempt. Draws after the attempt, failed or not, and the HUD and other draws outside FSceneRenderer::Render,
// keep the game's LOD.
[[nodiscard]] static bool BindsBiasedSamplers() {
  if (aa_enabled == 0.f || !aa_resolving.load() || render_bracket.render == SceneRender::NONE
      || resolve_state.last_attempt_frame == resolve_state.player_render) return false;
#ifndef NDEBUG
  if (texture_lod_bias_test != 0.f) return false;
#endif
  return true;
}

// Slots the engine does not set again get the game's samplers back once the twins end.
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

// BatmanAC.exe's FMaterialPixelShaderParameters::Set(shader, material render context, view), __thiscall, ret 0Ch: binds
// the material's textures (its 2D textures in SetShader, which only Set calls) and sets its constants. The context's
// first field is the material render proxy.
using MaterialPixelSetFunction = std::uintptr_t(__fastcall*)(void*, void*, void*, void*, void*);
static MaterialPixelSetFunction material_pixel_set_trampoline = nullptr;
// The Set in progress on this thread: none (or outside BindsBiasedSamplers()), a material whose textures get the twins, or
// one named in UNBIASED_MATERIAL_NAMES.
enum class MaterialPixelSet : std::uint8_t {
  NONE,
  BIASED,
  UNBIASED_MATERIAL
};
static thread_local MaterialPixelSet material_pixel_set = MaterialPixelSet::NONE;
static std::atomic<bool> forwarding_chain_logged = false;

// Whether a material render proxy draws the museum display glass: an unnumbered object named in UNBIASED_MATERIAL_NAMES
// among its material objects or, for an instance, up its parents through each parent's render proxy, which the engine
// gets with the instance resource's selected and hovered flags. A chain of MAX_FORWARDING_PROXIES forwards or instances
// is logged once and matches nothing.
[[nodiscard]] static bool DrawsMuseumGlass(const void* proxy) {
  for (std::size_t instance_level = 0u; instance_level < MAX_FORWARDING_PROXIES; ++instance_level) {
    const ProxyMaterialObjects material = MaterialObjectsOf(proxy);
    if (material.forwards_exhausted) break;
    for (const void* object : material.objects) {
      if (object == nullptr || EngineField<std::int32_t>(object, OBJECT_NAME_NUMBER_FIELD) != 0) continue;
      const auto name_index = EngineField<std::int32_t>(object, OBJECT_NAME_INDEX_FIELD);
      if (std::ranges::any_of(UNBIASED_MATERIAL_NAMES, [&](std::size_t name) { return matched_name_indices[name].load() == name_index; })) return true;
    }
    // A material, or a proxy of another kind, ends the chain.
    const auto& [parent, instance] = material.objects;
    if (parent == nullptr || instance == nullptr) return false;
    const auto get_render_proxy = EngineField<GetRenderProxyFunction>(EngineField<const void*>(parent, VTABLE_FIELD), GET_RENDER_PROXY_SLOT);
    proxy = get_render_proxy(parent, EngineField<std::uint32_t>(material.instance_proxy, MATERIAL_INSTANCE_SELECTED_FIELD),
                             EngineField<std::uint32_t>(material.instance_proxy, MATERIAL_INSTANCE_HOVERED_FIELD));
  }
#ifndef NDEBUG
  ++resolve_state.draw_bracket.museum_glass[2];
#endif
  if (!forwarding_chain_logged.exchange(true)) {
    RunAtBoundary("out of memory in the material chain walk", [&]() {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: a material proxy chain reaches {} forwarding proxies or instances; its material keeps the texture LOD "
                                        "bias and gets no glass depth",
                                        MAX_FORWARDING_PROXIES)
                                .c_str());
    });
    // Longer than every chain read.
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
// While a material texture bind that gets the twins runs on this thread; OnPushDescriptors runs inside it.
static thread_local bool binding_biased_material_texture = false;

static std::uintptr_t __fastcall OnSetPixelTexture(void* rhi, void* edx, void* shader, void* texture_index, void* sampler_index, void* sampler, void* texture,
                                                   void* mip_bias, void* largest_mip, void* smallest_mip, void* force_linear_min_filter) {
  const std::uint32_t return_offset = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image);
  const bool material_texture = std::ranges::find(MATERIAL_TEXTURE_BIND_RETURN_OFFSETS, return_offset) != MATERIAL_TEXTURE_BIND_RETURN_OFFSETS.end();
#ifndef NDEBUG
  // Biased binds are counted where OnPushDescriptors finds their twin, or not.
  if (!material_texture) {
    ++resolve_state.draw_bracket.other_pixel_texture_binds;
  } else if (material_pixel_set != MaterialPixelSet::BIASED) {
    ++resolve_state.draw_bracket.material_texture_binds[static_cast<std::size_t>(material_pixel_set)];
  }
#endif
  binding_biased_material_texture = material_texture && material_pixel_set == MaterialPixelSet::BIASED;
  const std::uintptr_t result = set_pixel_texture_trampoline(rhi, edx, shader, texture_index, sampler_index, sampler, texture, mip_bias, largest_mip, smallest_mip,
                                                             force_linear_min_filter);
  binding_biased_material_texture = false;
  return result;
}

static void OnInitSampler(reshade::api::device* device, const reshade::api::sampler_desc& desc, reshade::api::sampler sampler) {
  // Without the material texture bind hooks no bind takes a twin.
  if (device != game_device.load() || set_pixel_texture_trampoline == nullptr) return;
  auto* game_sampler = reinterpret_cast<ID3D11SamplerState*>(sampler.handle);
  if (game_sampler == nullptr) return;
  D3D11_SAMPLER_DESC sampler_desc = {};
  game_sampler->GetDesc(&sampler_desc);
  D3D11_SAMPLER_DESC twin_desc = sampler_desc;
  // D3D11 rejects a bias below D3D11_MIP_LOD_BIAS_MIN; a sampler already there has no biased twin, as D3D11 would hand back
  // the game's sampler for the same description.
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
  // D3D11 hands out the same object for identical descriptions, so the same game sampler can arrive again; its earlier
  // twin reference is given back. Releases happen outside the lock: a twin can be another game sampler, and its last
  // release runs this add-on's destroy callback.
  ID3D11SamplerState* replaced_twin = nullptr;
  RunAtBoundary("out of memory at sampler creation", [&]() {
    const std::unique_lock lock(biased_samplers.mutex);
    ID3D11SamplerState*& stored_twin = biased_samplers.twins[sampler.handle];
    replaced_twin = stored_twin;
    stored_twin = twin_sampler;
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
  // The twins are referenced while bound: the map can drop one once the lock is released.
  std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> referenced_twins = {};
  bool replaced = false;
  if (binding_biased_material_texture) {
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
  // Every push to the immediate context renews its slots' record, where the upscaler entry swaps the twins back.
  if (reshade::api::command_queue* queue = game_queue.load(); queue != nullptr && cmd_list == queue->get_immediate_command_list()) {
    for (std::uint32_t i = 0u; i < update.count; ++i) {
      TwinBinding& binding = twin_bindings[first_slot + i];
      if (binding.game_sampler != nullptr) {
        binding.game_sampler->Release();
      }
      binding = {};
      if (referenced_twins[i] != nullptr) {
        auto* game_sampler = reinterpret_cast<ID3D11SamplerState*>(game_samplers[i].handle);
        game_sampler->AddRef();
        binding = {.twin = referenced_twins[i], .game_sampler = game_sampler};
      }
    }
  }
#ifndef NDEBUG
  if (binding_biased_material_texture) {
    ++resolve_state.draw_bracket.material_texture_binds[(replaced ? static_cast<std::size_t>(MaterialPixelSet::BIASED) : 3u)];
  }
#endif
  if (!replaced) return;
  reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native())->PSSetSamplers(first_slot, update.count, bound.data());
  for (ID3D11SamplerState* twin_sampler : referenced_twins) {
    if (twin_sampler != nullptr) {
      twin_sampler->Release();
    }
  }
}

}  // namespace batmanac::upscaling
