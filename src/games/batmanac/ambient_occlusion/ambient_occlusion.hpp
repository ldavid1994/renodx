/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <d3d11_1.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../shared.h"
#include "./cortao/cortao_occluder_lookup_table.h"
#include "../upscaling/engine_offsets.hpp"
#include "../upscaling/upscaling_types.hpp"
#include "../upscaling/upscaling_state.hpp"

namespace batmanac::upscaling {

// Sampling radius of both techniques, in world units.
constexpr float AMBIENT_OCCLUSION_RADIUS = 75.f;
// CORTAOParameters.h's defaults.
constexpr float CORTAO_MAX_SCREEN_RADIUS_HEIGHT_RATIO = 0.2f;
constexpr float CORTAO_MIP_BIAS = -4.f;
constexpr float CORTAO_MAX_SLOPE_COMPENSATION = 4.f;
constexpr float CORTAO_BACKFACE_THRESHOLD = 0.5f;
constexpr float CORTAO_FILTER_DEPTH_SENSITIVITY = 512.f;
constexpr float CORTAO_FILTER_NORMAL_SENSITIVITY = 128.f;
// Maximum number of mips of the packed buffer that the prepass writes.
constexpr UINT CORTAO_MAX_MIPS = 8u;
// GT-VBAO's bitmask thickness behind each sample, in world units, and the XeGTAO constants that its passes read from
// the constant buffer (XeGTAO.h's defaults). The radius multiplier and sample distribution power are compiled in, and
// the bitmask applies no final power.
// The depth-mip offset is XeGTAO's default of 3.3 plus 1, so samples read a coarser mip only beyond twice the distance.
// A mip's averaged depth at a full-resolution sample would otherwise set sectors on flat surfaces.
constexpr float GTVBAO_THICKNESS = 60.f;
constexpr float GTVBAO_FALLOFF_RANGE = 0.615f;
constexpr float GTVBAO_DEPTH_MIP_SAMPLING_OFFSET = 4.3f;
constexpr float GTVBAO_DENOISE_BLUR_BETA = 1.2f;
// XeGTAO's view-depth pyramid (XE_GTAO_DEPTH_MIP_LEVELS).
constexpr UINT GTVBAO_DEPTH_MIPS = 5u;
// Compute UAV slots that the passes bind. They are saved and restored around them.
constexpr UINT AMBIENT_OCCLUSION_UAV_SLOTS = 8u;
static_assert(AMBIENT_OCCLUSION_UAV_SLOTS >= CORTAO_MAX_MIPS && AMBIENT_OCCLUSION_UAV_SLOTS >= GTVBAO_DEPTH_MIPS);

// The passes' constant buffers in the layout the shaders declare: CORTAO's parameter structs, then the
// normal-from-depth terms.
struct CortaoPrepassConstants {
  std::uint32_t packed_resolution = 0u;
  float depth_scale = 0.f;
  float depth_offset = 0.f;
  std::uint32_t random_seed = 0u;
  std::uint32_t mip_count = 0u;
  std::array<std::uint32_t, 3> padding = {};
  std::array<float, 4> unproject_params = {};
};
struct CortaoMainConstants {
  std::uint32_t packed_resolution = 0u;
  std::uint32_t random_seed = 0u;
  float normal_bias = 0.f;
  float radius = 0.f;
  std::array<float, 4> unproject_params = {};
  std::array<float, 4> projection_params = {};
  float max_apparent_circle_radius_coefficient = 0.f;
  float mip_bias = 0.f;
  float inverse_max_slope_compensation = 0.f;
  float backface_threshold = 0.f;
  float backface_boost = 0.f;
  std::array<std::uint32_t, 3> padding = {};
  // The prepass's depth scale and offset. The shader reads two floats of the row.
  std::array<float, 4> depth_terms = {};
};
struct CortaoFilterConstants {
  std::uint32_t packed_resolution = 0u;
  float depth_sensitivity = 0.f;
  float normal_sensitivity = 0.f;
  std::uint32_t padding = 0u;
};
static_assert(sizeof(CortaoPrepassConstants) == 48u && sizeof(CortaoMainConstants) == 96u && sizeof(CortaoFilterConstants) == 16u);
// GT-VBAO's constant buffer: XeGTAO's GTAOConstants, then the scene depth's linearization for the normal from depth,
// and the bitmask's thickness.
struct GtvbaoConstants {
  std::array<std::int32_t, 2> viewport_size = {};
  std::array<float, 2> viewport_pixel_size = {};
  std::array<float, 2> depth_unpack_consts = {};
  std::array<float, 2> camera_tan_half_fov = {};
  std::array<float, 2> ndc_to_view_mul = {};
  std::array<float, 2> ndc_to_view_add = {};
  std::array<float, 2> ndc_to_view_mul_x_pixel_size = {};
  float effect_radius = 0.f;
  float effect_falloff_range = 0.f;
  float radius_multiplier = 0.f;
  float padding0 = 0.f;
  float final_value_power = 0.f;
  float denoise_blur_beta = 0.f;
  float sample_distribution_power = 0.f;
  float thin_occluder_compensation = 0.f;
  float depth_mip_sampling_offset = 0.f;
  std::int32_t noise_index = 0;
  float depth_scale = 0.f;
  float depth_offset = 0.f;
  float thickness = 0.f;
  float padding1 = 0.f;
};
static_assert(sizeof(GtvbaoConstants) == 112u);
// The apply shader's settings: ShaderInjectData padded to whole constant buffer rows.
constexpr UINT AMBIENT_OCCLUSION_INJECTION_BYTES = (sizeof(ShaderInjectData) + 15u) & ~15u;

// The ambient occlusion technique that the Mode setting selects instead of the game's HBAO (0 is Game Default).
enum class AmbientOcclusionTechnique : std::uint8_t {
  CORTAO = 1,
  GTVBAO = 2,
};

// CORTAO's shaders, lookup table and constant buffers, created on first use, and its targets, created for the render
// size.
struct CortaoObjects {
  ID3D11ComputeShader* prepass_shader = nullptr;
  // By Quality: 4, 8 and 16 samples.
  std::array<ID3D11ComputeShader*, 3> main_shaders = {};
  // 5 taps while anti-aliasing resolves (it filters over time), 13 without.
  ID3D11ComputeShader* small_filter_shader = nullptr;
  ID3D11ComputeShader* large_filter_shader = nullptr;
  ID3D11ShaderResourceView* lookup_table_srv = nullptr;
  ID3D11Buffer* prepass_constants = nullptr;
  ID3D11Buffer* main_constants = nullptr;
  ID3D11Buffer* filter_constants = nullptr;
  // The views keep their textures alive: linear depth and normal packed in one float with its mips, the main pass's
  // occlusion, and the filtered occlusion that the apply multiplies by.
  ID3D11ShaderResourceView* packed_srv = nullptr;
  std::array<ID3D11UnorderedAccessView*, CORTAO_MAX_MIPS> packed_mip_uavs = {};
  ID3D11ShaderResourceView* occlusion_srv = nullptr;
  ID3D11UnorderedAccessView* occlusion_uav = nullptr;
  ID3D11ShaderResourceView* filtered_srv = nullptr;
  ID3D11UnorderedAccessView* filtered_uav = nullptr;
  // Render size that the targets were created for (0 without targets), and the packed buffer's mip count.
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t mip_count = 0u;
};

// GT-VBAO's shaders and constant buffer, created on first use, and its targets, created for the render size.
struct GtvbaoObjects {
  ID3D11ComputeShader* prefilter_shader = nullptr;
  // By Quality: 1 slice of 6 steps on each side, 2 of 6 and 3 of 8, which gives 12, 24 and 48 samples.
  std::array<ID3D11ComputeShader*, 3> main_shaders = {};
  ID3D11ComputeShader* denoise_shader = nullptr;
  ID3D11ComputeShader* last_denoise_shader = nullptr;
  ID3D11Buffer* constants = nullptr;
  // The views keep their textures alive: the view-depth pyramid, two occlusion terms and the depth edges.
  // The main pass and the denoise passes alternate between the two terms, writing through R8_UINT views and reading
  // through R8_UNORM ones. The second term ends up as the filtered occlusion that the apply multiplies by.
  ID3D11ShaderResourceView* view_depth_srv = nullptr;
  std::array<ID3D11UnorderedAccessView*, GTVBAO_DEPTH_MIPS> view_depth_mip_uavs = {};
  std::array<ID3D11ShaderResourceView*, 2> occlusion_term_srvs = {};
  std::array<ID3D11UnorderedAccessView*, 2> occlusion_term_uavs = {};
  ID3D11ShaderResourceView* edges_srv = nullptr;
  ID3D11UnorderedAccessView* edges_uav = nullptr;
  // Render size that the targets were created for (0 without targets).
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

// State of the technique that replaces the game's HBAO. The shared objects are created when either technique first
// runs. Of the per-technique objects, only the selected technique's are kept.
// Render thread only, except failed, which the settings read.
struct AmbientOcclusionState {
  ID3D11VertexShader* vertex_shader = nullptr;
  ID3D11PixelShader* apply_shader = nullptr;
  ID3D11BlendState* apply_blend_state = nullptr;
  ID3D11SamplerState* border_sampler = nullptr;
  ID3D11SamplerState* clamp_sampler = nullptr;
  ID3D11Buffer* injection_constants = nullptr;
  // Range markers that Nsight shows around the technique's passes. Null when the context does not support them.
  ID3DUserDefinedAnnotation* annotation = nullptr;
  CortaoObjects cortao;
  GtvbaoObjects gtvbao;
  // The technique of the base pass call that PrepareAmbientOcclusion accepted. RunAmbientOcclusion runs it.
  AmbientOcclusionTechnique technique = AmbientOcclusionTechnique::CORTAO;
  // Set during a base pass call whose HBAO is replaced. The HBAO calls inside it are skipped.
  bool replacing_hbao = false;
  // Whether the last HBAO compute call was skipped. Its late apply is then skipped too.
  bool hbao_compute_skipped = false;
  // Set when the technique cannot run. The game's ambient occlusion is then used until the device is destroyed.
  bool failed = false;
  // Whether GT-VBAO has already logged that it skipped a scene depth whose size differs from the view family's.
  bool gtvbao_size_mismatch_logged = false;
};

static AmbientOcclusionState ambient_occlusion;

// BatmanAC.exe's D3D11 RHI HBAO compute (depth texture, four floats; ret 14h) and apply (scene color surface, view 0's
// +0x708 float; ret 8), both __thiscall, and the DPG begin's veto function.
// The base pass calls both for the view. With one global set, the apply instead runs after the final copy (0x9A23C7),
// for the compute that the base pass ran.
using HbaoComputeFunction = void(__thiscall*)(void*, void*, float, float, float, float);
static HbaoComputeFunction hbao_compute_trampoline = nullptr;
using HbaoApplyFunction = void(__thiscall*)(void*, void*, float);
static HbaoApplyFunction hbao_apply_trampoline = nullptr;
using AmbientOcclusionVetoFunction = bool(__cdecl*)();
static AmbientOcclusionVetoFunction ambient_occlusion_veto = nullptr;

static void __fastcall OnHbaoCompute(void* rhi, void*, void* depth_texture, float first, float second, float third, float fourth) {
  ambient_occlusion.hbao_compute_skipped = ambient_occlusion.replacing_hbao;
  if (ambient_occlusion.replacing_hbao) return;
  hbao_compute_trampoline(rhi, depth_texture, first, second, third, fourth);
}

static void __fastcall OnHbaoApply(void* rhi, void*, void* surface, float view_test) {
  if (ambient_occlusion.replacing_hbao || ambient_occlusion.hbao_compute_skipped) return;
  hbao_apply_trampoline(rhi, surface, view_test);
}

template <typename T>
static void ReleaseAmbientOcclusionObject(T** object) {
  if (*object != nullptr) {
    (*object)->Release();
    *object = nullptr;
  }
}

static void DestroyCortaoTargets() {
  CortaoObjects& cortao = ambient_occlusion.cortao;
  ReleaseAmbientOcclusionObject(&cortao.packed_srv);
  for (ID3D11UnorderedAccessView*& view : cortao.packed_mip_uavs) {
    ReleaseAmbientOcclusionObject(&view);
  }
  ReleaseAmbientOcclusionObject(&cortao.occlusion_srv);
  ReleaseAmbientOcclusionObject(&cortao.occlusion_uav);
  ReleaseAmbientOcclusionObject(&cortao.filtered_srv);
  ReleaseAmbientOcclusionObject(&cortao.filtered_uav);
  cortao.width = 0u;
  cortao.height = 0u;
  cortao.mip_count = 0u;
}

static void DestroyCortao() {
#ifndef NDEBUG
  if (ambient_occlusion.cortao.prepass_shader != nullptr) {
    reshade::log::message(reshade::log::level::info, "batmanac CORTAO: objects released");
  }
#endif
  DestroyCortaoTargets();
  CortaoObjects& cortao = ambient_occlusion.cortao;
  ReleaseAmbientOcclusionObject(&cortao.prepass_shader);
  for (ID3D11ComputeShader*& shader : cortao.main_shaders) {
    ReleaseAmbientOcclusionObject(&shader);
  }
  ReleaseAmbientOcclusionObject(&cortao.small_filter_shader);
  ReleaseAmbientOcclusionObject(&cortao.large_filter_shader);
  ReleaseAmbientOcclusionObject(&cortao.lookup_table_srv);
  ReleaseAmbientOcclusionObject(&cortao.prepass_constants);
  ReleaseAmbientOcclusionObject(&cortao.main_constants);
  ReleaseAmbientOcclusionObject(&cortao.filter_constants);
}

static void DestroyGtvbaoTargets() {
  GtvbaoObjects& gtvbao = ambient_occlusion.gtvbao;
  ReleaseAmbientOcclusionObject(&gtvbao.view_depth_srv);
  for (ID3D11UnorderedAccessView*& view : gtvbao.view_depth_mip_uavs) {
    ReleaseAmbientOcclusionObject(&view);
  }
  for (ID3D11ShaderResourceView*& view : gtvbao.occlusion_term_srvs) {
    ReleaseAmbientOcclusionObject(&view);
  }
  for (ID3D11UnorderedAccessView*& view : gtvbao.occlusion_term_uavs) {
    ReleaseAmbientOcclusionObject(&view);
  }
  ReleaseAmbientOcclusionObject(&gtvbao.edges_srv);
  ReleaseAmbientOcclusionObject(&gtvbao.edges_uav);
  gtvbao.width = 0u;
  gtvbao.height = 0u;
}

static void DestroyGtvbao() {
#ifndef NDEBUG
  if (ambient_occlusion.gtvbao.prefilter_shader != nullptr) {
    reshade::log::message(reshade::log::level::info, "batmanac GT-VBAO: objects released");
  }
#endif
  DestroyGtvbaoTargets();
  GtvbaoObjects& gtvbao = ambient_occlusion.gtvbao;
  ReleaseAmbientOcclusionObject(&gtvbao.prefilter_shader);
  for (ID3D11ComputeShader*& shader : gtvbao.main_shaders) {
    ReleaseAmbientOcclusionObject(&shader);
  }
  ReleaseAmbientOcclusionObject(&gtvbao.denoise_shader);
  ReleaseAmbientOcclusionObject(&gtvbao.last_denoise_shader);
  ReleaseAmbientOcclusionObject(&gtvbao.constants);
}

// Releases every ambient occlusion object. The failure flag stays set.
static void DestroyAmbientOcclusion() {
  DestroyCortao();
  DestroyGtvbao();
  ReleaseAmbientOcclusionObject(&ambient_occlusion.vertex_shader);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.apply_shader);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.apply_blend_state);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.border_sampler);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.clamp_sampler);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.injection_constants);
  ReleaseAmbientOcclusionObject(&ambient_occlusion.annotation);
}

// Runs at a base pass call (renderer is the scene renderer). Returns whether the selected technique replaces the HBAO
// inside it, after creating its objects for this render.
// The test is the DPG begin's HBAO gate without its HBAO_GATE_GLOBAL term, so it also passes when the game's ambient
// occlusion is off. It then applies the base pass's view test and requires Ambient Occlusion to be set to a technique.
// Switching to the other technique releases the previous one's objects. Switching to Game Default releases all of them.
[[nodiscard]] static bool PrepareAmbientOcclusion(void* renderer, std::uint32_t group, [[maybe_unused]] bool player_render) {
  const auto mode = static_cast<std::uint32_t>(shader_injection->custom_ambient_occlusion);
  if (mode == 0u) {
    if (ambient_occlusion.vertex_shader != nullptr) {
      DestroyAmbientOcclusion();
    }
    return false;
  }
  const auto technique = static_cast<AmbientOcclusionTechnique>(mode);
  if (technique == AmbientOcclusionTechnique::GTVBAO) {
    if (ambient_occlusion.cortao.prepass_shader != nullptr) {
      DestroyCortao();
    }
  } else if (ambient_occlusion.gtvbao.prefilter_shader != nullptr) {
    DestroyGtvbao();
  }
  if (ambient_occlusion.failed || scene_multisampled.load() || hbao_compute_trampoline == nullptr || group != 1u) return false;
  const char* technique_name = (technique == AmbientOcclusionTechnique::GTVBAO ? "GT-VBAO" : "CORTAO");

  // Use the same order as the DPG begin, whose veto function runs only after the other terms hold.
  const auto group_global = *reinterpret_cast<const std::uint32_t*>(game_image + SLOT_10_FILL_GATE_OFFSET);
  const auto view_count = EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD);
  std::optional<bool> vetoed;
  if (group_global == SLOT_10_FILL_GATE_VALUE && view_count == 1) {
    vetoed = ambient_occlusion_veto();
  }
  std::optional<float> view_test;
  if (view_count >= 1) {
    view_test = EngineField<float>(reinterpret_cast<const void*>(EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD)), VIEW_HBAO_TEST_FIELD);
  }
  const bool gate = vetoed.has_value() && !*vetoed && *view_test != 0.f;
#ifndef NDEBUG
  {
    struct GateInputs {
      AmbientOcclusionTechnique technique = AmbientOcclusionTechnique::CORTAO;
      bool player_render = false;
      std::uint32_t group_global = 0u;
      std::int32_t view_count = 0;
      std::optional<bool> vetoed;
      std::optional<float> view_test;
      std::uint32_t hbao_global = 0u;
      std::uint32_t renderer_flag = 0u;
      bool operator==(const GateInputs&) const = default;
    };
    static std::optional<GateInputs> logged_inputs;
    const GateInputs inputs = {.technique = technique,
                               .player_render = player_render,
                               .group_global = group_global,
                               .view_count = view_count,
                               .vetoed = vetoed,
                               .view_test = view_test,
                               .hbao_global = *reinterpret_cast<const std::uint32_t*>(game_image + HBAO_GATE_GLOBAL_OFFSET),
                               .renderer_flag = EngineField<std::uint32_t>(renderer, RENDERER_HBAO_FLAG_FIELD)};
    if (logged_inputs != inputs) {
      logged_inputs = inputs;
      std::array<char, 224> line = {};
      std::snprintf(line.data(), line.size(),
                    "batmanac %s gate: player render %d, group global %u, views %d, veto %s, view +0x708 %s%g, HBAO global %u, renderer +0xDC %u; %s %s",
                    technique_name, inputs.player_render ? 1 : 0, inputs.group_global, inputs.view_count,
                    (vetoed.has_value() ? (*vetoed ? "true" : "false") : "not called"), (view_test.has_value() ? "" : "not read "),
                    static_cast<double>(view_test.value_or(0.f)), inputs.hbao_global, inputs.renderer_flag, technique_name, (gate ? "runs" : "does not run"));
      reshade::log::message(reshade::log::level::info, line.data());
    }
  }
#endif
  if (!gate) return false;

  auto turn_off = [technique_name](const char* reason, HRESULT result) {
    ambient_occlusion.failed = true;
    DestroyAmbientOcclusion();
    std::array<char, 192> warning = {};
    std::snprintf(warning.data(), warning.size(), "batmanac %s: %s (0x%08X); the game's ambient occlusion until the device is recreated", technique_name, reason,
                  static_cast<unsigned int>(result));
    reshade::log::message(reshade::log::level::warning, warning.data());
    return false;
  };
  const SceneDepthTexture scene_depth = ReadSceneDepthTexture();
  if (scene_depth.texture == nullptr || scene_depth.srv == nullptr) return turn_off("the engine's scene depth has no texture view", S_OK);
  D3D11_TEXTURE2D_DESC depth_desc = {};
  scene_depth.texture->GetDesc(&depth_desc);
  // With MSAA the scene color is multisampled, and the base pass does not draw to this depth texture.
  const SceneColorSurface scene_color = ReadSceneColorSurface();
  if (scene_color.texture == nullptr || scene_color.rtv == nullptr) return turn_off("the engine's scene color has no texture or render target view", S_OK);
  D3D11_TEXTURE2D_DESC scene_desc = {};
  scene_color.texture->GetDesc(&scene_desc);
  if (depth_desc.SampleDesc.Count != 1u || scene_desc.SampleDesc.Count != 1u) {
    HoldOffForMultisampledScene();
    return false;
  }
  const auto width = EngineField<std::uint32_t>(renderer, RENDERER_FAMILY_SIZE_X_FIELD);
  const auto height = EngineField<std::uint32_t>(renderer, RENDERER_FAMILY_SIZE_Y_FIELD);
  // The family renders into the scene depth.
  assert(width != 0u && height != 0u && width <= depth_desc.Width && height <= depth_desc.Height);
  // XeGTAO's passes address the scene depth by the family's size. Where the depth is larger, keep the game's HBAO.
  if (technique == AmbientOcclusionTechnique::GTVBAO && (depth_desc.Width != width || depth_desc.Height != height)) {
    if (!ambient_occlusion.gtvbao_size_mismatch_logged) {
      ambient_occlusion.gtvbao_size_mismatch_logged = true;
      std::array<char, 192> warning = {};
      std::snprintf(warning.data(), warning.size(), "batmanac GT-VBAO: the scene depth is %ux%u, the view family %ux%u; the game's ambient occlusion in such renders",
                    depth_desc.Width, depth_desc.Height, width, height);
      reshade::log::message(reshade::log::level::warning, warning.data());
    }
    return false;
  }

  ID3D11Device* device = nullptr;
  scene_depth.texture->GetDevice(&device);
  // Store the first failed creation's result. Later creations still run and are released with the rest.
  HRESULT result = S_OK;
  auto create = [&](HRESULT created) {
    if (SUCCEEDED(result)) {
      result = created;
    }
  };
  auto compute_shader = [&](std::span<const std::uint8_t> code, ID3D11ComputeShader** shader) {
    create(device->CreateComputeShader(code.data(), code.size(), nullptr, shader));
  };
  auto constant_buffer = [&](UINT bytes, ID3D11Buffer** buffer) {
    const D3D11_BUFFER_DESC buffer_desc = {.ByteWidth = bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
    create(device->CreateBuffer(&buffer_desc, nullptr, buffer));
  };
  // Creates a render-size target: its texture in texture_format, its input view in srv_format and one output view per
  // mip in uav_format.
  auto target = [&](DXGI_FORMAT texture_format, DXGI_FORMAT srv_format, DXGI_FORMAT uav_format, UINT mips, ID3D11ShaderResourceView** srv,
                    std::span<ID3D11UnorderedAccessView*> uavs) {
    const D3D11_TEXTURE2D_DESC texture_desc = {.Width = width,
                                               .Height = height,
                                               .MipLevels = mips,
                                               .ArraySize = 1u,
                                               .Format = texture_format,
                                               .SampleDesc = {.Count = 1u},
                                               .Usage = D3D11_USAGE_DEFAULT,
                                               .BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS};
    ID3D11Texture2D* texture = nullptr;
    create(device->CreateTexture2D(&texture_desc, nullptr, &texture));
    if (texture == nullptr) return;
    const D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc = {.Format = srv_format, .ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D, .Texture2D = {.MipLevels = mips}};
    create(device->CreateShaderResourceView(texture, &srv_desc, srv));
    for (UINT mip = 0u; mip < uavs.size(); ++mip) {
      const D3D11_UNORDERED_ACCESS_VIEW_DESC uav_desc = {.Format = uav_format, .ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D, .Texture2D = {.MipSlice = mip}};
      create(device->CreateUnorderedAccessView(texture, &uav_desc, &uavs[mip]));
    }
    texture->Release();
  };

  if (ambient_occlusion.vertex_shader == nullptr) {
    create(device->CreateVertexShader(__upscaling_composite_vertex.data(), __upscaling_composite_vertex.size(), nullptr, &ambient_occlusion.vertex_shader));
    create(device->CreatePixelShader(__ambient_occlusion_apply.data(), __ambient_occlusion_apply.size(), nullptr, &ambient_occlusion.apply_shader));
    // Multiply the scene color by the occlusion and keep its alpha.
    D3D11_BLEND_DESC apply_blend = {};
    apply_blend.RenderTarget[0] = {.BlendEnable = TRUE,
                                   .SrcBlend = D3D11_BLEND_ZERO,
                                   .DestBlend = D3D11_BLEND_SRC_COLOR,
                                   .BlendOp = D3D11_BLEND_OP_ADD,
                                   .SrcBlendAlpha = D3D11_BLEND_ZERO,
                                   .DestBlendAlpha = D3D11_BLEND_ONE,
                                   .BlendOpAlpha = D3D11_BLEND_OP_ADD,
                                   .RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL};
    create(device->CreateBlendState(&apply_blend, &ambient_occlusion.apply_blend_state));
    // Point samplers. Outside the screen, CORTAO's packed buffer reads 0, which it interprets as the far plane.
    auto sampler = [&](D3D11_TEXTURE_ADDRESS_MODE address, ID3D11SamplerState** state) {
      const D3D11_SAMPLER_DESC sampler_desc = {.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT,
                                               .AddressU = address,
                                               .AddressV = address,
                                               .AddressW = address,
                                               .ComparisonFunc = D3D11_COMPARISON_NEVER,
                                               .MaxLOD = D3D11_FLOAT32_MAX};
      create(device->CreateSamplerState(&sampler_desc, state));
    };
    sampler(D3D11_TEXTURE_ADDRESS_BORDER, &ambient_occlusion.border_sampler);
    sampler(D3D11_TEXTURE_ADDRESS_CLAMP, &ambient_occlusion.clamp_sampler);
    constant_buffer(AMBIENT_OCCLUSION_INJECTION_BYTES, &ambient_occlusion.injection_constants);
    // Without the interface, the passes run without range markers.
    ID3D11DeviceContext* context = nullptr;
    device->GetImmediateContext(&context);
    if (FAILED(context->QueryInterface(IID_PPV_ARGS(&ambient_occlusion.annotation)))) {
      reshade::log::message(reshade::log::level::info, "batmanac ambient occlusion: the device context has no annotation interface; no Nsight ranges");
    }
    context->Release();
  }

  if (technique == AmbientOcclusionTechnique::GTVBAO) {
    GtvbaoObjects& gtvbao = ambient_occlusion.gtvbao;
    if (SUCCEEDED(result) && gtvbao.prefilter_shader == nullptr) {
      compute_shader(__gtvbao_prefilter, &gtvbao.prefilter_shader);
      compute_shader(__gtvbao_main_low, &gtvbao.main_shaders[0]);
      compute_shader(__gtvbao_main_medium, &gtvbao.main_shaders[1]);
      compute_shader(__gtvbao_main_high, &gtvbao.main_shaders[2]);
      compute_shader(__gtvbao_denoise, &gtvbao.denoise_shader);
      compute_shader(__gtvbao_denoise_last, &gtvbao.last_denoise_shader);
      constant_buffer(sizeof(GtvbaoConstants), &gtvbao.constants);
    }
    if (SUCCEEDED(result) && (gtvbao.width != width || gtvbao.height != height)) {
      DestroyGtvbaoTargets();
      target(DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, GTVBAO_DEPTH_MIPS, &gtvbao.view_depth_srv, gtvbao.view_depth_mip_uavs);
      // XeGTAO writes its terms as integers. D3D11 cannot gather from R8_UINT, and the apply reads the last one as
      // R8_UNORM.
      for (std::size_t term = 0u; term < gtvbao.occlusion_term_srvs.size(); ++term) {
        target(DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UINT, 1u, &gtvbao.occlusion_term_srvs[term], std::span(&gtvbao.occlusion_term_uavs[term], 1u));
      }
      target(DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, 1u, &gtvbao.edges_srv, std::span(&gtvbao.edges_uav, 1u));
      gtvbao.width = width;
      gtvbao.height = height;
#ifndef NDEBUG
      std::array<char, 96> line = {};
      std::snprintf(line.data(), line.size(), "batmanac GT-VBAO: objects made for %ux%u", width, height);
      reshade::log::message(reshade::log::level::info, line.data());
#endif
    }
  } else {
    CortaoObjects& cortao = ambient_occlusion.cortao;
    if (SUCCEEDED(result) && cortao.prepass_shader == nullptr) {
      compute_shader(__cortao_prepass, &cortao.prepass_shader);
      compute_shader(__cortao_main_low, &cortao.main_shaders[0]);
      compute_shader(__cortao_main_medium, &cortao.main_shaders[1]);
      compute_shader(__cortao_main_high, &cortao.main_shaders[2]);
      compute_shader(__cortao_filter_small, &cortao.small_filter_shader);
      compute_shader(__cortao_filter_large, &cortao.large_filter_shader);
      const D3D11_TEXTURE3D_DESC lookup_table_desc = {.Width = CORTAO_LOOKUP_TABLE_WIDTH,
                                                      .Height = CORTAO_LOOKUP_TABLE_HEIGHT,
                                                      .Depth = CORTAO_LOOKUP_TABLE_DEPTH,
                                                      .MipLevels = 1u,
                                                      .Format = DXGI_FORMAT_R16_UNORM,
                                                      .Usage = D3D11_USAGE_IMMUTABLE,
                                                      .BindFlags = D3D11_BIND_SHADER_RESOURCE};
      const D3D11_SUBRESOURCE_DATA lookup_table_data = {.pSysMem = CORTAO_OCCLUDER_LOOKUP_TABLE.data(),
                                                        .SysMemPitch = CORTAO_LOOKUP_TABLE_WIDTH * sizeof(std::uint16_t),
                                                        .SysMemSlicePitch = CORTAO_LOOKUP_TABLE_WIDTH * CORTAO_LOOKUP_TABLE_HEIGHT * sizeof(std::uint16_t)};
      ID3D11Texture3D* lookup_table = nullptr;
      create(device->CreateTexture3D(&lookup_table_desc, &lookup_table_data, &lookup_table));
      if (lookup_table != nullptr) {
        create(device->CreateShaderResourceView(lookup_table, nullptr, &cortao.lookup_table_srv));
        lookup_table->Release();
      }
      constant_buffer(sizeof(CortaoPrepassConstants), &cortao.prepass_constants);
      constant_buffer(sizeof(CortaoMainConstants), &cortao.main_constants);
      constant_buffer(sizeof(CortaoFilterConstants), &cortao.filter_constants);
    }
    if (SUCCEEDED(result) && (cortao.width != width || cortao.height != height)) {
      DestroyCortaoTargets();
      // Create mips down to 32 to 63 pixels on the short side.
      const auto mip_count = static_cast<UINT>(std::clamp(std::bit_width(std::min(width, height)) - 5, 1, static_cast<int>(CORTAO_MAX_MIPS)));
      target(DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, mip_count, &cortao.packed_srv, std::span(cortao.packed_mip_uavs.data(), mip_count));
      target(DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, 1u, &cortao.occlusion_srv, std::span(&cortao.occlusion_uav, 1u));
      target(DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, 1u, &cortao.filtered_srv, std::span(&cortao.filtered_uav, 1u));
      cortao.width = width;
      cortao.height = height;
      cortao.mip_count = mip_count;
#ifndef NDEBUG
      std::array<char, 96> line = {};
      std::snprintf(line.data(), line.size(), "batmanac CORTAO: objects made for %ux%u", width, height);
      reshade::log::message(reshade::log::level::info, line.data());
#endif
    }
  }
  device->Release();
  if (FAILED(result)) return turn_off("cannot create its shaders, states, lookup table or textures", result);
  ambient_occlusion.technique = technique;
  return true;
}

// Runs after a base pass call that PrepareAmbientOcclusion accepted (renderer is the scene renderer). Runs the
// technique's passes from the scene depth and view 0's projection, then multiplies the result into the scene color.
// Saves and restores the engine's pipeline state.
static void RunAmbientOcclusion(void* renderer) {
  const SceneDepthTexture scene_depth = ReadSceneDepthTexture();
  const SceneColorSurface surface = ReadSceneColorSurface();
  ID3D11Device* device = nullptr;
  scene_depth.texture->GetDevice(&device);
  ID3D11DeviceContext* context = nullptr;
  device->GetImmediateContext(&context);
  device->Release();
  const bool gtvbao_runs = (ambient_occlusion.technique == AmbientOcclusionTechnique::GTVBAO);
  const std::uint32_t width = (gtvbao_runs ? ambient_occlusion.gtvbao.width : ambient_occlusion.cortao.width);
  const std::uint32_t height = (gtvbao_runs ? ambient_occlusion.gtvbao.height : ambient_occlusion.cortao.height);

  // View 0's projection as drawn, including the anti-aliasing jitter. It uses row vectors, with view depth z forward.
  // The device depth is P[2][2] + P[3][2] / z. NDC x is (x / z) P[0][0] + P[2][0] and NDC y is (y / z) P[1][1] +
  // P[2][1], while texture y runs down. The unprojection maps texture coordinates and a linear depth to view x right
  // and y up.
  const auto* view = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD));
  const Matrix4 projection = EngineField<Matrix4>(view, VIEW_PROJECTION_MATRIX_FIELD);
  const float scale_x = projection.m[0];
  const float scale_y = projection.m[5];
  const float offset_x = projection.m[8];
  const float offset_y = projection.m[9];
  const float depth_scale = 1.f / projection.m[14];
  const float depth_offset = -projection.m[10] / projection.m[14];
  const std::array<float, 4> unproject_params = {2.f / scale_x, -2.f / scale_y, (-1.f - offset_x) / scale_x, (1.f - offset_y) / scale_y};
  // Use new noise each frame while anti-aliasing resolves, since it averages the noise out. Use fixed noise otherwise.
  const bool temporal = aa_resolving.load();
  const auto quality = std::min(static_cast<std::size_t>(shader_injection->custom_ambient_occlusion_quality), ambient_occlusion.cortao.main_shaders.size() - 1u);

  std::array<std::byte, AMBIENT_OCCLUSION_INJECTION_BYTES> injection = {};
  std::memcpy(injection.data(), shader_injection, sizeof(ShaderInjectData));
  context->UpdateSubresource(ambient_occlusion.injection_constants, 0u, nullptr, injection.data(), 0u, 0u);

  ID3D11ComputeShader* saved_compute_shader = nullptr;
  context->CSGetShader(&saved_compute_shader, nullptr, nullptr);
  std::array<ID3D11ShaderResourceView*, 3> saved_compute_resources = {};
  context->CSGetShaderResources(0u, static_cast<UINT>(saved_compute_resources.size()), saved_compute_resources.data());
  std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> saved_unordered_accesses = {};
  context->CSGetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, saved_unordered_accesses.data());
  ID3D11Buffer* saved_compute_constants = nullptr;
  context->CSGetConstantBuffers(0u, 1u, &saved_compute_constants);
  std::array<ID3D11SamplerState*, 2> saved_compute_samplers = {};
  context->CSGetSamplers(0u, static_cast<UINT>(saved_compute_samplers.size()), saved_compute_samplers.data());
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
  ID3D11ShaderResourceView* saved_pixel_resource = nullptr;
  context->PSGetShaderResources(0u, 1u, &saved_pixel_resource);
  ID3D11Buffer* saved_pixel_constants = nullptr;
  context->PSGetConstantBuffers(13u, 1u, &saved_pixel_constants);

  if (ambient_occlusion.annotation != nullptr) {
    ambient_occlusion.annotation->BeginEvent(gtvbao_runs ? L"GT-VBAO" : L"CORTAO");
  }
  // Unbind the render targets. The scene depth is bound as the depth target, and D3D11 cannot bind an input view of a
  // bound output.
  context->OMSetRenderTargets(0u, nullptr, nullptr);
  ID3D11ShaderResourceView* filtered_occlusion = nullptr;
  if (gtvbao_runs) {
    const GtvbaoObjects& gtvbao = ambient_occlusion.gtvbao;
    // Set only the fields that the passes read.
    const GtvbaoConstants constants = {
        .viewport_size = {static_cast<std::int32_t>(width), static_cast<std::int32_t>(height)},
        .viewport_pixel_size = {1.f / static_cast<float>(width), 1.f / static_cast<float>(height)},
        .depth_unpack_consts = {-projection.m[14], projection.m[10]},
        .ndc_to_view_mul = {unproject_params[0], unproject_params[1]},
        .ndc_to_view_add = {unproject_params[2], unproject_params[3]},
        .ndc_to_view_mul_x_pixel_size = {unproject_params[0] / static_cast<float>(width), unproject_params[1] / static_cast<float>(height)},
        .effect_radius = AMBIENT_OCCLUSION_RADIUS,
        .effect_falloff_range = GTVBAO_FALLOFF_RANGE,
        .denoise_blur_beta = GTVBAO_DENOISE_BLUR_BETA,
        .depth_mip_sampling_offset = GTVBAO_DEPTH_MIP_SAMPLING_OFFSET,
        .noise_index = (temporal ? static_cast<std::int32_t>(resolve_state.player_render % 64u) : 0),
        .depth_scale = depth_scale,
        .depth_offset = depth_offset,
        .thickness = GTVBAO_THICKNESS,
    };
    context->UpdateSubresource(gtvbao.constants, 0u, nullptr, &constants, 0u, 0u);
    context->CSSetConstantBuffers(0u, 1u, &gtvbao.constants);
    context->CSSetSamplers(0u, 1u, &ambient_occlusion.clamp_sampler);

    // Each prepass thread writes a 2x2 block, so a group covers 16x16 pixels.
    std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> depth_outputs = {};
    std::ranges::copy(gtvbao.view_depth_mip_uavs, depth_outputs.begin());
    context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, depth_outputs.data(), nullptr);
    context->CSSetShaderResources(0u, 1u, &scene_depth.srv);
    context->CSSetShader(gtvbao.prefilter_shader, nullptr, 0u);
    context->Dispatch((width + 15u) / 16u, (height + 15u) / 16u, 1u);

    // Bind outputs before inputs. D3D11 does not bind a texture as an input while it is bound as an output.
    const std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> main_outputs = {gtvbao.occlusion_term_uavs[0], gtvbao.edges_uav};
    context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, main_outputs.data(), nullptr);
    const std::array<ID3D11ShaderResourceView*, 2> main_inputs = {gtvbao.view_depth_srv, scene_depth.srv};
    context->CSSetShaderResources(0u, static_cast<UINT>(main_inputs.size()), main_inputs.data());
    context->CSSetShader(gtvbao.main_shaders[quality], nullptr, 0u);
    context->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

    // Each denoise thread covers two pixels side by side. Unbind the inputs first, since the destination term may still
    // be bound as one.
    auto denoise = [&](ID3D11ComputeShader* shader, std::size_t source, std::size_t destination) {
      constexpr std::array<ID3D11ShaderResourceView*, 2> NO_INPUTS = {};
      context->CSSetShaderResources(0u, static_cast<UINT>(NO_INPUTS.size()), NO_INPUTS.data());
      const std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> output = {gtvbao.occlusion_term_uavs[destination]};
      context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, output.data(), nullptr);
      const std::array<ID3D11ShaderResourceView*, 2> inputs = {gtvbao.occlusion_term_srvs[source], gtvbao.edges_srv};
      context->CSSetShaderResources(0u, static_cast<UINT>(inputs.size()), inputs.data());
      context->CSSetShader(shader, nullptr, 0u);
      context->Dispatch((width + 15u) / 16u, (height + 7u) / 8u, 1u);
    };
    // Use XeGTAO's "soft" setting (three passes) without anti-aliasing, and its "sharp" setting (one pass) while
    // anti-aliasing filters over time.
    if (!temporal) {
      denoise(gtvbao.denoise_shader, 0u, 1u);
      denoise(gtvbao.denoise_shader, 1u, 0u);
    }
    denoise(gtvbao.last_denoise_shader, 0u, 1u);
    filtered_occlusion = gtvbao.occlusion_term_srvs[1];
  } else {
    const CortaoObjects& cortao = ambient_occlusion.cortao;
    const std::uint32_t packed_resolution = width | (height << 16u);
    const std::uint32_t random_seed = (temporal ? static_cast<std::uint32_t>(resolve_state.player_render) * 0x9E3779B9u : 0u);
    const CortaoPrepassConstants prepass_constants = {
        .packed_resolution = packed_resolution,
        .depth_scale = depth_scale,
        .depth_offset = depth_offset,
        .random_seed = random_seed,
        .mip_count = cortao.mip_count,
        .unproject_params = unproject_params,
    };
    // CORTAO's view space looks down -z with y up.
    const float max_apparent_circle_radius = (1.f / scale_y) * CORTAO_MAX_SCREEN_RADIUS_HEIGHT_RATIO * 2.f;
    const CortaoMainConstants main_constants = {
        .packed_resolution = packed_resolution,
        .random_seed = random_seed,
        .normal_bias = (1.f / scale_x) / static_cast<float>(width) * std::sqrt(2.f),
        .radius = AMBIENT_OCCLUSION_RADIUS,
        .unproject_params = unproject_params,
        .projection_params = {0.5f * scale_x, -0.5f * scale_y, -0.5f - 0.5f * offset_x, -0.5f + 0.5f * offset_y},
        .max_apparent_circle_radius_coefficient = max_apparent_circle_radius / std::sqrt(max_apparent_circle_radius * max_apparent_circle_radius + 1.f),
        .mip_bias = std::log2(scale_y * static_cast<float>(height) * 0.5f) + CORTAO_MIP_BIAS,
        .inverse_max_slope_compensation = 1.f / CORTAO_MAX_SLOPE_COMPENSATION,
        .backface_threshold = CORTAO_BACKFACE_THRESHOLD,
        .depth_terms = {depth_scale, depth_offset, 0.f, 0.f},
    };
    const CortaoFilterConstants filter_constants = {
        .packed_resolution = packed_resolution,
        .depth_sensitivity = CORTAO_FILTER_DEPTH_SENSITIVITY,
        .normal_sensitivity = CORTAO_FILTER_NORMAL_SENSITIVITY,
    };
    context->UpdateSubresource(cortao.prepass_constants, 0u, nullptr, &prepass_constants, 0u, 0u);
    context->UpdateSubresource(cortao.main_constants, 0u, nullptr, &main_constants, 0u, 0u);
    context->UpdateSubresource(cortao.filter_constants, 0u, nullptr, &filter_constants, 0u, 0u);

    context->CSSetShader(cortao.prepass_shader, nullptr, 0u);
    context->CSSetConstantBuffers(0u, 1u, &cortao.prepass_constants);
    context->CSSetShaderResources(0u, 1u, &scene_depth.srv);
    std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> packed_outputs = {};
    std::ranges::copy(cortao.packed_mip_uavs, packed_outputs.begin());
    context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, packed_outputs.data(), nullptr);
    context->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

    // Neither pass writes the far plane's pixels. They keep this clear value (no occlusion), which the filter may also
    // include in its weights.
    constexpr std::array<float, 4> NO_OCCLUSION = {1.f, 1.f, 1.f, 1.f};
    context->ClearUnorderedAccessViewFloat(cortao.occlusion_uav, NO_OCCLUSION.data());
    context->ClearUnorderedAccessViewFloat(cortao.filtered_uav, NO_OCCLUSION.data());
    // Bind outputs before inputs. D3D11 does not bind a texture as an input while it is bound as an output.
    const std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> occlusion_output = {cortao.occlusion_uav};
    context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, occlusion_output.data(), nullptr);
    const std::array<ID3D11ShaderResourceView*, 3> main_inputs = {cortao.packed_srv, scene_depth.srv, cortao.lookup_table_srv};
    context->CSSetShaderResources(0u, static_cast<UINT>(main_inputs.size()), main_inputs.data());
    const std::array<ID3D11SamplerState*, 2> samplers = {ambient_occlusion.border_sampler, ambient_occlusion.clamp_sampler};
    context->CSSetSamplers(0u, static_cast<UINT>(samplers.size()), samplers.data());
    context->CSSetShader(cortao.main_shaders[quality], nullptr, 0u);
    context->CSSetConstantBuffers(0u, 1u, &cortao.main_constants);
    context->Dispatch((width + 15u) / 16u, (height + 15u) / 16u, 1u);

    const std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> filtered_output = {cortao.filtered_uav};
    context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, filtered_output.data(), nullptr);
    const std::array<ID3D11ShaderResourceView*, 3> filter_inputs = {cortao.packed_srv, cortao.occlusion_srv, nullptr};
    context->CSSetShaderResources(0u, static_cast<UINT>(filter_inputs.size()), filter_inputs.data());
    context->CSSetShader((temporal ? cortao.small_filter_shader : cortao.large_filter_shader), nullptr, 0u);
    context->CSSetConstantBuffers(0u, 1u, &cortao.filter_constants);
    // One thread per 2x2 quad, with the quads centered on odd pixels.
    context->Dispatch((width / 2u + 8u) / 8u, (height / 2u + 8u) / 8u, 1u);
    filtered_occlusion = cortao.filtered_srv;
  }

  const std::array<ID3D11UnorderedAccessView*, AMBIENT_OCCLUSION_UAV_SLOTS> no_unordered_accesses = {};
  context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, no_unordered_accesses.data(), nullptr);
  context->CSSetShader(saved_compute_shader, nullptr, 0u);
  context->CSSetShaderResources(0u, static_cast<UINT>(saved_compute_resources.size()), saved_compute_resources.data());
  std::array<UINT, AMBIENT_OCCLUSION_UAV_SLOTS> keep_counters = {};
  keep_counters.fill(UINT_MAX);
  context->CSSetUnorderedAccessViews(0u, AMBIENT_OCCLUSION_UAV_SLOTS, saved_unordered_accesses.data(), keep_counters.data());
  context->CSSetConstantBuffers(0u, 1u, &saved_compute_constants);
  context->CSSetSamplers(0u, static_cast<UINT>(saved_compute_samplers.size()), saved_compute_samplers.data());

  context->OMSetRenderTargets(1u, &surface.rtv, nullptr);
  context->OMSetBlendState(ambient_occlusion.apply_blend_state, nullptr, 0xFFFFFFFFu);
  context->RSSetState(nullptr);
  const D3D11_VIEWPORT viewport = {.Width = static_cast<float>(width), .Height = static_cast<float>(height), .MaxDepth = 1.f};
  context->RSSetViewports(1u, &viewport);
  context->IASetInputLayout(nullptr);
  context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  context->VSSetShader(ambient_occlusion.vertex_shader, nullptr, 0u);
  context->HSSetShader(nullptr, nullptr, 0u);
  context->DSSetShader(nullptr, nullptr, 0u);
  context->GSSetShader(nullptr, nullptr, 0u);
  context->PSSetShader(ambient_occlusion.apply_shader, nullptr, 0u);
  context->PSSetShaderResources(0u, 1u, &filtered_occlusion);
  context->PSSetConstantBuffers(13u, 1u, &ambient_occlusion.injection_constants);
  context->Draw(3u, 0u);
  if (ambient_occlusion.annotation != nullptr) {
    ambient_occlusion.annotation->EndEvent();
  }

  context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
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
  context->PSSetShaderResources(0u, 1u, &saved_pixel_resource);
  context->PSSetConstantBuffers(13u, 1u, &saved_pixel_constants);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_compute_shader, saved_compute_constants, saved_depth_view, saved_blend_state, saved_rasterizer_state,
                                                          saved_input_layout, saved_vertex_shader, saved_hull_shader, saved_domain_shader, saved_geometry_shader,
                                                          saved_pixel_shader, saved_pixel_resource, saved_pixel_constants}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  auto release_saved = [](const auto& saved_views) {
    for (IUnknown* saved : saved_views) {
      if (saved != nullptr) {
        saved->Release();
      }
    }
  };
  release_saved(saved_compute_resources);
  release_saved(saved_unordered_accesses);
  release_saved(saved_compute_samplers);
  release_saved(saved_render_targets);
  context->Release();
}

}  // namespace batmanac::upscaling
