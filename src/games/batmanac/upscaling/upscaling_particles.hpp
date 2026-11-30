/*
 * Copyright (C) 2026 RenoDX contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/state.hpp"
#include "./upscaling_state.hpp"

// Snow, rain, light glows, fog sheets and the main menu's dirt overlay: draws held back from before the upscaler and replayed after it.
namespace batmanac::upscaling {

constexpr UINT RECORDED_VERTEX_BUFFER_SLOTS = 4u;
constexpr UINT RECORDED_RESOURCE_SLOTS = 32u;
constexpr UINT RECORDED_SAMPLER_SLOTS = D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT;

// The game's state at a held-back particle draw. Dynamic buffers are copied, since the game rewrites them before the
// replay; everything else is referenced until the replay.
struct RecordedDraw {
  // Copies owned by this slot, reused from frame to frame.
  std::array<ID3D11Buffer*, RECORDED_VERTEX_BUFFER_SLOTS> vertex_buffer_copies = {};
  ID3D11Buffer* index_buffer_copy = nullptr;
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> vertex_constant_copies = {};
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> pixel_constant_copies = {};

  ID3D11InputLayout* input_layout = nullptr;
  D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  std::array<ID3D11Buffer*, RECORDED_VERTEX_BUFFER_SLOTS> vertex_buffers = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> strides = {};
  std::array<UINT, RECORDED_VERTEX_BUFFER_SLOTS> offsets = {};
  ID3D11Buffer* index_buffer = nullptr;
  DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
  UINT index_offset = 0u;
  ID3D11VertexShader* vertex_shader = nullptr;
  ID3D11GeometryShader* geometry_shader = nullptr;
  ID3D11PixelShader* pixel_shader = nullptr;
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> vertex_constants = {};
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> pixel_constants = {};
  std::array<ID3D11ShaderResourceView*, RECORDED_RESOURCE_SLOTS> pixel_resources = {};
  std::array<ID3D11SamplerState*, RECORDED_SAMPLER_SLOTS> pixel_samplers = {};
  ID3D11RasterizerState* rasterizer_state = nullptr;
  D3D11_VIEWPORT viewport = {};
  D3D11_RECT scissor = {};
  ID3D11BlendState* blend_state = nullptr;
  std::array<float, 4> blend_factor = {};
  UINT sample_mask = 0u;
  ID3D11DepthStencilState* depth_state = nullptr;
  UINT stencil_ref = 0u;
  ID3D11RenderTargetView* render_target = nullptr;
  ID3D11DepthStencilView* depth_view = nullptr;
  bool indexed = false;
  UINT count = 0u;
  UINT instance_count = 0u;
  UINT first = 0u;
  INT base_vertex = 0;
  UINT first_instance = 0u;
  bool world_space = false;
};

// Particle draws held back until the upscaler's output is over the scene. Render thread only. The particles drew into the
// scene target, but the first post pass reads a copy of it, which the upscaler writes: the replay draws into that copy.
struct ParticleRecorder {
  std::vector<RecordedDraw> draws;
  std::size_t count = 0u;
};
static ParticleRecorder particle_recorder;

static void ReleaseRecordedReferences(RecordedDraw* draw) {
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&draw->input_layout);
  for (ID3D11Buffer*& buffer : draw->vertex_buffers) {
    release(&buffer);
  }
  release(&draw->index_buffer);
  release(&draw->vertex_shader);
  release(&draw->geometry_shader);
  release(&draw->pixel_shader);
  for (ID3D11Buffer*& buffer : draw->vertex_constants) {
    release(&buffer);
  }
  for (ID3D11Buffer*& buffer : draw->pixel_constants) {
    release(&buffer);
  }
  for (ID3D11ShaderResourceView*& view : draw->pixel_resources) {
    release(&view);
  }
  for (ID3D11SamplerState*& sampler : draw->pixel_samplers) {
    release(&sampler);
  }
  release(&draw->rasterizer_state);
  release(&draw->blend_state);
  release(&draw->depth_state);
  release(&draw->render_target);
  release(&draw->depth_view);
}

// Drops held-back draws that were not replayed and, on teardown, the slots' buffer copies.
static void ClearRecordedDraws(bool release_copies) {
  for (std::size_t i = 0u; i < particle_recorder.count; ++i) {
    ReleaseRecordedReferences(&particle_recorder.draws[i]);
  }
  particle_recorder.count = 0u;
  if (!release_copies) return;
  for (RecordedDraw& draw : particle_recorder.draws) {
    for (ID3D11Buffer* copy : draw.vertex_buffer_copies) {
      if (copy != nullptr) {
        copy->Release();
      }
    }
    for (ID3D11Buffer* copy : draw.vertex_constant_copies) {
      if (copy != nullptr) {
        copy->Release();
      }
    }
    for (ID3D11Buffer* copy : draw.pixel_constant_copies) {
      if (copy != nullptr) {
        copy->Release();
      }
    }
    if (draw.index_buffer_copy != nullptr) {
      draw.index_buffer_copy->Release();
    }
  }
  particle_recorder.draws.clear();
}

// Pixel shaders of draws that DLSS would average away or smear: draws that change in place with no motion vectors, and
// soft light glows and fog sheets, which take the motion of the surface behind them.
struct ReplayedShader {
  std::uint32_t hash;
  // Drawn with the scene's camera: the replay takes its jitter out, as the upscaler's output has none.
  bool world_space;
};
constexpr std::array<ReplayedShader, 108> REPLAYED_PIXEL_SHADERS = {{
    {.hash = 0x19F9FBC2u, .world_space = true},   // falling snow and rain mesh
    {.hash = 0x03DE17F0u, .world_space = true},   // distant rain curtain
    {.hash = 0x71D465C2u, .world_space = false},  // main menu's scrolling dirt overlay
    {.hash = 0xE303B0F9u, .world_space = true},   // light glow and lens flare sprites
    {.hash = 0x06EAC726u, .world_space = true},   // soft glow sphere around a light
    {.hash = 0x23B1D2CBu, .world_space = true},   // soft glow sphere around a light
    {.hash = 0xDF99B8DDu, .world_space = true},   // soft glow sphere around a light
    {.hash = 0xD02AB6A5u, .world_space = true},   // floodlight rays
    {.hash = 0x111D7318u, .world_space = true},   // floodlight rays
    {.hash = 0x113E23D7u, .world_space = true},   // floodlight rays
    {.hash = 0x293B941Bu, .world_space = true},   // floodlight rays
    {.hash = 0x3C5A924Bu, .world_space = true},   // floodlight rays
    {.hash = 0x48A01170u, .world_space = true},   // floodlight rays
    {.hash = 0xE4C0FD89u, .world_space = true},   // floodlight rays
    {.hash = 0x286A9038u, .world_space = true},   // light-ray cone, faded against scene depth
    {.hash = 0x587BEBCAu, .world_space = true},   // light-ray cone, faded against scene depth
    {.hash = 0xB1C425FCu, .world_space = true},   // light-ray cone without depth fade
    // Fog sheets.
    {.hash = 0x07B21B13u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x0A563056u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x19756D68u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x2EA8CC14u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x345E789Fu, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x3A2A69D3u, .world_space = true},  // M_EV_FogSheet_Master_01, Moon_Flare_Mat
    {.hash = 0x3F10CBDCu, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_Vista
    {.hash = 0x4A577C0Cu, .world_space = true},  // M_EV_FogSheet_Master_01, Moon_Flare_Mat
    {.hash = 0x55B338A9u, .world_space = true},  // M_EV_FogSheet_1sided_Master_01, M_EV_FogSheet_1sided_Master_01_NOFOG
    {.hash = 0x8AC72091u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01, DLC_Waterfog_INST
    {.hash = 0x8C4AA1C4u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0x916BC367u, .world_space = true},  // M_EV_FogSheet_2sided_Master_Additive_01
    {.hash = 0xC5AA05C8u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0xDB667322u, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    {.hash = 0xF9D977AAu, .world_space = true},  // M_EV_FogSheet_1sided_Master_Additive_01
    // Lens flare elements, drawn with the flares at the end of the translucents.
    {.hash = 0x3065333Eu, .world_space = true},  // Glow_WithFog_M, fx_AdditiveGlow_m, Glow_DBA
    {.hash = 0x018CA13Fu, .world_space = true},  // LensFlare_ReflectionAdditive_MASTER
    {.hash = 0x05309A5Du, .world_space = true},  // HeartGlowExpensive
    {.hash = 0x05931D7Fu, .world_space = true},  // Orange_Flare
    {.hash = 0x05A9455Eu, .world_space = true},  // lens02
    {.hash = 0x067E4094u, .world_space = true},  // Radial_Streak_No_dist
    {.hash = 0x08E46C86u, .world_space = true},  // lens01
    {.hash = 0x1071266Fu, .world_space = true},  // Radial_Streak
    {.hash = 0x17842AF0u, .world_space = true},  // LF2e_M
    {.hash = 0x17F2C44Bu, .world_space = true},  // LF2a_M
    {.hash = 0x1AF420D5u, .world_space = true},  // LF_Glowbatty_M
    {.hash = 0x1BD0FC41u, .world_space = true},  // Heli_Blickers_M
    {.hash = 0x1D29B230u, .world_space = true},  // RefRing6_LF_M
    {.hash = 0x1E7309A8u, .world_space = true},  // GlowingGlow
    {.hash = 0x20688C1Eu, .world_space = true},  // RefRing1_LF_M
    {.hash = 0x21DAF12Du, .world_space = true},  // LF_RefRing1_M
    {.hash = 0x24887FC6u, .world_space = true},  // LensFlare_ReflectionAdditive_MASTER
    {.hash = 0x24CD6F5Au, .world_space = true},  // LF_InnerGlow1_M
    {.hash = 0x3099970Au, .world_space = true},  // Spotlight02_LF
    {.hash = 0x35D2EFD0u, .world_space = true},  // LF_RefRing3_M, LF_Star1_M
    {.hash = 0x3928F7F1u, .world_space = true},  // RefRing3_LF_M
    {.hash = 0x3B533E4Du, .world_space = true},  // LF2c_M
    {.hash = 0x3DD101D2u, .world_space = true},  // LF_HeliRefRing_M
    {.hash = 0x47C3900Du, .world_space = true},  // LF_RefRing2_M
    {.hash = 0x4A3ED6D1u, .world_space = true},  // Heli_Blickers_M, LensFlare_ReflectionAdditive_MASTER
    {.hash = 0x4C9A6F04u, .world_space = true},  // LF_RefRing5_M
    {.hash = 0x5AB4EA1Au, .world_space = true},  // lens03
    {.hash = 0x5C521F1Fu, .world_space = true},  // LF_SoftRing1_M_Trans
    {.hash = 0x603CCFA3u, .world_space = true},  // fx_AdditiveHalfGlow_m
    {.hash = 0x60548010u, .world_space = true},  // FX_TVat_Lens
    {.hash = 0x641C0645u, .world_space = true},  // Glow_DBA, fx_AdditiveGlow_m
    {.hash = 0x6B715754u, .world_space = true},  // LF_RefRing6_Blended_M
    {.hash = 0x6BF253F7u, .world_space = true},  // fx_GlowinglowNODepth_m
    {.hash = 0x6E86E443u, .world_space = true},  // lens1_M
    {.hash = 0x6FB0EFEBu, .world_space = true},  // HalfRing
    {.hash = 0x7B45841Fu, .world_space = true},  // LF_StarStreak1_M, LF_SoftRing1_M
    {.hash = 0x7DF5C41Au, .world_space = true},  // LF_ColourRing4_Security_M, LF_ColourRing4_M, LF_ColourRing4_Small_Blurred_M
    {.hash = 0x7E4C0910u, .world_space = true},  // LF_ColourRing5_M
    {.hash = 0x86571A83u, .world_space = true},  // Orange_Flare_Brighter
    {.hash = 0x8768A6C0u, .world_space = true},  // fx_AdditiveGlow_m
    {.hash = 0x87CCA844u, .world_space = true},  // GlowingGlow_Additive
    {.hash = 0x882F761Fu, .world_space = true},  // LF_Glowbatty_M
    {.hash = 0x8A0C42BBu, .world_space = true},  // LensFlare_Gradient_nofog_MASTER
    {.hash = 0x8B1BFB35u, .world_space = true},  // fx_HeliLens_m
    {.hash = 0x8F9B9A44u, .world_space = true},  // FireFlicker
    {.hash = 0x9045BF88u, .world_space = true},  // fx_Luminol_Ring2_m
    {.hash = 0x96156586u, .world_space = true},  // HeartGlow
    {.hash = 0x993B2F44u, .world_space = true},  // LF_RefRing6_M
    {.hash = 0x9A679063u, .world_space = true},  // LF_InnerGlowRing1_M
    {.hash = 0x9F315A1Cu, .world_space = true},  // fx_Glowinglow_m
    {.hash = 0xA027373Du, .world_space = true},  // LF_LightHouseGlow_M
    {.hash = 0xA062DE53u, .world_space = true},  // Elec_glow
    {.hash = 0xA4CE7533u, .world_space = true},  // LF_RefRing4_M
    {.hash = 0xA502EDAEu, .world_space = true},  // RefRing2_LF_M
    {.hash = 0xA6387CB2u, .world_space = true},  // WarningLight_LensFlare
    {.hash = 0xAA52F965u, .world_space = true},  // fx_UnderS1_BG
    {.hash = 0xB86D79E7u, .world_space = true},  // WarningLight_Grundy
    {.hash = 0xBA735CD0u, .world_space = true},  // LF_CopLights_Faster_M, LF_CopLights_Blended_M
    {.hash = 0xBA7D2380u, .world_space = true},  // StunRing, LF_RefRing3_M
    {.hash = 0xBCDB9E43u, .world_space = true},  // LF_RefRing_White
    {.hash = 0xBFBEDF18u, .world_space = true},  // InnerGlow1_LF_M
    {.hash = 0xC34581EDu, .world_space = true},  // fx_LensSpotLight_m
    {.hash = 0xC612A64Fu, .world_space = true},  // Glow_Additive
    {.hash = 0xCA8AA614u, .world_space = true},  // GlowTower_LF_M
    {.hash = 0xD11FBABFu, .world_space = true},  // LensFlare_ReflectionAdditive_MASTER
    {.hash = 0xD65FC90Cu, .world_space = true},  // fx_AdditiveGlow_m
    {.hash = 0xE0075139u, .world_space = true},  // LF2d_M
    {.hash = 0xE1A2CEF0u, .world_space = true},  // LF_InnerGlow1_M, LF_HardRing1_M, LF_RefRing1_M, LF_ColourRing3_M
    {.hash = 0xE29C73F9u, .world_space = true},  // HalfRing
    {.hash = 0xEB4A5D9Fu, .world_space = true},  // WarningLight
    {.hash = 0xED52FD1Fu, .world_space = true},  // fx_AdditiveGlow_m
    {.hash = 0xEE06EE60u, .world_space = true},  // Spotlight_LF
    {.hash = 0xF098FBA4u, .world_space = true},  // LF_RefRing6_M
    {.hash = 0xF5D92B10u, .world_space = true},  // InnerGlowRing1_LF_M
    {.hash = 0xF65EDA8Bu, .world_space = true},  // LF_Glow_M
    {.hash = 0xF82BE059u, .world_space = true},  // LensFlare_ReflectionAdditive_MASTER
}};

// One of those draws (blending on, no depth writes) into the main scene target before the upscaler pass is held back and
// replayed over the upscaler's output.
// Only while the previous frame resolved, so the replay can expect this frame's upscaler output. True when the draw was
// recorded, so the original is skipped.
[[nodiscard]] static bool RecordParticleDraw(reshade::api::command_list* cmd_list, bool indexed, UINT count, UINT instance_count, UINT first,
                                             INT base_vertex, UINT first_instance) {
  if (resolve_state.last_resolve_frame == resolve_state.frame_index) return CountSkip(Skip::PARTICLE_AFTER_RESOLVE, 0u);
  if (aa_enabled == 0.f || !particle_replay || resolve_state.last_resolve_frame == UINT64_MAX
      || resolve_state.last_resolve_frame + 1u != resolve_state.frame_index) return CountSkip(Skip::PARTICLE_NO_RESOLVE, 0u);
  // In the pause menu the filter is built from the scene before the replay: draws replayed later would sit on top.
  if (resolve_state.last_pause_filter_frame != UINT64_MAX && resolve_state.last_pause_filter_frame + 1u >= resolve_state.frame_index) {
    return CountSkip(Skip::PARTICLE_PAUSE_MENU, 0u);
  }
  const std::uint32_t pixel_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::pixel_shader);
  const auto replayed_shader = std::ranges::find(REPLAYED_PIXEL_SHADERS, pixel_shader_hash, &ReplayedShader::hash);
  if (replayed_shader == REPLAYED_PIXEL_SHADERS.end()) {
    return CountSkip(Skip::PARTICLE_NOT_REPLAYED, pixel_shader_hash);
  }

  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  RecordedDraw recorded = {};
  context->OMGetBlendState(&recorded.blend_state, recorded.blend_factor.data(), &recorded.sample_mask);
  context->OMGetDepthStencilState(&recorded.depth_state, &recorded.stencil_ref);
  context->OMGetRenderTargets(1u, &recorded.render_target, &recorded.depth_view);
  bool qualifies = recorded.blend_state != nullptr && recorded.render_target != nullptr;
  if (qualifies) {
    D3D11_BLEND_DESC blend_desc = {};
    recorded.blend_state->GetDesc(&blend_desc);
    qualifies = blend_desc.RenderTarget[0].BlendEnable != FALSE;
  }
  if (qualifies) {
    // A null state is the default, which tests and writes depth. Soft particles read the scene's depth from a texture
    // instead and often draw with no depth test or buffer.
    bool writes_depth = recorded.depth_view != nullptr;
    if (recorded.depth_state != nullptr) {
      D3D11_DEPTH_STENCIL_DESC depth_desc = {};
      recorded.depth_state->GetDesc(&depth_desc);
      writes_depth = depth_desc.DepthEnable != FALSE && depth_desc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO;
    }
    qualifies = !writes_depth;
  }
  if (qualifies) {
    ID3D11Resource* scene_resource = nullptr;
    recorded.render_target->GetResource(&scene_resource);
    D3D11_TEXTURE2D_DESC scene_desc = {};
    static_cast<ID3D11Texture2D*>(scene_resource)->GetDesc(&scene_desc);
    scene_resource->Release();
    qualifies = static_cast<float>(scene_desc.Width) == view_queue.render_width && static_cast<float>(scene_desc.Height) == view_queue.render_height
                && scene_desc.SampleDesc.Count == 1u
                && (scene_desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT || scene_desc.Format == DXGI_FORMAT_R16G16B16A16_TYPELESS);
  }
  if (qualifies) {
    ID3D11HullShader* hull_shader = nullptr;
    context->HSGetShader(&hull_shader, nullptr, nullptr);
    qualifies = hull_shader == nullptr;
    if (hull_shader != nullptr) {
      hull_shader->Release();
    }
  }
  if (!qualifies) {
    ReleaseRecordedReferences(&recorded);
    return CountSkip(Skip::PARTICLE_NOT_QUALIFYING, pixel_shader_hash);
  }

  if (particle_recorder.count == particle_recorder.draws.size()) {
    particle_recorder.draws.emplace_back();
  }
  RecordedDraw& slot = particle_recorder.draws[particle_recorder.count];
  // The slot keeps its buffer copies; everything else comes from this draw.
  recorded.vertex_buffer_copies = slot.vertex_buffer_copies;
  recorded.index_buffer_copy = slot.index_buffer_copy;
  recorded.vertex_constant_copies = slot.vertex_constant_copies;
  recorded.pixel_constant_copies = slot.pixel_constant_copies;

  ID3D11Device* device = nullptr;
  context->GetDevice(&device);
  // Copies source's byte ranges [begin, end), clamped to its size, to the same place in the slot's buffer (grown as
  // needed) and returns that buffer, referenced for the replay; null when it cannot be created.
  using ByteRanges = std::array<std::pair<std::uint64_t, std::uint64_t>, 2>;
  static constexpr ByteRanges WHOLE_BUFFER = {{{0u, UINT64_MAX}, {0u, 0u}}};
  auto copy_buffer = [&](ID3D11Buffer* source, UINT bind_flags, ID3D11Buffer** copy, const ByteRanges& ranges) -> ID3D11Buffer* {
    D3D11_BUFFER_DESC source_desc = {};
    source->GetDesc(&source_desc);
    const UINT size = source_desc.ByteWidth;
    D3D11_BUFFER_DESC copy_desc = {};
    if (*copy != nullptr) {
      (*copy)->GetDesc(&copy_desc);
    }
    if (*copy == nullptr || copy_desc.ByteWidth < size) {
      if (*copy != nullptr) {
        (*copy)->Release();
        *copy = nullptr;
      }
      const D3D11_BUFFER_DESC desc = {.ByteWidth = (size + 15u) & ~15u, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = bind_flags};
      if (const HRESULT result = device->CreateBuffer(&desc, nullptr, copy); FAILED(result)) {
        WarnOnce("cannot copy a held-back particle draw's buffers; it is drawn in place, before the upscaler", result);
        return nullptr;
      }
    }
    // The input assembler wraps byte addresses at 32 bits, so a range reaching past that can read anywhere.
    const bool wraps = std::ranges::any_of(ranges, [](const auto& range) { return range.second > (std::uint64_t{1u} << 32u); });
    for (const ByteRanges& copied_ranges = (wraps ? WHOLE_BUFFER : ranges); const auto& [range_begin, range_end] : copied_ranges) {
      const UINT end = static_cast<UINT>(std::min<std::uint64_t>(range_end, size));
      const UINT begin = static_cast<UINT>(std::min<std::uint64_t>(range_begin, end));
      if (begin == end) continue;
      const D3D11_BOX box = {.left = begin, .top = 0u, .front = 0u, .right = end, .bottom = 1u, .back = 1u};
      context->CopySubresourceRegion(*copy, 0u, begin, 0u, 0u, source, 0u, &box);
    }
    (*copy)->AddRef();
    return *copy;
  };
  auto is_dynamic = [](ID3D11Buffer* buffer) {
    D3D11_BUFFER_DESC desc = {};
    buffer->GetDesc(&desc);
    return desc.Usage == D3D11_USAGE_DYNAMIC;
  };

  context->IAGetInputLayout(&recorded.input_layout);
  context->IAGetPrimitiveTopology(&recorded.topology);
  context->VSGetShader(&recorded.vertex_shader, nullptr, nullptr);
  context->GSGetShader(&recorded.geometry_shader, nullptr, nullptr);
  context->PSGetShader(&recorded.pixel_shader, nullptr, nullptr);
  context->PSGetShaderResources(0u, RECORDED_RESOURCE_SLOTS, recorded.pixel_resources.data());
  context->PSGetSamplers(0u, RECORDED_SAMPLER_SLOTS, recorded.pixel_samplers.data());
  {
    // The replay draws over the upscaler's output, with nothing to accumulate the LOD bias: the game's samplers.
    const std::shared_lock lock(biased_samplers.mutex);
    for (ID3D11SamplerState*& sampler : recorded.pixel_samplers) {
      if (sampler == nullptr) continue;
      if (auto game = biased_samplers.game_samplers.find(reinterpret_cast<std::uint64_t>(sampler)); game != biased_samplers.game_samplers.end()) {
        const auto& [twin_handle, game_sampler] = *game;
        game_sampler->AddRef();
        sampler->Release();
        sampler = game_sampler;
      }
    }
  }
  context->RSGetState(&recorded.rasterizer_state);
  UINT viewport_count = 1u;
  context->RSGetViewports(&viewport_count, &recorded.viewport);
  UINT scissor_count = 1u;
  context->RSGetScissorRects(&scissor_count, &recorded.scissor);
  recorded.indexed = indexed;
  recorded.count = count;
  recorded.instance_count = instance_count;
  recorded.first = first;
  recorded.base_vertex = base_vertex;
  recorded.first_instance = first_instance;
  recorded.world_space = replayed_shader->world_space;

  bool copied = true;
  // Constants are small and rewritten between draws: always copied.
  std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> game_constants = {};
  context->VSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, game_constants.data());
  for (UINT stage = 0u; stage < 2u; ++stage) {
    if (stage == 1u) {
      context->PSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, game_constants.data());
    }
    auto& bound = (stage == 0u ? recorded.vertex_constants : recorded.pixel_constants);
    auto& copies = (stage == 0u ? recorded.vertex_constant_copies : recorded.pixel_constant_copies);
    for (UINT i = 0u; i < VERTEX_CONSTANT_SLOTS; ++i) {
      if (game_constants[i] == nullptr) continue;
      bound[i] = copy_buffer(game_constants[i], D3D11_BIND_CONSTANT_BUFFER, &copies[i], WHOLE_BUFFER);
      copied = copied && bound[i] != nullptr;
      game_constants[i]->Release();
      game_constants[i] = nullptr;
    }
  }

  // Dynamic vertex and index buffers: the bytes the draw reads, or the whole buffer where those are unknown.
  std::optional<std::array<UINT, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT>> layout_extents;
  if (!indexed) {
    input_layout_extents.if_contains(reinterpret_cast<std::uintptr_t>(recorded.input_layout), [&](const auto& entry) {
      const auto& [layout, extents] = entry;
      layout_extents = extents;
    });
  }
  // A slot's records [first_record, first_record + record_count), whose elements end extent bytes past a record's
  // start.
  auto record_range = [](UINT offset, UINT stride, UINT extent, UINT first_record, UINT record_count) -> std::pair<std::uint64_t, std::uint64_t> {
    const std::uint64_t begin = offset + (std::uint64_t{first_record} * stride);
    return {begin, begin + (std::uint64_t{record_count - 1u} * stride) + extent};
  };
  context->IAGetVertexBuffers(0u, RECORDED_VERTEX_BUFFER_SLOTS, recorded.vertex_buffers.data(), recorded.strides.data(), recorded.offsets.data());
  for (UINT i = 0u; i < RECORDED_VERTEX_BUFFER_SLOTS; ++i) {
    ID3D11Buffer* game_buffer = recorded.vertex_buffers[i];
    if (game_buffer == nullptr || !is_dynamic(game_buffer)) continue;
    // Copied whole when the range is unknown: an indexed draw's vertices, or a slot without a known layout. A
    // non-indexed draw reads its vertex and its instance records, as the input layout decides which a buffer holds.
    if (indexed || !layout_extents.has_value() || (*layout_extents)[i] == UINT_MAX) {
      recorded.vertex_buffers[i] = copy_buffer(game_buffer, D3D11_BIND_VERTEX_BUFFER, &recorded.vertex_buffer_copies[i], WHOLE_BUFFER);
    } else if ((*layout_extents)[i] == 0u) {
      // The layout reads nothing from this slot: the game's buffer stays bound, uncopied.
      continue;
    } else {
      const UINT stride = recorded.strides[i];
      const UINT offset = recorded.offsets[i];
      const UINT extent = (*layout_extents)[i];
      const std::pair<std::uint64_t, std::uint64_t> vertex_records = record_range(offset, stride, extent, first, count);
      const std::pair<std::uint64_t, std::uint64_t> instance_records = record_range(offset, stride, extent, first_instance, instance_count);
      recorded.vertex_buffers[i] = copy_buffer(game_buffer, D3D11_BIND_VERTEX_BUFFER, &recorded.vertex_buffer_copies[i], {vertex_records, instance_records});
    }
    copied = copied && recorded.vertex_buffers[i] != nullptr;
    game_buffer->Release();
  }
  if (indexed) {
    context->IAGetIndexBuffer(&recorded.index_buffer, &recorded.index_format, &recorded.index_offset);
    if (recorded.index_buffer != nullptr && is_dynamic(recorded.index_buffer)) {
      ID3D11Buffer* game_buffer = recorded.index_buffer;
      const std::uint64_t index_size = (recorded.index_format == DXGI_FORMAT_R16_UINT ? 2u : 4u);
      const std::uint64_t index_begin = recorded.index_offset + (first * index_size);
      recorded.index_buffer = copy_buffer(game_buffer, D3D11_BIND_INDEX_BUFFER, &recorded.index_buffer_copy,
                                          {{{index_begin, index_begin + (count * index_size)}, {0u, 0u}}});
      copied = copied && recorded.index_buffer != nullptr;
      game_buffer->Release();
    }
  }
  device->Release();

  if (!copied) {
    // Keep the copies made so far in the slot; draw the particle normally.
    slot.vertex_buffer_copies = recorded.vertex_buffer_copies;
    slot.index_buffer_copy = recorded.index_buffer_copy;
    slot.vertex_constant_copies = recorded.vertex_constant_copies;
    slot.pixel_constant_copies = recorded.pixel_constant_copies;
    ReleaseRecordedReferences(&recorded);
    return false;
  }
  slot = recorded;
  ++particle_recorder.count;
  ++resolve_state.recorded_particle_draws;
  return true;
}

}  // namespace batmanac::upscaling
