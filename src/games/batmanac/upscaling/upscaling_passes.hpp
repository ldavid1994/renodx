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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <numbers>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/data.hpp"
#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_mesh_draws.hpp"
#include "./upscaling_materials.hpp"
#include "./upscaling_samplers.hpp"
#include "./upscaling_particles.hpp"
#include "./upscaling_motion.hpp"
#include "./upscaling_resolve.hpp"

namespace batmanac::upscaling {

static std::uint32_t __cdecl OnTranslucencyDraw(void* view, TranslucencyContext context, void* mesh, std::uint32_t back_face, std::uint32_t pre_fog, void* scene_info,
                                                std::uint32_t hit_proxy) {
  const TranslucencyBracket outer = translucency_bracket;
  const auto return_offset = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image);
  TranslucencyBracket bracket = {.return_offset = return_offset};
  // Match a held-back material by the names of the object and each of its outers up to the package (whose outer is
  // none). None of the names has a number.
  const void* const proxy = EngineField<const void*>(mesh, MESH_ELEMENT_MATERIAL_PROXY_FIELD);
  if (const void* const material = MaterialObjectsOf(proxy).drawn; material != nullptr) {
    for (const std::array<std::size_t, 3>& path : HELD_BACK_MATERIAL_PATHS) {
      const void* object = material;
      bool matches = true;
      for (const std::size_t name : path) {
        if (name == PATH_END) break;
        matches = object != nullptr && EngineField<std::int32_t>(object, OBJECT_NAME_NUMBER_FIELD) == 0
                  && EngineField<std::int32_t>(object, OBJECT_NAME_INDEX_FIELD) == matched_name_indices[name].load();
        if (!matches) break;
        object = EngineField<const void*>(object, OBJECT_OUTER_FIELD);
      }
      if (matches && object == nullptr) {
        bracket.held_back = (return_offset == TRANSLUCENCY_TILE_RETURN_OFFSET ? EffectDraw::HELD_BACK_SCREEN : EffectDraw::HELD_BACK_WORLD);
        break;
      }
    }
  }
  // Museum glass drawn by a scene caller writes a glass depth, unless the engine moved its primitive this frame.
  if (bracket.held_back == EffectDraw::NONE && std::ranges::find(TRANSLUCENCY_SCENE_RETURN_OFFSETS, return_offset) != TRANSLUCENCY_SCENE_RETURN_OFFSETS.end()
      && DrawsMuseumGlass(proxy)) {
    bracket.museum_glass = true;
    if (const auto moved = resolve_state.proxy_transforms.find(reinterpret_cast<std::uintptr_t>(scene_info)); moved != resolve_state.proxy_transforms.end()) {
      const auto& [moved_scene_info, transform] = *moved;
      bracket.museum_glass = transform.frame != resolve_state.player_render;
    }
  }
  translucency_bracket = bracket;
  const std::uint32_t result = translucency_draw_trampoline(view, context, mesh, back_face, pre_fog, scene_info, hit_proxy);
  translucency_bracket = outer;
  return result;
}


// BatmanAC.exe's BeginRenderingViewFamily(canvas, view family), __cdecl, on the game thread. It increments the engine
// frame, builds the family's FSceneRenderer and queues its Render. Without a rendering thread, it runs that Render
// before it returns.
// The viewport client's Draw calls it for the players' family, and before that for an extra family that the game
// creates.
using BeginRenderingViewFamilyFunction = void*(__cdecl*)(void*, void*);
static BeginRenderingViewFamilyFunction begin_rendering_view_family_trampoline = nullptr;
// The kind of the BeginRenderingViewFamily call running on this thread, determined by its caller (NONE for an unknown
// caller). Empty outside the call. The renderer's constructor runs inside the call, on this thread.
static thread_local std::optional<SceneRender> view_family_call;
static std::atomic<bool> other_family_call_logged = false;

static void* __cdecl OnBeginRenderingViewFamily(void* canvas, void* family) {
  SceneRender render = SceneRender::NONE;
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  switch (return_offset) {
    case PLAYER_FAMILY_RETURN_OFFSET:
      render = SceneRender::PLAYER;
      break;
    case EXTRA_FAMILY_RETURN_OFFSET:
      render = SceneRender::EXTRA_FAMILY;
      break;
    default:
      if (!other_family_call_logged.exchange(true)) {
        RunAtBoundary("out of memory in the view family hook", [&]() {
          reshade::log::message(reshade::log::level::warning,
                                std::format("batmanac upscaling: BeginRenderingViewFamily called from 0x{:08X}, a call site not read; its renderer is not recorded",
                                            game_image + return_offset)
                                    .c_str());
        });
      }
      break;
  }
  // Look up the matched names' indices through the engine once each name is in the table. The render thread compares
  // object names by index.
  for (std::size_t name = 0u; name_init != nullptr && name < MATCHED_NAMES.size(); ++name) {
    if (matched_name_indices[name].load() >= 0) continue;
    std::array<std::int32_t, 2> found_name = {};
    name_init(found_name.data(), MATCHED_NAMES[name], 0, FNAME_FIND, 0);
    if (found_name[0] > 0) {
      matched_name_indices[name].store(found_name[0]);
    }
  }
  const std::optional<SceneRender> outer_call = view_family_call;
  view_family_call = render;
  void* const renderer = begin_rendering_view_family_trampoline(canvas, family);
  view_family_call = outer_call;
  return renderer;
}

// Renderers of the viewport's families by kind, from their construction until their destruction.
struct ViewportRenderer {
  SceneRender kind = SceneRender::NONE;
};
struct ViewportRenderers {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, ViewportRenderer> renders;
};
static ViewportRenderers viewport_renderers;

// BatmanAC.exe's FSceneRenderer constructor(view family, hit proxy consumer, canvas transform, is scene capture),
// __thiscall, ret 10h. BeginRenderingViewFamily constructs the renderer before it queues or runs its Render, so the
// kind is always recorded before its first Render.
using ConstructSceneRendererFunction = void*(__thiscall*)(void*, void*, void*, void*, std::uint32_t);
static ConstructSceneRendererFunction construct_scene_renderer_trampoline = nullptr;
static std::atomic<bool> other_renderer_call_logged = false;

static void* __fastcall OnConstructSceneRenderer(void* renderer, void*, void* family, void* hit_proxy_consumer, void* canvas_transform, std::uint32_t is_scene_capture) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  construct_scene_renderer_trampoline(renderer, family, hit_proxy_consumer, canvas_transform, is_scene_capture);
  RunAtBoundary("out of memory in the scene renderer hook", [&]() {
    if (return_offset == VIEW_FAMILY_RENDERER_RETURN_OFFSET) {
      assert(view_family_call.has_value());
      if (const SceneRender render = view_family_call.value_or(SceneRender::NONE); render != SceneRender::NONE) {
        ViewportRenderer record = {.kind = render};
        const std::unique_lock lock(viewport_renderers.mutex);
        viewport_renderers.renders.insert_or_assign(reinterpret_cast<std::uintptr_t>(renderer), record);
      }
    } else if (std::ranges::find(UNRECORDED_RENDERER_RETURN_OFFSETS, return_offset) == UNRECORDED_RENDERER_RETURN_OFFSETS.end()
               && !other_renderer_call_logged.exchange(true)) {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: FSceneRenderer constructed from 0x{:08X}, a call site not read; its renderer is not recorded",
                                        game_image + return_offset)
                                .c_str());
    }
  });
  return renderer;
}

// BatmanAC.exe's FSceneRenderer destructor, __thiscall. Erase the renderer's record here, so a later renderer at the
// same address never finds it.
using DestroySceneRendererFunction = void(__thiscall*)(void*);
static DestroySceneRendererFunction destroy_scene_renderer_trampoline = nullptr;

static void __fastcall OnDestroySceneRenderer(void* renderer, void*) {
  {
    const std::unique_lock lock(viewport_renderers.mutex);
    viewport_renderers.renders.erase(reinterpret_cast<std::uintptr_t>(renderer));
  }
  const auto views = EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD);
  for (std::int32_t i = 0; i < EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD); ++i) {
    view_info_jitters.erase(views + static_cast<std::uintptr_t>(i) * VIEW_STRIDE);
  }
  destroy_scene_renderer_trampoline(renderer);
}

static void* scene_view_trampoline = nullptr;

// BatmanAC.exe functions that are __thiscall on the scene renderer: the post-process runner (depth priority group,
// lighting only), RenderDPGEnd and the group begin (depth priority group first, then three more arguments), and the
// engine calls after the fog.
using RunnerFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t, std::uint32_t);
using GroupFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
using OneArgumentFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t);
using TwoArgumentFunction = std::uintptr_t(__thiscall*)(void*, std::uint32_t, std::uint32_t);
using NoArgumentFunction = std::uintptr_t(__thiscall*)(void*);
static RunnerFunction post_process_runner_trampoline = nullptr;
static GroupFunction render_dpg_end_trampoline = nullptr;
static GroupFunction group_begin_trampoline = nullptr;
static OneArgumentFunction distortion_trampoline = nullptr;
static OneArgumentFunction translucency_trampoline = nullptr;
static TwoArgumentFunction radial_blur_trampoline = nullptr;
static NoArgumentFunction light_shafts_trampoline = nullptr;
static OneArgumentFunction velocities_trampoline = nullptr;

// The jitter that a player CalcSceneView wrote, and the projection local it was written into. Valid until the
// FSceneView constructor that CalcSceneView calls next on this thread.
struct PendingJitter {
  const Matrix4* projection = nullptr;
  // Empty when no sample was applied to the projection.
  std::optional<WrittenJitter> jitter;
};
static thread_local PendingJitter pending_jitter;
// Halton sample index of the player's views. Game thread.
static std::atomic<std::uint32_t> jitter_index = 0u;
// The jitter of each player FSceneView, from its constructor until the renderer's constructor builds its FViewInfo.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, WrittenJitter, std::shared_mutex> scene_view_jitters;

// size_x and size_y are CalcSceneView's view size in pixels. local_player is its LocalPlayer.
static void __cdecl OnCalcSceneView(std::uintptr_t return_address, Matrix4* projection_matrix, const std::uint32_t* size_x, const std::uint32_t* size_y, const void* local_player) {
  pending_jitter = {};
  if (return_address != game_image + PLAYER_VIEW_RETURN_OFFSET) return;
  pending_jitter.projection = projection_matrix;
  if (!aa_resolving.load() || *size_x == 0u || *size_y == 0u) return;
  std::uintptr_t view_target = 0u;
  if (const auto* controller = EngineField<const void*>(local_player, LOCAL_PLAYER_CONTROLLER_FIELD); controller != nullptr) {
    if (const auto* camera = EngineField<const void*>(controller, CONTROLLER_CAMERA_FIELD); camera != nullptr) {
      view_target = EngineField<std::uintptr_t>(camera, CAMERA_VIEW_TARGET_FIELD);
    }
  }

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
  const std::uint32_t sample_index = jitter_index++;
  const std::uint32_t sample = (sample_index % JITTER_PHASE_COUNT) + 1u;
  const float jitter_x_pixels = halton(sample, 2u) - 0.5f;
  const float jitter_y_pixels = halton(sample, 3u) - 0.5f;
  // M[2][3] is 1, so clip w equals view depth, and adding to M[2][0..1] shifts the image by a constant NDC offset. NDC
  // y points up while pixel rows go down.
  const WrittenJitter jitter = {
      .pixels = {jitter_x_pixels, jitter_y_pixels},
      .ndc = {2.f * jitter_x_pixels / static_cast<float>(*size_x), -2.f * jitter_y_pixels / static_cast<float>(*size_y)},
      .view_target = view_target,
  };
  projection_matrix->m[8] += jitter.ndc[0];
  projection_matrix->m[9] += jitter.ndc[1];
  pending_jitter.jitter = jitter;
}

// Patched over CalcSceneView's `push 8; push 0x710` before `appMalloc(sizeof(FSceneView))`. At that point esp points at
// the function's locals, with SizeY at +0x28, SizeX at +0x2C and ProjectionMatrix at +0x194. ebx holds the LocalPlayer.
// pushad and pushfd add 36 bytes, with the saved ebx at +20.
__declspec(naked) static void SceneViewAllocationStub() {
  __asm {
    pushad
    pushfd
    push dword ptr [esp + 20]
    lea eax, [esp + 40 + 0x28]
    push eax
    lea eax, [esp + 44 + 0x2C]
    push eax
    lea eax, [esp + 48 + 0x194]
    push eax
    push dword ptr [ebp + 4]
    call OnCalcSceneView
    add esp, 20
    popfd
    popad
    jmp scene_view_trampoline
  }
}

static void __cdecl OnConstructSceneView(std::uintptr_t return_address, std::uintptr_t scene_view, const Matrix4* projection) {
  RunAtBoundary("out of memory in the scene view hook", [&]() {
    const bool player_view = return_address == game_image + SCENE_VIEW_CONSTRUCTOR_RETURN_OFFSET && projection == pending_jitter.projection;
    // For any other view, erase the record of an earlier view at this address that never reached a renderer.
    if (player_view && pending_jitter.jitter.has_value()) {
      scene_view_jitters.insert_or_assign(scene_view, *pending_jitter.jitter);
    } else {
      scene_view_jitters.erase(scene_view);
    }
    if (!player_view) return;
    pending_jitter = {};
  });
}

// BatmanAC.exe's FSceneView constructor, __thiscall with 27 stack arguments. At this stub's entry, ecx is the
// FSceneView, the return address is at esp and the projection argument is at esp + 0x3C. pushad and pushfd add 36
// bytes.
static void* construct_scene_view_trampoline = nullptr;
__declspec(naked) static void SceneViewConstructorStub() {
  __asm {
    pushad
    pushfd
    push dword ptr [esp + 36 + 0x3C]
    push ecx
    push dword ptr [esp + 44]
    call OnConstructSceneView
    add esp, 12
    popfd
    popad
    jmp construct_scene_view_trampoline
  }
}

// BatmanAC.exe's FViewInfo constructor from an FSceneView, __thiscall, ret 4. Returns the FViewInfo.
using ConstructViewInfoFunction = void*(__thiscall*)(void*, void*);
static ConstructViewInfoFunction construct_view_info_trampoline = nullptr;

static void* __fastcall OnConstructViewInfo(void* view_info, void*, void* scene_view) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  void* const result = construct_view_info_trampoline(view_info, scene_view);
  if (return_offset != VIEW_INFO_CONSTRUCTOR_RETURN_OFFSET) return result;
  RunAtBoundary("out of memory in the view info hook", [&]() {
    std::optional<WrittenJitter> jitter;
    scene_view_jitters.erase_if(reinterpret_cast<std::uintptr_t>(scene_view), [&](const auto& entry) {
      const auto& [view, written] = entry;
      jitter = written;
      return true;
    });
    if (jitter.has_value()) {
      // The renderer draws from its own copy. The HUD's Canvas keeps using the FSceneView, whose Project places
      // world-anchored HUD markers. Remove the jitter from its view-projection by subtracting ViewMatrix column 2 times
      // the offset.
      const Matrix4 view_matrix = EngineField<Matrix4>(scene_view, VIEW_MATRIX_FIELD);
      Matrix4 view_projection = EngineField<Matrix4>(scene_view, VIEW_VIEW_PROJECTION_MATRIX_FIELD);
      for (int row = 0; row < 4; ++row) {
        view_projection.m[row * 4 + 0] -= view_matrix.m[row * 4 + 2] * jitter->ndc[0];
        view_projection.m[row * 4 + 1] -= view_matrix.m[row * 4 + 2] * jitter->ndc[1];
      }
      std::memcpy(static_cast<std::byte*>(scene_view) + VIEW_VIEW_PROJECTION_MATRIX_FIELD, view_projection.m.data(), sizeof(Matrix4::m));
      view_info_jitters.insert_or_assign(reinterpret_cast<std::uintptr_t>(view_info), *jitter);
    }
  });
  return result;
}

// BatmanAC.exe's InitViews, __thiscall on the renderer with no stack arguments. When it returns in a player render,
// record the player's view per view state: its matrices without the jitter, its PreViewTranslation, and the engine's
// history reset. Exclude the instant-switch term when the camera's ViewTarget is the view state's previous one.
static void __fastcall OnInitViews(void* renderer, void*) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  // Each player render has one view. Otherwise OnRenderScene turns anti-aliasing off.
  const bool player_init_views = return_offset == RENDER_INIT_VIEWS_RETURN_OFFSET && render_bracket.render == SceneRender::PLAYER && EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD) == 1;
  const auto view_address = EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD);
  const auto* view = reinterpret_cast<const void*>(view_address);
  // The view state's copies from its previous InitViews, which this call tests and overwrites.
  struct PreviousInitViews {
    float time = 0.f;
    Matrix4 view_matrix = {};
    std::array<float, 3> origin = {};
  };
  std::optional<PreviousInitViews> previous_init_views;
  if (player_init_views) {
    if (const auto* state = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(view, VIEW_STATE_FIELD)); state != nullptr) {
      previous_init_views = PreviousInitViews{
          .time = EngineField<float>(state, VIEW_STATE_INIT_VIEWS_TIME_FIELD),
          .view_matrix = EngineField<Matrix4>(state, VIEW_STATE_INIT_VIEWS_VIEW_MATRIX_FIELD),
          .origin = EngineField<std::array<float, 3>>(state, VIEW_STATE_INIT_VIEWS_ORIGIN_FIELD),
      };
    }
  }
  init_views_trampoline(renderer);
  RunAtBoundary("out of memory in the InitViews hook", [&]() {
    if (!player_init_views) return;
    std::optional<WrittenJitter> recorded_jitter;
    view_info_jitters.if_contains(view_address, [&](const auto& entry) {
      const auto& [view_info, written] = entry;
      recorded_jitter = written;
    });
    const WrittenJitter jitter = recorded_jitter.value_or(WrittenJitter{});
    const auto state = EngineField<std::uintptr_t>(view, VIEW_STATE_FIELD);
    auto& [latest, earlier] = resolve_state.player_views[state];
    if (latest.render != resolve_state.player_render) {
      earlier = latest;
    }
    const auto view_flags = EngineField<std::uint32_t>(view, VIEW_FLAGS_FIELD);
    bool engine_history_reset = (view_flags & VIEW_FLAGS_HISTORY_RESET) != 0u;
    if (previous_init_views.has_value()) {
      // Recompute InitViews' terms other than the instant-switch bit, the same way it does. It skips the time gap, turn
      // and move tests while that bit is set. The state's matrix and origin copies now hold the view values that it
      // tested.
      const auto* image = reinterpret_cast<const void*>(game_image);
      const auto* engine = EngineField<const void*>(image, ENGINE_OFFSET);
      const auto* state_object = reinterpret_cast<const void*>(state);
      const auto& previous = *previous_init_views;
      const float family_time = EngineField<float>(EngineField<const void*>(view, VIEW_FAMILY_FIELD), FAMILY_INIT_VIEWS_TIME_FIELD);
      const bool time_reset = EngineField<float>(image, INIT_VIEWS_TIME_BEHIND_LIMIT_OFFSET) > family_time - previous.time
                              || EngineField<float>(image, INIT_VIEWS_TIME_MIN_OFFSET) > previous.time
                              || family_time > EngineField<float>(engine, ENGINE_PRIMITIVE_PROBABLY_VISIBLE_TIME_FIELD) + previous.time;
      const Matrix4 view_matrix = EngineField<Matrix4>(state_object, VIEW_STATE_INIT_VIEWS_VIEW_MATRIX_FIELD);
      // Take the cosine in double and store it as a float. Sum each axis's dot product in the order z, y, x.
      const auto min_axis_cosine = static_cast<float>(std::cos(static_cast<double>(EngineField<float>(engine, ENGINE_CAMERA_ROTATION_THRESHOLD_FIELD)) * (std::numbers::pi / 180.0)));
      std::array<float, 3> axis_dots = {};
      for (std::size_t axis = 0u; axis < axis_dots.size(); ++axis) {
        axis_dots[axis] = (view_matrix.m[8u + axis] * previous.view_matrix.m[8u + axis] + view_matrix.m[4u + axis] * previous.view_matrix.m[4u + axis]) + view_matrix.m[axis] * previous.view_matrix.m[axis];
      }
      const bool turned = std::ranges::any_of(axis_dots, [&](float axis_dot) { return min_axis_cosine > axis_dot; });
      const auto origin = EngineField<std::array<float, 3>>(state_object, VIEW_STATE_INIT_VIEWS_ORIGIN_FIELD);
      const float moved_x = origin[0] - previous.origin[0];
      const float moved_y = origin[1] - previous.origin[1];
      const float moved_z = origin[2] - previous.origin[2];
      const float moved_squared = (moved_z * moved_z + moved_y * moved_y) + moved_x * moved_x;
      const float translation_threshold = EngineField<float>(engine, ENGINE_CAMERA_TRANSLATION_THRESHOLD_FIELD);
      const bool reset_without_instant_switch = (view_flags & VIEW_FLAGS_RESET_BY_GLOBALS) != 0u || time_reset || turned || moved_squared > translation_threshold * translation_threshold;
      const bool instant_switch = (EngineField<std::uint32_t>(view, VIEW_SCENE_FLAGS_FIELD) & VIEW_INSTANT_SWITCH_FLAG) != 0u;
#ifndef NDEBUG
      // Without the instant-switch bit, InitViews evaluated every term itself, so the results must agree. Render
      // thread.
      static bool parity_warned = false;
      if (!instant_switch && reset_without_instant_switch != engine_history_reset && !parity_warned) {
        parity_warned = true;
        reshade::log::message(
            reshade::log::level::warning,
            std::format("batmanac upscaling: InitViews' history reset {} differs from the add-on's {} at player render {}: +0x1608 0x{:08X}, family time {}, "
                        "view state time {}, time terms {}, axis dot products {} {} {} against {}, moved squared {} against {} squared",
                        engine_history_reset, reset_without_instant_switch, resolve_state.player_render, view_flags, family_time, previous.time, time_reset,
                        axis_dots[0], axis_dots[1], axis_dots[2], min_axis_cosine, moved_squared, translation_threshold)
                .c_str());
      }
#endif
      if (instant_switch && jitter.view_target != 0u && jitter.view_target == earlier.view_target) {
        engine_history_reset = reset_without_instant_switch;
      }
    }
    latest = {
        .render = resolve_state.player_render,
        .view = {.view_matrix = EngineField<Matrix4>(view, VIEW_MATRIX_FIELD), .projection_matrix = UnjitteredProjection(view, jitter), .jitter_pixels = jitter.pixels},
        .jitter_ndc = jitter.ndc,
        .jittered = recorded_jitter.has_value(),
        .pre_view_translation = EngineField<std::array<float, 3>>(view, VIEW_PRE_VIEW_TRANSLATION_FIELD),
        .view_target = jitter.view_target,
        .engine_history_reset = engine_history_reset,
    };
    resolve_state.player_view_state = state;
    resolve_state.player_view = view_address;
    // Only the motion passes read the jitter buffer, and they run only with anti-aliasing on.
    if (aa_enabled == 0.f) return;

    ID3D11DeviceContext* immediate_context = nullptr;
    auto* native_device = reinterpret_cast<ID3D11Device*>(game_device.load()->get_native());
    if (resolve_state.jitter_buffer == nullptr) {
      const D3D11_BUFFER_DESC desc = {.ByteWidth = 16u, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
      if (const HRESULT result = native_device->CreateBuffer(&desc, nullptr, &resolve_state.jitter_buffer); FAILED(result)) {
        WarnOnce("cannot create the jitter constant buffer", result);
        TurnOffAntiAliasing("cannot create the jitter constant buffer");
        return;
      }
    }
    const bool has_previous = earlier.render + 1u == resolve_state.player_render;
    const std::array<float, 4> jitters = {latest.jitter_ndc[0], latest.jitter_ndc[1], (has_previous ? earlier.jitter_ndc[0] : 0.f), (has_previous ? earlier.jitter_ndc[1] : 0.f)};
    native_device->GetImmediateContext(&immediate_context);
    immediate_context->UpdateSubresource(resolve_state.jitter_buffer, 0u, nullptr, jitters.data(), 0u, 0u);
    immediate_context->Release();
  });
}

static void __fastcall OnRenderScene(void* renderer, void*) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  render_thread_id.store(GetCurrentThreadId(), std::memory_order_relaxed);
  SceneRender render = SceneRender::NONE;
  if (return_offset == VIEW_FAMILY_RENDER_RETURN_OFFSET) {
    const std::shared_lock lock(viewport_renderers.mutex);
    if (const auto viewport_renderer = viewport_renderers.renders.find(reinterpret_cast<std::uintptr_t>(renderer)); viewport_renderer != viewport_renderers.renders.end()) {
      const auto& [recorded_renderer, record] = *viewport_renderer;
      render = record.kind;
    }
  } else if (std::ranges::find(CAPTURE_RENDER_RETURN_OFFSETS, return_offset) != CAPTURE_RENDER_RETURN_OFFSETS.end()) {
    render = SceneRender::CAPTURE;
  }
  RunAtBoundary("out of memory at a scene render", [&]() {
    // A render from an unknown call site gets no motion, mask or replay, because its draws count as outside the scene
    // render. Log each case once.
    if (render == SceneRender::NONE) {
      const std::size_t unplaced = (return_offset == VIEW_FAMILY_RENDER_RETURN_OFFSET ? 0u : 1u);
      constexpr std::array<const char*, 2> UNPLACED_RENDERS = {"a view family's renderer not recorded at its construction in BeginRenderingViewFamily called from a call site read",
                                                               "a call site not read"};
      if (!unplaced_renders_logged[unplaced].exchange(true)) {
        reshade::log::message(reshade::log::level::warning,
                              std::format("batmanac upscaling: FSceneRenderer::Render from 0x{:08X}: {}; its draws get no motion, mask or replay",
                                          game_image + return_offset, UNPLACED_RENDERS[unplaced])
                                  .c_str());
      }
      return;
    }
    if (render == SceneRender::PLAYER) {
      // A view's last frame is taken from the previous player render. That is the previous render of its view state
      // only while each player render has one view.
      if (const auto view_count = EngineField<std::uint32_t>(renderer, RENDERER_VIEW_COUNT_FIELD); view_count != 1u && aa_enabled != 0.f) {
        TurnOffAntiAliasing(std::format("a player render with {} views; frames are read for one view per player render", view_count));
      }
      // Start of a player render. Do the per-frame work before its draws. Records made since the previous player render
      // returned use this render's frame.
      ForgetDestroyedBuffers();
      // After running out of memory since the last present, keep resolving off until that present turns anti-aliasing
      // off.
      aa_resolving.store(aa_enabled != 0.f && out_of_memory_operation.load() == nullptr && resolve_state.last_resolve_frame != UINT64_MAX
                         && resolve_state.last_resolve_frame + 1u == resolve_state.player_render);
      resolve_state.resolving_renders[resolve_state.player_render & 1u] = (aa_resolving.load() ? resolve_state.player_render : UINT64_MAX);
      ID3D11DeviceContext* immediate_context = nullptr;
      reinterpret_cast<ID3D11Device*>(game_device.load()->get_native())->GetImmediateContext(&immediate_context);
      ResetMotionBatch();
      for (ID3D11RenderTargetView* mask : {resolve_state.character_mask_rtv, resolve_state.character_depth_rtv}) {
        if (mask != nullptr) {
          immediate_context->ClearRenderTargetView(mask, CLEAR_COLOR.data());
        }
      }
      if (resolve_state.character_motion_rtv != nullptr) {
        immediate_context->ClearRenderTargetView(resolve_state.character_motion_rtv, MOTION_CLEAR_COLOR.data());
      }
      // Discard draws held back in a frame that never reached the upscaler.
      ClearRecordedDraws(false);
      // Erase records of engine objects that were destroyed on another thread, once this render is past the render of
      // the destruction. Only records made at or before that render are erased. Other destroyed objects stay queued.
      auto requeue_waiting = [](std::vector<EndedObject>* ended, std::vector<EndedObject>* queue) {
        const auto waiting = std::ranges::partition(*ended, [](const EndedObject& end) { return end.render < resolve_state.player_render; });
        queue->insert(queue->end(), waiting.begin(), waiting.end());
        ended->erase(waiting.begin(), waiting.end());
      };
      std::vector<EndedObject> ended_pools;
      std::vector<EndedObject> ended_instances;
      {
        const std::unique_lock lock(mesh_particles.mutex);
        ended_pools.swap(mesh_particles.ended_pools);
        ended_instances.swap(mesh_particles.ended_instances);
        requeue_waiting(&ended_pools, &mesh_particles.ended_pools);
        requeue_waiting(&ended_instances, &mesh_particles.ended_instances);
      }
      std::vector<EndedObject> ended_materials;
      std::vector<EndedObject> ended_proxies;
      std::vector<EndedObject> ended_mesh_objects;
      std::vector<EndedObject> ended_resources;
      {
        const std::unique_lock lock(ended_objects.mutex);
        ended_materials.swap(ended_objects.materials);
        ended_proxies.swap(ended_objects.material_proxies);
        ended_mesh_objects.swap(ended_objects.mesh_objects);
        ended_resources.swap(ended_objects.render_resources);
        requeue_waiting(&ended_materials, &ended_objects.materials);
        requeue_waiting(&ended_proxies, &ended_objects.material_proxies);
        requeue_waiting(&ended_mesh_objects, &ended_objects.mesh_objects);
        requeue_waiting(&ended_resources, &ended_objects.render_resources);
      }
      // Erases the record of a pool or CPU-instanced emitter, unless its newest render (stored first) is later than the
      // destruction.
      auto erase_drawn = [](auto* drawn_records, const EndedObject& ended) {
        const auto drawn = drawn_records->find(ended.address);
        if (drawn == drawn_records->end()) return;
        const auto& [address, renders] = *drawn;
        if (renders[0].frame != UINT64_MAX && renders[0].frame > ended.render) return;
        drawn_records->erase(drawn);
      };
      for (const EndedObject& ended : ended_pools) {
        erase_drawn(&resolve_state.drawn_pools, ended);
        EraseListedRecords(KeyedObject::POOL, ended.address, ended.render);
      }
      for (const EndedObject& ended : ended_instances) {
        erase_drawn(&resolve_state.drawn_instanced_emitters, ended);
        EraseListedRecords(KeyedObject::EMITTER_INSTANCE, ended.address, ended.render);
      }
      for (const EndedObject& ended : ended_materials) {
        const auto time_reads = resolve_state.material_time_reads.find(ended.address);
        if (time_reads == resolve_state.material_time_reads.end()) continue;
        const auto& [material, reads] = *time_reads;
        if (reads.frame != UINT64_MAX && reads.frame > ended.render) continue;
        resolve_state.material_time_reads.erase(time_reads);
      }
      for (const EndedObject& ended : ended_mesh_objects) {
        EraseListedRecords(KeyedObject::MESH_OBJECT, ended.address, ended.render);
      }
      // Vertex factories are the only render resources used in keys.
      for (const EndedObject& ended : ended_resources) {
        EraseListedRecords(KeyedObject::VERTEX_FACTORY, ended.address, ended.render);
      }
      // Sort destroyed material proxies by address, with the latest destruction of an address last, for the drawn
      // material entries below.
      std::ranges::sort(ended_proxies, {}, [](const EndedObject& ended) { return std::pair(ended.address, ended.render); });
      resolve_state.rendering_thread_starts[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .count = rendering_thread_starts.load()};
      resolve_state.render_times[resolve_state.player_render & 1u] = {
          .frame = resolve_state.player_render,
          .times = {EngineField<std::uint32_t>(renderer, RENDERER_WORLD_TIME_FIELD), EngineField<std::uint32_t>(renderer, RENDERER_REAL_TIME_FIELD)}};
      resolve_state.last_times_values.clear();
      resolve_state.last_render_lod_fades.clear();
      {
        // A proxy keeps its mask only because of stamps from this render and last render. Keep stamps longer, because a
        // time-reads walk last used two renders ago is still compared with the stamps written since.
        const std::unique_lock lock(proxy_material_records.mutex);
        std::erase_if(proxy_material_records.resolution_stamps, [](const auto& entry) {
          const auto& [address, stamp] = entry;
          return stamp + 2u < resolve_state.player_render;
        });
      }
      resolve_state.unselected_material_colors[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .color = UnselectedMaterialColor()};
      // Adds and foliage values are read only by the render that follows them.
      std::erase_if(resolve_state.added_scene_infos, [](const auto& entry) {
        const auto& [scene_info, added_frame] = entry;
        return added_frame < resolve_state.player_render;
      });
      std::erase_if(resolve_state.foliage_before_updates, [](const auto& entry) {
        const auto& [proxy, before_update] = entry;
        return before_update.frame < resolve_state.player_render;
      });
      {
        // A free is only compared with the record of a cached build or waiting fill made before it. Erase a free that
        // is older than all of them, or whose address is in none of their keys.
        // Keep a restructure while a cached or waiting record of its component exists. Without one, the component's
        // later fills read none and pair only with each other.
        const std::unique_lock lock(rope_fills.mutex);
        rope_fills.player_render = resolve_state.player_render;
        auto visit_kept_fills = [](const auto& visit) {
          for (const auto& [render_data, fill] : rope_fills.fills) {
            visit(fill);
          }
          for (const auto& [proxy, builds] : resolve_state.rope_builds) {
            for (const RopeBuild& build : builds.kept) {
              if (build.fill.has_value()) {
                visit(*build.fill);
              }
            }
          }
        };
        std::uint64_t oldest_fill = rope_fills.serial;
        visit_kept_fills([&](const RopeFill& fill) { oldest_fill = std::min(oldest_fill, fill.serial); });
        std::erase_if(rope_fills.freed, [&](const auto& entry) {
          const auto& [address, freed_serial] = entry;
          if (freed_serial <= oldest_fill) return true;
          bool named = false;
          visit_kept_fills([&](const RopeFill& fill) { named = named || std::ranges::any_of(fill.keys, [&](const RopePointKey& key) { return key.object == address; }); });
          return !named;
        });
        std::erase_if(rope_fills.restructured, [&](const auto& entry) {
          const auto& [component, restructure_serial] = entry;
          bool component_kept = false;
          visit_kept_fills([&](const RopeFill& fill) { component_kept = component_kept || fill.leaf_tree_component == component; });
          return !component_kept;
        });
      }
      // Erase an entry when its proxy was released and the entry was last drawn at or before the release. Entries of
      // long-lived proxies end only this way. Erase the others (stack and temporary proxies, whose release is not
      // hooked) two renders after their last draw.
      auto proxy_ended = [&](const DrawnMaterialValues& drawn) {
        const auto [first, last] = std::ranges::equal_range(ended_proxies, drawn.proxy, {}, &EndedObject::address);
        return first != last && std::ranges::all_of(drawn.frames, [&](std::uint64_t read) { return read == UINT64_MAX || read <= std::prev(last)->render; });
      };
      std::erase_if(resolve_state.drawn_material_values, [&](auto& entry) {
        auto& [scene_info, entries] = entry;
        std::erase_if(entries, [&](const DrawnMaterialValues& drawn) {
          if (proxy_ended(drawn)) {
            return true;
          }
          return !drawn.kept_proxy && std::ranges::none_of(drawn.frames, [](std::uint64_t read) { return read != UINT64_MAX && read + 2u >= resolve_state.player_render; });
        });
        return entries.empty();
      });
      std::erase_if(resolve_state.replaced_poses, [](const auto& entry) {
        const auto& [mesh_object, pose] = entry;
        return pose.frame < resolve_state.player_render;
      });
      std::erase_if(resolve_state.replaced_palettes, [](const auto& entry) {
        const auto& [palette_array, palette] = entry;
        return palette.frame < resolve_state.player_render;
      });
      std::erase_if(resolve_state.proxy_transforms, [](const auto& entry) {
        const auto& [proxy, transform] = entry;
        return transform.frame < resolve_state.player_render;
      });
      // Release the constant copies of draws not seen for two frames (meshes out of view). They are also released when
      // their engine objects are destroyed.
      for (auto entry = resolve_state.captured_constants.begin(); entry != resolve_state.captured_constants.end();) {
        auto& [draw_key, captured] = *entry;
        if (captured.frame == UINT64_MAX || captured.frame + 2u < resolve_state.player_render) {
          UnlistRecordKey(HashedRecord::CAPTURED_CONSTANTS, draw_key, captured.listed_under);
          ReleaseCapturedConstants(&captured);
          entry = resolve_state.captured_constants.erase(entry);
        } else {
          ++entry;
        }
      }
    #ifndef NDEBUG
      // The counters cover 120 player renders. With anti-aliasing off they are reset without logging.
      if (resolve_state.player_render - resolve_state.last_logged_frame >= 120u) {
        resolve_state.last_logged_frame = resolve_state.player_render;
        if (aa_enabled != 0.f) {
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac upscaling: last 120 frames: {} group-6 runner entries, {} resolves, host wait {:.2f} ms per resolve (max {:.2f}), {} moving draws with motion, {} without, {} captured draws, {} particle draws held back",
                                            resolve_state.runner_entries, resolve_state.resolves,
                                            resolve_state.host_wait_milliseconds / std::max(resolve_state.resolves, 1u), resolve_state.host_wait_max_milliseconds,
                                            resolve_state.motion_draws, resolve_state.motion_fallbacks, resolve_state.captured_constants.size(), resolve_state.recorded_particle_draws)
                                    .c_str());
          std::string skips;
          for (std::size_t index = 0u; index < resolve_state.skips.size(); ++index) {
            if (resolve_state.skips[index] != 0u) {
              skips += std::format("{}{} {}", (skips.empty() ? "" : "; "), resolve_state.skips[index], SKIP_INFO[index].text);
            }
          }
          reshade::log::message(reshade::log::level::info, std::format("batmanac skips, last 120 frames: {}", (skips.empty() ? "none" : skips)).c_str());
        }
        resolve_state.runner_entries = 0u;
        resolve_state.resolves = 0u;
        resolve_state.host_wait_milliseconds = 0.0;
        resolve_state.host_wait_max_milliseconds = 0.0;
        resolve_state.motion_draws = 0u;
        resolve_state.motion_fallbacks = 0u;
        resolve_state.recorded_particle_draws = 0u;
        resolve_state.skips = {};
      }
    #endif
      immediate_context->Release();
    }
  });
  if (render == SceneRender::NONE) {
    render_scene_trampoline(renderer);
    return;
  }
  const auto engine_frame = EngineField<std::uint32_t>(renderer, RENDERER_FRAME_NUMBER_FIELD);
  const RenderBracket outer_bracket = render_bracket;
  render_bracket = {.render = render, .engine_frame = engine_frame};
  render_scene_trampoline(renderer);
  render_bracket = outer_bracket;
  // A capture or extra-family render can bind twins before the player render's upscale attempt. Restore the game's
  // samplers after it too.
  if (!BindsBiasedSamplers()) {
    RestoreGameSamplers(reinterpret_cast<ID3D11DeviceContext*>(game_queue.load()->get_immediate_command_list()->get_native()));
  }
  if (render == SceneRender::PLAYER) {
    ++resolve_state.player_render;
    {
      const std::unique_lock lock(shared_player_render.mutex);
      shared_player_render.value = resolve_state.player_render;
    }
  }
}

// Runs call as an engine call after the fog. When marks is true, the draws inside it are marked. Returns the call's
// result.
template <typename Call>
static std::uintptr_t InAfterFogCall(AfterFogBracket bracket, bool marks, const Call& call) {
  if (!marks) return call();
  if (render_bracket.after_fog_calls == 0u) {
    render_bracket.after_fog_bracket = bracket;
  }
  ++render_bracket.after_fog_calls;
  const std::uintptr_t result = call();
  --render_bracket.after_fog_calls;
  return result;
}

[[nodiscard]] static bool InGroupOneRenderDPGEnd() {
  return render_bracket.scene_group == 1u;
}

[[nodiscard]] static bool IsLaterGroup(std::uint32_t group) {
  return group >= 2u && group <= 5u;
}

static std::uintptr_t __fastcall OnPostProcessRunner(void* renderer, void*, std::uint32_t group, std::uint32_t lighting_only) {
  const auto return_address = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
  const std::uintptr_t return_offset = return_address - game_image;
  const bool world_effects = (return_offset == WORLD_EFFECTS_RUNNER_RETURN_OFFSET && InGroupOneRenderDPGEnd());
  RunAtBoundary("out of memory at the upscaler entry", [&]() {
    if (return_offset == GROUP6_RUNNER_RETURN_OFFSET && render_bracket.render == SceneRender::PLAYER) {
      OnUpscalerEntry(renderer, UpscalePlace::GROUP6);
    }
    if (world_effects && render_bracket.render == SceneRender::PLAYER && aa_enabled != 0.f) {
      const auto views = EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD);
      const bool group_one_effect = std::ranges::any_of(std::views::iota(0, std::max(EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD), 0)), [&](std::int32_t i) {
        return CountGroupOneEffectProxies(reinterpret_cast<const void*>(views + static_cast<std::uintptr_t>(i) * VIEW_STRIDE)) != 0u;
      });
      if (group_one_effect) {
        resolve_state.group_three_upscale_render = resolve_state.player_render;
        OnUpscalerEntry(renderer, UpscalePlace::GROUP_ONE_EFFECTS);
      }
    }
  });
  return InAfterFogCall(AfterFogBracket::WORLD_MATERIAL_EFFECTS, world_effects, [&]() { return post_process_runner_trampoline(renderer, group, lighting_only); });
}

static std::uintptr_t __fastcall OnRenderDPGEnd(void* renderer, void*, std::uint32_t group, std::uint32_t second, std::uint32_t third, std::uint32_t fourth) {
  const std::optional<std::uint32_t> outer_group = render_bracket.scene_group;
  render_bracket.scene_group = group;
  const std::uintptr_t result = InAfterFogCall(AfterFogBracket::RENDER_DPG_END, IsLaterGroup(group),
                                               [&]() { return render_dpg_end_trampoline(renderer, group, second, third, fourth); });
  render_bracket.scene_group = outer_group;
  return result;
}

// Group 2 begins only for views with x-ray, scan or thermal on. Groups 2-3 then clear the scene depth and overwrite the
// scene alpha that the held-back draws depth-tested and faded against at their original draw. While there are held-back
// draws, copy both here, as group 1 left them.
// A render flagged at group 1's effect call (a view with a group-1 effect) is upscaled when group 3 begins, because
// group 3's depth pass clears the depth that group 2 tested against. Any other player render copies that depth here for
// its upscale.
static std::uintptr_t __fastcall OnGroupBegin(void* renderer, void*, std::uint32_t group, std::uint32_t second, std::uint32_t third, std::uint32_t fourth) {
  RunAtBoundary("out of memory at the upscaler entry", [&]() {
    const bool player_render = (render_bracket.render == SceneRender::PLAYER);
    if (group == 3u && player_render && resolve_state.group_three_upscale_render == resolve_state.player_render) {
      OnUpscalerEntry(renderer, UpscalePlace::GROUP_THREE_BEGIN);
    }
    // Without the engine's depth texture and its view, the upscale turns anti-aliasing off and logs the reason.
    const SceneDepthTexture scene_depth = ReadSceneDepthTexture();
    const bool copies_group_one = (group == 2u && player_render && particle_recorder.count != 0u && scene_depth.texture != nullptr);
    // A render upscaled at the group-6 call reads the scene depth as groups 1-2 left it.
    const bool copies_group_three_depth = (group == 3u && player_render && aa_enabled != 0.f && scene_depth.srv != nullptr
                                           && resolve_state.group_three_upscale_render != resolve_state.player_render);
    if (copies_group_one || copies_group_three_depth) {
      reshade::api::command_queue* queue = game_queue.load();
      // ReShade fires init_command_queue for the immediate context right after the device's init_device.
      assert(queue != nullptr);
      auto* context = reinterpret_cast<ID3D11DeviceContext*>(queue->get_immediate_command_list()->get_native());
      // Recreates the copy when the engine texture's description changes, and sets recreated.
      auto copy_texture = [&](ID3D11Texture2D* source, ID3D11Texture2D** copy, bool* recreated, std::string_view failure) {
        D3D11_TEXTURE2D_DESC source_desc = {};
        source->GetDesc(&source_desc);
        D3D11_TEXTURE2D_DESC copy_desc = {};
        if (*copy != nullptr) {
          (*copy)->GetDesc(&copy_desc);
        }
        *recreated = (*copy == nullptr || std::memcmp(&copy_desc, &source_desc, sizeof(source_desc)) != 0);
        if (*recreated) {
          if (*copy != nullptr) {
            (*copy)->Release();
            *copy = nullptr;
          }
          ID3D11Device* device = nullptr;
          source->GetDevice(&device);
          const HRESULT result = device->CreateTexture2D(&source_desc, nullptr, copy);
          device->Release();
          if (FAILED(result)) {
            WarnOnce(failure, result);
            return false;
          }
        }
        context->CopyResource(*copy, source);
        return true;
      };
      if (copies_group_three_depth) {
        bool recreated = false;
        const bool copied = copy_texture(scene_depth.texture, &resolve_state.group_three_depth, &recreated, "cannot create a copy of the scene depth at group 3's begin");
        if (recreated && resolve_state.group_three_depth_srv != nullptr) {
          resolve_state.group_three_depth_srv->Release();
          resolve_state.group_three_depth_srv = nullptr;
        }
        if (copied && resolve_state.group_three_depth_srv == nullptr) {
          D3D11_SHADER_RESOURCE_VIEW_DESC view_desc = {};
          scene_depth.srv->GetDesc(&view_desc);
          ID3D11Device* device = nullptr;
          context->GetDevice(&device);
          if (const HRESULT result = device->CreateShaderResourceView(resolve_state.group_three_depth, &view_desc, &resolve_state.group_three_depth_srv); FAILED(result)) {
            WarnOnce("cannot create a view of the scene depth copied at group 3's begin", result);
          }
          device->Release();
        }
        if (copied && resolve_state.group_three_depth_srv != nullptr) {
          resolve_state.group_three_depth_render = resolve_state.player_render;
        } else {
          TurnOffAntiAliasing("cannot copy the scene depth before group 3 clears it");
        }
      }
      if (copies_group_one) {
        constexpr std::string_view GROUP_ONE_COPY_FAILURE = "cannot create a copy of depth priority group 1's scene depth or color; the replay keeps the engine's";
        bool depth_recreated = false;
        bool scene_recreated = false;
        const bool depth_copied = copy_texture(scene_depth.texture, &resolve_state.group_one_depth, &depth_recreated, GROUP_ONE_COPY_FAILURE);
        if (depth_recreated) {
          for (ID3D11DepthStencilView*& view : resolve_state.group_one_depth_views) {
            if (view != nullptr) {
              view->Release();
              view = nullptr;
            }
          }
        }
        const bool scene_copied = copy_texture(ReadSceneColorSurface().texture, &resolve_state.group_one_scene, &scene_recreated, GROUP_ONE_COPY_FAILURE);
        if (scene_recreated && resolve_state.group_one_scene_srv != nullptr) {
          resolve_state.group_one_scene_srv->Release();
          resolve_state.group_one_scene_srv = nullptr;
        }
        if (scene_copied && resolve_state.group_one_scene_srv == nullptr) {
          ID3D11Device* device = nullptr;
          resolve_state.group_one_scene->GetDevice(&device);
          if (const HRESULT result = device->CreateShaderResourceView(resolve_state.group_one_scene, nullptr, &resolve_state.group_one_scene_srv); FAILED(result)) {
            WarnOnce("cannot create a view of depth priority group 1's scene color copy; the replay keeps the engine's", result);
          }
          device->Release();
        }
        if (depth_copied && scene_copied && resolve_state.group_one_scene_srv != nullptr) {
          resolve_state.group_one_copy_render = resolve_state.player_render;
        }
      }
    }
  });
  const std::uintptr_t result = InAfterFogCall(AfterFogBracket::GROUP_BEGIN, IsLaterGroup(group), [&]() { return group_begin_trampoline(renderer, group, second, third, fourth); });
  return result;
}

static std::uintptr_t __fastcall OnDistortion(void* renderer, void*, std::uint32_t group) {
  return InAfterFogCall(AfterFogBracket::DISTORTION, InGroupOneRenderDPGEnd(), [&]() { return distortion_trampoline(renderer, group); });
}

static std::uintptr_t __fastcall OnTranslucency(void* renderer, void*, std::uint32_t group) {
  return InAfterFogCall(AfterFogBracket::TRANSLUCENCY, InGroupOneRenderDPGEnd(), [&]() { return translucency_trampoline(renderer, group); });
}

static std::uintptr_t __fastcall OnRadialBlur(void* renderer, void*, std::uint32_t first, std::uint32_t second) {
  return InAfterFogCall(AfterFogBracket::RADIAL_BLUR, InGroupOneRenderDPGEnd(), [&]() { return radial_blur_trampoline(renderer, first, second); });
}

static std::uintptr_t __fastcall OnLightShafts(void* renderer, void*) {
  return InAfterFogCall(AfterFogBracket::LIGHT_SHAFTS, InGroupOneRenderDPGEnd(), [&]() { return light_shafts_trampoline(renderer); });
}

static std::uintptr_t __fastcall OnVelocities(void* renderer, void*, std::uint32_t group) {
  return InAfterFogCall(AfterFogBracket::VELOCITIES, InGroupOneRenderDPGEnd(), [&]() { return velocities_trampoline(renderer, group); });
}

}  // namespace batmanac::upscaling
