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
  // A held-back material: the object's name and each outer's up to the package (outer none), none of them numbered.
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
  // The museum glass drawn by a scene caller writes a glass depth, unless the engine moved its primitive this frame.
  if (bracket.held_back == EffectDraw::NONE && std::ranges::find(TRANSLUCENCY_SCENE_RETURN_OFFSETS, return_offset) != TRANSLUCENCY_SCENE_RETURN_OFFSETS.end()
      && DrawsMuseumGlass(proxy)) {
    bracket.museum_glass = true;
    if (const auto moved = resolve_state.proxy_transforms.find(reinterpret_cast<std::uintptr_t>(scene_info)); moved != resolve_state.proxy_transforms.end()) {
      const auto& [moved_scene_info, transform] = *moved;
      bracket.museum_glass = transform.frame != resolve_state.player_render;
    }
#ifndef NDEBUG
    ++resolve_state.draw_bracket.museum_glass[0];
    resolve_state.draw_bracket.museum_glass[1] += (bracket.museum_glass ? 0u : 1u);
#endif
  }
  translucency_bracket = bracket;
  const std::uint32_t result = translucency_draw_trampoline(view, context, mesh, back_face, pre_fog, scene_info, hit_proxy);
  translucency_bracket = outer;
  return result;
}

#ifndef NDEBUG
// BatmanAC.exe's FViewport::Draw(should present), __thiscall, ret 4, on the game thread: it calls the viewport client's
// Draw, whose players' BeginRenderingViewFamily builds the player renderer inside this call.
using ViewportDrawFunction = void(__thiscall*)(void*, std::uint32_t);
static ViewportDrawFunction viewport_draw_trampoline = nullptr;
// The FViewport::Draw call in progress on this thread (VIEWPORT_DRAW_RETURN_OFFSETS index, or VIEWPORT_DRAW_CALLER_NOT_READ);
// empty outside any.
static thread_local std::optional<std::uint8_t> viewport_draw_call;
static std::atomic<bool> other_viewport_draw_call_logged = false;
static std::atomic<bool> player_renderer_outside_viewport_draw_logged = false;

static void __fastcall OnViewportDraw(void* viewport, void*, std::uint32_t should_present) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  const auto caller = std::ranges::find(VIEWPORT_DRAW_RETURN_OFFSETS, return_offset);
  if (caller == VIEWPORT_DRAW_RETURN_OFFSETS.end() && !other_viewport_draw_call_logged.exchange(true)) {
    RunAtBoundary("out of memory in the viewport draw hook", [&]() {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: FViewport::Draw called from 0x{:08X}, a call site not read; its player renders count under a caller not read",
                                        game_image + return_offset)
                                .c_str());
    });
  }
  const std::optional<std::uint8_t> outer_call = viewport_draw_call;
  // A caller not found gives the end's index, VIEWPORT_DRAW_CALLER_NOT_READ.
  viewport_draw_call = static_cast<std::uint8_t>(caller - VIEWPORT_DRAW_RETURN_OFFSETS.begin());
  viewport_draw_trampoline(viewport, should_present);
  viewport_draw_call = outer_call;
}
#endif

// BatmanAC.exe's BeginRenderingViewFamily(canvas, view family), cdecl, on the game thread: it raises the engine frame,
// builds the family's FSceneRenderer and queues its Render; without a rendering thread it runs that Render before it
// returns. The viewport client's Draw calls it for the players' family and, before that, for an extra family of the
// game's own.
using BeginRenderingViewFamilyFunction = void*(__cdecl*)(void*, void*);
static BeginRenderingViewFamilyFunction begin_rendering_view_family_trampoline = nullptr;
// The kind of the BeginRenderingViewFamily call in progress on this thread, by its caller (NONE for a caller not read);
// empty outside the call. The renderer's constructor runs inside the call, on this thread.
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
  // The matched names' indices, from the engine's lookup once each name is in the table; the render thread compares
  // objects' names by index.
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

// The viewport families' renderers by kind, from their construction until their destruction.
struct ViewportRenderer {
  SceneRender kind = SceneRender::NONE;
#ifndef NDEBUG
  // The FViewport::Draw call it was built in, OUTSIDE_VIEWPORT_DRAW or VIEWPORT_DRAW_NOT_HOOKED.
  std::uint8_t viewport_draw_caller = OUTSIDE_VIEWPORT_DRAW;
#endif
};
struct ViewportRenderers {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, ViewportRenderer> renders;
};
static ViewportRenderers viewport_renderers;

// BatmanAC.exe's FSceneRenderer constructor(view family, hit proxy consumer, canvas transform, is scene capture),
// __thiscall, ret 10h. BeginRenderingViewFamily constructs the renderer before it queues or runs its Render, so the kind
// is recorded before any Render of it.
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
#ifndef NDEBUG
        record.viewport_draw_caller = (viewport_draw_trampoline == nullptr ? VIEWPORT_DRAW_NOT_HOOKED : viewport_draw_call.value_or(OUTSIDE_VIEWPORT_DRAW));
        if (render == SceneRender::PLAYER && record.viewport_draw_caller == OUTSIDE_VIEWPORT_DRAW && !player_renderer_outside_viewport_draw_logged.exchange(true)) {
          reshade::log::message(reshade::log::level::warning, "batmanac upscaling: a player renderer built outside any FViewport::Draw call; its renders count under outside FViewport::Draw");
        }
#endif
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

// BatmanAC.exe's FSceneRenderer destructor, __thiscall: a renderer's record goes with it, so a later renderer at the same
// address never finds it.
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

// BatmanAC.exe's post-process runner (depth priority group, lighting only), RenderDPGEnd and the group begin (depth
// priority group first, three more), and the engine calls after the fog: __thiscall on the scene renderer.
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

// The jitter a player CalcSceneView wrote, until the FSceneView constructor it calls next on this thread: the projection
// local it was written into, and the jitter.
struct PendingJitter {
  const Matrix4* projection = nullptr;
  // Empty when the projection got no sample.
  std::optional<WrittenJitter> jitter;
};
static thread_local PendingJitter pending_jitter;
// Game thread: the player views' Halton sample.
static std::atomic<std::uint32_t> jitter_index = 0u;
// The jitter of each player FSceneView, from its constructor until the renderer's constructor builds its FViewInfo.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, WrittenJitter, std::shared_mutex> scene_view_jitters;

// size_x and size_y: CalcSceneView's view size in pixels; local_player: its LocalPlayer.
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
  // M[2][3] is 1, so clip w is view depth: adding to M[2][0..1] shifts the image by a constant NDC offset.
  // NDC y points up, pixel rows go down.
  const WrittenJitter jitter = {
      .pixels = {jitter_x_pixels, jitter_y_pixels},
      .ndc = {2.f * jitter_x_pixels / static_cast<float>(*size_x), -2.f * jitter_y_pixels / static_cast<float>(*size_y)},
      .view_target = view_target,
  };
  projection_matrix->m[8] += jitter.ndc[0];
  projection_matrix->m[9] += jitter.ndc[1];
  pending_jitter.jitter = jitter;
}

// Patched over CalcSceneView's `push 8; push 0x710` before `appMalloc(sizeof(FSceneView))`. There, esp points
// at the function's locals: SizeY at +0x28, SizeX at +0x2C, ProjectionMatrix at +0x194; ebx holds the LocalPlayer.
// pushad and pushfd add 36 bytes, the saved ebx at +20.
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
    // Any other view erases the record of an earlier view at this address that never reached a renderer.
    if (player_view && pending_jitter.jitter.has_value()) {
      scene_view_jitters.insert_or_assign(scene_view, *pending_jitter.jitter);
    } else {
      scene_view_jitters.erase(scene_view);
    }
    if (!player_view) return;
    pending_jitter = {};
  });
}

// BatmanAC.exe's FSceneView constructor, __thiscall with 27 stack arguments, entered here: ecx is the FSceneView, the
// return address at esp and the projection argument at esp + 0x3C. pushad and pushfd add 36 bytes.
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

// BatmanAC.exe's FViewInfo constructor from an FSceneView, __thiscall, ret 4; it returns the FViewInfo.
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
      // The renderer draws from its own copy; the FSceneView stays with the HUD's Canvas, whose Project places
      // world-anchored HUD markers. Its view-projection drops the jitter's term: ViewMatrix column 2 times the offset.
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

// BatmanAC.exe's InitViews, __thiscall on the renderer without stack arguments. At its exit in a player render, the
// player's view is recorded per view state: its matrices with the jitter taken out, its PreViewTranslation, and the
// engine's history reset, without its instant-switch term when the camera's ViewTarget is the view state's previous one.
static void __fastcall OnInitViews(void* renderer, void*) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  // One view per player render: OnRenderScene turns anti-aliasing off otherwise.
  const bool player_init_views = return_offset == RENDER_INIT_VIEWS_RETURN_OFFSET && render_bracket.render == SceneRender::PLAYER && EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD) == 1;
  const auto view_address = EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD);
  const auto* view = reinterpret_cast<const void*>(view_address);
  // The view state's copies from its previous InitViews, which this one tests and overwrites.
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
      // InitViews' terms besides the instant-switch bit, computed as it does (it skips the gap and the turn and move tests
      // while that bit is set). The state's matrix and origin copies now hold the view's values it tested.
      const auto* image = reinterpret_cast<const void*>(game_image);
      const auto* engine = EngineField<const void*>(image, ENGINE_OFFSET);
      const auto* state_object = reinterpret_cast<const void*>(state);
      const auto& previous = *previous_init_views;
      const float family_time = EngineField<float>(EngineField<const void*>(view, VIEW_FAMILY_FIELD), FAMILY_INIT_VIEWS_TIME_FIELD);
      const bool time_reset = EngineField<float>(image, INIT_VIEWS_TIME_BEHIND_LIMIT_OFFSET) > family_time - previous.time
                              || EngineField<float>(image, INIT_VIEWS_TIME_MIN_OFFSET) > previous.time
                              || family_time > EngineField<float>(engine, ENGINE_PRIMITIVE_PROBABLY_VISIBLE_TIME_FIELD) + previous.time;
      const Matrix4 view_matrix = EngineField<Matrix4>(state_object, VIEW_STATE_INIT_VIEWS_VIEW_MATRIX_FIELD);
      // The cosine is taken in double precision and stored as a float; each axis's dot product is summed z, y, x.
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
      // Without the instant-switch bit InitViews ran every term itself. Render thread.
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
    // The jitter buffer is read only by the motion passes, which run with anti-aliasing on.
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
#ifndef NDEBUG
  resolve_state.draw_bracket.renders_inside_view_family_call += (view_family_call.has_value() ? 1u : 0u);
#endif
  SceneRender render = SceneRender::NONE;
#ifndef NDEBUG
  std::optional<std::uint8_t> viewport_draw_caller;
#endif
  if (return_offset == VIEW_FAMILY_RENDER_RETURN_OFFSET) {
    const std::shared_lock lock(viewport_renderers.mutex);
    if (const auto viewport_renderer = viewport_renderers.renders.find(reinterpret_cast<std::uintptr_t>(renderer)); viewport_renderer != viewport_renderers.renders.end()) {
      const auto& [recorded_renderer, record] = *viewport_renderer;
      render = record.kind;
#ifndef NDEBUG
      viewport_draw_caller = record.viewport_draw_caller;
#endif
    }
  } else if (std::ranges::find(CAPTURE_RENDER_RETURN_OFFSETS, return_offset) != CAPTURE_RENDER_RETURN_OFFSETS.end()) {
    render = SceneRender::CAPTURE;
  }
  RunAtBoundary("out of memory at a scene render", [&]() {
#ifndef NDEBUG
    if (render == SceneRender::PLAYER) {
      // A player render's kind comes only from its record, which holds the caller too.
      assert(viewport_draw_caller.has_value());
      ++resolve_state.draw_bracket.player_renders_by_viewport_draw[*viewport_draw_caller];
      // Kept per engine tick, which only its hook ends.
      if (tick_rendering_tickables_trampoline != nullptr) {
        resolve_state.tick_player_render_callers.push_back(*viewport_draw_caller);
        ++resolve_state.player_renders_in_tick;
      }
    }
#endif
    // A render not placed by the engine's call sites gets no motion, mask or replay: its draws count as outside the scene
    // render. Each case is logged once.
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
      // A view's last frame is the previous player render, which is the previous render of its view state only while each
      // player render has one view.
      if (const auto view_count = EngineField<std::uint32_t>(renderer, RENDERER_VIEW_COUNT_FIELD); view_count != 1u && aa_enabled != 0.f) {
        TurnOffAntiAliasing(std::format("a player render with {} views; frames are read for one view per player render", view_count));
      }
      // A player render starts: the per-frame work, before its draws. Records taken since the previous player render returned
      // carry this render's frame.
      ForgetDestroyedBuffers();
      // Out of memory since the last present, resolving stays off until that present turns anti-aliasing off.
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
    #ifndef NDEBUG
      resolve_state.previous_draw_occurrences = std::move(resolve_state.draw_occurrences);
      resolve_state.draw_occurrences.clear();
      resolve_state.previous_factory_free_keys = std::move(resolve_state.factory_free_keys);
      resolve_state.factory_free_keys.clear();
      resolve_state.previous_pool_key_parts = std::move(resolve_state.pool_key_parts);
      resolve_state.pool_key_parts.clear();
    #endif
    #ifndef NDEBUG
      std::erase_if(resolve_state.rigid_routing.proxy_transforms_seen, [](const auto& entry) {
        const auto& [scene_info, seen] = entry;
        return std::ranges::all_of(seen, [](const auto& frame_seen) { return frame_seen.frame == UINT64_MAX || frame_seen.frame + 1u < resolve_state.player_render; });
      });
    #endif
      // Draws held back in a frame without an upscaler entry are dropped.
      ClearRecordedDraws(false);
      // Engine objects whose end ran on another thread take their records made at or before that end's render once this
      // render is past it; the others wait in their queue.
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
      // A pool or CPU-instanced emitter's record: its newest render first.
      auto erase_drawn = [](auto* drawn_records, const EndedObject& ended) {
        const auto drawn = drawn_records->find(ended.address);
        if (drawn == drawn_records->end()) return 0u;
        const auto& [address, renders] = *drawn;
        if (renders[0].frame != UINT64_MAX && renders[0].frame > ended.render) return 0u;
        drawn_records->erase(drawn);
        return 1u;
      };
      for (const EndedObject& ended : ended_pools) {
        [[maybe_unused]] const std::uint32_t erased = erase_drawn(&resolve_state.drawn_pools, ended);
    #ifndef NDEBUG
        resolve_state.ended_records.pools += erased;
    #endif
        EraseListedRecords(KeyedObject::POOL, ended.address, ended.render);
      }
      for (const EndedObject& ended : ended_instances) {
        [[maybe_unused]] const std::uint32_t erased = erase_drawn(&resolve_state.drawn_instanced_emitters, ended);
    #ifndef NDEBUG
        resolve_state.ended_records.instanced_emitters += erased;
    #endif
        EraseListedRecords(KeyedObject::EMITTER_INSTANCE, ended.address, ended.render);
      }
      for (const EndedObject& ended : ended_materials) {
        const auto time_reads = resolve_state.material_time_reads.find(ended.address);
        if (time_reads == resolve_state.material_time_reads.end()) continue;
        const auto& [material, reads] = *time_reads;
        if (reads.frame != UINT64_MAX && reads.frame > ended.render) continue;
        resolve_state.material_time_reads.erase(time_reads);
    #ifndef NDEBUG
        ++resolve_state.ended_records.time_reads;
    #endif
      }
      for (const EndedObject& ended : ended_mesh_objects) {
        EraseListedRecords(KeyedObject::MESH_OBJECT, ended.address, ended.render);
      }
      // Vertex factories are the render resources keys name.
      for (const EndedObject& ended : ended_resources) {
        EraseListedRecords(KeyedObject::VERTEX_FACTORY, ended.address, ended.render);
      }
      // Ended material proxies by address, the latest end of an address last, for the drawn material entries below.
      std::ranges::sort(ended_proxies, {}, [](const EndedObject& ended) { return std::pair(ended.address, ended.render); });
    #ifndef NDEBUG
      std::erase_if(resolve_state.draw_constants, [](const auto& entry) {
        const auto& [draw_key, frames] = entry;
        return std::ranges::all_of(frames, [](const DrawConstants& values) { return values.frame == UINT64_MAX || values.frame + 2u < resolve_state.player_render; });
      });
    #endif
      resolve_state.rendering_thread_starts[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .count = rendering_thread_starts.load()};
      resolve_state.render_times[resolve_state.player_render & 1u] = {
          .frame = resolve_state.player_render,
          .times = {EngineField<std::uint32_t>(renderer, RENDERER_WORLD_TIME_FIELD), EngineField<std::uint32_t>(renderer, RENDERER_REAL_TIME_FIELD)}};
      resolve_state.last_times_values.clear();
      resolve_state.last_render_lod_fades.clear();
      {
        // Only stamps of this render and last render keep a proxy's mask, but a time-reads walk last used two renders ago is
        // still compared with the stamps written since.
        const std::unique_lock lock(proxy_material_records.mutex);
        std::erase_if(proxy_material_records.resolution_stamps, [](const auto& entry) {
          const auto& [address, stamp] = entry;
          return stamp + 2u < resolve_state.player_render;
        });
      }
      resolve_state.unselected_material_colors[resolve_state.player_render & 1u] = {.frame = resolve_state.player_render, .color = UnselectedMaterialColor()};
      // Adds and foliage values are read only by the render after them.
      std::erase_if(resolve_state.added_scene_infos, [](const auto& entry) {
        const auto& [scene_info, added_frame] = entry;
        return added_frame < resolve_state.player_render;
      });
      std::erase_if(resolve_state.foliage_before_updates, [](const auto& entry) {
        const auto& [proxy, before_update] = entry;
        return before_update.frame < resolve_state.player_render;
      });
      {
        // A free is read only against a kept build's or waiting fill's record made before it: one older than all of them, or
        // of an address none of their keys names, is not read again. A restructure is kept while a kept or waiting record of
        // its component exists: without one, its component's later fills read none and pair only with each other.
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
#ifndef NDEBUG
      std::erase_if(resolve_state.scene_info_draws, [](const auto& entry) {
        const auto& [scene_info, draws] = entry;
        return std::ranges::none_of(draws.frames, [](std::uint64_t drawn) { return drawn != UINT64_MAX && drawn + 2u >= resolve_state.player_render; });
      });
#endif
      // An entry ends at its proxy's release when drawn at or before it; a long-lived proxy's entry only then. Others (stack
      // and temporary proxies, without a hooked end) go two renders after their last draw.
      auto proxy_ended = [&](const DrawnMaterialValues& drawn) {
        const auto [first, last] = std::ranges::equal_range(ended_proxies, drawn.proxy, {}, &EndedObject::address);
        return first != last && std::ranges::all_of(drawn.frames, [&](std::uint64_t read) { return read == UINT64_MAX || read <= std::prev(last)->render; });
      };
      std::erase_if(resolve_state.drawn_material_values, [&](auto& entry) {
        auto& [scene_info, entries] = entry;
        std::erase_if(entries, [&](const DrawnMaterialValues& drawn) {
          if (proxy_ended(drawn)) {
    #ifndef NDEBUG
            ++resolve_state.ended_records.material_entries;
    #endif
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
      // Draws not seen for two frames (meshes out of view) give back their constant copies, besides their engine objects'
      // ends.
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
      // Shadow replay: the samples of three frames ago are done. Each vertex's distance between the draw's own last frame and
      // the replay's, in pixels at the render size; vertices behind the camera in either are skipped.
      for (std::size_t source = 0u; source < SHADOW_SOURCE_NAMES.size(); ++source) {
        ShadowSample& sample = resolve_state.shadow_samples[resolve_state.player_render % 3u][source];
        if (sample.frame == UINT64_MAX) continue;
        sample.frame = UINT64_MAX;
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (const HRESULT result = immediate_context->Map(sample.staging, 0u, D3D11_MAP_READ, 0u, &mapped); FAILED(result)) {
          WarnOnce("cannot read a shadow replay's positions; its draws are not compared", result);
          continue;
        }
        const auto* own_positions = static_cast<const std::array<float, 4>*>(mapped.pData);
        const std::size_t vertices = sample.bytes / sizeof(std::array<float, 4>);
        const std::span<const std::array<float, 4>> own(own_positions, vertices);
        const std::span<const std::array<float, 4>> shadow(own_positions + vertices, vertices);
        float draw_largest = 0.f;
        std::uint32_t draw_largest_vertex = 0u;
        for (std::size_t vertex = 0u; vertex < vertices; ++vertex) {
          const std::array<float, 4>& own_position = own[vertex];
          const std::array<float, 4>& shadow_position = shadow[vertex];
          if (own_position[3] <= 0.f || shadow_position[3] <= 0.f) continue;
          const float distance = std::hypot((own_position[0] / own_position[3] - shadow_position[0] / shadow_position[3]) * 0.5f * resolve_state.render_width,
                                            (own_position[1] / own_position[3] - shadow_position[1] / shadow_position[3]) * 0.5f * resolve_state.render_height);
          // A NaN counts as the largest.
          if (!(distance <= draw_largest)) {
            draw_largest = distance;
            draw_largest_vertex = static_cast<std::uint32_t>(vertex);
          }
        }
        immediate_context->Unmap(sample.staging, 0u);
        ShadowTally& tally = resolve_state.shadow_tallies[source];
        ++tally.compared;
        tally.within += (draw_largest <= 0.05f ? 1u : 0u);
        if (!(draw_largest <= tally.largest)) {
          tally.largest = draw_largest;
          tally.largest_vertex_shader = sample.vertex_shader;
          tally.largest_scene_info = sample.scene_info;
          tally.largest_vertex = draw_largest_vertex;
        }
      }
      std::erase_if(resolve_state.transform_traces, [](const auto& entry) {
        const auto& [scene_info, frames] = entry;
        return std::ranges::all_of(frames, [](const TransformTrace& trace) { return trace.frame == UINT64_MAX || trace.frame + 2u < resolve_state.player_render; });
      });
      resolve_state.previous_shadow_candidates = resolve_state.shadow_candidates;
      resolve_state.shadow_candidates = {};
      ++resolve_state.shadow_cursor;
      resolve_state.tessellated_frame_captures_max = std::max(resolve_state.tessellated_frame_captures_max, resolve_state.tessellated_frame_captures);
      resolve_state.tessellated_frame_captures = 0u;
      // The counters cover 120 player renders; with anti-aliasing off they are dropped unlogged.
      if (resolve_state.player_render - resolve_state.last_logged_frame >= 120u) {
        resolve_state.last_logged_frame = resolve_state.player_render;
        std::uint32_t ids_added_while_live = 0u;
        std::uint32_t updates_moving_slots = 0u;
        const std::uint32_t translation_conflicts = instanced_translation_conflicts.exchange(0u);
        {
          const std::unique_lock lock(mesh_particles.mutex);
          ids_added_while_live = std::exchange(mesh_particles.ids_added_while_live, 0u);
          updates_moving_slots = std::exchange(mesh_particles.updates_moving_slots, 0u);
        }
        {
          const std::unique_lock lock(shared_shader_states.mutex);
          const SharedShaderStateCounts window = std::exchange(shared_shader_states.window, {});
          std::size_t held_states = 0u;
          for (const auto& [vertex_shader, states] : shared_shader_states.held_states_by_vertex_shader) {
            held_states += states.size();
          }
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac shared shader states, last 120 frames: vertex declarations shared {}, kept {}, shared after a change {}; bound shader "
                                            "states held {}, released at their vertex shader's end {}; now {} declarations kept, {} states held, {} waiting for release",
                                            window.declarations_shared, window.declarations_kept, window.declarations_changed, window.states_held, window.states_ended,
                                            shared_shader_states.kept_declarations.size(), held_states, shared_shader_states.ended_states.size())
                                    .c_str());
        }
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
          auto by_vtable = [](const std::map<std::uintptr_t, std::pair<std::uint32_t, std::uintptr_t>>& counts) {
            std::string text;
            for (const auto& [vtable, count_and_first] : counts) {
              const auto& [count, first_scene_info] = count_and_first;
              text += std::format("{}vtable 0x{:08X} {} (first scene info 0x{:08X})", (text.empty() ? "" : ", "), vtable, count, first_scene_info);
            }
            return (text.empty() ? std::string("none") : text);
          };
          const ResolveState::RigidRouting& routing = resolve_state.rigid_routing;
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac rigid meshes, last 120 frames: non-skinned draws over vertex streams the CPU did not write: {} routed by the engine's transform update or re-attach, "
                                            "{} as mesh particles, {} as APEX scene proxy draws, {} as shader-animated; {} with b7 rows left on the camera's motion without the engine's transform update or re-attach; "
                                            "of them, proxy LocalToWorld changed since the previous player render: {}; element LocalToWorld not the proxy's: {}; "
                                            "{} without a scene info (those routed keep no history); non-tessellated CPU-built draws: {} reaching capture, {} with last frame's positions",
                                            routing.routed_by_record, routing.routed_particles, routing.routed_apex, routing.routed_animated, routing.not_moving, by_vtable(routing.changed_without_record), by_vtable(routing.element_not_proxy),
                                            routing.without_scene_info, resolve_state.cpu_built_captures, resolve_state.cpu_built_with_history)
                                    .c_str());
          std::vector<const TessellatedDrawLog*> logged_draws;
          for (const auto& [shaders_key, logged] : resolve_state.tessellated_draws) {
            logged_draws.push_back(&logged);
          }
          std::ranges::sort(logged_draws, std::ranges::greater{}, &TessellatedDrawLog::captures);
          constexpr std::size_t LOGGED_SHADER_COMBINATIONS = 12u;
          std::string by_shaders;
          for (const TessellatedDrawLog* logged : logged_draws | std::views::take(LOGGED_SHADER_COMBINATIONS)) {
            std::array<std::string, 2> counts;
            for (std::size_t indexed = 0u; indexed < counts.size(); ++indexed) {
              for (UINT count : logged->draw_counts[indexed]) {
                counts[indexed] += std::format("{}{}", (counts[indexed].empty() ? "" : "/"), count);
              }
            }
            by_shaders += std::format("; VS 0x{:08X} HS 0x{:08X} DS 0x{:08X} PS 0x{:08X} ({}): {} captures, {} with motion, up to {} patches, index counts {}, vertex counts {}",
                                      logged->vertex_shader, logged->hull_shader, logged->domain_shader, logged->pixel_shader, logged->moves, logged->captures,
                                      logged->with_motion, logged->max_patches, counts[1], counts[0]);
          }
          const auto& misses = resolve_state.history_misses;
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac tessellated captures, last 120 frames: {} (at most {} in a frame), without last frame: {} not drawn, {} without copies, "
                                            "{} with a rewritten stream, {} without view copies, {} without last frame's constants (a slot without the engine's bytes, or a failed upload); {} draws at the draw against another depth; "
                                            "{} velocity pipelines, {} input layouts, {} shader combinations{}",
                                            resolve_state.tessellated_captures, resolve_state.tessellated_frame_captures_max, misses[0], misses[1], misses[2], misses[3], misses[4],
                                            resolve_state.other_depth_draws, resolve_state.velocity_pipelines.size(), resolve_state.velocity_input_layouts.size(),
                                            logged_draws.size(), by_shaders)
                                    .c_str());
          {
            constexpr std::array<const char*, 3> STAGES = {"VS", "HS", "DS"};
            std::string without_engine_bytes;
            for (const auto& [stage_slot_shader, count] : resolve_state.constant_slots_without_engine_bytes) {
              const auto& [stage, slot, shader] = stage_slot_shader;
              without_engine_bytes += std::format("{}{} b{} (VS 0x{:08X}) {}", (without_engine_bytes.empty() ? "" : ", "), STAGES[stage], slot, shader, count);
            }
            std::string against_upload;
            for (const auto& [stage_slot, outcomes] : resolve_state.kept_constants_against_upload) {
              against_upload += std::format("{}{} b{}: {} equal, {} differ, {} without a recorded upload", (against_upload.empty() ? "" : "; "), STAGES[stage_slot / 16u], stage_slot % 16u,
                                            outcomes[0], outcomes[1], outcomes[2]);
            }
            std::string differing;
            for (const std::string& note : resolve_state.kept_constants_notes) {
              differing += std::format("{}{}", (differing.empty() ? "" : "; "), note);
            }
            std::string other_slot_10;
            for (const auto& [shader, count] : resolve_state.other_domain_slot_10_buffers) {
              other_slot_10 += std::format("{}VS 0x{:08X} {}", (other_slot_10.empty() ? "" : ", "), shader, count);
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac kept constants, last 120 frames, tessellated captures: slot 10 buffer {} bytes; DS b10 bound with another buffer: {}; "
                                              "read slots without the engine's bytes: {}; kept bytes against the game's last upload: {}; first differing: {}",
                                              resolve_state.slot_10_buffer_bytes, (other_slot_10.empty() ? "none" : other_slot_10), (without_engine_bytes.empty() ? "none" : without_engine_bytes),
                                              (against_upload.empty() ? "none" : against_upload), (differing.empty() ? "none" : differing))
                                      .c_str());
          }
          std::string previous_misses;
          for (std::size_t reason = 0u; reason < PREVIOUS_MISS_NAMES.size(); ++reason) {
            previous_misses += std::format("{}{} {}", (reason == 0u ? "" : ", "), resolve_state.previous_misses[reason], PREVIOUS_MISS_NAMES[reason]);
          }
          std::string rebuild_checks;
          for (const auto& [stage_slot, check] : resolve_state.rebuild_checks) {
            constexpr std::array<const char*, 4> STAGES = {"VS", "HS", "DS", "moved static VS"};
            std::string rows;
            for (std::size_t row = 0u; row < check.rows.size(); ++row) {
              if (check.rows.test(row)) {
                rows += std::format("{}{}", (rows.empty() ? "" : " "), row);
              }
            }
            rebuild_checks += std::format("; {} b{}: {} of {} differ (rows {}), {} without CPU values", STAGES[stage_slot / 16u], stage_slot % 16u, check.differing, check.compared,
                                          (rows.empty() ? "none" : rows), check.unshadowed);
          }
          reshade::log::message(reshade::log::level::info, std::format("batmanac rebuild check, last 120 frames{}", rebuild_checks).c_str());
          std::string shadow_replays;
          for (std::size_t source = 0u; source < SHADOW_SOURCE_NAMES.size(); ++source) {
            const ShadowTally& tally = resolve_state.shadow_tallies[source];
            std::string misses;
            for (std::size_t reason = 0u; reason < PREVIOUS_MISS_NAMES.size(); ++reason) {
              if (tally.misses[reason] != 0u) {
                misses += std::format("{}{} {}", (misses.empty() ? "" : ", "), tally.misses[reason], PREVIOUS_MISS_NAMES[reason]);
              }
            }
            shadow_replays += std::format("; {}: {} sampled, missed: {}; {} compared, {} within 0.05 px, largest {:.3f} px (VS 0x{:08X} scene info 0x{:08X} vertex {})",
                                          SHADOW_SOURCE_NAMES[source], tally.sampled, (misses.empty() ? "none" : misses), tally.compared, tally.within, tally.largest,
                                          tally.largest_vertex_shader, tally.largest_scene_info, tally.largest_vertex);
          }
          reshade::log::message(reshade::log::level::info, std::format("batmanac shadow replay, last 120 frames{}", shadow_replays).c_str());
          std::string transform_note;
          for (std::size_t count = 0u; count < TRANSFORM_NOTE_NAMES.size(); ++count) {
            transform_note += std::format("{}{} {}", (count == 0u ? "" : ", "), resolve_state.transform_note[count], TRANSFORM_NOTE_NAMES[count]);
          }
          for (const std::string& sample : resolve_state.transform_samples) {
            transform_note += std::format("; {}", sample);
          }
          std::vector<std::pair<std::uintptr_t, std::uint32_t>> proxy_vtables(resolve_state.transform_proxy_vtables.begin(), resolve_state.transform_proxy_vtables.end());
          std::ranges::sort(proxy_vtables, std::ranges::greater{}, [](const auto& entry) {
            const auto& [vtable, draws] = entry;
            return draws;
          });
          transform_note += "; proxy vtables of the differing:";
          for (const auto& [vtable, draws] : std::span(proxy_vtables).first(std::min<std::size_t>(proxy_vtables.size(), 4u))) {
            transform_note += std::format(" 0x{:08X} {}", vtable, draws);
          }
          reshade::log::message(reshade::log::level::info, std::format("batmanac transform note, last 120 frames, moved static draws' LocalToWorld: {}", transform_note).c_str());
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac draw key repeats, last 120 frames: {} captured draws whose draw key came before in the frame ({} with their own last frame, {} without, "
                                            "the rest without a history decision)",
                                            resolve_state.repeated_key_draws.all, resolve_state.repeated_key_draws.with_own, resolve_state.repeated_key_draws.without_own)
                                    .c_str());
          {
            constexpr std::array<const char*, 3> PATH_NAMES = {"instanced pool", "per-particle", "other"};
            std::string continuity;
            for (std::size_t path = 0u; path < PATH_NAMES.size(); ++path) {
              for (std::size_t pass = 0u; pass < MESH_PASS_NAMES.size(); ++pass) {
                if (resolve_state.key_continuity.new_keys[path][pass] == 0u) continue;
                continuity += std::format("{}{} {}: {} / {}", (continuity.empty() ? "" : "; "), PATH_NAMES[path], MESH_PASS_NAMES[pass],
                                          resolve_state.key_continuity.new_keys[path][pass], resolve_state.key_continuity.factory_only[path][pass]);
              }
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac draw key continuity, last 120 frames, captured draws whose draw key was not drawn last frame / of those, whose key "
                                              "without the element's vertex factory was: {}",
                                              (continuity.empty() ? "none" : continuity))
                                      .c_str());
          }
          {
            std::string writers;
            for (const auto& [writer, count] : resolve_state.unreplayed_stream_writers) {
              if (writer == 0u) {
                writers += std::format("{}DYNAMIC without a lock record {}", (writers.empty() ? "" : ", "), count);
              } else {
                writers += std::format("{}0x{:08X} {}", (writers.empty() ? "" : ", "), writer, count);
              }
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac engine-written streams, last 120 frames, written this frame whose bytes the replay without a draw's own last frame could not take "
                                              "(none kept, drawn at another binding, or no copy), by lock return address: {}",
                                              (writers.empty() ? "none" : writers))
                                      .c_str());
            std::string shaders;
            for (const auto& [shader, count] : resolve_state.dynamic_streams_without_writes) {
              shaders += std::format("{}VS 0x{:08X} {}", (shaders.empty() ? "" : ", "), shader, count);
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac engine-written streams, last 120 frames, draws binding a DYNAMIC buffer no engine lock wrote, outside the RHI's "
                                              "draws from CPU data and the particle sprite factories: {}",
                                              (shaders.empty() ? "none" : shaders))
                                      .c_str());
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac skinned mesh updates, last 120 frames, inside a player render: {}", resolve_state.skinned_mesh_updates_in_player_render).c_str());
          }
          {
            const ResolveState::PoolKeyChanges& changes = resolve_state.pool_key_changes;
            std::string parts;
            for (std::size_t part = 0u; part < DRAW_KEY_PART_NAMES.size(); ++part) {
              if (changes.parts[part] == 0u) continue;
              parts += std::format("{}{} {}", (parts.empty() ? "" : ", "), DRAW_KEY_PART_NAMES[part], changes.parts[part]);
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac pool key changes, last 120 frames, pool draws whose draw key was not drawn last frame: {} whose pool was not drawn "
                                              "last frame, {} compared with the closest of last frame's draws of their pool; parts that differ: {}",
                                              changes.pool_not_drawn, changes.compared, (parts.empty() ? "none" : parts))
                                      .c_str());
          }
          {
            const ResolveState::ParticleDraws& draws = resolve_state.particle_draws;
            std::string parameters;
            for (const auto& [shader, parameter] : draws.translation_parameters) {
              const auto& [slot, offset, size, conflicting] = parameter;
              parameters += std::format("{}0x{:08X}: {}, {}, {}{}", (parameters.empty() ? "" : "; "), shader, slot, offset, size, (conflicting != 0u ? ", conflicting" : ""));
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac mesh particles, last 120 frames: {} per-particle draws ({} whose draw key came before in the frame), {} instanced draws ({} without the pool's record, "
                                              "{} without last frame's records paired; of those captured, {} without a bound stream of the engine's instance buffer or with another draw count, {} whose vertex "
                                              "shader has no instanced translation parameter, {} with one ({} conflicting, {} with size 0, {} with an RHI copy too short for it, {} with the translation not "
                                              "the view's PreViewTranslation plus ZOffset); {} entries marked conflicting; {} instances, {} replayed from last frame's records, {} excluded), "
                                              "{} CPU-instanced depth draws ({} without last frame's records paired, {} without stream/count, {} without parameter, {} with other translation; "
                                              "{} instances, {} replayed, {} excluded, {} repeated key), {} by other renderers; "
                                              "{} emitter renders without the add-on's Init record; {} depth-writing sprite draws ({} with their particles named, {} replayed "
                                              "from last render's quads; {} quads replayed, {} excluded)",
                                              draws.per_particle, draws.repeated_key, draws.instanced, draws.instanced_without_pool, draws.instanced_without_last_frame,
                                              draws.instanced_without_stream, draws.instanced_without_parameter, draws.instanced_with_parameter,
                                              draws.instanced_conflicting_parameter, draws.instanced_unwritten_parameter, draws.instanced_unreadable_translation,
                                              draws.instanced_other_translation, translation_conflicts, draws.instances, draws.instances_replayed, draws.instances_excluded,
                                              draws.cpu_instanced, draws.cpu_instanced_without_last_frame, draws.cpu_instanced_without_stream,
                                              draws.cpu_instanced_without_parameter, draws.cpu_instanced_other_translation, draws.cpu_instances,
                                              draws.cpu_instances_replayed, draws.cpu_instances_excluded, draws.cpu_instances_repeated_key, draws.other_path,
                                              draws.renders_without_init_record, draws.sprite_depth_draws, draws.sprite_depth_draws_named, draws.sprite_draws_replayed,
                                              draws.sprite_quads_replayed, draws.sprite_quads_excluded)
                                      .c_str());
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac pools, last 120 frames: {} instanced captures whose draw key came before in the frame; at pairing, {} instances whose id "
                                              "was added after last frame's update, {} whose id is held twice; {} slot adds of an id a live slot held, {} updates that moved "
                                              "the slots or their count; instanced translation parameters (VS: slot, byte offset, size): {}; translation sample: {}",
                                              draws.instanced_repeated_key, draws.instances_added_since, draws.instances_repeated_id, ids_added_while_live,
                                              updates_moving_slots, (parameters.empty() ? "none" : parameters), (draws.translation_sample.empty() ? "none" : draws.translation_sample))
                                      .c_str());
          }
          {
            const std::unique_lock lock(apex_off_thread_writes.mutex);
            const ResolveState::ApexOffThreadDraws& draws = resolve_state.apex_off_thread_draws;
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac APEX bones off the render thread, last 120 frames: {} pose writes to {} bone buffers (last: bones {}..{}); "
                                              "{} APEX draws over them, {} written since their last draw ({} with their own last frame, {} without)",
                                              apex_off_thread_writes.window_writes, apex_off_thread_writes.writes.size(), apex_off_thread_writes.last_first,
                                              apex_off_thread_writes.last_first + apex_off_thread_writes.last_count, draws.over, draws.written, draws.with_own, draws.without_own)
                                      .c_str());
            apex_off_thread_writes.writes.clear();
            apex_off_thread_writes.window_writes = 0u;
          }
          std::string last_drawn_split;
          for (std::size_t miss = 0u; miss < resolve_state.last_drawn_misses.size(); ++miss) {
            if (resolve_state.last_drawn_misses[miss] != 0u) {
              last_drawn_split += std::format("{}{} {}", (last_drawn_split.empty() ? "" : ", "), resolve_state.last_drawn_misses[miss], LAST_DRAWN_MISS_NAMES[miss]);
            }
          }
          if (last_drawn_split.empty()) {
            last_drawn_split = "none";
          }
          std::string proxy_fallback_split;
          for (std::size_t miss = 0u; miss < resolve_state.proxy_fallbacks.size(); ++miss) {
            if (resolve_state.proxy_fallbacks[miss] != 0u) {
              proxy_fallback_split += std::format("{}{} {}", (proxy_fallback_split.empty() ? "" : ", "), resolve_state.proxy_fallbacks[miss], LAST_DRAWN_MISS_NAMES[miss]);
            }
          }
          last_drawn_split += std::format("; taken from the proxy's last render instead: {}", (proxy_fallback_split.empty() ? std::string("none") : proxy_fallback_split));
          std::string unchanged_split;
          for (std::size_t outcome = 0u; outcome < resolve_state.unchanged_materials.size(); ++outcome) {
            if (resolve_state.unchanged_materials[outcome] != 0u) {
              unchanged_split += std::format("{}{} {}", (unchanged_split.empty() ? "" : ", "), resolve_state.unchanged_materials[outcome], UNCHANGED_MATERIAL_NAMES[outcome]);
            }
          }
          std::string evaluated_split;
          for (std::size_t outcome = 0u; outcome < resolve_state.evaluated_stages.size(); ++outcome) {
            if (resolve_state.evaluated_stages[outcome] != 0u) {
              evaluated_split += std::format("{}{} {}", (evaluated_split.empty() ? "" : ", "), resolve_state.evaluated_stages[outcome], UNCHANGED_MATERIAL_NAMES[outcome]);
            }
          }
          last_drawn_split += std::format("; draw stages whose proxy no draw had last render: {}; values changed with every input unchanged: {}; "
                                          "rebuilt stages whose inputs changed only in their times: {}",
                                          (unchanged_split.empty() ? std::string("none") : unchanged_split), resolve_state.unchanged_material_value_changes,
                                          (evaluated_split.empty() ? std::string("none") : evaluated_split));
          std::string set_mesh_split;
          for (std::size_t parameter = 0u; parameter < resolve_state.set_mesh_misses_by_parameter.size(); ++parameter) {
            set_mesh_split += std::format("{}{}", (parameter == 0u ? "by parameter " : "/"), resolve_state.set_mesh_misses_by_parameter[parameter]);
          }
          std::string set_mesh_fallbacks;
          for (std::size_t reason = 0u; reason < resolve_state.set_mesh_fallbacks.size(); ++reason) {
            if (resolve_state.set_mesh_fallbacks[reason] != 0u) {
              set_mesh_fallbacks += std::format("{}{} {}", (set_mesh_fallbacks.empty() ? "" : ", "), resolve_state.set_mesh_fallbacks[reason], SET_MESH_FALLBACK_NAMES[reason]);
            }
          }
          set_mesh_split += std::format("; without last render's value: {}", (set_mesh_fallbacks.empty() ? std::string("none") : set_mesh_fallbacks));
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac last frame from the engine, last 120 frames: {} skinned draws and {} moved static meshes streamed out last frame's shape, "
                                            "{} tessellated draws rebuilt last frame's constants; without: {}; masks without motion: {} tessellated, {} skinned, {} moved static, "
                                            "{} shader-animated, {} other; material values missing: {} no material Set of the draw's proxy this render, "
                                            "{} none of last render ({}), {} a binding entry outside them or the slot, {} no material SetMesh of the draw's scene info this render, "
                                            "{} a SetMesh parameter without last render's value ({}), {} the domain LocalToWorld parameter of a moved draw; {} material Sets into a temporary; rebuilt slots: {} from the primitive's last frame, "
                                            "{} from its material's; mesh draws without history: {} before their view family's view, {} in a family without the player's view; "
                                            "{} history draws of the player's family with another PreViewTranslation; "
                                            "re-attaches shown nowhere last frame: {} tessellated draws, {} of them masked (the rest keep the camera's motion), "
                                            "{} draws left unrouted (static shader or no transform rows; camera's motion); {} APEX scene proxy draws with their own last frame; "
                                            "rope draws in the player's view: {} streamed out last frame's shape from their cached build, {} kept the mask ({} of them drawing the "
                                            "build their proxy drew last render)",
                                            resolve_state.skinned_replays, resolve_state.static_replays, resolve_state.tessellated_rebuilds, previous_misses,
                                            resolve_state.masks_without_motion[0], resolve_state.masks_without_motion[1], resolve_state.masks_without_motion[2],
                                            resolve_state.masks_without_motion[3], resolve_state.masks_without_motion[4], resolve_state.material_history_misses[0],
                                            resolve_state.material_history_misses[1], last_drawn_split, resolve_state.material_history_misses[2], resolve_state.material_history_misses[3],
                                            resolve_state.material_history_misses[4], set_mesh_split, resolve_state.material_history_misses[5], resolve_state.temporary_material_sets,
                                            resolve_state.rebuild_sources[0], resolve_state.rebuild_sources[1],
                                            resolve_state.history_skips[0], resolve_state.history_skips[1], resolve_state.other_translation_history_draws,
                                            resolve_state.reattach_shown_nowhere.tessellated, resolve_state.reattach_shown_nowhere.tessellated_masked,
                                            resolve_state.reattach_shown_nowhere.unrouted, resolve_state.apex_chunk_draws_with_own, resolve_state.rope_draws[0],
                                            resolve_state.rope_draws[1], resolve_state.rope_draws[2])
                                    .c_str());
          {
            constexpr std::array<const char*, static_cast<std::size_t>(RopeClass::COUNT)> ROPE_CLASS_NAMES = {
                "no fill recorded", "RRope", "RSimpleRope", "RSimpleRope spooled", "RRope2 simple chain", "RRope2 sphere chain", "RRope2 capsule chain",
                "RRope2 base anchors", "RRope2 connections only", "RRope2 carried points", "RRope2 unhooked calculation"};
            std::string rope_split;
            for (std::size_t rope_class = 0u; rope_class < ROPE_CLASS_NAMES.size(); ++rope_class) {
              const auto& draws = resolve_state.rope_rebuild_draws[rope_class];
              rope_split += std::format("{}{} {}/{}/{}/{}/{}/{}/{}/{}", (rope_class == 0u ? "" : "; "), ROPE_CLASS_NAMES[rope_class], draws[0], draws[1], draws[2], draws[3],
                                        draws[4], draws[5], draws[6], draws[7]);
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac rope draws in the player's view of a build their proxy did not draw last render, last 120 frames, with motion / masked by "
                                              "new key / points not named / reversed, joined or split rope / freed key / no previous build drawn last "
                                              "render / interpolated ring across a removed point / other: {}",
                                              rope_split)
                                      .c_str());
          }
          {
            std::vector<std::pair<NotDrawnLastRenderNote, std::uint32_t>> notes(resolve_state.not_drawn_last_render_notes.begin(), resolve_state.not_drawn_last_render_notes.end());
            std::ranges::sort(notes, std::ranges::greater{}, [](const auto& entry) {
              const auto& [note, count] = entry;
              return count;
            });
            auto passes_text = [](std::uint16_t passes) {
              std::string text;
              for (std::size_t pass = 0u; pass < 16u; ++pass) {
                if ((passes & (1u << pass)) != 0u) {
                  text += std::format("{}{}", (text.empty() ? "" : "+"), (pass < MESH_PASS_NAMES.size() ? MESH_PASS_NAMES[pass] : "no pass"));
                }
              }
              return (text.empty() ? std::string("none") : text);
            };
            constexpr std::array<const char*, 4> LAST_RENDER_NAMES = {"no draw of the scene info seen", "recorded in other passes only",
                                                                      "recorded in this pass (another material proxy)", "seen, none recorded"};
            constexpr std::array<std::pair<std::uint8_t, const char*>, 5> REASON_NAMES = {{{UNRECORDED_NO_MATERIAL, "no material"},
                                                                                            {UNRECORDED_OTHER_PASS, "pass without history"},
                                                                                            {UNRECORDED_NOT_PLAYER_VIEW, "not the player's view family"},
                                                                                            {UNRECORDED_NO_SET_MESH, "no SetMesh of its element"},
                                                                                            {UNRECORDED_NOT_RESOLVING, "anti-aliasing not resolving"}}};
            std::string groups;
            for (std::size_t group = 0u; group < std::min<std::size_t>(notes.size(), 16u); ++group) {
              const auto& [note, count] = notes[group];
              std::string reasons;
              for (const auto& [bit, name] : REASON_NAMES) {
                if ((note.unrecorded_reasons & bit) != 0u) {
                  reasons += std::format("{}{}", (reasons.empty() ? "" : "+"), name);
                }
              }
              constexpr std::array<const char*, 4> OCCLUSION_NAMES = {"not tested", "occluded", "unoccluded", "not occluded, uncounted"};
              const std::string foliage_text = (note.miss == LastDrawnMiss::COUNT
                                                    ? std::format("; proxy vtable 0x{:08X}, GetFoliageParameters 0x{:08X}, {} wind sources, interactive foliage update since last render: {}",
                                                                  note.foliage_proxy_vtable, note.foliage_function, note.wind_sources, (note.foliage_updated ? "yes" : "no"))
                                                    : std::string());
              groups += std::format("; {} x {}{}{} in {}, {} renders since the entry's draw in last render's parity; last render: {}, engine occlusion {}, {}; unrecorded draws in {} ({}){}", count,
                                    (note.miss == LastDrawnMiss::COUNT ? "SetMesh parameter without last render's value" : LAST_DRAWN_MISS_NAMES[static_cast<std::size_t>(note.miss)]),
                                    (note.proxy_miss == LastDrawnMiss::COUNT ? "" : ", then "),
                                    (note.proxy_miss == LastDrawnMiss::COUNT ? "" : LAST_DRAWN_MISS_NAMES[static_cast<std::size_t>(note.proxy_miss)]),
                                    passes_text(static_cast<std::uint16_t>(1u << note.pass)), note.renders_since_recorded, LAST_RENDER_NAMES[note.last_render],
                                    OCCLUSION_NAMES[static_cast<std::size_t>(note.last_occlusion)],
                                    (note.relevant_after_gap ? "relevant after a gap (LastVisibilityChangeTime now)" : "relevant within last frame's delta"),
                                    passes_text(note.unrecorded_passes), (reasons.empty() ? "none" : reasons), foliage_text);
            }
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac draws without last render's material or SetMesh values, last 120 frames, by their scene info's draws last render, the largest{}",
                                              (groups.empty() ? std::string(": none") : groups))
                                      .c_str());
          }
          for (std::size_t ocean_draw = 0u; ocean_draw < resolve_state.ocean_motions.size(); ++ocean_draw) {
            const auto& motions = resolve_state.ocean_motions[ocean_draw];
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac Ocean {} draws, last 120 frames: {} drew their motion, {} their mask without last render's draw; nothing drawn: {} without "
                                              "character targets of their depth's size, {} without the engine's b0 and view buffer, {} without add-on resources",
                                              std::array{"Waves", "Skirt"}[ocean_draw], motions[static_cast<std::size_t>(OceanMotion::DRAWN)],
                                              motions[static_cast<std::size_t>(OceanMotion::MASKED)], motions[static_cast<std::size_t>(OceanMotion::NO_TARGETS)],
                                              motions[static_cast<std::size_t>(OceanMotion::NO_ENGINE_CONSTANTS)], motions[static_cast<std::size_t>(OceanMotion::NO_RESOURCES)])
                                      .c_str());
          }
          if (resolve_state.particle_sprite_depth_draws.empty()) {
            reshade::log::message(reshade::log::level::info, "batmanac depth-writing non-mesh particle draws, last 120 frames: none");
          } else {
            std::array<char, 160> line = {};
            for (const auto& [key, count] : resolve_state.particle_sprite_depth_draws) {
              const auto& [vf_type, shader] = key;
              std::snprintf(line.data(), line.size(), "batmanac depth-writing non-mesh particle draw, last 120 frames: VF 0x%08X VS 0x%08X x %u",
                            static_cast<unsigned int>(vf_type), static_cast<unsigned int>(shader), static_cast<unsigned int>(count));
              reshade::log::message(reshade::log::level::info, line.data());
            }
          }
          {
            std::vector<std::pair<std::uint32_t, std::string_view>> mask_notes;
            for (const auto& [note, count] : resolve_state.mask_notes) {
              mask_notes.emplace_back(count, note);
            }
            std::ranges::sort(mask_notes, std::ranges::greater{});
            for (const auto& [count, note] : mask_notes | std::views::take(8)) {
              reshade::log::message(reshade::log::level::info, std::format("batmanac mask note, last 120 frames: {} masks without motion: {}", count, note).c_str());
            }
          }
          {
            std::uint32_t ended_view_states = 0u;
            std::uint32_t ended_rope_fills = 0u;
            {
              const std::unique_lock lock(view_state_views.mutex);
              ended_view_states = std::exchange(view_state_views.ended, 0u);
            }
            {
              const std::unique_lock lock(rope_fills.mutex);
              ended_rope_fills = std::exchange(rope_fills.ended_fills, 0u);
            }
            const ResolveState::EndedRecords& ended = resolve_state.ended_records;
            reshade::log::message(reshade::log::level::info,
                                  std::format("batmanac records erased at engine ends, last 120 frames: {} view states, {} time reads, {} rope fills, {} wind-source lists, {} pools, "
                                              "{} CPU-instanced emitters, {} drawn material entries; hashed-key records by the ended object: {} scene info, {} mesh object, "
                                              "{} emitter instance, {} pool, {} vertex factory, {} index buffer",
                                              ended_view_states, ended.time_reads, ended_rope_fills, ended.wind_source_lists, ended.pools, ended.instanced_emitters,
                                              ended.material_entries, ended.keyed[0], ended.keyed[1], ended.keyed[2], ended.keyed[3], ended.keyed[4], ended.keyed[5])
                                      .c_str());
          }
          const ResolveState::DrawBracketTally& tally = resolve_state.draw_bracket;
          // A count of draws and its six most frequent vertex shaders.
          auto by_vertex_shader = [](const std::unordered_map<std::uint32_t, std::uint32_t>& draws_by_shader) {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> sorted(draws_by_shader.begin(), draws_by_shader.end());
            std::uint32_t draws = 0u;
            for (const auto& [shader, shader_draws] : sorted) {
              draws += shader_draws;
            }
            std::ranges::sort(sorted, std::ranges::greater{}, [](const auto& entry) { return entry.second; });
            std::string shaders;
            for (const auto& [shader, shader_draws] : sorted | std::views::take(6)) {
              shaders += std::format("{}VS 0x{:08X} {}", (shaders.empty() ? "" : ", "), shader, shader_draws);
            }
            return std::format("{} ({})", draws, (shaders.empty() ? "none" : shaders));
          };
          std::string passes;
          for (std::size_t pass = 0u; pass < MESH_PASS_NAMES.size(); ++pass) {
            passes += std::format("{}{} {}", (pass == 0u ? "" : ", "), tally.brackets[pass], MESH_PASS_NAMES[pass]);
          }
          std::string player_renders_by_viewport_draw;
          for (std::uint8_t caller = 0u; caller < tally.player_renders_by_viewport_draw.size(); ++caller) {
            player_renders_by_viewport_draw += std::format("{}{} {}", (caller == 0u ? "" : " / "), tally.player_renders_by_viewport_draw[caller], ViewportDrawCallerName(caller));
          }
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac draw bracket, last 120 ticks: ticks with {} / {} / {} player renders (0 / 1 / more), {} render-thread tickable ticks; "
                                            "ticks started by the tick's command / inline: {} / {}; {} renders inside BeginRenderingViewFamily; renders {} player / {} extra family / {} capture, {} presents; engine frame steps between player renders {} by 1 / {} by 2 / {} other; "
                                            "DrawMesh brackets: {}; {} from a caller not read, {} without a material setup; setups dropped as another element's: {} material / "
                                            "{} transform / {} skinned; D3D draws in a scene render outside DrawMesh: {}; draws drawn into the character targets: {}; "
                                            "player renders by FViewport::Draw caller: {}",
                                            tally.ticks_by_player_renders[0], tally.ticks_by_player_renders[1], tally.ticks_by_player_renders[2], tally.render_thread_ticks,
                                            tally.ticks_by_start[0], tally.ticks_by_start[1], tally.renders_inside_view_family_call,
                                            tally.renders[0], tally.renders[1], tally.renders[2], tally.presents, tally.engine_frame_steps[0], tally.engine_frame_steps[1],
                                            tally.engine_frame_steps[2], passes, tally.unknown_callers, tally.without_material, tally.dropped_setups[0],
                                            tally.dropped_setups[1], tally.dropped_setups[2], by_vertex_shader(tally.unbracketed_draws),
                                            by_vertex_shader(tally.character_draws), player_renders_by_viewport_draw)
                                    .c_str());
          std::string after_fog_draws;
          for (std::size_t bracket = 0u; bracket < AFTER_FOG_BRACKET_NAMES.size(); ++bracket) {
            after_fog_draws += std::format("{}{} {}", (after_fog_draws.empty() ? "" : ", "), tally.after_fog_draws[bracket], AFTER_FOG_BRACKET_NAMES[bracket]);
          }
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac upscaler place, last 120 frames: player renders with 0 / 1 / more group-6 runner entries {} / {} / {}; "
                                            "player render draws after the fog by outermost engine call: {}; against draws after a VS 0x355E3384 draw: both {}, engine calls only {}, "
                                            "that draw only {}; draws in groups 2-5 into the scene before the upscale, after a resolved frame: without a material set up {}, whose pixel constants read no time {}, read time {} "
                                            "(drawn into the effect color {}); upscaler entries with the scene color surface bound as a render target {}, without {}; "
                                            "prepare pass scene input slot after binding: the surface's view {}, none {}, another view {}; "
                                            "player renders with group 1's depth and color copied at group 2's begin {}, their replayed draws given the depth copy {}, "
                                            "keeping their own depth view {}, without a depth view {}; player renders upscaled at group 3's begin {}, at the group-6 call {} "
                                            "(of them entered at group 1's effect call {}); draws replayed at group 1's effect call {}, at group 3's begin {}, at the group-6 call {}; "
                                            "group 2's begin copies in renders that entered at group 1's effect call {}; upscales reading the scene depth copied at group 3's begin {}, "
                                            "whose view family's show flags have bit 0x800000 {}; group 1's Translucency calls with a translucency prepass list {} "
                                            "({} primitives), with a post-translucency depth list {} ({} primitives)",
                                            tally.player_renders_by_runner_entries[0], tally.player_renders_by_runner_entries[1], tally.player_renders_by_runner_entries[2],
                                            after_fog_draws, tally.after_fog_against_fog_draw[0], tally.after_fog_against_fog_draw[1], tally.after_fog_against_fog_draw[2],
                                            tally.later_group_time_walks[0], tally.later_group_time_walks[1], tally.later_group_time_walks[2], tally.later_group_time_walks[3],
                                            tally.entries_by_surface_bound[0], tally.entries_by_surface_bound[1], tally.prepare_scene_slot[0], tally.prepare_scene_slot[1],
                                            tally.prepare_scene_slot[2], tally.group_one_copies, tally.replayed_depth_views[0], tally.replayed_depth_views[1],
                                            tally.replayed_depth_views[2], tally.upscales_by_place[1], tally.upscales_by_place[2], tally.group6_upscales_after_effect_entry,
                                            tally.replayed_draws_by_place[0], tally.replayed_draws_by_place[1], tally.replayed_draws_by_place[2],
                                            tally.group_one_copies_after_effect_entry, tally.group_three_depth_upscales, tally.upscales_without_base_pass_depth,
                                            tally.translucency_depth_list_calls[0], tally.translucency_depth_list_primitives[0], tally.translucency_depth_list_calls[1],
                                            tally.translucency_depth_list_primitives[1])
                                    .c_str());
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac texture LOD bias, last 120 frames: material texture binds with the biased samplers {}, biased without a twin {}, "
                                            "kept for the unbiased materials {}, outside the biased window {}; other pixel texture binds {}",
                                            tally.material_texture_binds[1], tally.material_texture_binds[3], tally.material_texture_binds[2],
                                            tally.material_texture_binds[0], tally.other_pixel_texture_binds)
                                    .c_str());
          const std::array<std::uint32_t, 9>& glass = tally.museum_glass;
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac museum glass, last 120 frames: translucency DrawDynamicMesh calls {} (of primitives moved this frame {}), "
                                            "material chains cut {}; draws into the glass depth with depth test less {}, less or equal {}; draws without a glass depth: "
                                            "another depth test {}, a geometry or hull shader bound {}, no glass depth shader {}, after the upscale attempt or without a "
                                            "resolve at the previous render {}",
                                            glass[0], glass[1], glass[2], glass[3], glass[4], glass[5], glass[6], glass[7], glass[8])
                                    .c_str());
        }
        resolve_state.draw_bracket = {};
        resolve_state.runner_entries = 0u;
        resolve_state.resolves = 0u;
        resolve_state.host_wait_milliseconds = 0.0;
        resolve_state.host_wait_max_milliseconds = 0.0;
        resolve_state.motion_draws = 0u;
        resolve_state.motion_fallbacks = 0u;
        resolve_state.recorded_particle_draws = 0u;
        resolve_state.skips = {};
        resolve_state.rigid_routing.routed_by_record = 0u;
        resolve_state.rigid_routing.routed_particles = 0u;
        resolve_state.rigid_routing.routed_apex = 0u;
        resolve_state.rigid_routing.routed_animated = 0u;
        resolve_state.rigid_routing.not_moving = 0u;
        resolve_state.rigid_routing.without_scene_info = 0u;
        resolve_state.rigid_routing.changed_without_record.clear();
        resolve_state.rigid_routing.element_not_proxy.clear();
        resolve_state.cpu_built_captures = 0u;
        resolve_state.cpu_built_with_history = 0u;
        resolve_state.tessellated_captures = 0u;
        resolve_state.tessellated_frame_captures_max = 0u;
        resolve_state.history_misses = {};
        resolve_state.other_depth_draws = 0u;
        resolve_state.skinned_replays = 0u;
        resolve_state.static_replays = 0u;
        resolve_state.tessellated_rebuilds = 0u;
        resolve_state.rope_draws = {};
        resolve_state.rope_rebuild_draws = {};
        resolve_state.reattach_shown_nowhere = {};
        resolve_state.rebuild_checks.clear();
        resolve_state.shadow_tallies = {};
        resolve_state.transform_note = {};
        resolve_state.transform_samples.clear();
        resolve_state.transform_proxy_vtables.clear();
        resolve_state.repeated_key_draws = {};
        resolve_state.key_continuity = {};
        resolve_state.pool_key_changes = {};
        resolve_state.particle_draws = {};
        resolve_state.apex_seen_writes.clear();
        resolve_state.apex_off_thread_draws = {};
        resolve_state.masks_without_motion = {};
        resolve_state.mask_notes.clear();
        resolve_state.material_history_misses = {};
        resolve_state.last_drawn_misses = {};
        resolve_state.proxy_fallbacks = {};
        resolve_state.set_mesh_fallbacks = {};
        resolve_state.unchanged_materials = {};
        resolve_state.unchanged_material_value_changes = 0u;
        resolve_state.evaluated_stages = {};
        resolve_state.set_mesh_misses_by_parameter = {};
        resolve_state.not_drawn_last_render_notes.clear();
        resolve_state.history_skips = {};
        resolve_state.rebuild_sources = {};
        resolve_state.other_translation_history_draws = 0u;
        resolve_state.temporary_material_sets = 0u;
        resolve_state.ocean_motions = {};
        for (const std::string& note : resolve_state.history_notes) {
          reshade::log::message(reshade::log::level::info, std::format("batmanac history note: {}", note).c_str());
        }
        resolve_state.history_notes.clear();
        resolve_state.position_notes = 0u;
        for (const auto& [family, tally] : resolve_state.view_families) {
          reshade::log::message(reshade::log::level::info,
                                std::format("batmanac view family 0x{:08X}, last 120 frames: {} draws into a render-size depth in {} frames, first in {}; {} with another "
                                            "view than the family's record, {} set up for another family; records against the engine's upload: {} checked, {} differ, up to {} floats; "
                                            "last other view: VS 0x{:08X} set up {} rows 0x{:02X} PreViewTranslation ({:.1f}, {:.1f}, {:.1f}); "
                                            "last first draw: VS 0x{:08X} PreViewTranslation ({:.1f}, {:.1f}, {:.1f}), color target format {} {}x{}",
                                            family, tally.draws, tally.frames, tally.first_frames, tally.other_view_draws, tally.setup_family_mismatches, tally.upload_checks,
                                            tally.upload_mismatches, tally.upload_floats, tally.other_view_vertex_shader,
                                            tally.other_view_setup, tally.other_view_rows, tally.other_view_translation[0], tally.other_view_translation[1],
                                            tally.other_view_translation[2], tally.vertex_shader, tally.translation[0], tally.translation[1], tally.translation[2],
                                            static_cast<int>(tally.target.Format), tally.target.Width, tally.target.Height)
                                    .c_str());
        }
        resolve_state.view_families.clear();
        resolve_state.ended_records = {};
        resolve_state.previous_misses = {};
        resolve_state.apex_chunk_draws_with_own = 0u;
        resolve_state.particle_sprite_depth_draws.clear();
        resolve_state.tessellated_draws.clear();
        resolve_state.constant_slots_without_engine_bytes.clear();
        resolve_state.other_domain_slot_10_buffers.clear();
        resolve_state.slot_10_buffer_bytes = 0u;
        resolve_state.kept_constants_against_upload.clear();
        resolve_state.kept_constants_notes.clear();
        resolve_state.unreplayed_stream_writers.clear();
        resolve_state.dynamic_streams_without_writes.clear();
        resolve_state.skinned_mesh_updates_in_player_render = 0u;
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
#ifndef NDEBUG
  const std::uint64_t skinned_mesh_updates_before = resolve_state.skinned_mesh_updates;
#endif
  render_scene_trampoline(renderer);
#ifndef NDEBUG
  if (render == SceneRender::PLAYER) {
    resolve_state.skinned_mesh_updates_in_player_render += static_cast<std::uint32_t>(resolve_state.skinned_mesh_updates - skinned_mesh_updates_before);
  }
#endif
  render_bracket = outer_bracket;
  // A capture or extra-family render binds twins before the player render's upscale attempt; they end with it.
  if (!BindsBiasedSamplers()) {
    RestoreGameSamplers(reinterpret_cast<ID3D11DeviceContext*>(game_queue.load()->get_immediate_command_list()->get_native()));
  }
  if (render == SceneRender::PLAYER) {
    ++resolve_state.player_render;
    {
      const std::unique_lock lock(shared_player_render.mutex);
      shared_player_render.value = resolve_state.player_render;
    }
#ifndef NDEBUG
    ++resolve_state.draw_bracket.player_renders_by_runner_entries[std::min(resolve_state.runner_entries_in_render, 2u)];
    resolve_state.runner_entries_in_render = 0u;
#endif
  }
#ifndef NDEBUG
  ++resolve_state.draw_bracket.renders[static_cast<std::size_t>(render) - 1u];
  if (render == SceneRender::PLAYER) {
    if (resolve_state.player_engine_frame.has_value()) {
      const std::uint32_t step = engine_frame - *resolve_state.player_engine_frame;
      ++resolve_state.draw_bracket.engine_frame_steps[(step == 1u ? 0u : (step == 2u ? 1u : 2u))];
    }
    resolve_state.player_engine_frame = engine_frame;
  }
#endif
}

// Runs call as an engine call after the fog when it marks: the draws inside it are marked. Its result is passed on.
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
#ifndef NDEBUG
      ++resolve_state.runner_entries_in_render;
#endif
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

// Group 2 begins only for views with x-ray, scan or thermal on; groups 2-3 then clear the scene depth and overwrite the
// scene alpha that the held-back draws tested against and faded by at their own draw. While held-back draws remain, both
// are copied here, as group 1 left them.
// A render marked at group 1's effect call (a view holding a group-1 effect) is upscaled at group 3's begin, whose depth
// pass clears the depth group 2 tested against; any other player render gets a copy of that depth here for its upscale.
static std::uintptr_t __fastcall OnGroupBegin(void* renderer, void*, std::uint32_t group, std::uint32_t second, std::uint32_t third, std::uint32_t fourth) {
  RunAtBoundary("out of memory at the upscaler entry", [&]() {
    const bool player_render = (render_bracket.render == SceneRender::PLAYER);
    if (group == 3u && player_render && resolve_state.group_three_upscale_render == resolve_state.player_render) {
      OnUpscalerEntry(renderer, UpscalePlace::GROUP_THREE_BEGIN);
    }
    // Without the engine's depth texture and its view the upscale turns anti-aliasing off with the reason.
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
      // A copy is recreated when the engine's texture changes description; recreated is set then.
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
#ifndef NDEBUG
          ++resolve_state.draw_bracket.group_one_copies;
          resolve_state.draw_bracket.group_one_copies_after_effect_entry += (resolve_state.group_three_upscale_render == resolve_state.player_render ? 1u : 0u);
#endif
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
#ifndef NDEBUG
  if (render_bracket.render == SceneRender::PLAYER && group == 1u) {
    const auto views = EngineField<std::uintptr_t>(renderer, RENDERER_VIEWS_FIELD);
    std::array<std::int32_t, 2> primitives = {};
    for (std::int32_t i = 0; i < std::max(EngineField<std::int32_t>(renderer, RENDERER_VIEW_COUNT_FIELD), 0); ++i) {
      const auto* group_state = reinterpret_cast<const void*>(views + static_cast<std::uintptr_t>(i) * VIEW_STRIDE + group * VIEW_GROUP_TRANSLUCENCY_STRIDE);
      primitives[0] += std::max(EngineField<std::int32_t>(group_state, VIEW_TRANSLUCENCY_PREPASS_COUNT_FIELD), 0);
      primitives[1] += std::max(EngineField<std::int32_t>(group_state, VIEW_POST_TRANSLUCENCY_DEPTH_COUNT_FIELD), 0);
    }
    for (std::size_t list = 0u; list < primitives.size(); ++list) {
      resolve_state.draw_bracket.translucency_depth_list_calls[list] += (primitives[list] != 0 ? 1u : 0u);
      resolve_state.draw_bracket.translucency_depth_list_primitives[list] += static_cast<std::uint32_t>(primitives[list]);
    }
  }
#endif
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
