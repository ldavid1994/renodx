/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>

#include "./engine_offsets.hpp"
#include "./upscaling_state.hpp"

namespace batmanac::upscaling {

// The Ocean draw the thread's next draw is: Waves (0) or Skirt (1), its proxy, the view's PreViewTranslation and the
// slope of the waves vertex buffer's rim fade.
struct OceanParametersCall {
  std::uint64_t frame = UINT64_MAX;
  std::uintptr_t proxy = 0u;
  std::size_t draw = 0u;
  std::array<float, 3> translation = {};
  float rim_scale = 0.f;
};
static thread_local std::optional<OceanParametersCall> ocean_parameters_call;
static void* ocean_parameters_trampoline = nullptr;

static void __cdecl OnOceanParameters(std::uintptr_t return_address, const std::byte* proxy, const std::byte* view) {
  const auto caller = std::ranges::find(OCEAN_PARAMETERS_RETURN_OFFSETS, return_address - game_image);
  assert(caller != OCEAN_PARAMETERS_RETURN_OFFSETS.end());
  const std::byte* const vertex_buffer = proxy + OCEAN_WAVES_VERTEX_BUFFER_FIELD;
  assert(EngineField<std::uintptr_t>(vertex_buffer, VTABLE_FIELD) == game_image + OCEAN_WAVES_VERTEX_BUFFER_VTABLE_OFFSET);
  // The vertex buffer's rim fade: clamp(2 * (1 - max(|x|, |y|) * N / ((N - 4) * size / 2)), 0, 1) at grid point (x, y).
  const double points = std::clamp(EngineField<std::uint32_t>(vertex_buffer, OCEAN_GRID_POINTS_FIELD), 4u, 100u);
  const double size = EngineField<float>(vertex_buffer, OCEAN_GRID_SIZE_FIELD);
  ocean_parameters_call = OceanParametersCall{
      .frame = resolve_state.player_render,
      .proxy = reinterpret_cast<std::uintptr_t>(proxy),
      .draw = static_cast<std::size_t>(caller - OCEAN_PARAMETERS_RETURN_OFFSETS.begin()),
      .translation = EngineField<std::array<float, 3>>(view, VIEW_PRE_VIEW_TRANSLATION_FIELD),
      .rim_scale = static_cast<float>(points / ((points - 4.0) * size * 0.5)),
  };
}

// Entered in place of SetParameters: the return address at esp, the view at esp + 4, the proxy in ebx. pushad and pushfd
// add 36 bytes.
__declspec(naked) static void OceanParametersStub() {
  __asm {
    pushad
    pushfd
    push dword ptr [esp + 36 + 4]
    push ebx
    push dword ptr [esp + 36 + 8]
    call OnOceanParameters
    add esp, 12
    popfd
    popad
    jmp ocean_parameters_trampoline
  }
}

}  // namespace batmanac::upscaling
