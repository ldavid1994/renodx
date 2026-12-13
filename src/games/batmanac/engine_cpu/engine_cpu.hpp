/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <format>

#include <include/reshade.hpp>

#include "../../../utils/platform.hpp"

// Faster paths for engine CPU work whose results stay bit-identical.
namespace batmanac::engine_cpu {

// The exe's import slot for msvcr90's _CIfmod (4-byte aligned), checked against the export before it is swapped.
constexpr std::uintptr_t FMOD_IMPORT_SLOT_OFFSET = 0xE054DCu;

static void* crt_fmod = nullptr;
static void** fmod_import_slot = nullptr;

// Entered through the exe's _CIfmod import: y in st0, x in st1; both are popped and fmod(x, y) is left in st0.
// msvcr90 classifies both with fxam: for a positive normal y, a normal x reaches fprem, which returns x when |x| < y,
// and a zero or denormal x returns +0.0. Those cases are answered here without another x87 register; every other
// input jumps to msvcr90 with the x87 stack untouched. eax and the flags are restored on every path.
__declspec(naked) static void FmodFastPath() {
  __asm {
    pushfd
    push eax
    // fxam's C3, C2, C1 (sign) and C0 in ah: a positive normal y.
    fxam
    fnstsw ax
    and ah, 0x47
    cmp ah, 0x04
    jne crt_path
    fxch st(1)
    fxam
    fnstsw ax
    fxch st(1)
    and ah, 0x45
    cmp ah, 0x04
    je normal_x
    // Zero or denormal x.
    cmp ah, 0x40
    je zero_result
    cmp ah, 0x44
    je zero_result
    jmp crt_path
  normal_x:
    // |x| < y as -y < x < y, compared at the registers' full precision.
    fucomi st, st(1)
    jbe crt_path
    fchs
    fucomi st, st(1)
    fchs
    jae crt_path
    pop eax
    popfd
    fstp st(0)
    ret
  zero_result:
    pop eax
    popfd
    fstp st(0)
    fstp st(0)
    fldz
    ret
  crt_path:
    pop eax
    popfd
    jmp crt_fmod
  }
}

// Swaps the import slot's pointer from one function to the other; false when the slot held something else or its
// protection could not be changed.
[[nodiscard]] static bool SwapFmodImport(void** slot, void* from, void* to) {
  DWORD old_protection = 0;
  if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: VirtualProtect of the fmod import slot failed ({})", GetLastError()).c_str());
    return false;
  }
  const bool swapped = (InterlockedCompareExchangePointer(slot, to, from) == from);
  if (VirtualProtect(slot, sizeof(void*), old_protection, &old_protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: restoring the fmod import slot's protection failed ({})", GetLastError()).c_str());
  }
  return swapped;
}

// The device whose lifetime the hooks follow, claimed by the first D3D11 device and released after its teardown.
static std::atomic<reshade::api::device*> hooked_device = nullptr;

static void OnInitDevice(reshade::api::device* device) {
  if (device->get_api() != reshade::api::device_api::d3d11) return;
  reshade::api::device* unclaimed = nullptr;
  if (!hooked_device.compare_exchange_strong(unclaimed, device)) return;
  auto* image = reinterpret_cast<std::byte*>(GetModuleHandleW(nullptr));

  HMODULE crt = GetModuleHandleW(L"msvcr90.dll");
  void* crt_fmod_export = (crt != nullptr ? reinterpret_cast<void*>(GetProcAddress(crt, "_CIfmod")) : nullptr);
  auto** import_slot = reinterpret_cast<void**>(image + FMOD_IMPORT_SLOT_OFFSET);
  if (crt_fmod_export == nullptr || *import_slot != crt_fmod_export) {
    reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: the exe's fmod import slot does not hold msvcr90's _CIfmod; fmod keeps its own path");
  } else {
    crt_fmod = crt_fmod_export;
    if (SwapFmodImport(import_slot, crt_fmod_export, reinterpret_cast<void*>(&FmodFastPath))) {
      fmod_import_slot = import_slot;
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac engine cpu: fmod fast path in import slot 0x{:08X}", reinterpret_cast<std::uintptr_t>(import_slot)).c_str());
    } else {
      reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: fmod import slot not swapped; fmod keeps its own path");
    }
  }
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (hooked_device.load() != device) return;
  if (fmod_import_slot != nullptr) {
    if (!SwapFmodImport(fmod_import_slot, reinterpret_cast<void*>(&FmodFastPath), crt_fmod)) {
      // The exe may still reach the fast path, so the add-on must not be unloaded.
      const bool pinned = renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&FmodFastPath));
      reshade::log::message(reshade::log::level::error, (pinned ? "batmanac engine cpu: the fmod import slot was not restored; the add-on stays loaded"
                                                                 : "batmanac engine cpu: the fmod import slot was not restored and the add-on could not be pinned"));
    }
    fmod_import_slot = nullptr;
  }
  hooked_device.store(nullptr);
}

static void Use(DWORD fdw_reason) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace batmanac::engine_cpu
