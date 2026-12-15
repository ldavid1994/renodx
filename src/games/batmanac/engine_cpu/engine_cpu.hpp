/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <new>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/detour.hpp"
#include "../../../utils/platform.hpp"
#include "./particle_sort.hpp"

// Faster paths for engine CPU work: a bit-identical replacement for the fmod import, and the sprite particle sort.
namespace batmanac::engine_cpu {

// The exe's IAT slot for msvcr90's _CIfmod (4-byte aligned). It is checked against the export before it is swapped.
constexpr std::uintptr_t FMOD_IMPORT_SLOT_OFFSET = 0xE054DCu;

// The exe's Sort<FParticleOrder>, called by the sprite particle sort, and its first bytes, which are checked before it
// is hooked.
constexpr std::uintptr_t PARTICLE_SORT_OFFSET = 0x65B310u;
constexpr std::array<std::uint8_t, 16> PARTICLE_SORT_BYTES = {
    0x8B, 0x4C, 0x24, 0x08, 0x81, 0xEC, 0x04, 0x01, 0x00, 0x00, 0x83, 0xF9, 0x02, 0x0F, 0x8C, 0x82};
// Up to this count, use the engine's sort, since the setup of the radix passes costs more than it saves.
constexpr std::int32_t ENGINE_SORT_MAX_COUNT = 64;

static void* crt_fmod = nullptr;
static void** fmod_import_slot = nullptr;

// Sort(entries, count), __cdecl.
using ParticleSortFunction = void(__cdecl*)(ParticleOrder*, std::int32_t);
static ParticleSortFunction particle_sort_trampoline = nullptr;

// Called through the exe's _CIfmod import with y in st0 and x in st1. Pops both and leaves fmod(x, y) in st0.
// msvcr90 classifies both with fxam. For a positive normal y, a normal x reaches fprem, which returns x when |x| < y,
// and a zero or denormal x returns +0.0. This function handles those cases without another x87 register.
// Every other input jumps to msvcr90 with the x87 stack unchanged. eax and the flags are restored on every path.
__declspec(naked) static void FmodFastPath() {
  __asm {
    pushfd
    push eax
    // fxam puts C3, C2, C1 (sign) and C0 in ah. Test for a positive normal y.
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
    // Test |x| < y as -y < x < y, compared at the registers' full precision.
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

static void __cdecl OnParticleSort(ParticleOrder* entries, std::int32_t count) {
  if (count <= ENGINE_SORT_MAX_COUNT) {
    particle_sort_trampoline(entries, count);
    return;
  }
  // One buffer per sorting thread, grown to the largest count it has sorted.
  thread_local std::vector<ParticleOrder> scratch;
  bool sorted = false;
  try {
    sorted = SortByKeyDescending({entries, static_cast<std::size_t>(count)}, &scratch);
  } catch (const std::bad_alloc&) {
    reshade::log::message(reshade::log::level::error, "batmanac engine cpu: out of memory for the particle sort's buffer; this sort runs in the engine");
  }
  if (!sorted) {
    particle_sort_trampoline(entries, count);
  }
}

// Swaps the IAT slot's pointer from one function to the other. Returns false when the slot held something else or its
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

// The device that controls the hooks' lifetime. The first D3D11 device claims it, and it is released after that
// device's teardown.
static std::atomic<reshade::api::device*> hooked_device = nullptr;

static void OnInitDevice(reshade::api::device* device) {
  if (device->get_api() != reshade::api::device_api::d3d11) return;
  reshade::api::device* unclaimed = nullptr;
  if (!hooked_device.compare_exchange_strong(unclaimed, device)) return;
  auto* image = reinterpret_cast<std::byte*>(GetModuleHandleW(nullptr));
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + dos_header->e_lfanew);
  const DWORD image_size = nt_headers->OptionalHeader.SizeOfImage;

  HMODULE crt = GetModuleHandleW(L"msvcr90.dll");
  void* crt_fmod_export = (crt != nullptr ? reinterpret_cast<void*>(GetProcAddress(crt, "_CIfmod")) : nullptr);
  auto** import_slot = reinterpret_cast<void**>(image + FMOD_IMPORT_SLOT_OFFSET);
  if (FMOD_IMPORT_SLOT_OFFSET + sizeof(void*) > image_size) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac engine cpu: the exe image (0x{:X} bytes) ends before the fmod import slot at offset 0x{:X}; fmod keeps its own path", image_size,
                                      FMOD_IMPORT_SLOT_OFFSET).c_str());
  } else if (crt_fmod_export == nullptr || *import_slot != crt_fmod_export) {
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

  std::byte* particle_sort = image + PARTICLE_SORT_OFFSET;
  if (PARTICLE_SORT_OFFSET + PARTICLE_SORT_BYTES.size() > image_size) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac engine cpu: the exe image (0x{:X} bytes) ends before the particle sort at offset 0x{:X}; particles keep the engine's sort", image_size,
                                      PARTICLE_SORT_OFFSET).c_str());
  } else if (std::memcmp(particle_sort, PARTICLE_SORT_BYTES.data(), PARTICLE_SORT_BYTES.size()) != 0) {
    reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: the particle sort differs from the expected bytes; particles keep the engine's sort");
  } else {
    particle_sort_trampoline = reinterpret_cast<ParticleSortFunction>(particle_sort);
    bool installed = false;
    try {
      renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&particle_sort_trampoline), &OnParticleSort)});
      installed = true;
    } catch (const std::exception& error) {
      particle_sort_trampoline = nullptr;
      reshade::log::message(reshade::log::level::warning, std::format("batmanac engine cpu: cannot hook the particle sort ({}); particles keep the engine's sort", error.what()).c_str());
    }
    if (installed) {
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac engine cpu: particle radix sort at 0x{:08X}", reinterpret_cast<std::uintptr_t>(particle_sort)).c_str());
    }
  }
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (hooked_device.load() != device) return;
  if (fmod_import_slot != nullptr) {
    if (!SwapFmodImport(fmod_import_slot, reinterpret_cast<void*>(&FmodFastPath), crt_fmod)) {
      // The exe may still call the fast path, so prevent the add-on from being unloaded.
      const bool pinned = renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&FmodFastPath));
      reshade::log::message(reshade::log::level::error, (pinned ? "batmanac engine cpu: the fmod import slot was not restored; the add-on stays loaded"
                                                                 : "batmanac engine cpu: the fmod import slot was not restored and the add-on could not be pinned"));
    }
    fmod_import_slot = nullptr;
  }
  if (particle_sort_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&particle_sort_trampoline), &OnParticleSort)});
      particle_sort_trampoline = nullptr;
    } catch (const std::exception& error) {
      // The exe may still jump to the detour, so prevent the add-on from being unloaded.
      const bool pinned = renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&OnParticleSort));
      reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: cannot unhook the particle sort ({}){}", error.what(),
                                                                    (pinned ? "; the add-on stays loaded" : "; the add-on could not be pinned")).c_str());
    }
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
