/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <dxgi1_4.h>
#include <Windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/detour.hpp"
#include "../../../utils/platform.hpp"
#include "../upscaling/engine_offsets.hpp"
#include "./gc_reachability.hpp"
#include "./particle_sort.hpp"
#include "./physx_id_pool.hpp"
#include "./render_ring_sync.hpp"
#include "./texture_pool_size.hpp"
#include "./texture_upload_pool.hpp"

// Faster paths for engine CPU work: a bit-identical replacement for the fmod import, the sprite particle sort, fewer
// render thread wakeups, texture uploads without a staging texture, the garbage collection walk on several threads, and
// a vector search for free PhysX object IDs. Also keeps the texture pool size from overflowing.
namespace batmanac::engine_cpu {

using batmanac::upscaling::EngineField;

// IAT slot for msvcr90!_CIfmod (4-byte aligned). It is checked against the export before it is swapped.
constexpr std::uintptr_t FMOD_IMPORT_SLOT_OFFSET = 0xE054DCu;

// UE3 Sort<FParticleOrder>, called by the sprite particle sort, and its first bytes, which are checked before it is
// hooked.
constexpr std::uintptr_t PARTICLE_SORT_OFFSET = 0x65B310u;
constexpr std::array<std::uint8_t, 16> PARTICLE_SORT_BYTES = {
    0x8B, 0x4C, 0x24, 0x08, 0x81, 0xEC, 0x04, 0x01, 0x00, 0x00, 0x83, 0xF9, 0x02, 0x0F, 0x8C, 0x82};
// Up to this count, use the stock sort, since the setup of the radix passes costs more than it saves.
constexpr std::int32_t ENGINE_SORT_MAX_COUNT = 64;

// UE3 GRenderCommandBuffer, and FEventWin's Trigger and Wait with their vtable slots.
constexpr std::uintptr_t RENDER_RING_OFFSET = 0x1256B20u;
constexpr std::uintptr_t EVENT_TRIGGER_OFFSET = 0xB02E0u;
constexpr std::uintptr_t EVENT_TRIGGER_SLOT_OFFSET = 0xE3A048u;
constexpr std::uintptr_t EVENT_WAIT_OFFSET = 0xB0310u;
constexpr std::uintptr_t EVENT_WAIT_SLOT_OFFSET = 0xE3A054u;

// UE3 FD3D11Texture2D::Lock and Unlock with their first bytes, and the GPixelFormats table.
constexpr std::uintptr_t TEXTURE_LOCK_OFFSET = 0x78CF90u;
constexpr std::array<std::uint8_t, 16> TEXTURE_LOCK_BYTES = {
    0x6A, 0xFF, 0x68, 0x63, 0x31, 0x18, 0x01, 0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x50, 0x83, 0xEC};
constexpr std::uintptr_t TEXTURE_UNLOCK_OFFSET = 0x78A2C0u;
constexpr std::array<std::uint8_t, 16> TEXTURE_UNLOCK_BYTES = {
    0x6A, 0xFF, 0x68, 0x98, 0x2E, 0x18, 0x01, 0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x50, 0x83, 0xEC};
constexpr std::uintptr_t PIXEL_FORMATS_OFFSET = 0x1175120u;

// Fields of FD3D11Texture2D, and the immediate context in FD3D11DynamicRHI.
constexpr std::size_t TEXTURE_RESOURCE_FIELD = 0x08u;
constexpr std::size_t TEXTURE_SIZE_X_FIELD = 0x14u;
constexpr std::size_t TEXTURE_SIZE_Y_FIELD = 0x18u;
constexpr std::size_t TEXTURE_MIP_COUNT_FIELD = 0x20u;
constexpr std::size_t TEXTURE_FORMAT_FIELD = 0x24u;
constexpr std::size_t TEXTURE_RHI_FIELD = 0x2Cu;
constexpr std::size_t RHI_CONTEXT_FIELD = 0x48u;
// PF_A8R8G8B8. The engine writes BGRA, and its textures are R8G8B8A8_UNORM.
constexpr std::uint32_t PIXEL_FORMAT_A8R8G8B8 = 2u;

// The walk of the UE3 garbage collection from the root objects, and its slot in the collection task's vtable.
constexpr std::uintptr_t GC_WALK_OFFSET = 0xAB480u;
constexpr std::uintptr_t GC_WALK_SLOT_OFFSET = 0xE38CB8u;
// UObject::AddReferencedObjects.
constexpr std::uintptr_t BASE_ADD_REFERENCED_OBJECTS_OFFSET = 0xA3950u;
// The begin and end addresses of the permanent objects.
constexpr std::uintptr_t PERMANENT_OBJECTS_OFFSET = 0x1243CA4u;
// The collection task's current object, which the engine names when a collection crashes.
constexpr std::size_t GC_CURRENT_OBJECT_FIELD = 0x10u;
constexpr int GC_WORKERS_MAX = 6;

static void* crt_fmod = nullptr;
static void** fmod_import_slot = nullptr;

// Sort(entries, count), __cdecl.
using ParticleSortFunction = void(__cdecl*)(ParticleOrder*, std::int32_t);
static ParticleSortFunction particle_sort_trampoline = nullptr;

using EventTriggerFunction = void(__thiscall*)(void*);
static EventTriggerFunction engine_event_trigger = nullptr;
static void** event_trigger_slot = nullptr;
using EventWaitFunction = BOOL(__thiscall*)(void*, DWORD);
static EventWaitFunction engine_event_wait = nullptr;
static void** event_wait_slot = nullptr;
static RenderRing* render_ring = nullptr;
// Set while the render thread sleeps on the ring's event, or is about to.
static std::atomic<bool> render_thread_sleeping = false;

// Lock(mip, array index, writing, out row pitch) and Unlock(mip, array index).
using TextureLockFunction = void*(__thiscall*)(void*, std::uint32_t, std::uint32_t, BOOL, std::uint32_t*);
static TextureLockFunction texture_lock_trampoline = nullptr;
using TextureUnlockFunction = void(__thiscall*)(void*, std::uint32_t, std::uint32_t);
static TextureUnlockFunction texture_unlock_trampoline = nullptr;
static const PixelFormatInfo* pixel_formats = nullptr;

// A mip locked for writing, whose upload waits for the unlock.
struct LockedMip {
  ID3D11Texture2D* resource;
  std::uint32_t subresource;
  MipLayout layout;
  UploadBuffer buffer;
};
// Only the thread that owns the immediate context locks textures, so these need no lock.
static std::vector<LockedMip> locked_mips;
static TextureUploadPool upload_pool;

// Walk(objects), where objects holds the root objects and has room for every object.
using GcWalkFunction = void(__thiscall*)(void*, EngineArray<GcObject*>*);
static GcWalkFunction engine_gc_walk = nullptr;
static void** gc_walk_slot = nullptr;
using AddReferencedObjectsFunction = void(__thiscall*)(GcObject*, EngineArray<GcObject*>*);
static GcEngine gc_engine = {};
static const std::uintptr_t* permanent_objects = nullptr;
// Created by the first collection.
static std::unique_ptr<ReachabilityWalker> gc_walker;

// IDPool::getNewID(pool) in PhysXCore.dll. Several threads call it.
using PhysxGetNewIdFunction = std::uint32_t(__stdcall*)(PhysxIdPool*);
static PhysxGetNewIdFunction physx_get_new_id_trampoline = nullptr;
static HMODULE hooked_physx_module = nullptr;
static FindLowestIdFunction find_lowest_physx_id = nullptr;

// FConfigCacheIni::GetInt(section, key, value, file) with its first bytes. Returns nonzero when the file has the key.
// The D3D11 RHI's constructor and then the streaming manager's constructor each call it once for the texture pool size,
// on the game thread.
using ConfigGetIntFunction = int(__thiscall*)(void* config, const wchar_t* section, const wchar_t* key, std::int32_t* value, const wchar_t* file);
constexpr std::uintptr_t CONFIG_GET_INT_OFFSET = 0x11C40u;
constexpr std::array<std::uint8_t, 16> CONFIG_GET_INT_BYTES = {
    0x6A, 0xFF, 0x68, 0xE8, 0x38, 0x19, 0x01, 0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x50, 0x83, 0xEC};
constexpr std::array<std::uintptr_t, 2> POOL_SIZE_CALL_OFFSETS = {0x78FB21u, 0x267CB8u};
static ConfigGetIntFunction config_get_int = nullptr;
// The distance fields of the redirected calls, in the order the game runs them. Null when not redirected.
static std::array<std::byte*, POOL_SIZE_CALL_OFFSETS.size()> pool_size_calls = {};
static std::atomic<std::size_t> pool_size_reads = 0u;
// Local memory of the GPU that the game renders with. 0 when unknown.
static std::uint64_t local_vram_mib = 0u;

// Called through the _CIfmod import with y in st0 and x in st1. Pops both and leaves fmod(x, y) in st0.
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

static void* ReadDataWrittenEvent() {
  // The writer creates the event on its first commit.
  return std::atomic_ref(render_ring->data_written_event).load(std::memory_order_acquire);
}

static void __fastcall OnEventTrigger(void* event, void*) {
  if (event == ReadDataWrittenEvent() && !ReaderNeedsSignal(render_thread_sleeping)) return;
  engine_event_trigger(event);
}

static BOOL __fastcall OnEventWait(void* event, void*, DWORD milliseconds) {
  if (event != ReadDataWrittenEvent() || milliseconds == 0u) return engine_event_wait(event, milliseconds);
  const bool signaled = WaitForRingData(render_ring, &render_thread_sleeping, [event, milliseconds] {
    return engine_event_wait(event, milliseconds) != FALSE;
  });
  return (signaled ? TRUE : FALSE);
}

static void* __fastcall OnTextureLock(void* texture, void*, std::uint32_t mip, std::uint32_t array_index, BOOL writing, std::uint32_t* row_pitch) {
  auto* resource = EngineField<ID3D11Texture2D*>(texture, TEXTURE_RESOURCE_FIELD);
  const auto mip_count = EngineField<std::uint32_t>(texture, TEXTURE_MIP_COUNT_FIELD);
  if (writing == FALSE || resource == nullptr || mip >= mip_count) {
    return texture_lock_trampoline(texture, mip, array_index, writing, row_pitch);
  }
  D3D11_TEXTURE2D_DESC desc = {};
  resource->GetDesc(&desc);
  const std::optional<MipLayout> layout = ComputeMipLayout(
      EngineField<std::uint32_t>(texture, TEXTURE_SIZE_X_FIELD), EngineField<std::uint32_t>(texture, TEXTURE_SIZE_Y_FIELD), mip,
      pixel_formats[EngineField<std::uint32_t>(texture, TEXTURE_FORMAT_FIELD)]);
  // UpdateSubresource needs a default, single-sample texture.
  if (desc.Usage != D3D11_USAGE_DEFAULT || desc.SampleDesc.Count > 1u || !layout.has_value()) {
    return texture_lock_trampoline(texture, mip, array_index, writing, row_pitch);
  }
  try {
    UploadBuffer buffer = upload_pool.Acquire(layout->total_bytes);
    void* data = buffer.bytes.get();
    locked_mips.push_back({.resource = resource, .subresource = (array_index * mip_count) + mip, .layout = *layout, .buffer = std::move(buffer)});
    *row_pitch = layout->row_pitch;
    return data;
  } catch (const std::bad_alloc&) {
    reshade::log::message(reshade::log::level::error,
                          std::format("batmanac engine cpu: out of memory for a {} byte texture upload; the engine uploads this mip", layout->total_bytes).c_str());
  }
  return texture_lock_trampoline(texture, mip, array_index, writing, row_pitch);
}

static void __fastcall OnTextureUnlock(void* texture, void*, std::uint32_t mip, std::uint32_t array_index) {
  auto* resource = EngineField<ID3D11Texture2D*>(texture, TEXTURE_RESOURCE_FIELD);
  const std::uint32_t subresource = (array_index * EngineField<std::uint32_t>(texture, TEXTURE_MIP_COUNT_FIELD)) + mip;
  // Search from the newest lock. A texture released while locked leaves its entry behind, and a new one can reuse its
  // address.
  const auto locked = std::find_if(locked_mips.rbegin(), locked_mips.rend(), [resource, subresource](const LockedMip& candidate) {
    return candidate.resource == resource && candidate.subresource == subresource;
  });
  if (locked == locked_mips.rend()) {
    texture_unlock_trampoline(texture, mip, array_index);
    return;
  }
  std::byte* data = locked->buffer.bytes.get();
  if (EngineField<std::uint32_t>(texture, TEXTURE_FORMAT_FIELD) == PIXEL_FORMAT_A8R8G8B8) {
    SwapRedAndBlue(data, locked->layout);
  }
  auto* context = EngineField<ID3D11DeviceContext*>(EngineField<void*>(texture, TEXTURE_RHI_FIELD), RHI_CONTEXT_FIELD);
  context->UpdateSubresource(resource, subresource, nullptr, data, locked->layout.row_pitch, 0u);
  upload_pool.Release(std::move(locked->buffer));
  locked_mips.erase(std::next(locked).base());
}

static void __fastcall OnGcWalk(void* task, void*, EngineArray<GcObject*>* objects) {
  try {
    if (gc_walker == nullptr) {
      // Leave one core to the calling thread and one to the render thread.
      const int workers = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) - 2, 1, GC_WORKERS_MAX);
      gc_walker = std::make_unique<ReachabilityWalker>(static_cast<std::uint32_t>(workers));
      reshade::log::message(reshade::log::level::info, std::format("batmanac engine cpu: garbage collection walk on {} worker threads", workers).c_str());
    }
    gc_walker->Reserve(static_cast<std::uint32_t>(objects->capacity));
  } catch (const std::exception& error) {
    // Walk first, because formatting the message can run out of memory too.
    engine_gc_walk(task, objects);
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: cannot set up the garbage collection walk ({}); this collection ran in the engine", error.what()).c_str());
    return;
  }
  gc_engine.permanent_objects_begin = permanent_objects[0];
  gc_engine.permanent_objects_end = permanent_objects[1];
  gc_walker->Walk(*objects, gc_engine, [task, objects](GcObject* object, std::vector<GcObject*>* added) {
    *reinterpret_cast<GcObject**>(static_cast<std::byte*>(task) + GC_CURRENT_OBJECT_FIELD) = object;
    // The engine allocates this array, so its functions can grow it. The caller only frees it after the walk.
    objects->count = 0;
    reinterpret_cast<AddReferencedObjectsFunction>(object->vtable[ADD_REFERENCED_OBJECTS_SLOT])(object, objects);
    added->insert(added->end(), objects->data, objects->data + objects->count);
  });
}

// Runs in place of the two GetInt calls for the texture pool size. A __fastcall function with an unused second
// parameter receives the same registers and stack as a __thiscall one.
static int __fastcall OnReadTexturePoolSize(void* config, void*, const wchar_t* section, const wchar_t* key, std::int32_t* value, const wchar_t* file) {
  const std::size_t earlier_reads = pool_size_reads.fetch_add(1u);
  const int found = config_get_int(config, section, key, value, file);
  if (const std::int32_t configured = *value; found != 0 && ClampTexturePoolSize(configured, local_vram_mib) != configured) {
    *value = ClampTexturePoolSize(configured, local_vram_mib);
    if (earlier_reads == 0u) {
      // Format on the stack, because an exception must not reach the engine.
      std::array<char, 256> line = {};
      std::snprintf(line.data(), line.size(), "batmanac engine cpu: PoolSize=%d in BmEngine.ini does not fit the engine's texture pool (1 to %d MiB); GPU memory: %llu MiB (0 = unknown); using %d", configured, MAX_TEXTURE_POOL_MIB, local_vram_mib, *value);
      reshade::log::message(reshade::log::level::warning, line.data());
    }
  }
  return found;
}

static std::uint32_t __stdcall OnPhysxGetNewId(PhysxIdPool* pool) {
  return TakeId(pool, find_lowest_physx_id);
}

// Swaps the pointer in an IAT or vtable slot from one function to the other. Returns false when the slot held
// something else or its protection could not be changed.
[[nodiscard]] static bool SwapPointerSlot(void** slot, void* from, void* to, std::string_view name) {
  DWORD old_protection = 0;
  if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: VirtualProtect of the {} slot failed ({})", name, GetLastError()).c_str());
    return false;
  }
  const bool swapped = (InterlockedCompareExchangePointer(slot, to, from) == from);
  if (VirtualProtect(slot, sizeof(void*), old_protection, &old_protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: restoring the {} slot's protection failed ({})", name, GetLastError()).c_str());
  }
  return swapped;
}

// Puts the engine's function back in a slot. On failure the exe may still call the hook, so the add-on is kept loaded.
[[nodiscard]] static bool RestorePointerSlot(void** slot, void* hook, void* original, std::string_view name) {
  if (SwapPointerSlot(slot, hook, original, name)) return true;
  const bool pinned = renodx::utils::platform::PinModule(hook);
  reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: the {} slot was not restored{}", name,
                                                                (pinned ? "; the add-on stays loaded" : " and the add-on could not be pinned")).c_str());
  return false;
}

// Points a call's distance field at a function. Returns false when the page's protection cannot be changed.
[[nodiscard]] static bool RedirectCall(std::byte* distance, const void* target) {
  DWORD protection = 0;
  if (VirtualProtect(distance, sizeof(std::int32_t), PAGE_EXECUTE_READWRITE, &protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: cannot change the call for PoolSize at 0x{:08X} (error {})", reinterpret_cast<std::uintptr_t>(distance) - 1u, GetLastError()).c_str());
    return false;
  }
  const auto relative = static_cast<std::int32_t>(reinterpret_cast<std::uintptr_t>(target) - reinterpret_cast<std::uintptr_t>(distance) - sizeof(std::int32_t));
  std::memcpy(distance, &relative, sizeof(relative));
  if (VirtualProtect(distance, sizeof(std::int32_t), protection, &protection) == FALSE) {
    reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: restoring the protection of the call for PoolSize failed (error {})", GetLastError()).c_str());
  }
  FlushInstructionCache(GetCurrentProcess(), distance, sizeof(std::int32_t));
  return true;
}

static void RestorePoolSizeCalls() {
  for (std::byte*& distance : pool_size_calls) {
    // The add-on stays loaded, so a call that cannot be restored keeps working.
    if (distance != nullptr && RedirectCall(distance, reinterpret_cast<const void*>(config_get_int))) {
      distance = nullptr;
    }
  }
}

// Redirects the two calls that read the texture pool size. Does nothing once the game has made one of them.
// The game creates a test device on each adapter in order and renders with the first one, so only the first device's
// memory counts.
static void HookTexturePoolSize(std::byte* image, std::size_t image_size, ID3D11Device* device) {
  if (pool_size_reads.load() != 0u || pool_size_calls.front() != nullptr) return;
  std::byte* const get_int = image + CONFIG_GET_INT_OFFSET;
  const bool known = std::ranges::max(POOL_SIZE_CALL_OFFSETS) + 1u + sizeof(std::int32_t) <= image_size
                     && std::memcmp(get_int, CONFIG_GET_INT_BYTES.data(), CONFIG_GET_INT_BYTES.size()) == 0
                     && std::ranges::all_of(POOL_SIZE_CALL_OFFSETS, [&](std::uintptr_t call_offset) {
                          const std::byte* const call = image + call_offset;
                          return *call == std::byte{0xE8} && call + 1 + sizeof(std::int32_t) + EngineField<std::int32_t>(call, 1u) == get_int;
                        });
  if (!known) {
    reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: the config read of PoolSize differs from the expected bytes; PoolSize is not checked");
    return;
  }
  // Both reads come after the game's first device, which it releases at once. The add-on must stay loaded until then.
  if (!renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&OnReadTexturePoolSize))) {
    const DWORD error = GetLastError();
    reshade::log::message(reshade::log::level::warning, std::format("batmanac engine cpu: cannot keep the add-on loaded (error {}); PoolSize is not checked", error).c_str());
    return;
  }
  local_vram_mib = 0u;
  Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_device;
  Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
  if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi_device))) && SUCCEEDED(dxgi_device->GetAdapter(&adapter))) {
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory_info = {};
    DXGI_ADAPTER_DESC adapter_desc = {};
    if (SUCCEEDED(adapter.As(&adapter3)) && SUCCEEDED(adapter3->QueryVideoMemoryInfo(0u, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory_info))) {
      local_vram_mib = memory_info.Budget >> 20u;
    }
    if (local_vram_mib == 0u && SUCCEEDED(adapter->GetDesc(&adapter_desc))) {
      // A 32-bit size, so it is too small for GPUs with 4 GiB or more.
      local_vram_mib = adapter_desc.DedicatedVideoMemory >> 20u;
    }
  }
  config_get_int = reinterpret_cast<ConfigGetIntFunction>(get_int);
  for (std::size_t call = 0u; call < POOL_SIZE_CALL_OFFSETS.size(); ++call) {
    std::byte* const distance = image + POOL_SIZE_CALL_OFFSETS[call] + 1;
    if (!RedirectCall(distance, reinterpret_cast<const void*>(&OnReadTexturePoolSize))) {
      // With only one read clamped, the two constructors would use different sizes.
      RestorePoolSizeCalls();
      return;
    }
    pool_size_calls[call] = distance;
  }
}

// Restores the calls at a device's teardown, once the game has made them all.
static void UnhookTexturePoolSize() {
  if (pool_size_reads.load() >= POOL_SIZE_CALL_OFFSETS.size()) {
    RestorePoolSizeCalls();
  }
}

// The device that controls the hooks' lifetime. The first D3D11 device claims it, and it is released after that
// device's teardown.
static std::atomic<reshade::api::device*> hooked_device = nullptr;

// Signals the ring's event directly, for a render thread that went to sleep without the hooks' flag.
static void WakeRenderThread() {
  if (void* event = ReadDataWrittenEvent(); event != nullptr) {
    engine_event_trigger(event);
  }
}

static void OnInitDevice(reshade::api::device* device) {
  if (device->get_api() != reshade::api::device_api::d3d11) return;
  reshade::api::device* unclaimed = nullptr;
  if (!hooked_device.compare_exchange_strong(unclaimed, device)) return;
  auto* image = reinterpret_cast<std::byte*>(GetModuleHandleW(nullptr));
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + dos_header->e_lfanew);
  const DWORD image_size = nt_headers->OptionalHeader.SizeOfImage;

  HookTexturePoolSize(image, image_size, reinterpret_cast<ID3D11Device*>(device->get_native()));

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
    if (SwapPointerSlot(import_slot, crt_fmod_export, reinterpret_cast<void*>(&FmodFastPath), "fmod import")) {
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

  if (RENDER_RING_OFFSET + sizeof(RenderRing) > image_size) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac engine cpu: the exe image (0x{:X} bytes) ends before the render ring at offset 0x{:X}; the render thread keeps the engine's wakeups", image_size,
                                      RENDER_RING_OFFSET).c_str());
  } else {
    render_ring = reinterpret_cast<RenderRing*>(image + RENDER_RING_OFFSET);
    engine_event_wait = reinterpret_cast<EventWaitFunction>(image + EVENT_WAIT_OFFSET);
    engine_event_trigger = reinterpret_cast<EventTriggerFunction>(image + EVENT_TRIGGER_OFFSET);
    auto** wait_slot = reinterpret_cast<void**>(image + EVENT_WAIT_SLOT_OFFSET);
    auto** trigger_slot = reinterpret_cast<void**>(image + EVENT_TRIGGER_SLOT_OFFSET);
    // Hook the wait first: the trigger hook only signals a wait that announces itself.
    if (SwapPointerSlot(wait_slot, reinterpret_cast<void*>(engine_event_wait), reinterpret_cast<void*>(&OnEventWait), "event wait")) {
      event_wait_slot = wait_slot;
      if (SwapPointerSlot(trigger_slot, reinterpret_cast<void*>(engine_event_trigger), reinterpret_cast<void*>(&OnEventTrigger), "event trigger")) {
        event_trigger_slot = trigger_slot;
        WakeRenderThread();
        reshade::log::message(reshade::log::level::info,
                              std::format("batmanac engine cpu: render ring wakeups in event slots 0x{:08X} and 0x{:08X}", reinterpret_cast<std::uintptr_t>(trigger_slot),
                                          reinterpret_cast<std::uintptr_t>(wait_slot)).c_str());
      } else {
        reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: event trigger slot not swapped; the render thread polls the ring but keeps every signal");
      }
    } else {
      reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: event wait slot not swapped; the render thread keeps the engine's wakeups");
    }
  }

  std::byte* texture_lock = image + TEXTURE_LOCK_OFFSET;
  std::byte* texture_unlock = image + TEXTURE_UNLOCK_OFFSET;
  if (PIXEL_FORMATS_OFFSET + sizeof(PixelFormatInfo) > image_size) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac engine cpu: the exe image (0x{:X} bytes) ends before the pixel formats at offset 0x{:X}; texture uploads keep the engine's path", image_size,
                                      PIXEL_FORMATS_OFFSET).c_str());
  } else if (std::memcmp(texture_lock, TEXTURE_LOCK_BYTES.data(), TEXTURE_LOCK_BYTES.size()) != 0
             || std::memcmp(texture_unlock, TEXTURE_UNLOCK_BYTES.data(), TEXTURE_UNLOCK_BYTES.size()) != 0) {
    reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: the texture lock or unlock differs from the expected bytes; texture uploads keep the engine's path");
  } else {
    pixel_formats = reinterpret_cast<const PixelFormatInfo*>(image + PIXEL_FORMATS_OFFSET);
    texture_lock_trampoline = reinterpret_cast<TextureLockFunction>(texture_lock);
    texture_unlock_trampoline = reinterpret_cast<TextureUnlockFunction>(texture_unlock);
    bool installed = false;
    try {
      renodx::utils::detour::Install(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&texture_lock_trampoline), &OnTextureLock),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&texture_unlock_trampoline), &OnTextureUnlock),
      });
      installed = true;
    } catch (const std::exception& error) {
      texture_lock_trampoline = nullptr;
      texture_unlock_trampoline = nullptr;
      reshade::log::message(reshade::log::level::warning, std::format("batmanac engine cpu: cannot hook the texture lock ({}); texture uploads keep the engine's path", error.what()).c_str());
    }
    if (installed) {
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac engine cpu: texture uploads without staging textures at 0x{:08X}", reinterpret_cast<std::uintptr_t>(texture_lock)).c_str());
    }
  }

  if (std::max(GC_WALK_SLOT_OFFSET + sizeof(void*), PERMANENT_OBJECTS_OFFSET + (2u * sizeof(void*))) > image_size) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac engine cpu: the exe image (0x{:X} bytes) ends before the permanent objects at offset 0x{:X}; garbage collections keep the engine's walk", image_size,
                                      PERMANENT_OBJECTS_OFFSET).c_str());
  } else {
    engine_gc_walk = reinterpret_cast<GcWalkFunction>(image + GC_WALK_OFFSET);
    permanent_objects = reinterpret_cast<const std::uintptr_t*>(image + PERMANENT_OBJECTS_OFFSET);
    gc_engine.base_add_referenced_objects = image + BASE_ADD_REFERENCED_OBJECTS_OFFSET;
    auto** walk_slot = reinterpret_cast<void**>(image + GC_WALK_SLOT_OFFSET);
    if (SwapPointerSlot(walk_slot, reinterpret_cast<void*>(engine_gc_walk), reinterpret_cast<void*>(&OnGcWalk), "garbage collection walk")) {
      gc_walk_slot = walk_slot;
      reshade::log::message(reshade::log::level::info,
                            std::format("batmanac engine cpu: garbage collection walk in slot 0x{:08X}", reinterpret_cast<std::uintptr_t>(walk_slot)).c_str());
    } else {
      reshade::log::message(reshade::log::level::warning, "batmanac engine cpu: garbage collection walk slot not swapped; garbage collections keep the engine's walk");
    }
  }

  if (HMODULE physx_module = GetModuleHandleW(L"PhysXCore.dll"); physx_module == nullptr) {
    // The game loads PhysX after its first, short-lived device.
    reshade::log::message(reshade::log::level::info, "batmanac engine cpu: PhysXCore.dll is not loaded yet; the next device hooks its ID search");
  } else {
    auto* physx_image = reinterpret_cast<std::uint8_t*>(physx_module);
    const auto* physx_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(physx_image + reinterpret_cast<const IMAGE_DOS_HEADER*>(physx_image)->e_lfanew);
    const std::span sections(IMAGE_FIRST_SECTION(physx_headers), physx_headers->FileHeader.NumberOfSections);
    const auto text = std::ranges::find_if(sections, [](const IMAGE_SECTION_HEADER& section) {
      return std::memcmp(section.Name, ".text\0\0", sizeof(section.Name)) == 0;
    });
    std::string_view search_name;
    try {
      std::vector<std::uint8_t*> matches;
      if (text != sections.end()) {
        matches = FindPhysxGetNewId({physx_image + text->VirtualAddress, text->Misc.VirtualSize});
      }
      if (matches.size() == 1u) {
        // A PhysX thread can still be in the hook after its removal, so the add-on stays loaded until the game exits.
        if (!renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&OnPhysxGetNewId))) {
          throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "cannot keep the add-on loaded");
        }
        const IdSearch search = SupportedIdSearches().front();
        find_lowest_physx_id = search.find_lowest;
        physx_get_new_id_trampoline = reinterpret_cast<PhysxGetNewIdFunction>(matches.front());
        renodx::utils::detour::Install(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&physx_get_new_id_trampoline), &OnPhysxGetNewId)});
        hooked_physx_module = physx_module;
        search_name = search.name;
      } else {
        reshade::log::message(reshade::log::level::warning,
                              std::format("batmanac engine cpu: PhysXCore.dll holds {} known ID searches instead of one; PhysX keeps its own", matches.size()).c_str());
      }
    } catch (const std::exception& error) {
      physx_get_new_id_trampoline = nullptr;
      reshade::log::message(reshade::log::level::warning, std::format("batmanac engine cpu: cannot hook the ID search in PhysXCore.dll ({}); PhysX keeps its own", error.what()).c_str());
    }
    if (!search_name.empty()) {
      reshade::log::message(reshade::log::level::info, std::format("batmanac engine cpu: {} ID search for PhysXCore.dll", search_name).c_str());
    }
  }
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (hooked_device.load() != device) return;
  UnhookTexturePoolSize();
  if (fmod_import_slot != nullptr) {
    if (RestorePointerSlot(fmod_import_slot, reinterpret_cast<void*>(&FmodFastPath), crt_fmod, "fmod import")) {
      fmod_import_slot = nullptr;
    }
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
  if (event_trigger_slot != nullptr
      && RestorePointerSlot(event_trigger_slot, reinterpret_cast<void*>(&OnEventTrigger), reinterpret_cast<void*>(engine_event_trigger), "event trigger")) {
    event_trigger_slot = nullptr;
  }
  // While the trigger hook remains, it needs the wait hook to announce each sleep.
  if (event_wait_slot != nullptr && event_trigger_slot == nullptr) {
    if (RestorePointerSlot(event_wait_slot, reinterpret_cast<void*>(&OnEventWait), reinterpret_cast<void*>(engine_event_wait), "event wait")) {
      event_wait_slot = nullptr;
    }
    render_thread_sleeping.store(false);
    WakeRenderThread();
  }
  if (texture_lock_trampoline != nullptr) {
    try {
      renodx::utils::detour::Uninstall(std::array{
          renodx::utils::detour::Function(reinterpret_cast<void**>(&texture_lock_trampoline), &OnTextureLock),
          renodx::utils::detour::Function(reinterpret_cast<void**>(&texture_unlock_trampoline), &OnTextureUnlock),
      });
      texture_lock_trampoline = nullptr;
      texture_unlock_trampoline = nullptr;
      locked_mips.clear();
      upload_pool.Clear();
    } catch (const std::exception& error) {
      // The exe may still jump to the detours, so prevent the add-on from being unloaded.
      const bool pinned = renodx::utils::platform::PinModule(reinterpret_cast<const void*>(&OnTextureLock));
      reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: cannot unhook the texture lock ({}){}", error.what(),
                                                                    (pinned ? "; the add-on stays loaded" : "; the add-on could not be pinned")).c_str());
    }
  }
  if (gc_walk_slot != nullptr
      && RestorePointerSlot(gc_walk_slot, reinterpret_cast<void*>(&OnGcWalk), reinterpret_cast<void*>(engine_gc_walk), "garbage collection walk")) {
    gc_walk_slot = nullptr;
    gc_walker.reset();
  }
  if (physx_get_new_id_trampoline != nullptr) {
    if (GetModuleHandleW(L"PhysXCore.dll") == hooked_physx_module) {
      try {
        renodx::utils::detour::Uninstall(std::array{renodx::utils::detour::Function(reinterpret_cast<void**>(&physx_get_new_id_trampoline), &OnPhysxGetNewId)});
        physx_get_new_id_trampoline = nullptr;
      } catch (const std::exception& error) {
        // PhysX still jumps to the hook. It keeps working, because the add-on stays loaded.
        reshade::log::message(reshade::log::level::error, std::format("batmanac engine cpu: cannot unhook the ID search in PhysXCore.dll ({})", error.what()).c_str());
      }
    } else {
      // The game unloaded the hooked DLL.
      physx_get_new_id_trampoline = nullptr;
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
