/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>
#include <winternl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <include/reshade.hpp>

#include "../upscaling/host_protocol.h"
#include "./bridge_protocol.h"

// Replaces the CUDA runtime behind PhysXCore.dll's cudart32_*.dll imports. PhysXCore registers its PTX modules,
// kernels, texture references and constant variables while it loads. The bridge records these on their way to CUDA and
// passes them to the 64-bit host.
// Until the host is ready, every call goes to CUDA, and the bridge only records device ranges and texture binds. The
// next cudaThreadSynchronize then copies PhysX's device memory to the host's mirror ("cutover").
// From then on, device work is recorded into shared memory and the host runs it in call order. It is submitted at
// cudaEventRecord. cudaEventQuery, cudaEventSynchronize, cudaThreadSynchronize and synchronous copies wait for it.
// Allocation, events, host memory and registrations stay with CUDA.
namespace batmanac::physx_bridge {

namespace internal {

using CudaError = int;
inline constexpr CudaError CUDA_SUCCESS = 0;
inline constexpr CudaError CUDA_ERROR_NOT_READY = 34;

// The CUDA runtime's dim3 (passed by value) and cudaChannelFormatDesc (passed by pointer).
struct Dim3 {
  std::uint32_t x;
  std::uint32_t y;
  std::uint32_t z;
};
struct ChannelFormatDesc {
  int x;
  int y;
  int z;
  int w;
  int kind;
};

enum class CopyKind : int {
  HOST_TO_DEVICE = 1,
  DEVICE_TO_HOST = 2,
  DEVICE_TO_DEVICE = 3,
};

using ConfigureCallFunction = CudaError(__stdcall*)(Dim3, Dim3, std::size_t, void*);
using SetupArgumentFunction = CudaError(__stdcall*)(const void*, std::size_t, std::size_t);
using LaunchFunction = CudaError(__stdcall*)(const void*);
using MemcpyFunction = CudaError(__stdcall*)(void*, const void*, std::size_t, int);
using MemcpyAsyncFunction = CudaError(__stdcall*)(void*, const void*, std::size_t, int, void*);
using MemcpyToSymbolAsyncFunction = CudaError(__stdcall*)(const void*, const void*, std::size_t, std::size_t, int, void*);
using MemsetFunction = CudaError(__stdcall*)(void*, int, std::size_t);
using ThreadSynchronizeFunction = CudaError(__stdcall*)();
using EventFunction = CudaError(__stdcall*)(void*);
using EventRecordFunction = CudaError(__stdcall*)(void*, void*);
using BindTextureFunction = CudaError(__stdcall*)(std::size_t*, const void*, const void*, const ChannelFormatDesc*, std::size_t);
using UnbindTextureFunction = CudaError(__stdcall*)(const void*);
using MallocFunction = CudaError(__stdcall*)(void**, std::size_t);
using FreeFunction = CudaError(__stdcall*)(void*);
using GetLastErrorFunction = CudaError(__stdcall*)();
using GetSymbolAddressFunction = CudaError(__stdcall*)(void**, const void*);
using GetSymbolSizeFunction = CudaError(__stdcall*)(std::size_t*, const void*);
using GetDeviceFunction = CudaError(__stdcall*)(int*);
// Driver API: CUresult cuDeviceGet(CUdevice*, int), cuDeviceGetLuid(char*, unsigned int*, CUdevice),
// cuMemGetAddressRange_v2(CUdeviceptr*, size_t*, CUdeviceptr). CUdeviceptr is 32-bit in this process.
using DeviceGetFunction = int(__stdcall*)(int*, int);
using DeviceGetLuidFunction = int(__stdcall*)(char*, unsigned int*, int);
using MemGetAddressRangeFunction = int(__stdcall*)(std::uint32_t*, std::size_t*, std::uint32_t);
// Registration calls made by nvcc's start-up code:
// - __cudaRegisterFatBinary(wrapper), which returns the module's handle.
// - __cudaRegisterFunction(handle, host stub, device function, device name, thread limit, tid, bid, block, grid, warp
//   size)
// - __cudaRegisterVar(handle, host variable, device address, device name, extern, size, constant, global)
// - __cudaRegisterTexture(handle, host texture reference, device address, device name, dimensions, normalized, extern)
using RegisterFatBinaryFunction = void**(__stdcall*)(const void*);
using RegisterFunctionFunction = void(__stdcall*)(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*);
using RegisterVarFunction = void(__stdcall*)(void**, char*, char*, const char*, int, int, int, int);
using RegisterTextureFunction = void(__stdcall*)(void**, const void*, const void**, const char*, int, int, int);

// nvcc's __fatBinC_Wrapper_t, passed to __cudaRegisterFatBinary, and the header of the fatbin container it points at.
struct FatbinWrapper {
  int magic;
  int version;
  const std::byte* data;
  const void* filename_or_fatbins;
};
inline constexpr int FATBIN_WRAPPER_MAGIC = 0x466243B1;
struct FatbinContainerHeader {
  std::uint32_t magic;
  std::uint16_t version;
  std::uint16_t header_size;
  std::uint64_t fat_size;
};
inline constexpr std::uint32_t FATBIN_CONTAINER_MAGIC = 0xBA55ED50u;

// A kernel, texture reference or variable that PhysXCore registered: its host-side address, module and device name.
struct Symbol {
  const void* host;
  std::uint32_t module;
  std::string name;
};

enum class Phase : std::uint8_t {
  // CUDA runs everything. The host has not been started.
  WAITING,
  // CUDA runs everything. The host is starting.
  STARTING,
  // The snapshot is being recorded. CUDA's memory is still current.
  CUTTING_OVER,
  // The host runs all device work.
  CUT_OVER,
  // The bridge stays off. CUDA runs everything.
  DECLINED,
};

struct PendingDownload {
  void* host_destination;
  std::uint32_t arena_offset;
  std::uint32_t bytes;
  std::uint32_t batch;
};

// cudaConfigureCall's configuration and cudaSetupArgument's bytes, consumed by the next cudaLaunch on the thread.
struct PendingLaunch {
  Dim3 grid;
  Dim3 block;
  std::uint32_t shared_bytes;
  std::uint32_t parameter_bytes;
  bool parameters_overflow;
  std::array<std::byte, MAX_PARAMETER_BYTES> parameters;
};

struct BridgeState {
  std::shared_mutex mutex;
  Phase phase = Phase::WAITING;
  HMODULE physx_core = nullptr;
  HANDLE mapping = nullptr;
  HANDLE kick_event = nullptr;
  HANDLE done_event = nullptr;
  HANDLE host_process = nullptr;
  std::uint64_t host_started_tick = 0u;
  std::byte* shared = nullptr;
  SharedHeader* header = nullptr;
  // PhysXCore's registrations: module fatbin containers by number, the module number of each handle that CUDA returned,
  // and kernels, textures and variables by number and by host address. If the bridge cannot read a registration, it
  // stores the reason and stays off.
  std::vector<std::span<const std::byte>> modules;
  std::unordered_map<void**, std::uint32_t> module_by_handle;
  std::vector<Symbol> kernels;
  std::vector<Symbol> textures;
  std::vector<Symbol> variables;
  std::unordered_map<const void*, std::uint32_t> kernel_by_host;
  std::unordered_map<const void*, std::uint32_t> texture_by_host;
  std::unordered_map<const void*, std::uint32_t> variable_by_host;
  std::string unreadable_registration;
  // Device allocations by base address. They come from cudaMalloc, or from a range that the driver reported for an
  // address PhysX used.
  std::map<std::uint32_t, std::uint32_t> ranges;
  std::unordered_set<std::uint32_t> not_device;
  std::vector<std::uint32_t> variable_addresses;
  std::vector<std::uint32_t> variable_sizes;
  std::vector<TextureSlot> texture_slots;
  // The mirrored range, empty before the cutover.
  std::uint32_t span_begin = 0u;
  std::uint32_t span_end = 0u;
  // Recording state: the next free command and arena bytes, and the start of the batch being recorded.
  std::uint32_t command_count = 0u;
  std::uint32_t upload_used = 0u;
  std::uint32_t download_used = 0u;
  std::uint32_t batch_first_command = 0u;
  std::uint32_t batch_upload_begin = 0u;
  std::uint32_t batch_download_begin = 0u;
  // The last batch submitted. The batch being recorded is kicked + 1.
  std::uint32_t kicked = 0u;
  std::vector<PendingDownload> downloads;
  // The batch that each recorded event waits for.
  std::unordered_map<const void*, std::uint32_t> event_batches;
};

inline constexpr std::size_t NOT_DEVICE_CACHE_LIMIT = 1u << 20u;
inline constexpr std::uint32_t SPAN_ALIGNMENT = 64u << 10u;
inline constexpr DWORD HOST_WAIT_MILLISECONDS = 10000u;
inline constexpr std::uint64_t HOST_READY_MILLISECONDS = 30000u;

static BridgeState bridge;
static thread_local PendingLaunch pending_launch = {};

static ConfigureCallFunction real_configure_call = nullptr;
static SetupArgumentFunction real_setup_argument = nullptr;
static LaunchFunction real_launch = nullptr;
static MemcpyFunction real_memcpy = nullptr;
static MemcpyAsyncFunction real_memcpy_async = nullptr;
static MemcpyToSymbolAsyncFunction real_memcpy_to_symbol_async = nullptr;
static MemsetFunction real_memset = nullptr;
static ThreadSynchronizeFunction real_thread_synchronize = nullptr;
static EventFunction real_event_synchronize = nullptr;
static EventFunction real_event_query = nullptr;
static EventRecordFunction real_event_record = nullptr;
static BindTextureFunction real_bind_texture = nullptr;
static UnbindTextureFunction real_unbind_texture = nullptr;
static MallocFunction real_malloc = nullptr;
static FreeFunction real_free = nullptr;
static GetLastErrorFunction real_get_last_error = nullptr;
static GetSymbolAddressFunction get_symbol_address = nullptr;
static GetSymbolSizeFunction get_symbol_size = nullptr;
static MemGetAddressRangeFunction mem_get_address_range = nullptr;
static RegisterFatBinaryFunction real_register_fat_binary = nullptr;
static RegisterFunctionFunction real_register_function = nullptr;
static RegisterVarFunction real_register_var = nullptr;
static RegisterTextureFunction real_register_texture = nullptr;
// Number of PhysXCore IAT slots that the bridge replaced.
static std::atomic<int> imports_hooked = 0;
// Number of cudart imports that the bridge hooks (IMPORT_HOOKS). The bridge starts only when PhysXCore.dll has every
// one of them.
inline constexpr std::size_t IMPORT_HOOK_COUNT = 20u;

static void Log(reshade::log::level level, std::string_view text) {
  reshade::log::message(level, std::format("batmanac PhysX bridge: {}", text).c_str());
}

static std::uint32_t DeviceAddress(const void* pointer) { return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer)); }

static std::uint32_t ImageOffset(const void* address) { return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(address) - reinterpret_cast<std::uintptr_t>(bridge.physx_core)); }

// Turns the bridge off before the cutover. CUDA keeps running everything, and the host is terminated.
static void Decline(std::string_view reason) {
  Log(reshade::log::level::warning, std::format("{}; PhysX stays on CUDA", reason));
  bridge.phase = Phase::DECLINED;
  if (bridge.host_process != nullptr) {
    TerminateProcess(bridge.host_process, 1u);
    CloseHandle(bridge.host_process);
  }
  if (bridge.shared != nullptr) {
    UnmapViewOfFile(bridge.shared);
  }
  for (HANDLE handle : {bridge.mapping, bridge.kick_event, bridge.done_event}) {
    if (handle != nullptr) {
      CloseHandle(handle);
    }
  }
  bridge.host_process = nullptr;
  bridge.shared = nullptr;
  bridge.header = nullptr;
  bridge.mapping = nullptr;
  bridge.kick_event = nullptr;
  bridge.done_event = nullptr;
}

// Handles a failure once the host owns PhysX's memory. CUDA's copy is stale and PhysXCore cannot continue, so log the
// reason and end the game. During the cutover CUDA's memory is still current, so abandon the cutover instead.
[[noreturn]] static void Fail(std::string_view reason) {
  if (bridge.phase == Phase::CUTTING_OVER) throw std::runtime_error(std::string(reason));
  Log(reshade::log::level::error, std::format("{}; the game ends (PhysX's device memory lives in the host)", reason));
  TerminateProcess(GetCurrentProcess(), 1u);
  std::abort();
}

static std::uint32_t CompletedBatches() { return std::atomic_ref<std::uint32_t>(bridge.header->completed_batches).load(std::memory_order_acquire); }

// Returns whether batch `target` has completed. Batch numbers wrap.
static bool BatchCompleted(std::uint32_t target) { return static_cast<std::int32_t>(CompletedBatches() - target) >= 0; }

static void ApplyDownloads() {
  // Read the completed count once. A batch that completes during the pass waits for the next one, so its downloads keep
  // their order.
  const std::uint32_t completed = CompletedBatches();
  std::erase_if(bridge.downloads, [&](const PendingDownload& download) {
    if (static_cast<std::int32_t>(completed - download.batch) < 0) return false;
    std::memcpy(download.host_destination, bridge.shared + DOWNLOAD_ARENA_OFFSET + download.arena_offset, download.bytes);
    return true;
  });
}

static void WaitForBatch(std::uint32_t target) {
  while (!BatchCompleted(target)) {
    if (std::atomic_ref<HostState>(bridge.header->host_state).load(std::memory_order_acquire) == HostState::FAILED) {
      Fail(std::format("the host failed: {}", std::string_view(bridge.header->host_status, strnlen(bridge.header->host_status, sizeof(bridge.header->host_status)))));
    }
    const std::array<HANDLE, 2> handles = {bridge.done_event, bridge.host_process};
    switch (WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), FALSE, HOST_WAIT_MILLISECONDS)) {
      case WAIT_OBJECT_0:
        break;
      case WAIT_OBJECT_0 + 1u:
        Fail("the host exited");
      case WAIT_TIMEOUT:
        Fail(std::format("the host did not finish batch {} within {} ms", target, HOST_WAIT_MILLISECONDS));
      default:
        Fail(std::format("waiting for the host failed (error {})", GetLastError()));
    }
  }
}

// Submits the batch being recorded to the host, if it contains any command.
static void Kick() {
  if (bridge.command_count == bridge.batch_first_command) return;
  // Batch n's ranges stay in ring slot n % BATCH_RING_SIZE until it has completed.
  if (bridge.kicked - CompletedBatches() >= BATCH_RING_SIZE - 1u) {
    WaitForBatch(bridge.kicked - (BATCH_RING_SIZE - 2u));
  }
  const std::uint32_t number = bridge.kicked + 1u;
  bridge.header->batches[number % BATCH_RING_SIZE] = {
      .first_command = bridge.batch_first_command,
      .command_count = bridge.command_count - bridge.batch_first_command,
      .upload_begin = bridge.batch_upload_begin,
      .upload_end = bridge.upload_used,
      .download_begin = bridge.batch_download_begin,
      .download_end = bridge.download_used,
  };
  bridge.kicked = number;
  std::atomic_ref<std::uint32_t>(bridge.header->kicked_batches).store(number, std::memory_order_release);
  SetEvent(bridge.kick_event);
  bridge.batch_first_command = bridge.command_count;
  bridge.batch_upload_begin = bridge.upload_used;
  bridge.batch_download_begin = bridge.download_used;
}

// Runs everything recorded, copies its downloads to PhysX's memory and resets the arenas.
static void KickAndWait() {
  Kick();
  WaitForBatch(bridge.kicked);
  ApplyDownloads();
  bridge.command_count = 0u;
  bridge.upload_used = 0u;
  bridge.download_used = 0u;
  bridge.batch_first_command = 0u;
  bridge.batch_upload_begin = 0u;
  bridge.batch_download_begin = 0u;
}

static Command* NextCommand(CommandType type) {
  if (bridge.command_count == COMMAND_CAPACITY) {
    KickAndWait();
  }
  auto* command = reinterpret_cast<Command*>(bridge.shared + COMMANDS_OFFSET) + bridge.command_count++;
  *command = {.type = type};
  return command;
}

// Reserves `bytes` of arena space (at most the arena's size) for the command recorded next. If the arena or the command
// array is full, first runs everything recorded, so that the command and its bytes are in the same batch.
static std::uint32_t ReserveUpload(std::uint32_t bytes) {
  if (bytes > UPLOAD_ARENA_BYTES - bridge.upload_used || bridge.command_count == COMMAND_CAPACITY) {
    KickAndWait();
  }
  const std::uint32_t offset = bridge.upload_used;
  bridge.upload_used += (bytes + 15u) & ~15u;
  return offset;
}

static void RecordTextureSlot(std::uint32_t texture) {
  const std::uint32_t offset = ReserveUpload(sizeof(TextureSlot));
  std::memcpy(bridge.shared + UPLOAD_ARENA_OFFSET + offset, &bridge.texture_slots[texture], sizeof(TextureSlot));
  Command* command = NextCommand(CommandType::TEXTURE_SLOT);
  command->registration = texture;
  command->arena_offset = offset;
}

// Grows the mirrored range to contain [begin, end). The new span starts a new batch.
static void CoverRange(std::uint32_t begin, std::uint64_t end) {
  if (bridge.span_begin < bridge.span_end && begin >= bridge.span_begin && end <= bridge.span_end) return;
  std::uint64_t new_begin = begin;
  std::uint64_t new_end = end;
  if (bridge.span_begin < bridge.span_end) {
    new_begin = (std::min)(new_begin, std::uint64_t{bridge.span_begin});
    new_end = (std::max)(new_end, std::uint64_t{bridge.span_end});
  }
  new_begin &= ~std::uint64_t{SPAN_ALIGNMENT - 1u};
  new_end = (std::min<std::uint64_t>)((new_end + SPAN_ALIGNMENT - 1u) & ~std::uint64_t{SPAN_ALIGNMENT - 1u}, 0xFFFF0000u);
  if (new_end - new_begin > MAX_SPAN_BYTES) {
    Fail(std::format("device memory 0x{:08X}-0x{:08X} spans more than {} MiB", new_begin, new_end, MAX_SPAN_BYTES >> 20u));
  }
  Kick();
  Command* command = NextCommand(CommandType::SET_SPAN);
  command->device_address = static_cast<std::uint32_t>(new_begin);
  command->other_device_address = static_cast<std::uint32_t>(new_end);
  bridge.span_begin = static_cast<std::uint32_t>(new_begin);
  bridge.span_end = static_cast<std::uint32_t>(new_end);
}

// Copies [begin, begin + bytes) from CUDA's memory into the mirror. CUDA has run nothing since the cutover, so it still
// holds the range's current bytes.
static void SnapshotRange(std::uint32_t begin, std::uint32_t bytes) {
  for (std::uint32_t done = 0u; done < bytes;) {
    const std::uint32_t chunk = (std::min)(bytes - done, UPLOAD_ARENA_BYTES);
    const std::uint32_t offset = ReserveUpload(chunk);
    const CudaError error = real_memcpy(bridge.shared + UPLOAD_ARENA_OFFSET + offset, reinterpret_cast<const void*>(std::uintptr_t{begin + done}), chunk, static_cast<int>(CopyKind::DEVICE_TO_HOST));
    if (error != CUDA_SUCCESS) {
      real_get_last_error();
      Fail(std::format("cannot read device range 0x{:08X} ({} bytes) from CUDA (error {})", begin + done, chunk, error));
    }
    Command* command = NextCommand(CommandType::UPLOAD);
    command->device_address = begin + done;
    command->arena_offset = offset;
    command->bytes = chunk;
    done += chunk;
  }
}

// Makes sure the allocation that contains `address` is known. One found after the cutover is added to the mirror with
// its bytes.
static void NoteDeviceAddress(std::uint32_t address) {
  if (address == 0u || mem_get_address_range == nullptr) return;
  if (auto range = bridge.ranges.upper_bound(address); range != bridge.ranges.begin()) {
    --range;
    if (address - range->first < range->second) return;
  }
  for (std::size_t variable = 0u; variable < bridge.variable_addresses.size(); ++variable) {
    if (address - bridge.variable_addresses[variable] < bridge.variable_sizes[variable]) return;
  }
  if (bridge.not_device.contains(address)) return;
  std::uint32_t base = 0u;
  std::size_t size = 0u;
  if (mem_get_address_range(&base, &size, address) != 0 || size == 0u) {
    if (bridge.not_device.size() < NOT_DEVICE_CACHE_LIMIT) {
      bridge.not_device.insert(address);
    }
    return;
  }
  bridge.ranges[base] = static_cast<std::uint32_t>(size);
  Log(reshade::log::level::info, std::format("device range 0x{:08X} ({} bytes) found", base, size));
  if (bridge.phase == Phase::CUT_OVER) {
    CoverRange(base, std::uint64_t{base} + size);
    SnapshotRange(base, static_cast<std::uint32_t>(size));
  }
}

// Reads the registered variables' device addresses and sizes from CUDA. Returns false after a CUDA error, which is
// cleared.
[[nodiscard]] static bool QueryVariables(std::vector<std::uint32_t>* addresses, std::vector<std::uint32_t>* sizes) {
  addresses->resize(bridge.variables.size());
  sizes->resize(bridge.variables.size());
  for (std::size_t variable = 0u; variable < bridge.variables.size(); ++variable) {
    void* device_address = nullptr;
    std::size_t size = 0u;
    if (get_symbol_address(&device_address, bridge.variables[variable].host) != CUDA_SUCCESS || get_symbol_size(&size, bridge.variables[variable].host) != CUDA_SUCCESS) {
      real_get_last_error();
      return false;
    }
    (*addresses)[variable] = DeviceAddress(device_address);
    (*sizes)[variable] = static_cast<std::uint32_t>(size);
  }
  return true;
}

// Builds a slot from a texture bind's format, address and size. Returns false for a channel format that the lifted PTX
// cannot read (it supports 32-bit x1 or x4).
[[nodiscard]] static bool MakeTextureSlot(const ChannelFormatDesc& desc, std::uint32_t address, std::size_t bytes, TextureSlot* slot) {
  // Binding no memory leaves an empty slot. Every fetch is then out of range and reads zeros.
  if (address == 0u || bytes == 0u) {
    *slot = {};
    return true;
  }
  const bool one = desc.x == 32 && desc.y == 0 && desc.z == 0 && desc.w == 0;
  const bool four = desc.x == 32 && desc.y == 32 && desc.z == 32 && desc.w == 32;
  if (!one && !four) return false;
  const std::uint32_t channels = (four ? 4u : 1u);
  *slot = {.device_address = address, .count = static_cast<std::uint32_t>(bytes / (channels * 4u)), .channels = channels, .reserved = 0u};
  return true;
}

// Runs a hook's work under the bridge's lock. An exception (out of memory, or a failed cutover) turns the bridge off
// while CUDA still holds PhysX's memory. After the cutover it ends the game.
template <typename Work>
static CudaError RunHook(Work&& work) noexcept {
  const std::unique_lock lock(bridge.mutex);
  try {
    return work();
  } catch (const std::exception& exception) {
    if (bridge.phase == Phase::CUT_OVER) {
      Fail(exception.what());
    }
    Decline(exception.what());
    return CUDA_SUCCESS;
  }
}

static bool CutOver() { return bridge.phase == Phase::CUT_OVER; }


static CudaError __stdcall OnConfigureCall(Dim3 grid, Dim3 block, std::size_t shared_bytes, void* stream) {
  pending_launch.grid = grid;
  pending_launch.block = block;
  pending_launch.shared_bytes = static_cast<std::uint32_t>(shared_bytes);
  pending_launch.parameter_bytes = 0u;
  pending_launch.parameters_overflow = false;
  return RunHook([&] {
    if (CutOver()) return CUDA_SUCCESS;
    return real_configure_call(grid, block, shared_bytes, stream);
  });
}

static CudaError __stdcall OnSetupArgument(const void* argument, std::size_t size, std::size_t offset) {
  if (offset + size <= MAX_PARAMETER_BYTES) {
    std::memcpy(pending_launch.parameters.data() + offset, argument, size);
    pending_launch.parameter_bytes = (std::max)(pending_launch.parameter_bytes, static_cast<std::uint32_t>(offset + size));
  } else {
    pending_launch.parameters_overflow = true;
  }
  return RunHook([&] {
    if (CutOver()) return CUDA_SUCCESS;
    return real_setup_argument(argument, size, offset);
  });
}

static CudaError __stdcall OnLaunch(const void* function) {
  return RunHook([&] {
    const PendingLaunch& launch = pending_launch;
    for (std::uint32_t word = 0u; word + 4u <= launch.parameter_bytes; word += 4u) {
      std::uint32_t value = 0u;
      std::memcpy(&value, launch.parameters.data() + word, sizeof(value));
      NoteDeviceAddress(value);
    }
    if (!CutOver()) return real_launch(function);
    const auto kernel = bridge.kernel_by_host.find(function);
    if (kernel == bridge.kernel_by_host.end()) {
      Fail(std::format("launch of an unregistered kernel at PhysXCore+0x{:X}", ImageOffset(function)));
    }
    if (launch.parameters_overflow) {
      Fail(std::format("{}: parameters past {} bytes", bridge.kernels[kernel->second].name, MAX_PARAMETER_BYTES));
    }
    const std::uint32_t offset = ReserveUpload(launch.parameter_bytes);
    std::memcpy(bridge.shared + UPLOAD_ARENA_OFFSET + offset, launch.parameters.data(), launch.parameter_bytes);
    Command* command = NextCommand(CommandType::LAUNCH);
    command->registration = kernel->second;
    command->arena_offset = offset;
    command->bytes = launch.parameter_bytes;
    command->grid[0] = launch.grid.x;
    command->grid[1] = launch.grid.y;
    command->grid[2] = launch.grid.z;
    command->block[0] = launch.block.x;
    command->block[1] = launch.block.y;
    command->block[2] = launch.block.z;
    command->shared_bytes = launch.shared_bytes;
    return CUDA_SUCCESS;
  });
}

// Records a copy of any kind in call order. Device-to-host data reaches `destination` once its batch has completed.
static void RecordCopy(void* destination, const void* source, std::size_t bytes, int kind) {
  if (bytes == 0u) return;
  switch (static_cast<CopyKind>(kind)) {
    case CopyKind::HOST_TO_DEVICE:
      NoteDeviceAddress(DeviceAddress(destination));
      for (std::size_t done = 0u; done < bytes;) {
        const auto chunk = static_cast<std::uint32_t>((std::min<std::size_t>)(bytes - done, UPLOAD_ARENA_BYTES));
        const std::uint32_t offset = ReserveUpload(chunk);
        std::memcpy(bridge.shared + UPLOAD_ARENA_OFFSET + offset, static_cast<const std::byte*>(source) + done, chunk);
        Command* command = NextCommand(CommandType::UPLOAD);
        command->device_address = DeviceAddress(destination) + static_cast<std::uint32_t>(done);
        command->arena_offset = offset;
        command->bytes = chunk;
        done += chunk;
      }
      return;
    case CopyKind::DEVICE_TO_HOST:
      NoteDeviceAddress(DeviceAddress(source));
      for (std::size_t done = 0u; done < bytes;) {
        const auto chunk = static_cast<std::uint32_t>((std::min<std::size_t>)(bytes - done, DOWNLOAD_ARENA_BYTES));
        // Make room for the command first, so that it and its arena space are in the same batch.
        if (chunk > DOWNLOAD_ARENA_BYTES - bridge.download_used || bridge.command_count == COMMAND_CAPACITY) {
          KickAndWait();
        }
        const std::uint32_t offset = bridge.download_used;
        bridge.download_used += (chunk + 15u) & ~15u;
        Command* command = NextCommand(CommandType::DOWNLOAD);
        command->other_device_address = DeviceAddress(source) + static_cast<std::uint32_t>(done);
        command->arena_offset = offset;
        command->bytes = chunk;
        bridge.downloads.push_back({.host_destination = static_cast<std::byte*>(destination) + done, .arena_offset = offset, .bytes = chunk, .batch = bridge.kicked + 1u});
        done += chunk;
      }
      return;
    case CopyKind::DEVICE_TO_DEVICE: {
      NoteDeviceAddress(DeviceAddress(destination));
      NoteDeviceAddress(DeviceAddress(source));
      Command* command = NextCommand(CommandType::COPY);
      command->device_address = DeviceAddress(destination);
      command->other_device_address = DeviceAddress(source);
      command->bytes = static_cast<std::uint32_t>(bytes);
      return;
    }
  }
  Fail(std::format("copy kind {} is not supported", kind));
}

static CudaError __stdcall OnMemcpy(void* destination, const void* source, std::size_t bytes, int kind) {
  return RunHook([&] {
    if (!CutOver()) {
      return real_memcpy(destination, source, bytes, kind);
    }
    // A synchronous copy waits for all earlier work. Its device-to-host data is available when it returns.
    RecordCopy(destination, source, bytes, kind);
    KickAndWait();
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnMemcpyAsync(void* destination, const void* source, std::size_t bytes, int kind, void* stream) {
  return RunHook([&] {
    if (!CutOver()) {
      if (kind != static_cast<int>(CopyKind::DEVICE_TO_HOST)) {
        NoteDeviceAddress(DeviceAddress(destination));
      }
      if (kind != static_cast<int>(CopyKind::HOST_TO_DEVICE)) {
        NoteDeviceAddress(DeviceAddress(source));
      }
      return real_memcpy_async(destination, source, bytes, kind, stream);
    }
    RecordCopy(destination, source, bytes, kind);
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnMemcpyToSymbolAsync(const void* symbol, const void* source, std::size_t bytes, std::size_t offset, int kind, void* stream) {
  return RunHook([&] {
    if (!CutOver()) {
      return real_memcpy_to_symbol_async(symbol, source, bytes, offset, kind, stream);
    }
    if (bytes == 0u) return CUDA_SUCCESS;
    const auto variable = bridge.variable_by_host.find(symbol);
    if (variable == bridge.variable_by_host.end()) {
      Fail(std::format("copy to an unregistered symbol at PhysXCore+0x{:X}", ImageOffset(symbol)));
    }
    if (kind != static_cast<int>(CopyKind::HOST_TO_DEVICE) && kind != static_cast<int>(CopyKind::DEVICE_TO_DEVICE)) {
      Fail(std::format("symbol copy kind {} is not supported", kind));
    }
    RecordCopy(reinterpret_cast<void*>(std::uintptr_t{bridge.variable_addresses[variable->second]} + offset), source, bytes, kind);
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnMemset(void* destination, int value, std::size_t bytes) {
  return RunHook([&] {
    NoteDeviceAddress(DeviceAddress(destination));
    if (!CutOver()) {
      return real_memset(destination, value, bytes);
    }
    if (bytes == 0u) return CUDA_SUCCESS;
    Command* command = NextCommand(CommandType::FILL);
    command->device_address = DeviceAddress(destination);
    command->value = static_cast<std::uint32_t>(value) & 0xFFu;
    command->bytes = static_cast<std::uint32_t>(bytes);
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnThreadSynchronize() {
  return RunHook([&] {
    if (CutOver()) {
      KickAndWait();
      return CUDA_SUCCESS;
    }
    const CudaError result = real_thread_synchronize();
    if (result != CUDA_SUCCESS) return result;
    if (bridge.phase == Phase::WAITING) {
      // Starts the host on PhysX's thread, with no CUDA error pending. Writes PhysXCore's registrations with the
      // variables' addresses, and the CUDA device's adapter, into the shared memory.
      if (!bridge.unreadable_registration.empty()) {
        Decline(bridge.unreadable_registration);
        return result;
      }
      if (imports_hooked.load() != static_cast<int>(IMPORT_HOOK_COUNT)) {
        Decline(std::format("{} of PhysXCore.dll's {} cudart imports the bridge needs were hooked", imports_hooked.load(), IMPORT_HOOK_COUNT));
        return result;
      }
      if (bridge.kernels.empty()) {
        Decline(std::format("PhysXCore.dll registered no CUDA kernels through the bridge ({} cudart imports hooked)", imports_hooked.load()));
        return result;
      }
      // Find the CUDA runtime that PhysXCore imports: the module of an import that the bridge replaced.
      HMODULE cudart = nullptr;
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(real_thread_synchronize), &cudart) == FALSE) {
        Decline(std::format("the CUDA runtime behind PhysXCore's imports is not found (error {})", GetLastError()));
        return result;
      }
      HMODULE nvcuda = GetModuleHandleW(L"nvcuda.dll");
      auto* get_device = (cudart != nullptr ? reinterpret_cast<GetDeviceFunction>(GetProcAddress(cudart, "cudaGetDevice")) : nullptr);
      get_symbol_address = (cudart != nullptr ? reinterpret_cast<GetSymbolAddressFunction>(GetProcAddress(cudart, "cudaGetSymbolAddress")) : nullptr);
      get_symbol_size = (cudart != nullptr ? reinterpret_cast<GetSymbolSizeFunction>(GetProcAddress(cudart, "cudaGetSymbolSize")) : nullptr);
      auto* device_get = (nvcuda != nullptr ? reinterpret_cast<DeviceGetFunction>(GetProcAddress(nvcuda, "cuDeviceGet")) : nullptr);
      auto* device_get_luid = (nvcuda != nullptr ? reinterpret_cast<DeviceGetLuidFunction>(GetProcAddress(nvcuda, "cuDeviceGetLuid")) : nullptr);
      mem_get_address_range = (nvcuda != nullptr ? reinterpret_cast<MemGetAddressRangeFunction>(GetProcAddress(nvcuda, "cuMemGetAddressRange_v2")) : nullptr);
      if (get_device == nullptr || get_symbol_address == nullptr || get_symbol_size == nullptr || device_get == nullptr || device_get_luid == nullptr || mem_get_address_range == nullptr) {
        Decline("a CUDA runtime or driver export is missing");
        return result;
      }
      int ordinal = 0;
      int device = 0;
      std::array<char, 8> luid = {};
      unsigned int node_mask = 0u;
      if (get_device(&ordinal) != CUDA_SUCCESS) {
        real_get_last_error();
        Decline("cudaGetDevice failed");
        return result;
      }
      if (device_get(&device, ordinal) != 0 || device_get_luid(luid.data(), &node_mask, device) != 0) {
        Decline("the CUDA device's adapter LUID is not available");
        return result;
      }
      if (!QueryVariables(&bridge.variable_addresses, &bridge.variable_sizes)) {
        Decline("cannot read PhysX's constant variables from CUDA");
        return result;
      }

      const DWORD process_id = GetCurrentProcessId();
      bridge.mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, MAPPING_BYTES, std::format(L"{}{}", MAPPING_NAME, process_id).c_str());
      if (bridge.mapping == nullptr) {
        Decline(std::format("cannot create the shared memory (error {})", GetLastError()));
        return result;
      }
      bridge.shared = static_cast<std::byte*>(MapViewOfFile(bridge.mapping, FILE_MAP_ALL_ACCESS, 0u, 0u, MAPPING_BYTES));
      if (bridge.shared == nullptr) {
        Decline(std::format("cannot map the shared memory (error {})", GetLastError()));
        return result;
      }
      bridge.kick_event = CreateEventW(nullptr, FALSE, FALSE, std::format(L"{}{}", KICK_EVENT_NAME, process_id).c_str());
      bridge.done_event = (bridge.kick_event != nullptr ? CreateEventW(nullptr, FALSE, FALSE, std::format(L"{}{}", DONE_EVENT_NAME, process_id).c_str()) : nullptr);
      if (bridge.done_event == nullptr) {
        Decline(std::format("cannot create the host's events (error {})", GetLastError()));
        return result;
      }
      bridge.header = reinterpret_cast<SharedHeader*>(bridge.shared);
      *bridge.header = {.protocol_version = PROTOCOL_VERSION};
      std::memcpy(&bridge.header->adapter_luid_low, luid.data(), sizeof(bridge.header->adapter_luid_low));
      std::memcpy(&bridge.header->adapter_luid_high, luid.data() + 4u, sizeof(bridge.header->adapter_luid_high));

      std::byte* arena = bridge.shared + REGISTRATION_ARENA_OFFSET;
      auto* records = reinterpret_cast<Registration*>(arena);
      const std::size_t record_count = bridge.modules.size() + bridge.kernels.size() + bridge.textures.size() + bridge.variables.size();
      std::size_t data_end = record_count * sizeof(Registration);
      bool arena_full = (data_end > REGISTRATION_ARENA_BYTES);
      std::size_t record = 0u;
      auto add_record = [&](RegistrationKind kind, std::uint32_t module, std::span<const std::byte> data, std::uint32_t device_address, std::uint32_t size) {
        if (arena_full || data.size() > REGISTRATION_ARENA_BYTES - data_end) {
          arena_full = true;
          return;
        }
        std::memcpy(arena + data_end, data.data(), data.size());
        records[record++] = {.kind = kind, .module = module, .data_offset = static_cast<std::uint32_t>(data_end), .data_bytes = static_cast<std::uint32_t>(data.size()), .device_address = device_address, .size = size};
        data_end += data.size();
      };
      for (std::uint32_t module = 0u; module < bridge.modules.size(); ++module) {
        add_record(RegistrationKind::MODULE, module, bridge.modules[module], 0u, 0u);
      }
      for (const Symbol& kernel : bridge.kernels) {
        add_record(RegistrationKind::KERNEL, kernel.module, std::as_bytes(std::span(kernel.name)), 0u, 0u);
      }
      for (const Symbol& texture : bridge.textures) {
        add_record(RegistrationKind::TEXTURE, texture.module, std::as_bytes(std::span(texture.name)), 0u, 0u);
      }
      for (std::size_t variable = 0u; variable < bridge.variables.size(); ++variable) {
        add_record(RegistrationKind::VARIABLE, bridge.variables[variable].module, std::as_bytes(std::span(bridge.variables[variable].name)), bridge.variable_addresses[variable], bridge.variable_sizes[variable]);
      }
      if (arena_full) {
        Decline(std::format("PhysXCore's CUDA registrations do not fit the {} MiB registration arena", REGISTRATION_ARENA_BYTES >> 20u));
        return result;
      }
      bridge.header->registration_count = static_cast<std::uint32_t>(record_count);
      Log(reshade::log::level::info, std::format("{} cudart imports hooked; {} modules, {} kernels, {} texture references and {} variables registered ({} bytes)", imports_hooked.load(),
                                                 bridge.modules.size(), bridge.kernels.size(), bridge.textures.size(), bridge.variables.size(), data_end));

      HMODULE addon = nullptr;
      std::array<wchar_t, MAX_PATH> addon_path = {};
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&Decline), &addon) == FALSE
          || GetModuleFileNameW(addon, addon_path.data(), static_cast<DWORD>(addon_path.size())) - 1u >= addon_path.size() - 1u) {
        Decline(std::format("the add-on's path is not found (error {})", GetLastError()));
        return result;
      }
      const std::wstring host_path = (std::filesystem::path(addon_path.data()).parent_path() / upscaling::HOST_EXECUTABLE).wstring();
      std::wstring command_line = std::format(L"\"{}\" {} {}", host_path, process_id, HOST_MODE_ARGUMENT);
      STARTUPINFOW startup_info = {.cb = sizeof(STARTUPINFOW)};
      PROCESS_INFORMATION process_info = {};
      if (CreateProcessW(host_path.c_str(), command_line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup_info, &process_info) == FALSE) {
        Decline(std::format("cannot start {} (error {})", std::filesystem::path(host_path).filename().string(), GetLastError()));
        return result;
      }
      CloseHandle(process_info.hThread);
      bridge.host_process = process_info.hProcess;
      bridge.host_started_tick = GetTickCount64();
      bridge.phase = Phase::STARTING;
      Log(reshade::log::level::info, "host started");
      return result;
    }
    if (bridge.phase != Phase::STARTING) return result;
    // Runs after a successful cudaThreadSynchronize while the host starts. Once the host is ready, copies every known
    // device range, the variables and the texture binds to the mirror, and the host takes over.
    const HostState host_state = std::atomic_ref<HostState>(bridge.header->host_state).load(std::memory_order_acquire);
    if (host_state == HostState::FAILED || WaitForSingleObject(bridge.host_process, 0u) == WAIT_OBJECT_0) {
      Decline(std::format("the host stopped: {}", std::string_view(bridge.header->host_status, strnlen(bridge.header->host_status, sizeof(bridge.header->host_status)))));
      return result;
    }
    if (host_state != HostState::READY) {
      if (GetTickCount64() - bridge.host_started_tick > HOST_READY_MILLISECONDS) {
        Decline("the host did not become ready within 30 s");
      }
      return result;
    }
    bridge.phase = Phase::CUTTING_OVER;
    const std::uint64_t cutover_start = GetTickCount64();
    std::uint64_t begin = UINT64_MAX;
    std::uint64_t end = 0u;
    for (std::size_t variable = 0u; variable < bridge.variables.size(); ++variable) {
      begin = (std::min)(begin, std::uint64_t{bridge.variable_addresses[variable]});
      end = (std::max)(end, std::uint64_t{bridge.variable_addresses[variable]} + bridge.variable_sizes[variable]);
    }
    for (const auto& [base, size] : bridge.ranges) {
      begin = (std::min)(begin, std::uint64_t{base});
      end = (std::max)(end, std::uint64_t{base} + size);
    }
    CoverRange(static_cast<std::uint32_t>(begin), end);
    std::uint64_t snapshot_bytes = 0u;
    for (std::size_t variable = 0u; variable < bridge.variables.size(); ++variable) {
      SnapshotRange(bridge.variable_addresses[variable], bridge.variable_sizes[variable]);
      snapshot_bytes += bridge.variable_sizes[variable];
    }
    for (const auto& [base, size] : bridge.ranges) {
      SnapshotRange(base, size);
      snapshot_bytes += size;
    }
    for (std::uint32_t texture = 0u; texture < bridge.textures.size(); ++texture) {
      RecordTextureSlot(texture);
    }
    KickAndWait();
    bridge.phase = Phase::CUT_OVER;
    Log(reshade::log::level::info, std::format("cut over: mirror 0x{:08X}-0x{:08X}, {} device ranges and {} variables copied ({} bytes) in {} ms", bridge.span_begin, bridge.span_end,
                                               bridge.ranges.size(), bridge.variables.size(), snapshot_bytes, GetTickCount64() - cutover_start));
    return result;
  });
}

static CudaError __stdcall OnEventRecord(void* event, void* stream) {
  return RunHook([&] {
    if (!CutOver()) {
      return real_event_record(event, stream);
    }
    Kick();
    bridge.event_batches[event] = bridge.kicked;
    return CUDA_SUCCESS;
  });
}

// An event recorded before the cutover completed with the cutover's synchronize.
static CudaError __stdcall OnEventQuery(void* event) {
  return RunHook([&] {
    if (!CutOver()) {
      return real_event_query(event);
    }
    const auto recorded = bridge.event_batches.find(event);
    if (recorded != bridge.event_batches.end() && !BatchCompleted(recorded->second)) {
      if (std::atomic_ref<HostState>(bridge.header->host_state).load(std::memory_order_acquire) == HostState::FAILED || WaitForSingleObject(bridge.host_process, 0u) == WAIT_OBJECT_0) {
        WaitForBatch(recorded->second);
      }
      return CUDA_ERROR_NOT_READY;
    }
    ApplyDownloads();
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnEventSynchronize(void* event) {
  return RunHook([&] {
    if (!CutOver()) {
      return real_event_synchronize(event);
    }
    if (const auto recorded = bridge.event_batches.find(event); recorded != bridge.event_batches.end()) {
      WaitForBatch(recorded->second);
    }
    ApplyDownloads();
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnBindTexture(std::size_t* offset, const void* texture_reference, const void* device_pointer, const ChannelFormatDesc* desc, std::size_t bytes) {
  return RunHook([&] {
    const auto texture = bridge.texture_by_host.find(texture_reference);
    if (!CutOver()) {
      const CudaError result = real_bind_texture(offset, texture_reference, device_pointer, desc, bytes);
      if (result != CUDA_SUCCESS || bridge.phase == Phase::DECLINED) return result;
      // CUDA reads from an aligned address and returns the offset to it. The bound range therefore ends offset bytes
      // later.
      const std::size_t aligned_offset = (offset != nullptr ? *offset : 0u);
      const std::uint32_t aligned = DeviceAddress(device_pointer) - static_cast<std::uint32_t>(aligned_offset);
      if (texture == bridge.texture_by_host.end() || desc == nullptr || !MakeTextureSlot(*desc, aligned, bytes + aligned_offset, &bridge.texture_slots[texture->second])) {
        Decline(std::format("texture bind at PhysXCore+0x{:X} the bridge cannot mirror", ImageOffset(texture_reference)));
      }
      return result;
    }
    if (texture == bridge.texture_by_host.end() || desc == nullptr) {
      Fail(std::format("bind of an unregistered texture reference at PhysXCore+0x{:X}", ImageOffset(texture_reference)));
    }
    if (!MakeTextureSlot(*desc, DeviceAddress(device_pointer), bytes, &bridge.texture_slots[texture->second])) {
      Fail(std::format("{}: channel format {},{},{},{} is not supported", bridge.textures[texture->second].name, desc->x, desc->y, desc->z, desc->w));
    }
    NoteDeviceAddress(DeviceAddress(device_pointer));
    RecordTextureSlot(texture->second);
    if (offset != nullptr) {
      *offset = 0u;
    }
    return CUDA_SUCCESS;
  });
}

static CudaError __stdcall OnUnbindTexture(const void* texture_reference) {
  return RunHook([&] {
    const auto texture = bridge.texture_by_host.find(texture_reference);
    if (texture != bridge.texture_by_host.end()) {
      bridge.texture_slots[texture->second] = {};
    }
    if (!CutOver()) {
      return real_unbind_texture(texture_reference);
    }
    if (texture == bridge.texture_by_host.end()) {
      Fail(std::format("unbind of an unregistered texture reference at PhysXCore+0x{:X}", ImageOffset(texture_reference)));
    }
    RecordTextureSlot(texture->second);
    return CUDA_SUCCESS;
  });
}

// Allocations stay with CUDA. A new one is added to the mirror without a copy, since its bytes are undefined.
// PhysX's constant variables must keep their addresses, because the lifted kernels contain them.
static CudaError __stdcall OnMalloc(void** pointer, std::size_t bytes) {
  return RunHook([&] {
    const CudaError result = real_malloc(pointer, bytes);
    if (result != CUDA_SUCCESS || bridge.phase == Phase::DECLINED) return result;
    const std::uint32_t base = DeviceAddress(*pointer);
    bridge.ranges[base] = static_cast<std::uint32_t>(bytes);
    bridge.not_device.clear();
    if (!CutOver()) return result;
    Log(reshade::log::level::info, std::format("cudaMalloc 0x{:08X} ({} bytes) joins the mirror", base, bytes));
    CoverRange(base, std::uint64_t{base} + bytes);
    std::vector<std::uint32_t> addresses;
    std::vector<std::uint32_t> sizes;
    if (!QueryVariables(&addresses, &sizes)) {
      Fail("cannot read PhysX's constant variables from CUDA after cudaMalloc");
    }
    if (addresses != bridge.variable_addresses) {
      Fail("PhysX's constant variables moved (a new CUDA context)");
    }
    return result;
  });
}

static CudaError __stdcall OnFree(void* pointer) {
  return RunHook([&] {
    bridge.ranges.erase(DeviceAddress(pointer));
    return real_free(pointer);
  });
}

static CudaError __stdcall OnGetLastError() {
  return RunHook([&] {
    if (CutOver()) return CUDA_SUCCESS;
    return real_get_last_error();
  });
}

// The registration hooks run in PhysXCore's start-up code, under the loader lock while PhysXCore.dll loads. Each one
// passes the call to CUDA and records it.
static void** __stdcall OnRegisterFatBinary(const void* fat_cubin) {
  void** handle = real_register_fat_binary(fat_cubin);
  const std::unique_lock lock(bridge.mutex);
  const auto* wrapper = static_cast<const FatbinWrapper*>(fat_cubin);
  FatbinContainerHeader container = {};
  if (wrapper->magic == FATBIN_WRAPPER_MAGIC) {
    std::memcpy(&container, wrapper->data, sizeof(container));
  }
  if (wrapper->magic != FATBIN_WRAPPER_MAGIC || container.magic != FATBIN_CONTAINER_MAGIC) {
    bridge.unreadable_registration = std::format("PhysXCore.dll registered a fat binary at PhysXCore+0x{:X} that holds no fatbin container", ImageOffset(fat_cubin));
    return handle;
  }
  bridge.module_by_handle.emplace(handle, static_cast<std::uint32_t>(bridge.modules.size()));
  bridge.modules.emplace_back(wrapper->data, static_cast<std::size_t>(container.header_size + container.fat_size));
  return handle;
}

static void RecordSymbol(void** handle, const void* host, const char* device_name, std::vector<Symbol>* symbols, std::unordered_map<const void*, std::uint32_t>* by_host) {
  const auto module = bridge.module_by_handle.find(handle);
  if (module == bridge.module_by_handle.end()) {
    bridge.unreadable_registration = std::format("PhysXCore.dll registered {} for a module the bridge did not see", device_name);
    return;
  }
  by_host->emplace(host, static_cast<std::uint32_t>(symbols->size()));
  // The PTX names a symbol without the "::" scope prefix that some nvcc versions add to the device name.
  std::string_view name = device_name;
  if (name.starts_with("::")) {
    name.remove_prefix(2u);
  }
  symbols->push_back({.host = host, .module = module->second, .name = std::string(name)});
}

static void __stdcall OnRegisterFunction(void** handle, const char* host_function, char* device_function, const char* device_name, int thread_limit, void* thread_id, void* block_id,
                                         void* block_size, void* grid_size, int* warp_size) {
  real_register_function(handle, host_function, device_function, device_name, thread_limit, thread_id, block_id, block_size, grid_size, warp_size);
  const std::unique_lock lock(bridge.mutex);
  RecordSymbol(handle, host_function, device_name, &bridge.kernels, &bridge.kernel_by_host);
}

static void __stdcall OnRegisterVar(void** handle, char* host_variable, char* device_address, const char* device_name, int is_extern, int size, int is_constant, int is_global) {
  real_register_var(handle, host_variable, device_address, device_name, is_extern, size, is_constant, is_global);
  const std::unique_lock lock(bridge.mutex);
  RecordSymbol(handle, host_variable, device_name, &bridge.variables, &bridge.variable_by_host);
}

static void __stdcall OnRegisterTexture(void** handle, const void* host_texture, const void** device_address, const char* device_name, int dimensions, int normalized, int is_extern) {
  real_register_texture(handle, host_texture, device_address, device_name, dimensions, normalized, is_extern);
  const std::unique_lock lock(bridge.mutex);
  RecordSymbol(handle, host_texture, device_name, &bridge.textures, &bridge.texture_by_host);
  bridge.texture_slots.resize(bridge.textures.size());
}

struct ImportHook {
  const char* name;
  // Where to store the import's original CUDA address.
  void* real;
  void* hook;
};
static const std::array IMPORT_HOOKS = {
    ImportHook{"cudaConfigureCall", static_cast<void*>(&real_configure_call), reinterpret_cast<void*>(&OnConfigureCall)},
    ImportHook{"cudaSetupArgument", static_cast<void*>(&real_setup_argument), reinterpret_cast<void*>(&OnSetupArgument)},
    ImportHook{"cudaLaunch", static_cast<void*>(&real_launch), reinterpret_cast<void*>(&OnLaunch)},
    ImportHook{"cudaMemcpy", static_cast<void*>(&real_memcpy), reinterpret_cast<void*>(&OnMemcpy)},
    ImportHook{"cudaMemcpyAsync", static_cast<void*>(&real_memcpy_async), reinterpret_cast<void*>(&OnMemcpyAsync)},
    ImportHook{"cudaMemcpyToSymbolAsync", static_cast<void*>(&real_memcpy_to_symbol_async), reinterpret_cast<void*>(&OnMemcpyToSymbolAsync)},
    ImportHook{"cudaMemset", static_cast<void*>(&real_memset), reinterpret_cast<void*>(&OnMemset)},
    ImportHook{"cudaThreadSynchronize", static_cast<void*>(&real_thread_synchronize), reinterpret_cast<void*>(&OnThreadSynchronize)},
    ImportHook{"cudaEventSynchronize", static_cast<void*>(&real_event_synchronize), reinterpret_cast<void*>(&OnEventSynchronize)},
    ImportHook{"cudaEventQuery", static_cast<void*>(&real_event_query), reinterpret_cast<void*>(&OnEventQuery)},
    ImportHook{"cudaEventRecord", static_cast<void*>(&real_event_record), reinterpret_cast<void*>(&OnEventRecord)},
    ImportHook{"cudaBindTexture", static_cast<void*>(&real_bind_texture), reinterpret_cast<void*>(&OnBindTexture)},
    ImportHook{"cudaUnbindTexture", static_cast<void*>(&real_unbind_texture), reinterpret_cast<void*>(&OnUnbindTexture)},
    ImportHook{"cudaMalloc", static_cast<void*>(&real_malloc), reinterpret_cast<void*>(&OnMalloc)},
    ImportHook{"cudaFree", static_cast<void*>(&real_free), reinterpret_cast<void*>(&OnFree)},
    ImportHook{"cudaGetLastError", static_cast<void*>(&real_get_last_error), reinterpret_cast<void*>(&OnGetLastError)},
    ImportHook{"__cudaRegisterFatBinary", static_cast<void*>(&real_register_fat_binary), reinterpret_cast<void*>(&OnRegisterFatBinary)},
    ImportHook{"__cudaRegisterFunction", static_cast<void*>(&real_register_function), reinterpret_cast<void*>(&OnRegisterFunction)},
    ImportHook{"__cudaRegisterVar", static_cast<void*>(&real_register_var), reinterpret_cast<void*>(&OnRegisterVar)},
    ImportHook{"__cudaRegisterTexture", static_cast<void*>(&real_register_texture), reinterpret_cast<void*>(&OnRegisterTexture)},
};
static_assert(std::tuple_size_v<decltype(IMPORT_HOOKS)> == IMPORT_HOOK_COUNT, "IMPORT_HOOK_COUNT counts IMPORT_HOOKS");

// ntdll's NtProtectVirtualMemory, since the loader notification must not call anything outside ntdll.
using ProtectVirtualMemoryFunction = LONG(NTAPI*)(HANDLE, void**, SIZE_T*, ULONG, ULONG*);
static ProtectVirtualMemoryFunction protect_virtual_memory = nullptr;
// GetCurrentProcess's pseudo handle, without calling into kernel32.
static const HANDLE CURRENT_PROCESS = reinterpret_cast<HANDLE>(static_cast<LONG_PTR>(-1));

// Points PhysXCore's cudart32_*.dll IAT slots at the hooks (install) or back at CUDA (restore). Returns the number of
// slots changed.
static int SwapImports(HMODULE module, bool install) {
  auto* image = reinterpret_cast<std::byte*>(module);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + reinterpret_cast<const IMAGE_DOS_HEADER*>(image)->e_lfanew);
  const IMAGE_DATA_DIRECTORY& imports = nt_headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  using SlotValue = decltype(IMAGE_THUNK_DATA::u1.Function);
  static_assert(sizeof(SlotValue) == sizeof(void*), "an import slot holds a function address");
  int swapped = 0;
  for (const auto* descriptor = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(image + imports.VirtualAddress); descriptor->Name != 0u; ++descriptor) {
    if (_strnicmp(reinterpret_cast<const char*>(image + descriptor->Name), "cudart32_", 9u) != 0) continue;
    const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA*>(image + descriptor->OriginalFirstThunk);
    auto* slots = reinterpret_cast<IMAGE_THUNK_DATA*>(image + descriptor->FirstThunk);
    for (; names->u1.AddressOfData != 0u; ++names, ++slots) {
      if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
      const char* name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(image + names->u1.AddressOfData)->Name;
      const auto hook = std::ranges::find_if(IMPORT_HOOKS, [&](const ImportHook& candidate) { return std::strcmp(name, candidate.name) == 0; });
      if (hook == IMPORT_HOOKS.end()) continue;
      std::atomic_ref<SlotValue> slot(slots->u1.Function);
      SlotValue expected = slot.load();
      // An import that the loader has not bound yet still holds its name's RVA (PhysXCore.dll has no bound imports).
      if (install ? expected == names->u1.AddressOfData : expected != std::bit_cast<SlotValue>(hook->hook)) continue;
      void* page = &slots->u1.Function;
      SIZE_T page_bytes = sizeof(SlotValue);
      ULONG old_protection = 0u;
      if (protect_virtual_memory(CURRENT_PROCESS, &page, &page_bytes, PAGE_READWRITE, &old_protection) < 0) continue;
      void* replacement = hook->hook;
      if (install) {
        std::memcpy(hook->real, &expected, sizeof(expected));
      } else {
        std::memcpy(&replacement, hook->real, sizeof(replacement));
      }
      if (slot.compare_exchange_strong(expected, std::bit_cast<SlotValue>(replacement))) {
        ++swapped;
      }
      protect_virtual_memory(CURRENT_PROCESS, &page, &page_bytes, old_protection, &old_protection);
    }
  }
  return swapped;
}

// Loader notification data (LDR_DLL_NOTIFICATION_DATA). The loaded and unloaded layouts are identical.
struct DllNotificationData {
  ULONG flags;
  const UNICODE_STRING* full_dll_name;
  const UNICODE_STRING* base_dll_name;
  void* dll_base;
  ULONG size_of_image;
};
using DllNotificationCallback = VOID(CALLBACK*)(ULONG, const DllNotificationData*, void*);
using RegisterDllNotificationFunction = LONG(NTAPI*)(ULONG, DllNotificationCallback, void*, void**);
using UnregisterDllNotificationFunction = LONG(NTAPI*)(void*);
inline constexpr ULONG DLL_NOTIFICATION_REASON_LOADED = 1u;
static void* dll_notification_cookie = nullptr;

// Runs under the loader lock, so it only patches the IAT slots and calls nothing outside ntdll. The registration hooks
// see everything that PhysXCore's start-up code registers after this point.
static VOID CALLBACK OnDllNotification(ULONG reason, const DllNotificationData* data, void* /*context*/) {
  if (reason != DLL_NOTIFICATION_REASON_LOADED || bridge.physx_core != nullptr) return;
  const std::wstring_view name(data->base_dll_name->Buffer, data->base_dll_name->Length / sizeof(wchar_t));
  if (name.size() == 13u && _wcsnicmp(name.data(), L"PhysXCore.dll", name.size()) == 0) {
    bridge.physx_core = static_cast<HMODULE>(data->dll_base);
    imports_hooked.store(SwapImports(bridge.physx_core, true));
  }
}

}  // namespace internal

// Whether the bridge runs. Set from the add-on's settings before DLL_PROCESS_ATTACH reaches Use.
static bool enabled = true;

static void Use(DWORD fdw_reason) {
  namespace bridge_internal = internal;
  if (!enabled) return;
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH: {
      if (GetModuleHandleW(L"PhysXCore.dll") != nullptr) {
        bridge_internal::Log(reshade::log::level::warning, "PhysXCore.dll was loaded before the add-on and registered its CUDA kernels unseen; PhysX stays on CUDA");
        break;
      }
      HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
      bridge_internal::protect_virtual_memory = reinterpret_cast<bridge_internal::ProtectVirtualMemoryFunction>(GetProcAddress(ntdll, "NtProtectVirtualMemory"));
      if (bridge_internal::protect_virtual_memory == nullptr) {
        bridge_internal::Log(reshade::log::level::warning, std::format("NtProtectVirtualMemory not found (error {}); PhysX stays on CUDA", GetLastError()));
        break;
      }
      auto* register_notification = reinterpret_cast<bridge_internal::RegisterDllNotificationFunction>(GetProcAddress(ntdll, "LdrRegisterDllNotification"));
      if (register_notification == nullptr || register_notification(0u, &bridge_internal::OnDllNotification, nullptr, &bridge_internal::dll_notification_cookie) != 0) {
        bridge_internal::Log(reshade::log::level::warning, "LdrRegisterDllNotification failed; PhysX stays on CUDA");
        break;
      }
      // ReShade unloads the add-on after the game's first, short-lived devices. PhysXCore.dll loads and registers its
      // kernels before the game's device loads the add-on again.
      // Take one more reference to keep the add-on, and this notification, in the process until it ends. ReShade then
      // treats the add-on as an external one and does not run DllMain again.
      HMODULE addon = nullptr;
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&Use), &addon) == FALSE) {
        bridge_internal::Log(reshade::log::level::warning, std::format("cannot keep the add-on loaded (error {}); PhysX stays on CUDA", GetLastError()));
        auto* unregister_notification = reinterpret_cast<bridge_internal::UnregisterDllNotificationFunction>(GetProcAddress(ntdll, "LdrUnregisterDllNotification"));
        unregister_notification(bridge_internal::dll_notification_cookie);
        bridge_internal::dll_notification_cookie = nullptr;
        break;
      }
      bridge_internal::Log(reshade::log::level::info, "the add-on stays loaded until the game exits, to see PhysXCore.dll's CUDA registrations");
      break;
    }
    case DLL_PROCESS_DETACH: {
      if (bridge_internal::dll_notification_cookie != nullptr) {
        auto* unregister_notification = reinterpret_cast<bridge_internal::UnregisterDllNotificationFunction>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrUnregisterDllNotification"));
        unregister_notification(bridge_internal::dll_notification_cookie);
      }
      if (bridge_internal::bridge.physx_core != nullptr && GetModuleHandleW(L"PhysXCore.dll") == bridge_internal::bridge.physx_core) {
        bridge_internal::SwapImports(bridge_internal::bridge.physx_core, false);
      }
      break;
    }
  }
}

}  // namespace batmanac::physx_bridge
